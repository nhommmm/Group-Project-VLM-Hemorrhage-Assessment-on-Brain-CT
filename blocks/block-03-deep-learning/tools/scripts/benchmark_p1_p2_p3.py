#!/usr/bin/env python3
"""Phase 2A (Local, 0 GPU) Out-of-Fold 5-Fold CV Benchmark for P1, P2, and P3-Offline.

Evaluates consensus methods strictly using Stratified Group/Patient-Level 5-Fold
Out-of-Fold (OOF) CV on Val+NB80 (108 cases: 28 BHSD Val + 80 NB80):
- Grouped by patient_id (asserts 0 patient overlap between every train-fold and val-fold).
- Stratified by is_nb80 so every fold contains both diseased BHSD Val and normal NB80 scans.
- Reuses Agreement metrics and Go/No-Go gates directly from evaluate_block3.py.
- Strictly never reads manifests/splits/test.csv or any Test files.
- Writes all outputs to --out-dir (intended outside the git repository).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
if str(TOOLS_SRC) not in sys.path:
    sys.path.insert(0, str(TOOLS_SRC))

from consistency_check import SUBTYPES, assess_consistency  # noqa: E402
from eval_baseline_val_nb import (  # noqa: E402
    CLS_LABEL_NAMES,
    PREDS_NPZ_REQUIRED_KEYS,
    load_val_nb80_predictions_npz,
)
from evaluate_block3 import (  # noqa: E402
    compute_case_level_agreement,
    compute_slice_level_agreement,
    evaluate_go_nogo_gates,
    specificity_at_sensitivity,
)
from postproc_and_metrics import (  # noqa: E402
    aggregate_z_scores,
    safe_auprc,
    safe_auroc,
    weighted_multilabel_logloss,
)
from prepare_tier1_data import extract_patient_id  # noqa: E402

SUBTYPES_4_NO_EDH: tuple[str, ...] = ("SDH", "SAH", "IPH", "IVH")

# Locked Part-1 baseline thresholds (fallback if baseline JSON is not provided).
DEFAULT_BASELINE_CASE_THS: dict[str, float] = {
    "Any_ICH": 0.42,
    "EDH": 0.26,
    "SDH": 0.56,
    "SAH": 0.36,
    "IPH": 0.64,
    "IVH": 0.58,
}
DEFAULT_BASELINE_SLICE_THS: dict[str, float] = {
    "Any_ICH": 0.42,
    "EDH": 0.14,
    "SDH": 0.80,
    "SAH": 0.56,
    "IPH": 0.58,
    "IVH": 0.62,
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _safe_extract_patient_id(case_id: str) -> str:
    """Extract canonical patient_id from ID_<p>_ID_<s> or fallback prefix for synthetic IDs."""
    try:
        return extract_patient_id(case_id)
    except ValueError:
        parts = str(case_id).split("_")
        if len(parts) >= 2:
            return f"{parts[0]}_{parts[1]}"
        return str(case_id)


def build_patient_stratified_folds(
    case_ids: np.ndarray,
    is_nb80: np.ndarray,
    n_splits: int = 5,
    seed: int = 2026,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Build deterministic StratifiedGroupKFold splits grouped by patient_id, stratified by is_nb80.

    Asserts strict zero patient_id overlap between train_idx and val_idx in every fold.
    """
    n_cases = len(case_ids)
    pids = np.asarray([_safe_extract_patient_id(str(c)) for c in case_ids])
    y_strat = np.asarray(is_nb80, dtype=int)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    fold_audit: list[dict] = []

    covered = np.zeros(n_cases, dtype=int)
    for f_idx, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros((n_cases, 1)), y_strat, groups=pids)):
        tr_pids = set(pids[tr_idx].tolist())
        va_pids = set(pids[va_idx].tolist())
        overlap = tr_pids & va_pids
        if overlap:
            raise ValueError(f"Patient leakage detected in fold {f_idx}: {sorted(overlap)[:5]}")
        covered[va_idx] += 1
        folds.append((tr_idx, va_idx))
        fold_audit.append(
            {
                "fold": f_idx,
                "train_cases": int(len(tr_idx)),
                "val_cases": int(len(va_idx)),
                "val_bhsd": int(np.sum(y_strat[va_idx] == 0)),
                "val_nb80": int(np.sum(y_strat[va_idx] == 1)),
                "train_patients": int(len(tr_pids)),
                "val_patients": int(len(va_pids)),
                "patient_overlap": 0,
            }
        )

    if not np.all(covered == 1):
        raise RuntimeError("OOF folds did not cover every case exactly once.")

    audit = {
        "n_splits": int(n_splits),
        "seed": int(seed),
        "total_cases": int(n_cases),
        "unique_patients": int(len(set(pids.tolist()))),
        "zero_patient_overlap_all_folds": True,
        "folds": fold_audit,
    }
    return folds, audit


def _expand_case_indices_to_slice_indices(case_indices: np.ndarray, ptr: np.ndarray) -> np.ndarray:
    chunks = [np.arange(int(ptr[i]), int(ptr[i + 1]), dtype=np.int64) for i in case_indices]
    return np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.int64)


def _slice_is_nb_mask(is_nb80: np.ndarray, ptr: np.ndarray) -> np.ndarray:
    total_sl = int(ptr[-1])
    out = np.zeros(total_sl, dtype=bool)
    for i, flag in enumerate(is_nb80):
        out[int(ptr[i]) : int(ptr[i + 1])] = bool(flag)
    return out


def _aggregate_slices_to_cases(slice_probs: np.ndarray, ptr: np.ndarray, mode: str = "top2_mean") -> np.ndarray:
    n_cases = len(ptr) - 1
    out = np.zeros((n_cases, slice_probs.shape[1]), dtype=np.float32)
    for i in range(n_cases):
        s0, s1 = int(ptr[i]), int(ptr[i + 1])
        out[i] = aggregate_z_scores(slice_probs[s0:s1], mode=mode)
    return out


def _fit_temp_bias_platt(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Fit regularized 2-parameter Platt/Temperature scaling: sigmoid(a * logit + b) with a > 0."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return 1.0, 0.0

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        log_a, b = float(params[0]), float(params[1])
        log_a_c = float(np.clip(log_a, -3.0, 3.0))
        a = float(np.exp(log_a_c))
        p = np.clip(_sigmoid(a * z + b), 1e-7, 1.0 - 1e-7)
        diff = p - y
        bce = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        reg = 1e-3 * (log_a * log_a) + 5e-4 * (b * b)
        grad_log_a = float(np.mean(diff * (a * z))) + 2e-3 * log_a
        grad_b = float(np.mean(diff)) + 1e-3 * b
        return float(bce + reg), np.array([grad_log_a, grad_b], dtype=np.float64)

    res = minimize(nll_and_grad, x0=np.array([0.0, 0.0]), jac=True, method="L-BFGS-B", bounds=[(-3.0, 3.0), (-10.0, 10.0)])
    log_a, b = float(res.x[0]), float(res.x[1])
    return float(np.exp(np.clip(log_a, -3.0, 3.0))), float(np.clip(b, -10.0, 10.0))


def _vectorized_best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast vectorized F1-maximizing threshold matching >= comparison semantics."""
    yt = np.asarray(y_true, dtype=np.int8)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(yt == 1))
    if pos == 0:
        return 0.5
    uniq = np.unique(ys)
    cands = uniq if uniq.size <= 101 else np.quantile(uniq, np.linspace(0.0, 1.0, 101))
    preds = ys[:, None] >= cands[None, :]
    tp = np.sum(preds & (yt[:, None] == 1), axis=0, dtype=np.float64)
    pred_pos = np.sum(preds, axis=0, dtype=np.float64)
    denom = pred_pos + float(pos)
    f1s = np.where(denom > 0.0, (2.0 * tp) / denom, 0.0)
    return float(cands[int(np.argmax(f1s))])


def _fit_threshold_with_nb_spec_constraint(
    y_true: np.ndarray,
    y_score: np.ndarray,
    is_nb: np.ndarray,
    min_nb_spec: float = 0.90,
) -> float:
    """Vectorized threshold maximizing F1 subject to NB Specificity >= min_nb_spec on train folds."""
    yt = np.asarray(y_true, dtype=np.int8)
    ys = np.asarray(y_score, dtype=np.float64)
    nb = np.asarray(is_nb, dtype=bool)
    pos = int(np.sum(yt == 1))
    n_nb = int(np.sum(nb))
    if pos == 0:
        return 0.5

    uniq = np.unique(ys)
    cands = uniq if uniq.size <= 151 else np.quantile(uniq, np.linspace(0.0, 1.0, 151))
    preds = ys[:, None] >= cands[None, :]
    tp = np.sum(preds & (yt[:, None] == 1), axis=0, dtype=np.float64)
    pred_pos = np.sum(preds, axis=0, dtype=np.float64)
    denom = pred_pos + float(pos)
    f1s = np.where(denom > 0.0, (2.0 * tp) / denom, 0.0)
    if n_nb > 0:
        nb_specs = np.mean(~preds[nb, :], axis=0)
    else:
        nb_specs = np.ones_like(f1s)

    valid = nb_specs >= min_nb_spec
    if np.any(valid):
        valid_idxs = np.where(valid)[0]
        best_i = int(valid_idxs[int(np.argmax(f1s[valid_idxs]))])
        return float(cands[best_i])

    # Fallback: highest achievable NB specificity, breaking ties by F1.
    max_spec = float(np.max(nb_specs))
    near_best = np.where(nb_specs >= max_spec - 1e-9)[0]
    best_i = int(near_best[int(np.argmax(f1s[near_best]))])
    return float(cands[best_i])


def _fit_sub_thresholds(y_mat: np.ndarray, p_mat: np.ndarray, is_nb: np.ndarray, min_nb_spec: float = 0.90) -> np.ndarray:
    """Fit 6 thresholds: col 0 with NB specificity constraint, cols 1..5 maximizing F1."""
    ths = np.zeros(6, dtype=np.float64)
    ths[0] = _fit_threshold_with_nb_spec_constraint(y_mat[:, 0], p_mat[:, 0], is_nb, min_nb_spec=min_nb_spec)
    for c in range(1, 6):
        ths[c] = _vectorized_best_f1_threshold(y_mat[:, c], p_mat[:, c])
    return ths


def _evaluate_method_oof(
    method_id: str,
    method_label: str,
    npz_data: dict[str, np.ndarray],
    cls_case_prob: np.ndarray,
    cls_slice_prob: np.ndarray,
    cls_case_bin: np.ndarray,
    cls_slice_bin: np.ndarray,
    seg_case_bin: np.ndarray,
    seg_slice_bin: np.ndarray,
    seg_case_vol_ml: np.ndarray,
    baseline_whole_dice: float | None = None,
    baseline_latency_mean_s: float = 4.0,
    baseline_latency_max_s: float = 10.0,
    notes: str = "",
) -> dict:
    """Compute canonical Block 3 metrics, Agreement (3 splits), and Go/No-Go gates."""
    cids = npz_data["case_ids"]
    is_nb = np.asarray(npz_data["is_nb80"], dtype=bool)
    ptr = npz_data["case_slice_ptr"]
    sl_is_nb = _slice_is_nb_mask(is_nb, ptr)
    y_ca = np.asarray(npz_data["y_case"], dtype=int)
    y_sl = np.asarray(npz_data["y_slice"], dtype=int)

    # Case-level & slice-level Cls metrics.
    case_per_lbl: dict[str, dict] = {}
    slice_per_lbl: dict[str, dict] = {}
    for col, lbl in enumerate(CLS_LABEL_NAMES):
        yt_c = y_ca[:, col]
        yp_c = np.clip(cls_case_prob[:, col].astype(np.float64), 0.0, 1.0)
        pr_c = cls_case_bin[:, col].astype(int)
        pos_c = int(np.sum(yt_c == 1))
        neg_c = int(np.sum(yt_c == 0))
        tp_c = int(np.sum((pr_c == 1) & (yt_c == 1)))
        tn_c = int(np.sum((pr_c == 0) & (yt_c == 0)))
        auc_c = safe_auroc(yt_c, yp_c)
        ap_c = safe_auprc(yt_c, yp_c)
        case_per_lbl[lbl] = {
            "auroc": None if auc_c is None else round(auc_c, 6),
            "auprc": None if ap_c is None else round(ap_c, 6),
            "sensitivity": round(tp_c / pos_c, 6) if pos_c > 0 else None,
            "specificity": round(tn_c / neg_c, 6) if neg_c > 0 else None,
            "f1": round(float(f1_score(yt_c, pr_c, zero_division=0)), 6) if pos_c > 0 else None,
            "support_pos": pos_c,
            "support_neg": neg_c,
        }

        yt_s = y_sl[:, col]
        yp_s = np.clip(cls_slice_prob[:, col].astype(np.float64), 0.0, 1.0)
        pr_s = cls_slice_bin[:, col].astype(int)
        auc_s = safe_auroc(yt_s, yp_s)
        ap_s = safe_auprc(yt_s, yp_s)
        slice_per_lbl[lbl] = {
            "auroc": None if auc_s is None else round(auc_s, 6),
            "auprc": None if ap_s is None else round(ap_s, 6),
            "f1": round(float(f1_score(yt_s, pr_s, zero_division=0)), 6) if int(np.sum(yt_s == 1)) > 0 else None,
        }

    s5_aucs = [case_per_lbl[s]["auroc"] for s in SUBTYPES if case_per_lbl[s]["auroc"] is not None]
    s5_f1s = [case_per_lbl[s]["f1"] for s in SUBTYPES if case_per_lbl[s]["f1"] is not None]
    s4_aucs = [case_per_lbl[s]["auroc"] for s in SUBTYPES_4_NO_EDH if case_per_lbl[s]["auroc"] is not None]
    s4_f1s = [case_per_lbl[s]["f1"] for s in SUBTYPES_4_NO_EDH if case_per_lbl[s]["f1"] is not None]
    sl5_aucs = [slice_per_lbl[s]["auroc"] for s in SUBTYPES if slice_per_lbl[s]["auroc"] is not None]

    # NB80 Seg specificity & FP volume + diseased preservation check.
    nb_seg_any = seg_case_bin[is_nb, 0].astype(bool)
    dis_seg_any = seg_case_bin[~is_nb, 0].astype(bool)
    n_nb = int(np.sum(is_nb))
    n_dis = int(np.sum(~is_nb))
    nb_seg_spec = float(np.mean(~nb_seg_any)) if n_nb > 0 else None
    nb_fp_vols = seg_case_vol_ml[is_nb]
    nb_fp_mean_ml = float(np.mean(nb_fp_vols)) if n_nb > 0 else None
    diseased_zeroed_count = int(np.sum(~dis_seg_any))

    # Conservative Dice estimate for offline NPZ gate check:
    # - 0 diseased cases zeroed: unchanged diseased 3D masks -> exact baseline Whole-ICH Dice.
    # - k > 0 diseased cases zeroed: upper-bound scaled by (n_dis - k) / n_dis so gating away
    #   hemorrhages can NEVER sneak past the tier1_smoke_dice_ok gate.
    est_whole_dice: float | None = None
    dice_status = "unavailable_no_baseline_json"
    if baseline_whole_dice is not None and n_dis > 0:
        if diseased_zeroed_count == 0:
            est_whole_dice = float(baseline_whole_dice)
            dice_status = "exact_inherited_0_diseased_zeroed"
        else:
            est_whole_dice = float(baseline_whole_dice * (n_dis - diseased_zeroed_count) / float(n_dis))
            dice_status = f"conservative_penalized_{diseased_zeroed_count}_diseased_zeroed"

    # 6-state consistency counts (Group D).
    status_all = {"consistent": 0, "uncertain_presence": 0, "internal_mismatch": 0, "cls_only": 0, "seg_only": 0, "subtype_mismatch": 0}
    status_dis = dict(status_all)
    status_nb = dict(status_all)
    for i in range(len(cids)):
        c_any = bool(cls_case_bin[i, 0])
        c_subs = [SUBTYPES[k] for k in range(5) if cls_case_bin[i, k + 1]]
        s_has = bool(seg_case_bin[i, 0])
        s_subs = [SUBTYPES[k] for k in range(5) if seg_case_bin[i, k + 1]]
        st = assess_consistency(c_any, c_subs, s_has, s_subs)["status"]
        status_all[st] += 1
        if is_nb[i]:
            status_nb[st] += 1
        else:
            status_dis[st] += 1

    # Direct reuse of evaluate_block3 agreement functions across 3 splits (all / bhsd_val / nb80).
    case_ag = compute_case_level_agreement(cls_case_bin, seg_case_bin, is_nb)
    slice_ag = compute_slice_level_agreement(cls_slice_bin, seg_slice_bin, sl_is_nb)

    # Direct reuse of evaluate_block3.evaluate_go_nogo_gates.
    compat_report = {
        "group_a_whole_ich": {
            "diseased": {"num_cases": n_dis, "dice": {"mean": est_whole_dice}},
            "normal_scans": {
                "num_cases": n_nb,
                "seg_any_ich_specificity": nb_seg_spec,
            },
        },
        "group_c_classification": {
            "case_level": case_per_lbl,
        },
        "group_d_consistency_and_system": {
            "schema_v1_check_passed": True,
            "latency_mean_s": baseline_latency_mean_s,
            "latency_max_s": baseline_latency_max_s,
        },
    }
    gates = evaluate_go_nogo_gates(compat_report)

    return {
        "method_id": method_id,
        "method_label": method_label,
        "notes": notes,
        "classification": {
            "any_ich_case_auroc": case_per_lbl["Any_ICH"]["auroc"],
            "any_ich_case_f1": case_per_lbl["Any_ICH"]["f1"],
            "any_ich_case_sensitivity": case_per_lbl["Any_ICH"]["sensitivity"],
            "nb80_cls_specificity": case_per_lbl["Any_ICH"]["specificity"],
            "case_5sub_macro_auroc": round(float(np.mean(s5_aucs)), 6) if s5_aucs else None,
            "case_5sub_macro_f1": round(float(np.mean(s5_f1s)), 6) if s5_f1s else None,
            "case_4sub_macro_auroc": round(float(np.mean(s4_aucs)), 6) if s4_aucs else None,
            "case_4sub_macro_f1": round(float(np.mean(s4_f1s)), 6) if s4_f1s else None,
            "slice_any_ich_auroc": slice_per_lbl["Any_ICH"]["auroc"],
            "slice_5sub_macro_auroc": round(float(np.mean(sl5_aucs)), 6) if sl5_aucs else None,
            "case_weighted_logloss": round(
                weighted_multilabel_logloss(y_ca, np.clip(cls_case_prob, 0.0, 1.0)), 6
            ),
            "any_ich_spec_at_sens95": specificity_at_sensitivity(y_ca[:, 0], cls_case_prob[:, 0], 0.95),
            "per_label_case": case_per_lbl,
            "per_label_slice": slice_per_lbl,
        },
        "segmentation": {
            "whole_ich_dice_est": None if est_whole_dice is None else round(est_whole_dice, 6),
            "dice_estimation_mode": dice_status,
            "diseased_cases_zeroed": diseased_zeroed_count,
            "nb80_seg_specificity": None if nb_seg_spec is None else round(nb_seg_spec, 6),
            "nb80_fp_mean_ml": None if nb_fp_mean_ml is None else round(nb_fp_mean_ml, 6),
        },
        "consistency_and_agreement": {
            "conflict_rate_all": round((len(cids) - status_all["consistent"]) / float(len(cids)), 6),
            "conflict_rate_bhsd_val": round((n_dis - status_dis["consistent"]) / float(n_dis), 6) if n_dis > 0 else None,
            "conflict_rate_nb80": round((n_nb - status_nb["consistent"]) / float(n_nb), 6) if n_nb > 0 else None,
            "status_counts_all": status_all,
            "status_counts_bhsd_val": status_dis,
            "status_counts_nb80": status_nb,
            "case_level": case_ag,
            "slice_level": slice_ag,
        },
        "go_nogo_gates": gates,
    }


def run_baseline_reference(
    npz_data: dict[str, np.ndarray],
    baseline_case_ths: dict[str, float],
    baseline_slice_ths: dict[str, float],
    baseline_whole_dice: float | None = None,
) -> dict:
    """Evaluate locked 2-branch Baseline directly on the loaded NPZ bundle."""
    p_ca = npz_data["cls_case_prob"]
    p_sl = npz_data["cls_slice_prob"]
    cls_ca_bin = np.column_stack([p_ca[:, i] >= baseline_case_ths[lbl] for i, lbl in enumerate(CLS_LABEL_NAMES)])
    cls_sl_bin = np.column_stack([p_sl[:, i] >= baseline_slice_ths[lbl] for i, lbl in enumerate(CLS_LABEL_NAMES)])
    seg_ca_bin = npz_data["seg_case_voxels"] > 0
    seg_sl_bin = npz_data["seg_slice_voxels"] > 0
    seg_vol_ml = npz_data["seg_case_voxels"][:, 0].astype(np.float64) * npz_data["voxel_volume_ml"]
    return _evaluate_method_oof(
        method_id="Baseline",
        method_label="Baseline 2-Branch (Locked Part1 Cls + Part2 Seg)",
        npz_data=npz_data,
        cls_case_prob=p_ca,
        cls_slice_prob=p_sl,
        cls_case_bin=cls_ca_bin,
        cls_slice_bin=cls_sl_bin,
        seg_case_bin=seg_ca_bin,
        seg_slice_bin=seg_sl_bin,
        seg_case_vol_ml=seg_vol_ml,
        baseline_whole_dice=baseline_whole_dice,
        notes="Locked thresholds from Part 1 + Part 2 (no OOF refitting).",
    )


def run_p1_calibrated_late_fusion_oof(
    npz_data: dict[str, np.ndarray],
    folds: list[tuple[np.ndarray, np.ndarray]],
    baseline_whole_dice: float | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """P1 (0-GPU): Per-class Platt/Temp Calibration + Cls/Seg Late Fusion + Non-destructive Seg speckle filter."""
    ptr = npz_data["case_slice_ptr"]
    is_nb = np.asarray(npz_data["is_nb80"], dtype=bool)
    sl_is_nb = _slice_is_nb_mask(is_nb, ptr)
    y_ca = np.asarray(npz_data["y_case"], dtype=int)
    y_sl = np.asarray(npz_data["y_slice"], dtype=int)
    cls_sl_logits = npz_data["cls_slice_logits"].astype(np.float64)
    seg_top20_sl = np.clip(npz_data["dir_a_top20_slice_prob"].astype(np.float64), 0.0, 1.0)
    vote_ca_vox = npz_data["seg_vote_case_voxels"]
    vote_sl_vox = npz_data["seg_vote_slice_voxels"]
    vml = npz_data["voxel_volume_ml"]

    n_cases, n_slices = len(is_nb), int(ptr[-1])
    oof_ca_prob = np.zeros((n_cases, 6), dtype=np.float32)
    oof_sl_prob = np.zeros((n_slices, 6), dtype=np.float32)
    oof_cls_ca_bin = np.zeros((n_cases, 6), dtype=bool)
    oof_cls_sl_bin = np.zeros((n_slices, 6), dtype=bool)
    oof_seg_ca_bin = np.zeros((n_cases, 6), dtype=bool)
    oof_seg_sl_bin = np.zeros((n_slices, 6), dtype=bool)
    oof_seg_vol_ml = np.zeros(n_cases, dtype=np.float64)

    for tr_idx, va_idx in folds:
        tr_sl = _expand_case_indices_to_slice_indices(tr_idx, ptr)
        va_sl = _expand_case_indices_to_slice_indices(va_idx, ptr)

        # 1. Fit per-class Platt/Temperature scaling strictly on train-fold slices.
        cal_tr_sl = np.zeros((len(tr_sl), 6), dtype=np.float64)
        cal_va_sl = np.zeros((len(va_sl), 6), dtype=np.float64)
        for c in range(6):
            a_c, b_c = _fit_temp_bias_platt(cls_sl_logits[tr_sl, c], y_sl[tr_sl, c])
            cal_tr_sl[:, c] = _sigmoid(a_c * cls_sl_logits[tr_sl, c] + b_c)
            cal_va_sl[:, c] = _sigmoid(a_c * cls_sl_logits[va_sl, c] + b_c)

        # 2. Fit per-class Late Fusion weight alpha_c in {0.0, 0.25, 0.5, 0.75, 1.0} on train-fold cases.
        tr_fused_sl = np.zeros_like(cal_tr_sl)
        va_fused_sl = np.zeros_like(cal_va_sl)
        tr_ptr_local = np.zeros(len(tr_idx) + 1, dtype=np.int64)
        for k, ci in enumerate(tr_idx):
            tr_ptr_local[k + 1] = tr_ptr_local[k] + (int(ptr[ci + 1]) - int(ptr[ci]))
        va_ptr_local = np.zeros(len(va_idx) + 1, dtype=np.int64)
        for k, ci in enumerate(va_idx):
            va_ptr_local[k + 1] = va_ptr_local[k] + (int(ptr[ci + 1]) - int(ptr[ci]))

        for c in range(6):
            best_alpha = 0.5
            best_score = -1.0
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                blend_tr = alpha * cal_tr_sl[:, c] + (1.0 - alpha) * seg_top20_sl[tr_sl, c]
                ca_b = np.array(
                    [float(aggregate_z_scores(blend_tr[tr_ptr_local[k] : tr_ptr_local[k + 1], None], "top2_mean")[0]) for k in range(len(tr_idx))]
                )
                auc = safe_auroc(y_ca[tr_idx, c], ca_b)
                score = 0.0 if auc is None else float(auc)
                if score > best_score:
                    best_score = score
                    best_alpha = alpha
            tr_fused_sl[:, c] = best_alpha * cal_tr_sl[:, c] + (1.0 - best_alpha) * seg_top20_sl[tr_sl, c]
            va_fused_sl[:, c] = best_alpha * cal_va_sl[:, c] + (1.0 - best_alpha) * seg_top20_sl[va_sl, c]

        tr_fused_ca = _aggregate_slices_to_cases(tr_fused_sl, tr_ptr_local, mode="top2_mean")
        va_fused_ca = _aggregate_slices_to_cases(va_fused_sl, va_ptr_local, mode="top2_mean")

        # 3. Fit case & slice thresholds strictly on train folds (Any_ICH targets NB80 Spec >= 90%).
        ca_ths = _fit_sub_thresholds(y_ca[tr_idx], tr_fused_ca, is_nb[tr_idx], min_nb_spec=0.90)
        sl_ths = _fit_sub_thresholds(y_sl[tr_sl], tr_fused_sl, sl_is_nb[tr_sl], min_nb_spec=0.90)

        # 4. Two-branch Seg side: keep Part-2 Seg with CLAIM voting + mild subtype speckle threshold (25 vox on subtypes).
        oof_ca_prob[va_idx] = va_fused_ca
        oof_sl_prob[va_sl] = va_fused_sl
        oof_cls_ca_bin[va_idx] = va_fused_ca >= ca_ths[None, :]
        oof_cls_sl_bin[va_sl] = va_fused_sl >= sl_ths[None, :]

        # Keep Any_ICH Seg untouched (vote_ca_vox[:, 0] > 0) so diseased masks stay 100% preserved,
        # filter sub-25-voxel subtype noise per CLAIM rule.
        seg_va_ca = np.zeros((len(va_idx), 6), dtype=bool)
        seg_va_ca[:, 0] = vote_ca_vox[va_idx, 0] > 0
        seg_va_ca[:, 1:] = vote_ca_vox[va_idx, 1:] >= 25
        oof_seg_ca_bin[va_idx] = seg_va_ca

        seg_va_sl = np.zeros((len(va_sl), 6), dtype=bool)
        seg_va_sl[:, 0] = vote_sl_vox[va_sl, 0] > 0
        seg_va_sl[:, 1:] = vote_sl_vox[va_sl, 1:] > 0
        oof_seg_sl_bin[va_sl] = seg_va_sl
        oof_seg_vol_ml[va_idx] = vote_ca_vox[va_idx, 0].astype(np.float64) * vml[va_idx]

    rep = _evaluate_method_oof(
        method_id="P1",
        method_label="P1: Platt Calibration + Cls/Seg Late Fusion (2-Branch, 0-GPU OOF)",
        npz_data=npz_data,
        cls_case_prob=oof_ca_prob,
        cls_slice_prob=oof_sl_prob,
        cls_case_bin=oof_cls_ca_bin,
        cls_slice_bin=oof_cls_sl_bin,
        seg_case_bin=oof_seg_ca_bin,
        seg_slice_bin=oof_seg_sl_bin,
        seg_case_vol_ml=oof_seg_vol_ml,
        baseline_whole_dice=baseline_whole_dice,
        notes="Fixes Cls calibration/SDH over-calling & NB80 Cls Spec; Seg branch untouched on Any_ICH -> NB80 Seg FP still requires Seg gating or Tier-1 retrain.",
    )
    preds = {
        "cls_case_prob": oof_ca_prob,
        "cls_slice_prob": oof_sl_prob,
        "cls_case_bin": oof_cls_ca_bin,
        "cls_slice_bin": oof_cls_sl_bin,
        "seg_case_bin": oof_seg_ca_bin,
        "seg_slice_bin": oof_seg_sl_bin,
    }
    return rep, preds


def run_p2_direction_a_sync_gate_oof(
    npz_data: dict[str, np.ndarray],
    folds: list[tuple[np.ndarray, np.ndarray]],
    baseline_whole_dice: float | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """P2 (0-GPU): Unified Direction A (Seg -> Cls) with OOF Synchronized Probability+Mask Gate (0% Conflict)."""
    ptr = npz_data["case_slice_ptr"]
    is_nb = np.asarray(npz_data["is_nb80"], dtype=bool)
    sl_is_nb = _slice_is_nb_mask(is_nb, ptr)
    y_ca = np.asarray(npz_data["y_case"], dtype=int)
    y_sl = np.asarray(npz_data["y_slice"], dtype=int)

    top20_ca = np.clip(npz_data["dir_a_top20_case_prob"].astype(np.float64), 0.0, 1.0)
    top20_sl = np.clip(npz_data["dir_a_top20_slice_prob"].astype(np.float64), 0.0, 1.0)
    vote_ca_vox = npz_data["seg_vote_case_voxels"]
    vote_sl_vox = npz_data["seg_vote_slice_voxels"]
    vml = npz_data["voxel_volume_ml"]

    n_cases, n_slices = len(is_nb), int(ptr[-1])
    oof_ca_prob = top20_ca.astype(np.float32).copy()
    oof_sl_prob = top20_sl.astype(np.float32).copy()
    oof_sync_ca_bin = np.zeros((n_cases, 6), dtype=bool)
    oof_sync_sl_bin = np.zeros((n_slices, 6), dtype=bool)
    oof_seg_vol_ml = np.zeros(n_cases, dtype=np.float64)

    for tr_idx, va_idx in folds:
        tr_sl = _expand_case_indices_to_slice_indices(tr_idx, ptr)
        va_sl = _expand_case_indices_to_slice_indices(va_idx, ptr)

        # Fit unified Direction A thresholds strictly on train folds.
        ca_ths = _fit_sub_thresholds(y_ca[tr_idx], top20_ca[tr_idx], is_nb[tr_idx], min_nb_spec=0.90)
        sl_ths = _fit_sub_thresholds(y_sl[tr_sl], top20_sl[tr_sl], sl_is_nb[tr_sl], min_nb_spec=0.90)

        # Synchronized case decision: both Cls and Seg require top20 >= th AND surviving mask voxels > 0.
        va_any = (top20_ca[va_idx, 0] >= ca_ths[0]) & (vote_ca_vox[va_idx, 0] > 0)
        va_ca_bin = np.zeros((len(va_idx), 6), dtype=bool)
        va_ca_bin[:, 0] = va_any
        for c in range(1, 6):
            va_ca_bin[:, c] = va_any & (top20_ca[va_idx, c] >= ca_ths[c]) & (vote_ca_vox[va_idx, c] > 0)
        # Ensure Any_ICH stays logically consistent with subtypes (if Any_ICH active but no subtype passed th, keep dominant Seg subtype).
        for k, ci in enumerate(va_idx):
            if va_ca_bin[k, 0] and not np.any(va_ca_bin[k, 1:]):
                best_sub = int(np.argmax(vote_ca_vox[ci, 1:])) + 1
                if vote_ca_vox[ci, best_sub] > 0:
                    va_ca_bin[k, best_sub] = True
            oof_seg_vol_ml[ci] = float(vote_ca_vox[ci, 0] * vml[ci]) if va_ca_bin[k, 0] else 0.0

        oof_sync_ca_bin[va_idx] = va_ca_bin

        # Synchronized slice decision gated by parent case decision.
        for k, ci in enumerate(va_idx):
            s0, s1 = int(ptr[ci]), int(ptr[ci + 1])
            if not va_ca_bin[k, 0]:
                oof_sync_sl_bin[s0:s1] = False
            else:
                sl_any = (top20_sl[s0:s1, 0] >= sl_ths[0]) & (vote_sl_vox[s0:s1, 0] > 0)
                oof_sync_sl_bin[s0:s1, 0] = sl_any
                for c in range(1, 6):
                    oof_sync_sl_bin[s0:s1, c] = sl_any & (top20_sl[s0:s1, c] >= sl_ths[c]) & (vote_sl_vox[s0:s1, c] > 0)

    rep = _evaluate_method_oof(
        method_id="P2",
        method_label="P2: Direction A Unified Seg->Cls + Sync Mask Gate (1-Branch, 0-GPU OOF)",
        npz_data=npz_data,
        cls_case_prob=oof_ca_prob,
        cls_slice_prob=oof_sl_prob,
        cls_case_bin=oof_sync_ca_bin,
        cls_slice_bin=oof_sync_sl_bin,
        seg_case_bin=oof_sync_ca_bin,
        seg_slice_bin=oof_sync_sl_bin,
        seg_case_vol_ml=oof_seg_vol_ml,
        baseline_whole_dice=baseline_whole_dice,
        baseline_latency_mean_s=2.81,
        baseline_latency_max_s=5.5,
        notes="100% Cls-Seg agreement by construction (Kappa=1.0, Disagreement=0%). Gating Seg on top20 raises NB80 Spec sharply; inspect diseased_cases_zeroed for sensitivity/Dice tradeoff.",
    )
    preds = {
        "cls_case_prob": oof_ca_prob,
        "cls_slice_prob": oof_sl_prob,
        "cls_case_bin": oof_sync_ca_bin,
        "cls_slice_bin": oof_sync_sl_bin,
        "seg_case_bin": oof_sync_ca_bin,
        "seg_slice_bin": oof_sync_sl_bin,
    }
    return rep, preds


def _build_p3_features(npz_data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic multi-branch case (N, 38) and slice (S, 36) feature matrices from NPZ."""
    ptr = npz_data["case_slice_ptr"]
    n_cases = len(ptr) - 1
    vml = npz_data["voxel_volume_ml"][:, None]  # (N, 1)

    cls_ca_logits = npz_data["cls_case_logits"].astype(np.float64)
    top20_ca = np.clip(npz_data["dir_a_top20_case_prob"].astype(np.float64), 0.0, 1.0)
    dir_a_ca = np.clip(npz_data["dir_a_case_prob"].astype(np.float64), 0.0, 1.0)
    seg_max_sl = np.clip(npz_data["seg_slice_max_prob"].astype(np.float64), 0.0, 1.0)
    vote_ca_mm3 = npz_data["seg_vote_case_voxels"].astype(np.float64) * vml * 1000.0
    log_mm3 = np.log1p(np.maximum(vote_ca_mm3, 0.0))

    max_seg_ca = np.zeros((n_cases, 6), dtype=np.float64)
    pos_sl_frac = np.zeros((n_cases, 6), dtype=np.float64)
    s1_s2_any = np.zeros((n_cases, 2), dtype=np.float64)
    s1_sl = np.nan_to_num(npz_data["cls_s1_slice_logits"].astype(np.float64), nan=0.0)
    s2_sl = np.nan_to_num(npz_data["cls_s2_slice_logits"].astype(np.float64), nan=0.0)
    vote_sl = npz_data["seg_vote_slice_voxels"]

    for i in range(n_cases):
        s0, s1 = int(ptr[i]), int(ptr[i + 1])
        z_len = max(1, s1 - s0)
        max_seg_ca[i] = np.max(seg_max_sl[s0:s1], axis=0)
        pos_sl_frac[i] = np.count_nonzero(vote_sl[s0:s1] > 0, axis=0) / float(z_len)
        s1_s2_any[i, 0] = float(np.max(s1_sl[s0:s1, 0]))
        s1_s2_any[i, 1] = float(np.max(s2_sl[s0:s1, 0]))

    x_case = np.concatenate([cls_ca_logits, top20_ca, dir_a_ca, max_seg_ca, log_mm3, pos_sl_frac, s1_s2_any], axis=1)
    x_slice = np.concatenate(
        [
            npz_data["cls_slice_logits"].astype(np.float64),
            s1_sl,
            s2_sl,
            np.clip(npz_data["dir_a_top20_slice_prob"].astype(np.float64), 0.0, 1.0),
            seg_max_sl,
            np.log1p(np.maximum(vote_sl.astype(np.float64), 0.0)),
        ],
        axis=1,
    )
    return np.nan_to_num(x_case, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(x_slice, nan=0.0, posinf=0.0, neginf=0.0)


def run_p3_offline_meta_stacking_oof(
    npz_data: dict[str, np.ndarray],
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 2026,
    baseline_whole_dice: float | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """P3-Offline (0-GPU): Regularized L2 Logistic Meta-Stacking (Cls+Seg) + Consensus Seg Gate.

    Note: Master Plan P3-GPU (retraining SegResNetDS 2.5D on Tier-1 434 cases) requires Colab GPU
    and is not present in val_nb80_preds.npz; this evaluates the 0-GPU Meta-Stacking Consensus
    feasible on the saved Phase-1 NPZ features.
    """
    ptr = npz_data["case_slice_ptr"]
    is_nb = np.asarray(npz_data["is_nb80"], dtype=bool)
    sl_is_nb = _slice_is_nb_mask(is_nb, ptr)
    y_ca = np.asarray(npz_data["y_case"], dtype=int)
    y_sl = np.asarray(npz_data["y_slice"], dtype=int)
    vote_ca_vox = npz_data["seg_vote_case_voxels"]
    vote_sl_vox = npz_data["seg_vote_slice_voxels"]
    vml = npz_data["voxel_volume_ml"]

    x_case, x_slice = _build_p3_features(npz_data)
    n_cases, n_slices = len(is_nb), int(ptr[-1])
    oof_ca_prob = np.zeros((n_cases, 6), dtype=np.float32)
    oof_sl_prob = np.zeros((n_slices, 6), dtype=np.float32)
    oof_cls_ca_bin = np.zeros((n_cases, 6), dtype=bool)
    oof_cls_sl_bin = np.zeros((n_slices, 6), dtype=bool)
    oof_seg_ca_bin = np.zeros((n_cases, 6), dtype=bool)
    oof_seg_sl_bin = np.zeros((n_slices, 6), dtype=bool)
    oof_seg_vol_ml = np.zeros(n_cases, dtype=np.float64)

    for tr_idx, va_idx in folds:
        tr_sl = _expand_case_indices_to_slice_indices(tr_idx, ptr)
        va_sl = _expand_case_indices_to_slice_indices(va_idx, ptr)

        tr_ca_probs = np.zeros((len(tr_idx), 6), dtype=np.float64)
        va_ca_probs = np.zeros((len(va_idx), 6), dtype=np.float64)
        tr_sl_probs = np.zeros((len(tr_sl), 6), dtype=np.float64)
        va_sl_probs = np.zeros((len(va_sl), 6), dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for c in range(6):
                # Case-level regularized L2 Logistic Regression meta-model.
                if len(np.unique(y_ca[tr_idx, c])) >= 2:
                    clf_ca = Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "lr",
                                LogisticRegression(
                                    C=0.2, max_iter=1000, class_weight="balanced", random_state=int(seed)
                                ),
                            ),
                        ]
                    )
                    clf_ca.fit(x_case[tr_idx], y_ca[tr_idx, c])
                    tr_ca_probs[:, c] = clf_ca.predict_proba(x_case[tr_idx])[:, 1]
                    va_ca_probs[:, c] = clf_ca.predict_proba(x_case[va_idx])[:, 1]
                else:
                    const_p = float(np.mean(y_ca[tr_idx, c]))
                    tr_ca_probs[:, c] = const_p
                    va_ca_probs[:, c] = const_p

                # Slice-level regularized L2 Logistic Regression meta-model.
                if len(np.unique(y_sl[tr_sl, c])) >= 2:
                    clf_sl = Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "lr",
                                LogisticRegression(
                                    C=0.2, max_iter=1000, class_weight="balanced", random_state=int(seed)
                                ),
                            ),
                        ]
                    )
                    clf_sl.fit(x_slice[tr_sl], y_sl[tr_sl, c])
                    tr_sl_probs[:, c] = clf_sl.predict_proba(x_slice[tr_sl])[:, 1]
                    va_sl_probs[:, c] = clf_sl.predict_proba(x_slice[va_sl])[:, 1]
                else:
                    const_s = float(np.mean(y_sl[tr_sl, c]))
                    tr_sl_probs[:, c] = const_s
                    va_sl_probs[:, c] = const_s

        ca_ths = _fit_sub_thresholds(y_ca[tr_idx], tr_ca_probs, is_nb[tr_idx], min_nb_spec=0.90)
        sl_ths = _fit_sub_thresholds(y_sl[tr_sl], tr_sl_probs, sl_is_nb[tr_sl], min_nb_spec=0.90)

        va_cls_ca = va_ca_probs >= ca_ths[None, :]
        # Enforce logical hierarchy: subtypes active only when Any_ICH is positive.
        va_cls_ca[:, 1:] &= va_cls_ca[:, 0:1]
        for k in range(len(va_idx)):
            if va_cls_ca[k, 0] and not np.any(va_cls_ca[k, 1:]):
                best_sub = int(np.argmax(va_ca_probs[k, 1:])) + 1
                va_cls_ca[k, best_sub] = True

        # Consensus Seg Gate: keep Seg mask iff Meta Any_ICH is positive AND Seg has voxels.
        va_seg_ca = np.zeros((len(va_idx), 6), dtype=bool)
        va_seg_ca[:, 0] = va_cls_ca[:, 0] & (vote_ca_vox[va_idx, 0] > 0)
        va_seg_ca[:, 1:] = va_seg_ca[:, 0:1] & (vote_ca_vox[va_idx, 1:] >= 25)
        for k, ci in enumerate(va_idx):
            oof_seg_vol_ml[ci] = float(vote_ca_vox[ci, 0] * vml[ci]) if va_seg_ca[k, 0] else 0.0

        oof_ca_prob[va_idx] = va_ca_probs.astype(np.float32)
        oof_sl_prob[va_sl] = va_sl_probs.astype(np.float32)
        oof_cls_ca_bin[va_idx] = va_cls_ca
        oof_seg_ca_bin[va_idx] = va_seg_ca

        # Slice-level binary predictions gated by parent case Meta Any_ICH.
        offset = 0
        for k, ci in enumerate(va_idx):
            s0, s1 = int(ptr[ci]), int(ptr[ci + 1])
            z_len = s1 - s0
            sl_p = va_sl_probs[offset : offset + z_len]
            offset += z_len
            if not va_cls_ca[k, 0]:
                oof_cls_sl_bin[s0:s1] = False
                oof_seg_sl_bin[s0:s1] = False
            else:
                sl_c = sl_p >= sl_ths[None, :]
                sl_c[:, 1:] &= sl_c[:, 0:1]
                oof_cls_sl_bin[s0:s1] = sl_c
                oof_seg_sl_bin[s0:s1, 0] = vote_sl_vox[s0:s1, 0] > 0
                oof_seg_sl_bin[s0:s1, 1:] = vote_sl_vox[s0:s1, 1:] > 0

    rep = _evaluate_method_oof(
        method_id="P3_Offline",
        method_label="P3-Offline: Meta-Stacking Consensus + Seg Gate (0-GPU OOF; P3-GPU Tier1 Retrain pending Colab)",
        npz_data=npz_data,
        cls_case_prob=oof_ca_prob,
        cls_slice_prob=oof_sl_prob,
        cls_case_bin=oof_cls_ca_bin,
        cls_slice_bin=oof_cls_sl_bin,
        seg_case_bin=oof_seg_ca_bin,
        seg_slice_bin=oof_seg_sl_bin,
        seg_case_vol_ml=oof_seg_vol_ml,
        baseline_whole_dice=baseline_whole_dice,
        notes="0-GPU Meta-Stacking feasible on Phase-1 NPZ. Original Master Plan P3-GPU (SegResNetDS 2.5D Tier-1 retrain) requires Colab GPU.",
    )
    preds = {
        "cls_case_prob": oof_ca_prob,
        "cls_slice_prob": oof_sl_prob,
        "cls_case_bin": oof_cls_ca_bin,
        "cls_slice_bin": oof_cls_sl_bin,
        "seg_case_bin": oof_seg_ca_bin,
        "seg_slice_bin": oof_seg_sl_bin,
    }
    return rep, preds


def _row_for_comparison_table(rep: dict) -> dict[str, Any]:
    cls = rep["classification"]
    seg = rep["segmentation"]
    ca = rep["consistency_and_agreement"]
    ca_all = ca["case_level"]["all"]
    sl_val = ca["slice_level"]["bhsd_val"]
    sl_nb = ca["slice_level"]["nb80"]
    gates = rep["go_nogo_gates"]
    return {
        "method": rep["method_id"],
        "case_any_auroc": cls["any_ich_case_auroc"],
        "case_any_f1": cls["any_ich_case_f1"],
        "case_4sub_auroc": cls["case_4sub_macro_auroc"],
        "case_4sub_f1": cls["case_4sub_macro_f1"],
        "case_5sub_auroc": cls["case_5sub_macro_auroc"],
        "case_5sub_f1": cls["case_5sub_macro_f1"],
        "nb80_cls_spec": cls["nb80_cls_specificity"],
        "nb80_seg_spec": seg["nb80_seg_specificity"],
        "diseased_zeroed": seg["diseased_cases_zeroed"],
        "dice_est": seg["whole_ich_dice_est"],
        "case_exact_agree": ca_all["exact_all_labels_agreement_rate"],
        "case_macro_agree": ca_all["macro_agreement_rate"],
        "slice_agree_bhsd_val": sl_val["exact_all_labels_agreement_rate"],
        "slice_agree_nb80": sl_nb["exact_all_labels_agreement_rate"],
        "case_macro_kappa": ca_all["macro_cohens_kappa"],
        "case_disagree_rate": ca_all["exact_all_labels_disagreement_rate"],
        "all_required_passed": gates["all_required_passed"],
    }


def _pending_gpu_row(method_id: str) -> dict[str, Any]:
    return {
        "method": method_id,
        "case_any_auroc": None,
        "case_any_f1": None,
        "case_4sub_auroc": None,
        "case_4sub_f1": None,
        "case_5sub_auroc": None,
        "case_5sub_f1": None,
        "nb80_cls_spec": None,
        "nb80_seg_spec": None,
        "diseased_zeroed": None,
        "dice_est": None,
        "case_exact_agree": None,
        "case_macro_agree": None,
        "slice_agree_bhsd_val": None,
        "slice_agree_nb80": None,
        "case_macro_kappa": None,
        "case_disagree_rate": None,
        "all_required_passed": None,
    }


def run_benchmark(
    npz_path: Path,
    out_dir: Path,
    baseline_json_path: Path | None = None,
    n_splits: int = 5,
    seed: int = 2026,
) -> dict:
    """Execute full Phase 2A 0-GPU OOF benchmark (Baseline, P1, P2, P3-Offline) and save outputs."""
    npz_data = load_val_nb80_predictions_npz(npz_path)

    # Verify zero NaN/Inf on core arrays (s1/s2 logits may contain NaN only for single-stage models).
    for key in PREDS_NPZ_REQUIRED_KEYS:
        arr = npz_data[key]
        if np.issubdtype(arr.dtype, np.floating) and key not in ("cls_s1_slice_logits", "cls_s2_slice_logits"):
            if np.isnan(arr).any() or np.isinf(arr).any():
                raise ValueError(f"Non-finite values found in {key} of {npz_path}")

    base_case_ths = dict(DEFAULT_BASELINE_CASE_THS)
    base_slice_ths = dict(DEFAULT_BASELINE_SLICE_THS)
    baseline_whole_dice: float | None = None
    if baseline_json_path is not None and baseline_json_path.exists():
        bj = json.loads(baseline_json_path.read_text(encoding="utf-8"))
        b2 = bj["baseline_2branch"]
        baseline_whole_dice = b2["group_a_whole_ich"]["diseased"]["dice"]["mean"]
        base_case_ths = {k: float(b2["group_c_classification"]["case_level"][k]["threshold"]) for k in CLS_LABEL_NAMES}
        base_slice_ths = {k: float(b2["group_c_classification"]["slice_level"][k]["threshold"]) for k in CLS_LABEL_NAMES}

    folds, fold_audit = build_patient_stratified_folds(
        npz_data["case_ids"], npz_data["is_nb80"], n_splits=n_splits, seed=seed
    )

    rep_base = run_baseline_reference(npz_data, base_case_ths, base_slice_ths, baseline_whole_dice)
    rep_p1, preds_p1 = run_p1_calibrated_late_fusion_oof(npz_data, folds, baseline_whole_dice)
    rep_p2, preds_p2 = run_p2_direction_a_sync_gate_oof(npz_data, folds, baseline_whole_dice)
    rep_p3, preds_p3 = run_p3_offline_meta_stacking_oof(npz_data, folds, seed=seed, baseline_whole_dice=baseline_whole_dice)

    table_rows = [
        _row_for_comparison_table(rep_base),
        _row_for_comparison_table(rep_p1),
        _row_for_comparison_table(rep_p2),
        _row_for_comparison_table(rep_p3),
        _pending_gpu_row("P4 (Cho Colab GPU)"),
        _pending_gpu_row("P5 (Cho Colab GPU)"),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_npz": str(npz_path),
        "source_baseline_json": None if baseline_json_path is None else str(baseline_json_path),
        "cv_audit": fold_audit,
        "methods": {
            "Baseline": rep_base,
            "P1": rep_p1,
            "P2": rep_p2,
            "P3_Offline": rep_p3,
            "P4": {"status": "pending_colab_gpu"},
            "P5": {"status": "pending_colab_gpu"},
        },
        "comparison_table": table_rows,
    }
    (out_dir / "phase2a_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    # Save CSV comparison table.
    fieldnames = list(table_rows[0].keys())
    with (out_dir / "phase2a_comparison_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(table_rows)

    # Save Markdown comparison table.
    def _fmt(v: Any) -> str:
        if v is None:
            return "TBD (Colab)"
        if isinstance(v, bool):
            return "PASS" if v else "FAIL"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    md_lines = [
        "| Method | Any AUROC / F1 | 4-Sub AUROC / F1 | 5-Sub AUROC / F1 | NB80 Cls Spec | NB80 Seg Spec | Dis. Zeroed | Case Agree (Exact) | Slice Agree (Val / NB80) | Case Kappa | Case Disagree | Go/No-Go |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in table_rows:
        md_lines.append(
            f"| {r['method']} | {_fmt(r['case_any_auroc'])} / {_fmt(r['case_any_f1'])} | "
            f"{_fmt(r['case_4sub_auroc'])} / {_fmt(r['case_4sub_f1'])} | "
            f"{_fmt(r['case_5sub_auroc'])} / {_fmt(r['case_5sub_f1'])} | "
            f"{_fmt(r['nb80_cls_spec'])} | {_fmt(r['nb80_seg_spec'])} | {_fmt(r['diseased_zeroed'])} | "
            f"{_fmt(r['case_exact_agree'])} | {_fmt(r['slice_agree_bhsd_val'])} / {_fmt(r['slice_agree_nb80'])} | "
            f"{_fmt(r['case_macro_kappa'])} | {_fmt(r['case_disagree_rate'])} | {_fmt(r['all_required_passed'])} |"
        )
    (out_dir / "phase2a_comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Save compact OOF prediction bundles outside repo.
    for tag, pred_dict in (("p1", preds_p1), ("p2", preds_p2), ("p3_offline", preds_p3)):
        np.savez_compressed(out_dir / f"oof_predictions_{tag}.npz", case_ids=npz_data["case_ids"], **pred_dict)

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2A 0-GPU OOF 5-Fold CV Benchmark for P1, P2, P3-Offline.")
    parser.add_argument("--npz", type=Path, required=True, help="Path to real Phase-1 val_nb80_preds.npz.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory (outside git repo).")
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Optional step3b1_baseline_val_plus_nb80_new.json for exact baseline Dice & locked thresholds.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    summary = run_benchmark(
        npz_path=args.npz,
        out_dir=args.out_dir,
        baseline_json_path=args.baseline_json,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    print((args.out_dir / "phase2a_comparison_table.md").read_text(encoding="utf-8"))
    print(f"Wrote outputs to {args.out_dir} (cv zero_patient_overlap={summary['cv_audit']['zero_patient_overlap_all_folds']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
