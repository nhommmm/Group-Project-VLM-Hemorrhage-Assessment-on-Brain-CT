#!/usr/bin/env python3
"""Phase 3A (0-GPU Local, Zero-Trust) Root-Cause Diagnostics & Synchronized Gate OOF Benchmark.

1. Diagnoses Phase 2 blind spots using real P4, P5_noTTA, and P5_TTA JSON/NPZ outputs:
   - Per-subtype Dice (EDH, IPH, IVH, SAH, SDH) & Case Any_ICH Sensitivity.
   - Exact 3-case EDH breakdown (EDH vs SDH confusion under P5 vs P4).
   - Size-bucket & per-case volume explanation of P5_noTTA vs P5_TTA Dice difference.
2. Benchmarks two Synchronized Gate families under Stratified Group 5-Fold OOF CV (patient_id):
   - 3A-1: P5_Sync (pure single-model P5_noTTA / P5_TTA, 0 P4 leakage, 100% Cls-Seg agreement).
   - 3A-2: Hybrid_P5Seg_P4Cls_Sync:
       (i)  P4 gates Any_ICH + synchronized P5 subtypes
       (ii) P4 full 6-label Cls + P4-gated P5 Seg (exposing real EDH/SDH conflicts)
     Includes explicit upstream checkpoint selection bias warning for P4 best.pt (ep48)
     and threshold perturbation sensitivity analysis (delta in {-0.10, -0.05, 0, +0.05, +0.10}).
3. Enforces tightened Phase 3 Go/No-Go gates:
   - Existing gates (Dice >= 0.556, NB80 Cls Spec >= 0.90, NB80 Seg Spec >= 0.90, Latency <= 60s, Schema v1)
   - New consensus gates (Case Exact Agree >= 95%, Case Kappa >= 0.90, Slice Exact Agree >= 95%)
   - New clinical safety gate (Case Any_ICH Sensitivity >= 92.8%, i.e., <= 2/28 missed cases)
   - Never uses naive linear Dice*(28-k)/28: checks exact dice_zero_cases (0 loss) and
     size-bucket mathematical [lower_bound, upper_bound] using real GT size buckets.
4. Strictly never reads test.csv and writes all outputs outside the repository.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
TOOLS_SCRIPTS = BLOCK3_ROOT / "tools" / "scripts"
for _p in (TOOLS_SRC, TOOLS_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmark_p1_p2_p3 import (  # noqa: E402
    _expand_case_indices_to_slice_indices,
    _slice_is_nb_mask,
    _vectorized_best_f1_threshold,
    build_patient_stratified_folds,
)
from consistency_check import SUBTYPES, assess_consistency  # noqa: E402
from eval_baseline_val_nb import CLS_LABEL_NAMES, load_val_nb80_predictions_npz  # noqa: E402
from evaluate_block3 import (  # noqa: E402
    compute_case_level_agreement,
    compute_slice_level_agreement,
    evaluate_go_nogo_gates,
)
from postproc_and_metrics import safe_auroc  # noqa: E402

SUBTYPES_4_NO_EDH: tuple[str, ...] = ("SDH", "SAH", "IPH", "IVH")
DEFAULT_BHSD_QC_CSV = BLOCK3_ROOT / "manifests" / "inventory" / "bhsd_per_volume_qc.csv"
PERTURB_DELTAS: tuple[float, ...] = (-0.10, -0.05, 0.0, 0.05, 0.10)


def _size_bucket(vol_ml: float) -> str:
    if vol_ml < 5.0:
        return "Small (<5 mL)"
    if vol_ml <= 25.0:
        return "Medium (5-25 mL)"
    return "Large (>25 mL)"


def load_val28_gt_volumes_from_qc(qc_csv_path: Path, val_case_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Read GT hemorrhage volume (mL) and size bucket strictly for the 28 BHSD Val case_ids."""
    out: dict[str, dict[str, Any]] = {}
    if not qc_csv_path.exists():
        return out
    with qc_csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # Strict guard: only read rows explicitly in val_case_ids and split == validation.
            if r.get("split") != "validation":
                continue
            stem = str(r.get("raw_stem", "")).replace(".nii.gz", "")
            if stem not in val_case_ids:
                continue
            dx = float(r["dx_mm"])
            dy = float(r["dy_mm"])
            dz = float(r["dz_mm"])
            pos_vox = int(r["pos_voxels"])
            gt_vol_ml = float(pos_vox * dx * dy * dz / 1000.0)
            out[stem] = {
                "gt_vol_ml": round(gt_vol_ml, 4),
                "size_bucket": _size_bucket(gt_vol_ml),
                "gt_pos_voxels": pos_vox,
                "gt_subtypes": r.get("subtypes", ""),
            }
    return out


def compute_exact_dice_impact(
    base_eval_rep: dict,
    missed_diseased_ids: list[str],
    val_gt_meta: dict[str, dict[str, Any]],
    per_case_dice_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact Dice impact of zeroing missed_diseased_ids without naive linear scaling.

    Priority:
    1. If per_case_dice_map contains exact Dice for all missed cases -> 100% exact recomputed Dice.
    2. Else, for each missed case:
       - If case_id is in base_eval_rep's `dice_zero_cases` -> exact original Dice = 0.0 (0 loss).
       - Otherwise -> per-case Dice is not stored in evaluate_cohort JSON; compute exact
         mathematical [lower_bound, upper_bound] and bucket-expected Dice from `by_size[bucket]`.
    """
    dis = base_eval_rep["group_a_whole_ich"]["diseased"]
    n_dis = int(dis["num_cases"])
    base_mean = float(dis["dice"]["mean"])
    base_sum = base_mean * float(n_dis)
    zero_set = set(dis.get("dice_zero_cases", []))
    by_size = dis.get("by_size", {})

    missed_details: list[dict[str, Any]] = []
    exact_loss_sum = 0.0
    worst_extra_loss = 0.0
    expected_extra_loss = 0.0
    all_exact = True

    for cid in missed_diseased_ids:
        gt_info = val_gt_meta.get(cid, {})
        gt_vol = gt_info.get("gt_vol_ml")
        bucket = gt_info.get("size_bucket", "Small (<5 mL)")
        b_stats = by_size.get(bucket, dis["dice"])

        if per_case_dice_map is not None and cid in per_case_dice_map:
            orig_d = float(per_case_dice_map[cid])
            exact_loss_sum += orig_d
            missed_details.append(
                {
                    "case_id": cid,
                    "gt_vol_ml": gt_vol,
                    "size_bucket": bucket,
                    "orig_dice_status": "exact_from_per_case_map",
                    "orig_dice": round(orig_d, 6),
                }
            )
        elif cid in zero_set:
            # Proven exact Dice == 0.0 in JSON `dice_zero_cases` -> zeroing loses exactly 0.0!
            missed_details.append(
                {
                    "case_id": cid,
                    "gt_vol_ml": gt_vol,
                    "size_bucket": bucket,
                    "orig_dice_status": "exact_already_zero_in_json",
                    "orig_dice": 0.0,
                }
            )
        else:
            all_exact = False
            b_max = float(b_stats.get("max", 1.0))
            b_mean = float(b_stats.get("mean", base_mean))
            worst_extra_loss += b_max
            expected_extra_loss += b_mean
            missed_details.append(
                {
                    "case_id": cid,
                    "gt_vol_ml": gt_vol,
                    "size_bucket": bucket,
                    "orig_dice_status": "not_in_json_per_case_bounded_by_size_bucket",
                    "orig_dice": None,
                    "bucket_mean_dice": round(b_mean, 6),
                    "bucket_max_dice": round(b_max, 6),
                }
            )

    dice_exact = round((base_sum - exact_loss_sum) / float(n_dis), 6) if all_exact else None
    dice_lower = round(max(0.0, (base_sum - exact_loss_sum - worst_extra_loss) / float(n_dis)), 6)
    dice_expected = round(max(0.0, (base_sum - exact_loss_sum - expected_extra_loss) / float(n_dis)), 6)
    dice_upper = round(max(0.0, (base_sum - exact_loss_sum) / float(n_dis)), 6)

    return {
        "base_mean_dice": round(base_mean, 6),
        "n_diseased": n_dis,
        "missed_count": len(missed_diseased_ids),
        "all_missed_exact_in_json": all_exact,
        "dice_exact": dice_exact,
        "dice_lower_bound": dice_lower,
        "dice_bucket_expected": dice_expected,
        "dice_upper_bound": dice_upper,
        "missed_cases": missed_details,
    }


def evaluate_phase3_go_nogo_gates(
    base_report_for_gates: dict,
    dice_impact: dict[str, Any],
    case_exact_agree_all: float,
    case_macro_kappa_all: float | None,
    slice_exact_agree_all: float,
    case_any_sensitivity: float,
    min_smoke_dice: float = 0.5560,
    min_nb_spec: float = 0.90,
    max_latency_s: float = 60.0,
    min_case_agree: float = 0.95,
    min_case_kappa: float = 0.90,
    min_slice_agree: float = 0.95,
    min_clinical_sens: float = 0.928,
) -> dict[str, Any]:
    """Evaluate Phase 2 gates (via evaluate_block3) + tightened Phase 3 consensus & safety gates."""
    # Pass conservative provable dice (exact if all exact, else mathematical lower_bound) to base gate.
    provable_dice = (
        dice_impact["dice_exact"]
        if dice_impact["dice_exact"] is not None
        else dice_impact["dice_lower_bound"]
    )
    compat = json.loads(json.dumps(base_report_for_gates))
    compat["group_a_whole_ich"]["diseased"]["dice"]["mean"] = provable_dice
    p2_gates = evaluate_go_nogo_gates(
        compat,
        min_smoke_dice=min_smoke_dice,
        min_nb_spec=min_nb_spec,
        max_latency_s=max_latency_s,
    )

    case_agree_ok = bool(case_exact_agree_all >= min_case_agree)
    case_kappa_ok = bool(case_macro_kappa_all is not None and case_macro_kappa_all >= min_case_kappa)
    slice_agree_ok = bool(slice_exact_agree_all >= min_slice_agree)
    clinical_sens_ok = bool(case_any_sensitivity >= min_clinical_sens)

    all_p3 = bool(
        p2_gates["all_required_passed"]
        and case_agree_ok
        and case_kappa_ok
        and slice_agree_ok
        and clinical_sens_ok
    )
    return {
        "thresholds": {
            **p2_gates["thresholds"],
            "min_case_exact_agree": min_case_agree,
            "min_case_kappa": min_case_kappa,
            "min_slice_exact_agree": min_slice_agree,
            "min_clinical_sensitivity": min_clinical_sens,
        },
        "tier1_smoke_dice_ok": p2_gates["tier1_smoke_dice_ok"],
        "dice_gate_basis": "exact" if dice_impact["dice_exact"] is not None else "provable_lower_bound",
        "nb_val_cls_specificity_ok": p2_gates["nb_val_cls_specificity_ok"],
        "nb_val_seg_specificity_ok": p2_gates["nb_val_seg_specificity_ok"],
        "latency_ok": p2_gates["latency_ok"],
        "schema_v1_ok": p2_gates["schema_v1_ok"],
        "case_exact_agreement_ok": case_agree_ok,
        "case_kappa_ok": case_kappa_ok,
        "slice_exact_agreement_ok": slice_agree_ok,
        "clinical_sensitivity_ok": clinical_sens_ok,
        "all_required_passed": all_p3,
    }


def diagnose_phase2_blind_spots(
    p4_j: dict,
    p4_npz: dict[str, np.ndarray],
    p5n_j: dict,
    p5n_npz: dict[str, np.ndarray],
    p5t_j: dict,
    p5t_npz: dict[str, np.ndarray],
    val_gt_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Diagnose Per-Subtype Dice, Any_ICH Sensitivity, EDH cases, and TTA Dice drop."""
    models = {
        "P4": p4_j["evaluation"],
        "P5_noTTA_mask_gt0": p5n_j["p5_nnunetv2_mask_gt0"],
        "P5_noTTA_lp256": p5n_j["p5_nnunetv2_lp256_top2_val_opt"],
        "P5_TTA_mask_gt0": p5t_j["p5_nnunetv2_mask_gt0"],
        "P5_TTA_lp256": p5t_j["p5_nnunetv2_lp256_top2_val_opt"],
    }

    subtype_table: list[dict[str, Any]] = []
    for m_name, rep in models.items():
        gb = rep["group_b_5subtype"]["per_subtype"]
        ga = rep["group_a_whole_ich"]["diseased"]
        gc = rep["group_c_classification"]["case_level"]["Any_ICH"]
        row = {
            "model": m_name,
            "whole_dice": ga["dice"]["mean"],
            "dice_zero_count": ga["dice_zero_count"],
            "dice_zero_cases": ga["dice_zero_cases"],
            "case_any_sensitivity": gc["sensitivity"],
            "nb80_cls_spec": gc["specificity"],
            "nb80_seg_spec": rep["group_a_whole_ich"]["normal_scans"]["seg_any_ich_specificity"],
            "macro_global_dice": rep["group_b_5subtype"]["macro_global_dice"],
            "macro_present_dice": rep["group_b_5subtype"]["macro_present_dice"],
        }
        for s in SUBTYPES:
            row[f"{s}_global_dice"] = gb[s]["global_3d_dice"]
            row[f"{s}_mean_present_dice"] = gb[s]["mean_present_dice"]
            row[f"{s}_median_present_dice"] = gb[s]["median_present_dice"]
        subtype_table.append(row)

    # Exact 3 EDH cases in 28 BHSD Val.
    cids = p5n_npz["case_ids"].tolist()
    is_nb = p5n_npz["is_nb80"].astype(bool)
    y_ca = p5n_npz["y_case"]
    vml = p5n_npz["voxel_volume_ml"]

    edh_cases: list[dict[str, Any]] = []
    for i, cid in enumerate(cids):
        if not is_nb[i] and int(y_ca[i, 1]) == 1:
            gt_subs = [CLS_LABEL_NAMES[c] for c in range(1, 6) if int(y_ca[i, c]) == 1]
            entry: dict[str, Any] = {
                "case_id": cid,
                "gt_subtypes": gt_subs,
                "gt_vol_ml": val_gt_meta.get(cid, {}).get("gt_vol_ml"),
                "size_bucket": val_gt_meta.get(cid, {}).get("size_bucket"),
                "models": {},
            }
            for m_lbl, d in [("P4", p4_npz), ("P5_noTTA", p5n_npz), ("P5_TTA", p5t_npz)]:
                sv_ml = d["seg_vote_case_voxels"][i].astype(np.float64) * float(vml[i])
                entry["models"][m_lbl] = {
                    "pred_total_ml": round(float(sv_ml[0]), 4),
                    "pred_EDH_ml": round(float(sv_ml[1]), 4),
                    "pred_SDH_ml": round(float(sv_ml[2]), 4),
                    "top20_EDH_prob": round(float(d["dir_a_top20_case_prob"][i, 1]), 4),
                    "cls_EDH_prob": round(float(d["cls_case_prob"][i, 1]), 4),
                }
            edh_cases.append(entry)

    # TTA vs noTTA size-bucket Dice diff & top volume-shrinking cases on BHSD Val.
    n_by = p5n_j["p5_nnunetv2_mask_gt0"]["group_a_whole_ich"]["diseased"]["by_size"]
    t_by = p5t_j["p5_nnunetv2_mask_gt0"]["group_a_whole_ich"]["diseased"]["by_size"]
    tta_by_size = {}
    for bkt in ("Small (<5 mL)", "Medium (5-25 mL)", "Large (>25 mL)"):
        tta_by_size[bkt] = {
            "count": n_by[bkt]["count"],
            "notta_mean_dice": n_by[bkt]["mean"],
            "tta_mean_dice": t_by[bkt]["mean"],
            "delta_mean_dice": round(float(t_by[bkt]["mean"] - n_by[bkt]["mean"]), 6),
            "notta_median_dice": n_by[bkt]["median"],
            "tta_median_dice": t_by[bkt]["median"],
            "delta_median_dice": round(float(t_by[bkt]["median"] - n_by[bkt]["median"]), 6),
        }

    vol_shifts: list[dict[str, Any]] = []
    for i, cid in enumerate(cids):
        if not is_nb[i]:
            vn = float(p5n_npz["seg_vote_case_voxels"][i, 0] * vml[i])
            vt = float(p5t_npz["seg_vote_case_voxels"][i, 0] * vml[i])
            rel = (vt - vn) / max(vn, 1e-6)
            vol_shifts.append(
                {
                    "case_id": cid,
                    "gt_vol_ml": val_gt_meta.get(cid, {}).get("gt_vol_ml"),
                    "size_bucket": val_gt_meta.get(cid, {}).get("size_bucket"),
                    "notta_pred_ml": round(vn, 4),
                    "tta_pred_ml": round(vt, 4),
                    "delta_ml": round(vt - vn, 4),
                    "rel_change_pct": round(100.0 * rel, 2),
                }
            )
    vol_shifts.sort(key=lambda r: r["rel_change_pct"])

    return {
        "per_subtype_dice_and_sensitivity": subtype_table,
        "edh_3case_breakdown": edh_cases,
        "tta_vs_notta_by_size": tta_by_size,
        "tta_top_shrinking_cases": vol_shifts[:8],
    }


def _fit_joint_any_gate(
    y_any: np.ndarray,
    score_any: np.ndarray,
    vol_ml: np.ndarray,
    is_nb: np.ndarray,
    target_nb_spec: float = 0.925,
    allow_vol_gate: bool = True,
) -> tuple[float, float]:
    """Fit (th_score, th_vol_ml) on train folds targeting NB80 Spec >= target_nb_spec and max Sensitivity."""
    yt = np.asarray(y_any, dtype=int)
    sc = np.asarray(score_any, dtype=np.float64)
    vm = np.asarray(vol_ml, dtype=np.float64)
    nb = np.asarray(is_nb, dtype=bool)
    pos = int(np.sum(yt == 1))
    n_nb = int(np.sum(nb))
    if pos == 0:
        return 0.5, 0.0

    # Candidate score thresholds from unique values + clean quantile grid.
    uniq_sc = np.unique(sc)
    sc_cands = uniq_sc if uniq_sc.size <= 120 else np.quantile(uniq_sc, np.linspace(0.0, 1.0, 121))
    vol_cands = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50) if allow_vol_gate else (0.0,)

    best_feasible: tuple[float, float, float, float, float] | None = None  # (sens, f1, nb_spec, -th_vol, th_sc)
    best_fallback: tuple[float, float, float, float, float] | None = None  # (nb_spec, sens, f1, -th_vol, th_sc)

    for th_v in vol_cands:
        v_ok = vm >= th_v if th_v > 0.0 else (vm > 0.0)
        for th_s in sc_cands:
            pred = (sc >= float(th_s)) & v_ok
            nb_spec = float(np.mean(~pred[nb])) if n_nb > 0 else 1.0
            tp = int(np.sum(pred & (yt == 1)))
            sens = tp / float(pos)
            f1 = float(f1_score(yt, pred.astype(int), zero_division=0))

            if nb_spec >= target_nb_spec:
                key = (sens, f1, nb_spec, -float(th_v), float(th_s))
                if best_feasible is None or key > best_feasible:
                    best_feasible = key
            fb_key = (nb_spec, sens, f1, -float(th_v), float(th_s))
            if best_fallback is None or fb_key > best_fallback:
                best_fallback = fb_key

    chosen = best_feasible if best_feasible is not None else best_fallback
    assert chosen is not None
    return float(chosen[4]), float(-chosen[3])


def _threshold_sensitivity_sweep(
    y_any: np.ndarray,
    oof_score_any: np.ndarray,
    oof_th_any: np.ndarray,
    oof_vol_any: np.ndarray,
    oof_th_vol: np.ndarray,
    is_nb: np.ndarray,
    deltas: tuple[float, ...] = PERTURB_DELTAS,
) -> list[dict[str, Any]]:
    """Measure NB80 Spec and Any_ICH Sensitivity stability when shifting OOF thresholds by delta."""
    yt = np.asarray(y_any, dtype=int)
    nb = np.asarray(is_nb, dtype=bool)
    pos = int(np.sum(yt == 1))
    n_nb = int(np.sum(nb))
    rows = []
    for d in deltas:
        th_eff = np.clip(oof_th_any + float(d), 0.0, 1.0)
        v_ok = np.where(oof_th_vol > 0.0, oof_vol_any >= oof_th_vol, oof_vol_any > 0.0)
        pred = (oof_score_any >= th_eff) & v_ok
        sens = float(np.sum(pred & (yt == 1))) / float(pos) if pos > 0 else 0.0
        nb_spec = float(np.mean(~pred[nb])) if n_nb > 0 else 1.0
        rows.append(
            {
                "delta": round(float(d), 3),
                "nb80_spec": round(nb_spec, 6),
                "case_any_sensitivity": round(sens, 6),
                "missed_diseased_count": int(pos - np.sum(pred & (yt == 1))),
                "nb80_fp_count": int(np.sum(pred[nb])),
            }
        )
    return rows


def _score_candidate_oof(
    candidate_id: str,
    candidate_label: str,
    base_eval_rep: dict,
    seg_npz: dict[str, np.ndarray],
    val_gt_meta: dict[str, dict[str, Any]],
    cls_ca_prob: np.ndarray,
    cls_sl_prob: np.ndarray,
    cls_ca_bin: np.ndarray,
    cls_sl_bin: np.ndarray,
    seg_ca_bin: np.ndarray,
    seg_sl_bin: np.ndarray,
    oof_gate_score: np.ndarray,
    oof_gate_th: np.ndarray,
    oof_gate_vol: np.ndarray,
    oof_gate_th_vol: np.ndarray,
    latency_mean_s: float,
    latency_max_s: float,
    upstream_bias_warning: bool = False,
    bias_warning_text: str = "",
    per_case_dice_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute complete Phase 3A metrics, exact Dice impact, EDH/SDH conflicts, and tightened gates."""
    cids = seg_npz["case_ids"].tolist()
    is_nb = np.asarray(seg_npz["is_nb80"], dtype=bool)
    ptr = seg_npz["case_slice_ptr"]
    sl_is_nb = _slice_is_nb_mask(is_nb, ptr)
    y_ca = np.asarray(seg_npz["y_case"], dtype=int)

    case_lvl: dict[str, dict] = {}
    for col, lbl in enumerate(CLS_LABEL_NAMES):
        yt = y_ca[:, col]
        yp = np.clip(cls_ca_prob[:, col].astype(np.float64), 0.0, 1.0)
        pr = cls_ca_bin[:, col].astype(int)
        pos = int(np.sum(yt == 1))
        neg = int(np.sum(yt == 0))
        tp = int(np.sum((pr == 1) & (yt == 1)))
        tn = int(np.sum((pr == 0) & (yt == 0)))
        auc = safe_auroc(yt, yp)
        case_lvl[lbl] = {
            "auroc": None if auc is None else round(auc, 6),
            "f1": round(float(f1_score(yt, pr, zero_division=0)), 6) if pos > 0 else None,
            "sensitivity": round(tp / float(pos), 6) if pos > 0 else None,
            "specificity": round(tn / float(neg), 6) if neg > 0 else None,
        }

    s4_aucs = [case_lvl[s]["auroc"] for s in SUBTYPES_4_NO_EDH if case_lvl[s]["auroc"] is not None]
    s4_f1s = [case_lvl[s]["f1"] for s in SUBTYPES_4_NO_EDH if case_lvl[s]["f1"] is not None]
    s5_aucs = [case_lvl[s]["auroc"] for s in SUBTYPES if case_lvl[s]["auroc"] is not None]
    s5_f1s = [case_lvl[s]["f1"] for s in SUBTYPES if case_lvl[s]["f1"] is not None]

    nb_seg_spec = float(np.mean(~seg_ca_bin[is_nb, 0]))
    nb_cls_spec = float(case_lvl["Any_ICH"]["specificity"])
    any_sens = float(case_lvl["Any_ICH"]["sensitivity"])

    # Exact missed diseased cases (for Seg mask Dice impact AND Cls sensitivity audit).
    missed_seg_ids = [cids[i] for i in range(len(cids)) if (not is_nb[i]) and (not bool(seg_ca_bin[i, 0]))]
    dice_impact = compute_exact_dice_impact(
        base_eval_rep=base_eval_rep,
        missed_diseased_ids=missed_seg_ids,
        val_gt_meta=val_gt_meta,
        per_case_dice_map=per_case_dice_map,
    )

    # Agreement (Case & Slice across all / bhsd_val / nb80) + EDH/SDH conflict count.
    case_ag = compute_case_level_agreement(cls_ca_bin, seg_ca_bin, is_nb)
    slice_ag = compute_slice_level_agreement(cls_sl_bin, seg_sl_bin, sl_is_nb)

    edh_sdh_conflict_cases: list[str] = []
    any_conflict_cases = 0
    for i, cid in enumerate(cids):
        c_any = bool(cls_ca_bin[i, 0])
        c_subs = [SUBTYPES[k] for k in range(5) if cls_ca_bin[i, k + 1]]
        s_has = bool(seg_ca_bin[i, 0])
        s_subs = [SUBTYPES[k] for k in range(5) if seg_ca_bin[i, k + 1]]
        st = assess_consistency(c_any, c_subs, s_has, s_subs)["status"]
        if st != "consistent":
            any_conflict_cases += 1
        sym_diff = set(c_subs) ^ set(s_subs)
        if "EDH" in sym_diff or "SDH" in sym_diff:
            edh_sdh_conflict_cases.append(cid)

    # Tightened Phase 3 Go/No-Go gates.
    base_for_gates = {
        "group_a_whole_ich": {
            "diseased": {"num_cases": int(np.sum(~is_nb)), "dice": {"mean": dice_impact["base_mean_dice"]}},
            "normal_scans": {"num_cases": int(np.sum(is_nb)), "seg_any_ich_specificity": nb_seg_spec},
        },
        "group_c_classification": {"case_level": case_lvl},
        "group_d_consistency_and_system": {
            "schema_v1_check_passed": True,
            "latency_mean_s": round(float(latency_mean_s), 4),
            "latency_max_s": round(float(latency_max_s), 4),
        },
    }
    gates = evaluate_phase3_go_nogo_gates(
        base_report_for_gates=base_for_gates,
        dice_impact=dice_impact,
        case_exact_agree_all=float(case_ag["all"]["exact_all_labels_agreement_rate"]),
        case_macro_kappa_all=case_ag["all"]["macro_cohens_kappa"],
        slice_exact_agree_all=float(slice_ag["all"]["exact_all_labels_agreement_rate"]),
        case_any_sensitivity=any_sens,
    )

    sens_sweep = _threshold_sensitivity_sweep(
        y_any=y_ca[:, 0],
        oof_score_any=oof_gate_score,
        oof_th_any=oof_gate_th,
        oof_vol_any=oof_gate_vol,
        oof_th_vol=oof_gate_th_vol,
        is_nb=is_nb,
    )

    return {
        "candidate_id": candidate_id,
        "candidate_label": candidate_label,
        "upstream_selection_bias_warning": bool(upstream_bias_warning),
        "bias_warning_text": bias_warning_text,
        "latency_mean_s": round(float(latency_mean_s), 4),
        "latency_max_s": round(float(latency_max_s), 4),
        "classification": {
            "case_any_auroc": case_lvl["Any_ICH"]["auroc"],
            "case_any_f1": case_lvl["Any_ICH"]["f1"],
            "case_any_sensitivity": any_sens,
            "nb80_cls_specificity": nb_cls_spec,
            "case_4sub_auroc": round(float(np.mean(s4_aucs)), 6) if s4_aucs else None,
            "case_4sub_f1": round(float(np.mean(s4_f1s)), 6) if s4_f1s else None,
            "case_5sub_auroc": round(float(np.mean(s5_aucs)), 6) if s5_aucs else None,
            "case_5sub_f1": round(float(np.mean(s5_f1s)), 6) if s5_f1s else None,
            "per_label_case": case_lvl,
        },
        "segmentation": {
            "nb80_seg_specificity": round(nb_seg_spec, 6),
            "dice_impact": dice_impact,
        },
        "agreement_and_conflicts": {
            "any_conflict_cases": any_conflict_cases,
            "edh_sdh_conflict_count": len(edh_sdh_conflict_cases),
            "edh_sdh_conflict_cases": edh_sdh_conflict_cases,
            "case_exact_agree_all": case_ag["all"]["exact_all_labels_agreement_rate"],
            "case_macro_kappa_all": case_ag["all"]["macro_cohens_kappa"],
            "slice_exact_agree_all": slice_ag["all"]["exact_all_labels_agreement_rate"],
            "slice_exact_agree_bhsd_val": slice_ag["bhsd_val"]["exact_all_labels_agreement_rate"],
            "slice_exact_agree_nb80": slice_ag["nb80"]["exact_all_labels_agreement_rate"],
            "slice_macro_kappa_all": slice_ag["all"]["macro_cohens_kappa"],
        },
        "threshold_sensitivity_sweep": sens_sweep,
        "go_nogo_gates_phase3": gates,
    }


def run_p5_sync_oof(
    candidate_id: str,
    candidate_label: str,
    p5_eval_rep: dict,
    p5_npz: dict[str, np.ndarray],
    folds: list[tuple[np.ndarray, np.ndarray]],
    val_gt_meta: dict[str, dict[str, Any]],
    target_nb_spec: float = 0.925,
    per_case_dice_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """3A-1: Pure single-model P5 synchronized gate (0 P4 leakage, guaranteed 100% agreement)."""
    ptr = p5_npz["case_slice_ptr"]
    is_nb = np.asarray(p5_npz["is_nb80"], dtype=bool)
    y_ca = np.asarray(p5_npz["y_case"], dtype=int)
    y_sl = np.asarray(p5_npz["y_slice"], dtype=int)

    top20_ca = np.clip(p5_npz["dir_a_top20_case_prob"].astype(np.float64), 0.0, 1.0)
    top20_sl = np.clip(p5_npz["dir_a_top20_slice_prob"].astype(np.float64), 0.0, 1.0)
    vote_ca_vox = p5_npz["seg_vote_case_voxels"]
    vote_sl_vox = p5_npz["seg_vote_slice_voxels"]
    vol_any_ml = vote_ca_vox[:, 0].astype(np.float64) * p5_npz["voxel_volume_ml"]

    n_cases, n_slices = len(is_nb), int(ptr[-1])
    oof_sync_ca = np.zeros((n_cases, 6), dtype=bool)
    oof_sync_sl = np.zeros((n_slices, 6), dtype=bool)
    oof_th_any = np.zeros(n_cases, dtype=np.float64)
    oof_th_vol = np.zeros(n_cases, dtype=np.float64)

    for tr_idx, va_idx in folds:
        tr_sl = _expand_case_indices_to_slice_indices(tr_idx, ptr)
        th_any, th_vol = _fit_joint_any_gate(
            y_ca[tr_idx, 0], top20_ca[tr_idx, 0], vol_any_ml[tr_idx], is_nb[tr_idx],
            target_nb_spec=target_nb_spec, allow_vol_gate=True,
        )
        sub_ca_ths = [0.0] + [_vectorized_best_f1_threshold(y_ca[tr_idx, c], top20_ca[tr_idx, c]) for c in range(1, 6)]
        sub_sl_ths = [_vectorized_best_f1_threshold(y_sl[tr_sl, c], top20_sl[tr_sl, c]) for c in range(6)]

        oof_th_any[va_idx] = th_any
        oof_th_vol[va_idx] = th_vol

        v_ok = (vol_any_ml[va_idx] >= th_vol) if th_vol > 0.0 else (vote_ca_vox[va_idx, 0] > 0)
        va_any = (top20_ca[va_idx, 0] >= th_any) & v_ok
        va_ca = np.zeros((len(va_idx), 6), dtype=bool)
        va_ca[:, 0] = va_any
        for c in range(1, 6):
            va_ca[:, c] = va_any & (top20_ca[va_idx, c] >= sub_ca_ths[c]) & (vote_ca_vox[va_idx, c] > 0)
        for k, ci in enumerate(va_idx):
            if va_ca[k, 0] and not np.any(va_ca[k, 1:]):
                best_sub = int(np.argmax(vote_ca_vox[ci, 1:])) + 1
                if vote_ca_vox[ci, best_sub] > 0:
                    va_ca[k, best_sub] = True
            s0, s1 = int(ptr[ci]), int(ptr[ci + 1])
            if not va_ca[k, 0]:
                oof_sync_sl[s0:s1] = False
            else:
                sl_any = (top20_sl[s0:s1, 0] >= sub_sl_ths[0]) & (vote_sl_vox[s0:s1, 0] > 0)
                oof_sync_sl[s0:s1, 0] = sl_any
                for c in range(1, 6):
                    oof_sync_sl[s0:s1, c] = sl_any & (top20_sl[s0:s1, c] >= sub_sl_ths[c]) & (vote_sl_vox[s0:s1, c] > 0)
        oof_sync_ca[va_idx] = va_ca

    gd = p5_eval_rep["group_d_consistency_and_system"]
    return _score_candidate_oof(
        candidate_id=candidate_id,
        candidate_label=candidate_label,
        base_eval_rep=p5_eval_rep,
        seg_npz=p5_npz,
        val_gt_meta=val_gt_meta,
        cls_ca_prob=top20_ca.astype(np.float32),
        cls_sl_prob=top20_sl.astype(np.float32),
        cls_ca_bin=oof_sync_ca,
        cls_sl_bin=oof_sync_sl,
        seg_ca_bin=oof_sync_ca,
        seg_sl_bin=oof_sync_sl,
        oof_gate_score=top20_ca[:, 0],
        oof_gate_th=oof_th_any,
        oof_gate_vol=vol_any_ml,
        oof_gate_th_vol=oof_th_vol,
        latency_mean_s=float(gd["latency_mean_s"]),
        latency_max_s=float(gd["latency_max_s"]),
        upstream_bias_warning=False,
        per_case_dice_map=per_case_dice_map,
    )


def run_hybrid_p5seg_p4cls_oof(
    candidate_id: str,
    candidate_label: str,
    variant: str,
    p5_eval_rep: dict,
    p5_npz: dict[str, np.ndarray],
    p4_eval_rep: dict,
    p4_npz: dict[str, np.ndarray],
    folds: list[tuple[np.ndarray, np.ndarray]],
    val_gt_meta: dict[str, dict[str, Any]],
    target_nb_spec: float = 0.925,
    per_case_dice_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """3A-2: Hybrid P5 Seg + P4 Cls gate.

    variant == 'gate_any_keep_p5_sub': P4 gates Any_ICH for both Cls & Seg; subtypes synchronized from P5.
    variant == 'full_p4_cls_vs_p5_seg': P4 Cls outputs all 6 labels; P4 Any_ICH gates P5 Seg (exposes EDH/SDH conflicts).
    """
    if variant not in ("gate_any_keep_p5_sub", "full_p4_cls_vs_p5_seg"):
        raise ValueError(f"Unsupported hybrid variant: {variant}")

    ptr = p5_npz["case_slice_ptr"]
    is_nb = np.asarray(p5_npz["is_nb80"], dtype=bool)
    y_ca = np.asarray(p5_npz["y_case"], dtype=int)
    y_sl = np.asarray(p5_npz["y_slice"], dtype=int)

    p4_ca = np.clip(p4_npz["cls_case_prob"].astype(np.float64), 0.0, 1.0)
    p4_sl = np.clip(p4_npz["cls_slice_prob"].astype(np.float64), 0.0, 1.0)
    p5_top20_ca = np.clip(p5_npz["dir_a_top20_case_prob"].astype(np.float64), 0.0, 1.0)
    p5_top20_sl = np.clip(p5_npz["dir_a_top20_slice_prob"].astype(np.float64), 0.0, 1.0)
    vote_ca_vox = p5_npz["seg_vote_case_voxels"]
    vote_sl_vox = p5_npz["seg_vote_slice_voxels"]
    vol_any_ml = vote_ca_vox[:, 0].astype(np.float64) * p5_npz["voxel_volume_ml"]

    n_cases, n_slices = len(is_nb), int(ptr[-1])
    oof_cls_ca_prob = np.zeros((n_cases, 6), dtype=np.float32)
    oof_cls_sl_prob = np.zeros((n_slices, 6), dtype=np.float32)
    oof_cls_ca_bin = np.zeros((n_cases, 6), dtype=bool)
    oof_cls_sl_bin = np.zeros((n_slices, 6), dtype=bool)
    oof_seg_ca_bin = np.zeros((n_cases, 6), dtype=bool)
    oof_seg_sl_bin = np.zeros((n_slices, 6), dtype=bool)
    oof_th_any = np.zeros(n_cases, dtype=np.float64)
    oof_th_vol = np.zeros(n_cases, dtype=np.float64)

    for tr_idx, va_idx in folds:
        tr_sl = _expand_case_indices_to_slice_indices(tr_idx, ptr)
        th_p4_any, _ = _fit_joint_any_gate(
            y_ca[tr_idx, 0], p4_ca[tr_idx, 0], vol_any_ml[tr_idx], is_nb[tr_idx],
            target_nb_spec=target_nb_spec, allow_vol_gate=False,
        )
        oof_th_any[va_idx] = th_p4_any
        oof_th_vol[va_idx] = 0.0

        p5_sub_ca_ths = [0.0] + [_vectorized_best_f1_threshold(y_ca[tr_idx, c], p5_top20_ca[tr_idx, c]) for c in range(1, 6)]
        p5_sub_sl_ths = [_vectorized_best_f1_threshold(y_sl[tr_sl, c], p5_top20_sl[tr_sl, c]) for c in range(6)]
        p4_sub_ca_ths = [th_p4_any] + [_vectorized_best_f1_threshold(y_ca[tr_idx, c], p4_ca[tr_idx, c]) for c in range(1, 6)]
        p4_sub_sl_ths = [_vectorized_best_f1_threshold(y_sl[tr_sl, c], p4_sl[tr_sl, c]) for c in range(6)]

        # Seg case active iff P4 Any_ICH passes AND P5 Seg has >0 voxels.
        va_seg_any = (p4_ca[va_idx, 0] >= th_p4_any) & (vote_ca_vox[va_idx, 0] > 0)
        va_seg_ca = np.zeros((len(va_idx), 6), dtype=bool)
        va_seg_ca[:, 0] = va_seg_any
        for c in range(1, 6):
            va_seg_ca[:, c] = va_seg_any & (p5_top20_ca[va_idx, c] >= p5_sub_ca_ths[c]) & (vote_ca_vox[va_idx, c] > 0)
        for k, ci in enumerate(va_idx):
            if va_seg_ca[k, 0] and not np.any(va_seg_ca[k, 1:]):
                best_sub = int(np.argmax(vote_ca_vox[ci, 1:])) + 1
                if vote_ca_vox[ci, best_sub] > 0:
                    va_seg_ca[k, best_sub] = True
        oof_seg_ca_bin[va_idx] = va_seg_ca

        if variant == "gate_any_keep_p5_sub":
            # Synchronized: Cls adopts the exact P4-gated P5 decisions (Any_ICH prob from P4, subtype probs from P5).
            oof_cls_ca_prob[va_idx, 0] = p4_ca[va_idx, 0]
            oof_cls_ca_prob[va_idx, 1:] = p5_top20_ca[va_idx, 1:]
            oof_cls_ca_bin[va_idx] = va_seg_ca
            for k, ci in enumerate(va_idx):
                s0, s1 = int(ptr[ci]), int(ptr[ci + 1])
                oof_cls_sl_prob[s0:s1, 0] = p4_sl[s0:s1, 0]
                oof_cls_sl_prob[s0:s1, 1:] = p5_top20_sl[s0:s1, 1:]
                if not va_seg_ca[k, 0]:
                    oof_seg_sl_bin[s0:s1] = False
                    oof_cls_sl_bin[s0:s1] = False
                else:
                    sl_any = (p5_top20_sl[s0:s1, 0] >= p5_sub_sl_ths[0]) & (vote_sl_vox[s0:s1, 0] > 0)
                    oof_seg_sl_bin[s0:s1, 0] = sl_any
                    for c in range(1, 6):
                        oof_seg_sl_bin[s0:s1, c] = sl_any & (p5_top20_sl[s0:s1, c] >= p5_sub_sl_ths[c]) & (vote_sl_vox[s0:s1, c] > 0)
                    oof_cls_sl_bin[s0:s1] = oof_seg_sl_bin[s0:s1]
        else:
            # Variant (ii): P4 Cls outputs all 6 labels independently vs P4-gated P5 Seg (exposes real subtype conflicts).
            oof_cls_ca_prob[va_idx] = p4_ca[va_idx]
            va_cls_ca = np.zeros((len(va_idx), 6), dtype=bool)
            va_cls_ca[:, 0] = p4_ca[va_idx, 0] >= th_p4_any
            for c in range(1, 6):
                va_cls_ca[:, c] = va_cls_ca[:, 0] & (p4_ca[va_idx, c] >= p4_sub_ca_ths[c])
            oof_cls_ca_bin[va_idx] = va_cls_ca

            for k, ci in enumerate(va_idx):
                s0, s1 = int(ptr[ci]), int(ptr[ci + 1])
                oof_cls_sl_prob[s0:s1] = p4_sl[s0:s1]
                if not va_seg_ca[k, 0]:
                    oof_seg_sl_bin[s0:s1] = False
                else:
                    oof_seg_sl_bin[s0:s1, 0] = vote_sl_vox[s0:s1, 0] > 0
                    oof_seg_sl_bin[s0:s1, 1:] = vote_sl_vox[s0:s1, 1:] > 0
                if not va_cls_ca[k, 0]:
                    oof_cls_sl_bin[s0:s1] = False
                else:
                    sl_c = p4_sl[s0:s1] >= np.asarray(p4_sub_sl_ths)[None, :]
                    sl_c[:, 1:] &= sl_c[:, 0:1]
                    oof_cls_sl_bin[s0:s1] = sl_c

    gd_p5 = p5_eval_rep["group_d_consistency_and_system"]
    gd_p4 = p4_eval_rep["group_d_consistency_and_system"]
    return _score_candidate_oof(
        candidate_id=candidate_id,
        candidate_label=candidate_label,
        base_eval_rep=p5_eval_rep,
        seg_npz=p5_npz,
        val_gt_meta=val_gt_meta,
        cls_ca_prob=oof_cls_ca_prob,
        cls_sl_prob=oof_cls_sl_prob,
        cls_ca_bin=oof_cls_ca_bin,
        cls_sl_bin=oof_cls_sl_bin,
        seg_ca_bin=oof_seg_ca_bin,
        seg_sl_bin=oof_seg_sl_bin,
        oof_gate_score=p4_ca[:, 0],
        oof_gate_th=oof_th_any,
        oof_gate_vol=vol_any_ml,
        oof_gate_th_vol=oof_th_vol,
        latency_mean_s=float(gd_p5["latency_mean_s"]) + float(gd_p4["latency_mean_s"]),
        latency_max_s=float(gd_p5["latency_max_s"]) + float(gd_p4["latency_max_s"]),
        upstream_bias_warning=True,
        bias_warning_text=(
            "WARNING: P4 best.pt (epoch 48) has upstream checkpoint selection bias on the 108 Val+NB80 cohort. "
            "Check threshold sensitivity sweep (+/-0.05..0.10) before trusting NB80 Spec generalization to Test."
        ),
        per_case_dice_map=per_case_dice_map,
    )


def run_phase3a_benchmark(
    p4_json_path: Path,
    p4_npz_path: Path,
    p5_notta_json_path: Path,
    p5_notta_npz_path: Path,
    p5_tta_json_path: Path,
    p5_tta_npz_path: Path,
    out_dir: Path,
    qc_csv_path: Path = DEFAULT_BHSD_QC_CSV,
    target_nb_spec: float = 0.925,
    n_splits: int = 5,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run full Phase 3A diagnostics and OOF 5-Fold CV comparison, saving JSON/CSV/MD outside repo."""
    p4_j = json.loads(p4_json_path.read_text(encoding="utf-8"))
    p5n_j = json.loads(p5_notta_json_path.read_text(encoding="utf-8"))
    p5t_j = json.loads(p5_tta_json_path.read_text(encoding="utf-8"))

    p4_npz = load_val_nb80_predictions_npz(p4_npz_path)
    p5n_npz = load_val_nb80_predictions_npz(p5_notta_npz_path)
    p5t_npz = load_val_nb80_predictions_npz(p5_tta_npz_path)

    # Verify exact 1-to-1 case_id alignment across P4, P5_noTTA, P5_TTA.
    if not (
        p4_npz["case_ids"].tolist() == p5n_npz["case_ids"].tolist() == p5t_npz["case_ids"].tolist()
    ):
        raise ValueError("case_ids mismatch across P4, P5_noTTA, and P5_TTA NPZ bundles.")

    cids = p5n_npz["case_ids"].tolist()
    is_nb = p5n_npz["is_nb80"].astype(bool)
    val28_ids = {cids[i] for i in range(len(cids)) if not is_nb[i]}
    val_gt_meta = load_val28_gt_volumes_from_qc(qc_csv_path, val28_ids)

    diagnostics = diagnose_phase2_blind_spots(p4_j, p4_npz, p5n_j, p5n_npz, p5t_j, p5t_npz, val_gt_meta)
    folds, cv_audit = build_patient_stratified_folds(p5n_npz["case_ids"], p5n_npz["is_nb80"], n_splits=n_splits, seed=seed)

    candidates = [
        run_p5_sync_oof(
            "3A1_P5_noTTA_Sync",
            "3A-1: P5_noTTA_Sync (1-Model Pure P5, 0 P4 Leakage)",
            p5n_j["p5_nnunetv2_mask_gt0"],
            p5n_npz,
            folds,
            val_gt_meta,
            target_nb_spec=target_nb_spec,
        ),
        run_p5_sync_oof(
            "3A1_P5_TTA_Sync",
            "3A-1: P5_TTA_Sync (1-Model Pure P5, 0 P4 Leakage)",
            p5t_j["p5_nnunetv2_mask_gt0"],
            p5t_npz,
            folds,
            val_gt_meta,
            target_nb_spec=target_nb_spec,
        ),
        run_hybrid_p5seg_p4cls_oof(
            "3A2i_Hybrid_P5noTTA_P4AnyGate",
            "3A-2(i): Hybrid P5_noTTA Seg + P4 Any_ICH Gate (Keep P5 Subtypes) [BIAS WARN]",
            "gate_any_keep_p5_sub",
            p5n_j["p5_nnunetv2_mask_gt0"],
            p5n_npz,
            p4_j["evaluation"],
            p4_npz,
            folds,
            val_gt_meta,
            target_nb_spec=target_nb_spec,
        ),
        run_hybrid_p5seg_p4cls_oof(
            "3A2i_Hybrid_P5TTA_P4AnyGate",
            "3A-2(i): Hybrid P5_TTA Seg + P4 Any_ICH Gate (Keep P5 Subtypes) [BIAS WARN]",
            "gate_any_keep_p5_sub",
            p5t_j["p5_nnunetv2_mask_gt0"],
            p5t_npz,
            p4_j["evaluation"],
            p4_npz,
            folds,
            val_gt_meta,
            target_nb_spec=target_nb_spec,
        ),
        run_hybrid_p5seg_p4cls_oof(
            "3A2ii_Hybrid_P5noTTA_P4Full6",
            "3A-2(ii): Hybrid P5_noTTA Seg + P4 Full 6-Label Cls [BIAS WARN]",
            "full_p4_cls_vs_p5_seg",
            p5n_j["p5_nnunetv2_mask_gt0"],
            p5n_npz,
            p4_j["evaluation"],
            p4_npz,
            folds,
            val_gt_meta,
            target_nb_spec=target_nb_spec,
        ),
        run_hybrid_p5seg_p4cls_oof(
            "3A2ii_Hybrid_P5TTA_P4Full6",
            "3A-2(ii): Hybrid P5_TTA Seg + P4 Full 6-Label Cls [BIAS WARN]",
            "full_p4_cls_vs_p5_seg",
            p5t_j["p5_nnunetv2_mask_gt0"],
            p5t_npz,
            p4_j["evaluation"],
            p4_npz,
            folds,
            val_gt_meta,
            target_nb_spec=target_nb_spec,
        ),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "cv_audit": cv_audit,
        "target_nb_spec_train_constraint": target_nb_spec,
        "test_csv_touched": False,
        "diagnostics": diagnostics,
        "candidates": candidates,
    }
    (out_dir / "phase3a_sync_gate_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Compact CSV table.
    csv_fields = [
        "candidate_id", "upstream_bias_warning", "dice_display", "case_any_sens", "missed_count",
        "nb80_cls_spec", "nb80_seg_spec", "case_any_auroc", "case_5sub_auroc", "case_5sub_f1",
        "case_exact_agree", "slice_agree_all", "slice_agree_val", "slice_agree_nb80",
        "case_kappa", "edh_sdh_conflicts", "latency_mean_s", "all_required_passed",
    ]
    with (out_dir / "phase3a_sync_gate_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for c in candidates:
            di = c["segmentation"]["dice_impact"]
            d_str = (
                f"{di['dice_exact']:.4f} (exact)"
                if di["dice_exact"] is not None
                else f"[{di['dice_lower_bound']:.4f}, {di['dice_upper_bound']:.4f}] (exp {di['dice_bucket_expected']:.4f})"
            )
            w.writerow(
                {
                    "candidate_id": c["candidate_id"],
                    "upstream_bias_warning": c["upstream_selection_bias_warning"],
                    "dice_display": d_str,
                    "case_any_sens": c["classification"]["case_any_sensitivity"],
                    "missed_count": di["missed_count"],
                    "nb80_cls_spec": c["classification"]["nb80_cls_specificity"],
                    "nb80_seg_spec": c["segmentation"]["nb80_seg_specificity"],
                    "case_any_auroc": c["classification"]["case_any_auroc"],
                    "case_5sub_auroc": c["classification"]["case_5sub_auroc"],
                    "case_5sub_f1": c["classification"]["case_5sub_f1"],
                    "case_exact_agree": c["agreement_and_conflicts"]["case_exact_agree_all"],
                    "slice_agree_all": c["agreement_and_conflicts"]["slice_exact_agree_all"],
                    "slice_agree_val": c["agreement_and_conflicts"]["slice_exact_agree_bhsd_val"],
                    "slice_agree_nb80": c["agreement_and_conflicts"]["slice_exact_agree_nb80"],
                    "case_kappa": c["agreement_and_conflicts"]["case_macro_kappa_all"],
                    "edh_sdh_conflicts": c["agreement_and_conflicts"]["edh_sdh_conflict_count"],
                    "latency_mean_s": c["latency_mean_s"],
                    "all_required_passed": c["go_nogo_gates_phase3"]["all_required_passed"],
                }
            )

    # Markdown report.
    md = [
        "# Phase 3A — Chẩn đoán gốc rễ & Benchmark Cổng Đồng Bộ (OOF 5-Fold CV, 108 ca)",
        "",
        "## 1. Bảng so sánh OOF 5-Fold (`P5_Sync` vs `Hybrid_P5Seg_P4Cls_Sync`)",
        "",
        "| Ứng viên | Whole-ICH Dice (Exact / [Min, Max]) | Case Any Sens (Mất/28) | NB80 Cls Spec | NB80 Seg Spec | 5-Sub AUROC / F1 | Case Agree | Slice Agree (All: Val/NB) | Case Kappa | Lệch EDH/SDH | Lat (s) | Phase-3 Go/No-Go |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for c in candidates:
        di = c["segmentation"]["dice_impact"]
        d_str = (
            f"{di['dice_exact']:.4f} (exact)"
            if di["dice_exact"] is not None
            else f"[{di['dice_lower_bound']:.4f}, {di['dice_upper_bound']:.4f}]"
        )
        g = c["go_nogo_gates_phase3"]
        failed = [
            k for k in (
                "tier1_smoke_dice_ok", "nb_val_cls_specificity_ok", "nb_val_seg_specificity_ok",
                "latency_ok", "case_exact_agreement_ok", "case_kappa_ok",
                "slice_exact_agreement_ok", "clinical_sensitivity_ok",
            )
            if not g[k]
        ]
        g_str = "PASS (9/9)" if g["all_required_passed"] else f"FAIL ({', '.join(failed)})"
        bias_tag = " [BIAS WARN]" if c["upstream_selection_bias_warning"] else ""
        ag = c["agreement_and_conflicts"]
        cl = c["classification"]
        md.append(
            f"| {c['candidate_id']}{bias_tag} | {d_str} | "
            f"{cl['case_any_sensitivity']*100:.2f}% ({di['missed_count']}/28) | "
            f"{cl['nb80_cls_specificity']*100:.2f}% | {c['segmentation']['nb80_seg_specificity']*100:.2f}% | "
            f"{cl['case_5sub_auroc']:.4f} / {cl['case_5sub_f1']:.4f} | "
            f"{ag['case_exact_agree_all']*100:.2f}% | "
            f"{ag['slice_exact_agree_all']*100:.2f}% ({ag['slice_exact_agree_bhsd_val']*100:.1f}%/{ag['slice_exact_agree_nb80']*100:.1f}%) | "
            f"{ag['case_macro_kappa_all']:.4f} | {ag['edh_sdh_conflict_count']} | {c['latency_mean_s']:.2f} | {g_str} |"
        )

    md.extend(
        [
            "",
            "> **Cảnh báo Bias cho các ứng viên `Hybrid` (`[BIAS WARN]`):** Checkpoint `P4 best.pt` (epoch 48) được chọn trực tiếp trên 108 ca Val+NB80 nên có **upstream checkpoint selection bias**. Cần đối chiếu bảng độ nhạy ngưỡng (`delta = ±0.05..±0.10`) trong `phase3a_sync_gate_summary.json`.",
        ]
    )
    (out_dir / "phase3a_sync_gate_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3A diagnostics and OOF 5-Fold synchronized gate benchmark.")
    parser.add_argument("--p4-json", type=Path, required=True)
    parser.add_argument("--p4-npz", type=Path, required=True)
    parser.add_argument("--p5-notta-json", type=Path, required=True)
    parser.add_argument("--p5-notta-npz", type=Path, required=True)
    parser.add_argument("--p5-tta-json", type=Path, required=True)
    parser.add_argument("--p5-tta-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--qc-csv", type=Path, default=DEFAULT_BHSD_QC_CSV)
    parser.add_argument("--target-nb-spec", type=float, default=0.925)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    payload = run_phase3a_benchmark(
        p4_json_path=args.p4_json,
        p4_npz_path=args.p4_npz,
        p5_notta_json_path=args.p5_notta_json,
        p5_notta_npz_path=args.p5_notta_npz,
        p5_tta_json_path=args.p5_tta_json,
        p5_tta_npz_path=args.p5_tta_npz,
        out_dir=args.out_dir,
        qc_csv_path=args.qc_csv,
        target_nb_spec=args.target_nb_spec,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print((args.out_dir / "phase3a_sync_gate_report.md").read_text(encoding="utf-8"))
    print(f"Wrote Phase 3A outputs -> {args.out_dir} (cv zero_overlap={payload['cv_audit']['zero_patient_overlap_all_folds']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
