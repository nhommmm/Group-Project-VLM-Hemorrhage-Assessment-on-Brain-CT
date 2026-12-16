"""Single canonical Block 3 evaluator covering metric Groups A-D and Go/No-Go gates."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import f1_score, roc_curve

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from consistency_check import SUBTYPES, assess_consistency, attach_consistency_to_findings  # noqa: E402
from postproc_and_metrics import (  # noqa: E402
    CLS_LABEL_NAMES,
    CLS_TO_SEG_IDX,
    SEG_CLASS_NAMES,
    compute_3d_dice,
    compute_hd95_mm,
    compute_nsd_mm,
    compute_rvd,
    safe_auprc,
    safe_auroc,
    weighted_multilabel_logloss,
)
from validate_output import validate_findings  # noqa: E402


@dataclass
class CaseEvalRecord:
    """Standardized per-case bundle passed into evaluate_cohort."""

    case_id: str
    is_normal: bool
    pred_zyx: np.ndarray
    gt_zyx: np.ndarray | None
    spacing_zyx: tuple[float, float, float]
    voxel_vol_mm3: float
    y_case: np.ndarray
    cls_case_prob: np.ndarray
    cls_any_pred: bool
    cls_subtypes_pred: list[str]
    y_slice: np.ndarray | None = None
    cls_slice_prob: np.ndarray | None = None
    latency_s: float = 0.0


def _size_bucket(vol_ml: float) -> str:
    if vol_ml < 5.0:
        return "Small (<5 mL)"
    if vol_ml <= 25.0:
        return "Medium (5-25 mL)"
    return "Large (>25 mL)"


def _summary_stats(values: list[float]) -> dict:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "p95": None,
            "max": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "q25": round(q25, 6),
        "q75": round(q75, 6),
        "iqr": round(q75 - q25, 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def find_best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Search F1-maximizing threshold consistently using >= comparison without mismatch."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(yt == 1))
    neg = int(np.sum(yt == 0))
    if pos == 0:
        return {"threshold": 0.5, "f1": None, "sensitivity": None, "specificity": None}

    uniq = np.unique(ys)
    cands = uniq if uniq.size <= 100 else np.quantile(uniq, np.linspace(0.0, 1.0, 101))
    best_th = float(cands[0])
    best_f1 = -1.0
    best_sens = 0.0
    best_spec = None if neg == 0 else 0.0
    for th in cands:
        th_f = float(th)
        pred = (ys >= th_f).astype(int)
        score = float(f1_score(yt, pred, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_th = th_f
            best_sens = float(np.sum((pred == 1) & (yt == 1))) / pos
            best_spec = (float(np.sum((pred == 0) & (yt == 0))) / neg) if neg > 0 else None

    return {
        "threshold": best_th,
        "f1": round(best_f1, 6),
        "sensitivity": round(best_sens, 6),
        "specificity": None if best_spec is None else round(best_spec, 6),
    }


def specificity_at_sensitivity(y_true: np.ndarray, y_score: np.ndarray, target_sens: float = 0.95) -> dict:
    """Return highest achievable specificity at sensitivity >= target_sens on validation scores."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(yt)) < 2:
        return {"target_sens": target_sens, "threshold": None, "sensitivity": None, "specificity": None}
    fpr, tpr, thresholds = roc_curve(yt, ys)
    mask = tpr >= target_sens
    if not np.any(mask):
        idx = int(np.argmax(tpr))
    else:
        idxs = np.where(mask)[0]
        idx = int(idxs[np.argmin(fpr[idxs])])
    th = float(thresholds[idx])
    if not np.isfinite(th):
        th = float(np.min(ys))
    return {
        "target_sens": target_sens,
        "threshold": round(th, 6),
        "sensitivity": round(float(tpr[idx]), 6),
        "specificity": round(float(1.0 - fpr[idx]), 6),
    }


def build_findings_v1_payload(
    rec: CaseEvalRecord,
    consistency_res: dict,
    any_threshold: float,
    model_name: str = "block3_evaluator",
    model_version: str = "v1.0",
) -> dict:
    """Construct a findings.schema.json v1.0 compliant dict and attach consistency warning."""
    seg_has = bool(np.any(rec.pred_zyx > 0))
    presence_score = float(np.clip(rec.cls_case_prob[0], 0.0, 1.0))
    any_th = float(np.clip(any_threshold, 0.0, 1.0))
    space_id = f"{rec.case_id}:block2:v1"

    subtypes_block = {}
    for idx, s_name in enumerate(SUBTYPES):
        sub_score = float(np.clip(rec.cls_case_prob[idx + 1], 0.0, 1.0))
        subtypes_block[s_name] = {
            "score": round(sub_score, 6),
            "present": bool(s_name in rec.cls_subtypes_pred),
        }

    doc = {
        "schema_version": "1.0",
        "case_id": rec.case_id,
        "status": "ok",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_artifact_ids": [f"tier1:{rec.case_id}"],
        "model_name": model_name,
        "model_version": model_version,
        "weights_hash": "sha256:eval",
        "config_hash": "sha256:eval",
        "input_space_id": space_id,
        "presence": {
            "label": "positive" if rec.cls_any_pred else "negative",
            "score": round(presence_score, 6),
            "threshold": round(any_th, 6),
        },
        "subtypes": subtypes_block,
        "masks": {
            "ich": {"artifact": "mask_ich.nii.gz", "space_id": space_id} if seg_has else None,
            "subtype": {"artifact": "mask_subtype.nii.gz", "space_id": space_id} if seg_has else None,
        },
        "localization": {
            "status": "mask-derived" if seg_has else "none",
            "side": "unknown" if seg_has else None,
            "regions": [],
            "coordinate_system": "LAS",
        },
        "heatmaps": [],
        "warnings": [],
        "errors": [],
    }
    return attach_consistency_to_findings(doc, consistency_res)


def _empty_status_dict() -> dict[str, int]:
    return {
        "consistent": 0,
        "uncertain_presence": 0,
        "internal_mismatch": 0,
        "cls_only": 0,
        "seg_only": 0,
        "subtype_mismatch": 0,
    }


def _summarize_conflicts(status_counts: dict[str, int], total: int) -> dict:
    n_conf = total - status_counts["consistent"]
    return {
        "total_cases": total,
        "status_counts": dict(status_counts),
        "any_conflict_count": n_conf,
        "any_conflict_rate": round(n_conf / total, 6) if total > 0 else None,
    }


def compute_cohens_kappa(rater_a: np.ndarray, rater_b: np.ndarray) -> float | None:
    """Compute binary Cohen's Kappa safely with explicit degenerate-case handling.

    Convention (never crashes or emits silent NaN):
    - Empty inputs (N == 0): return None.
    - Both arrays constant and identical (all-0 or all-1, so p_o == p_e == 1 and
      denominator 1 - p_e == 0): return None (mathematically undefined 0/0; inspect
      raw agreement_rate == 1.0 alongside this metric).
    - Only one array constant (or both constant and opposite): denominator 1 - p_e > 0,
      exact formula yields 0.0 (matching sklearn.metrics.cohen_kappa_score).
    """
    a = np.asarray(rater_a, dtype=bool).ravel()
    b = np.asarray(rater_b, dtype=bool).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for Cohen's Kappa: {a.shape} vs {b.shape}")
    n = int(a.size)
    if n == 0:
        return None

    both_pos = int(np.count_nonzero(a & b))
    both_neg = int(np.count_nonzero((~a) & (~b)))
    a_pos = int(np.count_nonzero(a))
    b_pos = int(np.count_nonzero(b))

    p_o = (both_pos + both_neg) / float(n)
    p_e = ((a_pos * b_pos) + ((n - a_pos) * (n - b_pos))) / float(n * n)
    denom = 1.0 - p_e
    if abs(denom) <= 1e-12:
        return None
    kappa = (p_o - p_e) / denom
    # Clamp tiny floating-point overshoot beyond [-1.0, 1.0].
    return float(max(-1.0, min(1.0, kappa)))


def compute_binary_agreement(rater_a: np.ndarray, rater_b: np.ndarray) -> dict:
    """Compute observed agreement, disagreement rate, Cohen's Kappa, and 2x2 counts."""
    a = np.asarray(rater_a, dtype=bool).ravel()
    b = np.asarray(rater_b, dtype=bool).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for binary agreement: {a.shape} vs {b.shape}")
    n = int(a.size)
    if n == 0:
        return {
            "n": 0,
            "agreement_rate": None,
            "disagreement_rate": None,
            "cohens_kappa": None,
            "both_pos": 0,
            "both_neg": 0,
            "cls_only_pos": 0,
            "seg_only_pos": 0,
        }

    both_pos = int(np.count_nonzero(a & b))
    both_neg = int(np.count_nonzero((~a) & (~b)))
    cls_only_pos = int(np.count_nonzero(a & (~b)))
    seg_only_pos = int(np.count_nonzero((~a) & b))
    agree = (both_pos + both_neg) / float(n)
    kappa = compute_cohens_kappa(a, b)
    return {
        "n": n,
        "agreement_rate": round(agree, 6),
        "disagreement_rate": round(1.0 - agree, 6),
        "cohens_kappa": None if kappa is None else round(kappa, 6),
        "both_pos": both_pos,
        "both_neg": both_neg,
        "cls_only_pos": cls_only_pos,
        "seg_only_pos": seg_only_pos,
    }


def compute_multilabel_agreement(
    cls_bin: np.ndarray,
    seg_bin: np.ndarray,
    label_names: tuple[str, ...] = CLS_LABEL_NAMES,
) -> dict:
    """Compute per-label agreement/Kappa and exact-all-label agreement on (N, C) binary arrays."""
    c_arr = np.asarray(cls_bin, dtype=bool)
    s_arr = np.asarray(seg_bin, dtype=bool)
    if c_arr.ndim != 2 or s_arr.ndim != 2 or c_arr.shape != s_arr.shape:
        raise ValueError(f"Expected matching 2D arrays, got {c_arr.shape} vs {s_arr.shape}")
    if c_arr.shape[1] != len(label_names):
        raise ValueError(f"Column count {c_arr.shape[1]} != len(label_names) {len(label_names)}")

    n = int(c_arr.shape[0])
    per_label = {
        lbl: compute_binary_agreement(c_arr[:, idx], s_arr[:, idx])
        for idx, lbl in enumerate(label_names)
    }
    if n == 0:
        return {
            "n": 0,
            "exact_all_labels_agreement_rate": None,
            "exact_all_labels_disagreement_rate": None,
            "macro_agreement_rate": None,
            "macro_disagreement_rate": None,
            "macro_cohens_kappa": None,
            "per_label": per_label,
        }

    exact_match = float(np.mean(np.all(c_arr == s_arr, axis=1)))
    valid_ag = [v["agreement_rate"] for v in per_label.values() if v["agreement_rate"] is not None]
    valid_kp = [v["cohens_kappa"] for v in per_label.values() if v["cohens_kappa"] is not None]
    macro_ag = float(np.mean(valid_ag)) if valid_ag else None
    macro_kp = float(np.mean(valid_kp)) if valid_kp else None
    return {
        "n": n,
        "exact_all_labels_agreement_rate": round(exact_match, 6),
        "exact_all_labels_disagreement_rate": round(1.0 - exact_match, 6),
        "macro_agreement_rate": None if macro_ag is None else round(macro_ag, 6),
        "macro_disagreement_rate": None if macro_ag is None else round(1.0 - macro_ag, 6),
        "macro_cohens_kappa": None if macro_kp is None else round(macro_kp, 6),
        "per_label": per_label,
    }


def _split_agreement_by_cohort(
    cls_bin: np.ndarray,
    seg_bin: np.ndarray,
    is_normal: np.ndarray,
    label_names: tuple[str, ...] = CLS_LABEL_NAMES,
) -> dict:
    """Evaluate agreement separately on All (Val+NB80), BHSD_Val (diseased), and NB80 (normal)."""
    c_arr = np.asarray(cls_bin, dtype=bool)
    s_arr = np.asarray(seg_bin, dtype=bool)
    nb_mask = np.asarray(is_normal, dtype=bool).ravel()
    if c_arr.shape[0] != nb_mask.shape[0] or s_arr.shape[0] != nb_mask.shape[0]:
        raise ValueError(
            f"Length mismatch: cls={c_arr.shape[0]}, seg={s_arr.shape[0]}, is_normal={nb_mask.shape[0]}"
        )
    dis_mask = ~nb_mask
    return {
        "all": compute_multilabel_agreement(c_arr, s_arr, label_names=label_names),
        "bhsd_val": compute_multilabel_agreement(c_arr[dis_mask], s_arr[dis_mask], label_names=label_names),
        "nb80": compute_multilabel_agreement(c_arr[nb_mask], s_arr[nb_mask], label_names=label_names),
    }


def compute_case_level_agreement(
    cls_case_bin: np.ndarray,
    seg_case_bin: np.ndarray,
    is_normal: np.ndarray,
    label_names: tuple[str, ...] = CLS_LABEL_NAMES,
) -> dict:
    """Compute case-level Cls-Seg agreement, disagreement rate, and Cohen's Kappa across 3 splits."""
    return _split_agreement_by_cohort(cls_case_bin, seg_case_bin, is_normal, label_names=label_names)


def compute_slice_level_agreement(
    cls_slice_bin: np.ndarray,
    seg_slice_bin: np.ndarray,
    slice_is_normal: np.ndarray,
    label_names: tuple[str, ...] = CLS_LABEL_NAMES,
) -> dict:
    """Compute slice-level Cls-Seg agreement, disagreement rate, and Cohen's Kappa across 3 splits."""
    return _split_agreement_by_cohort(cls_slice_bin, seg_slice_bin, slice_is_normal, label_names=label_names)


def evaluate_go_nogo_gates(
    report: dict,
    min_smoke_dice: float = 0.5560,
    min_nb_spec: float = 0.90,
    max_latency_s: float = 60.0,
) -> dict:
    """Evaluate fixed Step 3B/3C Go/No-Go gates from a evaluate_cohort report."""
    ga = report["group_a_whole_ich"]
    gc = report["group_c_classification"]
    gd = report["group_d_consistency_and_system"]

    w_mean = ga["diseased"]["dice"]["mean"]
    dice_ok = None if w_mean is None else bool(w_mean >= min_smoke_dice)
    lat_max = gd["latency_max_s"]
    lat_ok = bool(lat_max <= max_latency_s and gd["latency_mean_s"] <= max_latency_s)

    any_spec = gc["case_level"]["Any_ICH"]["specificity"]
    cls_nb_ok = None if any_spec is None else bool(any_spec >= min_nb_spec)
    seg_spec = ga["normal_scans"]["seg_any_ich_specificity"] if ga["normal_scans"]["num_cases"] > 0 else None
    seg_nb_ok = None if seg_spec is None else bool(seg_spec >= min_nb_spec)

    active = [g for g in (dice_ok, lat_ok, cls_nb_ok, seg_nb_ok, gd["schema_v1_check_passed"]) if g is not None]
    return {
        "thresholds": {
            "min_smoke_dice": min_smoke_dice,
            "min_nb_spec": min_nb_spec,
            "max_latency_s": max_latency_s,
        },
        "latency_ok": lat_ok,
        "tier1_smoke_dice_ok": dice_ok,
        "nb_val_cls_specificity_ok": cls_nb_ok,
        "nb_val_seg_specificity_ok": seg_nb_ok,
        "schema_v1_ok": gd["schema_v1_check_passed"],
        "all_required_passed": bool(active and all(active)),
    }


def evaluate_cohort(
    records: list[CaseEvalRecord],
    case_thresholds: dict[str, float],
    slice_thresholds: dict[str, float] | None = None,
    peak_vram_gb: float | None = None,
    model_name: str = "block3_model",
    model_version: str = "v1.0",
) -> dict:
    """Compute complete Group A-D metrics and Go/No-Go gates for diseased or mixed cohorts."""
    if not records:
        raise ValueError("Cannot evaluate empty record list.")

    diseased_rows = []
    normal_rows = []
    global_acc = {c: {"inter": 0, "p_sum": 0, "g_sum": 0} for c in range(1, 6)}
    sub_nsd_present: dict[int, list[float]] = {c: [] for c in range(1, 6)}
    normal_fp_sub_counts = {s: 0 for s in SUBTYPES}

    st_all = _empty_status_dict()
    st_dis = _empty_status_dict()
    st_nor = _empty_status_dict()
    disagreement_by_sub = {s: {"cls_only": 0, "seg_only": 0} for s in SUBTYPES}
    schema_samples: dict[str, tuple[CaseEvalRecord, dict]] = {}

    y_cases, p_cases = [], []
    y_slices, p_slices = [], []
    cls_case_bins, seg_case_bins, case_is_normal = [], [], []
    cls_slice_bins, seg_slice_bins, slice_is_normal = [], [], []
    latencies = []

    for rec in records:
        latencies.append(float(rec.latency_s))
        y_cases.append(np.asarray(rec.y_case, dtype=int))
        p_cases.append(np.asarray(rec.cls_case_prob, dtype=np.float64))
        if rec.y_slice is not None and rec.cls_slice_prob is not None:
            y_slices.append(np.asarray(rec.y_slice, dtype=np.float64))
            p_slices.append(np.asarray(rec.cls_slice_prob, dtype=np.float64))

        pred_bin = rec.pred_zyx > 0
        pred_vol_ml = float(np.count_nonzero(pred_bin) * rec.voxel_vol_mm3 / 1000.0)
        seg_subs = [
            SEG_CLASS_NAMES[c]
            for c in range(1, 6)
            if np.any(rec.pred_zyx == c)
        ]

        cls_sub_set = set(rec.cls_subtypes_pred)
        seg_sub_set = set(seg_subs)
        cls_case_bins.append([bool(rec.cls_any_pred)] + [s in cls_sub_set for s in SUBTYPES])
        seg_case_bins.append([pred_vol_ml > 0.0] + [s in seg_sub_set for s in SUBTYPES])
        case_is_normal.append(bool(rec.is_normal))

        if (
            rec.cls_slice_prob is not None
            and slice_thresholds is not None
            and rec.cls_slice_prob.shape[0] == rec.pred_zyx.shape[0]
        ):
            z_len = int(rec.pred_zyx.shape[0])
            c_sl = np.zeros((z_len, len(CLS_LABEL_NAMES)), dtype=bool)
            s_sl = np.zeros((z_len, len(CLS_LABEL_NAMES)), dtype=bool)
            s_sl[:, 0] = np.any(pred_bin, axis=(1, 2))
            for col, lbl in enumerate(CLS_LABEL_NAMES):
                c_sl[:, col] = rec.cls_slice_prob[:, col] >= float(slice_thresholds[lbl])
                if col > 0:
                    s_sl[:, col] = np.any(rec.pred_zyx == CLS_TO_SEG_IDX[col], axis=(1, 2))
            cls_slice_bins.append(c_sl)
            seg_slice_bins.append(s_sl)
            slice_is_normal.append(np.full(z_len, bool(rec.is_normal), dtype=bool))

        c_res = assess_consistency(
            cls_any_ich=rec.cls_any_pred,
            cls_subtypes_present=rec.cls_subtypes_pred,
            seg_has_mask=(pred_vol_ml > 0.0),
            seg_subtypes_present=seg_subs,
        )
        st = c_res["status"]
        st_all[st] += 1
        if rec.is_normal:
            st_nor[st] += 1
            schema_samples.setdefault("normal", (rec, c_res))
        else:
            st_dis[st] += 1
            schema_samples.setdefault("diseased", (rec, c_res))

        if st != "consistent":
            det = c_res["details"]
            if st == "subtype_mismatch":
                for s in det.get("cls_only_subtypes", []):
                    disagreement_by_sub[s]["cls_only"] += 1
                for s in det.get("seg_only_subtypes", []):
                    disagreement_by_sub[s]["seg_only"] += 1
            elif st == "cls_only":
                for s in det.get("cls_subtypes", []):
                    disagreement_by_sub[s]["cls_only"] += 1
            elif st == "seg_only":
                for s in det.get("seg_subtypes", []):
                    disagreement_by_sub[s]["seg_only"] += 1

        if rec.is_normal:
            for s in seg_subs:
                normal_fp_sub_counts[s] += 1
            normal_rows.append(
                {
                    "case_id": rec.case_id,
                    "pred_vol_ml": round(pred_vol_ml, 6),
                    "pred_voxels": int(np.count_nonzero(pred_bin)),
                    "cls_any_pred": rec.cls_any_pred,
                    "cls_subtypes_pred": rec.cls_subtypes_pred,
                    "seg_subtypes": seg_subs,
                    "consistency_status": st,
                }
            )
            continue

        gt_zyx = rec.gt_zyx if rec.gt_zyx is not None else np.zeros_like(rec.pred_zyx)
        gt_bin = gt_zyx > 0
        gt_vol_ml = float(np.count_nonzero(gt_bin) * rec.voxel_vol_mm3 / 1000.0)
        whole_dice = compute_3d_dice(pred_bin, gt_bin)
        hd95_mm = compute_hd95_mm(pred_bin, gt_bin, rec.spacing_zyx)
        nsd_2 = compute_nsd_mm(pred_bin, gt_bin, rec.spacing_zyx, tolerance_mm=2.0)
        nsd_3 = compute_nsd_mm(pred_bin, gt_bin, rec.spacing_zyx, tolerance_mm=3.0)
        nsd_5 = compute_nsd_mm(pred_bin, gt_bin, rec.spacing_zyx, tolerance_mm=5.0)
        u_rvd, s_rvd = compute_rvd(pred_vol_ml, gt_vol_ml)

        sub_dice, sub_gt_ml, sub_pred_ml = {}, {}, {}
        for c, s_name in SEG_CLASS_NAMES.items():
            p_c, g_c = (rec.pred_zyx == c), (gt_zyx == c)
            inter = int(np.count_nonzero(p_c & g_c))
            p_cnt = int(np.count_nonzero(p_c))
            g_cnt = int(np.count_nonzero(g_c))
            global_acc[c]["inter"] += inter
            global_acc[c]["p_sum"] += p_cnt
            global_acc[c]["g_sum"] += g_cnt
            sub_gt_ml[s_name] = round(g_cnt * rec.voxel_vol_mm3 / 1000.0, 4)
            sub_pred_ml[s_name] = round(p_cnt * rec.voxel_vol_mm3 / 1000.0, 4)
            sub_dice[s_name] = round(2.0 * inter / (p_cnt + g_cnt), 6) if g_cnt > 0 else None
            if g_cnt > 0:
                sub_nsd_present[c].append(compute_nsd_mm(p_c, g_c, rec.spacing_zyx, tolerance_mm=2.0))

        diseased_rows.append(
            {
                "case_id": rec.case_id,
                "whole_ich_dice_3d": round(whole_dice, 6),
                "nsd_2mm": round(nsd_2, 6),
                "nsd_3mm": round(nsd_3, 6),
                "nsd_5mm": round(nsd_5, 6),
                "hd95_mm": None if hd95_mm is None else round(hd95_mm, 3),
                "gt_vol_ml": round(gt_vol_ml, 4),
                "pred_vol_ml": round(pred_vol_ml, 4),
                "abs_vol_err_ml": round(abs(pred_vol_ml - gt_vol_ml), 4),
                "rvd_unsigned": None if u_rvd is None else round(u_rvd, 6),
                "rvd_signed": None if s_rvd is None else round(s_rvd, 6),
                "size_bucket": _size_bucket(gt_vol_ml),
                "subtype_dice": sub_dice,
                "subtype_gt_ml": sub_gt_ml,
                "subtype_pred_ml": sub_pred_ml,
            }
        )

    # Group A summaries.
    dices = [r["whole_ich_dice_3d"] for r in diseased_rows]
    hd95s = [r["hd95_mm"] for r in diseased_rows if r["hd95_mm"] is not None]
    gt_v = np.array([r["gt_vol_ml"] for r in diseased_rows], dtype=np.float64)
    pr_v = np.array([r["pred_vol_ml"] for r in diseased_rows], dtype=np.float64)
    abs_e = np.array([r["abs_vol_err_ml"] for r in diseased_rows], dtype=np.float64)
    u_rvds = [r["rvd_unsigned"] for r in diseased_rows if r["rvd_unsigned"] is not None]
    s_rvds = [r["rvd_signed"] for r in diseased_rows if r["rvd_signed"] is not None]
    pearson_r = (
        float(np.corrcoef(gt_v, pr_v)[0, 1])
        if diseased_rows and np.std(gt_v) > 1e-8 and np.std(pr_v) > 1e-8
        else None
    )
    dice_zero_cases = [r["case_id"] for r in diseased_rows if r["whole_ich_dice_3d"] == 0.0]

    by_size = {
        bucket: _summary_stats([r["whole_ich_dice_3d"] for r in diseased_rows if r["size_bucket"] == bucket])
        for bucket in ("Small (<5 mL)", "Medium (5-25 mL)", "Large (>25 mL)")
    }

    fp_vols = [r["pred_vol_ml"] for r in normal_rows]
    n_nor = len(normal_rows)
    n_clean = sum(1 for r in normal_rows if r["pred_voxels"] == 0)
    n_lt01 = sum(1 for r in normal_rows if r["pred_vol_ml"] < 0.1)
    n_lt05 = sum(1 for r in normal_rows if r["pred_vol_ml"] < 0.5)

    group_a = {
        "diseased": {
            "num_cases": len(diseased_rows),
            "dice": _summary_stats(dices),
            "dice_zero_count": len(dice_zero_cases),
            "dice_zero_cases": dice_zero_cases,
            "nsd_2mm": _summary_stats([r["nsd_2mm"] for r in diseased_rows]),
            "nsd_3mm_mean": round(float(np.mean([r["nsd_3mm"] for r in diseased_rows])), 6) if diseased_rows else None,
            "nsd_5mm_mean": round(float(np.mean([r["nsd_5mm"] for r in diseased_rows])), 6) if diseased_rows else None,
            "hd95_mm": {**_summary_stats(hd95s), "valid_cases": len(hd95s)},
            "volume_mae_ml": round(float(np.mean(abs_e)), 6) if diseased_rows else None,
            "volume_pearson_r": None if pearson_r is None else round(pearson_r, 6),
            "rvd_unsigned": _summary_stats(u_rvds),
            "rvd_signed": _summary_stats(s_rvds),
            "by_size": by_size,
        },
        "normal_scans": {
            "num_cases": n_nor,
            "fp_vol_ml": _summary_stats(fp_vols),
            "clean_zero_voxel_count": n_clean,
            "seg_any_ich_specificity": round(n_clean / n_nor, 6) if n_nor > 0 else None,
            "lt_01ml_rate": round(n_lt01 / n_nor, 6) if n_nor > 0 else None,
            "lt_05ml_rate": round(n_lt05 / n_nor, 6) if n_nor > 0 else None,
            "fp_gt0_count": n_nor - n_clean,
        },
    }

    # Group B summary.
    per_subtype = {}
    for c, s_name in SEG_CLASS_NAMES.items():
        acc = global_acc[c]
        g_d = (2.0 * acc["inter"] / (acc["p_sum"] + acc["g_sum"])) if (acc["p_sum"] + acc["g_sum"]) > 0 else None
        p_d = [r["subtype_dice"][s_name] for r in diseased_rows if r["subtype_dice"][s_name] is not None]
        v_e = [abs(r["subtype_pred_ml"][s_name] - r["subtype_gt_ml"][s_name]) for r in diseased_rows if r["subtype_dice"][s_name] is not None]
        per_subtype[s_name] = {
            "present_cases": len(p_d),
            "global_3d_dice": None if g_d is None else round(float(g_d), 6),
            "mean_present_dice": round(float(np.mean(p_d)), 6) if p_d else None,
            "median_present_dice": round(float(np.median(p_d)), 6) if p_d else None,
            "nsd_2mm_present_mean": round(float(np.mean(sub_nsd_present[c])), 6) if sub_nsd_present[c] else None,
            "vol_mae_present_ml": round(float(np.mean(v_e)), 4) if v_e else None,
            "normal_fp_case_count": normal_fp_sub_counts[s_name],
        }
    valid_gd = [v["global_3d_dice"] for v in per_subtype.values() if v["global_3d_dice"] is not None]
    valid_pd = [v["mean_present_dice"] for v in per_subtype.values() if v["mean_present_dice"] is not None]
    group_b = {
        "macro_global_dice": round(float(np.mean(valid_gd)), 6) if valid_gd else None,
        "macro_present_dice": round(float(np.mean(valid_pd)), 6) if valid_pd else None,
        "per_subtype": per_subtype,
    }

    # Group C classification summary.
    y_ca_np = np.stack(y_cases, axis=0)
    p_ca_np = np.stack(p_cases, axis=0)

    def _cls_block(yt_mat: np.ndarray, yp_mat: np.ndarray, ths: dict[str, float]) -> dict:
        block = {}
        for col, lbl in enumerate(CLS_LABEL_NAMES):
            yt = yt_mat[:, col]
            ys = yp_mat[:, col]
            th = float(ths[lbl])
            pred = (ys >= th).astype(int)
            pos = int(np.sum(yt == 1))
            neg = int(np.sum(yt == 0))
            tp = int(np.sum((pred == 1) & (yt == 1)))
            tn = int(np.sum((pred == 0) & (yt == 0)))
            auroc = safe_auroc(yt, ys)
            auprc = safe_auprc(yt, ys)
            block[lbl] = {
                "auroc": None if auroc is None else round(auroc, 6),
                "auprc": None if auprc is None else round(auprc, 6),
                "sensitivity": round(tp / pos, 6) if pos > 0 else None,
                "specificity": round(tn / neg, 6) if neg > 0 else None,
                "f1": round(float(f1_score(yt, pred, zero_division=0)), 6) if pos > 0 else None,
                "threshold": th,
                "support_pos": pos,
                "support_neg": neg,
                "support_total": int(yt.size),
            }
        return block

    slice_level = None
    slice_ll = None
    if y_slices and slice_thresholds is not None:
        y_sl_np = np.concatenate(y_slices, axis=0)
        p_sl_np = np.concatenate(p_slices, axis=0)
        slice_ll = round(weighted_multilabel_logloss(y_sl_np, np.clip(p_sl_np, 0.0, 1.0)), 6)
        slice_level = _cls_block(y_sl_np, p_sl_np, slice_thresholds)

    case_ll = round(weighted_multilabel_logloss(y_ca_np, np.clip(p_ca_np, 0.0, 1.0)), 6)
    case_level = _cls_block(y_ca_np, p_ca_np, case_thresholds)
    group_c = {
        "slice_weighted_logloss": slice_ll,
        "case_weighted_logloss": case_ll,
        "slice_level": slice_level,
        "case_level": case_level,
        "any_ich_spec_at_sens95": specificity_at_sensitivity(y_ca_np[:, 0], p_ca_np[:, 0], target_sens=0.95),
    }

    # Group D consistency, findings schema check & system runtime.
    schema_errors: list[str] = []
    for tag, (s_rec, s_res) in schema_samples.items():
        payload = build_findings_v1_payload(
            s_rec, s_res, case_thresholds["Any_ICH"], model_name=model_name, model_version=model_version
        )
        for err in validate_findings(payload):
            schema_errors.append(f"{tag}: {err}")

    case_agreement = compute_case_level_agreement(
        np.asarray(cls_case_bins, dtype=bool),
        np.asarray(seg_case_bins, dtype=bool),
        np.asarray(case_is_normal, dtype=bool),
    )
    slice_agreement = (
        compute_slice_level_agreement(
            np.concatenate(cls_slice_bins, axis=0),
            np.concatenate(seg_slice_bins, axis=0),
            np.concatenate(slice_is_normal, axis=0),
        )
        if cls_slice_bins
        else None
    )

    group_d = {
        "combined": _summarize_conflicts(st_all, len(records)),
        "diseased_only": _summarize_conflicts(st_dis, len(diseased_rows)),
        "normal_only": _summarize_conflicts(st_nor, len(normal_rows)),
        "disagreement_by_subtype": {
            s: {**disagreement_by_sub[s], "total": disagreement_by_sub[s]["cls_only"] + disagreement_by_sub[s]["seg_only"]}
            for s in SUBTYPES
        },
        "cls_seg_agreement": {
            "case_level": case_agreement,
            "slice_level": slice_agreement,
        },
        "schema_v1_check_passed": len(schema_errors) == 0,
        "schema_v1_errors": schema_errors,
        "latency_mean_s": round(float(np.mean(latencies)), 4),
        "latency_max_s": round(float(np.max(latencies)), 4),
        "peak_vram_gb": None if peak_vram_gb is None else round(float(peak_vram_gb), 3),
    }

    per_case_metrics = [
        {
            "case_id": r["case_id"],
            "gt_vol_ml": r["gt_vol_ml"],
            "pred_vol_ml": r["pred_vol_ml"],
            "whole_ich_dice": r["whole_ich_dice_3d"],
            "size_bucket": r["size_bucket"],
            "per_subtype_dice": dict(r["subtype_dice"]),
        }
        for r in diseased_rows
    ]
    nb80_fp_vol_ml = {r["case_id"]: r["pred_vol_ml"] for r in normal_rows}

    report = {
        "model_name": model_name,
        "model_version": model_version,
        "num_total_cases": len(records),
        "group_a_whole_ich": group_a,
        "group_b_5subtype": group_b,
        "group_c_classification": group_c,
        "group_d_consistency_and_system": group_d,
        "per_case_metrics": per_case_metrics,
        "nb80_fp_vol_ml": nb80_fp_vol_ml,
    }
    report["go_nogo_gates"] = evaluate_go_nogo_gates(report)
    return report
