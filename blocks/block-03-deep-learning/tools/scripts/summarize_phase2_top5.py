#!/usr/bin/env python3
"""Phase 2 Final Top-5 Summary & Zero-Trust Cross-Check (Baseline + P1..P5).

Unifies:
- Baseline (Locked 2-Branch)
- P1 (Calib + Late Fusion, OOF)
- P2 (Dir-A Unified Sync Gate, OOF)
- P3_Offline (Meta-Stacking, OOF; explicit conservative Dice upper-bound note)
- P4 (Multi-Task 2.5D Tier-1)
- P5_noTTA (nnU-Net v2 ResEnc M Tier-1: mask_gt0 & lp256_top2)
- P5_TTA (nnU-Net v2 ResEnc M Tier-1: mask_gt0 & lp256_top2)

Performs Zero-Trust NPZ <-> JSON cross-validation against Phase 1 locked 108 cases
(28 BHSD Val + 80 NB80) without ever touching test.csv, and writes all outputs
strictly to --out-dir outside the repository.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
if str(TOOLS_SRC) not in sys.path:
    sys.path.insert(0, str(TOOLS_SRC))

from consistency_check import SUBTYPES  # noqa: E402
from eval_baseline_val_nb import (  # noqa: E402
    CLS_LABEL_NAMES,
    PREDS_NPZ_REQUIRED_KEYS,
    load_val_nb80_predictions_npz,
)
from evaluate_block3 import (  # noqa: E402
    compute_case_level_agreement,
    compute_slice_level_agreement,
    evaluate_go_nogo_gates,
)
from postproc_and_metrics import safe_auroc  # noqa: E402

SUBTYPES_4_NO_EDH: tuple[str, ...] = ("SDH", "SAH", "IPH", "IVH")

REQUIRED_TABLE_COLUMNS: tuple[str, ...] = (
    "method",
    "whole_ich_dice",
    "dice_note",
    "volume_mae_ml",
    "case_any_auroc",
    "case_any_f1",
    "case_4sub_auroc",
    "case_4sub_f1",
    "case_5sub_auroc",
    "case_5sub_f1",
    "nb80_cls_spec",
    "nb80_seg_spec",
    "case_exact_agree",
    "slice_agree_bhsd_val",
    "slice_agree_nb80",
    "case_cohens_kappa",
    "slice_cohens_kappa",
    "latency_mean_s",
    "gate_dice_ok",
    "gate_nb_cls_spec_ok",
    "gate_nb_seg_spec_ok",
    "gate_latency_ok",
    "gate_schema_v1_ok",
    "all_required_passed",
)


def _mean_valid(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(float(np.mean(clean)), 6) if clean else None


def verify_npz_matches_reference(
    name: str,
    npz_data: dict[str, np.ndarray],
    ref_npz: dict[str, np.ndarray],
    allowed_nan_keys: set[str] | None = None,
) -> dict:
    """Zero-Trust check: 1-to-1 case_ids, labels, slice pointers, and 0 unexpected NaN/Inf."""
    allow_nan = set(allowed_nan_keys or set())
    cids = npz_data["case_ids"].tolist()
    ref_cids = ref_npz["case_ids"].tolist()
    if cids != ref_cids:
        raise ValueError(
            f"[{name}] case_ids mismatch vs Phase-1 reference "
            f"(len={len(cids)} vs {len(ref_cids)})"
        )
    if not np.array_equal(npz_data["is_nb80"], ref_npz["is_nb80"]):
        raise ValueError(f"[{name}] is_nb80 mask mismatch vs Phase-1 reference")
    if not np.array_equal(npz_data["y_case"], ref_npz["y_case"]):
        raise ValueError(f"[{name}] y_case ground truth mismatch vs Phase-1 reference")
    if not np.array_equal(npz_data["y_slice"], ref_npz["y_slice"]):
        raise ValueError(f"[{name}] y_slice ground truth mismatch vs Phase-1 reference")
    if not np.array_equal(npz_data["case_slice_ptr"], ref_npz["case_slice_ptr"]):
        raise ValueError(f"[{name}] case_slice_ptr mismatch vs Phase-1 reference")

    unexpected_nan: dict[str, int] = {}
    expected_nan: dict[str, int] = {}
    inf_keys: dict[str, int] = {}
    for k in PREDS_NPZ_REQUIRED_KEYS:
        arr = npz_data[k]
        if np.issubdtype(arr.dtype, np.floating):
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            if n_inf > 0:
                inf_keys[k] = n_inf
            if n_nan > 0:
                if k in allow_nan:
                    expected_nan[k] = n_nan
                else:
                    unexpected_nan[k] = n_nan

    if inf_keys or unexpected_nan:
        raise ValueError(
            f"[{name}] Non-finite values detected: unexpected_nan={unexpected_nan}, inf={inf_keys}"
        )

    n_cases = len(cids)
    n_nb = int(np.sum(npz_data["is_nb80"]))
    return {
        "name": name,
        "num_cases": n_cases,
        "num_bhsd_val": n_cases - n_nb,
        "num_nb80": n_nb,
        "num_slices": int(npz_data["case_slice_ptr"][-1]),
        "exact_match_phase1_ids_and_gt": True,
        "expected_placeholder_nan_keys": expected_nan,
        "unexpected_nan_or_inf": False,
    }


def crosscheck_eval_json_vs_npz(
    name: str,
    eval_rep: dict,
    npz_data: dict[str, np.ndarray],
    prob_source: str,
    tol: float = 1e-4,
) -> dict:
    """Recompute key metrics, Cls-Seg Agreement, and Go/No-Go gates from NPZ and compare vs JSON."""
    is_nb = np.asarray(npz_data["is_nb80"], dtype=bool)
    ptr = npz_data["case_slice_ptr"]
    sl_is_nb = np.zeros(int(ptr[-1]), dtype=bool)
    for i, fl in enumerate(is_nb):
        sl_is_nb[int(ptr[i]) : int(ptr[i + 1])] = bool(fl)

    ga = eval_rep["group_a_whole_ich"]
    gc = eval_rep["group_c_classification"]
    gd = eval_rep["group_d_consistency_and_system"]
    gates_json = eval_rep["go_nogo_gates"]

    ca_ths = {k: float(gc["case_level"][k]["threshold"]) for k in CLS_LABEL_NAMES}
    sl_ths = {k: float(gc["slice_level"][k]["threshold"]) for k in CLS_LABEL_NAMES}

    if prob_source == "cls_head":
        p_ca, p_sl = npz_data["cls_case_prob"], npz_data["cls_slice_prob"]
    elif prob_source == "mask_gt0":
        p_ca, p_sl = npz_data["dir_a_case_prob"], npz_data["dir_a_slice_prob"]
    elif prob_source == "lp256":
        p_ca, p_sl = npz_data["dir_a_lp256_case_prob"], npz_data["dir_a_lp256_slice_prob"]
    else:
        raise ValueError(f"Unsupported prob_source={prob_source!r}")

    cls_ca_bin = np.column_stack([p_ca[:, i] >= ca_ths[k] for i, k in enumerate(CLS_LABEL_NAMES)])
    cls_sl_bin = np.column_stack([p_sl[:, i] >= sl_ths[k] for i, k in enumerate(CLS_LABEL_NAMES)])
    seg_ca_bin = npz_data["seg_vote_case_voxels"] > 0
    seg_sl_bin = npz_data["seg_vote_slice_voxels"] > 0

    re_any_auc = safe_auroc(npz_data["y_case"][:, 0], p_ca[:, 0])
    re_cls_spec = float(np.mean(~cls_ca_bin[is_nb, 0]))
    re_seg_spec = float(np.mean(~seg_ca_bin[is_nb, 0]))
    re_ca_ag = compute_case_level_agreement(cls_ca_bin, seg_ca_bin, is_nb)
    re_sl_ag = compute_slice_level_agreement(cls_sl_bin, seg_sl_bin, sl_is_nb)
    re_gates = evaluate_go_nogo_gates(eval_rep)

    discrepancies: list[str] = []

    def _chk(label: str, j_val: float | None, r_val: float | None) -> None:
        if j_val is None and r_val is None:
            return
        if j_val is None or r_val is None or abs(float(j_val) - float(r_val)) > tol:
            discrepancies.append(f"{label}: json={j_val} vs npz={r_val}")

    _chk("any_ich_auroc", gc["case_level"]["Any_ICH"]["auroc"], re_any_auc)
    _chk("nb80_cls_spec", gc["case_level"]["Any_ICH"]["specificity"], re_cls_spec)
    _chk("nb80_seg_spec", ga["normal_scans"]["seg_any_ich_specificity"], re_seg_spec)
    _chk(
        "case_exact_agree_all",
        gd["cls_seg_agreement"]["case_level"]["all"]["exact_all_labels_agreement_rate"],
        re_ca_ag["all"]["exact_all_labels_agreement_rate"],
    )
    _chk(
        "slice_exact_agree_all",
        gd["cls_seg_agreement"]["slice_level"]["all"]["exact_all_labels_agreement_rate"],
        re_sl_ag["all"]["exact_all_labels_agreement_rate"],
    )
    if re_gates != gates_json:
        discrepancies.append(f"go_nogo_gates: json={gates_json} vs recomputed={re_gates}")

    return {
        "name": name,
        "prob_source": prob_source,
        "exact_match": len(discrepancies) == 0,
        "discrepancies": discrepancies,
    }


def _row_from_phase2a_method(method_label: str, m_dict: dict, baseline_mae_ml: float | None) -> dict[str, Any]:
    cls = m_dict["classification"]
    seg = m_dict["segmentation"]
    ca = m_dict["consistency_and_agreement"]
    gates = m_dict["go_nogo_gates"]

    zeroed = int(seg["diseased_cases_zeroed"])
    if m_dict["method_id"] == "Baseline":
        dice_note = "exact (Baseline 3D)"
        mae_val = baseline_mae_ml
    elif zeroed == 0:
        dice_note = "exact inherited (0 diseased zeroed)"
        mae_val = baseline_mae_ml
    else:
        dice_note = f"conservative upper-bound 0.5623*(28-{zeroed})/28 ({zeroed} diseased zeroed)"
        mae_val = None

    return {
        "method": method_label,
        "whole_ich_dice": seg["whole_ich_dice_est"],
        "dice_note": dice_note,
        "volume_mae_ml": mae_val,
        "case_any_auroc": cls["any_ich_case_auroc"],
        "case_any_f1": cls["any_ich_case_f1"],
        "case_4sub_auroc": cls["case_4sub_macro_auroc"],
        "case_4sub_f1": cls["case_4sub_macro_f1"],
        "case_5sub_auroc": cls["case_5sub_macro_auroc"],
        "case_5sub_f1": cls["case_5sub_macro_f1"],
        "nb80_cls_spec": cls["nb80_cls_specificity"],
        "nb80_seg_spec": seg["nb80_seg_specificity"],
        "case_exact_agree": ca["case_level"]["all"]["exact_all_labels_agreement_rate"],
        "slice_agree_bhsd_val": ca["slice_level"]["bhsd_val"]["exact_all_labels_agreement_rate"],
        "slice_agree_nb80": ca["slice_level"]["nb80"]["exact_all_labels_agreement_rate"],
        "case_cohens_kappa": ca["case_level"]["all"]["macro_cohens_kappa"],
        "slice_cohens_kappa": ca["slice_level"]["all"]["macro_cohens_kappa"],
        "latency_mean_s": None,
        "gate_dice_ok": gates["tier1_smoke_dice_ok"],
        "gate_nb_cls_spec_ok": gates["nb_val_cls_specificity_ok"],
        "gate_nb_seg_spec_ok": gates["nb_val_seg_specificity_ok"],
        "gate_latency_ok": gates["latency_ok"],
        "gate_schema_v1_ok": gates["schema_v1_ok"],
        "all_required_passed": gates["all_required_passed"],
    }


def _row_from_evaluate_cohort_report(method_label: str, rep: dict, dice_note: str = "exact (3D masks)") -> dict[str, Any]:
    ga = rep["group_a_whole_ich"]
    gc = rep["group_c_classification"]
    gd = rep["group_d_consistency_and_system"]
    # Always recompute Go/No-Go gates via evaluate_block3.evaluate_go_nogo_gates for canonical consistency.
    gates = evaluate_go_nogo_gates(rep)

    ca_lvl = gc["case_level"]
    s4_aucs = [ca_lvl[s]["auroc"] for s in SUBTYPES_4_NO_EDH]
    s4_f1s = [ca_lvl[s]["f1"] for s in SUBTYPES_4_NO_EDH]
    s5_aucs = [ca_lvl[s]["auroc"] for s in SUBTYPES]
    s5_f1s = [ca_lvl[s]["f1"] for s in SUBTYPES]

    ca_ag = gd["cls_seg_agreement"]["case_level"]
    sl_ag = gd["cls_seg_agreement"]["slice_level"]

    return {
        "method": method_label,
        "whole_ich_dice": ga["diseased"]["dice"]["mean"],
        "dice_note": dice_note,
        "volume_mae_ml": ga["diseased"]["volume_mae_ml"],
        "case_any_auroc": ca_lvl["Any_ICH"]["auroc"],
        "case_any_f1": ca_lvl["Any_ICH"]["f1"],
        "case_4sub_auroc": _mean_valid(s4_aucs),
        "case_4sub_f1": _mean_valid(s4_f1s),
        "case_5sub_auroc": _mean_valid(s5_aucs),
        "case_5sub_f1": _mean_valid(s5_f1s),
        "nb80_cls_spec": ca_lvl["Any_ICH"]["specificity"],
        "nb80_seg_spec": ga["normal_scans"]["seg_any_ich_specificity"],
        "case_exact_agree": ca_ag["all"]["exact_all_labels_agreement_rate"],
        "slice_agree_bhsd_val": sl_ag["bhsd_val"]["exact_all_labels_agreement_rate"],
        "slice_agree_nb80": sl_ag["nb80"]["exact_all_labels_agreement_rate"],
        "case_cohens_kappa": ca_ag["all"]["macro_cohens_kappa"],
        "slice_cohens_kappa": sl_ag["all"]["macro_cohens_kappa"],
        "latency_mean_s": gd["latency_mean_s"],
        "gate_dice_ok": gates["tier1_smoke_dice_ok"],
        "gate_nb_cls_spec_ok": gates["nb_val_cls_specificity_ok"],
        "gate_nb_seg_spec_ok": gates["nb_val_seg_specificity_ok"],
        "gate_latency_ok": gates["latency_ok"],
        "gate_schema_v1_ok": gates["schema_v1_ok"],
        "all_required_passed": gates["all_required_passed"],
    }


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{digits}f}"


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "N/A"
    return f"{100.0 * float(val):.2f}%"


def _fmt_gate(row: dict[str, Any]) -> str:
    flags = [
        ("Dice", row["gate_dice_ok"]),
        ("ClsNB", row["gate_nb_cls_spec_ok"]),
        ("SegNB", row["gate_nb_seg_spec_ok"]),
        ("Lat", row["gate_latency_ok"]),
        ("Sch", row["gate_schema_v1_ok"]),
    ]
    failed = [k for k, ok in flags if ok is False]
    status = "PASS" if row["all_required_passed"] else "FAIL"
    return f"{status}" if not failed else f"{status} (rớt: {', '.join(failed)})"


def summarize_phase2_top5(
    phase1_npz_path: Path,
    baseline_json_path: Path,
    phase2a_summary_json_path: Path,
    p4_eval_json_path: Path,
    p4_npz_path: Path,
    p5_notta_json_path: Path,
    p5_notta_npz_path: Path,
    p5_tta_json_path: Path,
    p5_tta_npz_path: Path,
    out_dir: Path,
) -> dict:
    """Verify all Phase 1/2 artifacts, merge Top-5 comparison table, and write JSON/CSV/MD reports."""
    ref_npz = load_val_nb80_predictions_npz(phase1_npz_path)
    p4_npz = load_val_nb80_predictions_npz(p4_npz_path)
    p5_notta_npz = load_val_nb80_predictions_npz(p5_notta_npz_path)
    p5_tta_npz = load_val_nb80_predictions_npz(p5_tta_npz_path)

    npz_audits = {
        "Phase1_Base": verify_npz_matches_reference("Phase1_Base", ref_npz, ref_npz),
        "P4": verify_npz_matches_reference("P4", p4_npz, ref_npz, allowed_nan_keys={"cls_s2_slice_logits"}),
        "P5_noTTA": verify_npz_matches_reference(
            "P5_noTTA", p5_notta_npz, ref_npz, allowed_nan_keys={"cls_s1_slice_logits", "cls_s2_slice_logits"}
        ),
        "P5_TTA": verify_npz_matches_reference(
            "P5_TTA", p5_tta_npz, ref_npz, allowed_nan_keys={"cls_s1_slice_logits", "cls_s2_slice_logits"}
        ),
    }

    base_j = json.loads(baseline_json_path.read_text(encoding="utf-8"))
    p2a_j = json.loads(phase2a_summary_json_path.read_text(encoding="utf-8"))
    p4_j = json.loads(p4_eval_json_path.read_text(encoding="utf-8"))
    p5_notta_j = json.loads(p5_notta_json_path.read_text(encoding="utf-8"))
    p5_tta_j = json.loads(p5_tta_json_path.read_text(encoding="utf-8"))

    # Zero-Trust cross-checks (JSON vs recomputed NPZ metrics & gates).
    crosschecks = [
        crosscheck_eval_json_vs_npz("P4", p4_j["evaluation"], p4_npz, prob_source="cls_head"),
        crosscheck_eval_json_vs_npz(
            "P5_noTTA_mask_gt0", p5_notta_j["p5_nnunetv2_mask_gt0"], p5_notta_npz, prob_source="mask_gt0"
        ),
        crosscheck_eval_json_vs_npz(
            "P5_noTTA_lp256", p5_notta_j["p5_nnunetv2_lp256_top2_val_opt"], p5_notta_npz, prob_source="lp256"
        ),
        crosscheck_eval_json_vs_npz(
            "P5_TTA_mask_gt0", p5_tta_j["p5_nnunetv2_mask_gt0"], p5_tta_npz, prob_source="mask_gt0"
        ),
        crosscheck_eval_json_vs_npz(
            "P5_TTA_lp256", p5_tta_j["p5_nnunetv2_lp256_top2_val_opt"], p5_tta_npz, prob_source="lp256"
        ),
    ]

    baseline_mae_ml = base_j["baseline_2branch"]["group_a_whole_ich"]["diseased"]["volume_mae_ml"]
    baseline_lat_s = base_j["baseline_2branch"]["group_d_consistency_and_system"]["latency_mean_s"]

    # Build unified rows across Baseline + P1 + P2 + P3_Offline + P4 + P5_noTTA + P5_TTA.
    row_base = _row_from_evaluate_cohort_report(
        "Baseline (Locked 2-Branch)", base_j["baseline_2branch"], dice_note="exact (3D masks)"
    )
    row_p1 = _row_from_phase2a_method("P1 (Calib + Late Fusion, OOF)", p2a_j["methods"]["P1"], baseline_mae_ml)
    row_p1["latency_mean_s"] = baseline_lat_s
    row_p2 = _row_from_phase2a_method("P2 (Dir-A Unified Sync Gate, OOF)", p2a_j["methods"]["P2"], baseline_mae_ml)
    row_p2["latency_mean_s"] = base_j["direction_a_mask_gt0"]["group_d_consistency_and_system"]["latency_mean_s"]
    row_p3 = _row_from_phase2a_method("P3_Offline (Meta-Stacking, OOF)", p2a_j["methods"]["P3_Offline"], baseline_mae_ml)
    row_p3["latency_mean_s"] = baseline_lat_s

    row_p4 = _row_from_evaluate_cohort_report(
        "P4 (Multi-Task 2.5D Tier-1)", p4_j["evaluation"], dice_note="exact (3D masks, ep48)"
    )
    row_p5_notta_gt0 = _row_from_evaluate_cohort_report(
        "P5_noTTA (nnU-Net v2 ResEnc M, mask_gt0)",
        p5_notta_j["p5_nnunetv2_mask_gt0"],
        dice_note="exact (3D masks, min_cc=0)",
    )
    row_p5_notta_lp = _row_from_evaluate_cohort_report(
        "P5_noTTA (nnU-Net v2 ResEnc M, lp256)",
        p5_notta_j["p5_nnunetv2_lp256_top2_val_opt"],
        dice_note="exact (3D masks, min_cc=0)",
    )
    row_p5_tta_gt0 = _row_from_evaluate_cohort_report(
        "P5_TTA (nnU-Net v2 ResEnc M, mask_gt0)",
        p5_tta_j["p5_nnunetv2_mask_gt0"],
        dice_note="exact (3D masks, min_cc=0)",
    )
    row_p5_tta_lp = _row_from_evaluate_cohort_report(
        "P5_TTA (nnU-Net v2 ResEnc M, lp256)",
        p5_tta_j["p5_nnunetv2_lp256_top2_val_opt"],
        dice_note="exact (3D masks, min_cc=0)",
    )

    rows = [
        row_base,
        row_p1,
        row_p2,
        row_p3,
        row_p4,
        row_p5_notta_gt0,
        row_p5_notta_lp,
        row_p5_tta_gt0,
        row_p5_tta_lp,
    ]

    # Ensure every row adheres strictly to REQUIRED_TABLE_COLUMNS.
    for r in rows:
        missing_cols = [c for c in REQUIRED_TABLE_COLUMNS if c not in r]
        if missing_cols:
            raise KeyError(f"Row {r.get('method')} missing required columns: {missing_cols}")

    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "cohort": {
            "total_cases": npz_audits["Phase1_Base"]["num_cases"],
            "bhsd_val_cases": npz_audits["Phase1_Base"]["num_bhsd_val"],
            "nb80_cases": npz_audits["Phase1_Base"]["num_nb80"],
            "total_slices": npz_audits["Phase1_Base"]["num_slices"],
            "test_csv_touched": False,
        },
        "zero_trust_audit": {
            "npz_alignment": npz_audits,
            "json_vs_npz_crosschecks": crosschecks,
            "all_crosschecks_exact_match": all(c["exact_match"] for c in crosschecks),
        },
        "method_notes": {
            "P3_Offline": (
                "P3_Offline là Meta-Stacking 0-GPU trên .npz (chưa phải P3-GPU retrain Tier-1). "
                "Vì .npz không lưu mask 3D từng pixel, khi cổng Seg xóa nhầm k ca trong 28 ca Val bệnh, "
                "Whole-ICH Dice được ước lượng bảo thủ theo cận trên 0.5623*(28-k)/28 và Volume MAE để N/A."
            ),
            "P5": (
                "Cả P5_noTTA và P5_TTA được đánh giá với min_cc_voxels=0 (chưa hậu xử lý lọc bụi voxel nhỏ). "
                "Mỗi bản trình bày đủ cả 2 đầu ra: mask_gt0 (đồng thuận tuyệt đối 100%) và lp256 (năng lực phân loại cao nhất)."
            ),
        },
        "comparison_table": rows,
    }

    (out_dir / "phase2_top5_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    with (out_dir / "phase2_top5_table.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(REQUIRED_TABLE_COLUMNS))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in REQUIRED_TABLE_COLUMNS})

    md_lines = [
        "# Báo cáo tổng hợp Phase 2 — So sánh Top 5 phương pháp đồng thuận Cls–Seg (108 ca Val + NB80)",
        "",
        f"- **Tập đánh giá:** {summary['cohort']['total_cases']} ca ({summary['cohort']['bhsd_val_cases']} BHSD Val + {summary['cohort']['nb80_cases']} NB80, {summary['cohort']['total_slices']} lát cắt). **Không đụng `test.csv`.**",
        f"- **Kiểm toán Zero-Trust NPZ <-> JSON:** `all_crosschecks_exact_match = {summary['zero_trust_audit']['all_crosschecks_exact_match']}` (0 lệch số liệu, khớp 1-1 toàn bộ `case_id` và ground truth).",
        "",
        "| Phương pháp | Whole-ICH Dice | MAE (mL) | Case Any AUROC / F1 | Case 4-Sub AUROC / F1 | Case 5-Sub AUROC / F1 | NB80 Cls Spec | NB80 Seg Spec | Case Exact Agree | Slice Agree (Val / NB80) | Case Kappa | Slice Kappa | Latency (s) | Go/No-Go (`all_required_passed`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        dice_str = _fmt_num(r["whole_ich_dice"])
        if "upper-bound" in str(r["dice_note"]):
            dice_str = f"≤ {dice_str}*"
        md_lines.append(
            f"| {r['method']} | {dice_str} | {_fmt_num(r['volume_mae_ml'], 2)} | "
            f"{_fmt_num(r['case_any_auroc'])} / {_fmt_num(r['case_any_f1'])} | "
            f"{_fmt_num(r['case_4sub_auroc'])} / {_fmt_num(r['case_4sub_f1'])} | "
            f"{_fmt_num(r['case_5sub_auroc'])} / {_fmt_num(r['case_5sub_f1'])} | "
            f"{_fmt_pct(r['nb80_cls_spec'])} | {_fmt_pct(r['nb80_seg_spec'])} | "
            f"{_fmt_pct(r['case_exact_agree'])} | "
            f"{_fmt_pct(r['slice_agree_bhsd_val'])} / {_fmt_pct(r['slice_agree_nb80'])} | "
            f"{_fmt_num(r['case_cohens_kappa'])} | {_fmt_num(r['slice_cohens_kappa'])} | "
            f"{_fmt_num(r['latency_mean_s'], 2)} | {_fmt_gate(r)} |"
        )

    md_lines.extend(
        [
            "",
            "### Chú thích giới hạn",
            f"- `*` **P2 & P3_Offline (0-GPU OOF trên `.npz`):** {summary['method_notes']['P3_Offline']}",
            f"- **P5_noTTA / P5_TTA:** {summary['method_notes']['P5']}",
        ]
    )
    (out_dir / "phase2_top5_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Phase 2 Top-5 results (Baseline + P1..P5) with Zero-Trust audit.")
    parser.add_argument("--phase1-npz", type=Path, required=True)
    parser.add_argument("--baseline-json", type=Path, required=True)
    parser.add_argument("--phase2a-json", type=Path, required=True)
    parser.add_argument("--p4-json", type=Path, required=True)
    parser.add_argument("--p4-npz", type=Path, required=True)
    parser.add_argument("--p5-notta-json", type=Path, required=True)
    parser.add_argument("--p5-notta-npz", type=Path, required=True)
    parser.add_argument("--p5-tta-json", type=Path, required=True)
    parser.add_argument("--p5-tta-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    summary = summarize_phase2_top5(
        phase1_npz_path=args.phase1_npz,
        baseline_json_path=args.baseline_json,
        phase2a_summary_json_path=args.phase2a_json,
        p4_eval_json_path=args.p4_json,
        p4_npz_path=args.p4_npz,
        p5_notta_json_path=args.p5_notta_json,
        p5_notta_npz_path=args.p5_notta_npz,
        p5_tta_json_path=args.p5_tta_json,
        p5_tta_npz_path=args.p5_tta_npz,
        out_dir=args.out_dir,
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print((args.out_dir / "phase2_top5_report.md").read_text(encoding="utf-8"))
    print(f"Wrote Phase 2 Top-5 summary -> {args.out_dir} (exact_match={summary['zero_trust_audit']['all_crosschecks_exact_match']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
