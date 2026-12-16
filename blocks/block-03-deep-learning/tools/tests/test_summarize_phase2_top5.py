"""Unit tests for summarize_phase2_top5.py: schema completeness, 108-case matching, and Go/No-Go logic."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
TOOLS_SCRIPTS = BLOCK3_ROOT / "tools" / "scripts"
for _p in (TOOLS_SRC, TOOLS_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_baseline_val_nb import (  # noqa: E402
    CLS_LABEL_NAMES,
    prob_to_logit,
    save_val_nb80_predictions_npz,
)
from evaluate_block3 import (  # noqa: E402
    compute_case_level_agreement,
    compute_slice_level_agreement,
    evaluate_go_nogo_gates,
)
from postproc_and_metrics import safe_auroc  # noqa: E402
from summarize_phase2_top5 import (  # noqa: E402
    REQUIRED_TABLE_COLUMNS,
    summarize_phase2_top5,
    verify_npz_matches_reference,
)


def _make_fake_108_npz(dest: Path, nb_seg_clean_count: int = 80, single_stage: str = "none") -> tuple[Path, dict]:
    """Create a 108-case (28 BHSD Val + 80 NB80) synthetic NPZ + matching evaluate_cohort dict."""
    records = []
    n_val, n_nb = 28, 80
    for idx in range(n_val + n_nb):
        is_nb = idx >= n_val
        cid = f"ID_{'nb' if is_nb else 'va'}{idx:04d}_ID_s{idx:04d}"
        z_len = 2
        y_sl = np.zeros((z_len, 6), dtype=np.int8)
        if not is_nb:
            sub = 1 + (idx % 5)
            y_sl[0, 0] = 1
            y_sl[0, sub] = 1
        y_ca = (np.max(y_sl, axis=0) > 0).astype(np.int8)

        # Clean high-separation probabilities.
        p_sl = np.where(y_sl > 0, 0.90, 0.05).astype(np.float32)
        p_ca = np.max(p_sl, axis=0).astype(np.float32)

        # Seg voxels: diseased all positive; NB has (n_nb - nb_seg_clean_count) FP scans.
        seg_sl = np.zeros((z_len, 6), dtype=np.int64)
        if not is_nb:
            seg_sl[0, 0] = 100
            seg_sl[0, 1 + (idx % 5)] = 100
        elif (idx - n_val) >= nb_seg_clean_count:
            seg_sl[0, 0] = 30
            seg_sl[0, 2] = 30
        seg_ca = seg_sl.sum(axis=0)

        s1_l = np.full((z_len, 6), np.nan, dtype=np.float32) if single_stage == "p5" else prob_to_logit(p_sl)
        s2_l = (
            np.full((z_len, 6), np.nan, dtype=np.float32)
            if single_stage in ("p4", "p5")
            else prob_to_logit(p_sl)
        )
        dir_a_sl = np.where(seg_sl > 0, 0.90, 0.0).astype(np.float32)
        dir_a_ca = np.max(dir_a_sl, axis=0).astype(np.float32)

        records.append(
            {
                "case_id": cid,
                "is_nb80": is_nb,
                "voxel_volume_ml": 0.001,
                "spacing_mm": (5.0, 0.5, 0.5),
                "y_case": y_ca,
                "y_slice": y_sl,
                "cls_case_prob": p_ca,
                "cls_slice_prob": p_sl,
                "cls_case_logits": prob_to_logit(p_ca),
                "cls_slice_logits": prob_to_logit(p_sl),
                "cls_s1_slice_logits": s1_l,
                "cls_s2_slice_logits": s2_l,
                "dir_a_case_prob": dir_a_ca,
                "dir_a_slice_prob": dir_a_sl,
                "dir_a_lp256_case_prob": p_ca,
                "dir_a_lp256_slice_prob": p_sl,
                "dir_a_top20_case_prob": p_ca,
                "dir_a_top20_slice_prob": p_sl,
                "seg_case_voxels": seg_ca,
                "seg_slice_voxels": seg_sl,
                "seg_vote_case_voxels": seg_ca,
                "seg_vote_slice_voxels": seg_sl,
                "seg_slice_max_prob": p_sl,
            }
        )

    out_npz = save_val_nb80_predictions_npz(dest, records)
    with np.load(out_npz, allow_pickle=False) as d:
        arrs = {k: d[k] for k in d.files}
    return out_npz, arrs


def _build_matching_eval_report(
    arrs: dict[str, np.ndarray],
    prob_source: str,
    dice_mean: float,
    mae_ml: float,
    latency_s: float,
) -> dict:
    """Build an evaluate_cohort-compatible dict matching arrs exactly."""
    is_nb = arrs["is_nb80"].astype(bool)
    ptr = arrs["case_slice_ptr"]
    sl_is_nb = np.zeros(int(ptr[-1]), dtype=bool)
    for i, fl in enumerate(is_nb):
        sl_is_nb[int(ptr[i]) : int(ptr[i + 1])] = bool(fl)

    if prob_source == "cls_head":
        p_ca, p_sl, th = arrs["cls_case_prob"], arrs["cls_slice_prob"], 0.5
    elif prob_source == "mask_gt0":
        p_ca, p_sl, th = arrs["dir_a_case_prob"], arrs["dir_a_slice_prob"], 1e-9
    else:
        p_ca, p_sl, th = arrs["dir_a_lp256_case_prob"], arrs["dir_a_lp256_slice_prob"], 0.5

    y_ca, y_sl = arrs["y_case"], arrs["y_slice"]
    cls_ca_bin = p_ca >= th
    cls_sl_bin = p_sl >= th
    seg_ca_bin = arrs["seg_vote_case_voxels"] > 0
    seg_sl_bin = arrs["seg_vote_slice_voxels"] > 0

    case_lvl = {}
    slice_lvl = {}
    for col, lbl in enumerate(CLS_LABEL_NAMES):
        yt = y_ca[:, col]
        pr = cls_ca_bin[:, col].astype(int)
        neg = int(np.sum(yt == 0))
        tn = int(np.sum((pr == 0) & (yt == 0)))
        tp = int(np.sum((pr == 1) & (yt == 1)))
        pos = int(np.sum(yt == 1))
        fp = int(np.sum((pr == 1) & (yt == 0)))
        f1 = (2.0 * tp / (2.0 * tp + fp + (pos - tp))) if pos > 0 else None
        case_lvl[lbl] = {
            "auroc": round(float(safe_auroc(yt, p_ca[:, col]) or 0.0), 6),
            "f1": round(float(f1), 6),
            "specificity": round(tn / neg, 6) if neg > 0 else None,
            "threshold": th,
        }
        slice_lvl[lbl] = {
            "auroc": round(float(safe_auroc(y_sl[:, col], p_sl[:, col]) or 0.0), 6),
            "threshold": th,
        }

    seg_spec = float(np.mean(~seg_ca_bin[is_nb, 0]))
    rep = {
        "group_a_whole_ich": {
            "diseased": {"num_cases": 28, "dice": {"mean": dice_mean}, "volume_mae_ml": mae_ml},
            "normal_scans": {"num_cases": 80, "seg_any_ich_specificity": round(seg_spec, 6)},
        },
        "group_c_classification": {"case_level": case_lvl, "slice_level": slice_lvl},
        "group_d_consistency_and_system": {
            "cls_seg_agreement": {
                "case_level": compute_case_level_agreement(cls_ca_bin, seg_ca_bin, is_nb),
                "slice_level": compute_slice_level_agreement(cls_sl_bin, seg_sl_bin, sl_is_nb),
            },
            "schema_v1_check_passed": True,
            "latency_mean_s": latency_s,
            "latency_max_s": latency_s + 1.0,
        },
    }
    rep["go_nogo_gates"] = evaluate_go_nogo_gates(rep)
    return rep


def _make_phase2a_method_block(method_id: str, dice_est: float, zeroed: int, nb_cls_spec: float, nb_seg_spec: float) -> dict:
    gates = evaluate_go_nogo_gates(
        {
            "group_a_whole_ich": {
                "diseased": {"num_cases": 28, "dice": {"mean": dice_est}},
                "normal_scans": {"num_cases": 80, "seg_any_ich_specificity": nb_seg_spec},
            },
            "group_c_classification": {"case_level": {"Any_ICH": {"specificity": nb_cls_spec}}},
            "group_d_consistency_and_system": {
                "schema_v1_check_passed": True,
                "latency_mean_s": 3.0,
                "latency_max_s": 5.0,
            },
        }
    )
    ag_stub = {
        "all": {"exact_all_labels_agreement_rate": 0.5, "macro_cohens_kappa": 0.5},
        "bhsd_val": {"exact_all_labels_agreement_rate": 0.6, "macro_cohens_kappa": 0.6},
        "nb80": {"exact_all_labels_agreement_rate": 0.7, "macro_cohens_kappa": 0.4},
    }
    return {
        "method_id": method_id,
        "classification": {
            "any_ich_case_auroc": 0.90,
            "any_ich_case_f1": 0.80,
            "case_4sub_macro_auroc": 0.88,
            "case_4sub_macro_f1": 0.65,
            "case_5sub_macro_auroc": 0.86,
            "case_5sub_macro_f1": 0.60,
            "nb80_cls_specificity": nb_cls_spec,
        },
        "segmentation": {
            "whole_ich_dice_est": dice_est,
            "diseased_cases_zeroed": zeroed,
            "nb80_seg_specificity": nb_seg_spec,
        },
        "consistency_and_agreement": {"case_level": ag_stub, "slice_level": ag_stub},
        "go_nogo_gates": gates,
    }


def test_summarize_phase2_top5_schema_108_cases_and_go_nogo_gates(tmp_path: Path) -> None:
    """Verify full output schema, 108-case alignment, P3_Offline note, and Go/No-Go pass/fail logic."""
    p1_path, p1_arrs = _make_fake_108_npz(tmp_path / "p1.npz", nb_seg_clean_count=10, single_stage="none")
    # P4 fails SegNB (60/80 = 75%), P5_TTA passes ALL gates (76/80 = 95% SegNB & ClsNB, Dice=0.61).
    p4_path, p4_arrs = _make_fake_108_npz(tmp_path / "p4.npz", nb_seg_clean_count=60, single_stage="p4")
    p5n_path, p5n_arrs = _make_fake_108_npz(tmp_path / "p5n.npz", nb_seg_clean_count=40, single_stage="p5")
    p5t_path, p5t_arrs = _make_fake_108_npz(tmp_path / "p5t.npz", nb_seg_clean_count=76, single_stage="p5")

    base_json = tmp_path / "base.json"
    base_json.write_text(
        json.dumps(
            {
                "baseline_2branch": _build_matching_eval_report(p1_arrs, "cls_head", 0.5623, 6.43, 4.0),
                "direction_a_mask_gt0": _build_matching_eval_report(p1_arrs, "mask_gt0", 0.5623, 6.43, 2.8),
            }
        ),
        encoding="utf-8",
    )

    p2a_json = tmp_path / "p2a.json"
    p2a_json.write_text(
        json.dumps(
            {
                "methods": {
                    "P1": _make_phase2a_method_block("P1", 0.5623, 0, 0.95, 0.1375),
                    "P2": _make_phase2a_method_block("P2", 0.4820, 4, 0.925, 0.925),
                    "P3_Offline": _make_phase2a_method_block("P3_Offline", 0.4016, 8, 0.9125, 0.9125),
                }
            }
        ),
        encoding="utf-8",
    )

    p4_json = tmp_path / "p4.json"
    p4_json.write_text(
        json.dumps({"evaluation": _build_matching_eval_report(p4_arrs, "cls_head", 0.561, 5.87, 0.24)}),
        encoding="utf-8",
    )
    p5n_json = tmp_path / "p5n.json"
    p5n_json.write_text(
        json.dumps(
            {
                "p5_nnunetv2_mask_gt0": _build_matching_eval_report(p5n_arrs, "mask_gt0", 0.613, 4.55, 10.4),
                "p5_nnunetv2_lp256_top2_val_opt": _build_matching_eval_report(p5n_arrs, "lp256", 0.613, 4.55, 10.4),
            }
        ),
        encoding="utf-8",
    )
    p5t_json = tmp_path / "p5t.json"
    p5t_json.write_text(
        json.dumps(
            {
                "p5_nnunetv2_mask_gt0": _build_matching_eval_report(p5t_arrs, "mask_gt0", 0.604, 4.64, 25.7),
                "p5_nnunetv2_lp256_top2_val_opt": _build_matching_eval_report(p5t_arrs, "lp256", 0.604, 4.64, 25.7),
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "summary_out"
    summary = summarize_phase2_top5(
        phase1_npz_path=p1_path,
        baseline_json_path=base_json,
        phase2a_summary_json_path=p2a_json,
        p4_eval_json_path=p4_json,
        p4_npz_path=p4_path,
        p5_notta_json_path=p5n_json,
        p5_notta_npz_path=p5n_path,
        p5_tta_json_path=p5t_json,
        p5_tta_npz_path=p5t_path,
        out_dir=out_dir,
    )

    assert (out_dir / "phase2_top5_summary.json").exists()
    assert (out_dir / "phase2_top5_table.csv").exists()
    assert (out_dir / "phase2_top5_report.md").exists()
    assert summary["cohort"]["total_cases"] == 108
    assert summary["cohort"]["bhsd_val_cases"] == 28
    assert summary["cohort"]["nb80_cases"] == 80
    assert summary["cohort"]["test_csv_touched"] is False
    assert summary["zero_trust_audit"]["all_crosschecks_exact_match"] is True

    with (out_dir / "phase2_top5_table.csv").open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
        assert tuple(csv_rows[0].keys()) == REQUIRED_TABLE_COLUMNS

    rows_by_name = {r["method"]: r for r in summary["comparison_table"]}
    assert "P3_Offline (Meta-Stacking, OOF)" in rows_by_name
    assert "0.5623*(28-8)/28" in rows_by_name["P3_Offline (Meta-Stacking, OOF)"]["dice_note"]
    # P4 has 75% Seg Spec -> must FAIL Go/No-Go even though Dice & Cls Spec pass.
    assert rows_by_name["P4 (Multi-Task 2.5D Tier-1)"]["gate_nb_seg_spec_ok"] is False
    assert rows_by_name["P4 (Multi-Task 2.5D Tier-1)"]["all_required_passed"] is False
    # P5_TTA mask_gt0 has 95% Seg & Cls Spec, Dice 0.604, latency 25.7s -> must PASS ALL gates.
    assert rows_by_name["P5_TTA (nnU-Net v2 ResEnc M, mask_gt0)"]["all_required_passed"] is True


def test_verify_npz_matches_reference_rejects_case_id_mismatch(tmp_path: Path) -> None:
    """Zero-Trust alignment check must fail loudly if any case_id differs from Phase-1 reference."""
    _, ref_arrs = _make_fake_108_npz(tmp_path / "ref.npz")
    bad_arrs = {k: v.copy() for k, v in ref_arrs.items()}
    bad_arrs["case_ids"][0] = "ID_leaked_test_case"
    with pytest.raises(ValueError, match="case_ids mismatch"):
        verify_npz_matches_reference("bad_npz", bad_arrs, ref_arrs)
