"""Unit tests for Phase 3A synchronized gate OOF benchmark, exact Dice bounds, and tightened gates."""

from __future__ import annotations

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

from eval_baseline_val_nb import CLS_LABEL_NAMES, prob_to_logit, save_val_nb80_predictions_npz  # noqa: E402
from evaluate_block3 import compute_case_level_agreement, compute_slice_level_agreement, evaluate_go_nogo_gates  # noqa: E402
from phase3a_sync_gate_oof import (  # noqa: E402
    compute_exact_dice_impact,
    evaluate_phase3_go_nogo_gates,
    run_phase3a_benchmark,
)
from postproc_and_metrics import safe_auroc  # noqa: E402


def _fake_eval_rep(dice_mean: float = 0.6128, zero_cases: list[str] | None = None, nb_seg_spec: float = 0.40) -> dict:
    zc = list(zero_cases or ["ID_va0000_ID_s0000"])
    return {
        "group_a_whole_ich": {
            "diseased": {
                "num_cases": 28,
                "dice": {"mean": dice_mean, "max": 0.94},
                "dice_zero_count": len(zc),
                "dice_zero_cases": zc,
                "volume_mae_ml": 4.55,
                "by_size": {
                    "Small (<5 mL)": {"count": 10, "mean": 0.44, "median": 0.45, "max": 0.80},
                    "Medium (5-25 mL)": {"count": 10, "mean": 0.64, "median": 0.56, "max": 0.93},
                    "Large (>25 mL)": {"count": 8, "mean": 0.79, "median": 0.82, "max": 0.94},
                },
            },
            "normal_scans": {"num_cases": 80, "seg_any_ich_specificity": nb_seg_spec},
        },
        "group_b_5subtype": {
            "macro_global_dice": 0.46,
            "macro_present_dice": 0.42,
            "per_subtype": {
                s: {"global_3d_dice": 0.40, "mean_present_dice": 0.40, "median_present_dice": 0.40}
                for s in ("EDH", "IPH", "IVH", "SAH", "SDH")
            },
        },
        "group_c_classification": {
            "case_level": {
                k: {"auroc": 0.95, "f1": 0.85, "sensitivity": 0.96, "specificity": 0.95, "threshold": 0.5}
                for k in CLS_LABEL_NAMES
            },
            "slice_level": {k: {"auroc": 0.95, "threshold": 0.5} for k in CLS_LABEL_NAMES},
        },
        "group_d_consistency_and_system": {
            "schema_v1_check_passed": True,
            "latency_mean_s": 10.5,
            "latency_max_s": 13.0,
        },
    }


def test_exact_dice_impact_zero_loss_for_dice_zero_case_and_size_bounds_for_others() -> None:
    """Zeroing a case already in dice_zero_cases causes exact 0.0 Dice loss; non-zero uses size-bucket bounds."""
    rep = _fake_eval_rep(dice_mean=0.6128, zero_cases=["ID_va0000_ID_s0000"])
    val_meta = {
        "ID_va0000_ID_s0000": {"gt_vol_ml": 0.3, "size_bucket": "Small (<5 mL)"},
        "ID_va0001_ID_s0001": {"gt_vol_ml": 1.2, "size_bucket": "Small (<5 mL)"},
    }

    # Case 1: Only the already-zero case is missed -> exact Dice == 0.6128 (NOT naive 0.6128*27/28 = 0.5909!).
    imp_exact = compute_exact_dice_impact(rep, ["ID_va0000_ID_s0000"], val_meta)
    assert imp_exact["all_missed_exact_in_json"] is True
    assert imp_exact["dice_exact"] == pytest.approx(0.6128, abs=1e-6)
    assert imp_exact["dice_lower_bound"] == pytest.approx(0.6128, abs=1e-6)

    # Case 2: Exact per-case Dice map supplied -> exact recomputation.
    imp_map = compute_exact_dice_impact(
        rep, ["ID_va0001_ID_s0001"], val_meta, per_case_dice_map={"ID_va0001_ID_s0001": 0.28}
    )
    assert imp_map["all_missed_exact_in_json"] is True
    assert imp_map["dice_exact"] == pytest.approx((0.6128 * 28.0 - 0.28) / 28.0, abs=1e-6)

    # Case 3: Non-zero case without per-case map -> mathematical [lower, upper] using Small max=0.80.
    imp_bnd = compute_exact_dice_impact(rep, ["ID_va0000_ID_s0000", "ID_va0001_ID_s0001"], val_meta)
    assert imp_bnd["all_missed_exact_in_json"] is False
    assert imp_bnd["dice_exact"] is None
    assert imp_bnd["dice_lower_bound"] == pytest.approx((0.6128 * 28.0 - 0.80) / 28.0, abs=1e-5)
    assert imp_bnd["dice_upper_bound"] == pytest.approx(0.6128, abs=1e-6)


def test_phase3_tightened_go_nogo_gates_enforce_consensus_and_sensitivity() -> None:
    """New Phase 3 gates must fail if Agreement < 95%, Kappa < 0.90, or Sensitivity < 92.8%."""
    rep = _fake_eval_rep(dice_mean=0.6128, nb_seg_spec=0.95)
    imp_ok = compute_exact_dice_impact(rep, [], {})

    # Passes all 9 gates.
    g_pass = evaluate_phase3_go_nogo_gates(
        rep, imp_ok, case_exact_agree_all=1.0, case_macro_kappa_all=1.0, slice_exact_agree_all=1.0, case_any_sensitivity=0.964
    )
    assert g_pass["all_required_passed"] is True

    # Fails clinical sensitivity (< 0.928, e.g. 25/28 = 0.8929).
    g_low_sens = evaluate_phase3_go_nogo_gates(
        rep, imp_ok, case_exact_agree_all=1.0, case_macro_kappa_all=1.0, slice_exact_agree_all=1.0, case_any_sensitivity=25 / 28
    )
    assert g_low_sens["clinical_sensitivity_ok"] is False
    assert g_low_sens["all_required_passed"] is False

    # Fails Case Exact Agreement (< 0.95) & Kappa (< 0.90).
    g_low_ag = evaluate_phase3_go_nogo_gates(
        rep, imp_ok, case_exact_agree_all=0.80, case_macro_kappa_all=0.82, slice_exact_agree_all=0.97, case_any_sensitivity=0.964
    )
    assert g_low_ag["case_exact_agreement_ok"] is False
    assert g_low_ag["case_kappa_ok"] is False
    assert g_low_ag["all_required_passed"] is False


def test_run_phase3a_benchmark_end_to_end_with_bias_warning_and_sweep(tmp_path: Path) -> None:
    """End-to-end synthetic 108-case run checks OOF zero overlap, bias warnings, and +/-0.10 sweeps."""
    rng = np.random.default_rng(2026)

    def _make_npz(dest: Path, p4_mode: bool = False) -> Path:
        recs = []
        for idx in range(108):
            is_nb = idx >= 28
            cid = f"ID_{'nb' if is_nb else 'va'}{idx:04d}_ID_s{idx:04d}"
            y_sl = np.zeros((2, 6), dtype=np.int8)
            if not is_nb:
                sub = 1 + (idx % 5)
                y_sl[0, 0] = 1
                y_sl[0, sub] = 1
            y_ca = (np.max(y_sl, axis=0) > 0).astype(np.int8)

            if not is_nb:
                p_sl = np.where(y_sl > 0, 0.96, 0.04).astype(np.float32)
                seg_sl = (y_sl.astype(np.int64) * 200)
                if idx == 0:  # 1 tiny case matching dice_zero_cases
                    p_sl[0, 0] = 0.55
                    seg_sl[0, 0] = 10
            else:
                p_sl = rng.uniform(0.02, 0.30, (2, 6)).astype(np.float32)
                seg_sl = np.zeros((2, 6), dtype=np.int64)
                if idx % 3 == 0:
                    seg_sl[0, 0] = 15
                    seg_sl[0, 2] = 15  # SDH dust
            p_ca = np.max(p_sl, axis=0).astype(np.float32)
            seg_ca = seg_sl.sum(axis=0)

            recs.append(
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
                    "cls_s1_slice_logits": prob_to_logit(p_sl) if p4_mode else np.full((2, 6), np.nan, dtype=np.float32),
                    "cls_s2_slice_logits": np.full((2, 6), np.nan, dtype=np.float32),
                    "dir_a_case_prob": p_ca,
                    "dir_a_slice_prob": p_sl,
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
        return save_val_nb80_predictions_npz(dest, recs)

    p4_npz = _make_npz(tmp_path / "p4.npz", p4_mode=True)
    p5n_npz = _make_npz(tmp_path / "p5n.npz", p4_mode=False)
    p5t_npz = _make_npz(tmp_path / "p5t.npz", p4_mode=False)

    rep = _fake_eval_rep(dice_mean=0.6128, zero_cases=["ID_va0000_ID_s0000"])
    p4_j = tmp_path / "p4.json"
    p4_j.write_text(json.dumps({"evaluation": rep}), encoding="utf-8")
    p5n_j = tmp_path / "p5n.json"
    p5n_j.write_text(json.dumps({"p5_nnunetv2_mask_gt0": rep, "p5_nnunetv2_lp256_top2_val_opt": rep}), encoding="utf-8")
    p5t_j = tmp_path / "p5t.json"
    p5t_j.write_text(json.dumps({"p5_nnunetv2_mask_gt0": rep, "p5_nnunetv2_lp256_top2_val_opt": rep}), encoding="utf-8")

    out_dir = tmp_path / "phase3a_out"
    payload = run_phase3a_benchmark(
        p4_json_path=p4_j,
        p4_npz_path=p4_npz,
        p5_notta_json_path=p5n_j,
        p5_notta_npz_path=p5n_npz,
        p5_tta_json_path=p5t_j,
        p5_tta_npz_path=p5t_npz,
        out_dir=out_dir,
        qc_csv_path=tmp_path / "nonexistent_qc.csv",
    )

    assert payload["cv_audit"]["zero_patient_overlap_all_folds"] is True
    assert payload["test_csv_touched"] is False
    assert (out_dir / "phase3a_sync_gate_summary.json").exists()
    assert (out_dir / "phase3a_sync_gate_table.csv").exists()
    assert (out_dir / "phase3a_sync_gate_report.md").exists()

    by_id = {c["candidate_id"]: c for c in payload["candidates"]}
    assert by_id["3A1_P5_noTTA_Sync"]["upstream_selection_bias_warning"] is False
    assert by_id["3A1_P5_noTTA_Sync"]["agreement_and_conflicts"]["case_exact_agree_all"] == pytest.approx(1.0)
    assert by_id["3A2i_Hybrid_P5noTTA_P4AnyGate"]["upstream_selection_bias_warning"] is True
    assert len(by_id["3A2i_Hybrid_P5noTTA_P4AnyGate"]["threshold_sensitivity_sweep"]) == 5
