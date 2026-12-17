"""Pure-Python/NumPy unit tests for Phase 4 Discrepancy & Uncertainty Alert + Block 5 VLM Exporter."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = BLOCK3_ROOT / "src"
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
TOOLS_SCRIPTS = BLOCK3_ROOT / "tools" / "scripts"
for _p in (SRC_DIR, TOOLS_SRC, TOOLS_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from consensus.phase4_discrepancy_alert import (  # noqa: E402
    DEFAULT_FROZEN_CONFIG_PATH,
    apply_frozen_logit_gate,
    assess_case_from_3d_probs,
    build_phase4_case_output,
    evaluate_phase4_npz_cohort,
    load_frozen_phase3_config,
    prob_to_logit_scalar,
    sigmoid_scalar,
)
from eval_baseline_val_nb import save_val_nb80_predictions_npz  # noqa: E402
from export_phase4_vlm_findings import export_phase4_bundle  # noqa: E402
from validate_output import validate_findings  # noqa: E402


def test_frozen_phase3_config_exact_locked_parameters() -> None:
    """Verify configs/frozen_phase3_consensus_config.json locks exact Phase 3B-2 Pure P5 parameters."""
    cfg = load_frozen_phase3_config(DEFAULT_FROZEN_CONFIG_PATH)
    assert cfg["variant_id"] == "TrackA_P5_voteoff_cc0__nb_quantile"
    assert cfg["model"]["trainer"] == "nnUNetTrainer_500epochs_NBCalib"
    assert cfg["model"]["plans"] == "nnUNetResEncUNetMPlans"
    assert cfg["model"]["configuration"] == "3d_fullres"
    assert cfg["model"]["fold"] == 0
    assert cfg["model"]["checkpoint_name"] == "checkpoint_final.pth"
    assert cfg["model"]["use_tta"] is False
    assert cfg["model"]["pure_p5_only"] is True
    assert cfg["postprocessing"]["edh_voting_enabled"] is False
    assert cfg["postprocessing"]["min_cc_mm3"] == 0.0
    assert cfg["sync_gate"]["gate_space"] == "logit"
    assert cfg["sync_gate"]["gate_score_source"] == "dir_a_top20_any_ich"
    assert cfg["sync_gate"]["logit_eps"] == pytest.approx(1e-5)
    assert cfg["sync_gate"]["tau_logit"] == pytest.approx(3.3589)
    assert cfg["sync_gate"]["sigmoid_of_tau_logit"] == pytest.approx(round(sigmoid_scalar(3.3589), 6))
    assert cfg["phase4_alert_thresholds"]["borderline_logit_half_width"] == pytest.approx(1.5)
    assert cfg["phase4_alert_thresholds"]["micro_volume_ml_threshold"] == pytest.approx(0.5)


def test_logit_gate_avoids_jensen_prob_threshold_and_flags_borderline_suppressed_micro() -> None:
    """Verify tau_logit=3.3589 (not mean_oof_eff_prob=0.961505) and exact Phase 4 flag triggers."""
    cfg = load_frozen_phase3_config()
    raw_sl = np.zeros((4, 6), dtype=np.int64)
    raw_sl[1, 0] = 100
    raw_sl[1, 2] = 100  # SDH
    raw_ca = np.array([100, 0, 100, 0, 0, 0], dtype=np.int64)  # 100 * 0.002 = 0.20 mL

    # Case A: prob=0.963 > 0.961505 (Jensen-biased mean prob) BUT logit=3.2591 < 3.3589 -> MUST be suppressed!
    p_jensen = 0.963
    lg_jensen = prob_to_logit_scalar(p_jensen, eps=1e-5)
    assert lg_jensen < 3.3589
    doc_sup, sc_sup = build_phase4_case_output(
        case_id="case_jensen_borderline_sup",
        raw_seg_case_voxels=raw_ca,
        raw_seg_slice_voxels=raw_sl,
        dir_a_top20_case_prob=np.array([p_jensen, 0.01, p_jensen, 0.01, 0.01, 0.01]),
        voxel_volume_ml=0.002,
        config=cfg,
    )
    assert validate_findings(doc_sup) == []
    assert doc_sup["presence"]["label"] == "negative"
    assert doc_sup["masks"]["ich"] is None
    assert sc_sup["consistency_status"] == "consistent"
    assert sc_sup["clinical_review_flags"] == {
        "cls_seg_conflict": False,
        "borderline_gate_confidence": True,   # |3.2591 - 3.3589| = 0.0998 <= 1.5
        "gate_suppressed_raw_lesion": True,   # raw_vox=100 > 0, post_gate=False
        "micro_volume_finding": False,        # post_gate is False
    }
    assert sc_sup["triage_priority"] == "URGENT_REVIEW_BORDERLINE"
    assert sc_sup["discrepancy_alert"]["raw_suppressed_details"]["raw_suppressed_vol_ml"] == pytest.approx(0.2)
    assert sc_sup["discrepancy_alert"]["raw_suppressed_details"]["raw_suppressed_subtypes"] == ["SDH"]
    assert sc_sup["discrepancy_alert"]["post_gate_quantification"]["post_gate_total_vol_ml"] == 0.0
    assert any(w.get("code") == "PHASE4_DISCREPANCY_ALERT" for w in doc_sup["warnings"])

    # Case B: Non-borderline low-logit suppressed lesion (logit ~ 0.0 < 1.8589) -> ROUTINE_REVIEW_SUPPRESSED.
    doc_r, sc_r = build_phase4_case_output(
        case_id="case_low_sup",
        raw_seg_case_voxels=raw_ca,
        raw_seg_slice_voxels=raw_sl,
        dir_a_top20_case_prob=np.array([0.50, 0.01, 0.50, 0.01, 0.01, 0.01]),
        voxel_volume_ml=0.002,
        config=cfg,
    )
    assert validate_findings(doc_r) == []
    assert sc_r["clinical_review_flags"]["borderline_gate_confidence"] is False
    assert sc_r["clinical_review_flags"]["gate_suppressed_raw_lesion"] is True
    assert sc_r["triage_priority"] == "ROUTINE_REVIEW_SUPPRESSED"

    # Case C: High-confidence micro-volume positive (logit > 4.8589, vol=0.20 mL < 0.5 mL) -> STAT_HIGH_CONFIDENCE + micro flag.
    p_hi = sigmoid_scalar(6.0)
    doc_m, sc_m = build_phase4_case_output(
        case_id="case_micro_hi",
        raw_seg_case_voxels=raw_ca,
        raw_seg_slice_voxels=raw_sl,
        dir_a_top20_case_prob=np.array([p_hi, 0.01, p_hi, 0.01, 0.01, 0.01]),
        voxel_volume_ml=0.002,
        config=cfg,
    )
    assert validate_findings(doc_m) == []
    assert doc_m["presence"]["label"] == "positive"
    assert doc_m["subtypes"]["SDH"]["present"] is True
    assert sc_m["clinical_review_flags"] == {
        "cls_seg_conflict": False,
        "borderline_gate_confidence": False,
        "gate_suppressed_raw_lesion": False,
        "micro_volume_finding": True,
    }
    assert sc_m["triage_priority"] == "STAT_HIGH_CONFIDENCE"
    assert sc_m["discrepancy_alert"]["needs_clinician_review"] is True
    assert any(
        w.get("code") == "PHASE4_DISCREPANCY_ALERT"
        and w.get("clinical_review_flags", {}).get("micro_volume_finding") is True
        for w in doc_m["warnings"]
    )

    # Case D: High-confidence large positive (>= 0.5 mL) -> STAT_HIGH_CONFIDENCE, 0 warnings!
    doc_big, sc_big = build_phase4_case_output(
        case_id="case_large_hi",
        raw_seg_case_voxels=raw_ca,
        raw_seg_slice_voxels=raw_sl,
        dir_a_top20_case_prob=np.array([p_hi, 0.01, p_hi, 0.01, 0.01, 0.01]),
        voxel_volume_ml=0.01,  # 100 * 0.01 = 1.0 mL >= 0.5
        config=cfg,
    )
    assert validate_findings(doc_big) == []
    assert doc_big["warnings"] == []
    assert sc_big["triage_priority"] == "STAT_HIGH_CONFIDENCE"
    assert not any(sc_big["clinical_review_flags"].values())

    # Case E: Clean normal scan (raw=0, low logit) -> CLEAR_NORMAL, 0 warnings.
    zero_sl = np.zeros((4, 6), dtype=np.int64)
    zero_ca = np.zeros(6, dtype=np.int64)
    doc_n, sc_n = build_phase4_case_output(
        case_id="case_clear_normal",
        raw_seg_case_voxels=zero_ca,
        raw_seg_slice_voxels=zero_sl,
        dir_a_top20_case_prob=np.full(6, 0.01),
        voxel_volume_ml=0.002,
        config=cfg,
    )
    assert validate_findings(doc_n) == []
    assert doc_n["warnings"] == []
    assert sc_n["triage_priority"] == "CLEAR_NORMAL"


def test_independent_two_branch_cls_seg_conflict_detection_and_schema_compliance() -> None:
    """When given independent 2-branch Cls vs Seg calls, cls_seg_conflict=True, status=partial, schema v1.0 PASS."""
    cfg = load_frozen_phase3_config()
    raw_sl = np.zeros((4, 6), dtype=np.int64)
    raw_sl[2, 0] = 500
    raw_sl[2, 4] = 500  # IPH in seg
    raw_ca = np.array([500, 0, 0, 0, 500, 0], dtype=np.int64)
    p_hi = sigmoid_scalar(6.0)

    # Subtype mismatch: Seg predicts IPH, independent Cls predicts EDH.
    doc_sub, sc_sub = build_phase4_case_output(
        case_id="case_two_branch_mismatch",
        raw_seg_case_voxels=raw_ca,
        raw_seg_slice_voxels=raw_sl,
        dir_a_top20_case_prob=np.array([p_hi, 0.9, 0.01, 0.01, p_hi, 0.01]),
        voxel_volume_ml=0.002,
        config=cfg,
        independent_cls_any_ich=True,
        independent_cls_subtypes=["EDH"],
    )
    assert validate_findings(doc_sub) == []
    assert doc_sub["status"] == "partial"
    assert sc_sub["consistency_status"] == "subtype_mismatch"
    assert sc_sub["clinical_review_flags"]["cls_seg_conflict"] is True
    assert sc_sub["triage_priority"] == "URGENT_REVIEW_BORDERLINE"
    codes = [w.get("code") for w in doc_sub["warnings"]]
    assert "CLS_SEG_CONSISTENCY" in codes
    assert "PHASE4_DISCREPANCY_ALERT" in codes


def test_npz_cohort_never_misreads_raw_seg_case_voxels_as_post_gate_and_exports_bundle(tmp_path: Path) -> None:
    """Zero-Trust guard: raw seg_case_voxels > 0 with post-gate suppressed MUST NOT leak into final mask/volume."""
    cfg = load_frozen_phase3_config()
    z_n = 3
    # Case 0: Normal scan with raw FP voxels (80 vox) suppressed by gate (logit=1.0 < 3.3589; seg_vote_case_voxels=0).
    raw_sl_0 = np.zeros((z_n, 6), dtype=np.int64)
    raw_sl_0[1, 0] = 80
    raw_sl_0[1, 1] = 80  # EDH raw FP
    raw_ca_0 = np.array([80, 80, 0, 0, 0, 0], dtype=np.int64)
    zero_sl = np.zeros((z_n, 6), dtype=np.int64)
    zero_ca = np.zeros(6, dtype=np.int64)

    # Case 1: High-confidence diseased scan (logit=7.0 >= 3.3589, 1000 vox IPH + 200 vox IVH = 1200 vox).
    raw_sl_1 = np.zeros((z_n, 6), dtype=np.int64)
    raw_sl_1[2, 0] = 1200
    raw_sl_1[2, 4] = 1000
    raw_sl_1[2, 5] = 200
    raw_ca_1 = np.array([1200, 0, 0, 0, 1000, 200], dtype=np.int64)

    p_low = sigmoid_scalar(1.0)
    p_hi = sigmoid_scalar(7.0)
    nan_sl = np.full((z_n, 6), np.nan, dtype=np.float32)

    npz_path = tmp_path / "synthetic_p3b2.npz"
    save_val_nb80_predictions_npz(
        npz_path,
        [
            {
                "case_id": "ID_nb0001_ID_s0001",
                "is_nb80": True,
                "voxel_volume_ml": 0.00125,
                "spacing_mm": (5.0, 0.5, 0.5),
                "y_case": np.zeros(6, dtype=np.int8),
                "y_slice": np.zeros((z_n, 6), dtype=np.int8),
                "cls_case_prob": np.zeros(6, dtype=np.float32),
                "cls_slice_prob": np.zeros((z_n, 6), dtype=np.float32),
                "cls_case_logits": np.full(6, 1.0, dtype=np.float32),
                "cls_slice_logits": np.full((z_n, 6), 1.0, dtype=np.float32),
                "cls_s1_slice_logits": nan_sl,
                "cls_s2_slice_logits": nan_sl,
                "dir_a_case_prob": np.zeros(6, dtype=np.float32),
                "dir_a_slice_prob": np.zeros((z_n, 6), dtype=np.float32),
                "dir_a_lp256_case_prob": np.full(6, p_low, dtype=np.float32),
                "dir_a_lp256_slice_prob": np.full((z_n, 6), p_low, dtype=np.float32),
                "dir_a_top20_case_prob": np.array([p_low, p_low, 0.01, 0.01, 0.01, 0.01], dtype=np.float32),
                "dir_a_top20_slice_prob": np.full((z_n, 6), p_low, dtype=np.float32),
                "seg_case_voxels": raw_ca_0,
                "seg_slice_voxels": raw_sl_0,
                "seg_vote_case_voxels": zero_ca,
                "seg_vote_slice_voxels": zero_sl,
                "seg_slice_max_prob": np.full((z_n, 6), p_low, dtype=np.float32),
            },
            {
                "case_id": "ID_va0002_ID_s0002",
                "is_nb80": False,
                "voxel_volume_ml": 0.00125,
                "spacing_mm": (5.0, 0.5, 0.5),
                "y_case": np.array([1, 0, 0, 0, 1, 1], dtype=np.int8),
                "y_slice": np.zeros((z_n, 6), dtype=np.int8),
                "cls_case_prob": np.array([p_hi, 0.0, 0.0, 0.0, p_hi, p_hi], dtype=np.float32),
                "cls_slice_prob": np.zeros((z_n, 6), dtype=np.float32),
                "cls_case_logits": np.full(6, 7.0, dtype=np.float32),
                "cls_slice_logits": np.full((z_n, 6), 7.0, dtype=np.float32),
                "cls_s1_slice_logits": nan_sl,
                "cls_s2_slice_logits": nan_sl,
                "dir_a_case_prob": np.array([p_hi, 0.0, 0.0, 0.0, p_hi, p_hi], dtype=np.float32),
                "dir_a_slice_prob": np.zeros((z_n, 6), dtype=np.float32),
                "dir_a_lp256_case_prob": np.full(6, p_hi, dtype=np.float32),
                "dir_a_lp256_slice_prob": np.full((z_n, 6), p_hi, dtype=np.float32),
                "dir_a_top20_case_prob": np.array([p_hi, 0.01, 0.01, 0.01, p_hi, p_hi], dtype=np.float32),
                "dir_a_top20_slice_prob": np.full((z_n, 6), p_hi, dtype=np.float32),
                "seg_case_voxels": raw_ca_1,
                "seg_slice_voxels": raw_sl_1,
                "seg_vote_case_voxels": raw_ca_1,
                "seg_vote_slice_voxels": raw_sl_1,
                "seg_slice_max_prob": np.full((z_n, 6), p_hi, dtype=np.float32),
            },
        ],
    )

    for mode in ("frozen_single_tau", "oof_npz"):
        res = evaluate_phase4_npz_cohort(npz_path, cfg, gate_mode=mode)
        s = res["audit_summary"]
        assert s["schema_v1_all_passed"] is True
        assert s["arithmetic_integrity_all_exact"] is True
        assert s["single_tau_vs_oof_exact_matches"] == 2

        # Case 0 MUST be negative post-gate (0 mL), NOT 80 raw voxels!
        doc0, sc0 = res["findings_v1_docs"][0], res["sidecar_records"][0]
        assert doc0["presence"]["label"] == "negative"
        assert doc0["masks"]["ich"] is None
        assert sc0["discrepancy_alert"]["post_gate_quantification"]["post_gate_total_vol_ml"] == 0.0
        assert sc0["clinical_review_flags"]["gate_suppressed_raw_lesion"] is True
        assert sc0["discrepancy_alert"]["raw_suppressed_details"]["raw_suppressed_vol_ml"] == pytest.approx(0.1)

        # Case 1 MUST be positive with exact arithmetic: total = IPH (1.25) + IVH (0.25) = 1.50 mL.
        sc1 = res["sidecar_records"][1]
        pq1 = sc1["discrepancy_alert"]["post_gate_quantification"]
        assert pq1["post_gate_total_vol_ml"] == pytest.approx(1.5)
        assert pq1["post_gate_total_vol_ml"] == pytest.approx(sum(pq1["post_gate_subtype_vols_ml"].values()))
        assert pq1["post_gate_peak_slice_0based"] == 2

    # End-to-end bundle export CLI function test.
    out_dir = tmp_path / "phase4_out"
    summary = export_phase4_bundle(npz_path, out_dir)
    assert summary["schema_v1_all_passed"] is True
    assert (out_dir / "findings_v1.jsonl").is_file()
    assert (out_dir / "phase4_vlm_sidecar.jsonl").is_file()
    assert (out_dir / "phase4_val108_audit_summary.json").is_file()
    assert (out_dir / "phase4_val108_report.md").is_file()
    assert (out_dir / "findings_per_case" / "ID_nb0001_ID_s0001_findings.json").is_file()


def test_assess_case_from_3d_probs_las_enforcement_and_gating() -> None:
    """Direct 3D softmax helper enforces LAS and produces schema-valid findings + gated 3D mask."""
    cfg = load_frozen_phase3_config()
    probs = np.zeros((6, 3, 16, 16), dtype=np.float32)
    probs[0] = 1.0
    # High-confidence IPH (seg ch 2) lesion across 2 slices (25 vox on z=1, 20 vox on z=2 -> top2_mean=0.995, logit=5.29).
    probs[0, 1, 2:7, 2:7] = 0.005
    probs[2, 1, 2:7, 2:7] = 0.995
    probs[0, 2, 2:6, 2:7] = 0.005
    probs[2, 2, 2:6, 2:7] = 0.995

    doc, sc, post_mask = assess_case_from_3d_probs("case_3d_pos", probs, voxel_vol_mm3=1.25, config=cfg, axcodes="LAS")
    assert validate_findings(doc) == []
    assert doc["presence"]["label"] == "positive"
    assert doc["subtypes"]["IPH"]["present"] is True
    assert int(np.count_nonzero(post_mask == 2)) == 45
    assert sc["discrepancy_alert"]["post_gate_quantification"]["post_gate_peak_slice_0based"] == 1
    assert sc["clinical_review_flags"]["micro_volume_finding"] is True  # 45 * 0.00125 = 0.05625 mL < 0.5

    # Non-LAS orientation MUST raise ValueError.
    with pytest.raises(ValueError, match="LAS"):
        assess_case_from_3d_probs("case_3d_ras", probs, voxel_vol_mm3=1.25, config=cfg, axcodes="RAS")


def test_parity_eval_phase3b1_vs_phase4_assess_case_from_3d_probs() -> None:
    """Exact parity (atol=1e-6) between eval_phase3b1_3d_ensemble and Phase 4 assess_case_from_3d_probs on 3D LAS probs."""
    from eval_baseline_val_nb import count_mask_voxels_by_class, prob_to_logit
    from eval_phase3b1_3d_ensemble import extract_slice_case_stats_from_probs, probs_6zyx_to_3d_mask

    cfg = load_frozen_phase3_config()
    tau = float(cfg["sync_gate"]["tau_logit"])
    eps = float(cfg["sync_gate"]["logit_eps"])
    vox_mm3 = 1.25  # 0.00125 mL/voxel

    def _make_softmax(z_len: int, lesions: list[tuple[int, int, slice, slice, float]]) -> np.ndarray:
        p = np.zeros((6, z_len, 32, 32), dtype=np.float32)
        p[0] = 1.0
        for z_idx, ch, ys, xs, fg_p in lesions:
            p[0, z_idx, ys, xs] = 1.0 - fg_p
            p[ch, z_idx, ys, xs] = fg_p
        assert np.allclose(np.sum(p, axis=0), 1.0, atol=1e-6)
        return p

    # 4 representative LAS 3D probability volumes:
    # (1) Normal large confident multi-subtype (>= 0.5 mL, logit > 4.86 -> STAT_HIGH_CONFIDENCE, 0 warnings)
    # (2) Borderline positive (logit ~ 4.0 in [3.3589, 4.8589] -> URGENT_REVIEW_BORDERLINE)
    # (3) Gate-suppressed raw lesion (logit ~ 1.5 < 3.3589 -> post_gate=0, gate_suppressed_raw_lesion=True)
    # (4) Micro-volume STAT_HIGH_CONFIDENCE like ID_9ba3be10 (logit ~ 6.2 > 4.86, vol < 0.5 mL -> STAT + micro flag in warnings & sidecar)
    p_border = float(sigmoid_scalar(4.0))
    p_sup = float(sigmoid_scalar(1.5))
    p_hi = float(sigmoid_scalar(6.2))
    scenarios = [
        (
            "parity_large_hi",
            _make_softmax(4, [(1, 2, slice(4, 20), slice(4, 20), p_hi), (2, 3, slice(4, 20), slice(4, 20), p_hi)]),
            "STAT_HIGH_CONFIDENCE",
            False,
        ),
        (
            "parity_borderline_pos",
            _make_softmax(4, [(1, 5, slice(2, 10), slice(2, 10), p_border), (2, 5, slice(2, 10), slice(2, 10), p_border)]),
            "URGENT_REVIEW_BORDERLINE",
            True,
        ),
        (
            "parity_suppressed",
            _make_softmax(4, [(1, 4, slice(2, 8), slice(2, 8), p_sup), (2, 4, slice(2, 8), slice(2, 8), p_sup)]),
            "ROUTINE_REVIEW_SUPPRESSED",
            True,
        ),
        (
            "parity_micro_stat_id9ba3_like",
            _make_softmax(4, [(1, 2, slice(2, 7), slice(2, 7), p_hi), (2, 5, slice(2, 7), slice(2, 7), p_hi)]),
            "STAT_HIGH_CONFIDENCE",
            True,
        ),
    ]

    for cid, probs, expected_triage, expected_has_warning in scenarios:
        # Path A: eval_phase3b1_3d_ensemble.py exact pipeline
        raw_mask_3b = probs_6zyx_to_3d_mask(probs, voxel_vol_mm3=vox_mm3, min_cc_mm3=0.0, edh_sdh_voting="off")
        st_3b = extract_slice_case_stats_from_probs(probs, raw_mask_3b)
        logit_3b = float(prob_to_logit(np.asarray([st_3b["ca_top20"][0]], dtype=np.float64), eps=eps)[0])
        keep_3b = bool((logit_3b >= tau) and (int(st_3b["seg_ca_vox"][0]) > 0))
        post_mask_3b = raw_mask_3b if keep_3b else np.zeros_like(raw_mask_3b, dtype=np.uint8)
        post_ca_vox_3b, _ = count_mask_voxels_by_class(post_mask_3b)

        # Path B: Phase 4 assess_case_from_3d_probs
        doc_p4, sc_p4, post_mask_p4 = assess_case_from_3d_probs(cid, probs, voxel_vol_mm3=vox_mm3, config=cfg, axcodes="LAS")
        assert validate_findings(doc_p4) == []

        # Exact logit parity (atol=1e-6)
        logit_p4_exact = prob_to_logit_scalar(float(st_3b["ca_top20"][0]), eps=eps)
        assert logit_p4_exact == pytest.approx(logit_3b, abs=1e-6)
        assert sc_p4["discrepancy_alert"]["gate_audit"]["case_any_ich_logit"] == pytest.approx(logit_3b, abs=1e-4)

        # Exact post-gate binary decision & 3D mask parity
        pq = sc_p4["discrepancy_alert"]["post_gate_quantification"]
        assert (pq["post_gate_any_ich_voxels"] > 0) == keep_3b
        assert (doc_p4["presence"]["label"] == "positive") == keep_3b
        assert np.array_equal(post_mask_p4, post_mask_3b)

        # Exact per-subtype and total volume parity (atol=1e-6)
        vox_ml = vox_mm3 / 1000.0
        expected_sub_vols = {
            s: round(float(post_ca_vox_3b[idx + 1]) * vox_ml, 6)
            for idx, s in enumerate(["EDH", "SDH", "SAH", "IPH", "IVH"])
        }
        expected_total_vol = round(sum(expected_sub_vols.values()), 6)
        for s_name, exp_v in expected_sub_vols.items():
            assert pq["post_gate_subtype_vols_ml"][s_name] == pytest.approx(exp_v, abs=1e-6)
        assert pq["post_gate_total_vol_ml"] == pytest.approx(expected_total_vol, abs=1e-6)
        assert sc_p4["triage_priority"] == expected_triage
        assert (len(doc_p4["warnings"]) > 0) == expected_has_warning

        if cid == "parity_micro_stat_id9ba3_like":
            assert sc_p4["clinical_review_flags"]["micro_volume_finding"] is True
            assert sc_p4["discrepancy_alert"]["needs_clinician_review"] is True
            assert any(
                w.get("code") == "PHASE4_DISCREPANCY_ALERT"
                and w.get("clinical_review_flags", {}).get("micro_volume_finding") is True
                for w in doc_p4["warnings"]
            )
