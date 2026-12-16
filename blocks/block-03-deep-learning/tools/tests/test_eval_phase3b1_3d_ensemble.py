"""Pure-NumPy unit tests for Phase 3B-1 3D Ensemble, spatial/channel locks, voting A/B, and logit-space OOF."""

from __future__ import annotations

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

from benchmark_p1_p2_p3 import build_patient_stratified_folds  # noqa: E402
from eval_baseline_val_nb import CLS_LABEL_NAMES, prob_to_logit  # noqa: E402
from eval_phase3b1_3d_ensemble import (  # noqa: E402
    LOCKED_NNUNET_CHECKPOINT,
    _fit_logit_any_gate,
    build_arg_parser,
    build_nnunetv2_predict_cmd,
    build_spatial_alignment_audit,
    build_variant_configs,
    evaluate_variant_3d_with_logit_oof_sync,
    evaluate_variants_across_modes,
    extract_slice_case_stats_from_probs,
    logit_threshold_sensitivity_sweep,
    probs_6zyx_to_3d_mask,
    resample_p4_probs_to_p5_grid,
    verify_and_blend_3d_softmax,
)
from evaluate_block3 import CaseEvalRecord, evaluate_cohort  # noqa: E402


def _make_valid_softmax_6zyx(shape_zyx: tuple[int, int, int], fg_slice: slice, fg_ch: int, fg_prob: float = 0.90) -> np.ndarray:
    z, y, x = shape_zyx
    p = np.zeros((6, z, y, x), dtype=np.float32)
    p[0] = 1.0
    p[0, fg_slice, 2:6, 2:6] = 1.0 - fg_prob
    p[fg_ch, fg_slice, 2:6, 2:6] = fg_prob
    return p


def test_verify_and_blend_3d_softmax_alignment_and_mismatch_raises() -> None:
    """Zero-Silent-Mismatch: exact shape/LAS/simplex/channel blend succeeds; any mismatch raises ValueError."""
    p5 = _make_valid_softmax_6zyx((4, 16, 16), slice(1, 3), fg_ch=5, fg_prob=0.80)  # SDH ch 5
    p4_hi = _make_valid_softmax_6zyx((4, 32, 32), slice(1, 3), fg_ch=1, fg_prob=0.90)  # EDH ch 1 on 32x32

    # Resample P4 32x32 -> P5 16x16 preserving simplex & channel identity.
    p4_aligned = resample_p4_probs_to_p5_grid(p4_hi, (4, 16, 16))
    assert p4_aligned.shape == (6, 4, 16, 16)
    assert np.allclose(np.sum(p4_aligned, axis=0), 1.0, atol=1e-5)

    blended, audit = verify_and_blend_3d_softmax(p5, p4_aligned, weight_p5=0.65, axcodes_img="LAS", is_diseased=True)
    assert blended.shape == (6, 4, 16, 16)
    assert np.allclose(np.sum(blended, axis=0), 1.0, atol=1e-5)
    assert np.all(np.isfinite(blended))
    assert audit["sum_err_blend"] < 1e-4

    # Shape mismatch MUST raise immediately.
    with pytest.raises(ValueError, match="shape mismatch"):
        verify_and_blend_3d_softmax(p5, p4_hi, weight_p5=0.5, axcodes_img="LAS")

    # Z-slice count mismatch in resampler MUST raise immediately.
    with pytest.raises(ValueError, match="Z-slice mismatch"):
        resample_p4_probs_to_p5_grid(p4_hi, (6, 16, 16))

    # Non-LAS orientation MUST raise immediately.
    with pytest.raises(ValueError, match="LAS"):
        verify_and_blend_3d_softmax(p5, p4_aligned, weight_p5=0.5, axcodes_img="RAS")

    # Broken probability sum (!= 1.0) MUST raise immediately.
    bad_p4 = p4_aligned.copy()
    bad_p4[0] = 0.0
    with pytest.raises(ValueError, match="simplex violation"):
        verify_and_blend_3d_softmax(p5, bad_p4, weight_p5=0.5, axcodes_img="LAS")

    # Wrong 6-channel order MUST raise immediately.
    with pytest.raises(ValueError, match="6-channel order mismatch"):
        verify_and_blend_3d_softmax(
            p5,
            p4_aligned,
            weight_p5=0.5,
            channel_names_p4=("Background", "EDH", "SDH", "SAH", "IPH", "IVH"),
        )


def test_edh_sdh_voting_off_vs_on_and_min_cc_mm3_filter() -> None:
    """Replicate ID_69e721e0: voting=on overwrites EDH->SDH while voting=off preserves EDH; min_cc_mm3 filters dust."""
    probs = np.zeros((6, 4, 16, 16), dtype=np.float32)
    probs[0] = 1.0
    # Connected lesion: 8 voxels of EDH (ch 1) touching 16 voxels of SDH (ch 5).
    probs[0, 1:3, 4:6, 4:6] = 0.05
    probs[1, 1:3, 4:6, 4:6] = 0.95  # 2*2*2 = 8 voxels EDH
    probs[0, 1:3, 4:8, 6:8] = 0.05
    probs[5, 1:3, 4:8, 6:8] = 0.95  # 2*4*2 = 16 voxels SDH
    # Separate tiny dust: 2 voxels = 2 mm3 (when voxel_vol_mm3 = 1.0).
    probs[0, 0, 0:2, 0] = 0.05
    probs[4, 0, 0:2, 0] = 0.95

    m_on = probs_6zyx_to_3d_mask(probs, voxel_vol_mm3=1.0, min_cc_mm3=0.0, edh_sdh_voting="on")
    m_off = probs_6zyx_to_3d_mask(probs, voxel_vol_mm3=1.0, min_cc_mm3=0.0, edh_sdh_voting="off")
    assert int(np.count_nonzero(m_on == 1)) == 0   # voting wiped out EDH!
    assert int(np.count_nonzero(m_on == 5)) == 24  # all became SDH
    assert int(np.count_nonzero(m_off == 1)) == 8  # voting=off preserved all 8 EDH voxels!
    assert int(np.count_nonzero(m_off == 5)) == 16

    # Physical CC filter min_cc_mm3=10.0 removes the 2 mm3 SAH dust while preserving the 24 mm3 lesion.
    m_cc = probs_6zyx_to_3d_mask(probs, voxel_vol_mm3=1.0, min_cc_mm3=10.0, edh_sdh_voting="off")
    assert int(np.count_nonzero(m_cc == 4)) == 0
    assert int(np.count_nonzero(m_cc == 1)) == 8
    assert int(np.count_nonzero(m_cc == 5)) == 16


def test_evaluate_cohort_exports_per_case_metrics_28_and_nb80_fp_vol_ml() -> None:
    """evaluate_cohort must include 28-case per_case_metrics and 80-case nb80_fp_vol_ml without breaking old keys."""
    recs = []
    for i in range(108):
        is_nb = i >= 28
        cid = f"ID_{'nb' if is_nb else 'va'}{i:04d}_ID_s{i:04d}"
        pred = np.zeros((2, 8, 8), dtype=np.uint8)
        gt = None if is_nb else np.zeros((2, 8, 8), dtype=np.uint8)
        if not is_nb:
            sub = 1 + (i % 5)
            pred[0, 2:5, 2:5] = sub
            gt[0, 2:5, 2:5] = sub
        elif i == 107:
            pred[0, 0:2, 0:2] = 5  # 1 NB scan with tiny FP
        y_ca = np.zeros(6, dtype=int)
        if not is_nb:
            y_ca[0] = 1
            y_ca[1] = 1 if (i % 5) == 0 else 0
        recs.append(
            CaseEvalRecord(
                case_id=cid,
                is_normal=is_nb,
                pred_zyx=pred,
                gt_zyx=gt,
                spacing_zyx=(5.0, 0.5, 0.5),
                voxel_vol_mm3=1.25,
                y_case=y_ca,
                cls_case_prob=y_ca.astype(np.float32),
                cls_any_pred=bool(np.any(pred > 0)),
                cls_subtypes_pred=[],
                y_slice=np.zeros((2, 6), dtype=np.float32),
                cls_slice_prob=np.zeros((2, 6), dtype=np.float32),
                latency_s=1.0,
            )
        )

    ths = {k: 0.5 for k in CLS_LABEL_NAMES}
    rep = evaluate_cohort(recs, case_thresholds=ths, slice_thresholds=ths)
    assert len(rep["per_case_metrics"]) == 28
    assert len(rep["nb80_fp_vol_ml"]) == 80
    first = rep["per_case_metrics"][0]
    assert set(first.keys()) >= {"case_id", "gt_vol_ml", "pred_vol_ml", "whole_ich_dice", "per_subtype_dice"}
    assert set(first["per_subtype_dice"].keys()) == {"EDH", "IPH", "IVH", "SAH", "SDH"}
    assert first["whole_ich_dice"] == pytest.approx(1.0)
    assert rep["nb80_fp_vol_ml"]["ID_nb0107_ID_s0107"] > 0.0
    assert rep["nb80_fp_vol_ml"]["ID_nb0028_ID_s0028"] == 0.0


def test_logit_space_sync_gate_oof_and_sensitivity_stays_in_open_0_1() -> None:
    """Logit-space perturbation never exceeds probability (0, 1) and OOF 3D sync gate passes all 9 gates cleanly."""
    # Direct logit sensitivity sweep test on probabilities jammed near 0.999 (where linear +0.05 broke in 3A!).
    y_any = np.array([1] * 28 + [0] * 80, dtype=int)
    is_nb = np.array([False] * 28 + [True] * 80, dtype=bool)
    probs = np.array([0.995] * 28 + [0.20] * 76 + [0.75] * 4, dtype=np.float64)
    logits = prob_to_logit(probs, eps=1e-5)
    oof_th = np.full(108, float(prob_to_logit(np.array([0.85]), eps=1e-5)[0]), dtype=np.float64)
    has_mask = np.ones(108, dtype=bool)

    sweep = logit_threshold_sensitivity_sweep(y_any, logits, oof_th, has_mask, is_nb)
    assert len(sweep) == 7
    for row in sweep:
        assert 0.0 < row["mean_eff_prob_threshold"] < 1.0  # strictly inside (0, 1), never >= 1.0!
    # Even at delta_logit = +1.5, sensitivity stays high (never collapses to 0%!).
    at_plus_15 = [r for r in sweep if r["delta_logit"] == 1.5][0]
    assert at_plus_15["case_any_sensitivity"] == pytest.approx(1.0)

    # Full 3D OOF evaluation on 30 synthetic 3D volumes (10 diseased + 20 normal).
    recs_raw = []
    for i in range(30):
        is_n = i >= 10
        cid = f"ID_{'nb' if is_n else 'va'}{i:04d}_ID_s{i:04d}"
        if not is_n:
            ch = 1 + (i % 5)
            p = _make_valid_softmax_6zyx((3, 8, 8), slice(1, 2), fg_ch=ch, fg_prob=0.95)
            gt = np.argmax(p, axis=0).astype(np.uint8)
            y_sl = np.zeros((3, 6), dtype=np.float32)
            y_sl[1, 0] = 1.0
            y_sl[1, 1] = 1.0 if ch == 1 else 0.0
            y_ca = (np.max(y_sl, axis=0) > 0.5).astype(int)
        else:
            p = np.zeros((6, 3, 8, 8), dtype=np.float32)
            p[0] = 1.0
            if i == 29:  # 1 normal scan with low-prob dust (0.55)
                p[0, 1, 0:2, 0:2] = 0.45
                p[5, 1, 0:2, 0:2] = 0.55
            gt = None
            y_sl = np.zeros((3, 6), dtype=np.float32)
            y_ca = np.zeros(6, dtype=int)

        mask = probs_6zyx_to_3d_mask(p, voxel_vol_mm3=1.25, min_cc_mm3=0.0, edh_sdh_voting="off")
        st = extract_slice_case_stats_from_probs(p, mask)
        recs_raw.append(
            {
                "case_id": cid,
                "is_normal": is_n,
                "mask_zyx": mask,
                "gt_zyx": gt,
                "spacing_zyx": (5.0, 0.5, 0.5),
                "voxel_vol_mm3": 1.25,
                "y_case": y_ca,
                "y_slice": y_sl,
                "latency_s": 5.0,
                **st,
            }
        )

    cids = np.asarray([r["case_id"] for r in recs_raw])
    nbs = np.asarray([r["is_normal"] for r in recs_raw], dtype=bool)
    folds, _ = build_patient_stratified_folds(cids, nbs, n_splits=5, seed=2026)
    entry, _ = evaluate_variant_3d_with_logit_oof_sync("test_v", "Test Variant", recs_raw, folds, target_nb_spec=0.925)
    assert entry["go_nogo_gates_phase3"]["all_required_passed"] is True
    assert entry["go_nogo_gates_phase3"]["dice_gate_basis"] == "exact"
    assert len(entry["oof_logit_sync_3d_eval"]["per_case_metrics"]) == 10
    assert len(entry["oof_logit_sync_3d_eval"]["nb80_fp_vol_ml"]) == 20
    assert entry["oof_threshold_mode"] == "max_sens_spec"
    assert len(entry["fold_thresholds"]) == 5
    assert entry["fold_threshold_std"] == pytest.approx(float(np.std(entry["fold_thresholds"])), abs=1e-4)

    entry_nbq, _ = evaluate_variant_3d_with_logit_oof_sync(
        "test_v_nbq",
        "Test Variant NB Quantile",
        recs_raw,
        folds,
        target_nb_spec=0.925,
        oof_threshold_mode="nb_quantile",
    )
    assert entry_nbq["oof_threshold_mode"] == "nb_quantile"
    assert len(entry_nbq["fold_thresholds"]) == 5
    assert entry_nbq["fold_threshold_std"] == pytest.approx(float(np.std(entry_nbq["fold_thresholds"])), abs=1e-4)


def test_lp256_clipped_in_extract_stats_and_nb_quantile_ignores_diseased_boundary() -> None:
    """dir_a_lp256 stays strictly in [0, 1] on large dense lesions; nb_quantile never looks at diseased logits."""
    # 1. Dense high-prob 3D lesion: raw unclipped L_256 would exceed 1.03, must be clipped to [0.0, 1.0].
    probs = np.zeros((6, 3, 64, 64), dtype=np.float32)
    probs[0] = 1.0
    probs[0, 1:3, 8:56, 8:56] = 1e-4
    probs[2, 1:3, 8:56, 8:56] = 1.0 - 1e-4
    mask = probs_6zyx_to_3d_mask(probs, voxel_vol_mm3=1.0, min_cc_mm3=0.0, edh_sdh_voting="off")
    stats = extract_slice_case_stats_from_probs(probs, mask)
    assert np.all((stats["sl_lp256"] >= 0.0) & (stats["sl_lp256"] <= 1.0))
    assert np.all((stats["ca_lp256"] >= 0.0) & (stats["ca_lp256"] <= 1.0))

    # 2. nb_quantile uses ONLY train-fold NB80 logits -> invariant to diseased scores & avoids Fold-3 jump.
    nb_logits = np.linspace(-2.0, 0.8, 64, dtype=np.float64)
    y_any = np.array([1] * 10 + [0] * 64, dtype=int)
    is_nb = np.array([False] * 10 + [True] * 64, dtype=bool)
    has_mask = np.ones(74, dtype=bool)

    dis_low = np.concatenate([np.array([0.68, 1.13]), np.full(8, 3.0)])
    dis_high = np.full(10, 2.36)  # mimics Fold 3 when low diseased cases move to val!

    lg_with_low = np.concatenate([dis_low, nb_logits])
    lg_without_low = np.concatenate([dis_high, nb_logits])

    th_ms_low = _fit_logit_any_gate(y_any, lg_with_low, has_mask, is_nb, target_nb_spec=0.925, mode="max_sens_spec")
    th_ms_high = _fit_logit_any_gate(y_any, lg_without_low, has_mask, is_nb, target_nb_spec=0.925, mode="max_sens_spec")
    assert th_ms_high > th_ms_low + 1.0  # max_sens_spec jumps onto the diseased boundary

    th_nq_low = _fit_logit_any_gate(y_any, lg_with_low, has_mask, is_nb, target_nb_spec=0.925, mode="nb_quantile")
    th_nq_high = _fit_logit_any_gate(y_any, lg_without_low, has_mask, is_nb, target_nb_spec=0.925, mode="nb_quantile")
    expected_q_higher = float(np.quantile(nb_logits, 0.925, method="higher"))
    expected_q_linear = float(np.quantile(nb_logits, 0.925, method="linear"))
    assert expected_q_higher > expected_q_linear  # non-integer quantile index distinguishes higher vs linear
    assert th_nq_low == pytest.approx(expected_q_higher)
    assert th_nq_high == pytest.approx(expected_q_higher)  # strictly invariant to diseased scores!

    # 3. CLI parser exposes --oof-threshold-mode {max_sens_spec, nb_quantile}.
    parser = build_arg_parser()
    a_def = parser.parse_args(["--out-dir", "o", "--p4-ckpt", "p.pt", "--nnunet-images-tr", "img"])
    assert a_def.oof_threshold_mode == "max_sens_spec"
    a_nq = parser.parse_args(
        ["--out-dir", "o", "--p4-ckpt", "p.pt", "--nnunet-images-tr", "img", "--oof-threshold-mode", "nb_quantile"]
    )
    assert a_nq.oof_threshold_mode == "nb_quantile"


def test_spatial_alignment_audit_splits_bhsd_val_and_nb80() -> None:
    """spatial_alignment_audit must report z_profile_corr_bhsd_val and z_profile_corr_nb80 separately."""
    audit = build_spatial_alignment_audit(
        cases_verified=108,
        max_simplex_err=0.0,
        z_corrs_bhsd_val=[0.70, 0.80, 0.90],
        z_corrs_nb80=[-0.40, 0.0, 0.10, 0.20],
    )
    assert audit["z_profile_corr_bhsd_val"]["count"] == 3
    assert audit["z_profile_corr_bhsd_val"]["median"] == pytest.approx(0.8)
    assert audit["z_profile_corr_bhsd_val"]["min"] == pytest.approx(0.7)
    assert audit["z_profile_corr_nb80"]["count"] == 4
    assert audit["z_profile_corr_nb80"]["min"] == pytest.approx(-0.4)
    assert audit["z_profile_corr_nb80"]["median"] == pytest.approx(0.05)


def test_pure_p5_only_and_oof_threshold_mode_both_pure_numpy() -> None:
    """--pure-p5-only omits --p4-ckpt & Track B (0 P4 bias), and --oof-threshold-mode both scores both modes in 1 pass."""
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--out-dir",
            "out_3b2",
            "--pure-p5-only",
            "--nnunet-images-tr",
            "imagesTr",
            "--trainer",
            "nnUNetTrainer_500epochs_NBCalib",
            "--min-cc-mm3-grid",
            "0",
            "50",
            "--oof-threshold-mode",
            "both",
        ]
    )
    assert args.pure_p5_only is True
    assert args.p4_ckpt is None
    assert args.oof_threshold_mode == "both"
    assert args.trainer == "nnUNetTrainer_500epochs_NBCalib"

    vcs = build_variant_configs(min_cc_mm3_grid=[0.0, 50.0], ensemble_weights=[0.5, 0.65, 0.8], pure_p5_only=True)
    assert [vc["id"] for vc in vcs] == ["TrackA_P5_voteoff_cc0", "TrackA_P5_voteoff_cc50"]
    assert all(vc["weight_p5"] == 1.0 and vc["voting"] == "off" and vc["bias_warn"] is False for vc in vcs)

    # Synthetic 30-case cohort (10 diseased + 20 NB) evaluated in pure NumPy across both OOF threshold modes.
    records_by_variant: dict[str, list[dict]] = {vc["id"]: [] for vc in vcs}
    cids = []
    nbs = []
    for i in range(30):
        is_n = i >= 10
        cid = f"ID_{'nb' if is_n else 'va'}{i:04d}_ID_s{i:04d}"
        cids.append(cid)
        nbs.append(is_n)
        if not is_n:
            ch = 1 + (i % 5)
            p = _make_valid_softmax_6zyx((3, 8, 8), slice(1, 2), fg_ch=ch, fg_prob=0.95)
            gt = np.argmax(p, axis=0).astype(np.uint8)
            y_sl = np.zeros((3, 6), dtype=np.float32)
            y_sl[1, 0] = 1.0
            y_sl[1, 1] = 1.0 if ch == 1 else 0.0
            y_ca = (np.max(y_sl, axis=0) > 0.5).astype(int)
        else:
            p = np.zeros((6, 3, 8, 8), dtype=np.float32)
            p[0] = 1.0
            if i == 29:
                p[0, 1, 0:2, 0:2] = 0.45
                p[5, 1, 0:2, 0:2] = 0.55
            gt = None
            y_sl = np.zeros((3, 6), dtype=np.float32)
            y_ca = np.zeros(6, dtype=int)

        for vc in vcs:
            mask = probs_6zyx_to_3d_mask(p, voxel_vol_mm3=1.25, min_cc_mm3=vc["min_cc_mm3"], edh_sdh_voting="off")
            st = extract_slice_case_stats_from_probs(p, mask)
            records_by_variant[vc["id"]].append(
                {
                    "case_id": cid,
                    "is_normal": is_n,
                    "mask_zyx": mask,
                    "gt_zyx": gt,
                    "spacing_zyx": (5.0, 0.5, 0.5),
                    "voxel_vol_mm3": 1.25,
                    "y_case": y_ca,
                    "y_slice": y_sl,
                    "latency_s": 8.0,
                    **st,
                }
            )

    folds, _ = build_patient_stratified_folds(np.asarray(cids), np.asarray(nbs, dtype=bool), n_splits=5, seed=2026)
    entries, best_entry, best_npz = evaluate_variants_across_modes(
        variant_configs=vcs,
        records_by_variant=records_by_variant,
        folds=folds,
        target_nb_spec=0.925,
        oof_threshold_mode="both",
    )
    assert len(entries) == 4  # 2 min_cc variants x 2 OOF modes (nb_quantile, max_sens_spec)
    vids = [e["variant_id"] for e in entries]
    assert len(vids) == len(set(vids))  # every variant_id strictly unique in JSON/CSV/best_variant_id
    assert set(vids) == {
        "TrackA_P5_voteoff_cc0__nb_quantile",
        "TrackA_P5_voteoff_cc0__max_sens_spec",
        "TrackA_P5_voteoff_cc50__nb_quantile",
        "TrackA_P5_voteoff_cc50__max_sens_spec",
    }
    assert {e["oof_threshold_mode"] for e in entries} == {"nb_quantile", "max_sens_spec"}
    assert all(e["upstream_selection_bias_warning"] is False for e in entries)
    assert all(len(e["fold_thresholds"]) == 5 for e in entries)
    assert all(e["go_nogo_gates_phase3"]["dice_gate_basis"] == "exact" for e in entries)
    assert best_entry is not None and best_entry["variant_id"] in vids
    assert best_npz is not None and len(best_npz) == 30

    # Verify nnUNetv2_predict command is strictly locked to -chk checkpoint_final.pth (never checkpoint_best.pth).
    assert LOCKED_NNUNET_CHECKPOINT == "checkpoint_final.pth"
    cmd = build_nnunetv2_predict_cmd(
        input_dir=Path("in"),
        output_dir=Path("out"),
        dataset_id=501,
        trainer="nnUNetTrainer_500epochs_NBCalib",
        disable_tta=True,
        checkpoint_name=LOCKED_NNUNET_CHECKPOINT,
    )
    assert "-chk" in cmd
    assert cmd[cmd.index("-chk") + 1] == "checkpoint_final.pth"
    assert "checkpoint_best.pth" not in cmd
