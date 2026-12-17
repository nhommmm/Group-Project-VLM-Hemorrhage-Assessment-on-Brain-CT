"""0-GPU pure-Python/NumPy/Nibabel unit tests for Phase 5 one-shot frozen Test evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import nibabel as nib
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
    load_frozen_phase3_config,
    sigmoid_scalar,
)
from eval_phase5_frozen_test import (  # noqa: E402
    _load_nifti_as_las,
    _prepare_las_test_inputs_for_chunk,
    _sha256_file,
    evaluate_phase5_frozen_test,
    main as phase5_main,
)
from validate_output import validate_findings  # noqa: E402


def _strict_json_loads(raw: str):
    """Reject NaN/Infinity/-Infinity to guarantee strict RFC-8259 JSON compliance."""
    def _reject_const(tok: str):
        raise ValueError(f"Forbidden non-finite JSON token detected: {tok}")

    return json.loads(raw, parse_constant=_reject_const)


def _write_las_nifti(path: Path, data_xyz: np.ndarray, zooms: tuple[float, float, float] = (0.5, 0.5, 5.0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([-zooms[0], zooms[1], zooms[2], 1.0])
    nii = nib.Nifti1Image(data_xyz, affine)
    nii.header.set_zooms(zooms)
    assert "".join(nib.aff2axcodes(nii.affine)) == "LAS"
    nib.save(nii, str(path))


def _build_synthetic_test_cohort(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Build synthetic 3-case LAS BHSD Test cohort in tmp_path (NEVER touches real test.csv)."""
    raw_bhsd = tmp_path / "raw_bhsd"
    pred_dir = tmp_path / "pred_dir"
    pred_dir.mkdir(parents=True, exist_ok=True)
    shape_xyz = (16, 16, 4)  # -> Z=4, Y=16, X=16

    cases = [
        # (case_id, gt_ch, pred_ch, pred_prob, should_pass_gate)
        ("ID_te0001_ID_s0001", 2, 2, float(sigmoid_scalar(6.5)), True),   # High-conf IPH -> PASS gate
        ("ID_te0002_ID_s0002", 1, 1, float(sigmoid_scalar(4.1)), True),   # Borderline EDH -> PASS gate + borderline alert
        ("ID_te0003_ID_s0003", 4, 4, float(sigmoid_scalar(1.2)), False),  # Low-logit SAH -> SUPPRESSED by frozen tau=3.3589!
    ]

    manifest_path = tmp_path / "synthetic_test.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "source_uri", "split"])
        w.writeheader()
        for idx, (cid, gt_ch, pred_ch, pred_p, _) in enumerate(cases):
            w.writerow({"case_id": f"bhsd_te_{idx}", "source_uri": f"hf://BHSD/{cid}.nii.gz", "split": "test"})

            # Write LAS image + LAS GT mask.
            img_xyz = np.full(shape_xyz, 40.0, dtype=np.float32)
            _write_las_nifti(raw_bhsd / "images" / f"{cid}.nii.gz", img_xyz)
            gt_xyz = np.zeros(shape_xyz, dtype=np.uint8)
            gt_xyz[2:8, 2:8, 1:3] = gt_ch  # 36 voxels/slice * 2 slices = 72 voxels
            _write_las_nifti(raw_bhsd / "ground truths" / f"{cid}.nii.gz", gt_xyz)

            # Write precomputed LAS nnU-Net predicted mask + (6, Z, Y, X) softmax probabilities.
            pred_xyz = np.zeros(shape_xyz, dtype=np.uint8)
            pred_xyz[2:8, 2:8, 1:3] = pred_ch
            _write_las_nifti(pred_dir / f"{cid}.nii.gz", pred_xyz)

            probs_6zyx = np.zeros((6, 4, 16, 16), dtype=np.float32)
            probs_6zyx[0] = 1.0
            probs_6zyx[0, 1:3, 2:8, 2:8] = 1.0 - pred_p
            probs_6zyx[pred_ch, 1:3, 2:8, 2:8] = pred_p
            np.savez_compressed(pred_dir / f"{cid}.npz", probabilities=probs_6zyx)

    return manifest_path, raw_bhsd, pred_dir


def test_phase5_blocks_without_explicit_confirmation_flag(tmp_path: Path) -> None:
    """Missing --i-confirm-one-shot-frozen-test MUST exit non-zero and raise PermissionError immediately."""
    rc = phase5_main(["--out-dir", str(tmp_path / "out"), "--pred-dir", str(tmp_path / "pred")])
    assert rc == 2

    # Also verify via subprocess CLI invocation.
    script_path = TOOLS_SCRIPTS / "eval_phase5_frozen_test.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--out-dir", str(tmp_path / "out"), "--pred-dir", str(tmp_path / "pred")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "--i-confirm-one-shot-frozen-test" in proc.stderr

    # And API guard raises PermissionError.
    with pytest.raises(PermissionError, match="--i-confirm-one-shot-frozen-test"):
        evaluate_phase5_frozen_test(
            confirm_one_shot=False,
            out_dir=tmp_path / "out",
            pred_dir=tmp_path / "pred",
        )


def test_phase5_end_to_end_frozen_config_no_retuning_and_all_6_outputs(tmp_path: Path) -> None:
    """End-to-end 0-GPU test on synthetic LAS test cohort: loads frozen config, applies fixed tau_logit, emits 6 valid files."""
    manifest_path, raw_bhsd, pred_dir = _build_synthetic_test_cohort(tmp_path)
    out_dir = tmp_path / "phase5_out"

    cfg = load_frozen_phase3_config(DEFAULT_FROZEN_CONFIG_PATH)
    summary = evaluate_phase5_frozen_test(
        confirm_one_shot=True,
        out_dir=out_dir,
        pred_dir=pred_dir,
        config_path=DEFAULT_FROZEN_CONFIG_PATH,
        test_manifest=manifest_path,
        raw_bhsd_dir=raw_bhsd,
        run_predict=False,
        cleanup_raw_npz=False,
        verify_test_checksum=False,
        tier1_train_manifest=None,
        val_manifest=None,
        nb_val_manifest=None,
        timing_by_case={"ID_te0001_ID_s0001": 9.5, "ID_te0002_ID_s0002": 10.1, "ID_te0003_ID_s0003": 9.8},
    )

    # 1. Verify frozen parameters loaded verbatim from frozen_phase3_consensus_config.json (0 retuning!).
    assert summary["zero_retuning_verified"] is True
    assert summary["variant_id"] == cfg["variant_id"]
    assert summary["frozen_model"]["trainer"] == "nnUNetTrainer_500epochs_NBCalib"
    assert summary["frozen_model"]["checkpoint_name"] == "checkpoint_final.pth"
    assert summary["frozen_sync_gate"]["tau_logit"] == pytest.approx(3.3589)
    assert summary["spatial_alignment_audit"]["cases_verified"] == 3
    assert summary["spatial_alignment_audit"]["max_simplex_err"] <= 1e-5

    # 2. Verify all 6 required output files exist.
    required_files = [
        "findings_v1.jsonl",
        "phase4_vlm_sidecar.jsonl",
        "phase5_test_summary.json",
        "phase5_test_report.md",
        "phase5_test_preds.npz",
        "phase5_alerts_summary.json",
    ]
    for fname in required_files:
        assert (out_dir / fname).is_file(), f"Missing expected output file: {fname}"

    # 3. Verify 100% findings.schema.json v1.0 PASS on every line of findings_v1.jsonl.
    docs = [json.loads(line) for line in (out_dir / "findings_v1.jsonl").read_text(encoding="utf-8").splitlines()]
    sidecars = [json.loads(line) for line in (out_dir / "phase4_vlm_sidecar.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(docs) == 3 and len(sidecars) == 3
    for doc in docs:
        assert validate_findings(doc) == []

    # 4. Verify frozen gate (tau_logit=3.3589) kept cases 1 & 2 and suppressed case 3 (logit=1.2).
    assert docs[0]["presence"]["label"] == "positive"
    assert docs[1]["presence"]["label"] == "positive"
    assert docs[2]["presence"]["label"] == "negative"
    assert sidecars[1]["clinical_review_flags"]["borderline_gate_confidence"] is True
    assert sidecars[2]["clinical_review_flags"]["gate_suppressed_raw_lesion"] is True
    assert sidecars[2]["triage_priority"] == "ROUTINE_REVIEW_SUPPRESSED"

    # 5. Verify NPZ preserves raw seg_case_voxels (>0 for case 3) vs post-gate seg_vote_case_voxels (==0 for case 3).
    with np.load(out_dir / "phase5_test_preds.npz", allow_pickle=False) as zf:
        assert int(zf["seg_case_voxels"][2, 0]) > 0
        assert int(zf["seg_vote_case_voxels"][2, 0]) == 0
        assert int(zf["seg_vote_case_voxels"][0, 0]) == 72

    alerts_j = _strict_json_loads((out_dir / "phase5_alerts_summary.json").read_text(encoding="utf-8"))
    assert alerts_j["schema_v1_all_passed"] is True
    assert alerts_j["flag_counts"]["borderline_gate_confidence"]["total"] == 1
    assert alerts_j["flag_counts"]["gate_suppressed_raw_lesion"]["total"] == 1


def test_phase5_bhsd_only_zero_normal_cases_end_to_end(tmp_path: Path) -> None:
    """Zero-Trust Pre-Flight test: 100% diseased BHSD-only cohort (n_normal=0, support_neg=0 for Any_ICH).

    Verifies:
    - Zero crashes in evaluate_cohort / safe_auroc / safe_auprc / normal_scans / Markdown report.
    - Strict allow_nan=False across all JSON/JSONL files (0 NaN/Infinity tokens).
    - NB-only Go/No-Go gates explicitly report `not_applicable_bhsd_only_test` (never false FAIL).
    - Applicable BHSD gates (Dice, Sens, Agreement, Kappa, Latency, Schema v1.0) all PASS when met.
    """
    raw_bhsd = tmp_path / "raw_bhsd_zero_nb"
    pred_dir = tmp_path / "pred_dir_zero_nb"
    out_dir = tmp_path / "out_zero_nb"
    pred_dir.mkdir(parents=True, exist_ok=True)
    shape_xyz = (16, 16, 4)

    # 4 diseased BHSD cases spanning multiple subtypes (0 normal cases -> n_normal=0).
    cases = [
        ("ID_bz0001_ID_s0001", 1, float(sigmoid_scalar(6.2))),  # EDH
        ("ID_bz0002_ID_s0002", 2, float(sigmoid_scalar(6.5))),  # IPH
        ("ID_bz0003_ID_s0003", 3, float(sigmoid_scalar(5.8))),  # IVH
        ("ID_bz0004_ID_s0004", 5, float(sigmoid_scalar(6.0))),  # SDH
    ]
    manifest_path = tmp_path / "bhsd_only_test.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "source_uri", "split"])
        w.writeheader()
        for idx, (cid, ch, prob) in enumerate(cases):
            w.writerow({"case_id": f"bhsd_only_{idx}", "source_uri": f"hf://BHSD/{cid}.nii.gz", "split": "test"})
            _write_las_nifti(raw_bhsd / "images" / f"{cid}.nii.gz", np.full(shape_xyz, 35.0, dtype=np.float32))
            gt_xyz = np.zeros(shape_xyz, dtype=np.uint8)
            gt_xyz[2:8, 2:8, 1:3] = ch
            _write_las_nifti(raw_bhsd / "ground truths" / f"{cid}.nii.gz", gt_xyz)
            _write_las_nifti(pred_dir / f"{cid}.nii.gz", gt_xyz)

            probs_6zyx = np.zeros((6, 4, 16, 16), dtype=np.float32)
            probs_6zyx[0] = 1.0
            probs_6zyx[0, 1:3, 2:8, 2:8] = 1.0 - prob
            probs_6zyx[ch, 1:3, 2:8, 2:8] = prob
            np.savez_compressed(pred_dir / f"{cid}.npz", probabilities=probs_6zyx)

    # Also build a matching synthetic split_config.json to exercise SHA-256 + count enforcement!
    split_cfg = tmp_path / "split_config.json"
    split_cfg.write_text(
        json.dumps(
            {
                "split_checksums": {"test": _sha256_file(manifest_path)},
                "counts": {"test": {"cases": 4, "patients": 4}},
            }
        ),
        encoding="utf-8",
    )

    summary = evaluate_phase5_frozen_test(
        confirm_one_shot=True,
        out_dir=out_dir,
        pred_dir=pred_dir,
        config_path=DEFAULT_FROZEN_CONFIG_PATH,
        test_manifest=manifest_path,
        nb_test_manifest=None,
        raw_bhsd_dir=raw_bhsd,
        run_predict=False,
        cleanup_raw_npz=False,
        split_config_path=split_cfg,
        verify_test_checksum=True,
        train_manifest=None,
        tier1_train_manifest=None,
        val_manifest=None,
        nb_val_manifest=None,
        timing_by_case={cid: 9.5 for cid, _, _ in cases},
    )

    # 1. All 6 files exist & parse cleanly with strict no-NaN parser.
    for fname in (
        "findings_v1.jsonl",
        "phase4_vlm_sidecar.jsonl",
        "phase5_test_summary.json",
        "phase5_test_report.md",
        "phase5_test_preds.npz",
        "phase5_alerts_summary.json",
    ):
        assert (out_dir / fname).is_file()

    sum_j = _strict_json_loads((out_dir / "phase5_test_summary.json").read_text(encoding="utf-8"))
    alerts_j = _strict_json_loads((out_dir / "phase5_alerts_summary.json").read_text(encoding="utf-8"))
    docs = [_strict_json_loads(line) for line in (out_dir / "findings_v1.jsonl").read_text(encoding="utf-8").splitlines()]
    sidecars = [_strict_json_loads(line) for line in (out_dir / "phase4_vlm_sidecar.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(docs) == 4 and len(sidecars) == 4
    for doc in docs:
        assert validate_findings(doc) == []

    # 2. Check n_normal=0 handling (support_neg=0 for Any_ICH -> None, NOT crash/NaN).
    any_cls = sum_j["post_gate_3d_eval"]["group_c_classification"]["case_level"]["Any_ICH"]
    assert any_cls["support_pos"] == 4
    assert any_cls["support_neg"] == 0
    assert any_cls["auroc"] is None
    assert any_cls["auprc"] is None
    assert any_cls["specificity"] is None
    assert sum_j["post_gate_3d_eval"]["group_a_whole_ich"]["normal_scans"]["num_cases"] == 0
    assert sum_j["post_gate_3d_eval"]["group_a_whole_ich"]["normal_scans"]["seg_any_ich_specificity"] is None
    assert sum_j["leakage_audit"]["checksum_verified"] is True

    # 3. Check Phase 5 Go/No-Go gates: NB gates explicitly marked not_applicable_bhsd_only_test!
    g5 = sum_j["go_nogo_gates"]
    assert g5["cohort_mode"] == "bhsd_only_test"
    assert g5["n_diseased"] == 4 and g5["n_normal"] == 0
    assert g5["gates"]["nb_cls_spec"]["status"] == "not_applicable_bhsd_only_test"
    assert g5["gates"]["nb_seg_spec"]["status"] == "not_applicable_bhsd_only_test"
    assert g5["gates"]["whole_ich_dice_3d"]["status"] == "PASS"
    assert g5["gates"]["case_any_ich_sensitivity"]["status"] == "PASS"
    assert g5["gates"]["case_exact_agreement"]["status"] == "PASS"
    assert g5["gates"]["slice_exact_agreement"]["status"] == "PASS"
    assert g5["gates"]["case_macro_kappa"]["status"] == "PASS"
    assert g5["gates"]["latency"]["status"] == "PASS"
    assert g5["gates"]["schema_v1"]["status"] == "PASS"
    assert g5["applicable_gates_total"] == 7
    assert g5["applicable_gates_passed"] == 7
    assert g5["all_applicable_gates_passed"] is True
    assert set(g5["not_applicable_gates"]) == {"nb_cls_spec", "nb_seg_spec"}

    # 4. Markdown report renders N/A safely & explicitly displays not_applicable_bhsd_only_test.
    md = (out_dir / "phase5_test_report.md").read_text(encoding="utf-8")
    assert "not_applicable_bhsd_only_test" in md
    assert "N/A" in md
    assert "None" not in md
    assert alerts_j["schema_v1_all_passed"] is True


def test_phase5_checksum_count_and_las_affine_guards(tmp_path: Path) -> None:
    """Verify SHA-256 mismatch, count mismatch, LPS->LAS canonicalization, and affine mismatch guards."""
    manifest_path, raw_bhsd, pred_dir = _build_synthetic_test_cohort(tmp_path)

    # 1. Wrong SHA-256 must fail fast.
    bad_cksum_cfg = tmp_path / "bad_cksum.json"
    bad_cksum_cfg.write_text(
        json.dumps({"split_checksums": {"test": "sha256:0000"}, "counts": {"test": {"cases": 3, "patients": 3}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        evaluate_phase5_frozen_test(
            confirm_one_shot=True,
            out_dir=tmp_path / "out_bad_cksum",
            pred_dir=pred_dir,
            test_manifest=manifest_path,
            raw_bhsd_dir=raw_bhsd,
            split_config_path=bad_cksum_cfg,
            verify_test_checksum=True,
            train_manifest=None,
            tier1_train_manifest=None,
            val_manifest=None,
            nb_val_manifest=None,
        )

    # 2. Wrong expected test case count must fail fast.
    bad_cnt_cfg = tmp_path / "bad_cnt.json"
    bad_cnt_cfg.write_text(
        json.dumps(
            {
                "split_checksums": {"test": _sha256_file(manifest_path)},
                "counts": {"test": {"cases": 30, "patients": 30}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="count mismatch"):
        evaluate_phase5_frozen_test(
            confirm_one_shot=True,
            out_dir=tmp_path / "out_bad_cnt",
            pred_dir=pred_dir,
            test_manifest=manifest_path,
            raw_bhsd_dir=raw_bhsd,
            split_config_path=bad_cnt_cfg,
            verify_test_checksum=True,
            train_manifest=None,
            tier1_train_manifest=None,
            val_manifest=None,
            nb_val_manifest=None,
        )

    # 3. Non-LAS (LPS) input NIfTI is canonicalized cleanly to LAS (NOT RAS!) for nnUNetv2_predict.
    lps_path = tmp_path / "lps_case.nii.gz"
    arr = np.arange(8 * 6 * 4, dtype=np.float32).reshape(8, 6, 4)
    lps_affine = np.diag([-0.5, -0.5, 5.0, 1.0])
    lps_nii = nib.Nifti1Image(arr, lps_affine)
    assert "".join(nib.aff2axcodes(lps_nii.affine)) == "LPS"
    nib.save(lps_nii, str(lps_path))

    nii_las, orig_ax, was_reor = _load_nifti_as_las(lps_path)
    assert orig_ax == "LPS" and was_reor is True
    assert "".join(nib.aff2axcodes(nii_las.affine)) == "LAS"
    # Y axis flipped (P->A), X and Z untouched.
    np.testing.assert_array_equal(np.asarray(nii_las.dataobj), arr[:, ::-1, :])

    staged_dir = tmp_path / "staged_in"
    reor_ids = _prepare_las_test_inputs_for_chunk(
        [{"case_id": "ID_lps01_ID_s01", "img_path": lps_path}], staged_dir
    )
    assert reor_ids == ["ID_lps01_ID_s01"]
    staged_nii = nib.load(str(staged_dir / "ID_lps01_ID_s01_0000.nii.gz"))
    assert "".join(nib.aff2axcodes(staged_nii.affine)) == "LAS"

    # 4. Pred-vs-image affine mismatch must still raise ValueError (hard guard preserved).
    cid0 = "ID_te0001_ID_s0001"
    bad_pred_nii = nib.load(str(pred_dir / f"{cid0}.nii.gz"))
    shifted_aff = bad_pred_nii.affine.copy()
    shifted_aff[0, 3] += 5.0
    nib.save(nib.Nifti1Image(np.asarray(bad_pred_nii.dataobj), shifted_aff), str(pred_dir / f"{cid0}.nii.gz"))
    with pytest.raises(ValueError, match="predicted mask affine mismatch"):
        evaluate_phase5_frozen_test(
            confirm_one_shot=True,
            out_dir=tmp_path / "out_bad_aff",
            pred_dir=pred_dir,
            test_manifest=manifest_path,
            raw_bhsd_dir=raw_bhsd,
            verify_test_checksum=False,
            train_manifest=None,
            tier1_train_manifest=None,
            val_manifest=None,
            nb_val_manifest=None,
        )


def test_phase5_gt_header_gantry_tilt_warning_vs_hard_gt_guards(tmp_path: Path) -> None:
    """Verify BHSD GT sform/qform gantry-tilt/origin header diff (~0.387) logs structured warning
    without crashing, while GT shape, flipped axcodes, and large zoom mismatch remain hard ValueErrors."""
    # A. Benign BHSD GT header discrepancy (gantry-tilt shear + origin offset ~0.387, exact shape/LAS/zooms).
    manifest_ok, raw_ok, pred_ok = _build_synthetic_test_cohort(tmp_path / "bhsd_gt_warn")
    cid0 = "ID_te0001_ID_s0001"
    gt_path0 = raw_ok / "ground truths" / f"{cid0}.nii.gz"
    img_nii0 = nib.load(str(raw_ok / "images" / f"{cid0}.nii.gz"))
    gt_nii0 = nib.load(str(gt_path0))

    # Build a LAS GT header with mild CT gantry-tilt shear + origin diff (~0.387) preserving exact zooms (0.5, 0.5, 5.0).
    theta = np.deg2rad(4.4)  # sin(4.4 deg) * 5.0 mm ~= 0.3836 mm shear on Z-column!
    tilted_aff = img_nii0.affine.copy()
    tilted_aff[1, 2] = 5.0 * np.sin(theta)
    tilted_aff[2, 2] = 5.0 * np.cos(theta)
    tilted_aff[2, 3] += 0.387144
    gt_tilted = nib.Nifti1Image(np.asarray(gt_nii0.dataobj, dtype=np.uint8), tilted_aff)
    gt_tilted.set_sform(tilted_aff, code=1)
    gt_tilted.set_qform(img_nii0.affine, code=1)
    gt_tilted.header.set_zooms(img_nii0.header.get_zooms()[:3])
    assert "".join(nib.aff2axcodes(gt_tilted.affine)) == "LAS"
    nib.save(gt_tilted, str(gt_path0))

    out_warn = tmp_path / "out_gt_warn"
    summary = evaluate_phase5_frozen_test(
        confirm_one_shot=True,
        out_dir=out_warn,
        pred_dir=pred_ok,
        test_manifest=manifest_ok,
        raw_bhsd_dir=raw_ok,
        verify_test_checksum=False,
        train_manifest=None,
        tier1_train_manifest=None,
        val_manifest=None,
        nb_val_manifest=None,
    )
    sum_j = _strict_json_loads((out_warn / "phase5_test_summary.json").read_text(encoding="utf-8"))
    sa = sum_j["spatial_alignment_audit"]
    assert sa["gt_affine_header_warning_count"] == 1
    assert len(sa["gt_affine_header_warnings"]) == 1
    w0 = sa["gt_affine_header_warnings"][0]
    assert w0["case_id"] == cid0
    assert w0["max_affine_diff"] == pytest.approx(0.387144, abs=1e-4)
    assert w0["max_rot_shear_diff"] > 0.3
    assert w0["max_origin_diff"] == pytest.approx(0.387144, abs=1e-4)
    assert w0["max_zoom_diff"] <= 1e-4
    assert w0["img_axcodes"] == ["L", "A", "S"]
    assert w0["gt_axcodes"] == ["L", "A", "S"]
    assert w0["shape_match"] is True
    for k in ("img_sform_code", "gt_sform_code", "img_qform_code", "gt_qform_code"):
        assert isinstance(w0[k], int)
    md = (out_warn / "phase5_test_report.md").read_text(encoding="utf-8")
    assert "gt_affine_header_warnings = 1" in md
    assert summary["alerts_overview"]["schema_v1_all_passed"] is True

    # B. Hard guard 1: GT shape mismatch MUST raise ValueError.
    manifest_sh, raw_sh, pred_sh = _build_synthetic_test_cohort(tmp_path / "bad_gt_shape")
    bad_shape_gt = np.zeros((16, 16, 6), dtype=np.uint8)
    _write_las_nifti(raw_sh / "ground truths" / f"{cid0}.nii.gz", bad_shape_gt)
    with pytest.raises(ValueError, match="GT shape mismatch"):
        evaluate_phase5_frozen_test(
            confirm_one_shot=True,
            out_dir=tmp_path / "out_bad_gt_shape",
            pred_dir=pred_sh,
            test_manifest=manifest_sh,
            raw_bhsd_dir=raw_sh,
            verify_test_checksum=False,
            train_manifest=None,
            tier1_train_manifest=None,
            val_manifest=None,
            nb_val_manifest=None,
        )

    # C. Hard guard 2: GT flipped axcodes (RAS vs LAS image) MUST raise ValueError.
    manifest_ax, raw_ax, pred_ax = _build_synthetic_test_cohort(tmp_path / "bad_gt_ax")
    ras_aff = np.diag([0.5, 0.5, 5.0, 1.0])
    ras_gt = nib.Nifti1Image(np.zeros((16, 16, 4), dtype=np.uint8), ras_aff)
    assert "".join(nib.aff2axcodes(ras_gt.affine)) == "RAS"
    nib.save(ras_gt, str(raw_ax / "ground truths" / f"{cid0}.nii.gz"))
    with pytest.raises(ValueError, match="GT axcodes orientation mismatch"):
        evaluate_phase5_frozen_test(
            confirm_one_shot=True,
            out_dir=tmp_path / "out_bad_gt_ax",
            pred_dir=pred_ax,
            test_manifest=manifest_ax,
            raw_bhsd_dir=raw_ax,
            verify_test_checksum=False,
            train_manifest=None,
            tier1_train_manifest=None,
            val_manifest=None,
            nb_val_manifest=None,
        )

    # A2. Realistic ~20-deg CT gantry-tilt on 5.0 mm slices: XY zooms match (0.5, 0.5),
    #     oblique Z step = 5.0 / cos(20 deg) ~= 5.3209 mm (z_diff ~= 0.3209 mm / 6.42%, cos_sim ~= 0.9397)
    #     -> MUST NOT crash, MUST log z_zoom_diff_mm & z_zoom_rel_diff in gt_affine_header_warnings.
    manifest_tilt, raw_tilt, pred_tilt = _build_synthetic_test_cohort(tmp_path / "bhsd_gt_tilt20")
    gt_path_t = raw_tilt / "ground truths" / f"{cid0}.nii.gz"
    img_nii_t = nib.load(str(raw_tilt / "images" / f"{cid0}.nii.gz"))
    gt_nii_t = nib.load(str(gt_path_t))
    tilt_rad = np.deg2rad(20.0)
    z_oblique = 5.0 / np.cos(tilt_rad)  # ~5.320889 mm
    tilt20_aff = img_nii_t.affine.copy()
    tilt20_aff[1, 2] = z_oblique * np.sin(tilt_rad)  # ~1.81985 mm shear
    tilt20_aff[2, 2] = 5.0  # orthogonal slice spacing = 5.0 mm
    gt_tilt20 = nib.Nifti1Image(np.asarray(gt_nii_t.dataobj, dtype=np.uint8), tilt20_aff)
    gt_tilt20.set_sform(tilt20_aff, code=1)
    gt_tilt20.set_qform(img_nii_t.affine, code=1)
    gt_tilt20.header.set_zooms((0.5, 0.5, float(z_oblique)))
    assert "".join(nib.aff2axcodes(gt_tilt20.affine)) == "LAS"
    nib.save(gt_tilt20, str(gt_path_t))

    out_tilt20 = tmp_path / "out_gt_tilt20"
    evaluate_phase5_frozen_test(
        confirm_one_shot=True,
        out_dir=out_tilt20,
        pred_dir=pred_tilt,
        test_manifest=manifest_tilt,
        raw_bhsd_dir=raw_tilt,
        verify_test_checksum=False,
        train_manifest=None,
        tier1_train_manifest=None,
        val_manifest=None,
        nb_val_manifest=None,
    )
    sum_t20 = _strict_json_loads((out_tilt20 / "phase5_test_summary.json").read_text(encoding="utf-8"))
    sa_t20 = sum_t20["spatial_alignment_audit"]
    assert sa_t20["gt_affine_header_warning_count"] == 1
    wt = sa_t20["gt_affine_header_warnings"][0]
    assert wt["case_id"] == cid0
    assert wt["z_zoom_diff_mm"] == pytest.approx(z_oblique - 5.0, abs=1e-3)
    assert wt["z_zoom_rel_diff"] == pytest.approx((z_oblique - 5.0) / 5.0, abs=1e-3)
    assert wt["min_axis_cos_sim"] == pytest.approx(np.cos(tilt_rad), abs=1e-3)
    assert wt["shape_match"] is True

    # D1. Hard guard 3a: GT in-plane (X, Y) voxel zoom mismatch (> 1%) MUST raise ValueError.
    manifest_xy, raw_xy, pred_xy = _build_synthetic_test_cohort(tmp_path / "bad_gt_xy_zoom")
    _write_las_nifti(
        raw_xy / "ground truths" / f"{cid0}.nii.gz",
        np.zeros((16, 16, 4), dtype=np.uint8),
        zooms=(0.52, 0.5, 5.0),  # +4% on X (> 1%)
    )
    with pytest.raises(ValueError, match=r"in-plane \(X,Y\) voxel zooms mismatch"):
        evaluate_phase5_frozen_test(
            confirm_one_shot=True,
            out_dir=tmp_path / "out_bad_gt_xy_zoom",
            pred_dir=pred_xy,
            test_manifest=manifest_xy,
            raw_bhsd_dir=raw_xy,
            verify_test_checksum=False,
            train_manifest=None,
            tier1_train_manifest=None,
            val_manifest=None,
            nb_val_manifest=None,
        )

    # D2. Hard guard 3b: GT Z-axis voxel zoom mismatch (> 15%, e.g. 5.0 mm vs 6.5 mm) MUST raise ValueError.
    manifest_zm, raw_zm, pred_zm = _build_synthetic_test_cohort(tmp_path / "bad_gt_zoom")
    _write_las_nifti(
        raw_zm / "ground truths" / f"{cid0}.nii.gz",
        np.zeros((16, 16, 4), dtype=np.uint8),
        zooms=(0.5, 0.5, 6.5),
    )
    with pytest.raises(ValueError, match="Z-axis voxel zoom mismatch"):
        evaluate_phase5_frozen_test(
            confirm_one_shot=True,
            out_dir=tmp_path / "out_bad_gt_zoom",
            pred_dir=pred_zm,
            test_manifest=manifest_zm,
            raw_bhsd_dir=raw_zm,
            verify_test_checksum=False,
            train_manifest=None,
            tier1_train_manifest=None,
            val_manifest=None,
            nb_val_manifest=None,
        )
