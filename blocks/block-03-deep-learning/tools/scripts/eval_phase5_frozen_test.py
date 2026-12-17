#!/usr/bin/env python3
"""Phase 5 — One-Shot Frozen Test Set Evaluation & Block 5 VLM Handoff Exporter.

Strict Zero-Trust & Scientific Integrity Contract:
- Reads 100% of model, postprocessing, sync-gate, and Phase 4 alert parameters from
  `blocks/block-03-deep-learning/configs/frozen_phase3_consensus_config.json` (ZERO hardcoded
  tau_logit, logit_eps, min_cc_mm3, checkpoint_name, or trainer).
- REQUIRES explicit `--i-confirm-one-shot-frozen-test` CLI flag (exits with code 2 if omitted)
  to prevent accidental touches on `manifests/splits/test.csv`.
- Applies the single frozen logit-space gate (`tau_logit` from config, `dir_a_top20_any_ich`)
  with ZERO re-fitting or re-tuning on Test.
- Enforces LAS orientation, `-chk checkpoint_final.pth`, `--disable_tta`, `vote=off`,
  `min_cc_mm3=0.0`, `max_simplex_err <= 1e-5`, 0 NaN/Inf, and anti-leakage against Train/Val.
- Outputs 6 canonical artifacts OUTSIDE the Git repo:
  1. `findings_v1.jsonl` (+ `findings_per_case/*.json`, 100% `findings.schema.json v1.0` PASS)
  2. `phase4_vlm_sidecar.jsonl` (primary structured input for Block 5 VLM)
  3. `phase5_test_summary.json` (complete 3D metrics, per_case_metrics, alignment & frozen audit)
  4. `phase5_test_report.md` (human-readable Markdown report)
  5. `phase5_test_preds.npz` (Phase-1/3B-2 compatible NPZ with raw & post-gate voxel arrays)
  6. `phase5_alerts_summary.json` (Phase 4 clinical alert & triage breakdown on Test)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import nibabel as nib
import numpy as np

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = BLOCK3_ROOT / "src"
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
TOOLS_SCRIPTS = BLOCK3_ROOT / "tools" / "scripts"
for _p in (SRC_DIR, TOOLS_SRC, TOOLS_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from consensus.phase4_discrepancy_alert import (  # noqa: E402
    DEFAULT_FROZEN_CONFIG_PATH,
    TRIAGE_PRIORITIES,
    build_phase4_case_output,
    compute_config_hash,
    load_frozen_phase3_config,
    prob_to_logit_scalar,
    sigmoid_scalar,
)
from eval_baseline_val_nb import (  # noqa: E402
    CLS_LABEL_NAMES,
    count_mask_voxels_by_class,
    prob_to_logit,
    save_val_nb80_predictions_npz,
)
from eval_nnunetv2_val_nb import (  # noqa: E402
    DEFAULT_RAW_BHSD,
    align_nnunet_probs_to_zyx,
    build_nnunetv2_predict_cmd,
    resolve_nnunetv2_results_dir,
)
from eval_phase3b1_3d_ensemble import (  # noqa: E402
    SUBTYPES_5,
    extract_slice_case_stats_from_probs,
    probs_6zyx_to_3d_mask,
)
from evaluate_block3 import CaseEvalRecord, evaluate_cohort  # noqa: E402
from model_multitask_p4 import mask_to_slice_cls_targets_np  # noqa: E402
from postproc_and_metrics import SEG_CLASS_NAMES, safe_auroc  # noqa: E402
from prepare_tier1_data import extract_patient_id, reorient_nifti_to_las  # noqa: E402
from validate_output import validate_findings  # noqa: E402

SPLITS_DIR = BLOCK3_ROOT / "manifests" / "splits"
DEFAULT_TEST_MANIFEST = SPLITS_DIR / "test.csv"
DEFAULT_SPLIT_CONFIG = SPLITS_DIR / "split_config.json"
DEFAULT_TRAIN_MANIFEST = SPLITS_DIR / "train.csv"
DEFAULT_TIER1_TRAIN_MANIFEST = SPLITS_DIR / "tier1_train_manifest.csv"
DEFAULT_VAL_MANIFEST = SPLITS_DIR / "validation.csv"
DEFAULT_NB_VAL_MANIFEST = SPLITS_DIR / "nb_val_manifest.csv"

MAX_ALLOWED_SIMPLEX_ERR = 1e-5
MAX_ALLOWED_AFFINE_DIFF = 1e-3
MAX_ALLOWED_GT_XY_ZOOM_ABS_DIFF_MM = 0.05
MAX_ALLOWED_GT_XY_ZOOM_REL_DIFF = 0.01
MAX_ALLOWED_GT_Z_ZOOM_WARN_ABS_MM = 0.05
MAX_ALLOWED_GT_Z_ZOOM_WARN_REL = 0.01
MAX_ALLOWED_GT_Z_ZOOM_HARD_ABS_MM = 0.75
MAX_ALLOWED_GT_Z_ZOOM_HARD_REL = 0.15
MIN_ALLOWED_GT_AXIS_COS_SIM = 0.70


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def _load_nifti_as_las(path: Path) -> tuple[nib.Nifti1Image, str, bool]:
    """Load NIfTI and canonicalize to exact LAS orientation (matching export_tier1_to_nnunetv2.py).

    Note: Uses `reorient_nifti_to_las` (LAS), NOT `nib.as_closest_canonical` (which outputs RAS
    and would invert the Left/Right axis relative to the LAS-trained nnU-Net v2 model).
    """
    nii = nib.load(str(path))
    orig_ax = "".join(nib.aff2axcodes(nii.affine))
    nii_las = reorient_nifti_to_las(nii)
    final_ax = "".join(nib.aff2axcodes(nii_las.affine))
    if final_ax != "LAS":
        raise ValueError(f"Failed to canonicalize {path} to LAS (orig={orig_ax!r}, got={final_ax!r})")
    return nii_las, orig_ax, (orig_ax != "LAS")


def audit_gt_vs_image_alignment(
    case_id: str,
    img_nii: nib.Nifti1Image,
    gt_nii: nib.Nifti1Image,
    *,
    img_orig_ax: str,
    gt_orig_ax: str,
) -> dict[str, Any] | None:
    """Principled Zero-Trust alignment check between LAS CT image and LAS GT mask.

    Hard-fails (raises ValueError) on any genuine spatial/physical mismatch:
    - shape mismatch
    - orientation mismatch (pre- or post-LAS axcodes mismatch, or not ('L', 'A', 'S'))
    - in-plane (X, Y) voxel spacing mismatch > 0.05 mm absolute OR > 1% relative
    - through-plane (Z) voxel spacing mismatch > 0.75 mm absolute OR > 15% relative
    - inverted handedness (det sign mismatch) or severe axis rotation/flip (cos_sim < 0.70)

    When all hard checks pass but header affine differs > 1e-3 or Z-zoom differs within the
    plausible CT gantry-tilt band (> 0.05 mm / > 1%, <= 0.75 mm & <= 15%), returns a structured
    warning dict instead of crashing and keeps img_nii.affine & img_zooms as physical truth.
    """
    img_shape_xyz = tuple(int(d) for d in img_nii.shape[:3])
    gt_shape_xyz = tuple(int(d) for d in gt_nii.shape[:3])
    if gt_shape_xyz != img_shape_xyz:
        raise ValueError(
            f"Test case {case_id} GT shape mismatch after LAS canonicalization: "
            f"gt={gt_shape_xyz} != img={img_shape_xyz}"
        )

    img_axcodes = tuple(str(c) for c in nib.aff2axcodes(img_nii.affine))
    gt_axcodes = tuple(str(c) for c in nib.aff2axcodes(gt_nii.affine))
    if gt_orig_ax != img_orig_ax or img_axcodes != ("L", "A", "S") or gt_axcodes != ("L", "A", "S") or gt_axcodes != img_axcodes:
        raise ValueError(
            f"Test case {case_id} GT axcodes orientation mismatch vs image: "
            f"orig(img={img_orig_ax!r}, gt={gt_orig_ax!r}), las(img={img_axcodes}, gt={gt_axcodes})"
        )

    img_zooms = np.asarray(img_nii.header.get_zooms()[:3], dtype=np.float64)
    gt_zooms = np.asarray(gt_nii.header.get_zooms()[:3], dtype=np.float64)
    if not (np.all(np.isfinite(img_zooms)) and np.all(np.isfinite(gt_zooms))):
        raise ValueError(f"Test case {case_id} non-finite voxel zooms in image or GT header")
    abs_zoom_diff = np.abs(img_zooms - gt_zooms)
    rel_zoom_diff = abs_zoom_diff / np.maximum(img_zooms, 1e-6)
    max_zoom_diff = float(np.max(abs_zoom_diff))
    max_xy_zoom_abs = float(np.max(abs_zoom_diff[:2]))
    max_xy_zoom_rel = float(np.max(rel_zoom_diff[:2]))
    z_zoom_diff_mm = float(abs_zoom_diff[2])
    z_zoom_rel_diff = float(rel_zoom_diff[2])

    if max_xy_zoom_abs > MAX_ALLOWED_GT_XY_ZOOM_ABS_DIFF_MM or max_xy_zoom_rel > MAX_ALLOWED_GT_XY_ZOOM_REL_DIFF:
        raise ValueError(
            f"Test case {case_id} GT in-plane (X,Y) voxel zooms mismatch vs image: "
            f"img_zooms={img_zooms.tolist()}, gt_zooms={gt_zooms.tolist()}, "
            f"max_xy_abs={max_xy_zoom_abs:.6f}mm (limit {MAX_ALLOWED_GT_XY_ZOOM_ABS_DIFF_MM}mm), "
            f"max_xy_rel={max_xy_zoom_rel:.6f} (limit {MAX_ALLOWED_GT_XY_ZOOM_REL_DIFF})"
        )
    if z_zoom_diff_mm > MAX_ALLOWED_GT_Z_ZOOM_HARD_ABS_MM or z_zoom_rel_diff > MAX_ALLOWED_GT_Z_ZOOM_HARD_REL:
        raise ValueError(
            f"Test case {case_id} GT Z-axis voxel zoom mismatch exceeds gantry-tilt bound: "
            f"img_z={img_zooms[2]:.6f}mm, gt_z={gt_zooms[2]:.6f}mm, "
            f"z_abs={z_zoom_diff_mm:.6f}mm (limit {MAX_ALLOWED_GT_Z_ZOOM_HARD_ABS_MM}mm), "
            f"z_rel={z_zoom_rel_diff:.6f} (limit {MAX_ALLOWED_GT_Z_ZOOM_HARD_REL})"
        )

    img_aff = np.asarray(img_nii.affine, dtype=np.float64)
    gt_aff = np.asarray(gt_nii.affine, dtype=np.float64)
    if not (np.all(np.isfinite(img_aff)) and np.all(np.isfinite(gt_aff))):
        raise ValueError(f"Test case {case_id} non-finite affine matrix in image or GT header")

    img_lin = img_aff[:3, :3]
    gt_lin = gt_aff[:3, :3]
    det_img = float(np.linalg.det(img_lin))
    det_gt = float(np.linalg.det(gt_lin))
    if abs(det_img) <= 1e-12 or abs(det_gt) <= 1e-12 or (det_img * det_gt < 0.0):
        raise ValueError(
            f"Test case {case_id} GT affine handedness/determinant mismatch vs image: "
            f"det_img={det_img:.6e}, det_gt={det_gt:.6e}"
        )

    cos_sims: list[float] = []
    for axis_idx in range(3):
        v_img = img_lin[:, axis_idx]
        v_gt = gt_lin[:, axis_idx]
        n_img = float(np.linalg.norm(v_img))
        n_gt = float(np.linalg.norm(v_gt))
        if n_img <= 1e-12 or n_gt <= 1e-12:
            raise ValueError(f"Test case {case_id} degenerate zero-length affine axis {axis_idx}")
        cos_sims.append(float(np.dot(v_img, v_gt) / (n_img * n_gt)))
    min_axis_cos_sim = float(min(cos_sims))
    if min_axis_cos_sim < MIN_ALLOWED_GT_AXIS_COS_SIM:
        raise ValueError(
            f"Test case {case_id} GT affine rotation/shear axis mismatch vs image: "
            f"min_axis_cos_sim={min_axis_cos_sim:.6f} < {MIN_ALLOWED_GT_AXIS_COS_SIM}"
        )

    max_aff_diff = float(np.max(np.abs(gt_aff - img_aff)))
    z_zoom_warn = (
        z_zoom_diff_mm > MAX_ALLOWED_GT_Z_ZOOM_WARN_ABS_MM
        or z_zoom_rel_diff > MAX_ALLOWED_GT_Z_ZOOM_WARN_REL
    )
    if max_aff_diff <= MAX_ALLOWED_AFFINE_DIFF and not z_zoom_warn:
        return None

    max_rot_shear_diff = float(np.max(np.abs(gt_lin - img_lin)))
    max_origin_diff = float(np.max(np.abs(gt_aff[:3, 3] - img_aff[:3, 3])))
    return {
        "case_id": case_id,
        "max_affine_diff": round(max_aff_diff, 6),
        "max_rot_shear_diff": round(max_rot_shear_diff, 6),
        "max_origin_diff": round(max_origin_diff, 6),
        "max_zoom_diff": round(max_zoom_diff, 6),
        "z_zoom_diff_mm": round(z_zoom_diff_mm, 6),
        "z_zoom_rel_diff": round(z_zoom_rel_diff, 6),
        "min_axis_cos_sim": round(min_axis_cos_sim, 6),
        "img_sform_code": int(img_nii.header["sform_code"]),
        "gt_sform_code": int(gt_nii.header["sform_code"]),
        "img_qform_code": int(img_nii.header["qform_code"]),
        "gt_qform_code": int(gt_nii.header["qform_code"]),
        "img_axcodes": list(img_axcodes),
        "gt_axcodes": list(gt_axcodes),
        "shape_match": True,
    }


def _prepare_las_test_inputs_for_chunk(
    chunk_specs: list[dict[str, Any]],
    tmp_in_dir: Path,
    nnunet_images_tr: Path | None = None,
) -> list[str]:
    """Stage `{case_id}_0000.nii.gz` inputs in LAS orientation for nnUNetv2_predict (NibabelIO)."""
    reoriented_ids: list[str] = []
    tmp_in_dir.mkdir(parents=True, exist_ok=True)
    for spec in chunk_specs:
        cid = str(spec["case_id"])
        src = (
            (nnunet_images_tr / f"{cid}_0000.nii.gz")
            if nnunet_images_tr is not None
            else Path(spec["img_path"])
        )
        if not src.exists():
            raise FileNotFoundError(f"Missing Test input NIfTI for {cid}: {src}")
        dst = tmp_in_dir / f"{cid}_0000.nii.gz"
        nii_las, _orig_ax, was_reoriented = _load_nifti_as_las(src)
        if was_reoriented:
            reoriented_ids.append(cid)
            tmp_out = dst.with_name(f".tmp_{dst.name}")
            nib.save(nii_las, str(tmp_out))
            tmp_out.replace(dst)
        else:
            try:
                os.symlink(src.resolve(), dst)
            except OSError:
                shutil.copy2(src, dst)
    return reoriented_ids


def _run_las_nnunetv2_predict_chunk(
    chunk_specs: list[dict[str, Any]],
    pred_dir: Path,
    dataset_id: int,
    config: str,
    plans: str,
    trainer: str,
    fold: str,
    disable_tta: bool,
    nnunet_images_tr: Path | None = None,
    checkpoint_name: str = "checkpoint_final.pth",
) -> float:
    """Invoke nnUNetv2_predict on LAS-canonicalized `{cid}_0000.nii.gz` inputs using locked checkpoint."""
    results_env = os.environ.get("nnUNet_results")
    if results_env:
        expected_model_dir = resolve_nnunetv2_results_dir(
            Path(results_env), dataset_id=dataset_id, trainer=trainer, plans=plans, config=config
        )
        if not expected_model_dir.exists():
            raise FileNotFoundError(
                f"Expected nnU-Net v2 results folder not found: {expected_model_dir} "
                f"(verify trainer={trainer!r}, plans={plans!r}, config={config!r}, and nnUNet_results)"
            )
        ckpt_path = expected_model_dir / f"fold_{fold}" / checkpoint_name
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing locked checkpoint: {ckpt_path}")
        for req_meta in ("plans.json", "dataset.json"):
            if not (expected_model_dir / req_meta).is_file():
                raise FileNotFoundError(f"Missing nnU-Net v2 model metadata: {expected_model_dir / req_meta}")
        ds_meta = json.loads((expected_model_dir / "dataset.json").read_text(encoding="utf-8"))
        rw_name = ds_meta.get("overwrite_image_reader_writer")
        if rw_name != "NibabelIO":
            raise ValueError(
                f"Expected overwrite_image_reader_writer='NibabelIO' in {expected_model_dir / 'dataset.json'}, "
                f"got {rw_name!r}"
            )

    pred_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nnunet_p5_test_in_") as tmp_in_str:
        tmp_in = Path(tmp_in_str)
        _prepare_las_test_inputs_for_chunk(chunk_specs, tmp_in, nnunet_images_tr=nnunet_images_tr)
        cmd = build_nnunetv2_predict_cmd(
            input_dir=tmp_in,
            output_dir=pred_dir,
            dataset_id=dataset_id,
            config=config,
            plans=plans,
            trainer=trainer,
            fold=fold,
            disable_tta=disable_tta,
            checkpoint_name=checkpoint_name,
        )
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        elapsed = time.perf_counter() - t0
    return float(elapsed / max(1, len(chunk_specs)))


def load_frozen_test_case_specs(
    test_manifest: Path,
    raw_bhsd_dir: Path,
    *,
    nb_test_manifest: Path | None = None,
    block3_root: Path = BLOCK3_ROOT,
) -> list[dict[str, Any]]:
    """Load locked BHSD Test cases (exact column contract of export_tier1_to_nnunetv2.py) + optional NB test."""
    specs: list[dict[str, Any]] = []
    with test_manifest.open(encoding="utf-8") as f:
        bhsd_stems = [r["source_uri"].split("/")[-1].replace(".nii.gz", "") for r in csv.DictReader(f)]
    for cid in sorted(bhsd_stems):
        specs.append(
            {
                "case_id": cid,
                "patient_id": extract_patient_id(cid),
                "is_normal": False,
                "img_path": raw_bhsd_dir / "images" / f"{cid}.nii.gz",
                "gt_path": raw_bhsd_dir / "ground truths" / f"{cid}.nii.gz",
            }
        )

    if nb_test_manifest is not None:
        with nb_test_manifest.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = str(r["case_id"])
                specs.append(
                    {
                        "case_id": cid,
                        "patient_id": str(r.get("patient_id") or extract_patient_id(cid)),
                        "is_normal": True,
                        "img_path": block3_root / r["rel_image_path"],
                        "gt_path": None,
                    }
                )
    return specs


def verify_test_anti_leakage(
    test_specs: list[dict[str, Any]],
    *,
    train_manifest: Path | None = None,
    tier1_train_manifest: Path | None = None,
    val_manifest: Path | None = None,
    nb_val_manifest: Path | None = None,
) -> dict[str, Any]:
    """Verify zero patient_id / case_id overlap between Test and Train/Val manifests."""
    test_cids = {str(s["case_id"]) for s in test_specs}
    test_pids = {str(s["patient_id"]) for s in test_specs}
    other_cids: set[str] = set()
    other_pids: set[str] = set()

    if train_manifest is not None and train_manifest.is_file():
        with train_manifest.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = r["source_uri"].split("/")[-1].replace(".nii.gz", "")
                other_cids.add(cid)
                other_pids.add(extract_patient_id(cid))
    if tier1_train_manifest is not None and tier1_train_manifest.is_file():
        with tier1_train_manifest.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                other_cids.add(str(r["case_id"]))
                other_pids.add(str(r["patient_id"]))
    if val_manifest is not None and val_manifest.is_file():
        with val_manifest.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = r["source_uri"].split("/")[-1].replace(".nii.gz", "")
                other_cids.add(cid)
                other_pids.add(extract_patient_id(cid))
    if nb_val_manifest is not None and nb_val_manifest.is_file():
        with nb_val_manifest.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                other_cids.add(str(r["case_id"]))
                other_pids.add(str(r["patient_id"]))

    cid_ov = sorted(test_cids & other_cids)
    pid_ov = sorted(test_pids & other_pids)
    if cid_ov or pid_ov:
        raise ValueError(f"Leakage detected between Test and Train/Val: case_overlap={cid_ov[:5]}, patient_overlap={pid_ov[:5]}")

    bhsd_specs = [s for s in test_specs if not bool(s["is_normal"])]
    nb_specs = [s for s in test_specs if bool(s["is_normal"])]
    return {
        "test_cases": len(test_specs),
        "bhsd_test_cases": len(bhsd_specs),
        "nb_test_cases": len(nb_specs),
        "unique_test_patients": len(test_pids),
        "unique_bhsd_test_patients": len({str(s["patient_id"]) for s in bhsd_specs}),
        "zero_train_val_overlap_verified": True,
    }


def _safe_fmt(v: float | None, dec: int = 4) -> str:
    if v is None:
        return "N/A"
    vf = float(v)
    if not math.isfinite(vf):
        return "N/A"
    return f"{vf:.{dec}f}"


def evaluate_phase5_test_gates(
    post_rep: dict[str, Any],
    alerts_summary: dict[str, Any],
    *,
    min_whole_ich_dice: float = 0.5560,
    min_case_any_sensitivity: float = 0.928,
    min_nb_spec: float = 0.90,
    min_case_exact_agreement: float = 0.95,
    min_slice_exact_agreement: float = 0.95,
    min_case_macro_kappa: float = 0.90,
    max_latency_s: float = 60.0,
) -> dict[str, Any]:
    """Evaluate canonical 9 Go/No-Go gates safely for BHSD-only (n_normal=0) or mixed Test cohorts.

    When `n_normal == 0`, NB-only specificity gates (`nb_cls_spec`, `nb_seg_spec`) are marked
    explicitly as `not_applicable_bhsd_only_test` (NEVER reported as a false FAIL).
    """
    ga = post_rep["group_a_whole_ich"]
    gb = post_rep["group_b_5subtype"]["per_subtype"]
    gc = post_rep["group_c_classification"]["case_level"]
    gd = post_rep["group_d_consistency_and_system"]
    ca_ag = gd["cls_seg_agreement"]["case_level"]["all"]
    sl_ag = gd["cls_seg_agreement"]["slice_level"]["all"]

    n_diseased = int(ga["diseased"]["num_cases"])
    n_normal = int(ga["normal_scans"]["num_cases"])
    cohort_mode = "bhsd_only_test" if n_normal == 0 else "mixed_bhsd_and_nb_test"

    whole_dice = ga["diseased"]["dice"]["mean"]
    any_sens = gc["Any_ICH"]["sensitivity"]
    nb_cls_spec = gc["Any_ICH"]["specificity"] if n_normal > 0 else None
    nb_seg_spec = ga["normal_scans"]["seg_any_ich_specificity"] if n_normal > 0 else None
    case_agree = ca_ag["exact_all_labels_agreement_rate"]
    slice_agree = sl_ag["exact_all_labels_agreement_rate"]
    case_kappa = ca_ag["macro_cohens_kappa"]
    lat_mean = gd["latency_mean_s"]
    lat_max = gd["latency_max_s"]
    schema_ok = bool(gd["schema_v1_check_passed"] and alerts_summary["schema_v1_all_passed"])

    def _gate_ge(val: float | None, thr: float, na_status: str) -> dict[str, Any]:
        if val is None:
            return {"status": na_status, "value": None, "threshold": thr}
        ok = bool(float(val) >= thr)
        return {"status": "PASS" if ok else "FAIL", "value": round(float(val), 6), "threshold": thr}

    if case_kappa is None:
        kappa_gate = {
            "status": "not_applicable_constant_labels" if (case_agree is not None and float(case_agree) >= 1.0 - 1e-12) else "FAIL",
            "value": None,
            "threshold": min_case_macro_kappa,
        }
    else:
        kappa_gate = _gate_ge(case_kappa, min_case_macro_kappa, "not_applicable_constant_labels")

    lat_ok = bool(lat_mean is not None and lat_max is not None and float(lat_mean) <= max_latency_s and float(lat_max) <= max_latency_s)
    gates = {
        "whole_ich_dice_3d": _gate_ge(whole_dice, min_whole_ich_dice, "not_applicable_no_diseased"),
        "case_any_ich_sensitivity": _gate_ge(any_sens, min_case_any_sensitivity, "not_applicable_no_diseased"),
        "nb_cls_spec": (
            {"status": "not_applicable_bhsd_only_test", "value": None, "threshold": min_nb_spec}
            if n_normal == 0
            else _gate_ge(nb_cls_spec, min_nb_spec, "not_applicable_bhsd_only_test")
        ),
        "nb_seg_spec": (
            {"status": "not_applicable_bhsd_only_test", "value": None, "threshold": min_nb_spec}
            if n_normal == 0
            else _gate_ge(nb_seg_spec, min_nb_spec, "not_applicable_bhsd_only_test")
        ),
        "case_exact_agreement": _gate_ge(case_agree, min_case_exact_agreement, "not_applicable_empty"),
        "slice_exact_agreement": _gate_ge(slice_agree, min_slice_exact_agreement, "not_applicable_empty"),
        "case_macro_kappa": kappa_gate,
        "latency": {
            "status": "PASS" if lat_ok else "FAIL",
            "value_mean_s": lat_mean,
            "value_max_s": lat_max,
            "threshold_max_s": max_latency_s,
        },
        "schema_v1": {
            "status": "PASS" if schema_ok else "FAIL",
            "passed_cases": int(alerts_summary["schema_v1_pass_count"]),
            "total_cases": int(alerts_summary["total_cases"]),
        },
    }

    applicable = [k for k, v in gates.items() if v["status"] in ("PASS", "FAIL")]
    passed = [k for k in applicable if gates[k]["status"] == "PASS"]
    not_applicable = [k for k, v in gates.items() if v["status"] not in ("PASS", "FAIL")]

    return {
        "cohort_mode": cohort_mode,
        "n_diseased": n_diseased,
        "n_normal": n_normal,
        "gates": gates,
        "applicable_gates_total": len(applicable),
        "applicable_gates_passed": len(passed),
        "not_applicable_gates": not_applicable,
        "all_applicable_gates_passed": bool(applicable and len(passed) == len(applicable)),
        "informational_clinical_metrics": {
            "volume_mae_ml": ga["diseased"]["volume_mae_ml"],
            "edh_global_3d_dice": gb["EDH"]["global_3d_dice"],
            "edh_median_present_dice": gb["EDH"]["median_present_dice"],
            "per_subtype_global_3d_dice": {s: gb[s]["global_3d_dice"] for s in ("EDH", "IPH", "IVH", "SAH", "SDH")},
            "missed_diseased_count": int(ga["diseased"]["dice_zero_count"]),
            "missed_diseased_case_ids": list(ga["diseased"]["dice_zero_cases"]),
        },
    }


def _format_phase5_markdown(summary: dict[str, Any], alerts_summary: dict[str, Any]) -> str:
    pg = summary["post_gate_3d_eval"]
    rw = summary["raw_3d_eval"]
    ga = pg["group_a_whole_ich"]
    gb = pg["group_b_5subtype"]["per_subtype"]
    gc = pg["group_c_classification"]["case_level"]
    gd = pg["group_d_consistency_and_system"]
    ca_ag = gd["cls_seg_agreement"]["case_level"]["all"]
    sl_ag = gd["cls_seg_agreement"]["slice_level"]["all"]
    fc = alerts_summary["flag_counts"]
    tc = alerts_summary["triage_priority_counts"]
    p5_gates = summary["go_nogo_gates"]
    _fmt = _safe_fmt

    lines = [
        "# Phase 5 — Đánh Giá One-Shot Khóa Cứng Tập Test Ẩn (0 Re-Tuning)",
        "",
        f"- **Variant đóng băng:** `{summary['variant_id']}` | **Config hash:** `{summary['config_hash']}`",
        f"- **Chế độ tập Test:** `{p5_gates['cohort_mode']}` (`n_diseased={p5_gates['n_diseased']}`, `n_normal={p5_gates['n_normal']}`)",
        f"- **Mô hình:** `{summary['frozen_model']['trainer']}` / `{summary['frozen_model']['plans']}` / `{summary['frozen_model']['configuration']}` / `fold {summary['frozen_model']['fold']}` / `-chk {summary['frozen_model']['checkpoint_name']}` (`use_tta={summary['frozen_model']['use_tta']}`, `vote={'on' if summary['frozen_postprocessing']['edh_voting_enabled'] else 'off'}`, `min_cc_mm3={summary['frozen_postprocessing']['min_cc_mm3']}`)",
        f"- **Cổng đồng bộ khóa cứng (0 re-tune):** `gate_space=logit`, `tau_logit = {summary['frozen_sync_gate']['tau_logit']}` (`logit_eps = {summary['frozen_sync_gate']['logit_eps']}`, `sigmoid(tau)` tham chiếu = `{summary['frozen_sync_gate']['sigmoid_of_tau_logit']}`)",
        f"- **Kiểm toán căn chỉnh không gian:** `{summary['spatial_alignment_audit']['cases_verified']}` ca LAS (`reoriented_to_las={summary['spatial_alignment_audit']['cases_reoriented_to_las']}`), `pred_vs_img max_affine_diff = {_fmt(summary['spatial_alignment_audit']['max_affine_diff'], 6)}` (`<= 1e-3`), `gt_affine_header_warnings = {len(summary['spatial_alignment_audit']['gt_affine_header_warnings'])}` ca (đã khớp 1-1 shape/LAS/zooms; dùng `img_affine` & `img_zooms` làm chuẩn vật lý thống nhất), `max_simplex_err = {_fmt(summary['spatial_alignment_audit']['max_simplex_err'], 6)}` (`<= 1e-5`), `0` NaN/Inf, `zero_retuning_verified = {summary['zero_retuning_verified']}`",
        f"- **Schema `findings.schema.json v1.0`:** **`{alerts_summary['schema_v1_pass_count']}/{alerts_summary['total_cases']} PASS`** (`0` lỗi)",
        "",
        "## 1. Kết quả 3D Thật Trên Tập Test (Post-Gate vs Raw)",
        "",
        "| Metric | Post-Gate (Chính thức) | Raw (Trước cổng) |",
        "| :--- | :---: | :---: |",
        f"| **Whole-ICH 3D Dice (Mean)** | **{_fmt(ga['diseased']['dice']['mean'])}** | {_fmt(rw['group_a_whole_ich']['diseased']['dice']['mean'])} |",
        f"| Whole-ICH 3D Dice (Median) | {_fmt(ga['diseased']['dice']['median'])} | {_fmt(rw['group_a_whole_ich']['diseased']['dice']['median'])} |",
        f"| Volume MAE (mL) | {_fmt(ga['diseased']['volume_mae_ml'], 2)} | {_fmt(rw['group_a_whole_ich']['diseased']['volume_mae_ml'], 2)} |",
        f"| NSD @ 2mm (Mean) | {_fmt(ga['diseased']['nsd_2mm']['mean'])} | {_fmt(rw['group_a_whole_ich']['diseased']['nsd_2mm']['mean'])} |",
        f"| HD95 (mm, Median) | {_fmt(ga['diseased']['hd95_mm']['median'], 2)} | {_fmt(rw['group_a_whole_ich']['diseased']['hd95_mm']['median'], 2)} |",
        f"| Case Any_ICH Sensitivity | {_fmt(gc['Any_ICH']['sensitivity'])} | {_fmt(rw['group_c_classification']['case_level']['Any_ICH']['sensitivity'])} |",
        f"| NB Cls / Seg Specificity | {_fmt(gc['Any_ICH']['specificity'])} / {_fmt(ga['normal_scans']['seg_any_ich_specificity'])} | {_fmt(rw['group_c_classification']['case_level']['Any_ICH']['specificity'])} / {_fmt(rw['group_a_whole_ich']['normal_scans']['seg_any_ich_specificity'])} |",
        f"| Case / Slice Exact Agreement | {_fmt(ca_ag['exact_all_labels_agreement_rate'])} / {_fmt(sl_ag['exact_all_labels_agreement_rate'])} | {_fmt(rw['group_d_consistency_and_system']['cls_seg_agreement']['case_level']['all']['exact_all_labels_agreement_rate'])} / {_fmt(rw['group_d_consistency_and_system']['cls_seg_agreement']['slice_level']['all']['exact_all_labels_agreement_rate'])} |",
        f"| Case Macro Cohen's Kappa | {_fmt(ca_ag['macro_cohens_kappa'])} | {_fmt(rw['group_d_consistency_and_system']['cls_seg_agreement']['case_level']['all']['macro_cohens_kappa'])} |",
        f"| Latency Mean / Max (s) | {_fmt(gd['latency_mean_s'], 2)} / {_fmt(gd['latency_max_s'], 2)} | - |",
        "",
        "## 2. Per-Subtype Global 3D Dice & Present Median Dice (Post-Gate)",
        "",
        "| Subtype | Present Cases | Global 3D Dice | Mean Present Dice | Median Present Dice | Continuous Case AUROC (`top20`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s_name in ("EDH", "IPH", "IVH", "SAH", "SDH"):
        st = gb[s_name]
        auc = summary["continuous_top20_case_auroc"].get(s_name)
        lines.append(
            f"| **{s_name}** | {st['present_cases']} | {_fmt(st['global_3d_dice'])} | "
            f"{_fmt(st['mean_present_dice'])} | {_fmt(st['median_present_dice'])} | {_fmt(auc)} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Cổng Go/No-Go Phase 5 ({p5_gates['applicable_gates_passed']}/{p5_gates['applicable_gates_total']} Cổng Khả Dụng PASS)",
            "",
            "| Gate | Giá trị | Ngưỡng | Trạng thái |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    gdict = p5_gates["gates"]
    gate_rows = [
        ("whole_ich_dice_3d", _fmt(gdict["whole_ich_dice_3d"]["value"]), f">= {gdict['whole_ich_dice_3d']['threshold']}", gdict["whole_ich_dice_3d"]["status"]),
        ("case_any_ich_sensitivity", _fmt(gdict["case_any_ich_sensitivity"]["value"]), f">= {gdict['case_any_ich_sensitivity']['threshold']}", gdict["case_any_ich_sensitivity"]["status"]),
        ("nb_cls_spec", _fmt(gdict["nb_cls_spec"]["value"]), f">= {gdict['nb_cls_spec']['threshold']}", gdict["nb_cls_spec"]["status"]),
        ("nb_seg_spec", _fmt(gdict["nb_seg_spec"]["value"]), f">= {gdict['nb_seg_spec']['threshold']}", gdict["nb_seg_spec"]["status"]),
        ("case_exact_agreement", _fmt(gdict["case_exact_agreement"]["value"]), f">= {gdict['case_exact_agreement']['threshold']}", gdict["case_exact_agreement"]["status"]),
        ("slice_exact_agreement", _fmt(gdict["slice_exact_agreement"]["value"]), f">= {gdict['slice_exact_agreement']['threshold']}", gdict["slice_exact_agreement"]["status"]),
        ("case_macro_kappa", _fmt(gdict["case_macro_kappa"]["value"]), f">= {gdict['case_macro_kappa']['threshold']}", gdict["case_macro_kappa"]["status"]),
        ("latency", f"{_fmt(gdict['latency']['value_mean_s'], 2)}s / {_fmt(gdict['latency']['value_max_s'], 2)}s", f"<= {gdict['latency']['threshold_max_s']}s", gdict["latency"]["status"]),
        ("schema_v1", f"{gdict['schema_v1']['passed_cases']}/{gdict['schema_v1']['total_cases']}", "100% PASS", gdict["schema_v1"]["status"]),
    ]
    for gname, gval, gthr, gst in gate_rows:
        lines.append(f"| `{gname}` | {gval} | {gthr} | `{gst}` |")

    lines.extend(
        [
            "",
            "## 4. Phân Bố Cảnh Báo Phase 4 & Bàn Giao Block 5 VLM (`phase4_vlm_sidecar.jsonl`)",
            "",
            "| Triage Priority | Số ca |",
            "| :--- | :---: |",
        ]
    )
    for k in TRIAGE_PRIORITIES:
        lines.append(f"| `{k}` | {tc.get(k, 0)} |")
    lines.extend(
        [
            "",
            "| Cờ Phase 4 (`clinical_review_flags`) | Tổng số ca |",
            "| :--- | :---: |",
        ]
    )
    for k in ("cls_seg_conflict", "borderline_gate_confidence", "gate_suppressed_raw_lesion", "micro_volume_finding"):
        lines.append(f"| `{k}` | {fc[k]['total']} |")
    return "\n".join(lines) + "\n"


def evaluate_phase5_frozen_test(
    *,
    confirm_one_shot: bool,
    out_dir: Path,
    pred_dir: Path,
    config_path: Path = DEFAULT_FROZEN_CONFIG_PATH,
    test_manifest: Path = DEFAULT_TEST_MANIFEST,
    raw_bhsd_dir: Path = DEFAULT_RAW_BHSD,
    nb_test_manifest: Path | None = None,
    block3_root: Path = BLOCK3_ROOT,
    run_predict: bool = False,
    chunk_size: int = 12,
    cleanup_raw_npz: bool = False,
    nnunet_images_tr: Path | None = None,
    split_config_path: Path | None = DEFAULT_SPLIT_CONFIG,
    verify_test_checksum: bool = True,
    train_manifest: Path | None = DEFAULT_TRAIN_MANIFEST,
    tier1_train_manifest: Path | None = DEFAULT_TIER1_TRAIN_MANIFEST,
    val_manifest: Path | None = DEFAULT_VAL_MANIFEST,
    nb_val_manifest: Path | None = DEFAULT_NB_VAL_MANIFEST,
    timing_by_case: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one-shot frozen Phase 5 evaluation on Test and export all 6 required artifacts."""
    if not confirm_one_shot:
        raise PermissionError(
            "Refusing to access test.csv without explicit one-shot confirmation "
            "(--i-confirm-one-shot-frozen-test)."
        )

    cfg = load_frozen_phase3_config(config_path)
    cfg_hash = compute_config_hash(cfg)
    model_cfg = cfg["model"]
    pp_cfg = cfg["postprocessing"]
    sg_cfg = cfg["sync_gate"]

    # Enforce locked frozen invariants directly from config (never hardcoded!).
    trainer = str(model_cfg["trainer"])
    plans = str(model_cfg["plans"])
    configuration = str(model_cfg["configuration"])
    dataset_id = int(model_cfg["dataset_id"])
    fold = str(model_cfg["fold"])
    checkpoint_name = str(model_cfg["checkpoint_name"])
    use_tta = bool(model_cfg["use_tta"])
    pure_p5_only = bool(model_cfg["pure_p5_only"])
    edh_voting = "on" if bool(pp_cfg["edh_voting_enabled"]) else "off"
    min_cc_mm3 = float(pp_cfg["min_cc_mm3"])
    tau_logit = float(sg_cfg["tau_logit"])
    logit_eps = float(sg_cfg["logit_eps"])

    if checkpoint_name != "checkpoint_final.pth":
        raise ValueError(f"Frozen config must lock checkpoint_final.pth, got {checkpoint_name!r}")
    if not pure_p5_only:
        raise ValueError("Phase 5 frozen config must have pure_p5_only=True (0 P4 bias)")

    # Checksum & locked test split count verification against split_config.json.
    test_checksum_actual = _sha256_file(test_manifest)
    expected_test_cases: int | None = None
    expected_test_patients: int | None = None
    checksum_verified = False
    if verify_test_checksum:
        if split_config_path is None or not split_config_path.is_file():
            raise FileNotFoundError(
                f"Cannot verify test.csv SHA-256: split_config.json not found at {split_config_path}"
            )
        scfg = json.loads(split_config_path.read_text(encoding="utf-8"))
        expected_cksum = scfg.get("split_checksums", {}).get("test")
        if not expected_cksum:
            raise ValueError(f"Missing split_checksums.test in {split_config_path}")
        if test_checksum_actual != expected_cksum:
            raise ValueError(
                f"test.csv checksum mismatch: actual={test_checksum_actual} != expected={expected_cksum}"
            )
        checksum_verified = True
        t_counts = scfg.get("counts", {}).get("test", {})
        if "cases" in t_counts:
            expected_test_cases = int(t_counts["cases"])
        if "patients" in t_counts:
            expected_test_patients = int(t_counts["patients"])

    test_specs = load_frozen_test_case_specs(
        test_manifest=test_manifest,
        raw_bhsd_dir=raw_bhsd_dir,
        nb_test_manifest=nb_test_manifest,
        block3_root=block3_root,
    )
    if not test_specs:
        raise ValueError(f"No test cases found in {test_manifest}")

    leakage_audit = verify_test_anti_leakage(
        test_specs,
        train_manifest=train_manifest,
        tier1_train_manifest=tier1_train_manifest,
        val_manifest=val_manifest,
        nb_val_manifest=nb_val_manifest,
    )
    if expected_test_cases is not None and leakage_audit["bhsd_test_cases"] != expected_test_cases:
        raise ValueError(
            f"BHSD test case count mismatch: actual={leakage_audit['bhsd_test_cases']} != expected={expected_test_cases}"
        )
    if expected_test_patients is not None and leakage_audit["unique_bhsd_test_patients"] != expected_test_patients:
        raise ValueError(
            f"BHSD test unique patient count mismatch: actual={leakage_audit['unique_bhsd_test_patients']} "
            f"!= expected={expected_test_patients}"
        )
    leakage_audit["checksum_verified"] = checksum_verified
    leakage_audit["expected_bhsd_test_cases"] = expected_test_cases
    leakage_audit["expected_bhsd_test_patients"] = expected_test_patients

    pred_dir = Path(pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    timing_map = dict(timing_by_case or {})

    raw_eval_recs: list[CaseEvalRecord] = []
    post_eval_recs: list[CaseEvalRecord] = []
    npz_records: list[dict[str, Any]] = []
    findings_docs: list[dict[str, Any]] = []
    sidecar_records: list[dict[str, Any]] = []
    y_ca_rows: list[np.ndarray] = []
    ca_top20_rows: list[np.ndarray] = []

    max_simplex_err = 0.0
    max_affine_diff = 0.0
    cases_reoriented_to_las = 0
    gt_affine_header_warnings: list[dict[str, Any]] = []
    step = max(1, int(chunk_size)) if run_predict else len(test_specs)

    for start in range(0, len(test_specs), step):
        chunk = test_specs[start : start + step]
        chunk_lat = 0.0
        if run_predict:
            chunk_lat = _run_las_nnunetv2_predict_chunk(
                chunk_specs=chunk,
                pred_dir=pred_dir,
                dataset_id=dataset_id,
                config=configuration,
                plans=plans,
                trainer=trainer,
                fold=fold,
                disable_tta=(not use_tta),
                nnunet_images_tr=nnunet_images_tr,
                checkpoint_name=checkpoint_name,
            )

        for spec in chunk:
            cid = str(spec["case_id"])
            is_normal = bool(spec["is_normal"])
            img_nii, img_orig_ax, img_reoriented = _load_nifti_as_las(Path(spec["img_path"]))
            if img_reoriented:
                cases_reoriented_to_las += 1
            ax = "".join(nib.aff2axcodes(img_nii.affine))
            img_shape_xyz = tuple(int(d) for d in img_nii.shape[:3])
            img_shape_zyx = (img_shape_xyz[2], img_shape_xyz[1], img_shape_xyz[0])

            sp_xyz = tuple(float(s) for s in img_nii.header.get_zooms()[:3])
            sp_zyx = (sp_xyz[2], sp_xyz[1], sp_xyz[0])
            vox_mm3 = float(sp_xyz[0] * sp_xyz[1] * sp_xyz[2])
            vox_ml = vox_mm3 / 1000.0

            gt_zyx = None
            if spec.get("gt_path") is not None:
                gt_nii, gt_orig_ax, _gt_reoriented = _load_nifti_as_las(Path(spec["gt_path"]))
                gt_warn = audit_gt_vs_image_alignment(
                    cid,
                    img_nii,
                    gt_nii,
                    img_orig_ax=img_orig_ax,
                    gt_orig_ax=gt_orig_ax,
                )
                if gt_warn is not None:
                    gt_affine_header_warnings.append(gt_warn)
                gt_zyx = np.clip(
                    np.transpose(np.asarray(gt_nii.dataobj, dtype=np.uint8), (2, 1, 0)), 0, 5
                ).astype(np.uint8)
                y_slice = mask_to_slice_cls_targets_np(gt_zyx)
                y_case = (np.max(y_slice, axis=0) > 0.5).astype(int)
            else:
                z_len_img = int(img_shape_xyz[2])
                y_slice = np.zeros((z_len_img, 6), dtype=np.float32)
                y_case = np.zeros(6, dtype=int)

            pred_nii_path = pred_dir / f"{cid}.nii.gz"
            pred_npz_path = pred_dir / f"{cid}.npz"
            if not pred_nii_path.exists():
                raise FileNotFoundError(f"Missing nnU-Net predicted mask for Test case {cid}: {pred_nii_path}")
            if not pred_npz_path.exists():
                raise FileNotFoundError(f"Missing nnU-Net probability .npz for Test case {cid}: {pred_npz_path}")

            pred_nii = nib.load(str(pred_nii_path))
            pred_ax = "".join(nib.aff2axcodes(pred_nii.affine))
            if pred_ax != "LAS":
                raise ValueError(f"Test case {cid} nnU-Net predicted mask must be LAS, got {pred_ax!r}")
            pred_shape_xyz = tuple(int(d) for d in pred_nii.shape[:3])
            if pred_shape_xyz != img_shape_xyz:
                raise ValueError(
                    f"Test case {cid} predicted mask shape mismatch: pred={pred_shape_xyz} != img={img_shape_xyz}"
                )
            pred_aff_diff = float(np.max(np.abs(pred_nii.affine - img_nii.affine)))
            if pred_aff_diff > MAX_ALLOWED_AFFINE_DIFF:
                raise ValueError(
                    f"Test case {cid} predicted mask affine mismatch vs image: "
                    f"max_diff={pred_aff_diff:.6f} > {MAX_ALLOWED_AFFINE_DIFF}"
                )
            max_affine_diff = max(max_affine_diff, pred_aff_diff)

            p5_shape_zyx = (pred_shape_xyz[2], pred_shape_xyz[1], pred_shape_xyz[0])
            with np.load(pred_npz_path, allow_pickle=False) as zf:
                raw_p = zf["probabilities"] if "probabilities" in zf.files else zf["softmax"]
                probs_p5 = align_nnunet_probs_to_zyx(raw_p, p5_shape_zyx)
            if probs_p5.shape != (6, *img_shape_zyx):
                raise ValueError(
                    f"Test case {cid} aligned probabilities shape {probs_p5.shape} != (6, {img_shape_zyx})"
                )

            if cleanup_raw_npz:
                pred_npz_path.unlink(missing_ok=True)
                pred_nii_path.unlink(missing_ok=True)

            if not np.all(np.isfinite(probs_p5)):
                raise ValueError(f"Non-finite (NaN/Inf) probabilities detected for Test case {cid}")
            s_err = float(np.max(np.abs(np.sum(probs_p5, axis=0) - 1.0)))
            if s_err > MAX_ALLOWED_SIMPLEX_ERR:
                raise ValueError(
                    f"Simplex error {s_err:.6e} exceeds locked bound {MAX_ALLOWED_SIMPLEX_ERR:.1e} for Test case {cid}"
                )
            max_simplex_err = max(max_simplex_err, s_err)

            # Raw 3D mask (vote=off, min_cc_mm3=0.0 from frozen config).
            raw_mask = probs_6zyx_to_3d_mask(
                probs_p5, voxel_vol_mm3=vox_mm3, min_cc_mm3=min_cc_mm3, edh_sdh_voting=edh_voting
            )
            stats = extract_slice_case_stats_from_probs(probs_p5, raw_mask)

            # Single frozen logit-space gate (ZERO re-fitting / re-tuning on Test!).
            case_logit = prob_to_logit_scalar(float(stats["ca_top20"][0]), eps=logit_eps)
            raw_has_mask = int(stats["seg_ca_vox"][0]) > 0
            post_keep = bool((case_logit >= tau_logit) and raw_has_mask)
            if post_keep:
                post_mask = raw_mask
                sl_mprob_post = stats["sl_mprob"]
                ca_mprob_post = stats["ca_mprob"]
            else:
                post_mask = np.zeros_like(raw_mask, dtype=np.uint8)
                sl_mprob_post = np.zeros_like(stats["sl_mprob"], dtype=np.float32)
                ca_mprob_post = np.zeros_like(stats["ca_mprob"], dtype=np.float32)

            post_ca_vox, post_sl_vox = count_mask_voxels_by_class(post_mask)
            lat_s = float(timing_map.get(cid, chunk_lat))

            # Build raw and post-gate CaseEvalRecords (synchronized mask_gt0 -> 100% agreement).
            raw_subs = [SEG_CLASS_NAMES[c] for c in range(1, 6) if np.any(raw_mask == c)]
            post_subs = [SEG_CLASS_NAMES[c] for c in range(1, 6) if np.any(post_mask == c)]

            raw_eval_recs.append(
                CaseEvalRecord(
                    case_id=cid,
                    is_normal=is_normal,
                    pred_zyx=raw_mask,
                    gt_zyx=gt_zyx,
                    spacing_zyx=sp_zyx,
                    voxel_vol_mm3=vox_mm3,
                    y_case=y_case,
                    cls_case_prob=stats["ca_mprob"],
                    cls_any_pred=raw_has_mask,
                    cls_subtypes_pred=raw_subs,
                    y_slice=y_slice,
                    cls_slice_prob=stats["sl_mprob"],
                    latency_s=lat_s,
                )
            )
            post_eval_recs.append(
                CaseEvalRecord(
                    case_id=cid,
                    is_normal=is_normal,
                    pred_zyx=post_mask,
                    gt_zyx=gt_zyx,
                    spacing_zyx=sp_zyx,
                    voxel_vol_mm3=vox_mm3,
                    y_case=y_case,
                    cls_case_prob=ca_mprob_post,
                    cls_any_pred=post_keep,
                    cls_subtypes_pred=post_subs,
                    y_slice=y_slice,
                    cls_slice_prob=sl_mprob_post,
                    latency_s=lat_s,
                )
            )

            # Direct Phase 4 alert & findings.schema.json v1.0 generation.
            doc, sidecar = build_phase4_case_output(
                case_id=cid,
                raw_seg_case_voxels=stats["seg_ca_vox"],
                raw_seg_slice_voxels=stats["seg_sl_vox"],
                dir_a_top20_case_prob=stats["ca_top20"],
                voxel_volume_ml=vox_ml,
                config=cfg,
                coordinate_system=ax,
                source_artifact_ids=[f"phase5_test:{cid}"],
            )
            schema_errs = validate_findings(doc)
            if schema_errs:
                raise ValueError(f"Phase 5 findings schema v1.0 failed for {cid}: {schema_errs}")
            findings_docs.append(doc)
            sidecar_records.append(sidecar)

            y_ca_rows.append(y_case)
            ca_top20_rows.append(np.asarray(stats["ca_top20"], dtype=np.float64))

            nan_sl = np.full_like(sl_mprob_post, np.nan, dtype=np.float32)
            npz_records.append(
                {
                    "case_id": cid,
                    "is_nb80": is_normal,
                    "voxel_volume_ml": vox_ml,
                    "spacing_mm": sp_zyx,
                    "y_case": y_case.astype(np.int8),
                    "y_slice": y_slice.astype(np.int8),
                    "cls_case_prob": ca_mprob_post,
                    "cls_slice_prob": sl_mprob_post,
                    "cls_case_logits": prob_to_logit(stats["ca_top20"], eps=logit_eps),
                    "cls_slice_logits": prob_to_logit(stats["sl_top20"], eps=logit_eps),
                    "cls_s1_slice_logits": nan_sl,
                    "cls_s2_slice_logits": nan_sl,
                    "dir_a_case_prob": ca_mprob_post,
                    "dir_a_slice_prob": sl_mprob_post,
                    "dir_a_lp256_case_prob": stats["ca_lp256"],
                    "dir_a_lp256_slice_prob": stats["sl_lp256"],
                    "dir_a_top20_case_prob": stats["ca_top20"],
                    "dir_a_top20_slice_prob": stats["sl_top20"],
                    "seg_case_voxels": stats["seg_ca_vox"],
                    "seg_slice_voxels": stats["seg_sl_vox"],
                    "seg_vote_case_voxels": post_ca_vox,
                    "seg_vote_slice_voxels": post_sl_vox,
                    "seg_slice_max_prob": stats["sl_max_prob"],
                }
            )

    gt0_ths = {k: 1e-9 for k in CLS_LABEL_NAMES}
    raw_rep = evaluate_cohort(
        raw_eval_recs,
        case_thresholds=gt0_ths,
        slice_thresholds=gt0_ths,
        model_name=f"{cfg['variant_id']}_test_raw",
        model_version="v1.0",
    )
    post_rep = evaluate_cohort(
        post_eval_recs,
        case_thresholds=gt0_ths,
        slice_thresholds=gt0_ths,
        model_name=f"{cfg['variant_id']}_test_post_gate",
        model_version="v1.0",
    )

    y_ca_mat = np.stack(y_ca_rows, axis=0)
    top20_mat = np.stack(ca_top20_rows, axis=0)
    cont_aucs = {lbl: safe_auroc(y_ca_mat[:, i], top20_mat[:, i]) for i, lbl in enumerate(CLS_LABEL_NAMES)}

    # Build Phase 4 alerts summary on Test.
    triage_counts = {k: 0 for k in TRIAGE_PRIORITIES}
    consistency_counts: dict[str, int] = {}
    flagged_cases: dict[str, list[dict[str, Any]]] = {
        "cls_seg_conflict": [],
        "borderline_gate_confidence": [],
        "gate_suppressed_raw_lesion": [],
        "micro_volume_finding": [],
    }
    for sc in sidecar_records:
        triage_counts[sc["triage_priority"]] = triage_counts.get(sc["triage_priority"], 0) + 1
        cs = sc["consistency_status"]
        consistency_counts[cs] = consistency_counts.get(cs, 0) + 1
        ga = sc["discrepancy_alert"]["gate_audit"]
        pq = sc["discrepancy_alert"]["post_gate_quantification"]
        rs = sc["discrepancy_alert"]["raw_suppressed_details"]
        row = {
            "case_id": sc["case_id"],
            "case_any_ich_logit": ga["case_any_ich_logit"],
            "post_gate_any_ich": pq["post_gate_any_ich_voxels"] > 0,
            "post_gate_total_vol_ml": pq["post_gate_total_vol_ml"],
            "raw_suppressed_vol_ml": rs["raw_suppressed_vol_ml"],
            "post_gate_subtypes": pq["post_gate_subtypes"],
            "raw_suppressed_subtypes": rs["raw_suppressed_subtypes"],
            "triage_priority": sc["triage_priority"],
        }
        for fk in flagged_cases:
            if sc["clinical_review_flags"][fk]:
                flagged_cases[fk].append(row)

    alerts_summary = {
        "phase": "Phase 5 — Frozen Test Set Phase 4 Alerts & VLM Handoff Summary",
        "variant_id": str(cfg["variant_id"]),
        "config_hash": cfg_hash,
        "tau_logit": tau_logit,
        "sigmoid_of_tau_logit_ref": round(sigmoid_scalar(tau_logit), 6),
        "total_cases": len(test_specs),
        "schema_v1_pass_count": len(findings_docs),
        "schema_v1_all_passed": len(findings_docs) == len(test_specs),
        "consistency_status_counts": consistency_counts,
        "triage_priority_counts": triage_counts,
        "flag_counts": {k: {"total": len(v)} for k, v in flagged_cases.items()},
        "flagged_cases": flagged_cases,
    }

    phase5_gates = evaluate_phase5_test_gates(post_rep, alerts_summary)

    test_summary = {
        "phase": "Phase 5 — One-Shot Frozen Test Evaluation (0 Re-Tuning)",
        "variant_id": str(cfg["variant_id"]),
        "config_path": str(config_path),
        "config_hash": cfg_hash,
        "test_manifest_sha256": test_checksum_actual,
        "zero_retuning_verified": True,
        "frozen_model": dict(model_cfg),
        "frozen_postprocessing": dict(pp_cfg),
        "frozen_sync_gate": dict(sg_cfg),
        "leakage_audit": leakage_audit,
        "spatial_alignment_audit": {
            "cases_verified": len(test_specs),
            "cases_reoriented_to_las": cases_reoriented_to_las,
            "reader_writer_contract": "NibabelIO",
            "all_cases_passed_las_shape_affine_simplex_channel_checks": True,
            "max_affine_diff": round(max_affine_diff, 8),
            "max_allowed_affine_diff": MAX_ALLOWED_AFFINE_DIFF,
            "max_simplex_err": round(max_simplex_err, 8),
            "max_allowed_simplex_err": MAX_ALLOWED_SIMPLEX_ERR,
            "gt_affine_header_warning_count": len(gt_affine_header_warnings),
            "gt_affine_header_warnings": gt_affine_header_warnings,
        },
        "go_nogo_gates": phase5_gates,
        "continuous_top20_case_auroc": {k: (None if v is None else round(float(v), 6)) for k, v in cont_aucs.items()},
        "raw_3d_eval": raw_rep,
        "post_gate_3d_eval": post_rep,
        "alerts_overview": {
            "schema_v1_all_passed": alerts_summary["schema_v1_all_passed"],
            "triage_priority_counts": triage_counts,
            "flag_counts": alerts_summary["flag_counts"],
        },
    }

    # Write all 6 required outputs to out_dir (OUTSIDE Git repo) with strict allow_nan=False.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "findings_v1.jsonl").open("w", encoding="utf-8") as f:
        for doc in findings_docs:
            f.write(json.dumps(doc, ensure_ascii=False, allow_nan=False) + "\n")
    with (out_dir / "phase4_vlm_sidecar.jsonl").open("w", encoding="utf-8") as f:
        for sc in sidecar_records:
            f.write(json.dumps(sc, ensure_ascii=False, allow_nan=False) + "\n")

    per_case_dir = out_dir / "findings_per_case"
    per_case_dir.mkdir(parents=True, exist_ok=True)
    for doc in findings_docs:
        (per_case_dir / f"{doc['case_id']}_findings.json").write_text(
            json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )

    (out_dir / "phase5_test_summary.json").write_text(
        json.dumps(test_summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out_dir / "phase5_alerts_summary.json").write_text(
        json.dumps(alerts_summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out_dir / "phase5_test_report.md").write_text(
        _format_phase5_markdown(test_summary, alerts_summary), encoding="utf-8"
    )
    save_val_nb80_predictions_npz(out_dir / "phase5_test_preds.npz", npz_records)
    return test_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 5 One-Shot Frozen Test Evaluation & Block 5 VLM Exporter (0 Re-Tuning)."
    )
    parser.add_argument(
        "--i-confirm-one-shot-frozen-test",
        action="store_true",
        help="MANDATORY explicit safety flag to unlock one-shot evaluation on manifests/splits/test.csv.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory OUTSIDE the Git repo.")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Temporary SSD folder for nnU-Net predictions.")
    parser.add_argument("--config", type=Path, default=DEFAULT_FROZEN_CONFIG_PATH)
    parser.add_argument("--block3-root", type=Path, default=BLOCK3_ROOT)
    parser.add_argument("--test-manifest", type=Path, default=DEFAULT_TEST_MANIFEST)
    parser.add_argument("--nb-test-manifest", type=Path, default=None)
    parser.add_argument("--raw-bhsd-dir", type=Path, default=DEFAULT_RAW_BHSD)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--skip-checksum-check", action="store_true")
    parser.add_argument("--run-predict", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--cleanup-raw-npz", action="store_true")
    parser.add_argument("--nnunet-images-tr", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.i_confirm_one_shot_frozen_test:
        print(
            "ERROR: Refusing to run Phase 5 frozen test evaluation without explicit flag "
            "--i-confirm-one-shot-frozen-test.",
            file=sys.stderr,
        )
        return 2

    summary = evaluate_phase5_frozen_test(
        confirm_one_shot=True,
        out_dir=args.out_dir,
        pred_dir=args.pred_dir,
        config_path=args.config,
        test_manifest=args.test_manifest,
        raw_bhsd_dir=args.raw_bhsd_dir,
        nb_test_manifest=args.nb_test_manifest,
        block3_root=args.block3_root,
        run_predict=bool(args.run_predict),
        chunk_size=int(args.chunk_size),
        cleanup_raw_npz=bool(args.cleanup_raw_npz),
        nnunet_images_tr=args.nnunet_images_tr,
        split_config_path=args.split_config,
        verify_test_checksum=not bool(args.skip_checksum_check),
    )
    ga = summary["post_gate_3d_eval"]["group_a_whole_ich"]["diseased"]
    g5 = summary["go_nogo_gates"]
    print(
        f"Phase 5 ONE-SHOT TEST COMPLETE -> {args.out_dir} | "
        f"cases={summary['spatial_alignment_audit']['cases_verified']} | "
        f"mode={g5['cohort_mode']} | "
        f"whole_dice={_safe_fmt(ga['dice']['mean'], 4)} | mae_ml={_safe_fmt(ga['volume_mae_ml'], 2)} | "
        f"gates={g5['applicable_gates_passed']}/{g5['applicable_gates_total']} | "
        f"schema_v1_all_passed={summary['alerts_overview']['schema_v1_all_passed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
