#!/usr/bin/env python3
"""Evaluate P5 (nnU-Net v2 ResEnc M 3d_fullres) on 28 BHSD Val + 80 NB80 Val.

Features:
- Streams per-case 3D probability .npz files from temporary local SSD (/content/),
  extracts compact Direction-A arrays + voxels using locked SEG_TO_CLS_SUBTYPE_IDX,
  and deletes each raw 3D .npz immediately when --cleanup-raw-npz is set (saving 7-10 GB).
- Supports both --disable-tta and TTA-enabled modes to benchmark latency <= 60 s/case.
- Optionally invokes nnUNetv2_predict in bounded chunks (--run-predict --chunk-size 12)
  to prevent SSD overflow while measuring per-case latency.
- Outputs evaluate_block3 JSON report AND Phase-1 schema val_nb80_preds.npz.
- Strictly never reads or touches manifests/splits/test.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import nibabel as nib
import numpy as np

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
if str(TOOLS_SRC) not in sys.path:
    sys.path.insert(0, str(TOOLS_SRC))

from consistency_check import SUBTYPES  # noqa: E402
from eval_baseline_val_nb import (  # noqa: E402
    CLS_LABEL_NAMES,
    count_mask_voxels_by_class,
    prob_to_logit,
    save_val_nb80_predictions_npz,
)
from evaluate_block3 import CaseEvalRecord, evaluate_cohort, find_best_f1_threshold  # noqa: E402
from model_multitask_p4 import (  # noqa: E402
    SEG_TO_CLS_SUBTYPE_IDX,
    mask_to_slice_cls_targets_np,
)
from postproc_and_metrics import (  # noqa: E402
    SEG_CLASS_NAMES,
    aggregate_z_scores,
    claim_edh_sdh_cc_majority_voting,
    postprocess_fg_3d_cc,
    spatial_lp_norm,
    spatial_topk_mean,
)

SPLITS_DIR = BLOCK3_ROOT / "manifests" / "splits"
DEFAULT_VAL_MANIFEST = SPLITS_DIR / "validation.csv"
DEFAULT_NB_VAL_MANIFEST = SPLITS_DIR / "nb_val_manifest.csv"
DEFAULT_RAW_BHSD = BLOCK3_ROOT / ".data_raw" / "raw_bhsd" / "label_192"


def align_nnunet_probs_to_zyx(probs: np.ndarray, expected_zyx: tuple[int, int, int]) -> np.ndarray:
    """Align nnU-Net v2 probability tensor (6, ...) to canonical (6, Z, Y, X) float32."""
    arr = np.asarray(probs, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] != 6:
        raise ValueError(f"Expected 4D nnU-Net probabilities (6, ...), got shape {arr.shape}")
    z, y, x = expected_zyx
    if arr.shape[1:] == (z, y, x):
        return arr
    if arr.shape[1:] == (x, y, z):
        return np.transpose(arr, (0, 3, 2, 1))
    raise ValueError(
        f"Cannot align nnU-Net probs shape {arr.shape} to mask (Z, Y, X)={expected_zyx}"
    )


def _extract_dir_a_mask_prob_from_6zyx(probs_6zyx: np.ndarray, mask_zyx: np.ndarray) -> np.ndarray:
    """Max slice probability restricted to surviving mask_zyx voxels in canonical Cls order."""
    z_len = int(mask_zyx.shape[0])
    ich_prob = np.clip(1.0 - probs_6zyx[0], 0.0, 1.0)
    out = np.zeros((z_len, 6), dtype=np.float32)
    for z in range(z_len):
        m_z = mask_zyx[z]
        fg_z = m_z > 0
        if np.any(fg_z):
            out[z, 0] = float(np.max(ich_prob[z][fg_z]))
            for cls_col, seg_ch in enumerate(SEG_TO_CLS_SUBTYPE_IDX, start=1):
                sub_z = m_z == seg_ch
                if np.any(sub_z):
                    out[z, cls_col] = float(np.max(probs_6zyx[seg_ch, z][sub_z]))
    return out


def extract_compact_case_features_from_nnunet(
    case_id: str,
    is_normal: bool,
    pred_nii_path: Path,
    pred_npz_path: Path,
    gt_zyx: np.ndarray | None,
    spacing_zyx: tuple[float, float, float],
    voxel_vol_mm3: float,
    latency_s: float = 0.0,
    min_cc_voxels: int = 0,
    min_cc_mm3: float = 0.0,
    edh_sdh_voting: str = "off",
    cleanup_raw_npz: bool = False,
) -> dict:
    """Extract compact slice/case arrays from one nnU-Net prediction and optionally delete raw .npz."""
    if edh_sdh_voting not in ("off", "on"):
        raise ValueError(f"Unsupported edh_sdh_voting={edh_sdh_voting!r}; expected 'off' or 'on'")
    if not pred_nii_path.exists():
        raise FileNotFoundError(f"Missing nnU-Net predicted mask: {pred_nii_path}")
    if not pred_npz_path.exists():
        raise FileNotFoundError(f"Missing nnU-Net probability .npz: {pred_npz_path}")

    pred_nii = nib.load(str(pred_nii_path))
    pred_zyx = np.clip(np.transpose(np.asarray(pred_nii.dataobj, dtype=np.uint8), (2, 1, 0)), 0, 5).astype(np.uint8)
    z_len = int(pred_zyx.shape[0])

    with np.load(pred_npz_path, allow_pickle=False) as npz_data:
        if "probabilities" in npz_data.files:
            raw_probs = npz_data["probabilities"]
        elif "softmax" in npz_data.files:
            raw_probs = npz_data["softmax"]
        else:
            raise KeyError(f"Expected 'probabilities' key in {pred_npz_path}, found {npz_data.files}")
        probs_6zyx = align_nnunet_probs_to_zyx(raw_probs, pred_zyx.shape)

    # Delete heavy 3D raw .npz immediately after reading into RAM if requested.
    if cleanup_raw_npz:
        pred_npz_path.unlink(missing_ok=True)

    # Optional 3D connected-component filtering + CLAIM EDH/SDH majority voting.
    if min_cc_voxels > 0 or min_cc_mm3 > 0.0:
        fg_keep = postprocess_fg_3d_cc(
            pred_zyx > 0,
            min_cc_voxels=min_cc_voxels,
            min_cc_mm3=min_cc_mm3,
            voxel_vol_mm3=voxel_vol_mm3,
        )
        pred_filtered = np.where(fg_keep > 0, pred_zyx, 0).astype(np.uint8)
    else:
        pred_filtered = pred_zyx

    mask_vote_zyx = (
        claim_edh_sdh_cc_majority_voting(pred_filtered)
        if edh_sdh_voting == "on"
        else pred_filtered.copy()
    )

    # Slice-level spatial stats in canonical CLS_LABEL_NAMES order using locked SEG_TO_CLS_SUBTYPE_IDX.
    ich_prob = np.clip(1.0 - probs_6zyx[0], 0.0, 1.0)
    sl_max = np.zeros((z_len, 6), dtype=np.float32)
    sl_lp256 = np.zeros((z_len, 6), dtype=np.float32)
    sl_top20 = np.zeros((z_len, 6), dtype=np.float32)

    for z in range(z_len):
        m_any = ich_prob[z]
        sl_max[z, 0] = float(np.max(m_any))
        sl_lp256[z, 0] = float(spatial_lp_norm(m_any, 256.0))
        sl_top20[z, 0] = float(spatial_topk_mean(m_any, 20))
        for cls_col, seg_ch in enumerate(SEG_TO_CLS_SUBTYPE_IDX, start=1):
            m_sub = probs_6zyx[seg_ch, z]
            sl_max[z, cls_col] = float(np.max(m_sub))
            sl_lp256[z, cls_col] = float(spatial_lp_norm(m_sub, 256.0))
            sl_top20[z, cls_col] = float(spatial_topk_mean(m_sub, 20))

    sl_mprob_vote = _extract_dir_a_mask_prob_from_6zyx(probs_6zyx, mask_vote_zyx)
    ca_mprob_vote = aggregate_z_scores(sl_mprob_vote, mode="max").astype(np.float32)
    ca_lp256_top2 = aggregate_z_scores(sl_lp256, mode="top2_mean").astype(np.float32)
    ca_top20_top2 = aggregate_z_scores(sl_top20, mode="top2_mean").astype(np.float32)

    seg_ca_vox, seg_sl_vox = count_mask_voxels_by_class(pred_filtered)
    vote_ca_vox, vote_sl_vox = count_mask_voxels_by_class(mask_vote_zyx)

    if gt_zyx is not None:
        y_slice = mask_to_slice_cls_targets_np(gt_zyx)
        y_case = (np.max(y_slice, axis=0) > 0.5).astype(int)
    else:
        y_slice = np.zeros((z_len, 6), dtype=np.float32)
        y_case = np.zeros(6, dtype=int)

    return {
        "case_id": case_id,
        "is_normal": is_normal,
        "mask_vote_zyx": mask_vote_zyx,
        "gt_zyx": gt_zyx,
        "spacing_zyx": spacing_zyx,
        "voxel_vol_mm3": voxel_vol_mm3,
        "y_case": y_case,
        "y_slice": y_slice,
        "sl_mprob_vote": sl_mprob_vote,
        "ca_mprob_vote": ca_mprob_vote,
        "sl_lp256": sl_lp256,
        "ca_lp256_top2": ca_lp256_top2,
        "sl_top20": sl_top20,
        "ca_top20_top2": ca_top20_top2,
        "sl_max_prob": sl_max,
        "seg_ca_vox": seg_ca_vox,
        "seg_sl_vox": seg_sl_vox,
        "vote_ca_vox": vote_ca_vox,
        "vote_sl_vox": vote_sl_vox,
        "latency_s": float(latency_s),
    }


def _load_val_nb80_case_specs(
    val_manifest: Path,
    nb_val_manifest: Path,
    raw_bhsd_dir: Path,
    block3_root: Path,
) -> list[dict]:
    specs: list[dict] = []
    with val_manifest.open(encoding="utf-8") as f:
        bhsd_rows = []
        for r in csv.DictReader(f):
            stem = r["source_uri"].split("/")[-1].replace(".nii.gz", "")
            bhsd_rows.append(stem)
        for cid in sorted(bhsd_rows):
            specs.append(
                {
                    "case_id": cid,
                    "is_normal": False,
                    "img_path": raw_bhsd_dir / "images" / f"{cid}.nii.gz",
                    "gt_path": raw_bhsd_dir / "ground truths" / f"{cid}.nii.gz",
                }
            )
    with nb_val_manifest.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            specs.append(
                {
                    "case_id": str(r["case_id"]),
                    "is_normal": True,
                    "img_path": block3_root / r["rel_image_path"],
                    "gt_path": None,
                }
            )
    return specs


def resolve_nnunetv2_results_dir(
    nnunet_results_root: Path,
    dataset_id: int,
    trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetResEncUNetMPlans",
    config: str = "3d_fullres",
    dataset_name: str = "BHSD_Tier1",
) -> Path:
    """Resolve nnU-Net v2 trained model directory <nnUNet_results>/DatasetXXX_*/<trainer>__<plans>__<config>."""
    prefix = f"Dataset{int(dataset_id):03d}_"
    ds_dir: Path | None = None
    if nnunet_results_root.exists():
        matches = sorted(p for p in nnunet_results_root.iterdir() if p.is_dir() and p.name.startswith(prefix))
        if matches:
            ds_dir = matches[0]
    if ds_dir is None:
        ds_dir = nnunet_results_root / f"{prefix}{dataset_name}"
    return ds_dir / f"{trainer}__{plans}__{config}"


def build_nnunetv2_predict_cmd(
    input_dir: Path,
    output_dir: Path,
    dataset_id: int,
    config: str = "3d_fullres",
    plans: str = "nnUNetResEncUNetMPlans",
    trainer: str = "nnUNetTrainer",
    fold: str = "0",
    disable_tta: bool = False,
    checkpoint_name: str = "checkpoint_final.pth",
) -> list[str]:
    """Build canonical nnUNetv2_predict CLI command including explicit -tr <trainer> and -chk <checkpoint>."""
    cmd = [
        "nnUNetv2_predict",
        "-i",
        str(input_dir),
        "-o",
        str(output_dir),
        "-d",
        str(dataset_id),
        "-c",
        config,
        "-p",
        plans,
        "-tr",
        trainer,
        "-f",
        str(fold),
        "-chk",
        str(checkpoint_name),
        "--save_probabilities",
    ]
    if disable_tta:
        cmd.append("--disable_tta")
    return cmd


def _run_nnunetv2_predict_chunk(
    chunk_specs: list[dict],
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
    """Invoke nnUNetv2_predict on a small chunk of cases and return average latency per case."""
    results_env = os.environ.get("nnUNet_results")
    if results_env:
        expected_model_dir = resolve_nnunetv2_results_dir(
            Path(results_env), dataset_id=dataset_id, trainer=trainer, plans=plans, config=config
        )
        if not expected_model_dir.exists():
            raise FileNotFoundError(
                f"Expected nnU-Net v2 results folder not found: {expected_model_dir} "
                f"(verify --trainer={trainer!r}, --plans={plans!r}, --config={config!r}, and nnUNet_results)"
            )

    pred_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nnunet_chunk_in_") as tmp_in_str:
        tmp_in = Path(tmp_in_str)
        for spec in chunk_specs:
            cid = spec["case_id"]
            src = (
                (nnunet_images_tr / f"{cid}_0000.nii.gz")
                if nnunet_images_tr is not None
                else Path(spec["img_path"])
            )
            dst = tmp_in / f"{cid}_0000.nii.gz"
            try:
                os.symlink(src.resolve(), dst)
            except OSError:
                shutil.copy2(src, dst)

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


def evaluate_nnunetv2_val_nb80(
    case_specs: list[dict],
    pred_dir: Path,
    output_json: Path,
    save_preds_npz: Path | None = None,
    min_cc_voxels: int = 0,
    min_cc_mm3: float = 0.0,
    edh_sdh_voting: str = "off",
    cleanup_raw_npz: bool = False,
    disable_tta: bool = False,
    run_predict: bool = False,
    chunk_size: int = 12,
    dataset_id: int = 501,
    config: str = "3d_fullres",
    plans: str = "nnUNetResEncUNetMPlans",
    trainer: str = "nnUNetTrainer",
    fold: str = "0",
    nnunet_images_tr: Path | None = None,
    timing_by_case: dict[str, float] | None = None,
) -> dict:
    """Stream-evaluate nnU-Net v2 predictions on Val+NB80, saving JSON report and Phase-1 .npz."""
    extracted: list[dict] = []
    saved_pred_records: list[dict] = []
    timing_map = dict(timing_by_case or {})

    step = max(1, int(chunk_size)) if run_predict else max(1, len(case_specs))
    for start in range(0, len(case_specs), step):
        chunk = case_specs[start : start + step]
        chunk_lat = 0.0
        if run_predict:
            chunk_lat = _run_nnunetv2_predict_chunk(
                chunk_specs=chunk,
                pred_dir=pred_dir,
                dataset_id=dataset_id,
                config=config,
                plans=plans,
                trainer=trainer,
                fold=fold,
                disable_tta=disable_tta,
                nnunet_images_tr=nnunet_images_tr,
            )

        for spec in chunk:
            cid = spec["case_id"]
            is_normal = bool(spec["is_normal"])
            img_nii = nib.load(str(spec["img_path"]))
            sp_xyz = tuple(float(s) for s in img_nii.header.get_zooms()[:3])
            sp_zyx = (sp_xyz[2], sp_xyz[1], sp_xyz[0])
            vox_mm3 = float(sp_xyz[0] * sp_xyz[1] * sp_xyz[2])

            gt_zyx = None
            if spec.get("gt_path") is not None:
                gt_nii = nib.load(str(spec["gt_path"]))
                gt_zyx = np.clip(
                    np.transpose(np.asarray(gt_nii.dataobj, dtype=np.uint8), (2, 1, 0)), 0, 5
                ).astype(np.uint8)

            lat_s = float(timing_map.get(cid, chunk_lat))
            item = extract_compact_case_features_from_nnunet(
                case_id=cid,
                is_normal=is_normal,
                pred_nii_path=pred_dir / f"{cid}.nii.gz",
                pred_npz_path=pred_dir / f"{cid}.npz",
                gt_zyx=gt_zyx,
                spacing_zyx=sp_zyx,
                voxel_vol_mm3=vox_mm3,
                latency_s=lat_s,
                min_cc_voxels=min_cc_voxels,
                min_cc_mm3=min_cc_mm3,
                edh_sdh_voting=edh_sdh_voting,
                cleanup_raw_npz=cleanup_raw_npz,
            )
            extracted.append(item)

            if save_preds_npz is not None:
                nan_like = np.full_like(item["sl_mprob_vote"], np.nan, dtype=np.float32)
                saved_pred_records.append(
                    {
                        "case_id": cid,
                        "is_nb80": is_normal,
                        "voxel_volume_ml": float(vox_mm3) / 1000.0,
                        "spacing_mm": sp_zyx,
                        "y_case": item["y_case"],
                        "y_slice": item["y_slice"],
                        "cls_case_prob": item["ca_mprob_vote"],
                        "cls_slice_prob": item["sl_mprob_vote"],
                        "cls_case_logits": prob_to_logit(item["ca_mprob_vote"]),
                        "cls_slice_logits": prob_to_logit(item["sl_mprob_vote"]),
                        "cls_s1_slice_logits": nan_like,
                        "cls_s2_slice_logits": nan_like,
                        "dir_a_case_prob": item["ca_mprob_vote"],
                        "dir_a_slice_prob": item["sl_mprob_vote"],
                        "dir_a_lp256_case_prob": item["ca_lp256_top2"],
                        "dir_a_lp256_slice_prob": item["sl_lp256"],
                        "dir_a_top20_case_prob": item["ca_top20_top2"],
                        "dir_a_top20_slice_prob": item["sl_top20"],
                        "seg_case_voxels": item["seg_ca_vox"],
                        "seg_slice_voxels": item["seg_sl_vox"],
                        "seg_vote_case_voxels": item["vote_ca_vox"],
                        "seg_vote_slice_voxels": item["vote_sl_vox"],
                        "seg_slice_max_prob": item["sl_max_prob"],
                    }
                )

    # 1. Unified Direction A (mask > 0 -> 0% Cls-Seg conflict).
    mask_gt0_records = []
    for item in extracted:
        m_v = item["mask_vote_zyx"]
        c_any = bool(np.any(m_v > 0))
        c_subs = [SEG_CLASS_NAMES[c] for c in range(1, 6) if np.any(m_v == c)]
        mask_gt0_records.append(
            CaseEvalRecord(
                case_id=item["case_id"],
                is_normal=item["is_normal"],
                pred_zyx=m_v,
                gt_zyx=item["gt_zyx"],
                spacing_zyx=item["spacing_zyx"],
                voxel_vol_mm3=item["voxel_vol_mm3"],
                y_case=item["y_case"],
                cls_case_prob=item["ca_mprob_vote"],
                cls_any_pred=c_any,
                cls_subtypes_pred=c_subs,
                y_slice=item["y_slice"],
                cls_slice_prob=item["sl_mprob_vote"],
                latency_s=item["latency_s"],
            )
        )
    gt0_ths = {k: 1e-9 for k in CLS_LABEL_NAMES}
    rep_mask_gt0 = evaluate_cohort(
        mask_gt0_records,
        case_thresholds=gt0_ths,
        slice_thresholds=gt0_ths,
        model_name=f"p5_nnunetv2_{config}_mask_gt0",
        model_version="v1.0",
    )

    # 2. Spatial L_256 top2_mean with Val F1-optimal thresholds.
    y_ca_all = np.stack([item["y_case"] for item in extracted], axis=0)
    lp_ca_all = np.stack([item["ca_lp256_top2"] for item in extracted], axis=0)
    y_sl_all = np.concatenate([item["y_slice"] for item in extracted], axis=0)
    lp_sl_all = np.concatenate([item["sl_lp256"] for item in extracted], axis=0)
    lp_ca_ths = {lbl: find_best_f1_threshold(y_ca_all[:, i], lp_ca_all[:, i])["threshold"] for i, lbl in enumerate(CLS_LABEL_NAMES)}
    lp_sl_ths = {lbl: find_best_f1_threshold(y_sl_all[:, i], lp_sl_all[:, i])["threshold"] for i, lbl in enumerate(CLS_LABEL_NAMES)}

    lp_records = []
    for item in extracted:
        ca_p = item["ca_lp256_top2"]
        c_any = bool(ca_p[0] >= lp_ca_ths["Any_ICH"])
        c_subs = [SUBTYPES[i] for i in range(5) if ca_p[i + 1] >= lp_ca_ths[SUBTYPES[i]]]
        lp_records.append(
            CaseEvalRecord(
                case_id=item["case_id"],
                is_normal=item["is_normal"],
                pred_zyx=item["mask_vote_zyx"],
                gt_zyx=item["gt_zyx"],
                spacing_zyx=item["spacing_zyx"],
                voxel_vol_mm3=item["voxel_vol_mm3"],
                y_case=item["y_case"],
                cls_case_prob=ca_p,
                cls_any_pred=c_any,
                cls_subtypes_pred=c_subs,
                y_slice=item["y_slice"],
                cls_slice_prob=item["sl_lp256"],
                latency_s=item["latency_s"],
            )
        )
    rep_lp256 = evaluate_cohort(
        lp_records,
        case_thresholds=lp_ca_ths,
        slice_thresholds=lp_sl_ths,
        model_name=f"p5_nnunetv2_{config}_lp256_top2",
        model_version="v1.0",
    )

    payload = {
        "method": "P5_nnUNetv2_ResEncM",
        "nnunet_settings": {
            "dataset_id": int(dataset_id),
            "configuration": config,
            "plans": plans,
            "trainer": trainer,
            "fold": str(fold),
            "tta_enabled": not bool(disable_tta),
            "cleanup_raw_npz": bool(cleanup_raw_npz),
            "min_cc_voxels": int(min_cc_voxels),
            "min_cc_mm3": float(min_cc_mm3),
            "edh_sdh_voting": edh_sdh_voting,
        },
        "total_cases": len(extracted),
        "p5_nnunetv2_mask_gt0": rep_mask_gt0,
        "p5_nnunetv2_lp256_top2_val_opt": rep_lp256,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if save_preds_npz is not None and saved_pred_records:
        save_val_nb80_predictions_npz(save_preds_npz, saved_pred_records)

    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate P5 nnU-Net v2 ResEnc M on Val + NB80.")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Temporary SSD folder for nnU-Net predictions.")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--save-preds", type=Path, default=None, help="Output Phase-1 schema val_nb80_preds.npz.")
    parser.add_argument("--block3-root", type=Path, default=BLOCK3_ROOT)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--nb-val-manifest", type=Path, default=DEFAULT_NB_VAL_MANIFEST)
    parser.add_argument("--raw-bhsd-dir", type=Path, default=DEFAULT_RAW_BHSD)
    parser.add_argument("--min-cc-voxels", type=int, default=0)
    parser.add_argument("--min-cc-mm3", type=float, default=0.0)
    parser.add_argument(
        "--edh-sdh-voting",
        choices=("off", "on"),
        default="off",
        help="Toggle CLAIM EDH/SDH connected-component majority voting (default: off).",
    )
    parser.add_argument(
        "--cleanup-raw-npz",
        action="store_true",
        help="Delete each heavy 3D <case_id>.npz right after extracting compact arrays (saves 7-10 GB SSD).",
    )
    parser.add_argument(
        "--disable-tta",
        action="store_true",
        help="Disable nnU-Net test-time mirroring (faster latency to meet <= 60 s/case gate).",
    )
    parser.add_argument(
        "--run-predict",
        action="store_true",
        help="Invoke nnUNetv2_predict in chunks automatically before extracting each chunk.",
    )
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--dataset-id", type=int, default=501)
    parser.add_argument("--config", type=str, default="3d_fullres")
    parser.add_argument("--plans", type=str, default="nnUNetResEncUNetMPlans")
    parser.add_argument(
        "--trainer",
        type=str,
        default="nnUNetTrainer",
        help="nnU-Net v2 trainer class name (e.g. nnUNetTrainer or nnUNetTrainer_250epochs).",
    )
    parser.add_argument("--fold", type=str, default="0")
    parser.add_argument("--nnunet-images-tr", type=Path, default=None)
    parser.add_argument("--timing-json", type=Path, default=None, help="Optional {case_id: latency_s} JSON map.")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    timing_map = None
    if args.timing_json is not None and args.timing_json.exists():
        timing_map = json.loads(args.timing_json.read_text(encoding="utf-8"))

    specs = _load_val_nb80_case_specs(
        args.val_manifest, args.nb_val_manifest, args.raw_bhsd_dir, args.block3_root
    )
    payload = evaluate_nnunetv2_val_nb80(
        case_specs=specs,
        pred_dir=args.pred_dir,
        output_json=args.output_json,
        save_preds_npz=args.save_preds,
        min_cc_voxels=args.min_cc_voxels,
        min_cc_mm3=args.min_cc_mm3,
        edh_sdh_voting=args.edh_sdh_voting,
        cleanup_raw_npz=args.cleanup_raw_npz,
        disable_tta=args.disable_tta,
        run_predict=args.run_predict,
        chunk_size=args.chunk_size,
        dataset_id=args.dataset_id,
        config=args.config,
        plans=args.plans,
        trainer=args.trainer,
        fold=args.fold,
        nnunet_images_tr=args.nnunet_images_tr,
        timing_by_case=timing_map,
    )
    print(f"Wrote P5 evaluation JSON -> {args.output_json} ({payload['total_cases']} cases)")
    if args.save_preds is not None:
        print(f"Wrote Phase-1 schema NPZ -> {args.save_preds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
