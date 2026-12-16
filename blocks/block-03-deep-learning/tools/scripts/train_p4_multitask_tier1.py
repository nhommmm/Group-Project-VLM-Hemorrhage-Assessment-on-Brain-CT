#!/usr/bin/env python3
"""P4 Multi-task 2.5D SegResNetDS trainer on Tier-1 (434 cases) + Val/NB80 (108 cases) evaluation.

Features:
- Locked BHSD Seg -> Cls channel mapping via model_multitask_p4.SEG_TO_CLS_SUBTYPE_IDX.
- Configurable FixedConsistencyLoss pooling (--cons-pool topk|lse, --cons-topk 12) and
  configurable Any_ICH positive weight (--any-pos-weight 1.0 default to protect NB80 Specificity).
- Atomic last.pt / best.pt checkpointing and --resume support for Colab Pro + Google Drive.
- Exports both evaluate_block3 JSON report and Phase-1 schema val_nb80_preds.npz.
- Strictly never reads or uses manifests/splits/test.csv.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import random
import sys
import time
import zipfile
from typing import Any

import numpy as np

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
if str(TOOLS_SRC) not in sys.path:
    sys.path.insert(0, str(TOOLS_SRC))

from eval_baseline_val_nb import (  # noqa: E402
    CLS_LABEL_NAMES,
    count_mask_voxels_by_class,
    prob_to_logit,
    save_val_nb80_predictions_npz,
)
from model_multitask_p4 import (  # noqa: E402
    SEG_TO_CLS_SUBTYPE_IDX,
    mask_to_slice_cls_targets_np,
)
from prepare_tier1_data import extract_patient_id, verify_zero_patient_overlap  # noqa: E402

SPLITS_DIR = BLOCK3_ROOT / "manifests" / "splits"
DEFAULT_TIER1_MANIFEST = SPLITS_DIR / "tier1_train_manifest.csv"
DEFAULT_VAL_MANIFEST = SPLITS_DIR / "validation.csv"
DEFAULT_NB_VAL_MANIFEST = SPLITS_DIR / "nb_val_manifest.csv"
DEFAULT_RAW_BHSD = BLOCK3_ROOT / ".data_raw" / "raw_bhsd" / "label_192"


def load_train_and_val_manifests(
    tier1_manifest: Path,
    val_manifest: Path,
    nb_val_manifest: Path,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Load Tier-1 Train (434), BHSD Val (28), and NB80 Val (80) and assert zero patient overlap."""
    with tier1_manifest.open(encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with val_manifest.open(encoding="utf-8") as f:
        bhsd_val_rows = []
        for r in csv.DictReader(f):
            stem = r["source_uri"].split("/")[-1].replace(".nii.gz", "")
            rc = dict(r)
            rc["case_id"] = stem
            rc["patient_id"] = extract_patient_id(stem)
            bhsd_val_rows.append(rc)
        bhsd_val_rows.sort(key=lambda item: item["case_id"])
    with nb_val_manifest.open(encoding="utf-8") as f:
        nb_val_rows = list(csv.DictReader(f))

    train_pids = {str(r["patient_id"]) for r in train_rows}
    val_bhsd_pids = {str(r["patient_id"]) for r in bhsd_val_rows}
    val_nb_pids = {str(r["patient_id"]) for r in nb_val_rows}
    verify_zero_patient_overlap(
        {
            "tier1_train": train_pids,
            "bhsd_val": val_bhsd_pids,
            "nb_val80": val_nb_pids,
        }
    )
    return train_rows, bhsd_val_rows, nb_val_rows


def extract_p4_val_summary_metrics(val_rep: dict) -> dict[str, float | None]:
    """Extract Dice, NB80 Seg/Cls Specificity, and Any_ICH AUROC from evaluate_cohort output."""
    ga = val_rep["group_a_whole_ich"]
    gc = val_rep["group_c_classification"]
    any_case = gc["case_level"]["Any_ICH"]
    whole_dice = float(ga["diseased"]["dice"]["mean"] or 0.0)
    nb_seg_spec = float(ga["normal_scans"]["seg_any_ich_specificity"] or 0.0)
    nb_cls_spec = float(any_case["specificity"] or 0.0)
    any_auc = any_case["auroc"]
    return {
        "whole_dice": whole_dice,
        "nb_seg_spec": nb_seg_spec,
        "nb_cls_spec": nb_cls_spec,
        "any_auroc": None if any_auc is None else float(any_auc),
    }


def compute_p4_selection_score(
    whole_dice: float,
    nb_seg_spec: float,
    nb_cls_spec: float,
    any_auroc: float | None,
) -> float:
    """Composite Val+NB80 checkpoint score balancing Dice, NB80 Specificity (Seg & Cls), and AUROC."""
    auroc_val = 0.5 if any_auroc is None else float(any_auroc)
    return float(0.40 * whole_dice + 0.25 * nb_seg_spec + 0.20 * nb_cls_spec + 0.15 * auroc_val)


def _apply_window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    low = level - width / 2.0
    high = level + width / 2.0
    return np.clip((hu - low) / (high - low), 0.0, 1.0)


def _hu_to_3window_uint8(hu_slice: np.ndarray) -> np.ndarray:
    stacked = np.stack(
        [
            _apply_window(hu_slice, 40.0, 80.0),
            _apply_window(hu_slice, 80.0, 200.0),
            _apply_window(hu_slice, 600.0, 2800.0),
        ],
        axis=0,
    )
    return (stacked * 255.0).round().astype(np.uint8)


def _prepare_train_cache(
    train_rows: list[dict],
    block3_root: Path,
    cache_dir: Path,
    target_hw: tuple[int, int] = (512, 512),
) -> dict:
    """Preprocess Tier-1 NIfTI volumes once into fast mmap uint8 .npy slices on local SSD."""
    import nibabel as nib
    from scipy.ndimage import zoom
    from tqdm.auto import tqdm

    npy_dir = cache_dir / "npy"
    npy_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "tier1_train_cache_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(meta.get("cases", {})) == len(train_rows):
            return meta

    cases_meta: dict[str, dict] = {}
    for row in tqdm(train_rows, desc="Build P4 Tier-1 mmap cache"):
        cid = row["case_id"]
        is_normal = int(row["is_normal"]) == 1
        img_path = block3_root / row["rel_image_path"]
        mask_path = (block3_root / row["rel_mask_path"]) if row.get("rel_mask_path") else None

        x_out = npy_dir / f"{cid}_x.npy"
        m_out = npy_dir / f"{cid}_m.npy"

        img_nii = nib.load(str(img_path))
        ax = "".join(nib.aff2axcodes(img_nii.affine))
        if ax != "LAS":
            raise ValueError(f"Training volume {cid} must be LAS oriented, got {ax}")
        img_hu = np.clip(np.asarray(img_nii.dataobj, dtype=np.float32), -1024.0, 3071.0)
        img_zyx = np.transpose(img_hu, (2, 1, 0))
        z_len, orig_h, orig_w = img_zyx.shape

        if not is_normal and mask_path is not None:
            gt_nii = nib.load(str(mask_path))
            gt_zyx = np.clip(
                np.transpose(np.asarray(gt_nii.dataobj, dtype=np.uint8), (2, 1, 0)), 0, 5
            ).astype(np.uint8)
        else:
            gt_zyx = np.zeros((z_len, orig_h, orig_w), dtype=np.uint8)

        need_resize = (orig_h, orig_w) != target_hw
        factors = (target_hw[0] / orig_h, target_hw[1] / orig_w)

        if not (x_out.exists() and m_out.exists()):
            x_slices = []
            m_slices = []
            for z in range(z_len):
                hu_2d = zoom(img_zyx[z], factors, order=1) if need_resize else img_zyx[z]
                x_slices.append(_hu_to_3window_uint8(hu_2d))
                if is_normal:
                    m_slices.append(np.zeros(target_hw, dtype=np.uint8))
                else:
                    m_2d = zoom(gt_zyx[z], factors, order=0).astype(np.uint8) if need_resize else gt_zyx[z]
                    m_slices.append(np.clip(m_2d, 0, 5).astype(np.uint8))
            np.save(x_out, np.stack(x_slices, axis=0))
            np.save(m_out, np.stack(m_slices, axis=0))

        m_arr = np.load(m_out, mmap_mode="r")
        x_arr = np.load(x_out, mmap_mode="r")
        pos_slices: list[int] = []
        edh_slices: list[int] = []
        neg_slices: list[int] = []
        for z in range(z_len):
            has_fg = bool(np.any(m_arr[z] > 0))
            if has_fg:
                pos_slices.append(z)
                if bool(np.any(m_arr[z] == 1)):
                    edh_slices.append(z)
            else:
                # Keep informative brain slices (non-trivial intensity in brain window channel 0).
                if float(np.mean(x_arr[z, 0] > 5)) > 0.02:
                    neg_slices.append(z)
        if not neg_slices and is_normal:
            neg_slices = list(range(z_len))

        cases_meta[cid] = {
            "case_id": cid,
            "is_normal": is_normal,
            "z_len": z_len,
            "pos_slices": pos_slices,
            "edh_slices": edh_slices,
            "neg_slices": neg_slices,
        }

    meta = {"cases": cases_meta}
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp.replace(meta_path)
    return meta


def _build_9ch_uint8(x_3ch: np.ndarray) -> np.ndarray:
    z_len = x_3ch.shape[0]
    out = []
    for z in range(z_len):
        zp, zn = max(0, z - 1), min(z_len - 1, z + 1)
        out.append(np.concatenate([x_3ch[zp], x_3ch[z], x_3ch[zn]], axis=0))
    return np.stack(out, axis=0)


def _restore_mask_hw(mask_512: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    if mask_512.shape[1:] == target_hw:
        return mask_512
    from scipy.ndimage import zoom

    factors = (target_hw[0] / mask_512.shape[1], target_hw[1] / mask_512.shape[2])
    slices = [zoom(mask_512[z], factors, order=0).astype(np.uint8) for z in range(mask_512.shape[0])]
    return np.clip(np.stack(slices, axis=0), 0, 5).astype(np.uint8)


def _extract_dir_a_mask_prob(
    probs_6cls: np.ndarray,
    ich_prob: np.ndarray,
    mask_6cls: np.ndarray,
) -> np.ndarray:
    """Max slice probability restricted to surviving mask_6cls voxels (0 if empty)."""
    z_len = mask_6cls.shape[0]
    out = np.zeros((z_len, 6), dtype=np.float32)
    for z in range(z_len):
        m_z = mask_6cls[z]
        fg_z = m_z > 0
        if np.any(fg_z):
            out[z, 0] = float(np.max(ich_prob[z][fg_z]))
            for cls_col, seg_ch in enumerate(SEG_TO_CLS_SUBTYPE_IDX, start=1):
                sub_z = m_z == seg_ch
                if np.any(sub_z):
                    out[z, cls_col] = float(np.max(probs_6cls[z, seg_ch][sub_z]))
    return out


def _load_val_nb80_cases(
    bhsd_val_rows: list[dict],
    nb_val_rows: list[dict],
    raw_bhsd_dir: Path,
    block3_root: Path,
    target_hw: tuple[int, int] = (512, 512),
) -> list[dict]:
    """Load 28 BHSD Val + 80 NB Val volumes into memory-friendly 2.5D bundles."""
    import nibabel as nib
    from scipy.ndimage import zoom
    from tqdm.auto import tqdm

    cases: list[dict] = []
    for row in tqdm(bhsd_val_rows, desc="Load 28 BHSD Val"):
        cid = row["case_id"]
        img_nii = nib.load(str(raw_bhsd_dir / "images" / f"{cid}.nii.gz"))
        gt_nii = nib.load(str(raw_bhsd_dir / "ground truths" / f"{cid}.nii.gz"))
        if "".join(nib.aff2axcodes(img_nii.affine)) != "LAS":
            raise ValueError(f"BHSD Val {cid} must be LAS")
        sp_xyz = tuple(float(s) for s in img_nii.header.get_zooms()[:3])
        sp_zyx = (sp_xyz[2], sp_xyz[1], sp_xyz[0])
        vox_mm3 = float(sp_xyz[0] * sp_xyz[1] * sp_xyz[2])

        img_zyx = np.transpose(np.clip(np.asarray(img_nii.dataobj, dtype=np.float32), -1024.0, 3071.0), (2, 1, 0))
        gt_zyx = np.clip(np.transpose(np.asarray(gt_nii.dataobj, dtype=np.uint8), (2, 1, 0)), 0, 5).astype(np.uint8)
        orig_hw = gt_zyx.shape[1:]
        need_resize = orig_hw != target_hw
        factors = (target_hw[0] / orig_hw[0], target_hw[1] / orig_hw[1])
        x_3ch = np.stack(
            [_hu_to_3window_uint8(zoom(img_zyx[z], factors, order=1) if need_resize else img_zyx[z]) for z in range(img_zyx.shape[0])],
            axis=0,
        )
        y_slice = mask_to_slice_cls_targets_np(gt_zyx)
        y_case = (np.max(y_slice, axis=0) > 0.5).astype(int)
        cases.append(
            {
                "case_id": cid,
                "is_normal": False,
                "x_3ch_u8": x_3ch,
                "gt_zyx": gt_zyx,
                "orig_hw": orig_hw,
                "y_slice": y_slice,
                "y_case": y_case,
                "spacing_zyx": sp_zyx,
                "voxel_vol_mm3": vox_mm3,
            }
        )

    for row in tqdm(nb_val_rows, desc="Load 80 NB Val"):
        cid = row["case_id"]
        img_nii = nib.load(str(block3_root / row["rel_image_path"]))
        if "".join(nib.aff2axcodes(img_nii.affine)) != "LAS":
            raise ValueError(f"NB Val {cid} must be LAS")
        sp_xyz = tuple(float(s) for s in img_nii.header.get_zooms()[:3])
        sp_zyx = (sp_xyz[2], sp_xyz[1], sp_xyz[0])
        vox_mm3 = float(sp_xyz[0] * sp_xyz[1] * sp_xyz[2])

        img_zyx = np.transpose(np.clip(np.asarray(img_nii.dataobj, dtype=np.float32), -1024.0, 3071.0), (2, 1, 0))
        orig_hw = img_zyx.shape[1:]
        z_len = img_zyx.shape[0]
        need_resize = orig_hw != target_hw
        factors = (target_hw[0] / orig_hw[0], target_hw[1] / orig_hw[1])
        x_3ch = np.stack(
            [_hu_to_3window_uint8(zoom(img_zyx[z], factors, order=1) if need_resize else img_zyx[z]) for z in range(z_len)],
            axis=0,
        )
        cases.append(
            {
                "case_id": cid,
                "is_normal": True,
                "x_3ch_u8": x_3ch,
                "gt_zyx": None,
                "orig_hw": orig_hw,
                "y_slice": np.zeros((z_len, 6), dtype=np.float32),
                "y_case": np.zeros(6, dtype=int),
                "spacing_zyx": sp_zyx,
                "voxel_vol_mm3": vox_mm3,
            }
        )
    return cases


def _atomic_torch_save(payload: dict[str, Any], dest: Path) -> None:
    import torch

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(dest)


def _evaluate_p4_on_val_nb80(
    model: Any,
    val_cases: list[dict],
    device: Any,
    batch_size: int,
    seg_threshold: float,
    min_cc_voxels: int,
    use_tta: bool,
    save_preds_path: Path | None = None,
    peak_vram_gb: float | None = None,
) -> tuple[dict, dict]:
    """Run full P4 evaluation on 28 BHSD Val + 80 NB Val; optionally save Phase-1 .npz bundle."""
    import torch

    from consistency_check import SUBTYPES
    from evaluate_block3 import CaseEvalRecord, evaluate_cohort, find_best_f1_threshold
    from postproc_and_metrics import (
        aggregate_z_scores,
        claim_edh_sdh_cc_majority_voting,
        compose_6cls_mask,
    )

    model.eval()
    raw_items: list[dict] = []
    saved_pred_records: list[dict] = []

    with torch.no_grad():
        for c_data in val_cases:
            x_9ch = _build_9ch_uint8(c_data["x_3ch_u8"])
            x_tensor = torch.from_numpy(x_9ch)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            ich_chunks, best_sub_chunks, probs_chunks = [], [], []
            cls_logits_chunks, cls_prob_chunks = [], []
            lp_chunks, top20_chunks, max_chunks = [], [], []

            for start in range(0, x_tensor.shape[0], batch_size):
                b_u8 = x_tensor[start : start + batch_size].to(device, non_blocking=True)
                b_x = (b_u8.float().div_(255.0) - 0.5) / 0.5
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    seg_l, cls_l = model(b_x)
                    if isinstance(seg_l, (list, tuple)):
                        seg_l = seg_l[0]
                seg_p = torch.softmax(seg_l.float(), dim=1)
                cls_l_f = cls_l.float()
                cls_p = torch.sigmoid(cls_l_f)

                if use_tta:
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        seg_lf, cls_lf = model(torch.flip(b_x, dims=[-1]))
                        if isinstance(seg_lf, (list, tuple)):
                            seg_lf = seg_lf[0]
                    seg_pf = torch.flip(torch.softmax(seg_lf.float(), dim=1), dims=[-1])
                    seg_p = 0.5 * (seg_p + seg_pf)
                    cls_lf_f = cls_lf.float()
                    cls_p = 0.5 * (cls_p + torch.sigmoid(cls_lf_f))
                    cls_l_f = 0.5 * (cls_l_f + cls_lf_f)

                any_ich = (1.0 - seg_p[:, 0]).clamp(0.0, 1.0)
                ich_chunks.append(any_ich.half().cpu().numpy())
                best_sub_chunks.append((1 + torch.argmax(seg_p[:, 1:], dim=1)).to(torch.uint8).cpu().numpy())
                probs_chunks.append(seg_p.half().cpu().numpy())
                cls_logits_chunks.append(cls_l_f.cpu().numpy().astype(np.float32))
                cls_prob_chunks.append(cls_p.cpu().numpy().astype(np.float32))

                # Direction A features in canonical Cls order via locked SEG_TO_CLS_SUBTYPE_IDX.
                cls_ch = torch.cat([any_ich.unsqueeze(1), seg_p[:, SEG_TO_CLS_SUBTYPE_IDX]], dim=1).to(torch.float64).clamp(0.0, 1.0)
                flat = cls_ch.flatten(2)
                m = flat.amax(dim=-1)
                scale = m.clamp_min(1e-30).unsqueeze(-1)
                lp = torch.where(
                    m > 0.0,
                    m * (flat / scale).pow(256.0).sum(dim=-1).pow(1.0 / 256.0),
                    torch.zeros_like(m),
                ).clamp(0.0, 1.0)
                top20 = torch.topk(flat, k=min(20, flat.shape[-1]), dim=-1).values.mean(dim=-1)
                lp_chunks.append(lp.cpu().numpy().astype(np.float32))
                top20_chunks.append(top20.cpu().numpy().astype(np.float32))
                max_chunks.append(m.cpu().numpy().astype(np.float32))

            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            ich_prob = np.concatenate(ich_chunks, axis=0)
            best_sub = np.concatenate(best_sub_chunks, axis=0)
            probs_6cls = np.concatenate(probs_chunks, axis=0)
            cls_sl_logits = np.concatenate(cls_logits_chunks, axis=0)
            cls_sl_prob = np.concatenate(cls_prob_chunks, axis=0)
            sl_lp256 = np.concatenate(lp_chunks, axis=0)
            sl_top20 = np.concatenate(top20_chunks, axis=0)
            sl_max_prob = np.concatenate(max_chunks, axis=0)

            mask_512 = compose_6cls_mask(ich_prob, best_sub, threshold=seg_threshold, min_cc_voxels=min_cc_voxels)
            pred_zyx = _restore_mask_hw(mask_512, c_data["orig_hw"])
            mask_vote_512 = claim_edh_sdh_cc_majority_voting(mask_512)
            mask_vote_orig = _restore_mask_hw(mask_vote_512, c_data["orig_hw"])
            sl_mprob_vote = _extract_dir_a_mask_prob(probs_6cls, ich_prob, mask_vote_512)

            cls_ca_prob = aggregate_z_scores(cls_sl_prob, mode="top2_mean").astype(np.float32)
            ca_mprob_vote_max = aggregate_z_scores(sl_mprob_vote, mode="max").astype(np.float32)
            ca_lp256_top2 = aggregate_z_scores(sl_lp256, mode="top2_mean").astype(np.float32)
            ca_top20_top2 = aggregate_z_scores(sl_top20, mode="top2_mean").astype(np.float32)

            raw_items.append(
                {
                    "case_id": c_data["case_id"],
                    "is_normal": c_data["is_normal"],
                    "pred_zyx": mask_vote_orig,
                    "gt_zyx": c_data["gt_zyx"],
                    "spacing_zyx": c_data["spacing_zyx"],
                    "voxel_vol_mm3": c_data["voxel_vol_mm3"],
                    "y_case": c_data["y_case"],
                    "y_slice": c_data["y_slice"],
                    "cls_case_prob": cls_ca_prob,
                    "cls_slice_prob": cls_sl_prob,
                    "latency_s": elapsed,
                }
            )

            if save_preds_path is not None:
                seg_ca_vox, seg_sl_vox = count_mask_voxels_by_class(pred_zyx)
                vote_ca_vox, vote_sl_vox = count_mask_voxels_by_class(mask_vote_orig)
                saved_pred_records.append(
                    {
                        "case_id": c_data["case_id"],
                        "is_nb80": bool(c_data["is_normal"]),
                        "voxel_volume_ml": float(c_data["voxel_vol_mm3"]) / 1000.0,
                        "spacing_mm": c_data["spacing_zyx"],
                        "y_case": c_data["y_case"],
                        "y_slice": c_data["y_slice"],
                        "cls_case_prob": cls_ca_prob,
                        "cls_slice_prob": cls_sl_prob,
                        "cls_case_logits": prob_to_logit(cls_ca_prob),
                        "cls_slice_logits": cls_sl_logits,
                        "cls_s1_slice_logits": cls_sl_logits,
                        "cls_s2_slice_logits": np.full_like(cls_sl_logits, np.nan, dtype=np.float32),
                        "dir_a_case_prob": ca_mprob_vote_max,
                        "dir_a_slice_prob": sl_mprob_vote,
                        "dir_a_lp256_case_prob": ca_lp256_top2,
                        "dir_a_lp256_slice_prob": sl_lp256,
                        "dir_a_top20_case_prob": ca_top20_top2,
                        "dir_a_top20_slice_prob": sl_top20,
                        "seg_case_voxels": seg_ca_vox,
                        "seg_slice_voxels": seg_sl_vox,
                        "seg_vote_case_voxels": vote_ca_vox,
                        "seg_vote_slice_voxels": vote_sl_vox,
                        "seg_slice_max_prob": sl_max_prob,
                    }
                )

    # Optimize Val+NB80 classification F1 thresholds strictly on Val+NB80.
    y_ca_all = np.stack([item["y_case"] for item in raw_items], axis=0)
    p_ca_all = np.stack([item["cls_case_prob"] for item in raw_items], axis=0)
    y_sl_all = np.concatenate([item["y_slice"] for item in raw_items], axis=0)
    p_sl_all = np.concatenate([item["cls_slice_prob"] for item in raw_items], axis=0)

    case_ths = {lbl: find_best_f1_threshold(y_ca_all[:, i], p_ca_all[:, i])["threshold"] for i, lbl in enumerate(CLS_LABEL_NAMES)}
    slice_ths = {lbl: find_best_f1_threshold(y_sl_all[:, i], p_sl_all[:, i])["threshold"] for i, lbl in enumerate(CLS_LABEL_NAMES)}

    eval_records = []
    for item in raw_items:
        p_ca = item["cls_case_prob"]
        c_any = bool(p_ca[0] >= case_ths["Any_ICH"])
        c_subs = [SUBTYPES[i] for i in range(5) if p_ca[i + 1] >= case_ths[SUBTYPES[i]]]
        eval_records.append(
            CaseEvalRecord(
                case_id=item["case_id"],
                is_normal=item["is_normal"],
                pred_zyx=item["pred_zyx"],
                gt_zyx=item["gt_zyx"],
                spacing_zyx=item["spacing_zyx"],
                voxel_vol_mm3=item["voxel_vol_mm3"],
                y_case=item["y_case"],
                cls_case_prob=p_ca,
                cls_any_pred=c_any,
                cls_subtypes_pred=c_subs,
                y_slice=item["y_slice"],
                cls_slice_prob=item["cls_slice_prob"],
                latency_s=item["latency_s"],
            )
        )

    rep = evaluate_cohort(
        eval_records,
        case_thresholds=case_ths,
        slice_thresholds=slice_ths,
        peak_vram_gb=peak_vram_gb,
        model_name="p4_multitask_segresnetds_25d",
        model_version="v1.0",
    )

    if save_preds_path is not None and saved_pred_records:
        save_val_nb80_predictions_npz(save_preds_path, saved_pred_records)

    return rep, {"case_thresholds": case_ths, "slice_thresholds": slice_ths}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & evaluate P4 Multi-task 2.5D SegResNetDS on Tier-1.")
    parser.add_argument("--block3-root", type=Path, default=BLOCK3_ROOT)
    parser.add_argument("--tier1-manifest", type=Path, default=DEFAULT_TIER1_MANIFEST)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--nb-val-manifest", type=Path, default=DEFAULT_NB_VAL_MANIFEST)
    parser.add_argument("--raw-bhsd-dir", type=Path, default=DEFAULT_RAW_BHSD)
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/tier1_p4_cache"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-seg-ckpt", type=Path, default=None, help="Optional .pth or Part2 .zip for warm-start.")
    parser.add_argument("--resume", action="store_true", help="Resume from <output-dir>/last.pt if it exists.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training; evaluate <output-dir>/best.pt.")

    # Training & Loss hyperparameters.
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--cons-warmup-epochs", type=int, default=5)
    parser.add_argument("--lambda-cls", type=float, default=0.5)
    parser.add_argument("--lambda-cons", type=float, default=0.3)
    parser.add_argument("--cons-pool", choices=("topk", "lse"), default="topk")
    parser.add_argument("--cons-topk", type=int, default=12)
    parser.add_argument("--cons-lse-temp", type=float, default=50.0)
    parser.add_argument("--cons-metric", choices=("jsd", "mse"), default="jsd")
    parser.add_argument("--any-pos-weight", type=float, default=1.0)
    parser.add_argument("--neg-ratio", type=float, default=0.50)
    parser.add_argument("--nb-neg-fraction", type=float, default=0.50)
    parser.add_argument("--edh-repeat", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--seg-threshold", type=float, default=0.40)
    parser.add_argument("--min-cc-voxels", type=int, default=20)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def _gpu_augment_and_normalize(x_u8: Any, m_u8: Any, augment: bool) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    x = x_u8.float().div_(255.0)
    m = m_u8.float()
    if augment:
        bsz = x.shape[0]
        z_perm = torch.tensor([6, 7, 8, 3, 4, 5, 0, 1, 2], device=x.device)
        theta = torch.zeros((bsz, 2, 3), dtype=torch.float32, device=x.device)
        for b in range(bsz):
            if random.random() < 0.5:
                x[b] = x[b, z_perm]
            if random.random() < 0.5:
                x[b] = torch.flip(x[b], dims=[-1])
                m[b] = torch.flip(m[b], dims=[-1])
            if random.random() < 0.7:
                ang = math.radians(random.uniform(-15.0, 15.0))
                inv_s = 1.0 / random.uniform(0.85, 1.15)
                tx = random.uniform(-0.10, 0.10)
                ty = random.uniform(-0.10, 0.10)
            else:
                ang, inv_s, tx, ty = 0.0, 1.0, 0.0, 0.0
            cos_a = math.cos(ang) * inv_s
            sin_a = math.sin(ang) * inv_s
            theta[b, 0, 0], theta[b, 0, 1], theta[b, 0, 2] = cos_a, -sin_a, tx
            theta[b, 1, 0], theta[b, 1, 1], theta[b, 1, 2] = sin_a, cos_a, ty

        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        m = F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=False)
        if random.random() < 0.5:
            x = x * random.uniform(0.85, 1.15)
        if random.random() < 0.5:
            x = x + random.uniform(-0.05, 0.05)
        if random.random() < 0.2:
            x = x + torch.randn_like(x) * 0.03
        x = x.clamp_(0.0, 1.0)

    x = (x - 0.5) / 0.5
    return x, m.round().clamp_(0, 5)


def main() -> int:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from tqdm.auto import tqdm

    from model_multitask_p4 import (
        MultiTaskLoss,
        MultiTaskSegResNetDS,
        mask_to_slice_cls_targets_torch,
    )

    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_rows, bhsd_val_rows, nb_val_rows = load_train_and_val_manifests(
        args.tier1_manifest, args.val_manifest, args.nb_val_manifest
    )
    print(
        f"Loaded anti-leakage manifests: Tier1-Train={len(train_rows)}, "
        f"BHSD-Val={len(bhsd_val_rows)}, NB80-Val={len(nb_val_rows)} | device={device}"
    )

    model = MultiTaskSegResNetDS(in_channels=9, out_channels=6, init_filters=32, dsdepth=3).to(device)
    if args.init_seg_ckpt is not None and not args.resume and not args.eval_only:
        if args.init_seg_ckpt.suffix.lower() == ".zip":
            with zipfile.ZipFile(args.init_seg_ckpt) as zf:
                sd = torch.load(io.BytesIO(zf.read("best_segresnet2d_6cls.pth")), map_location=device, weights_only=True)
        else:
            sd = torch.load(args.init_seg_ckpt, map_location=device, weights_only=True)
        model.load_pretrained_seg_weights(sd, strict=True)
        print(f"Warm-started SegResNetDS weights from {args.init_seg_ckpt}")

    val_cases = _load_val_nb80_cases(bhsd_val_rows, nb_val_rows, args.raw_bhsd_dir, args.block3_root)
    last_ckpt_path = args.output_dir / "last.pt"
    best_ckpt_path = args.output_dir / "best.pt"

    if not args.eval_only:
        cache_meta = _prepare_train_cache(train_rows, args.block3_root, args.cache_dir)
        npy_dir = args.cache_dir / "npy"
        cases_meta = cache_meta["cases"]

        pos_items = [(c, z, info["z_len"]) for c, info in cases_meta.items() for z in info["pos_slices"]]
        edh_items = [(c, z, info["z_len"]) for c, info in cases_meta.items() for z in info["edh_slices"]]
        dis_neg_items = [
            (c, z, info["z_len"])
            for c, info in cases_meta.items()
            if not info["is_normal"]
            for z in info["neg_slices"]
        ]
        nb_neg_items = [
            (c, z, info["z_len"])
            for c, info in cases_meta.items()
            if info["is_normal"]
            for z in info["neg_slices"]
        ]

        def sample_epoch_items() -> list[tuple[str, int, int]]:
            n_pos = len(pos_items)
            n_neg_total = max(1, int(round(n_pos * args.neg_ratio)))
            n_nb = min(len(nb_neg_items), int(round(n_neg_total * args.nb_neg_fraction)))
            n_dis = min(len(dis_neg_items), max(0, n_neg_total - n_nb))
            chosen = (
                list(pos_items)
                + list(edh_items) * args.edh_repeat
                + (random.sample(nb_neg_items, n_nb) if n_nb > 0 else [])
                + (random.sample(dis_neg_items, n_dis) if n_dis > 0 else [])
            )
            random.shuffle(chosen)
            return chosen

        class _P4SliceDataset(Dataset):
            def __init__(self, case_ids: list[str], items: list[tuple[str, int, int]]) -> None:
                self.items = items
                self._x = {c: np.load(npy_dir / f"{c}_x.npy", mmap_mode="r") for c in case_ids}
                self._m = {c: np.load(npy_dir / f"{c}_m.npy", mmap_mode="r") for c in case_ids}

            def set_items(self, items: list[tuple[str, int, int]]) -> None:
                self.items = items

            def __len__(self) -> int:
                return len(self.items)

            def __getitem__(self, idx: int):
                cid, z, z_len = self.items[idx]
                xv = self._x[cid]
                mv = self._m[cid]
                zp, zn = max(0, z - 1), min(z_len - 1, z + 1)
                x_u8 = np.concatenate([xv[zp], xv[z], xv[zn]], axis=0)
                m_u8 = mv[z].copy()[None, :, :]
                return torch.from_numpy(x_u8), torch.from_numpy(m_u8)

        train_ds = _P4SliceDataset(list(cases_meta.keys()), sample_epoch_items())
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )

        criterion = MultiTaskLoss(
            lambda_cls=args.lambda_cls,
            lambda_cons=args.lambda_cons,
            any_pos_weight=args.any_pos_weight,
            cons_pool=args.cons_pool,
            cons_topk=args.cons_topk,
            cons_lse_temp=args.cons_lse_temp,
            cons_metric=args.cons_metric,
            use_deep_supervision=True,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        def lr_lambda(ep_idx: int) -> float:
            if ep_idx < args.warmup_epochs:
                return 0.1 + 0.9 * (ep_idx / float(max(1, args.warmup_epochs)))
            progress = (ep_idx - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
            return 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        start_epoch = 1
        best_score = -1.0
        history: list[dict] = []

        if args.resume and last_ckpt_path.exists():
            ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            scaler.load_state_dict(ckpt["scaler_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_score = float(ckpt.get("best_score", -1.0))
            history = list(ckpt.get("history", []))
            print(f"Resumed from {last_ckpt_path} at epoch {start_epoch} (best_score={best_score:.4f})")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for epoch in range(start_epoch, args.epochs + 1):
            train_ds.set_items(sample_epoch_items())
            model.train()
            detach_seg = epoch <= args.cons_warmup_epochs
            acc = {"loss_total": 0.0, "loss_seg": 0.0, "loss_cls": 0.0, "loss_cons": 0.0}
            n_steps = 0

            pbar = tqdm(train_loader, desc=f"P4 Epoch {epoch}/{args.epochs} (detach_seg={detach_seg})")
            for x_u8, m_u8 in pbar:
                x_u8 = x_u8.to(device, non_blocking=True)
                m_u8 = m_u8.to(device, non_blocking=True)
                x_in, m_tgt = _gpu_augment_and_normalize(x_u8, m_u8, augment=True)
                cls_tgt = mask_to_slice_cls_targets_torch(m_tgt)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    seg_out, cls_logits = model(x_in)
                    loss, stats = criterion(
                        seg_out, cls_logits, m_tgt, cls_tgt, detach_seg_for_cons=detach_seg
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()

                for k, v in stats.items():
                    acc[k] += v
                n_steps += 1
                pbar.set_postfix(
                    tot=f"{acc['loss_total'] / n_steps:.3f}",
                    seg=f"{acc['loss_seg'] / n_steps:.3f}",
                    cls=f"{acc['loss_cls'] / n_steps:.3f}",
                    cons=f"{acc['loss_cons'] / n_steps:.3f}",
                )

            scheduler.step()
            ep_log = {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "detach_seg_for_cons": detach_seg,
                **{k: round(v / max(1, n_steps), 6) for k, v in acc.items()},
            }

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                val_rep, _ = _evaluate_p4_on_val_nb80(
                    model=model,
                    val_cases=val_cases,
                    device=device,
                    batch_size=args.batch_size,
                    seg_threshold=args.seg_threshold,
                    min_cc_voxels=args.min_cc_voxels,
                    use_tta=False,  # Fast eval during training; full TTA on final best.pt.
                    save_preds_path=None,
                )
                summary_m = extract_p4_val_summary_metrics(val_rep)
                whole_dice = float(summary_m["whole_dice"] or 0.0)
                nb_seg_spec = float(summary_m["nb_seg_spec"] or 0.0)
                nb_cls_spec = float(summary_m["nb_cls_spec"] or 0.0)
                any_auc = summary_m["any_auroc"]
                score = compute_p4_selection_score(whole_dice, nb_seg_spec, nb_cls_spec, any_auc)
                ep_log.update(
                    {
                        "val_whole_dice": round(whole_dice, 5),
                        "val_nb_seg_spec": round(nb_seg_spec, 5),
                        "val_nb_cls_spec": round(nb_cls_spec, 5),
                        "val_any_auroc": None if any_auc is None else round(float(any_auc), 5),
                        "selection_score": round(score, 5),
                    }
                )
                print(
                    f"[Ep {epoch}] Dice={whole_dice:.4f} | NB_SegSpec={nb_seg_spec:.4f} | "
                    f"NB_ClsSpec={nb_cls_spec:.4f} | Score={score:.4f} (best={best_score:.4f})"
                )
                if score > best_score:
                    best_score = score
                    _atomic_torch_save(
                        {
                            "epoch": epoch,
                            "best_score": best_score,
                            "model_state": model.state_dict(),
                            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                        },
                        best_ckpt_path,
                    )

            history.append(ep_log)
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "best_score": best_score,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "history": history,
                    "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                },
                last_ckpt_path,
            )
            (args.output_dir / "train_history.json").write_text(
                json.dumps(history, indent=2) + "\n", encoding="utf-8"
            )

    # Final evaluation on 28 BHSD Val + 80 NB Val from best.pt (with TTA & Phase-1 NPZ export).
    if not best_ckpt_path.exists():
        raise FileNotFoundError(f"Expected best checkpoint at {best_ckpt_path}")
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"], strict=True)

    peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else None
    npz_out = args.output_dir / "val_nb80_preds.npz"
    final_rep, locked_ths = _evaluate_p4_on_val_nb80(
        model=model,
        val_cases=val_cases,
        device=device,
        batch_size=args.batch_size,
        seg_threshold=args.seg_threshold,
        min_cc_voxels=args.min_cc_voxels,
        use_tta=(not args.no_tta),
        save_preds_path=npz_out,
        peak_vram_gb=peak_vram,
    )
    eval_out = args.output_dir / "p4_val_nb80_eval.json"
    eval_out.write_text(
        json.dumps(
            {
                "method": "P4_MultiTask_SegResNetDS_25D",
                "best_epoch": int(best_ckpt.get("epoch", -1)),
                "config": best_ckpt.get("config", {}),
                "locked_val_thresholds": locked_ths,
                "evaluation": final_rep,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved final P4 evaluation JSON -> {eval_out}")
    print(f"Saved Phase-1 schema NPZ bundle -> {npz_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
