"""Evaluate locked baseline (Part 1 + Part 2) and Direction A on 28 BHSD Val + 80 NB Val."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING
import zipfile

import numpy as np

if TYPE_CHECKING:
    import torch

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

CLS_LABEL_NAMES: tuple[str, ...] = ("Any_ICH", "EDH", "SDH", "SAH", "IPH", "IVH")
CLS_TO_SEG_IDX: dict[int, int] = {1: 1, 2: 5, 3: 4, 4: 2, 5: 3}

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
NB_VAL_MANIFEST = BLOCK3_ROOT / "manifests" / "splits" / "nb_val_manifest.csv"
DEFAULT_OUT = BLOCK3_ROOT / "results" / "step3b1_baseline_val_plus_nb80.json"

PREDS_NPZ_REQUIRED_KEYS: tuple[str, ...] = (
    "label_names",
    "case_ids",
    "is_nb80",
    "voxel_volume_ml",
    "spacing_mm",
    "case_slice_ptr",
    "y_case",
    "y_slice",
    "cls_case_prob",
    "cls_slice_prob",
    "cls_case_logits",
    "cls_slice_logits",
    "cls_s1_slice_logits",
    "cls_s2_slice_logits",
    "dir_a_case_prob",
    "dir_a_slice_prob",
    "dir_a_lp256_case_prob",
    "dir_a_lp256_slice_prob",
    "dir_a_top20_case_prob",
    "dir_a_top20_slice_prob",
    "seg_case_voxels",
    "seg_slice_voxels",
    "seg_vote_case_voxels",
    "seg_vote_slice_voxels",
    "seg_slice_max_prob",
)


def prob_to_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert probabilities in [0, 1] to safe finite log-odds float32 logits."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)


def count_mask_voxels_by_class(mask_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count per-case (6,) and per-slice (Z, 6) mask voxels in canonical CLS_LABEL_NAMES order."""
    m = np.asarray(mask_zyx, dtype=np.uint8)
    if m.ndim != 3:
        raise ValueError(f"Expected 3D mask (Z, H, W), got shape {m.shape}")
    z_len = int(m.shape[0])
    slice_vox = np.zeros((z_len, len(CLS_LABEL_NAMES)), dtype=np.int64)
    slice_vox[:, 0] = np.count_nonzero(m > 0, axis=(1, 2))
    for cls_col, seg_idx in CLS_TO_SEG_IDX.items():
        slice_vox[:, cls_col] = np.count_nonzero(m == seg_idx, axis=(1, 2))
    case_vox = np.sum(slice_vox, axis=0, dtype=np.int64)
    return case_vox, slice_vox


def save_val_nb80_predictions_npz(out_path: Path | str, pred_records: list[dict]) -> Path:
    """Serialize per-case and per-slice Val+NB80 predictions to a compressed .npz bundle (pure NumPy)."""
    if not pred_records:
        raise ValueError("Cannot save empty prediction record list.")

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    n_cases = len(pred_records)
    case_ids = np.asarray([str(r["case_id"]) for r in pred_records])
    is_nb80 = np.asarray([bool(r["is_nb80"]) for r in pred_records], dtype=bool)
    voxel_volume_ml = np.asarray([float(r["voxel_volume_ml"]) for r in pred_records], dtype=np.float64)
    spacing_mm = np.asarray([tuple(r["spacing_mm"]) for r in pred_records], dtype=np.float64)

    ptr = np.zeros(n_cases + 1, dtype=np.int64)
    for idx, rec in enumerate(pred_records):
        z_len = int(np.asarray(rec["y_slice"]).shape[0])
        ptr[idx + 1] = ptr[idx] + z_len

    payload = {
        "label_names": np.asarray(CLS_LABEL_NAMES),
        "case_ids": case_ids,
        "is_nb80": is_nb80,
        "voxel_volume_ml": voxel_volume_ml,
        "spacing_mm": spacing_mm,
        "case_slice_ptr": ptr,
        "y_case": np.stack([np.asarray(r["y_case"], dtype=np.int8) for r in pred_records], axis=0),
        "y_slice": np.concatenate([np.asarray(r["y_slice"], dtype=np.int8) for r in pred_records], axis=0),
        "cls_case_prob": np.stack([np.asarray(r["cls_case_prob"], dtype=np.float32) for r in pred_records], axis=0),
        "cls_slice_prob": np.concatenate([np.asarray(r["cls_slice_prob"], dtype=np.float32) for r in pred_records], axis=0),
        "cls_case_logits": np.stack([np.asarray(r["cls_case_logits"], dtype=np.float32) for r in pred_records], axis=0),
        "cls_slice_logits": np.concatenate([np.asarray(r["cls_slice_logits"], dtype=np.float32) for r in pred_records], axis=0),
        "cls_s1_slice_logits": np.concatenate([np.asarray(r["cls_s1_slice_logits"], dtype=np.float32) for r in pred_records], axis=0),
        "cls_s2_slice_logits": np.concatenate([np.asarray(r["cls_s2_slice_logits"], dtype=np.float32) for r in pred_records], axis=0),
        "dir_a_case_prob": np.stack([np.asarray(r["dir_a_case_prob"], dtype=np.float32) for r in pred_records], axis=0),
        "dir_a_slice_prob": np.concatenate([np.asarray(r["dir_a_slice_prob"], dtype=np.float32) for r in pred_records], axis=0),
        "dir_a_lp256_case_prob": np.stack([np.asarray(r["dir_a_lp256_case_prob"], dtype=np.float32) for r in pred_records], axis=0),
        "dir_a_lp256_slice_prob": np.concatenate([np.asarray(r["dir_a_lp256_slice_prob"], dtype=np.float32) for r in pred_records], axis=0),
        "dir_a_top20_case_prob": np.stack([np.asarray(r["dir_a_top20_case_prob"], dtype=np.float32) for r in pred_records], axis=0),
        "dir_a_top20_slice_prob": np.concatenate([np.asarray(r["dir_a_top20_slice_prob"], dtype=np.float32) for r in pred_records], axis=0),
        "seg_case_voxels": np.stack([np.asarray(r["seg_case_voxels"], dtype=np.int64) for r in pred_records], axis=0),
        "seg_slice_voxels": np.concatenate([np.asarray(r["seg_slice_voxels"], dtype=np.int64) for r in pred_records], axis=0),
        "seg_vote_case_voxels": np.stack([np.asarray(r["seg_vote_case_voxels"], dtype=np.int64) for r in pred_records], axis=0),
        "seg_vote_slice_voxels": np.concatenate([np.asarray(r["seg_vote_slice_voxels"], dtype=np.int64) for r in pred_records], axis=0),
        "seg_slice_max_prob": np.concatenate([np.asarray(r["seg_slice_max_prob"], dtype=np.float32) for r in pred_records], axis=0),
    }

    total_slices = int(ptr[-1])
    for key in ("y_slice", "cls_slice_prob", "cls_slice_logits", "cls_s1_slice_logits", "cls_s2_slice_logits", "dir_a_slice_prob", "dir_a_lp256_slice_prob", "dir_a_top20_slice_prob", "seg_slice_voxels", "seg_vote_slice_voxels", "seg_slice_max_prob"):
        if payload[key].shape != (total_slices, 6):
            raise ValueError(f"Expected {key} shape {(total_slices, 6)}, got {payload[key].shape}")
    for key in ("y_case", "cls_case_prob", "cls_case_logits", "dir_a_case_prob", "dir_a_lp256_case_prob", "dir_a_top20_case_prob", "seg_case_voxels", "seg_vote_case_voxels"):
        if payload[key].shape != (n_cases, 6):
            raise ValueError(f"Expected {key} shape {(n_cases, 6)}, got {payload[key].shape}")

    np.savez_compressed(dest, **payload)
    return dest


def load_val_nb80_predictions_npz(npz_path: Path | str) -> dict[str, np.ndarray]:
    """Load and validate a Val+NB80 prediction .npz bundle into plain NumPy arrays."""
    with np.load(Path(npz_path), allow_pickle=False) as data:
        missing = [k for k in PREDS_NPZ_REQUIRED_KEYS if k not in data.files]
        if missing:
            raise KeyError(f"Missing required keys in {npz_path}: {missing}")
        return {k: data[k] for k in data.files}


def _restore_mask_hw(mask_512: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    if mask_512.shape[1:] == target_hw:
        return mask_512
    from scipy.ndimage import zoom

    factors = (target_hw[0] / mask_512.shape[1], target_hw[1] / mask_512.shape[2])
    slices = [zoom(mask_512[z], factors, order=0).astype(np.uint8) for z in range(mask_512.shape[0])]
    return np.clip(np.stack(slices, axis=0), 0, 5).astype(np.uint8)


def _infer_cls_with_logits(
    s1_model: torch.nn.Module,
    s2_model: torch.nn.Module,
    x_9ch_u8: np.ndarray,
    device: torch.device,
    batch_size: int,
    selected_mode: str,
    selected_agg: str,
    img_mean: torch.Tensor,
    img_std: torch.Tensor,
) -> dict:
    """Run Part 1 (Stage 1 2x TTA + Stage 2 Seq) returning exact probabilities and raw logits."""
    import torch
    from postproc_and_metrics import aggregate_z_scores

    x_tensor = torch.from_numpy(x_9ch_u8)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    feats_list, probs_list, s1_logits_list = [], [], []
    with torch.no_grad():
        for start in range(0, x_tensor.shape[0], batch_size):
            b_u8 = x_tensor[start : start + batch_size].to(device, non_blocking=True)
            b_x = (b_u8.float().div_(255.0) - img_mean) / img_std
            b_flip = torch.flip(b_x, dims=[-1])
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                l1, f1 = s1_model(b_x)
                l2, f2 = s1_model(b_flip)
                probs = 0.5 * (torch.sigmoid(l1) + torch.sigmoid(l2))
                feats = 0.5 * (f1 + f2)
            probs_list.append(probs.float())
            feats_list.append(feats.float())
            s1_logits_list.append(0.5 * (l1.float() + l2.float()))

        s1_probs = torch.cat(probs_list, dim=0)
        s1_feats = torch.cat(feats_list, dim=0)
        s1_logits_np = torch.cat(s1_logits_list, dim=0).cpu().numpy().astype(np.float32)

        if selected_mode == "stage1":
            p_use = s1_probs.cpu().numpy()
            s2_logits_np = np.full_like(s1_logits_np, np.nan, dtype=np.float32)
            sl_logits_np = s1_logits_np
        else:
            z_len = s1_feats.shape[0]
            rel_z = torch.linspace(0.0, 1.0, z_len, device=device).view(1, z_len, 1)
            out_logits, _ = s2_model(s1_feats.unsqueeze(0), s1_probs.unsqueeze(0), rel_z)
            s2_logits_np = out_logits.squeeze(0).float().cpu().numpy().astype(np.float32)
            s2_probs = torch.sigmoid(out_logits).squeeze(0)
            if selected_mode == "stage2":
                p_use = s2_probs.cpu().numpy()
                sl_logits_np = s2_logits_np
            else:
                p_use = (0.5 * (s1_probs + s2_probs)).cpu().numpy()
                sl_logits_np = prob_to_logit(p_use)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    case_p = aggregate_z_scores(p_use, mode=selected_agg)
    return {
        "slice_prob": p_use,
        "case_prob": case_p,
        "slice_logits": sl_logits_np,
        "case_logits": prob_to_logit(case_p),
        "s1_slice_logits": s1_logits_np,
        "s2_slice_logits": s2_logits_np,
        "latency_s": elapsed,
    }


def _infer_seg_fast_dir_a(
    seg_model: torch.nn.Module,
    x_9ch_u8: np.ndarray,
    device: torch.device,
    batch_size: int,
    verify_first_slice: bool = False,
) -> dict:
    """Run 2x TTA SegResNetDS and compute Direction A L_256 / top20 / max_prob directly on device."""
    import torch
    from postproc_and_metrics import spatial_lp_norm, spatial_topk_mean

    x_tensor = torch.from_numpy(x_9ch_u8)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    ich_list, best_sub_list, probs_6cls_list = [], [], []
    lp_chunks, top20_chunks, max_chunks = [], [], []
    seg_order = [CLS_TO_SEG_IDX[c] for c in range(1, 6)]

    with torch.no_grad():
        for b_idx, start in enumerate(range(0, x_tensor.shape[0], batch_size)):
            b_u8 = x_tensor[start : start + batch_size].to(device, non_blocking=True)
            b_x = (b_u8.float().div_(255.0) - 0.5) / 0.5
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = seg_model(b_x)
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
            probs = torch.softmax(logits.float(), dim=1)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits_f = seg_model(torch.flip(b_x, dims=[-1]))
                if isinstance(logits_f, (list, tuple)):
                    logits_f = logits_f[0]
            probs_f = torch.flip(torch.softmax(logits_f.float(), dim=1), dims=[-1])
            probs = 0.5 * (probs + probs_f)

            any_ich = 1.0 - probs[:, 0]
            ich_list.append(any_ich.half().cpu().numpy())
            best_sub_list.append((1 + torch.argmax(probs[:, 1:], dim=1)).to(torch.uint8).cpu().numpy())
            probs_6cls_list.append(probs.half().cpu().numpy())

            # Vectorized float64 L_256, top-20, and pre-threshold max prob over (B, 6, H*W) in Cls canonical order.
            cls_ch = torch.cat([any_ich.unsqueeze(1), probs[:, seg_order]], dim=1).to(torch.float64).clamp(0.0, 1.0)
            flat = cls_ch.flatten(2)
            m = flat.amax(dim=-1)
            scale = m.clamp_min(1e-30).unsqueeze(-1)
            lp = torch.where(
                m > 0.0,
                m * (flat / scale).pow(256.0).sum(dim=-1).pow(1.0 / 256.0),
                torch.zeros_like(m),
            ).clamp(0.0, 1.0)
            top20 = torch.topk(flat, k=min(20, flat.shape[-1]), dim=-1).values.mean(dim=-1)
            lp_np = lp.cpu().numpy()
            top20_np = top20.cpu().numpy()
            max_np = m.cpu().numpy().astype(np.float32)

            if verify_first_slice and b_idx == 0:
                p0_cpu = probs[0].float().cpu().numpy()
                any0 = 1.0 - p0_cpu[0]
                assert abs(float(lp_np[0, 0]) - spatial_lp_norm(any0, 256.0)) < 1e-5
                assert abs(float(top20_np[0, 0]) - spatial_topk_mean(any0, 20)) < 1e-5
                for cls_col, seg_ch in CLS_TO_SEG_IDX.items():
                    diff_lp = abs(float(lp_np[0, cls_col]) - spatial_lp_norm(p0_cpu[seg_ch], 256.0))
                    diff_t20 = abs(float(top20_np[0, cls_col]) - spatial_topk_mean(p0_cpu[seg_ch], 20))
                    assert diff_lp < 1e-5 and diff_t20 < 1e-5, (cls_col, diff_lp, diff_t20)

            lp_chunks.append(lp_np)
            top20_chunks.append(top20_np)
            max_chunks.append(max_np)

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "ich_prob": np.concatenate(ich_list, axis=0),
        "best_sub": np.concatenate(best_sub_list, axis=0),
        "probs_6cls_fp16": np.concatenate(probs_6cls_list, axis=0),
        "slice_lp256": np.concatenate(lp_chunks, axis=0),
        "slice_top20": np.concatenate(top20_chunks, axis=0),
        "slice_max_prob": np.concatenate(max_chunks, axis=0),
        "latency_s": time.perf_counter() - t0,
    }


def _preprocess_normal_nifti(nii_path: Path, cid: str, target_hw: tuple[int, int] = (512, 512)) -> dict:
    """Load an LAS normal CT volume and build 2.5D uint8 stacks + empty ground-truth labels."""
    import nibabel as nib
    from scipy.ndimage import zoom
    from run_step3a_diagnostics import _hu_to_3window_uint8

    img_nii = nib.load(str(nii_path))
    ax = "".join(nib.aff2axcodes(img_nii.affine))
    if ax != "LAS":
        raise ValueError(f"Normal scan {cid} must be LAS oriented, got {ax}")
    spacing_xyz = tuple(float(s) for s in img_nii.header.get_zooms()[:3])
    spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    voxel_vol_mm3 = float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2])

    img_data = np.clip(np.asarray(img_nii.dataobj, dtype=np.float32), -1024.0, 3071.0)
    img_zyx = np.transpose(img_data, (2, 1, 0))
    orig_hw = img_zyx.shape[1:]
    z_len = int(img_zyx.shape[0])

    need_resize = orig_hw != target_hw
    factors = (target_hw[0] / orig_hw[0], target_hw[1] / orig_hw[1])
    x_slices = []
    for z in range(z_len):
        hu_2d = zoom(img_zyx[z], factors, order=1) if need_resize else img_zyx[z]
        x_slices.append(_hu_to_3window_uint8(hu_2d))
    x_3ch = np.stack(x_slices, axis=0)

    slices_9ch = []
    for z in range(z_len):
        zp, zn = max(0, z - 1), min(z_len - 1, z + 1)
        slices_9ch.append(np.concatenate([x_3ch[zp], x_3ch[z], x_3ch[zn]], axis=0))
    x_9ch = np.stack(slices_9ch, axis=0)

    return {
        "case_id": cid,
        "is_normal": True,
        "x_9ch_u8": x_9ch,
        "gt_zyx": None,
        "orig_hw": orig_hw,
        "y_slice": np.zeros((z_len, 6), dtype=np.float32),
        "y_case": np.zeros(6, dtype=int),
        "spacing_zyx": spacing_zyx,
        "voxel_vol_mm3": voxel_vol_mm3,
    }


def main() -> int:
    import nibabel as nib
    import torch
    from monai.networks.nets import SegResNetDS
    from tqdm.auto import tqdm

    from consistency_check import SUBTYPES
    from evaluate_block3 import CaseEvalRecord, evaluate_cohort, find_best_f1_threshold
    from postproc_and_metrics import (
        SEG_CLASS_NAMES,
        aggregate_z_scores,
        claim_edh_sdh_cc_majority_voting,
        claim_whole_class_min_voxel_filter,
        compose_6cls_mask,
    )
    from run_step3a_diagnostics import (
        DEFAULT_RAW_BHSD,
        P1_ZIP,
        P2_ZIP,
        OfficialStage1ResNet34,
        SeuTaoSequenceModel,
        _extract_dir_a_mask_prob,
        infer_classification_case,
        load_split_manifest,
        preprocess_nifti_case,
    )

    parser = argparse.ArgumentParser(description="Evaluate baseline & Direction A on Val + NB80.")
    parser.add_argument("--raw-bhsd-dir", type=Path, default=DEFAULT_RAW_BHSD)
    parser.add_argument("--nb-manifest", type=Path, default=NB_VAL_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--save-preds",
        type=Path,
        default=None,
        help="Optional path to save full per-case/per-slice Val+NB80 predictions (.npz); OFF by default.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with zipfile.ZipFile(P1_ZIP) as z1:
        p1_locked = json.loads(z1.read("locked_thresholds.json").decode("utf-8"))
        s1_state = torch.load(io.BytesIO(z1.read("best_stage1_25d.pth")), map_location=device, weights_only=True)
        s2_state = torch.load(io.BytesIO(z1.read("best_stage2_seq.pth")), map_location=device, weights_only=True)

    with zipfile.ZipFile(P2_ZIP) as z2:
        p2_locked = json.loads(z2.read("locked_seg_postproc.json").decode("utf-8"))
        seg_state = torch.load(io.BytesIO(z2.read("best_segresnet2d_6cls.pth")), map_location=device, weights_only=True)

    s1_model = OfficialStage1ResNet34(in_channels=9, num_classes=6).to(device).eval()
    s1_model.load_state_dict(s1_state, strict=True)
    s2_model = SeuTaoSequenceModel(feat_dim=512, hidden_dim=128, num_classes=6).to(device).eval()
    s2_model.load_state_dict(s2_state, strict=True)
    seg_model = SegResNetDS(
        spatial_dims=2,
        init_filters=32,
        in_channels=9,
        out_channels=6,
        blocks_down=(1, 2, 2, 4, 4),
        norm="BATCH",
        dsdepth=3,
    ).to(device).eval()
    seg_model.load_state_dict(seg_state, strict=True)

    img_mean = torch.tensor([0.485, 0.456, 0.406] * 3, dtype=torch.float32, device=device).view(1, 9, 1, 1)
    img_std = torch.tensor([0.229, 0.224, 0.225] * 3, dtype=torch.float32, device=device).view(1, 9, 1, 1)

    dummy = torch.zeros((2, 9, 512, 512), device=device)
    with torch.no_grad():
        _ = s1_model(dummy)
        _ = seg_model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    val_meta = load_split_manifest("validation")
    with args.nb_manifest.open(encoding="utf-8") as f:
        nb_meta = list(csv.DictReader(f))

    sel_mode = p1_locked["selected_mode"]
    sel_agg = p1_locked["selected_agg"]
    slice_ths = p1_locked["slice_thresholds"]
    case_ths = p1_locked["case_thresholds"]
    base_seg_th = float(p2_locked["best_threshold"])
    base_min_cc = int(p2_locked["best_min_cc_voxels"])

    baseline_records: list[CaseEvalRecord] = []
    dir_a_raw: list[dict] = []
    saved_pred_records: list[dict] = []
    nb_postproc_fp = {
        "th040_cc0": [],
        "th040_cc20_baseline": [],
        "th040_cc20_claim_full": [],
        "th040_mm3_50_voting": [],
    }

    all_inputs = [("val", r) for r in val_meta] + [("nb", r) for r in nb_meta]
    for idx_case, (kind, row) in enumerate(tqdm(all_inputs, desc="Eval Val28 + NB80")):
        if kind == "val":
            cid = row["stem"]
            img_nii = nib.load(str(args.raw_bhsd_dir / "images" / f"{cid}.nii.gz"))
            if "".join(nib.aff2axcodes(img_nii.affine)) != "LAS":
                raise ValueError(f"Val {cid} is not LAS")
            c_data = preprocess_nifti_case(args.raw_bhsd_dir, row)
            c_data["is_normal"] = False
            c_data["orig_hw"] = c_data["gt_zyx"].shape[1:]
        else:
            cid = row["case_id"]
            c_data = _preprocess_normal_nifti(BLOCK3_ROOT / row["rel_image_path"], cid)

        if args.save_preds is not None:
            cls_bundle = _infer_cls_with_logits(
                s1_model, s2_model, c_data["x_9ch_u8"], device, args.batch_size, sel_mode, sel_agg, img_mean, img_std
            )
            p_sl, p_ca, cls_t = cls_bundle["slice_prob"], cls_bundle["case_prob"], cls_bundle["latency_s"]
        else:
            cls_bundle = None
            p_sl, p_ca, cls_t = infer_classification_case(
                s1_model, s2_model, c_data["x_9ch_u8"], device, args.batch_size, sel_mode, sel_agg, img_mean, img_std
            )
        seg_out = _infer_seg_fast_dir_a(
            seg_model, c_data["x_9ch_u8"], device, args.batch_size, verify_first_slice=(idx_case == 0)
        )
        del c_data["x_9ch_u8"]

        mask_512 = compose_6cls_mask(seg_out["ich_prob"], seg_out["best_sub"], base_seg_th, base_min_cc)
        pred_zyx = _restore_mask_hw(mask_512, c_data["orig_hw"])

        cls_any = bool(p_ca[0] >= case_ths["Any_ICH"])
        cls_subs = [SUBTYPES[i] for i in range(5) if p_ca[i + 1] >= case_ths[SUBTYPES[i]]]
        baseline_records.append(
            CaseEvalRecord(
                case_id=cid,
                is_normal=c_data["is_normal"],
                pred_zyx=pred_zyx,
                gt_zyx=c_data["gt_zyx"],
                spacing_zyx=c_data["spacing_zyx"],
                voxel_vol_mm3=c_data["voxel_vol_mm3"],
                y_case=c_data["y_case"],
                cls_case_prob=p_ca,
                cls_any_pred=cls_any,
                cls_subtypes_pred=cls_subs,
                y_slice=c_data["y_slice"],
                cls_slice_prob=p_sl,
                latency_s=cls_t + seg_out["latency_s"],
            )
        )

        # Save Direction A mask-voted & spatial stats (in native resolution for mask).
        mask_vote_512 = claim_edh_sdh_cc_majority_voting(mask_512)
        mask_vote_orig = _restore_mask_hw(mask_vote_512, c_data["orig_hw"])
        sl_mprob_vote = _extract_dir_a_mask_prob(seg_out["probs_6cls_fp16"], seg_out["ich_prob"], mask_vote_512)
        del seg_out["probs_6cls_fp16"]

        ca_lp256_top2 = aggregate_z_scores(seg_out["slice_lp256"], "top2_mean")
        ca_top20_top2 = aggregate_z_scores(seg_out["slice_top20"], "top2_mean")
        ca_mprob_vote_max = aggregate_z_scores(sl_mprob_vote, "max")

        dir_a_raw.append(
            {
                "case_id": cid,
                "is_normal": c_data["is_normal"],
                "mask_vote_zyx": mask_vote_orig,
                "gt_zyx": c_data["gt_zyx"],
                "spacing_zyx": c_data["spacing_zyx"],
                "voxel_vol_mm3": c_data["voxel_vol_mm3"],
                "y_case": c_data["y_case"],
                "y_slice": c_data["y_slice"],
                "sl_lp256": seg_out["slice_lp256"],
                "sl_top20": seg_out["slice_top20"],
                "sl_mprob_vote": sl_mprob_vote,
                "ca_lp256_top2": ca_lp256_top2,
                "ca_top20_top2": ca_top20_top2,
                "ca_mprob_vote_max": ca_mprob_vote_max,
                "latency_s": seg_out["latency_s"],
            }
        )

        if args.save_preds is not None and cls_bundle is not None:
            seg_ca_vox, seg_sl_vox = count_mask_voxels_by_class(pred_zyx)
            vote_ca_vox, vote_sl_vox = count_mask_voxels_by_class(mask_vote_orig)
            saved_pred_records.append(
                {
                    "case_id": cid,
                    "is_nb80": bool(c_data["is_normal"]),
                    "voxel_volume_ml": float(c_data["voxel_vol_mm3"]) / 1000.0,
                    "spacing_mm": c_data["spacing_zyx"],
                    "y_case": c_data["y_case"],
                    "y_slice": c_data["y_slice"],
                    "cls_case_prob": p_ca,
                    "cls_slice_prob": p_sl,
                    "cls_case_logits": cls_bundle["case_logits"],
                    "cls_slice_logits": cls_bundle["slice_logits"],
                    "cls_s1_slice_logits": cls_bundle["s1_slice_logits"],
                    "cls_s2_slice_logits": cls_bundle["s2_slice_logits"],
                    "dir_a_case_prob": ca_mprob_vote_max,
                    "dir_a_slice_prob": sl_mprob_vote,
                    "dir_a_lp256_case_prob": ca_lp256_top2,
                    "dir_a_lp256_slice_prob": seg_out["slice_lp256"],
                    "dir_a_top20_case_prob": ca_top20_top2,
                    "dir_a_top20_slice_prob": seg_out["slice_top20"],
                    "seg_case_voxels": seg_ca_vox,
                    "seg_slice_voxels": seg_sl_vox,
                    "seg_vote_case_voxels": vote_ca_vox,
                    "seg_vote_slice_voxels": vote_sl_vox,
                    "seg_slice_max_prob": seg_out["slice_max_prob"],
                }
            )

        if c_data["is_normal"]:
            vox_mm3 = c_data["voxel_vol_mm3"]
            m_cc0 = _restore_mask_hw(compose_6cls_mask(seg_out["ich_prob"], seg_out["best_sub"], base_seg_th, 0), c_data["orig_hw"])
            m_full = claim_whole_class_min_voxel_filter(mask_vote_orig, 25, (1, 4, 5))
            m_mm50_512 = claim_edh_sdh_cc_majority_voting(
                compose_6cls_mask(
                    seg_out["ich_prob"], seg_out["best_sub"], base_seg_th, min_cc_voxels=0, min_cc_mm3=50.0, voxel_vol_mm3=vox_mm3
                )
            )
            m_mm50 = _restore_mask_hw(m_mm50_512, c_data["orig_hw"])
            for k_name, m_arr in [
                ("th040_cc0", m_cc0),
                ("th040_cc20_baseline", pred_zyx),
                ("th040_cc20_claim_full", m_full),
                ("th040_mm3_50_voting", m_mm50),
            ]:
                nb_postproc_fp[k_name].append(float(np.count_nonzero(m_arr > 0) * vox_mm3 / 1000.0))

    peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else None

    # 1. Baseline 2-Branch evaluation.
    baseline_rep = evaluate_cohort(
        baseline_records,
        case_thresholds=case_ths,
        slice_thresholds=slice_ths,
        peak_vram_gb=peak_vram,
        model_name="baseline_2branch_resnet34_segresnetds",
        model_version="v1.0",
    )

    # 2. Direction A evaluations (pure Seg -> Cls, 0 extra Cls model latency!).
    # 2a. Mask-derived probability (>0 iff mask contains subtype -> 0% conflict!).
    mask_gt0_records = []
    for item in dir_a_raw:
        ca_p = item["ca_mprob_vote_max"]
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
                cls_case_prob=ca_p,
                cls_any_pred=c_any,
                cls_subtypes_pred=c_subs,
                y_slice=item["y_slice"],
                cls_slice_prob=item["sl_mprob_vote"],
                latency_s=item["latency_s"],
            )
        )
    gt0_ths = {k: 1e-9 for k in CLS_LABEL_NAMES}
    dir_a_mask_gt0_rep = evaluate_cohort(
        mask_gt0_records,
        case_thresholds=gt0_ths,
        slice_thresholds=gt0_ths,
        peak_vram_gb=peak_vram,
        model_name="direction_a_seg_mask_gt0",
        model_version="v1.0",
    )

    # 2b. Spatial L_256 top2_mean with F1-optimal thresholds across the 108 Val+NB80 cohort.
    y_ca_all = np.stack([item["y_case"] for item in dir_a_raw], axis=0)
    lp_ca_all = np.stack([item["ca_lp256_top2"] for item in dir_a_raw], axis=0)
    y_sl_all = np.concatenate([item["y_slice"] for item in dir_a_raw], axis=0)
    lp_sl_all = np.concatenate([item["sl_lp256"] for item in dir_a_raw], axis=0)
    lp_ca_ths = {lbl: find_best_f1_threshold(y_ca_all[:, i], lp_ca_all[:, i])["threshold"] for i, lbl in enumerate(CLS_LABEL_NAMES)}
    lp_sl_ths = {lbl: find_best_f1_threshold(y_sl_all[:, i], lp_sl_all[:, i])["threshold"] for i, lbl in enumerate(CLS_LABEL_NAMES)}

    lp256_records = []
    for item in dir_a_raw:
        ca_p = item["ca_lp256_top2"]
        c_any = bool(ca_p[0] >= lp_ca_ths["Any_ICH"])
        c_subs = [SUBTYPES[i] for i in range(5) if ca_p[i + 1] >= lp_ca_ths[SUBTYPES[i]]]
        lp256_records.append(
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
    dir_a_lp256_rep = evaluate_cohort(
        lp256_records,
        case_thresholds=lp_ca_ths,
        slice_thresholds=lp_sl_ths,
        peak_vram_gb=peak_vram,
        model_name="direction_a_lp256_top2",
        model_version="v1.0",
    )

    # Normal-scan FP sensitivity table across Seg post-processing variants.
    nb_fp_summary = {}
    for k_name, vols in nb_postproc_fp.items():
        arr = np.asarray(vols, dtype=np.float64)
        n = arr.size
        nb_fp_summary[k_name] = {
            "num_cases": int(n),
            "clean_zero_count": int(np.sum(arr == 0.0)),
            "seg_specificity": round(float(np.mean(arr == 0.0)), 6),
            "lt_01ml_rate": round(float(np.mean(arr < 0.1)), 6),
            "lt_05ml_rate": round(float(np.mean(arr < 0.5)), 6),
            "fp_mean_ml": round(float(np.mean(arr)), 6),
            "fp_median_ml": round(float(np.median(arr)), 6),
            "fp_p95_ml": round(float(np.percentile(arr, 95)), 6),
            "fp_max_ml": round(float(np.max(arr)), 6),
        }

    out_payload = {
        "cohort": {
            "diseased_source": "manifests/splits/validation.csv (28 cases)",
            "normal_source": "manifests/splits/nb_val_manifest.csv (80 unique normal patients)",
            "total_cases": len(baseline_records),
            "device": str(device),
        },
        "baseline_2branch": baseline_rep,
        "direction_a_mask_gt0": dir_a_mask_gt0_rep,
        "direction_a_lp256_top2_val_opt": dir_a_lp256_rep,
        "nb_val_seg_postproc_fp_ablation": nb_fp_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    if args.save_preds is not None:
        saved_path = save_val_nb80_predictions_npz(args.save_preds, saved_pred_records)
        print(f"Wrote {saved_path} ({len(saved_pred_records)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
