"""Reusable segmentation/classification metrics, post-processing, and Seg-to-Cls extractors."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    generate_binary_structure,
    label,
)
from sklearn.metrics import average_precision_score, roc_auc_score

SEG_CLASS_NAMES: dict[int, str] = {
    1: "EDH",
    2: "IPH",
    3: "IVH",
    4: "SAH",
    5: "SDH",
}

CLS_LABEL_NAMES: tuple[str, ...] = ("Any_ICH", "EDH", "SDH", "SAH", "IPH", "IVH")

# Maps BHSD/Seg channel 1..5 to canonical Cls column 1..5 (Any_ICH=0 maps to 1 - P(bg)).
SEG_TO_CLS_IDX: dict[int, int] = {
    1: 1,  # EDH
    5: 2,  # SDH
    4: 3,  # SAH
    2: 4,  # IPH
    3: 5,  # IVH
}

# Maps canonical Cls column 1..5 to BHSD/Seg channel 1..5.
CLS_TO_SEG_IDX: dict[int, int] = {v: k for k, v in SEG_TO_CLS_IDX.items()}


def compute_3d_dice(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """Compute binary 3D Sorensen-Dice coefficient; returns 1.0 if both masks are empty."""
    p = pred_bin > 0
    g = gt_bin > 0
    p_sum = int(np.count_nonzero(p))
    g_sum = int(np.count_nonzero(g))
    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0
    inter = int(np.count_nonzero(p & g))
    return float(2.0 * inter / (p_sum + g_sum))


def _extract_surface_voxels(mask_bin: np.ndarray, connectivity: int = 26) -> np.ndarray:
    """Extract surface voxels using 26-connected or 6-connected binary erosion."""
    if not np.any(mask_bin):
        return mask_bin
    if connectivity == 26:
        struct = np.ones((3, 3, 3), dtype=bool)
    elif connectivity == 6:
        struct = generate_binary_structure(3, 1)
    else:
        raise ValueError(f"Unsupported connectivity={connectivity}; expected 6 or 26")
    border = mask_bin ^ binary_erosion(mask_bin, structure=struct, border_value=0)
    return border if np.any(border) else mask_bin


def _crop_surface_pair(
    p_border: np.ndarray,
    g_border: np.ndarray,
    pad_voxels: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop two surface masks to their joint bounding box plus padding."""
    coords = np.argwhere(p_border | g_border)
    mins = np.maximum(coords.min(axis=0) - pad_voxels, 0)
    maxs = np.minimum(coords.max(axis=0) + pad_voxels + 1, p_border.shape)
    sl = tuple(slice(int(mins[i]), int(maxs[i])) for i in range(3))
    return p_border[sl], g_border[sl]


def compute_hd95_mm(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    spacing_zyx_mm: tuple[float, float, float],
) -> float | None:
    """Compute 95th-percentile Hausdorff Distance (mm) on (Z, Y, X) masks; None if one empty."""
    p = pred_bin > 0
    g = gt_bin > 0
    p_any = bool(np.any(p))
    g_any = bool(np.any(g))
    if not p_any and not g_any:
        return 0.0
    if p_any != g_any:
        return None

    # Use 26-connected erosion inside cropped joint bounds to match baseline notebook HD95.
    p_b = _extract_surface_voxels(p, connectivity=26)
    g_b = _extract_surface_voxels(g, connectivity=26)
    p_sub, g_sub = _crop_surface_pair(p_b, g_b, pad_voxels=1)

    dt_g = distance_transform_edt(~g_sub, sampling=spacing_zyx_mm)
    dt_p = distance_transform_edt(~p_sub, sampling=spacing_zyx_mm)
    dists = np.concatenate([dt_g[p_sub], dt_p[g_sub]])
    return float(np.percentile(dists, 95))


def compute_nsd_mm(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    spacing_zyx_mm: tuple[float, float, float],
    tolerance_mm: float = 2.0,
) -> float:
    """Compute symmetric Normalized Surface Dice within physical tolerance_mm."""
    if tolerance_mm < 0:
        raise ValueError(f"tolerance_mm must be >= 0, got {tolerance_mm}")
    p = pred_bin > 0
    g = gt_bin > 0
    p_any = bool(np.any(p))
    g_any = bool(np.any(g))
    if not p_any and not g_any:
        return 1.0
    if p_any != g_any:
        return 0.0

    p_b = _extract_surface_voxels(p, connectivity=6)
    g_b = _extract_surface_voxels(g, connectivity=6)
    min_sp = max(min(float(s) for s in spacing_zyx_mm), 1e-4)
    pad = int(math.ceil(tolerance_mm / min_sp)) + 2
    p_sub, g_sub = _crop_surface_pair(p_b, g_b, pad_voxels=pad)

    dt_g = distance_transform_edt(~g_sub, sampling=spacing_zyx_mm)
    dt_p = distance_transform_edt(~p_sub, sampling=spacing_zyx_mm)
    n_p = int(np.count_nonzero(p_sub))
    n_g = int(np.count_nonzero(g_sub))
    tp_p = int(np.count_nonzero(dt_g[p_sub] <= tolerance_mm))
    tp_g = int(np.count_nonzero(dt_p[g_sub] <= tolerance_mm))
    return float((tp_p + tp_g) / (n_p + n_g))


def compute_rvd(pred_vol_ml: float, gt_vol_ml: float) -> tuple[float | None, float | None]:
    """Return (unsigned_rvd, signed_rvd), or (None, None) when gt_vol_ml <= 0."""
    if gt_vol_ml <= 0.0:
        return None, None
    diff = float(pred_vol_ml) - float(gt_vol_ml)
    return float(abs(diff) / gt_vol_ml), float(diff / gt_vol_ml)


def safe_auroc(y_true: np.ndarray | Iterable[int], y_score: np.ndarray | Iterable[float]) -> float | None:
    """Compute AUROC, returning None when only one class is present."""
    yt = np.asarray(list(y_true))
    if len(np.unique(yt)) < 2:
        return None
    return float(roc_auc_score(yt, np.asarray(list(y_score), dtype=np.float64)))


def safe_auprc(y_true: np.ndarray | Iterable[int], y_score: np.ndarray | Iterable[float]) -> float | None:
    """Compute Average Precision (AUPRC), returning None when only one class is present."""
    yt = np.asarray(list(y_true))
    if len(np.unique(yt)) < 2:
        return None
    return float(average_precision_score(yt, np.asarray(list(y_score), dtype=np.float64)))


def weighted_multilabel_logloss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    weights: tuple[float, ...] = (2.0, 1.0, 1.0, 1.0, 1.0, 1.0),
) -> float:
    """Compute RSNA 2019 weighted multi-label binary cross-entropy loss."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    w = np.asarray(weights, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 2 or yt.shape[1] != len(w):
        raise ValueError(f"Expected shape (N, {len(w)}), got y_true={yt.shape}, y_prob={yp.shape}")
    bce = -(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp))
    return float(np.mean(np.sum(bce * w, axis=1) / np.sum(w)))


def postprocess_fg_3d_cc(
    fg_bin: np.ndarray,
    min_cc_voxels: int = 0,
    min_cc_mm3: float = 0.0,
    voxel_vol_mm3: float = 1.0,
) -> np.ndarray:
    """Filter 26-connected 3D foreground components below voxel or mm^3 thresholds."""
    bin_vol = (fg_bin > 0).astype(np.uint8)
    if (min_cc_voxels <= 0 and min_cc_mm3 <= 0.0) or int(np.count_nonzero(bin_vol)) == 0:
        return bin_vol
    labeled, num_feat = label(bin_vol, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if num_feat > 0:
        counts = np.bincount(labeled.ravel())
        remove_mask = np.zeros_like(counts, dtype=bool)
        if min_cc_voxels > 0:
            remove_mask |= counts < min_cc_voxels
        if min_cc_mm3 > 0.0:
            remove_mask |= (counts.astype(np.float64) * float(voxel_vol_mm3)) < float(min_cc_mm3)
        remove_mask[0] = False
        bin_vol[remove_mask[labeled]] = 0
    return bin_vol


def compose_6cls_mask(
    ich_prob: np.ndarray,
    best_sub: np.ndarray,
    threshold: float = 0.40,
    min_cc_voxels: int = 20,
    min_cc_mm3: float = 0.0,
    voxel_vol_mm3: float = 1.0,
) -> np.ndarray:
    """Threshold foreground ICH probability, filter small 3D components, and assign subtype labels."""
    fg = postprocess_fg_3d_cc(
        ich_prob >= threshold,
        min_cc_voxels=min_cc_voxels,
        min_cc_mm3=min_cc_mm3,
        voxel_vol_mm3=voxel_vol_mm3,
    )
    return np.where(fg > 0, best_sub, 0).astype(np.uint8)


def claim_edh_sdh_cc_majority_voting(mask_6cls: np.ndarray) -> np.ndarray:
    """Resolve EDH (1) vs SDH (5) conflicts inside shared 6-connected components via majority vote."""
    seg = np.array(mask_6cls, dtype=np.uint8, copy=True)
    has_edh = bool(np.any(seg == 1))
    has_sdh = bool(np.any(seg == 5))
    if not (has_edh and has_sdh):
        return seg

    union_mask = (seg == 1) | (seg == 5)
    # Match CLAIM submission.py default 6-connectivity in scipy.ndimage.label.
    labeled, num_features = label(union_mask)
    for comp_id in range(1, num_features + 1):
        comp = labeled == comp_id
        vals, counts = np.unique(seg[comp], return_counts=True)
        has_1 = 1 in vals
        has_5 = 5 in vals
        if has_1 and has_5:
            majority_class = int(vals[int(np.argmax(counts))])
            seg[comp] = majority_class
    return seg


def claim_whole_class_min_voxel_filter(
    mask_6cls: np.ndarray,
    min_voxels: int = 25,
    target_classes: tuple[int, ...] = (1, 4, 5),
) -> np.ndarray:
    """Zero out target classes whose whole-volume voxel count is strictly between 1 and min_voxels."""
    seg = np.array(mask_6cls, dtype=np.uint8, copy=True)
    for cls_id in target_classes:
        cnt = int(np.count_nonzero(seg == cls_id))
        if 0 < cnt < min_voxels:
            seg[seg == cls_id] = 0
    return seg


def adaptive_small_lesion_postproc(
    ich_prob: np.ndarray,
    best_sub: np.ndarray,
    base_th: float = 0.40,
    base_min_cc: int = 20,
    fallback_th: float = 0.25,
    fallback_min_cc: int = 5,
    voxel_vol_mm3: float = 1.0,
) -> tuple[np.ndarray, bool]:
    """Apply primary threshold; fall back to lower threshold only when primary mask is empty."""
    primary = compose_6cls_mask(
        ich_prob,
        best_sub,
        threshold=base_th,
        min_cc_voxels=base_min_cc,
        voxel_vol_mm3=voxel_vol_mm3,
    )
    if int(np.count_nonzero(primary)) > 0:
        return primary, False
    fallback = compose_6cls_mask(
        ich_prob,
        best_sub,
        threshold=fallback_th,
        min_cc_voxels=fallback_min_cc,
        voxel_vol_mm3=voxel_vol_mm3,
    )
    return fallback, True


def spatial_lp_norm(prob_2d: np.ndarray, p: float = 256.0) -> float:
    """Compute numerically stable PatchFCN L_p norm (sum prob^p)^(1/p), clipped to [0.0, 1.0].

    Note: Because clipped L_256 can saturate at 1.0 on large lesions, OOF logit-space gating
    must use dir_a_top20 rather than dir_a_lp256.
    """
    if prob_2d.size == 0:
        return 0.0
    clipped = np.clip(prob_2d.astype(np.float64, copy=False), 0.0, 1.0)
    m = float(np.max(clipped))
    if m <= 0.0:
        return 0.0
    scaled = clipped / m
    val = m * (np.sum(np.power(scaled, p)) ** (1.0 / float(p)))
    return float(np.clip(val, 0.0, 1.0))


def spatial_topk_mean(prob_2d: np.ndarray, k: int = 20) -> float:
    """Compute mean of the top-k highest pixel probabilities in a 2D slice map."""
    flat = prob_2d.ravel()
    if flat.size == 0 or k <= 0:
        return 0.0
    k_eff = min(int(k), int(flat.size))
    top_vals = np.partition(flat, -k_eff)[-k_eff:]
    return float(np.mean(top_vals, dtype=np.float64))


def aggregate_z_scores(slice_scores: np.ndarray, mode: str = "max") -> np.ndarray:
    """Aggregate (Z, C) slice scores into (C,) case scores via max or top2_mean."""
    arr = np.asarray(slice_scores, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
        squeeze = True
    else:
        squeeze = False
    if mode == "max":
        out = np.max(arr, axis=0)
    elif mode == "top2_mean":
        k = min(2, arr.shape[0])
        out = np.mean(np.sort(arr, axis=0)[-k:, :], axis=0)
    else:
        raise ValueError(f"Unsupported aggregation mode: {mode}")
    return out[0] if squeeze else out
