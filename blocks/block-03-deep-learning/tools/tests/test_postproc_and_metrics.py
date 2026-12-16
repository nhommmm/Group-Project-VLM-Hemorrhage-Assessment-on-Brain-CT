"""Unit tests for tools/src/postproc_and_metrics.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from postproc_and_metrics import (  # noqa: E402
    adaptive_small_lesion_postproc,
    aggregate_z_scores,
    claim_edh_sdh_cc_majority_voting,
    claim_whole_class_min_voxel_filter,
    compose_6cls_mask,
    compute_3d_dice,
    compute_hd95_mm,
    compute_nsd_mm,
    compute_rvd,
    postprocess_fg_3d_cc,
    safe_auprc,
    safe_auroc,
    spatial_lp_norm,
    spatial_topk_mean,
    weighted_multilabel_logloss,
)


def test_dice_hd95_and_nsd_edge_and_shift_cases():
    gt = np.zeros((10, 40, 40), dtype=np.uint8)
    gt[3:6, 10:20, 10:12] = 1
    empty = np.zeros_like(gt)

    assert compute_3d_dice(gt, gt) == 1.0
    assert compute_3d_dice(empty, empty) == 1.0
    assert compute_3d_dice(empty, gt) == 0.0

    assert compute_hd95_mm(empty, empty, (5.0, 0.5, 0.5)) == 0.0
    assert compute_hd95_mm(empty, gt, (5.0, 0.5, 0.5)) is None
    assert compute_hd95_mm(gt, gt, (5.0, 0.5, 0.5)) == 0.0

    assert compute_nsd_mm(gt, gt, (5.0, 0.5, 0.5), tolerance_mm=2.0) == 1.0
    assert compute_nsd_mm(empty, empty, (5.0, 0.5, 0.5), tolerance_mm=2.0) == 1.0
    assert compute_nsd_mm(empty, gt, (5.0, 0.5, 0.5), tolerance_mm=2.0) == 0.0

    # Shift by 3 px in X (3 * 0.5 = 1.5 mm <= 2.0 mm): all surface points within tolerance -> 1.0.
    pred_within = np.zeros_like(gt)
    pred_within[3:6, 10:20, 13:15] = 1
    assert compute_nsd_mm(pred_within, gt, (5.0, 0.5, 0.5), tolerance_mm=2.0) == 1.0

    # Shift by 10 px in X (min surface gap 8 * 0.5 = 4.0 mm > 2.0 mm): NSD -> 0.0.
    pred_far = np.zeros_like(gt)
    pred_far[3:6, 10:20, 20:22] = 1
    assert compute_nsd_mm(pred_far, gt, (5.0, 0.5, 0.5), tolerance_mm=2.0) == 0.0


def test_rvd_and_classification_metrics():
    u_rvd, s_rvd = compute_rvd(8.0, 10.0)
    assert u_rvd == pytest.approx(0.2)
    assert s_rvd == pytest.approx(-0.2)
    assert compute_rvd(5.0, 0.0) == (None, None)

    assert safe_auroc([1, 1, 1], [0.9, 0.8, 0.7]) is None
    assert safe_auprc([1, 1, 1], [0.9, 0.8, 0.7]) is None
    assert safe_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert safe_auprc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0

    y_true = np.array([[1, 1, 0, 0, 0, 0]], dtype=np.float64)
    y_prob = np.array([[0.9, 0.8, 0.1, 0.1, 0.1, 0.1]], dtype=np.float64)
    loss = weighted_multilabel_logloss(y_true, y_prob)
    expected = (2.0 * (-np.log(0.9)) + (-np.log(0.8)) + 4.0 * (-np.log(0.9))) / 7.0
    assert loss == pytest.approx(expected, rel=1e-6)


def test_claim_edh_sdh_cc_majority_voting_preserves_disjoint_and_other_classes():
    mask = np.zeros((4, 10, 10), dtype=np.uint8)
    # Mixed component 1 (6-connected): 6 SDH (class 5) + 2 EDH (class 1) -> becomes all 5.
    mask[1, 1:3, 1:4] = 5
    mask[1, 1:3, 4:5] = 1
    # Separate spatial component: pure EDH (class 1) -> must stay 1.
    mask[1, 7:9, 7:9] = 1
    # Adjacent IPH (class 2) -> must stay untouched even if touching SDH.
    mask[1, 1:3, 0:1] = 2

    out = claim_edh_sdh_cc_majority_voting(mask)
    assert np.all(out[1, 1:3, 1:5] == 5)
    assert np.all(out[1, 7:9, 7:9] == 1)
    assert np.all(out[1, 1:3, 0:1] == 2)
    # Ensure input was not mutated in place.
    assert np.all(mask[1, 1:3, 4:5] == 1)


def test_claim_whole_class_min_voxel_filter():
    mask = np.zeros((2, 10, 10), dtype=np.uint8)
    mask[0, 0:2, 0:5] = 1  # 10 EDH voxels (<25) -> removed
    mask[0, 3:5, 0:5] = 2  # 10 IPH voxels (<25, not target class) -> preserved
    mask[1, 0:5, 0:6] = 5  # 30 SDH voxels (>=25) -> preserved

    out = claim_whole_class_min_voxel_filter(mask, min_voxels=25, target_classes=(1, 4, 5))
    assert np.count_nonzero(out == 1) == 0
    assert np.count_nonzero(out == 2) == 10
    assert np.count_nonzero(out == 5) == 30


def test_cc_filter_and_adaptive_fallback():
    fg = np.zeros((3, 10, 10), dtype=np.uint8)
    fg[0, 0:2, 0:3] = 1  # 6 voxels
    fg[2, 5:8, 5:9] = 1  # 12 voxels
    kept = postprocess_fg_3d_cc(fg, min_cc_voxels=10)
    assert np.count_nonzero(kept) == 12

    kept_mm3 = postprocess_fg_3d_cc(fg, min_cc_mm3=20.0, voxel_vol_mm3=2.0)
    assert np.count_nonzero(kept_mm3) == 12  # 6*2=12 < 20, 12*2=24 >= 20

    # Case 1: primary threshold passes -> fallback NOT triggered, existing voxels untouched.
    ich_prob = np.zeros((3, 10, 10), dtype=np.float32)
    ich_prob[0, 0:5, 0:5] = 0.50  # 25 voxels >= min_cc 20
    ich_prob[1, 7:9, 7:10] = 0.30  # 6 voxels only above fallback th
    best_sub = np.full((3, 10, 10), 2, dtype=np.uint8)

    mask_p, used_fb_p = adaptive_small_lesion_postproc(ich_prob, best_sub, base_th=0.40, base_min_cc=20)
    assert not used_fb_p
    assert np.count_nonzero(mask_p) == 25

    # Case 2: primary mask empty -> fallback recovers small lesion.
    ich_small = np.zeros((3, 10, 10), dtype=np.float32)
    ich_small[1, 7:9, 7:10] = 0.30  # 6 voxels
    mask_f, used_fb_f = adaptive_small_lesion_postproc(
        ich_small, best_sub, base_th=0.40, base_min_cc=20, fallback_th=0.25, fallback_min_cc=5
    )
    assert used_fb_f
    assert np.count_nonzero(mask_f) == 6
    assert np.array_equal(mask_f, compose_6cls_mask(ich_small, best_sub, threshold=0.25, min_cc_voxels=5))


def test_direction_a_spatial_aggregators():
    prob_high = np.zeros((512, 512), dtype=np.float32)
    prob_high[10, 10] = 0.99
    prob_high[20, 20:39] = 0.50
    lp = spatial_lp_norm(prob_high, p=256.0)
    assert np.isfinite(lp) and 0.99 <= lp <= 1.0
    assert spatial_topk_mean(prob_high, k=20) == pytest.approx((0.99 + 19 * 0.50) / 20.0, rel=1e-5)

    # Dense near-1.0 region previously exceeded 1.0 (e.g. 4096^(1/256) ~= 1.033); must be clipped to [0, 1].
    prob_dense = np.full((64, 64), 0.9999, dtype=np.float32)
    lp_dense = spatial_lp_norm(prob_dense, p=256.0)
    assert np.isfinite(lp_dense) and 0.0 <= lp_dense <= 1.0
    assert lp_dense == pytest.approx(1.0)

    prob_tiny = np.full((64, 64), 1e-5, dtype=np.float32)
    lp_tiny = spatial_lp_norm(prob_tiny, p=256.0)
    assert np.isfinite(lp_tiny) and 1e-5 <= lp_tiny <= 1.0

    assert spatial_lp_norm(np.zeros((16, 16), dtype=np.float32), p=256.0) == 0.0

    slice_scores = np.array([[0.1, 0.2], [0.9, 0.3], [0.5, 0.7]], dtype=np.float64)
    assert np.allclose(aggregate_z_scores(slice_scores, "max"), [0.9, 0.7])
    assert np.allclose(aggregate_z_scores(slice_scores, "top2_mean"), [0.7, 0.5])
