"""Unit tests for P4 Multi-task channel mapping, FixedConsistencyLoss, and architecture.

Pure-NumPy mapping & pooling tests always execute locally (0 torch/monai needed).
PyTorch/MONAI tests use pytest.importorskip so local CPU runs stay clean (0 ERROR)
while Colab Pro GPU smoke tests exercise the full PyTorch/MONAI stack.
"""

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

from model_multitask_p4 import (  # noqa: E402
    CLS_LABEL_NAMES,
    SEG_CHANNEL_NAMES,
    SEG_TO_CLS_LABEL_MAP,
    SEG_TO_CLS_SUBTYPE_IDX,
    mask_to_slice_cls_targets_np,
    pool_seg_probs_to_slice_cls_np,
    reorder_seg_probs_to_cls_np,
)
from train_p4_multitask_tier1 import (  # noqa: E402
    compute_p4_selection_score,
    extract_p4_val_summary_metrics,
)


def test_seg_to_cls_subtype_idx_and_sdh_never_leaks_to_iph_np() -> None:
    """Seg channel 5 (SDH) must map strictly to Cls column 2 (SDH), never column 4 (IPH)."""
    assert SEG_CHANNEL_NAMES == ("Background", "EDH", "IPH", "IVH", "SAH", "SDH")
    assert CLS_LABEL_NAMES == ("Any_ICH", "EDH", "SDH", "SAH", "IPH", "IVH")
    assert SEG_TO_CLS_SUBTYPE_IDX == [1, 5, 4, 2, 3]

    # Build fake softmax tensor with ONLY SDH active at Seg channel 5.
    seg_probs = np.zeros((1, 6, 8, 8), dtype=np.float32)
    seg_probs[0, 0, :, :] = 1.0  # background everywhere
    seg_probs[0, 0, 2:4, 2:4] = 0.05
    seg_probs[0, 5, 2:4, 2:4] = 0.95  # SDH only (4 pixels)

    cls_maps = reorder_seg_probs_to_cls_np(seg_probs)
    assert cls_maps.shape == (1, 6, 8, 8)
    # Any_ICH (col 0) and SDH (col 2) must equal 0.95 on the 2x2 lesion; IPH (col 4) must be 0.
    assert np.isclose(cls_maps[0, 0, 2, 2], 0.95, atol=1e-6)
    assert np.isclose(cls_maps[0, 2, 2, 2], 0.95, atol=1e-6)
    assert np.allclose(cls_maps[0, 1], 0.0)  # EDH
    assert np.allclose(cls_maps[0, 3], 0.0)  # SAH
    assert np.allclose(cls_maps[0, 4], 0.0)  # IPH (must NEVER match SDH!)
    assert np.allclose(cls_maps[0, 5], 0.0)  # IVH

    # Verify every single Seg subtype code 1..5 maps to its exact canonical Cls column.
    expected_map = {1: 1, 2: 4, 3: 5, 4: 3, 5: 2}
    assert SEG_TO_CLS_LABEL_MAP == expected_map
    for seg_ch, expected_cls_col in expected_map.items():
        mask = np.zeros((1, 8, 8), dtype=np.uint8)
        mask[0, 1, 1] = seg_ch
        tgt = mask_to_slice_cls_targets_np(mask)
        assert tgt[0, 0] == 1.0
        assert tgt[0, expected_cls_col] == 1.0
        for col in range(1, 6):
            if col != expected_cls_col:
                assert tgt[0, col] == 0.0


def test_pool_seg_probs_topk_and_lse_small_lesion_and_clean_nb_np() -> None:
    """Top-12 pooling must preserve small-lesion signal (<20px) and stay 0 on normal NB slices."""
    # Batch of 2 slices: slice 0 has a small 12-pixel SDH lesion; slice 1 is completely clean NB.
    seg_probs = np.zeros((2, 6, 64, 64), dtype=np.float32)
    seg_probs[:, 0, :, :] = 1.0
    seg_probs[0, 0, 10:13, 10:14] = 0.05  # 3x4 = 12 pixels
    seg_probs[0, 5, 10:13, 10:14] = 0.95  # SDH channel 5

    p_topk = pool_seg_probs_to_slice_cls_np(seg_probs, pool_mode="topk", topk=12)
    assert p_topk.shape == (2, 6)
    # Slice 0: exact 12-pixel lesion gets un-diluted 0.95 on Any_ICH (0) and SDH (2).
    assert np.isclose(p_topk[0, 0], 0.95, atol=1e-5)
    assert np.isclose(p_topk[0, 2], 0.95, atol=1e-5)
    assert np.isclose(p_topk[0, 4], 0.0, atol=1e-6)  # IPH remains 0
    # Slice 1 (NB): strictly 0.0 across all 6 columns.
    assert np.allclose(p_topk[1], 0.0, atol=1e-6)

    p_lse = pool_seg_probs_to_slice_cls_np(seg_probs, pool_mode="lse", lse_temp=50.0)
    assert p_lse.shape == (2, 6)
    assert np.all((p_lse >= 0.0) & (p_lse <= 1.0))
    assert p_lse[0, 2] > 0.75  # strong SDH signal preserved even on 64x64
    assert np.isclose(p_lse[0, 4], 0.0, atol=1e-6)  # IPH remains 0
    assert np.allclose(p_lse[1], 0.0, atol=1e-6)  # clean NB slice remains 0

    # Pure-Python selection score & evaluate_cohort key-extraction sanity check.
    s_high_nb = compute_p4_selection_score(0.60, 0.95, 0.95, 0.96)
    s_low_nb = compute_p4_selection_score(0.60, 0.10, 0.95, 0.96)
    assert s_high_nb > s_low_nb

    fake_eval_rep = {
        "group_a_whole_ich": {
            "diseased": {"dice": {"mean": 0.612}},
            "normal_scans": {"seg_any_ich_specificity": 0.95},
        },
        "group_c_classification": {
            "case_level": {"Any_ICH": {"specificity": 0.925, "auroc": 0.961}},
        },
    }
    parsed = extract_p4_val_summary_metrics(fake_eval_rep)
    assert parsed["whole_dice"] == pytest.approx(0.612)
    assert parsed["nb_seg_spec"] == pytest.approx(0.95)
    assert parsed["nb_cls_spec"] == pytest.approx(0.925)
    assert parsed["any_auroc"] == pytest.approx(0.961)


def test_sdh_channel5_maps_to_cls_col2_torch_and_consistency_loss() -> None:
    """PyTorch check: Seg SDH (ch 5) matches Cls SDH (col 2), penalizes mismatch with IPH (col 4)."""
    torch = pytest.importorskip("torch")
    from model_multitask_p4 import (
        FixedConsistencyLoss,
        pool_seg_probs_to_slice_cls_torch,
        seg_probs_to_cls_order_torch,
    )

    seg_logits = torch.full((1, 6, 16, 16), -20.0)
    seg_logits[:, 0] = 10.0  # background everywhere
    seg_logits[:, 0, 2:5, 2:6] = -10.0
    seg_logits[:, 5, 2:5, 2:6] = 10.0  # 12 pixels of SDH (ch 5)

    seg_probs = torch.softmax(seg_logits, dim=1)
    reordered = seg_probs_to_cls_order_torch(seg_probs)
    pooled_t = pool_seg_probs_to_slice_cls_torch(seg_probs, pool_mode="topk", topk=12)
    pooled_np = pool_seg_probs_to_slice_cls_np(seg_probs.numpy(), pool_mode="topk", topk=12)

    assert reordered.shape == (1, 6, 16, 16)
    assert np.allclose(pooled_t.numpy(), pooled_np, atol=1e-5)
    assert float(pooled_t[0, 0]) > 0.99  # Any_ICH
    assert float(pooled_t[0, 2]) > 0.99  # SDH
    assert float(pooled_t[0, 4]) < 1e-4  # IPH must stay ~0

    loss_fn = FixedConsistencyLoss(pool_mode="topk", topk=12, metric="jsd")
    cls_correct_sdh = torch.tensor([[10.0, -10.0, 10.0, -10.0, -10.0, -10.0]])  # Any + SDH (col 2)
    cls_wrong_iph = torch.tensor([[10.0, -10.0, -10.0, -10.0, 10.0, -10.0]])    # Any + IPH (col 4)

    loss_aligned = float(loss_fn(cls_correct_sdh, seg_logits).item())
    loss_mismatched = float(loss_fn(cls_wrong_iph, seg_logits).item())
    assert loss_aligned < 1e-4
    assert loss_mismatched > 0.15


def test_fixed_consistency_loss_topk_lse_and_detach_gradients() -> None:
    """Verify both topk/lse modes, finite gradients on extreme logits, and detach_seg warmup."""
    torch = pytest.importorskip("torch")
    from model_multitask_p4 import FixedConsistencyLoss

    for mode in ("topk", "lse"):
        loss_fn = FixedConsistencyLoss(pool_mode=mode, topk=12, lse_temp=50.0, metric="jsd")

        # 1. detach_seg=True: grad flows ONLY to cls_logits, not seg_logits.
        cls_l = torch.randn((2, 6), requires_grad=True)
        seg_l = torch.randn((2, 6, 16, 16), requires_grad=True)
        val = loss_fn(cls_l, seg_l, detach_seg=True)
        assert torch.isfinite(val) and float(val.item()) >= 0.0
        val.backward()
        assert cls_l.grad is not None and torch.all(torch.isfinite(cls_l.grad))
        assert seg_l.grad is None

        # 2. detach_seg=False: grad flows cleanly to both branches even under extreme logits.
        cls_ext = torch.tensor([[50.0, -50.0, 50.0, -50.0, -50.0, -50.0]], requires_grad=True)
        seg_ext = torch.full((1, 6, 16, 16), -40.0, requires_grad=True)
        val2 = loss_fn(cls_ext, seg_ext, detach_seg=False)
        assert torch.isfinite(val2)
        val2.backward()
        assert cls_ext.grad is not None and torch.all(torch.isfinite(cls_ext.grad))
        assert seg_ext.grad is not None and torch.all(torch.isfinite(seg_ext.grad))


def test_multitask_model_and_loss_forward_backward() -> None:
    """Full PyTorch + MONAI smoke test for MultiTaskSegResNetDS and MultiTaskLoss on CPU (+ CUDA if available)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    from model_multitask_p4 import (
        MultiTaskLoss,
        MultiTaskSegResNetDS,
        mask_to_slice_cls_targets_torch,
    )

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        model = MultiTaskSegResNetDS(in_channels=9, out_channels=6, init_filters=16, dsdepth=3).to(dev)
        criterion = MultiTaskLoss(
            lambda_cls=0.5,
            lambda_cons=0.3,
            any_pos_weight=1.0,
            cons_pool="topk",
            cons_topk=12,
            use_deep_supervision=True,
        ).to(dev)
        assert float(criterion.cls_pos_weight[0].item()) == pytest.approx(1.0)

        x = torch.randn((2, 9, 64, 64), device=dev)
        mask = torch.zeros((2, 1, 64, 64), dtype=torch.long, device=dev)
        mask[0, 0, 10:14, 10:14] = 5  # SDH in slice 0; slice 1 is normal NB
        cls_tgt = mask_to_slice_cls_targets_torch(mask)
        assert cls_tgt[0].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        assert cls_tgt[1].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        model.train()
        with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
            seg_out, cls_logits = model(x)
            assert isinstance(seg_out, (list, tuple)) and len(seg_out) == 3
            assert cls_logits.shape == (2, 6)
            loss, stats = criterion(seg_out, cls_logits, mask, cls_tgt, detach_seg_for_cons=True)
        assert torch.isfinite(loss) and stats["loss_total"] > 0.0
        loss.backward()

        model.eval()
        with torch.no_grad():
            seg_eval, cls_eval = model(x[:1])
        assert seg_eval.shape == (1, 6, 64, 64)
        assert cls_eval.shape == (1, 6)
