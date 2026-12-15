"""P4 Multi-task 2.5D SegResNetDS architecture, channel-mapping constants, and FixedConsistencyLoss.

Pure-NumPy constants and reference pooling helpers live at top level so local CPU
tests run cleanly without torch or monai installed. PyTorch/MONAI modules are
defined only when torch is available.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Canonical BHSD/Seg channel order (0..5) vs canonical Classification column order (0..5).
SEG_CHANNEL_NAMES: tuple[str, ...] = ("Background", "EDH", "IPH", "IVH", "SAH", "SDH")
CLS_LABEL_NAMES: tuple[str, ...] = ("Any_ICH", "EDH", "SDH", "SAH", "IPH", "IVH")

# Locked subtype index permutation: indexing seg_probs[:, SEG_TO_CLS_SUBTYPE_IDX] maps
# Seg BHSD channels (1:EDH, 2:IPH, 3:IVH, 4:SAH, 5:SDH) into Cls subtype columns
# (1:EDH, 2:SDH, 3:SAH, 4:IPH, 5:IVH).
SEG_TO_CLS_SUBTYPE_IDX: list[int] = [1, 5, 4, 2, 3]
CLS_TO_SEG_SUBTYPE_IDX: dict[int, int] = {
    1: 1,  # EDH
    2: 5,  # SDH
    3: 4,  # SAH
    4: 2,  # IPH
    5: 3,  # IVH
}
SEG_TO_CLS_LABEL_MAP: dict[int, int] = {v: k for k, v in CLS_TO_SEG_SUBTYPE_IDX.items()}


def reorder_seg_probs_to_cls_np(seg_probs: np.ndarray) -> np.ndarray:
    """Reorder BHSD Seg softmax probabilities (..., 6, H, W) into canonical Cls order (..., 6, H, W).

    Output channel 0 is Any_ICH = 1 - P(bg); channels 1..5 follow CLS_LABEL_NAMES[1:]
    (EDH, SDH, SAH, IPH, IVH) via SEG_TO_CLS_SUBTYPE_IDX = [1, 5, 4, 2, 3].
    """
    arr = np.asarray(seg_probs, dtype=np.float64)
    if arr.ndim not in (3, 4) or arr.shape[-3] != 6:
        raise ValueError(f"Expected seg_probs shape (6, H, W) or (B, 6, H, W), got {arr.shape}")
    squeeze = arr.ndim == 3
    if squeeze:
        arr = arr[None, ...]
    any_ich = np.clip(1.0 - arr[:, 0:1, :, :], 0.0, 1.0)
    subtypes = arr[:, SEG_TO_CLS_SUBTYPE_IDX, :, :]
    out = np.concatenate([any_ich, subtypes], axis=1)
    return out[0] if squeeze else out


def pool_seg_probs_to_slice_cls_np(
    seg_probs: np.ndarray,
    pool_mode: str = "topk",
    topk: int = 12,
    lse_temp: float = 50.0,
) -> np.ndarray:
    """Pure-NumPy spatial pooling from Seg softmax probs (..., 6, H, W) to slice Cls probs (..., 6)."""
    if pool_mode not in ("topk", "lse"):
        raise ValueError(f"Unsupported pool_mode={pool_mode!r}; expected 'topk' or 'lse'")
    if topk <= 0:
        raise ValueError(f"topk must be >= 1, got {topk}")
    if lse_temp <= 0.0:
        raise ValueError(f"lse_temp must be > 0, got {lse_temp}")

    cls_maps = reorder_seg_probs_to_cls_np(seg_probs)
    squeeze = cls_maps.ndim == 3
    if squeeze:
        cls_maps = cls_maps[None, ...]
    bsz, n_cls, h, w = cls_maps.shape
    flat = cls_maps.reshape(bsz, n_cls, h * w)

    if pool_mode == "topk":
        k = min(int(topk), flat.shape[-1])
        # Partition to grab exact top-k values per (batch, class) without full sort.
        part = np.partition(flat, flat.shape[-1] - k, axis=-1)[..., -k:]
        pooled = np.mean(part, axis=-1)
    else:
        m = np.max(flat, axis=-1, keepdims=True)
        shifted = (flat - m) * float(lse_temp)
        lme = m[..., 0] + (
            np.log(np.sum(np.exp(shifted), axis=-1)) - math.log(float(flat.shape[-1]))
        ) / float(lse_temp)
        pooled = np.clip(lme, 0.0, 1.0)

    pooled = pooled.astype(np.float32)
    return pooled[0] if squeeze else pooled


def mask_to_slice_cls_targets_np(mask_bhw: np.ndarray) -> np.ndarray:
    """Convert BHSD integer masks (H, W) or (B, H, W) in 0..5 to canonical 6-col binary Cls targets."""
    m = np.asarray(mask_bhw, dtype=np.int64)
    if m.ndim not in (2, 3):
        raise ValueError(f"Expected mask shape (H, W) or (B, H, W), got {m.shape}")
    squeeze = m.ndim == 2
    if squeeze:
        m = m[None, ...]
    bsz = m.shape[0]
    targets = np.zeros((bsz, 6), dtype=np.float32)
    targets[:, 0] = np.any(m > 0, axis=(1, 2)).astype(np.float32)
    for cls_col, seg_ch in CLS_TO_SEG_SUBTYPE_IDX.items():
        targets[:, cls_col] = np.any(m == seg_ch, axis=(1, 2)).astype(np.float32)
    return targets[0] if squeeze else targets


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


if TORCH_AVAILABLE:

    def seg_probs_to_cls_order_torch(seg_probs: torch.Tensor) -> torch.Tensor:
        """Reorder BHSD Seg softmax probs (B, 6, H, W) into canonical Cls order (B, 6, H, W)."""
        if seg_probs.ndim != 4 or seg_probs.shape[1] != 6:
            raise ValueError(f"Expected seg_probs shape (B, 6, H, W), got {tuple(seg_probs.shape)}")
        any_ich = (1.0 - seg_probs[:, 0:1]).clamp(0.0, 1.0)
        subtypes = seg_probs[:, SEG_TO_CLS_SUBTYPE_IDX]
        return torch.cat([any_ich, subtypes], dim=1)

    def pool_seg_probs_to_slice_cls_torch(
        seg_probs: torch.Tensor,
        pool_mode: str = "topk",
        topk: int = 12,
        lse_temp: float = 50.0,
    ) -> torch.Tensor:
        """Differentiable spatial pooling from Seg probs (B, 6, H, W) to slice Cls probs (B, 6)."""
        if pool_mode not in ("topk", "lse"):
            raise ValueError(f"Unsupported pool_mode={pool_mode!r}; expected 'topk' or 'lse'")
        if topk <= 0:
            raise ValueError(f"topk must be >= 1, got {topk}")
        if lse_temp <= 0.0:
            raise ValueError(f"lse_temp must be > 0, got {lse_temp}")

        cls_maps = seg_probs_to_cls_order_torch(seg_probs.float())
        flat = cls_maps.flatten(2)  # (B, 6, H*W)
        if pool_mode == "topk":
            k = min(int(topk), int(flat.shape[-1]))
            return torch.topk(flat, k=k, dim=-1).values.mean(dim=-1)

        m = flat.amax(dim=-1, keepdim=True)
        shifted = (flat - m) * float(lse_temp)
        lme = m.squeeze(-1) + (
            torch.logsumexp(shifted, dim=-1) - math.log(float(flat.shape[-1]))
        ) / float(lse_temp)
        return lme.clamp(0.0, 1.0)

    def mask_to_slice_cls_targets_torch(mask_b1hw: torch.Tensor) -> torch.Tensor:
        """Convert integer BHSD masks (B, 1, H, W) or (B, H, W) into canonical (B, 6) Cls targets."""
        m = mask_b1hw[:, 0] if mask_b1hw.ndim == 4 else mask_b1hw
        flat = m.long().flatten(1)
        cols = [(flat > 0).any(dim=1)]
        for seg_ch in SEG_TO_CLS_SUBTYPE_IDX:
            cols.append((flat == seg_ch).any(dim=1))
        return torch.stack(cols, dim=1).to(dtype=torch.float32)

    class FixedConsistencyLoss(nn.Module):
        """Probability-space Cls <-> Seg slice consistency loss with locked channel mapping.

        Uses Bernoulli Jensen-Shannon Divergence (bounded in [0, ln 2], smooth, symmetric,
        never produces NaN) or probability MSE between sigmoid(cls_logits) and spatially
        pooled Seg softmax probabilities (topk mean or smooth log-mean-exp).
        """

        def __init__(
            self,
            pool_mode: str = "topk",
            topk: int = 12,
            lse_temp: float = 50.0,
            metric: str = "jsd",
            detach_seg: bool = False,
            eps: float = 1e-6,
        ) -> None:
            super().__init__()
            if pool_mode not in ("topk", "lse"):
                raise ValueError(f"Unsupported pool_mode={pool_mode!r}; expected 'topk' or 'lse'")
            if metric not in ("jsd", "mse"):
                raise ValueError(f"Unsupported metric={metric!r}; expected 'jsd' or 'mse'")
            self.pool_mode = pool_mode
            self.topk = int(topk)
            self.lse_temp = float(lse_temp)
            self.metric = metric
            self.detach_seg = bool(detach_seg)
            self.eps = float(eps)

        def forward(
            self,
            cls_logits: torch.Tensor,
            seg_logits: torch.Tensor,
            detach_seg: bool | None = None,
        ) -> torch.Tensor:
            if cls_logits.ndim != 2 or cls_logits.shape[1] != 6:
                raise ValueError(f"Expected cls_logits shape (B, 6), got {tuple(cls_logits.shape)}")
            if seg_logits.ndim != 4 or seg_logits.shape[1] != 6:
                raise ValueError(f"Expected seg_logits shape (B, 6, H, W), got {tuple(seg_logits.shape)}")

            do_detach = self.detach_seg if detach_seg is None else bool(detach_seg)
            seg_probs = torch.softmax(seg_logits.float(), dim=1)
            if do_detach:
                seg_probs = seg_probs.detach()

            p_seg = pool_seg_probs_to_slice_cls_torch(
                seg_probs,
                pool_mode=self.pool_mode,
                topk=self.topk,
                lse_temp=self.lse_temp,
            )
            p_cls = torch.sigmoid(cls_logits.float())

            if self.metric == "mse":
                return F.mse_loss(p_cls, p_seg)

            # Symmetric Bernoulli Jensen-Shannon Divergence in [0, ln 2].
            p = p_cls.clamp(self.eps, 1.0 - self.eps)
            q = p_seg.clamp(self.eps, 1.0 - self.eps)
            m = (0.5 * (p + q)).clamp(self.eps, 1.0 - self.eps)
            kl_pm = p * torch.log(p / m) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - m))
            kl_qm = q * torch.log(q / m) + (1.0 - q) * torch.log((1.0 - q) / (1.0 - m))
            return (0.5 * (kl_pm + kl_qm)).mean()

    class MultiTaskSegResNetDS(nn.Module):
        """Shared-encoder 2.5D SegResNetDS with dual Segmentation (6-ch) + Classification (6-col) heads."""

        def __init__(
            self,
            in_channels: int = 9,
            out_channels: int = 6,
            init_filters: int = 32,
            blocks_down: tuple[int, ...] = (1, 2, 2, 4, 4),
            dsdepth: int = 3,
            cls_hidden_dim: int = 256,
            cls_dropout: float = 0.3,
        ) -> None:
            super().__init__()
            from monai.networks.nets import SegResNetDS

            self.seg_net = SegResNetDS(
                spatial_dims=2,
                init_filters=init_filters,
                in_channels=in_channels,
                out_channels=out_channels,
                blocks_down=blocks_down,
                norm="BATCH",
                dsdepth=dsdepth,
            )
            bottleneck_ch = int(init_filters * (2 ** (len(blocks_down) - 1)))
            self.cls_head = nn.Sequential(
                nn.Linear(bottleneck_ch * 2, cls_hidden_dim),
                nn.LayerNorm(cls_hidden_dim),
                nn.SiLU(inplace=True),
                nn.Dropout(cls_dropout),
                nn.Linear(cls_hidden_dim, 6),
            )
            self._bottleneck: torch.Tensor | None = None
            self.seg_net.encoder.register_forward_hook(self._capture_bottleneck)

        def _capture_bottleneck(self, _module: nn.Module, _inp: Any, output: Any) -> None:
            if isinstance(output, (list, tuple)):
                self._bottleneck = min(output, key=lambda t: int(t.shape[-2]) * int(t.shape[-1]))
            else:
                self._bottleneck = output

        def load_pretrained_seg_weights(self, state_dict: dict[str, Any], strict: bool = True) -> Any:
            """Load a pretrained Part-2 SegResNetDS checkpoint into self.seg_net."""
            return self.seg_net.load_state_dict(state_dict, strict=strict)

        def forward(self, x: torch.Tensor) -> tuple[Any, torch.Tensor]:
            self._bottleneck = None
            seg_out = self.seg_net(x)
            if self._bottleneck is None:
                raise RuntimeError("Encoder bottleneck hook did not fire during SegResNetDS forward.")
            b = self._bottleneck
            avg_pool = b.mean(dim=(-2, -1))
            max_pool = b.amax(dim=(-2, -1))
            feat = torch.cat([avg_pool, max_pool], dim=1)
            cls_logits = self.cls_head(feat)
            return seg_out, cls_logits

    class MultiTaskLoss(nn.Module):
        """Joint Seg (DiceCE + explicit exp-weighted DeepSupervision) + Cls (BCEWithLogits) + FixedConsistencyLoss."""

        def __init__(
            self,
            lambda_cls: float = 0.5,
            lambda_cons: float = 0.3,
            any_pos_weight: float = 1.0,
            cons_pool: str = "topk",
            cons_topk: int = 12,
            cons_lse_temp: float = 50.0,
            cons_metric: str = "jsd",
            use_deep_supervision: bool = True,
        ) -> None:
            super().__init__()
            from monai.losses import DiceCELoss

            self.seg_loss = DiceCELoss(
                include_background=False,
                squared_pred=True,
                smooth_nr=0.0,
                smooth_dr=1e-5,
                softmax=True,
                to_onehot_y=True,
                batch=True,
            )
            self.use_deep_supervision = bool(use_deep_supervision)
            pos_w = torch.tensor([float(any_pos_weight), 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
            self.register_buffer("cls_pos_weight", pos_w)
            self.cons_loss = FixedConsistencyLoss(
                pool_mode=cons_pool,
                topk=cons_topk,
                lse_temp=cons_lse_temp,
                metric=cons_metric,
            )
            self.lambda_cls = float(lambda_cls)
            self.lambda_cons = float(lambda_cons)

        def _compute_seg_deep_supervision_loss(
            self,
            seg_out: Any,
            mask_target: torch.Tensor,
        ) -> torch.Tensor:
            """Compute exp-weighted Deep Supervision DiceCE safely on float32-interpolated masks.

            Avoids MONAI DeepSupervisionLoss calling F.interpolate directly on torch.long masks
            (which raises NotImplementedError for upsample_nearest2d_channels_last on newer PyTorch).
            """
            if isinstance(seg_out, (list, tuple)) and self.use_deep_supervision:
                preds = list(seg_out)
                raw_weights = [1.0 / (2.0**i) for i in range(len(preds))]
                w_sum = sum(raw_weights)
                loss_seg = preds[0].float().new_zeros(())
                for pred_i, w_i in zip(preds, raw_weights):
                    if tuple(pred_i.shape[2:]) != tuple(mask_target.shape[2:]):
                        tgt_i = F.interpolate(
                            mask_target.float(), size=pred_i.shape[2:], mode="nearest"
                        ).long()
                    else:
                        tgt_i = mask_target.long()
                    loss_seg = loss_seg + (w_i / w_sum) * self.seg_loss(pred_i.float(), tgt_i)
                return loss_seg

            pred_full = seg_out[0] if isinstance(seg_out, (list, tuple)) else seg_out
            if tuple(pred_full.shape[2:]) != tuple(mask_target.shape[2:]):
                tgt_full = F.interpolate(
                    mask_target.float(), size=pred_full.shape[2:], mode="nearest"
                ).long()
            else:
                tgt_full = mask_target.long()
            return self.seg_loss(pred_full.float(), tgt_full)

        def forward(
            self,
            seg_out: Any,
            cls_logits: torch.Tensor,
            mask_target: torch.Tensor,
            cls_target: torch.Tensor,
            detach_seg_for_cons: bool = False,
        ) -> tuple[torch.Tensor, dict[str, float]]:
            loss_seg = self._compute_seg_deep_supervision_loss(seg_out, mask_target)
            loss_cls = F.binary_cross_entropy_with_logits(
                cls_logits.float(),
                cls_target.float(),
                pos_weight=self.cls_pos_weight.to(device=cls_logits.device, dtype=torch.float32),
            )
            seg_full = seg_out[0] if isinstance(seg_out, (list, tuple)) else seg_out
            loss_cons = self.cons_loss(cls_logits, seg_full, detach_seg=detach_seg_for_cons)
            total = loss_seg + self.lambda_cls * loss_cls + self.lambda_cons * loss_cons
            stats = {
                "loss_total": float(total.detach().item()),
                "loss_seg": float(loss_seg.detach().item()),
                "loss_cls": float(loss_cls.detach().item()),
                "loss_cons": float(loss_cons.detach().item()),
            }
            return total, stats
