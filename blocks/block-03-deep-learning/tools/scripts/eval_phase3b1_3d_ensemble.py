#!/usr/bin/env python3
"""Phase 3B-1 (0-Retrain, ~25 min Colab Pro L4): Real 3D Evaluation, EDH Voting A/B & 3D Softmax Ensemble.

Evaluates two tracks on real 3D masks over the exact 108 locked Val+NB80 cases
(28 BHSD Val + 80 NB80; strictly 0 test.csv cases) using existing checkpoints:
- Track A (Pure P5_250ep noTTA, 0 P4 bias):
    A/B test of edh_sdh_voting={off, on} x physical 3D CC filtering (min_cc_mm3)
    + Stratified Group 5-Fold OOF logit-space synchronized gate (100% Case/Slice Agreement).
- Track B (3D Softmax Ensemble w * P5_250ep_noTTA + (1-w) * P4_ep48, w in {0.5, 0.65, 0.8}):
    Enforces strict Zero-Silent-Mismatch geometry & channel assertions before blending,
    applies edh_sdh_voting=off + min_cc_mm3 + OOF logit-space synchronized gate (100% Agreement),
    and attaches explicit P4 upstream checkpoint selection bias warnings.

Reports exact 3D Whole-ICH Dice, Per-Subtype Global Dice (especially EDH), full 28-case
per_case_metrics, 80-case nb80_fp_vol_ml, logit-space threshold sensitivity sweep, and
all 9/9 tightened Phase 3 Go/No-Go gates directly on real 3D masks.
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
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
TOOLS_SCRIPTS = BLOCK3_ROOT / "tools" / "scripts"
for _p in (TOOLS_SRC, TOOLS_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmark_p1_p2_p3 import (  # noqa: E402
    _expand_case_indices_to_slice_indices,
    _vectorized_best_f1_threshold,
    build_patient_stratified_folds,
)
from eval_baseline_val_nb import (  # noqa: E402
    CLS_LABEL_NAMES,
    count_mask_voxels_by_class,
    prob_to_logit,
    save_val_nb80_predictions_npz,
)
from eval_nnunetv2_val_nb import (  # noqa: E402
    DEFAULT_NB_VAL_MANIFEST,
    DEFAULT_RAW_BHSD,
    DEFAULT_VAL_MANIFEST,
    _extract_dir_a_mask_prob_from_6zyx,
    _load_val_nb80_case_specs,
    _run_nnunetv2_predict_chunk,
    align_nnunet_probs_to_zyx,
    build_nnunetv2_predict_cmd,
)
from evaluate_block3 import CaseEvalRecord, evaluate_cohort  # noqa: E402
from model_multitask_p4 import (  # noqa: E402
    SEG_CHANNEL_NAMES,
    SEG_TO_CLS_SUBTYPE_IDX,
    mask_to_slice_cls_targets_np,
)
from phase3a_sync_gate_oof import (  # noqa: E402
    compute_exact_dice_impact,
    evaluate_phase3_go_nogo_gates,
)
from postproc_and_metrics import (  # noqa: E402
    SEG_CLASS_NAMES,
    aggregate_z_scores,
    claim_edh_sdh_cc_majority_voting,
    postprocess_fg_3d_cc,
    spatial_lp_norm,
    spatial_topk_mean,
)

# Exact 6-channel BHSD Seg order shared by both P5 nnU-Net v2 and P4 MultiTaskSegResNetDS.
EXPECTED_SEG_CHANNELS: tuple[str, ...] = ("Background", "EDH", "IPH", "IVH", "SAH", "SDH")
# Strictly lock nnUNetv2_predict to checkpoint_final.pth (NEVER checkpoint_best.pth) to prevent
# upstream selection bias on the 108 fold_0.val cases.
LOCKED_NNUNET_CHECKPOINT: str = "checkpoint_final.pth"
LOGIT_PERTURB_DELTAS: tuple[float, ...] = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
SUBTYPES_4_NO_EDH: tuple[str, ...] = ("SDH", "SAH", "IPH", "IVH")
SUBTYPES_5: tuple[str, ...] = ("EDH", "SDH", "SAH", "IPH", "IVH")


def _sigmoid_scalar_or_arr(z: np.ndarray | float) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def resample_p4_probs_to_p5_grid(
    probs_p4_6zhw: np.ndarray,
    target_zyx: tuple[int, int, int],
) -> np.ndarray:
    """Resample P4 2.5D softmax probs (6, Z, H_p4, W_p4) to P5's exact 3D voxel grid (6, Z, Y, X)."""
    arr = np.asarray(probs_p4_6zhw, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] != 6:
        raise ValueError(f"Expected P4 probs shape (6, Z, H, W), got {arr.shape}")
    tz, ty, tx = (int(target_zyx[0]), int(target_zyx[1]), int(target_zyx[2]))
    if arr.shape[1] != tz:
        raise ValueError(
            f"Z-slice mismatch between P4 ({arr.shape[1]}) and P5 target ({tz}); refusing silent Z-resampling."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values (NaN/Inf) found in P4 probabilities before resampling.")

    if arr.shape[2:] == (ty, tx):
        out = np.clip(arr, 0.0, 1.0)
    else:
        fy = ty / float(arr.shape[2])
        fx = tx / float(arr.shape[3])
        out = np.empty((6, tz, ty, tx), dtype=np.float32)
        for c in range(6):
            for z in range(tz):
                out[c, z] = zoom(arr[c, z], (fy, fx), order=1, mode="nearest")
        out = np.clip(out, 0.0, 1.0)

    denom = np.sum(out, axis=0, keepdims=True)
    if np.any(denom <= 1e-8):
        raise ValueError("Degenerate zero-sum probability voxel after resampling P4 to P5 grid.")
    return (out / denom).astype(np.float32)


def verify_and_blend_3d_softmax(
    probs_p5_6zyx: np.ndarray,
    probs_p4_6zyx: np.ndarray,
    weight_p5: float,
    axcodes_img: str = "LAS",
    channel_names_p5: tuple[str, ...] = EXPECTED_SEG_CHANNELS,
    channel_names_p4: tuple[str, ...] = SEG_CHANNEL_NAMES,
    is_diseased: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero-Silent-Mismatch guard & 3D softmax probability blend: w * P5 + (1 - w) * P4."""
    if axcodes_img != "LAS":
        raise ValueError(f"Volume orientation must be LAS, got {axcodes_img!r}")
    if tuple(channel_names_p5) != EXPECTED_SEG_CHANNELS or tuple(channel_names_p4) != EXPECTED_SEG_CHANNELS:
        raise ValueError(
            f"6-channel order mismatch: P5={channel_names_p5}, P4={channel_names_p4}, expected={EXPECTED_SEG_CHANNELS}"
        )
    if not (0.0 <= float(weight_p5) <= 1.0):
        raise ValueError(f"weight_p5 must be in [0, 1], got {weight_p5}")

    p5 = np.asarray(probs_p5_6zyx, dtype=np.float32)
    p4 = np.asarray(probs_p4_6zyx, dtype=np.float32)

    if p5.ndim != 4 or p5.shape[0] != 6:
        raise ValueError(f"Expected P5 probs shape (6, Z, Y, X), got {p5.shape}")
    if p4.ndim != 4 or p4.shape[0] != 6:
        raise ValueError(f"Expected P4 probs shape (6, Z, Y, X), got {p4.shape}")
    if p5.shape != p4.shape:
        raise ValueError(f"3D spatial shape mismatch: P5={p5.shape} vs P4={p4.shape}")
    if not np.all(np.isfinite(p5)) or not np.all(np.isfinite(p4)):
        raise ValueError("Non-finite (NaN/Inf) probabilities detected before 3D blending.")

    sum_err_p5 = float(np.max(np.abs(np.sum(p5, axis=0) - 1.0)))
    sum_err_p4 = float(np.max(np.abs(np.sum(p4, axis=0) - 1.0)))
    if sum_err_p5 > 1e-2 or sum_err_p4 > 1e-2:
        raise ValueError(
            f"Probability simplex violation (sum(axis=0) != 1.0): max_err P5={sum_err_p5:.5f}, P4={sum_err_p4:.5f}"
        )

    # Check Z-axis alignment via slice-wise foreground profile correlation (catches Z-flip bugs!).
    fg5_z = np.mean(1.0 - p5[0], axis=(1, 2))
    fg4_z = np.mean(1.0 - p4[0], axis=(1, 2))
    z_corr: float | None = None
    z_corr_flipped: float | None = None
    if fg5_z.size >= 3 and np.std(fg5_z) > 1e-6 and np.std(fg4_z) > 1e-6:
        z_corr = float(np.corrcoef(fg5_z, fg4_z)[0, 1])
        z_corr_flipped = float(np.corrcoef(fg5_z, fg4_z[::-1])[0, 1])
        if is_diseased and z_corr < -0.25 and z_corr_flipped > 0.50:
            raise ValueError(
                f"Suspected Z-axis inversion between P5 and P4: z_corr={z_corr:.3f} vs flipped={z_corr_flipped:.3f}"
            )

    w = float(weight_p5)
    blended = np.clip(w * p5 + (1.0 - w) * p4, 0.0, 1.0)
    blended /= np.maximum(np.sum(blended, axis=0, keepdims=True), 1e-8)
    sum_err_blend = float(np.max(np.abs(np.sum(blended, axis=0) - 1.0)))
    if sum_err_blend > 1e-4 or not np.all(np.isfinite(blended)):
        raise ValueError(f"Blended softmax failed simplex/finite check: sum_err={sum_err_blend:.6f}")

    audit = {
        "shape_6zyx": list(blended.shape),
        "sum_err_p5": round(sum_err_p5, 6),
        "sum_err_p4": round(sum_err_p4, 6),
        "sum_err_blend": round(sum_err_blend, 6),
        "z_profile_corr": None if z_corr is None else round(z_corr, 4),
    }
    return blended.astype(np.float32), audit


def probs_6zyx_to_3d_mask(
    probs_6zyx: np.ndarray,
    voxel_vol_mm3: float,
    min_cc_mm3: float = 0.0,
    edh_sdh_voting: str = "off",
) -> np.ndarray:
    """Convert 6-class 3D softmax probabilities (6, Z, Y, X) to uint8 0..5 mask with optional CC filter & voting."""
    if edh_sdh_voting not in ("off", "on"):
        raise ValueError(f"Unsupported edh_sdh_voting={edh_sdh_voting!r}; expected 'off' or 'on'")
    raw_mask = np.argmax(probs_6zyx, axis=0).astype(np.uint8)
    if min_cc_mm3 > 0.0 and np.any(raw_mask > 0):
        fg_keep = postprocess_fg_3d_cc(
            raw_mask > 0,
            min_cc_voxels=0,
            min_cc_mm3=float(min_cc_mm3),
            voxel_vol_mm3=float(voxel_vol_mm3),
        )
        filtered = np.where(fg_keep > 0, raw_mask, 0).astype(np.uint8)
    else:
        filtered = raw_mask
    if edh_sdh_voting == "on":
        return claim_edh_sdh_cc_majority_voting(filtered)
    return filtered


def extract_slice_case_stats_from_probs(probs_6zyx: np.ndarray, mask_zyx: np.ndarray) -> dict[str, np.ndarray]:
    """Compute canonical 6-column Direction-A stats from 3D softmax probs (6, Z, Y, X) and mask."""
    z_len = int(mask_zyx.shape[0])
    ich_prob = np.clip(1.0 - probs_6zyx[0], 0.0, 1.0)
    sl_max = np.zeros((z_len, 6), dtype=np.float32)
    sl_top20 = np.zeros((z_len, 6), dtype=np.float32)
    sl_lp256 = np.zeros((z_len, 6), dtype=np.float32)
    for z in range(z_len):
        m_any = ich_prob[z]
        sl_max[z, 0] = float(np.max(m_any))
        sl_top20[z, 0] = float(spatial_topk_mean(m_any, 20))
        sl_lp256[z, 0] = float(spatial_lp_norm(m_any, 256.0))
        for cls_col, seg_ch in enumerate(SEG_TO_CLS_SUBTYPE_IDX, start=1):
            m_sub = probs_6zyx[seg_ch, z]
            sl_max[z, cls_col] = float(np.max(m_sub))
            sl_top20[z, cls_col] = float(spatial_topk_mean(m_sub, 20))
            sl_lp256[z, cls_col] = float(spatial_lp_norm(m_sub, 256.0))

    sl_mprob = _extract_dir_a_mask_prob_from_6zyx(probs_6zyx, mask_zyx)
    ca_mprob = aggregate_z_scores(sl_mprob, mode="max").astype(np.float32)
    ca_top20 = aggregate_z_scores(sl_top20, mode="top2_mean").astype(np.float32)
    ca_lp256 = aggregate_z_scores(sl_lp256, mode="top2_mean").astype(np.float32)
    seg_ca_vox, seg_sl_vox = count_mask_voxels_by_class(mask_zyx)
    return {
        "sl_max_prob": sl_max,
        "sl_top20": sl_top20,
        "ca_top20": ca_top20,
        "sl_lp256": sl_lp256,
        "ca_lp256": ca_lp256,
        "sl_mprob": sl_mprob,
        "ca_mprob": ca_mprob,
        "seg_ca_vox": seg_ca_vox,
        "seg_sl_vox": seg_sl_vox,
    }


def _summarize_corr_list(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "min": None, "p10": None, "median": None, "mean": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def build_spatial_alignment_audit(
    cases_verified: int,
    max_simplex_err: float,
    z_corrs_bhsd_val: list[float],
    z_corrs_nb80: list[float],
    pure_p5_only: bool = False,
) -> dict[str, Any]:
    """Build spatial alignment audit with Z-profile correlation split between BHSD Val and NB80."""
    z_all = list(z_corrs_bhsd_val) + list(z_corrs_nb80)
    return {
        "cases_verified": int(cases_verified),
        "pure_p5_only": bool(pure_p5_only),
        "all_cases_passed_las_shape_simplex_channel_checks": True,
        "max_simplex_err": round(float(max_simplex_err), 6),
        "min_z_profile_corr": round(min(z_all), 4) if z_all else None,
        "median_z_profile_corr": round(float(np.median(z_all)), 4) if z_all else None,
        "z_profile_corr_bhsd_val": _summarize_corr_list(z_corrs_bhsd_val),
        "z_profile_corr_nb80": _summarize_corr_list(z_corrs_nb80),
    }


def build_variant_configs(
    min_cc_mm3_grid: list[float],
    ensemble_weights: list[float],
    pure_p5_only: bool = False,
) -> list[dict[str, Any]]:
    """Build Track A (Pure P5) and optional Track B (P5+P4 3D Softmax Ensemble) variant configs."""
    variant_configs: list[dict[str, Any]] = []
    if pure_p5_only:
        for mcc in min_cc_mm3_grid:
            vid = f"TrackA_P5_voteoff_cc{int(mcc)}"
            variant_configs.append(
                {
                    "id": vid,
                    "label": f"Track A (Pure P5 noTTA, vote=off, min_cc={int(mcc)}mm3)",
                    "weight_p5": 1.0,
                    "voting": "off",
                    "min_cc_mm3": float(mcc),
                    "bias_warn": False,
                }
            )
        return variant_configs

    # Track A: A/B voting off vs on at min_cc=0, plus min_cc grid with voting=off (and voting=on at 50mm3).
    for v_mode in ("off", "on"):
        for mcc in min_cc_mm3_grid:
            if v_mode == "on" and mcc not in (0.0, 50.0):
                continue
            vid = f"TrackA_P5_vote{v_mode}_cc{int(mcc)}"
            variant_configs.append(
                {
                    "id": vid,
                    "label": f"Track A (Pure P5_250ep noTTA, vote={v_mode}, min_cc={int(mcc)}mm3)",
                    "weight_p5": 1.0,
                    "voting": v_mode,
                    "min_cc_mm3": float(mcc),
                    "bias_warn": False,
                }
            )
    # Track B: 3D Softmax Ensemble w in {0.5, 0.65, 0.8}, voting=off, min_cc_mm3 grid.
    for w_p5 in ensemble_weights:
        w_tag = int(round(w_p5 * 100))
        for mcc in min_cc_mm3_grid:
            vid = f"TrackB_Ens_w{w_tag}_voteoff_cc{int(mcc)}"
            variant_configs.append(
                {
                    "id": vid,
                    "label": f"Track B (3D Ensemble {w_p5:.2f}*P5 + {1-w_p5:.2f}*P4, vote=off, min_cc={int(mcc)}mm3)",
                    "weight_p5": float(w_p5),
                    "voting": "off",
                    "min_cc_mm3": float(mcc),
                    "bias_warn": True,
                }
            )
    return variant_configs


def evaluate_variants_across_modes(
    variant_configs: list[dict[str, Any]],
    records_by_variant: dict[str, list[dict[str, Any]]],
    folds: list[tuple[np.ndarray, np.ndarray]],
    target_nb_spec: float = 0.925,
    oof_threshold_mode: str = "max_sens_spec",
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[dict[str, Any]] | None]:
    """Evaluate all variants across one or both OOF threshold modes in a single pass over cached 3D masks."""
    if oof_threshold_mode == "both":
        modes: tuple[str, ...] = ("nb_quantile", "max_sens_spec")
    elif oof_threshold_mode in ("max_sens_spec", "nb_quantile"):
        modes = (oof_threshold_mode,)
    else:
        raise ValueError(
            f"Unsupported oof_threshold_mode={oof_threshold_mode!r}; expected 'max_sens_spec', 'nb_quantile', or 'both'"
        )

    entries: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_npz_recs: list[dict[str, Any]] | None = None
    best_rank_key: tuple[int, float, float] | None = None

    for vc in variant_configs:
        warn_txt = (
            "WARNING: Track B uses P4 best.pt (epoch 48) which has upstream checkpoint selection bias on Val+NB80."
            if vc["bias_warn"]
            else ""
        )
        for mode in modes:
            vid = vc["id"] if len(modes) == 1 else f"{vc['id']}__{mode}"
            vlabel = vc["label"] if len(modes) == 1 else f"{vc['label']} [{mode}]"
            entry, gated_npz = evaluate_variant_3d_with_logit_oof_sync(
                variant_id=vid,
                variant_label=vlabel,
                case_records_raw=records_by_variant[vc["id"]],
                folds=folds,
                target_nb_spec=target_nb_spec,
                oof_threshold_mode=mode,
                upstream_bias_warning=vc["bias_warn"],
                bias_warning_text=warn_txt,
            )
            entries.append(entry)

            # Rank by: (1) all_required_passed, (2) Whole-ICH Dice, (3) EDH Global Dice.
            g_rep = entry["oof_logit_sync_3d_eval"]
            rk = (
                int(entry["go_nogo_gates_phase3"]["all_required_passed"]),
                float(g_rep["group_a_whole_ich"]["diseased"]["dice"]["mean"] or 0.0),
                float(g_rep["group_b_5subtype"]["per_subtype"]["EDH"]["global_3d_dice"] or 0.0),
            )
            if best_rank_key is None or rk > best_rank_key:
                best_rank_key = rk
                best_entry = entry
                best_npz_recs = gated_npz

    vids = [e["variant_id"] for e in entries]
    if len(vids) != len(set(vids)):
        raise ValueError(f"Duplicate variant_id detected across OOF evaluation entries: {vids}")

    return entries, best_entry, best_npz_recs


def _fit_logit_any_gate(
    y_any: np.ndarray,
    logits_any: np.ndarray,
    has_mask: np.ndarray,
    is_nb: np.ndarray,
    target_nb_spec: float = 0.925,
    mode: str = "max_sens_spec",
) -> float:
    """Fit Any_ICH threshold in logit space via 'max_sens_spec' or pure NB80 'nb_quantile'."""
    if mode not in ("max_sens_spec", "nb_quantile"):
        raise ValueError(f"Unsupported oof_threshold_mode={mode!r}; expected 'max_sens_spec' or 'nb_quantile'")
    yt = np.asarray(y_any, dtype=int)
    lg = np.asarray(logits_any, dtype=np.float64)
    hm = np.asarray(has_mask, dtype=bool)
    nb = np.asarray(is_nb, dtype=bool)
    n_nb = int(np.sum(nb))

    if mode == "nb_quantile":
        # Strictly calibrate from the conservative ceiling (method="higher") quantile of
        # train-fold NB80 logits alone (never inspects diseased case scores or boundaries).
        if n_nb == 0:
            return 0.0
        q = float(np.clip(target_nb_spec, 0.0, 1.0))
        return float(np.quantile(lg[nb], q, method="higher"))

    pos = int(np.sum(yt == 1))
    if pos == 0:
        return 0.0

    # Include -inf candidate (= no probability gate beyond mask > 0) + unique logit values.
    uniq = np.unique(lg)
    cands = uniq if uniq.size <= 120 else np.quantile(uniq, np.linspace(0.0, 1.0, 121))
    best_feas: tuple[float, float, float, float] | None = None  # (sens, f1, nb_spec, -th_logit)
    best_fb: tuple[float, float, float, float] | None = None    # (nb_spec, sens, f1, -th_logit)

    for th in cands:
        th_f = float(th)
        pred = (lg >= th_f) & hm
        nb_spec = float(np.mean(~pred[nb])) if n_nb > 0 else 1.0
        tp = int(np.sum(pred & (yt == 1)))
        pred_pos = int(np.sum(pred))
        sens = tp / float(pos)
        f1 = (2.0 * tp / float(pred_pos + pos)) if (pred_pos + pos) > 0 else 0.0
        if nb_spec >= target_nb_spec:
            key = (sens, f1, nb_spec, -th_f)
            if best_feas is None or key > best_feas:
                best_feas = key
        fb_key = (nb_spec, sens, f1, -th_f)
        if best_fb is None or fb_key > best_fb:
            best_fb = fb_key

    chosen = best_feas if best_feas is not None else best_fb
    assert chosen is not None
    return float(-chosen[3])


def logit_threshold_sensitivity_sweep(
    y_any: np.ndarray,
    oof_logits_any: np.ndarray,
    oof_th_logit: np.ndarray,
    has_mask: np.ndarray,
    is_nb: np.ndarray,
    deltas_logit: tuple[float, ...] = LOGIT_PERTURB_DELTAS,
) -> list[dict[str, Any]]:
    """Sweep threshold perturbations in logit space so sigmoid(th + delta_logit) stays strictly in (0, 1)."""
    yt = np.asarray(y_any, dtype=int)
    lg = np.asarray(oof_logits_any, dtype=np.float64)
    th0 = np.asarray(oof_th_logit, dtype=np.float64)
    hm = np.asarray(has_mask, dtype=bool)
    nb = np.asarray(is_nb, dtype=bool)
    pos = int(np.sum(yt == 1))
    n_nb = int(np.sum(nb))

    rows = []
    for dl in deltas_logit:
        th_eff = th0 + float(dl)
        eff_prob = _sigmoid_scalar_or_arr(th_eff)
        pred = (lg >= th_eff) & hm
        tp = int(np.sum(pred & (yt == 1)))
        sens = tp / float(pos) if pos > 0 else 0.0
        nb_spec = float(np.mean(~pred[nb])) if n_nb > 0 else 1.0
        rows.append(
            {
                "delta_logit": round(float(dl), 3),
                "mean_eff_prob_threshold": round(float(np.mean(eff_prob)), 6),
                "nb80_spec": round(nb_spec, 6),
                "case_any_sensitivity": round(sens, 6),
                "missed_diseased_count": int(pos - tp),
                "nb80_fp_count": int(np.sum(pred[nb])),
            }
        )
    return rows


def evaluate_variant_3d_with_logit_oof_sync(
    variant_id: str,
    variant_label: str,
    case_records_raw: list[dict[str, Any]],
    folds: list[tuple[np.ndarray, np.ndarray]],
    target_nb_spec: float = 0.925,
    oof_threshold_mode: str = "max_sens_spec",
    upstream_bias_warning: bool = False,
    bias_warning_text: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one 3D mask variant both raw (un-gated) and with 5-Fold OOF Logit Sync Gate on real 3D masks.

    Each item in case_records_raw provides:
      case_id, is_normal, mask_zyx (uint8 3D or path to .npz), gt_zyx, spacing_zyx,
      voxel_vol_mm3, y_case, y_slice, ca_top20, sl_top20, ca_mprob, sl_mprob,
      ca_lp256, sl_lp256, sl_max_prob, seg_ca_vox, seg_sl_vox, latency_s.
    """
    n_cases = len(case_records_raw)
    is_nb = np.asarray([bool(r["is_normal"]) for r in case_records_raw], dtype=bool)
    y_ca = np.stack([np.asarray(r["y_case"], dtype=int) for r in case_records_raw], axis=0)
    # Strictly use dir_a_top20 (never clipped dir_a_lp256, which saturates at 1.0) for OOF logit-space gating.
    ca_top20 = np.stack([np.asarray(r["ca_top20"], dtype=np.float64) for r in case_records_raw], axis=0)
    ca_logits = prob_to_logit(ca_top20, eps=1e-5).astype(np.float64)
    has_mask = np.asarray([int(r["seg_ca_vox"][0]) > 0 for r in case_records_raw], dtype=bool)

    ptr = np.zeros(n_cases + 1, dtype=np.int64)
    for i, r in enumerate(case_records_raw):
        ptr[i + 1] = ptr[i] + int(np.asarray(r["y_slice"]).shape[0])
    y_sl_all = np.concatenate([np.asarray(r["y_slice"], dtype=int) for r in case_records_raw], axis=0)
    sl_top20_all = np.concatenate([np.asarray(r["sl_top20"], dtype=np.float64) for r in case_records_raw], axis=0)

    def _load_mask(r: dict[str, Any]) -> np.ndarray:
        m = r["mask_zyx"]
        if isinstance(m, (str, Path)):
            with np.load(m, allow_pickle=False) as zf:
                return zf["mask"]
        return np.asarray(m, dtype=np.uint8)

    # 1. Raw (un-gated) real 3D evaluation (mask_gt0 -> 100% agreement, exact 3D Dice & EDH Dice).
    raw_eval_recs: list[CaseEvalRecord] = []
    for r in case_records_raw:
        m_zyx = _load_mask(r)
        c_any = bool(np.any(m_zyx > 0))
        c_subs = [SEG_CLASS_NAMES[c] for c in range(1, 6) if np.any(m_zyx == c)]
        raw_eval_recs.append(
            CaseEvalRecord(
                case_id=r["case_id"],
                is_normal=bool(r["is_normal"]),
                pred_zyx=m_zyx,
                gt_zyx=r["gt_zyx"],
                spacing_zyx=tuple(r["spacing_zyx"]),
                voxel_vol_mm3=float(r["voxel_vol_mm3"]),
                y_case=np.asarray(r["y_case"], dtype=int),
                cls_case_prob=np.asarray(r["ca_mprob"], dtype=np.float32),
                cls_any_pred=c_any,
                cls_subtypes_pred=c_subs,
                y_slice=np.asarray(r["y_slice"], dtype=np.float32),
                cls_slice_prob=np.asarray(r["sl_mprob"], dtype=np.float32),
                latency_s=float(r["latency_s"]),
            )
        )
    gt0_ths = {k: 1e-9 for k in CLS_LABEL_NAMES}
    raw_rep = evaluate_cohort(
        raw_eval_recs,
        case_thresholds=gt0_ths,
        slice_thresholds=gt0_ths,
        model_name=f"{variant_id}_raw",
        model_version="v1.0",
    )

    # 2. 5-Fold OOF Logit-Space Synchronized Gate on REAL 3D masks (100% Case/Slice Exact Agreement).
    oof_th_logit = np.zeros(n_cases, dtype=np.float64)
    oof_keep_case = np.zeros(n_cases, dtype=bool)
    oof_sub_ca_ths = np.zeros((n_cases, 6), dtype=np.float64)
    oof_sub_sl_ths = np.zeros((n_cases, 6), dtype=np.float64)
    fold_thresholds: list[float] = []

    for tr_idx, va_idx in folds:
        tr_sl = _expand_case_indices_to_slice_indices(tr_idx, ptr)
        th_lg = _fit_logit_any_gate(
            y_ca[tr_idx, 0],
            ca_logits[tr_idx, 0],
            has_mask[tr_idx],
            is_nb[tr_idx],
            target_nb_spec=target_nb_spec,
            mode=oof_threshold_mode,
        )
        fold_thresholds.append(round(float(th_lg), 4))
        oof_th_logit[va_idx] = th_lg
        oof_keep_case[va_idx] = (ca_logits[va_idx, 0] >= th_lg) & has_mask[va_idx]

        # Fit subtype F1 thresholds strictly on train folds (used for optional subtype pruning if needed,
        # while mask_gt0 keeps 100% synchronized 3D mask truth).
        s_ca = [float(_sigmoid_scalar_or_arr(th_lg))] + [
            _vectorized_best_f1_threshold(y_ca[tr_idx, c], ca_top20[tr_idx, c]) for c in range(1, 6)
        ]
        s_sl = [_vectorized_best_f1_threshold(y_sl_all[tr_sl, c], sl_top20_all[tr_sl, c]) for c in range(6)]
        oof_sub_ca_ths[va_idx] = np.asarray(s_ca, dtype=np.float64)[None, :]
        oof_sub_sl_ths[va_idx] = np.asarray(s_sl, dtype=np.float64)[None, :]

    gated_eval_recs: list[CaseEvalRecord] = []
    gated_npz_records: list[dict[str, Any]] = []
    for i, r in enumerate(case_records_raw):
        m_orig = _load_mask(r)
        if oof_keep_case[i]:
            m_gated = m_orig
            sl_mprob_g = np.asarray(r["sl_mprob"], dtype=np.float32)
            ca_mprob_g = np.asarray(r["ca_mprob"], dtype=np.float32)
        else:
            m_gated = np.zeros_like(m_orig, dtype=np.uint8)
            sl_mprob_g = np.zeros_like(r["sl_mprob"], dtype=np.float32)
            ca_mprob_g = np.zeros_like(r["ca_mprob"], dtype=np.float32)

        c_any = bool(np.any(m_gated > 0))
        c_subs = [SEG_CLASS_NAMES[c] for c in range(1, 6) if np.any(m_gated == c)]

        # Use continuous top20 probabilities for AUROC ranking, with exact synchronized binary predictions
        # from the gated 3D mask (guaranteeing 100% Case/Slice Exact Agreement & Kappa=1.0).
        gated_eval_recs.append(
            CaseEvalRecord(
                case_id=r["case_id"],
                is_normal=bool(r["is_normal"]),
                pred_zyx=m_gated,
                gt_zyx=r["gt_zyx"],
                spacing_zyx=tuple(r["spacing_zyx"]),
                voxel_vol_mm3=float(r["voxel_vol_mm3"]),
                y_case=np.asarray(r["y_case"], dtype=int),
                cls_case_prob=np.asarray(r["ca_top20"], dtype=np.float32),
                cls_any_pred=c_any,
                cls_subtypes_pred=c_subs,
                y_slice=np.asarray(r["y_slice"], dtype=np.float32),
                cls_slice_prob=sl_mprob_g,
                latency_s=float(r["latency_s"]),
            )
        )

        g_ca_vox, g_sl_vox = count_mask_voxels_by_class(m_gated)
        nan_sl = np.full_like(sl_mprob_g, np.nan, dtype=np.float32)
        gated_npz_records.append(
            {
                "case_id": r["case_id"],
                "is_nb80": bool(r["is_normal"]),
                "voxel_volume_ml": float(r["voxel_vol_mm3"]) / 1000.0,
                "spacing_mm": tuple(r["spacing_zyx"]),
                "y_case": np.asarray(r["y_case"], dtype=np.int8),
                "y_slice": np.asarray(r["y_slice"], dtype=np.int8),
                "cls_case_prob": ca_mprob_g,
                "cls_slice_prob": sl_mprob_g,
                "cls_case_logits": prob_to_logit(np.asarray(r["ca_top20"], dtype=np.float32), eps=1e-5),
                "cls_slice_logits": prob_to_logit(np.asarray(r["sl_top20"], dtype=np.float32), eps=1e-5),
                "cls_s1_slice_logits": nan_sl,
                "cls_s2_slice_logits": nan_sl,
                "dir_a_case_prob": ca_mprob_g,
                "dir_a_slice_prob": sl_mprob_g,
                "dir_a_lp256_case_prob": np.asarray(r["ca_lp256"], dtype=np.float32),
                "dir_a_lp256_slice_prob": np.asarray(r["sl_lp256"], dtype=np.float32),
                "dir_a_top20_case_prob": np.asarray(r["ca_top20"], dtype=np.float32),
                "dir_a_top20_slice_prob": np.asarray(r["sl_top20"], dtype=np.float32),
                "seg_case_voxels": np.asarray(r["seg_ca_vox"], dtype=np.int64),
                "seg_slice_voxels": np.asarray(r["seg_sl_vox"], dtype=np.int64),
                "seg_vote_case_voxels": g_ca_vox,
                "seg_vote_slice_voxels": g_sl_vox,
                "seg_slice_max_prob": np.asarray(r["sl_max_prob"], dtype=np.float32),
            }
        )

    # In evaluate_cohort, cls_any_pred & cls_subtypes_pred drive case_agreement, while cls_case_prob
    # drives AUROC; set case_thresholds from mean OOF effective threshold so Case F1/Spec reflect gated calls!
    # For exact binary match with gated mask calls, pass ca_mprob_g into a companion check or compute exact F1/Spec.
    gated_eval_recs_sync = [
        CaseEvalRecord(
            case_id=rec.case_id,
            is_normal=rec.is_normal,
            pred_zyx=rec.pred_zyx,
            gt_zyx=rec.gt_zyx,
            spacing_zyx=rec.spacing_zyx,
            voxel_vol_mm3=rec.voxel_vol_mm3,
            y_case=rec.y_case,
            cls_case_prob=gated_npz_records[idx]["dir_a_case_prob"],
            cls_any_pred=rec.cls_any_pred,
            cls_subtypes_pred=rec.cls_subtypes_pred,
            y_slice=rec.y_slice,
            cls_slice_prob=rec.cls_slice_prob,
            latency_s=rec.latency_s,
        )
        for idx, rec in enumerate(gated_eval_recs)
    ]
    gated_rep = evaluate_cohort(
        gated_eval_recs_sync,
        case_thresholds=gt0_ths,
        slice_thresholds=gt0_ths,
        model_name=f"{variant_id}_oof_logit_sync",
        model_version="v1.0",
    )

    # Exact 3D Dice impact (0 approximation — gated_rep already has exact 3D Dice on all 28 cases!).
    exact_dice = float(gated_rep["group_a_whole_ich"]["diseased"]["dice"]["mean"] or 0.0)
    raw_per_case_map = {r["case_id"]: float(r["whole_ich_dice"]) for r in raw_rep["per_case_metrics"]}
    val_meta = {
        r["case_id"]: {"gt_vol_ml": r["gt_vol_ml"], "size_bucket": r["size_bucket"]}
        for r in raw_rep["per_case_metrics"]
    }
    missed_ids = [
        case_records_raw[i]["case_id"]
        for i in range(n_cases)
        if (not is_nb[i]) and (not bool(oof_keep_case[i]))
    ]
    dice_impact = compute_exact_dice_impact(
        base_eval_rep=raw_rep,
        missed_diseased_ids=missed_ids,
        val_gt_meta=val_meta,
        per_case_dice_map=raw_per_case_map,
    )
    # Cross-check exact recomputed Dice matches gated_rep's direct 3D evaluation!
    assert dice_impact["dice_exact"] is not None
    assert abs(float(dice_impact["dice_exact"]) - exact_dice) < 1e-4

    gd_g = gated_rep["group_d_consistency_and_system"]
    ca_ag = gd_g["cls_seg_agreement"]["case_level"]["all"]
    sl_ag = gd_g["cls_seg_agreement"]["slice_level"]["all"]
    any_sens = float(gated_rep["group_c_classification"]["case_level"]["Any_ICH"]["sensitivity"] or 0.0)

    p3_gates = evaluate_phase3_go_nogo_gates(
        base_report_for_gates=gated_rep,
        dice_impact=dice_impact,
        case_exact_agree_all=float(ca_ag["exact_all_labels_agreement_rate"]),
        case_macro_kappa_all=ca_ag["macro_cohens_kappa"],
        slice_exact_agree_all=float(sl_ag["exact_all_labels_agreement_rate"]),
        case_any_sensitivity=any_sens,
    )

    logit_sweep = logit_threshold_sensitivity_sweep(
        y_any=y_ca[:, 0],
        oof_logits_any=ca_logits[:, 0],
        oof_th_logit=oof_th_logit,
        has_mask=has_mask,
        is_nb=is_nb,
    )

    # Also compute continuous top20 Case AUROC (un-thresholded ranking power).
    from postproc_and_metrics import safe_auroc

    cont_aucs = {lbl: safe_auroc(y_ca[:, i], ca_top20[:, i]) for i, lbl in enumerate(CLS_LABEL_NAMES)}

    fold_th_std = round(float(np.std(fold_thresholds)), 4) if fold_thresholds else 0.0
    summary_entry = {
        "variant_id": variant_id,
        "variant_label": variant_label,
        "upstream_selection_bias_warning": bool(upstream_bias_warning),
        "bias_warning_text": bias_warning_text,
        "oof_threshold_mode": oof_threshold_mode,
        "fold_thresholds": fold_thresholds,
        "fold_threshold_std": fold_th_std,
        "mean_oof_logit_threshold": round(float(np.mean(oof_th_logit)), 4),
        "mean_oof_eff_prob_threshold": round(float(np.mean(_sigmoid_scalar_or_arr(oof_th_logit))), 6),
        "continuous_top20_case_auroc": {k: (None if v is None else round(float(v), 6)) for k, v in cont_aucs.items()},
        "raw_3d_eval": raw_rep,
        "oof_logit_sync_3d_eval": gated_rep,
        "exact_dice_impact": dice_impact,
        "logit_threshold_sensitivity_sweep": logit_sweep,
        "go_nogo_gates_phase3": p3_gates,
    }
    return summary_entry, gated_npz_records


def _infer_p4_probs_6zyx_for_case(
    p4_model: Any,
    img_nii: nib.Nifti1Image,
    device: Any,
    batch_size: int = 16,
    use_tta: bool = True,
    target_hw: tuple[int, int] = (512, 512),
) -> tuple[np.ndarray, float]:
    """Run P4_ep48 2.5D inference on one LAS NIfTI and return native-grid (6, Z, Y, X) float32 probs + latency."""
    import torch
    from train_p4_multitask_tier1 import _build_9ch_uint8, _hu_to_3window_uint8

    img_zyx = np.transpose(np.clip(np.asarray(img_nii.dataobj, dtype=np.float32), -1024.0, 3071.0), (2, 1, 0))
    z_len, orig_h, orig_w = img_zyx.shape
    need_resize = (orig_h, orig_w) != target_hw
    factors = (target_hw[0] / orig_h, target_hw[1] / orig_w)
    x_3ch = np.stack(
        [_hu_to_3window_uint8(zoom(img_zyx[z], factors, order=1) if need_resize else img_zyx[z]) for z in range(z_len)],
        axis=0,
    )
    x_9ch = _build_9ch_uint8(x_3ch)
    x_tensor = torch.from_numpy(x_9ch)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    probs_chunks = []
    with torch.no_grad():
        for start in range(0, x_tensor.shape[0], batch_size):
            b_u8 = x_tensor[start : start + batch_size].to(device, non_blocking=True)
            b_x = (b_u8.float().div_(255.0) - 0.5) / 0.5
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                seg_l, _ = p4_model(b_x)
                if isinstance(seg_l, (list, tuple)):
                    seg_l = seg_l[0]
            seg_p = torch.softmax(seg_l.float(), dim=1)
            if use_tta:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    seg_lf, _ = p4_model(torch.flip(b_x, dims=[-1]))
                    if isinstance(seg_lf, (list, tuple)):
                        seg_lf = seg_lf[0]
                seg_pf = torch.flip(torch.softmax(seg_lf.float(), dim=1), dims=[-1])
                seg_p = 0.5 * (seg_p + seg_pf)
            probs_chunks.append(seg_p.cpu().numpy().astype(np.float32))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # (Z, 6, 512, 512) -> (6, Z, 512, 512) -> resample to native (6, Z, orig_h, orig_w)
    probs_z6hw = np.concatenate(probs_chunks, axis=0)
    probs_6zhw = np.transpose(probs_z6hw, (1, 0, 2, 3))
    probs_6zyx = resample_p4_probs_to_p5_grid(probs_6zhw, (z_len, orig_h, orig_w))
    return probs_6zyx, float(elapsed)


def _format_summary_markdown(entries: list[dict[str, Any]], align_audit: dict[str, Any]) -> str:
    lines = [
        "# Phase 3B-1 — Đánh giá 3D thật: Tắt/bật EDH Voting, lọc cụm vật lý & 3D Softmax Ensemble (108 ca)",
        "",
        f"- **Khóa căn chỉnh không gian Zero-Silent-Mismatch:** `{align_audit['cases_verified']}/108` ca đạt chuẩn LAS, khớp `(6, Z, Y, X)`, tổng xác suất = 1.0 (`max_err = {align_audit['max_simplex_err']:.6f}`), 0 NaN/Inf.",
        "- **Độ chính xác đo đạc:** 100% tính trên **3D mask thật** qua `evaluate_block3.evaluate_cohort` (0 ước lượng cận trên). Toàn bộ ngưỡng đồng bộ tối ưu bằng **Stratified Group 5-Fold OOF CV (`patient_id`)** trong **không gian logit**.",
        "",
        "## 1. Bảng A/B 3D thô (chưa cổng OOF) — Tác động trực tiếp của EDH Voting, `min_cc_mm3` & Ensemble `w`",
        "",
        "| Biến thể | Whole-ICH Dice | MAE (mL) | **EDH Global Dice** | IPH / IVH / SAH / SDH Dice | NB80 Seg Spec | NB80 FP Mean (mL) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in entries:
        r = e["raw_3d_eval"]
        ga = r["group_a_whole_ich"]
        gb = r["group_b_5subtype"]["per_subtype"]
        lines.append(
            f"| {e['variant_id']} | {ga['diseased']['dice']['mean']:.4f} | {ga['diseased']['volume_mae_ml']:.2f} | "
            f"**{gb['EDH']['global_3d_dice']:.4f}** | "
            f"{gb['IPH']['global_3d_dice']:.3f} / {gb['IVH']['global_3d_dice']:.3f} / "
            f"{gb['SAH']['global_3d_dice']:.3f} / {gb['SDH']['global_3d_dice']:.3f} | "
            f"{ga['normal_scans']['seg_any_ich_specificity']*100:.2f}% | {ga['normal_scans']['fp_vol_ml']['mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Bảng sau Cổng Đồng Bộ OOF Logit-Space — Chấm đủ 9/9 cổng Go/No-Go Phase 3 trên 3D mask thật",
            "",
            "| Biến thể | Whole-ICH Dice (Thật) | EDH Global Dice | Case Any Sens (Mất/28) | NB80 Cls / Seg Spec | Any / 5-Sub AUROC | Case / Slice Agree | Case Kappa | Lat (s) | Phase-3 Go/No-Go (9/9) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for e in entries:
        g_rep = e["oof_logit_sync_3d_eval"]
        ga = g_rep["group_a_whole_ich"]
        gb = g_rep["group_b_5subtype"]["per_subtype"]
        gc = g_rep["group_c_classification"]["case_level"]
        gd = g_rep["group_d_consistency_and_system"]
        gates = e["go_nogo_gates_phase3"]
        failed = [
            k for k in (
                "tier1_smoke_dice_ok", "nb_val_cls_specificity_ok", "nb_val_seg_specificity_ok",
                "latency_ok", "case_exact_agreement_ok", "case_kappa_ok",
                "slice_exact_agreement_ok", "clinical_sensitivity_ok",
            )
            if not gates[k]
        ]
        g_str = "**PASS (9/9)**" if gates["all_required_passed"] else f"FAIL ({', '.join(failed)})"
        b_tag = " [P4 BIAS WARN]" if e["upstream_selection_bias_warning"] else ""
        s5_auc = float(np.mean([e["continuous_top20_case_auroc"][s] for s in SUBTYPES_5 if e["continuous_top20_case_auroc"][s] is not None]))
        lines.append(
            f"| {e['variant_id']}{b_tag} | **{ga['diseased']['dice']['mean']:.4f}** | "
            f"{gb['EDH']['global_3d_dice']:.4f} | "
            f"{gc['Any_ICH']['sensitivity']*100:.2f}% ({e['exact_dice_impact']['missed_count']}/28) | "
            f"{gc['Any_ICH']['specificity']*100:.2f}% / {ga['normal_scans']['seg_any_ich_specificity']*100:.2f}% | "
            f"{e['continuous_top20_case_auroc']['Any_ICH']:.4f} / {s5_auc:.4f} | "
            f"{gd['cls_seg_agreement']['case_level']['all']['exact_all_labels_agreement_rate']*100:.1f}% / "
            f"{gd['cls_seg_agreement']['slice_level']['all']['exact_all_labels_agreement_rate']*100:.1f}% | "
            f"{gd['cls_seg_agreement']['case_level']['all']['macro_cohens_kappa']:.4f} | "
            f"{gd['latency_mean_s']:.2f} | {g_str} |"
        )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 3B-1/3B-2 Real 3D Evaluation & Optional Softmax Ensemble.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory (e.g. Drive /phase3b1_3d_ensemble).")
    parser.add_argument(
        "--p4-ckpt",
        type=Path,
        default=None,
        help="Path to P4 best.pt (required unless --pure-p5-only is set).",
    )
    parser.add_argument(
        "--pure-p5-only",
        action="store_true",
        help="Run Track A Pure P5 (vote=off, 0 P4 bias) only without loading P4 checkpoint or running Track B.",
    )
    parser.add_argument("--nnunet-images-tr", type=Path, required=True, help="Path to $nnUNet_raw/Dataset501_BHSD_Tier1/imagesTr.")
    parser.add_argument("--tmp-work-dir", type=Path, default=Path("/content/p3b1_tmp_work"))
    parser.add_argument("--block3-root", type=Path, default=BLOCK3_ROOT)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--nb-val-manifest", type=Path, default=DEFAULT_NB_VAL_MANIFEST)
    parser.add_argument("--raw-bhsd-dir", type=Path, default=DEFAULT_RAW_BHSD)
    parser.add_argument("--dataset-id", type=int, default=501)
    parser.add_argument("--config", type=str, default="3d_fullres")
    parser.add_argument("--plans", type=str, default="nnUNetResEncUNetMPlans")
    parser.add_argument("--trainer", type=str, default="nnUNetTrainer_250epochs")
    parser.add_argument("--fold", type=str, default="0")
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--p4-batch-size", type=int, default=16)
    parser.add_argument("--min-cc-mm3-grid", type=float, nargs="+", default=[0.0, 50.0, 100.0, 150.0])
    parser.add_argument("--ensemble-weights", type=float, nargs="+", default=[0.5, 0.65, 0.8])
    parser.add_argument("--target-nb-spec", type=float, default=0.925)
    parser.add_argument(
        "--oof-threshold-mode",
        choices=("max_sens_spec", "nb_quantile", "both"),
        default="max_sens_spec",
        help="OOF logit threshold calibration mode: max_sens_spec, nb_quantile, or both (default: max_sens_spec).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    device = None
    p4_model = None
    if not args.pure_p5_only:
        if args.p4_ckpt is None:
            parser.error("--p4-ckpt is required unless --pure-p5-only is set")
        import torch
        from model_multitask_p4 import MultiTaskSegResNetDS

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        p4_model = MultiTaskSegResNetDS(in_channels=9, out_channels=6, init_filters=32, dsdepth=3).to(device).eval()
        ckpt = torch.load(args.p4_ckpt, map_location=device, weights_only=False)
        state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        p4_model.load_state_dict(state_dict, strict=True)
        print(f"Loaded P4 checkpoint from {args.p4_ckpt} on {device}")
    else:
        print(f"Running Pure P5 mode (--pure-p5-only, 0 P4 bias) for trainer={args.trainer}")

    case_specs = _load_val_nb80_case_specs(args.val_manifest, args.nb_val_manifest, args.raw_bhsd_dir, args.block3_root)
    assert len(case_specs) == 108, f"Expected 108 Val+NB80 cases, got {len(case_specs)}"

    pred_tmp = args.tmp_work_dir / "nnunet_raw_pred"
    masks_cache = args.tmp_work_dir / "compact_masks"
    if masks_cache.exists():
        shutil.rmtree(masks_cache)
    pred_tmp.mkdir(parents=True, exist_ok=True)
    masks_cache.mkdir(parents=True, exist_ok=True)

    variant_configs = build_variant_configs(
        min_cc_mm3_grid=args.min_cc_mm3_grid,
        ensemble_weights=args.ensemble_weights,
        pure_p5_only=bool(args.pure_p5_only),
    )

    records_by_variant: dict[str, list[dict[str, Any]]] = {vc["id"]: [] for vc in variant_configs}
    max_simplex_err = 0.0
    z_corrs_bhsd_val: list[float] = []
    z_corrs_nb80: list[float] = []

    for start in range(0, len(case_specs), max(1, int(args.chunk_size))):
        chunk = case_specs[start : start + int(args.chunk_size)]
        print(f"Processing chunk {start + 1}..{start + len(chunk)} / {len(case_specs)} ...")
        p5_lat = _run_nnunetv2_predict_chunk(
            chunk_specs=chunk,
            pred_dir=pred_tmp,
            dataset_id=args.dataset_id,
            config=args.config,
            plans=args.plans,
            trainer=args.trainer,
            fold=args.fold,
            disable_tta=True,  # Strictly noTTA for 3B-1/3B-2 (2.5x faster & preserves small lesions).
            nnunet_images_tr=args.nnunet_images_tr,
            checkpoint_name=LOCKED_NNUNET_CHECKPOINT,
        )

        for spec in chunk:
            cid = spec["case_id"]
            is_normal = bool(spec["is_normal"])
            img_nii = nib.load(str(spec["img_path"]))
            ax = "".join(nib.aff2axcodes(img_nii.affine))
            if ax != "LAS":
                raise ValueError(f"Case {cid} image must be LAS, got {ax}")
            sp_xyz = tuple(float(s) for s in img_nii.header.get_zooms()[:3])
            sp_zyx = (sp_xyz[2], sp_xyz[1], sp_xyz[0])
            vox_mm3 = float(sp_xyz[0] * sp_xyz[1] * sp_xyz[2])

            gt_zyx = None
            if spec.get("gt_path") is not None:
                gt_nii = nib.load(str(spec["gt_path"]))
                gt_zyx = np.clip(
                    np.transpose(np.asarray(gt_nii.dataobj, dtype=np.uint8), (2, 1, 0)), 0, 5
                ).astype(np.uint8)
                y_slice = mask_to_slice_cls_targets_np(gt_zyx)
                y_case = (np.max(y_slice, axis=0) > 0.5).astype(int)
            else:
                z_len_img = int(img_nii.shape[2])
                y_slice = np.zeros((z_len_img, 6), dtype=np.float32)
                y_case = np.zeros(6, dtype=int)

            # Load P5 raw mask + 3D probs, then immediately delete raw heavy .npz!
            pred_nii = nib.load(str(pred_tmp / f"{cid}.nii.gz"))
            p5_mask_shape = np.transpose(np.asarray(pred_nii.dataobj, dtype=np.uint8), (2, 1, 0)).shape
            raw_npz_path = pred_tmp / f"{cid}.npz"
            with np.load(raw_npz_path, allow_pickle=False) as zf:
                raw_p = zf["probabilities"] if "probabilities" in zf.files else zf["softmax"]
                probs_p5 = align_nnunet_probs_to_zyx(raw_p, p5_mask_shape)
            raw_npz_path.unlink(missing_ok=True)
            (pred_tmp / f"{cid}.nii.gz").unlink(missing_ok=True)

            # Cache probability tensors per unique weight_p5 for this case.
            probs_by_w: dict[float, np.ndarray] = {1.0: probs_p5}
            p4_lat = 0.0
            if args.pure_p5_only:
                if not np.all(np.isfinite(probs_p5)):
                    raise ValueError(f"Non-finite (NaN/Inf) P5 probabilities detected for {cid}.")
                sum_err_p5 = float(np.max(np.abs(np.sum(probs_p5, axis=0) - 1.0)))
                if sum_err_p5 > 1e-2:
                    raise ValueError(f"P5 probability simplex violation for {cid}: max_err={sum_err_p5:.5f}")
                max_simplex_err = max(max_simplex_err, sum_err_p5)
            else:
                # Run P4_ep48 once per case and align to P5's exact 3D voxel grid.
                probs_p4, p4_lat = _infer_p4_probs_6zyx_for_case(
                    p4_model, img_nii, device, batch_size=args.p4_batch_size, use_tta=True
                )
                case_z_corr_recorded = False
                for w_p5 in args.ensemble_weights:
                    blended, b_audit = verify_and_blend_3d_softmax(
                        probs_p5, probs_p4, weight_p5=float(w_p5), axcodes_img=ax, is_diseased=(not is_normal)
                    )
                    probs_by_w[float(w_p5)] = blended
                    max_simplex_err = max(max_simplex_err, b_audit["sum_err_p5"], b_audit["sum_err_p4"], b_audit["sum_err_blend"])
                    if not case_z_corr_recorded and b_audit["z_profile_corr"] is not None:
                        (z_corrs_nb80 if is_normal else z_corrs_bhsd_val).append(float(b_audit["z_profile_corr"]))
                        case_z_corr_recorded = True
                del probs_p4

            for vc in variant_configs:
                p_use = probs_by_w[vc["weight_p5"]]
                m_zyx = probs_6zyx_to_3d_mask(
                    p_use, voxel_vol_mm3=vox_mm3, min_cc_mm3=vc["min_cc_mm3"], edh_sdh_voting=vc["voting"]
                )
                stats = extract_slice_case_stats_from_probs(p_use, m_zyx)
                m_path = masks_cache / f"{vc['id']}__{cid}.npz"
                np.savez_compressed(m_path, mask=m_zyx)

                lat_total = p5_lat if vc["weight_p5"] == 1.0 else (p5_lat + p4_lat)
                records_by_variant[vc["id"]].append(
                    {
                        "case_id": cid,
                        "is_normal": is_normal,
                        "mask_zyx": m_path,
                        "gt_zyx": gt_zyx,
                        "spacing_zyx": sp_zyx,
                        "voxel_vol_mm3": vox_mm3,
                        "y_case": y_case,
                        "y_slice": y_slice,
                        "latency_s": lat_total,
                        **stats,
                    }
                )

            del probs_by_w, probs_p5

    # Stratified Group 5-Fold OOF CV by patient_id.
    cids_arr = np.asarray([s["case_id"] for s in case_specs])
    is_nb_arr = np.asarray([bool(s["is_normal"]) for s in case_specs], dtype=bool)
    folds, cv_audit = build_patient_stratified_folds(cids_arr, is_nb_arr, n_splits=5, seed=args.seed)

    entries, best_entry, best_npz_recs = evaluate_variants_across_modes(
        variant_configs=variant_configs,
        records_by_variant=records_by_variant,
        folds=folds,
        target_nb_spec=args.target_nb_spec,
        oof_threshold_mode=args.oof_threshold_mode,
    )

    align_audit = build_spatial_alignment_audit(
        cases_verified=len(case_specs),
        max_simplex_err=max_simplex_err,
        z_corrs_bhsd_val=z_corrs_bhsd_val,
        z_corrs_nb80=z_corrs_nb80,
        pure_p5_only=bool(args.pure_p5_only),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    phase_label = (
        f"3B-2 (Pure P5 3D Evaluation, trainer={args.trainer}, 0 P4 bias)"
        if args.pure_p5_only
        else "3B-1 (0-Retrain Real 3D Evaluation & Softmax Ensemble)"
    )
    summary_payload = {
        "phase": phase_label,
        "trainer": args.trainer,
        "checkpoint_name": LOCKED_NNUNET_CHECKPOINT,
        "pure_p5_only": bool(args.pure_p5_only),
        "test_csv_touched": False,
        "oof_threshold_mode": args.oof_threshold_mode,
        "cv_audit": cv_audit,
        "spatial_alignment_audit": align_audit,
        "best_variant_id": None if best_entry is None else best_entry["variant_id"],
        "variants": entries,
    }
    (args.out_dir / "phase3b1_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    md_text = _format_summary_markdown(entries, align_audit)
    (args.out_dir / "phase3b1_report.md").write_text(md_text, encoding="utf-8")

    # Compact CSV table.
    csv_cols = [
        "variant_id", "oof_threshold_mode", "fold_threshold_std", "bias_warn", "raw_whole_dice", "raw_edh_dice",
        "raw_nb80_seg_spec", "oof_whole_dice", "oof_mae_ml", "oof_edh_dice", "oof_case_any_sens", "oof_missed_count",
        "oof_nb80_cls_spec", "oof_nb80_seg_spec", "oof_case_agree", "oof_slice_agree",
        "oof_case_kappa", "latency_mean_s", "all_9_gates_passed",
    ]
    with (args.out_dir / "phase3b1_comparison_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for e in entries:
            rr = e["raw_3d_eval"]
            gr = e["oof_logit_sync_3d_eval"]
            w.writerow(
                {
                    "variant_id": e["variant_id"],
                    "oof_threshold_mode": e["oof_threshold_mode"],
                    "fold_threshold_std": e["fold_threshold_std"],
                    "bias_warn": e["upstream_selection_bias_warning"],
                    "raw_whole_dice": rr["group_a_whole_ich"]["diseased"]["dice"]["mean"],
                    "raw_edh_dice": rr["group_b_5subtype"]["per_subtype"]["EDH"]["global_3d_dice"],
                    "raw_nb80_seg_spec": rr["group_a_whole_ich"]["normal_scans"]["seg_any_ich_specificity"],
                    "oof_whole_dice": gr["group_a_whole_ich"]["diseased"]["dice"]["mean"],
                    "oof_mae_ml": gr["group_a_whole_ich"]["diseased"]["volume_mae_ml"],
                    "oof_edh_dice": gr["group_b_5subtype"]["per_subtype"]["EDH"]["global_3d_dice"],
                    "oof_case_any_sens": gr["group_c_classification"]["case_level"]["Any_ICH"]["sensitivity"],
                    "oof_missed_count": e["exact_dice_impact"]["missed_count"],
                    "oof_nb80_cls_spec": gr["group_c_classification"]["case_level"]["Any_ICH"]["specificity"],
                    "oof_nb80_seg_spec": gr["group_a_whole_ich"]["normal_scans"]["seg_any_ich_specificity"],
                    "oof_case_agree": gr["group_d_consistency_and_system"]["cls_seg_agreement"]["case_level"]["all"]["exact_all_labels_agreement_rate"],
                    "oof_slice_agree": gr["group_d_consistency_and_system"]["cls_seg_agreement"]["slice_level"]["all"]["exact_all_labels_agreement_rate"],
                    "oof_case_kappa": gr["group_d_consistency_and_system"]["cls_seg_agreement"]["case_level"]["all"]["macro_cohens_kappa"],
                    "latency_mean_s": gr["group_d_consistency_and_system"]["latency_mean_s"],
                    "all_9_gates_passed": e["go_nogo_gates_phase3"]["all_required_passed"],
                }
            )

    if best_npz_recs is not None:
        save_val_nb80_predictions_npz(args.out_dir / "phase3b1_best_val_nb80_preds.npz", best_npz_recs)

    # Clean up temporary SSD mask cache cleanly.
    shutil.rmtree(masks_cache, ignore_errors=True)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(md_text)
    print(f"Wrote Phase 3B-1 outputs -> {args.out_dir} (best={summary_payload['best_variant_id']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
