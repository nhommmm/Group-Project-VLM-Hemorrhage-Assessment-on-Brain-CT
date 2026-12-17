"""Phase 4 — Discrepancy & Uncertainty Alert + Block 5 VLM Exporter (findings.schema.json v1.0).

Pure-Python / NumPy implementation (0 GPU required) using the frozen Phase 3B-2 Pure P5
configuration (`TrackA_P5_voteoff_cc0__nb_quantile`, `tau_logit = 3.3589`, `logit_eps = 1e-5`).

Zero-Trust data invariants:
- Never touches `manifests/splits/test.csv`.
- Strictly separates raw pre-gate segmentation (`seg_case_voxels`/`seg_slice_voxels`) from
  post-gate segmentation (`seg_vote_case_voxels`/`seg_vote_slice_voxels` or single-`tau_logit`
  re-gated masks) so raw voxels are NEVER misread as final post-gate masks.
- Enforces `LAS` orientation, 0-based slice indexing matching `case_slice_ptr`, exact
  volume arithmetic (`total_vol_ml == sum(subtype_vols_ml)`), and 100% `findings.schema.json v1.0`
  compliance (`additionalProperties: false` preserved; structured Phase 4 alerts go inside
  `warnings[]` and a parallel VLM handoff sidecar).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
if str(TOOLS_SRC) not in sys.path:
    sys.path.insert(0, str(TOOLS_SRC))

from consistency_check import (  # noqa: E402
    SUBTYPES,
    assess_consistency,
    attach_consistency_to_findings,
)
from eval_baseline_val_nb import CLS_LABEL_NAMES, count_mask_voxels_by_class  # noqa: E402
from postproc_and_metrics import (  # noqa: E402
    SEG_TO_CLS_IDX,
    aggregate_z_scores,
    spatial_topk_mean,
)
from validate_output import validate_findings  # noqa: E402

DEFAULT_FROZEN_CONFIG_PATH: Path = (
    BLOCK3_ROOT / "configs" / "frozen_phase3_consensus_config.json"
)

TRIAGE_PRIORITIES: tuple[str, ...] = (
    "STAT_HIGH_CONFIDENCE",
    "URGENT_REVIEW_BORDERLINE",
    "ROUTINE_REVIEW_SUPPRESSED",
    "CLEAR_NORMAL",
)


def load_frozen_phase3_config(config_path: Path = DEFAULT_FROZEN_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate required keys of the frozen Phase 3 -> Phase 4/5 consensus config."""
    path = Path(config_path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key in ("variant_id", "model", "postprocessing", "sync_gate", "phase4_alert_thresholds"):
        if key not in cfg:
            raise KeyError(f"Frozen Phase 3 config {path} missing required section {key!r}")
    if cfg["sync_gate"].get("gate_space") != "logit":
        raise ValueError(f"Frozen gate_space must be 'logit', got {cfg['sync_gate'].get('gate_space')!r}")
    return cfg


def compute_config_hash(config: dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of canonical JSON config for findings.json `config_hash`."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def prob_to_logit_scalar(prob: float, eps: float = 1e-5) -> float:
    """Convert probability in [0, 1] to logit with exact clipping eps (matches Phase 3B-1/3B-2)."""
    p = float(np.clip(float(prob), float(eps), 1.0 - float(eps)))
    return float(math.log(p / (1.0 - p)))


def sigmoid_scalar(z: float) -> float:
    """Numerically stable scalar sigmoid."""
    zc = max(-40.0, min(40.0, float(z)))
    return float(1.0 / (1.0 + math.exp(-zc)))


def _validate_voxel_totals(case_vox: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(case_vox, dtype=np.int64)
    if arr.shape != (6,):
        raise ValueError(f"Expected {label} shape (6,), got {arr.shape}")
    if np.any(arr < 0):
        raise ValueError(f"Negative voxel count detected in {label}: {arr.tolist()}")
    sub_sum = int(np.sum(arr[1:6]))
    if int(arr[0]) != sub_sum:
        raise ValueError(
            f"Arithmetic integrity violation in {label}: Any_ICH voxels ({int(arr[0])}) != sum(5 subtypes) ({sub_sum})"
        )
    return arr


def _voxels_to_exact_volumes_ml(case_vox: np.ndarray, voxel_vol_ml: float) -> tuple[float, dict[str, float]]:
    """Compute per-subtype mL volumes and exact total mL = sum(subtype mL) with zero rounding drift."""
    arr = _validate_voxel_totals(case_vox, "case_voxels")
    v_ml = float(voxel_vol_ml)
    if v_ml <= 0.0 or not math.isfinite(v_ml):
        raise ValueError(f"voxel_vol_ml must be finite and > 0, got {voxel_vol_ml}")
    sub_vols = {
        s_name: round(float(arr[idx + 1]) * v_ml, 6)
        for idx, s_name in enumerate(SUBTYPES)
    }
    total_vol = round(sum(sub_vols.values()), 6)
    return total_vol, sub_vols


def apply_frozen_logit_gate(
    raw_seg_case_voxels: np.ndarray,
    raw_seg_slice_voxels: np.ndarray,
    case_any_ich_prob: float,
    tau_logit: float = 3.3589,
    logit_eps: float = 1e-5,
) -> dict[str, Any]:
    """Apply frozen Phase 3B-2 logit-space gate strictly to raw segmentation counts.

    Returns both raw and post-gate arrays explicitly so callers never confuse pre-gate and post-gate voxels.
    """
    raw_ca = _validate_voxel_totals(raw_seg_case_voxels, "raw_seg_case_voxels")
    raw_sl = np.asarray(raw_seg_slice_voxels, dtype=np.int64)
    if raw_sl.ndim != 2 or raw_sl.shape[1] != 6:
        raise ValueError(f"Expected raw_seg_slice_voxels shape (Z, 6), got {raw_sl.shape}")
    if int(np.sum(raw_sl[:, 0])) != int(raw_ca[0]):
        raise ValueError(
            f"Slice-to-case voxel sum mismatch: sum(slice[:,0])={int(np.sum(raw_sl[:, 0]))} != case[0]={int(raw_ca[0])}"
        )

    case_logit = prob_to_logit_scalar(case_any_ich_prob, eps=logit_eps)
    raw_has_mask = int(raw_ca[0]) > 0
    post_gate_any = bool((case_logit >= float(tau_logit)) and raw_has_mask)

    if post_gate_any:
        post_ca = raw_ca.copy()
        post_sl = raw_sl.copy()
    else:
        post_ca = np.zeros(6, dtype=np.int64)
        post_sl = np.zeros_like(raw_sl, dtype=np.int64)

    return {
        "case_any_ich_logit": case_logit,
        "tau_logit": float(tau_logit),
        "raw_has_mask": raw_has_mask,
        "post_gate_any_ich": post_gate_any,
        "raw_seg_case_voxels": raw_ca,
        "raw_seg_slice_voxels": raw_sl,
        "post_gate_case_voxels": post_ca,
        "post_gate_slice_voxels": post_sl,
    }


def _extract_positive_slices_0based(slice_voxels: np.ndarray) -> tuple[list[int], int | None]:
    """Return 0-based LAS slice indices with foreground voxels and peak-volume slice index."""
    fg_counts = np.asarray(slice_voxels[:, 0], dtype=np.int64)
    pos_idx = [int(z) for z in np.where(fg_counts > 0)[0]]
    if not pos_idx:
        return [], None
    peak_z = int(np.argmax(fg_counts))
    return pos_idx, peak_z


def _determine_triage_priority(
    post_gate_any_ich: bool,
    cls_seg_conflict: bool,
    borderline_gate_confidence: bool,
    gate_suppressed_raw_lesion: bool,
) -> str:
    """Deterministic clinical triage priority tier."""
    if cls_seg_conflict or borderline_gate_confidence:
        return "URGENT_REVIEW_BORDERLINE"
    if post_gate_any_ich:
        return "STAT_HIGH_CONFIDENCE"
    if gate_suppressed_raw_lesion:
        return "ROUTINE_REVIEW_SUPPRESSED"
    return "CLEAR_NORMAL"


def _build_vlm_clinical_summary(
    case_id: str,
    post_gate_any_ich: bool,
    case_logit: float,
    tau_logit: float,
    post_total_vol_ml: float,
    post_sub_vols_ml: dict[str, float],
    post_subtypes: list[str],
    post_peak_slice: int | None,
    post_pos_slices: list[int],
    num_slices: int,
    triage_priority: str,
    flags: dict[str, bool],
    consistency_status: str,
    raw_suppressed_vol_ml: float,
    raw_suppressed_subtypes: list[str],
    raw_peak_slice: int | None,
) -> str:
    """Build deterministic, zero-hallucination clinical summary grounded strictly in measured values."""
    parts: list[str] = [f"Case {case_id} (LAS, {num_slices} slices):"]
    if post_gate_any_ich:
        sub_str = ", ".join(f"{s}={post_sub_vols_ml[s]:.4f} mL" for s in post_subtypes)
        parts.append(
            f"ICH POSITIVE (total={post_total_vol_ml:.4f} mL; subtypes: {sub_str}; "
            f"Any_ICH logit={case_logit:.4f} vs tau={tau_logit:.4f}; "
            f"positive slices 0-based={len(post_pos_slices)}, peak z={post_peak_slice})."
        )
    else:
        parts.append(
            f"ICH NEGATIVE post-gate (0.0000 mL; Any_ICH logit={case_logit:.4f} vs tau={tau_logit:.4f})."
        )

    alert_notes: list[str] = []
    if flags["cls_seg_conflict"]:
        alert_notes.append(f"Cls-Seg conflict ({consistency_status})")
    if flags["borderline_gate_confidence"]:
        alert_notes.append(f"borderline gate confidence (|logit - tau|={abs(case_logit - tau_logit):.4f} <= 1.5)")
    if flags["gate_suppressed_raw_lesion"]:
        sup_str = ", ".join(raw_suppressed_subtypes) if raw_suppressed_subtypes else "none"
        alert_notes.append(
            f"gate suppressed raw lesion ({raw_suppressed_vol_ml:.4f} mL; subtypes=[{sup_str}]; raw peak z={raw_peak_slice})"
        )
    if flags["micro_volume_finding"]:
        alert_notes.append(f"micro-volume finding ({post_total_vol_ml:.4f} mL < 0.5000 mL)")

    if alert_notes:
        parts.append(f"Triage={triage_priority}; alerts: {'; '.join(alert_notes)}.")
    else:
        parts.append(f"Triage={triage_priority}; consistency={consistency_status}; no review alerts.")
    return " ".join(parts)


def build_phase4_case_output(
    case_id: str,
    raw_seg_case_voxels: np.ndarray,
    raw_seg_slice_voxels: np.ndarray,
    dir_a_top20_case_prob: np.ndarray,
    voxel_volume_ml: float,
    config: dict[str, Any],
    *,
    post_gate_case_voxels_override: np.ndarray | None = None,
    post_gate_slice_voxels_override: np.ndarray | None = None,
    independent_cls_any_ich: bool | None = None,
    independent_cls_subtypes: list[str] | set[str] | None = None,
    independent_cls_presence_label: str | None = None,
    coordinate_system: str = "LAS",
    weights_hash: str = "sha256:nnUNetTrainer_500epochs_NBCalib_fold0_checkpoint_final",
    created_at_utc: str | None = None,
    source_artifact_ids: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build (findings_v1_doc, phase4_vlm_sidecar_record) for one case.

    Guarantees:
    - `findings_v1_doc` strictly validates against `findings.schema.json v1.0` (`validate_findings == []`).
    - `phase4_vlm_sidecar_record` exposes rich structured `discrepancy_alert`, `clinical_review_flags`,
      `triage_priority`, `vlm_clinical_summary`, raw vs post-gate volumes (exact arithmetic), and 0-based LAS slices.
    - When `post_gate_case_voxels_override` is None, applies frozen `tau_logit` directly to `raw_seg_case_voxels`.
    """
    if coordinate_system != "LAS":
        raise ValueError(f"Phase 4 requires canonical LAS orientation, got {coordinate_system!r}")

    top20 = np.asarray(dir_a_top20_case_prob, dtype=np.float64)
    if top20.shape != (6,):
        raise ValueError(f"Expected dir_a_top20_case_prob shape (6,), got {top20.shape}")

    sg = config["sync_gate"]
    p4_th = config["phase4_alert_thresholds"]
    tau_logit = float(sg["tau_logit"])
    logit_eps = float(sg["logit_eps"])
    borderline_hw = float(p4_th["borderline_logit_half_width"])
    micro_vol_th = float(p4_th["micro_volume_ml_threshold"])

    gated = apply_frozen_logit_gate(
        raw_seg_case_voxels=raw_seg_case_voxels,
        raw_seg_slice_voxels=raw_seg_slice_voxels,
        case_any_ich_prob=float(top20[0]),
        tau_logit=tau_logit,
        logit_eps=logit_eps,
    )
    case_logit = float(gated["case_any_ich_logit"])
    raw_ca = gated["raw_seg_case_voxels"]
    raw_sl = gated["raw_seg_slice_voxels"]

    if post_gate_case_voxels_override is not None:
        post_ca = _validate_voxel_totals(post_gate_case_voxels_override, "post_gate_case_voxels_override")
        if post_gate_slice_voxels_override is None:
            raise ValueError("post_gate_slice_voxels_override is required when post_gate_case_voxels_override is set")
        post_sl = np.asarray(post_gate_slice_voxels_override, dtype=np.int64)
        if post_sl.shape != raw_sl.shape:
            raise ValueError(f"post_gate_slice_voxels_override shape {post_sl.shape} != raw {raw_sl.shape}")
        if int(np.sum(post_sl[:, 0])) != int(post_ca[0]):
            raise ValueError("post_gate_slice_voxels_override sum does not match post_gate_case_voxels_override[0]")
        post_gate_any = int(post_ca[0]) > 0
    else:
        post_ca = gated["post_gate_case_voxels"]
        post_sl = gated["post_gate_slice_voxels"]
        post_gate_any = bool(gated["post_gate_any_ich"])

    raw_total_vol_ml, raw_sub_vols_ml = _voxels_to_exact_volumes_ml(raw_ca, voxel_volume_ml)
    post_total_vol_ml, post_sub_vols_ml = _voxels_to_exact_volumes_ml(post_ca, voxel_volume_ml)

    raw_subtypes = [s for idx, s in enumerate(SUBTYPES) if int(raw_ca[idx + 1]) > 0]
    post_subtypes = [s for idx, s in enumerate(SUBTYPES) if int(post_ca[idx + 1]) > 0]

    num_slices = int(raw_sl.shape[0])
    raw_pos_slices, raw_peak_slice = _extract_positive_slices_0based(raw_sl)
    post_pos_slices, post_peak_slice = _extract_positive_slices_0based(post_sl)

    # Cls-Seg consistency check (Pure P5 post-gate -> consistent; 2-branch inputs -> detects conflicts!).
    cls_any = post_gate_any if independent_cls_any_ich is None else bool(independent_cls_any_ich)
    cls_subs = post_subtypes if independent_cls_subtypes is None else list(independent_cls_subtypes)
    consistency_res = assess_consistency(
        cls_any_ich=cls_any,
        cls_subtypes_present=cls_subs,
        seg_has_mask=post_gate_any,
        seg_subtypes_present=post_subtypes,
        seg_max_slice=post_peak_slice,
        cls_presence_label=independent_cls_presence_label,
    )
    consistency_status = str(consistency_res["status"])
    cls_seg_conflict = bool(consistency_res["needs_review"])

    # Phase 4 clinical review flags.
    borderline_gate_confidence = bool(abs(case_logit - tau_logit) <= borderline_hw)
    gate_suppressed_raw_lesion = bool((int(raw_ca[0]) > 0) and (not post_gate_any))
    micro_volume_finding = bool(post_gate_any and (post_total_vol_ml < micro_vol_th))

    raw_suppressed_vol_ml = raw_total_vol_ml if gate_suppressed_raw_lesion else 0.0
    raw_suppressed_sub_vols_ml = (
        dict(raw_sub_vols_ml) if gate_suppressed_raw_lesion else {s: 0.0 for s in SUBTYPES}
    )
    raw_suppressed_subtypes = list(raw_subtypes) if gate_suppressed_raw_lesion else []

    clinical_review_flags = {
        "cls_seg_conflict": cls_seg_conflict,
        "borderline_gate_confidence": borderline_gate_confidence,
        "gate_suppressed_raw_lesion": gate_suppressed_raw_lesion,
        "micro_volume_finding": micro_volume_finding,
    }
    any_alert = any(clinical_review_flags.values())
    triage_priority = _determine_triage_priority(
        post_gate_any_ich=post_gate_any,
        cls_seg_conflict=cls_seg_conflict,
        borderline_gate_confidence=borderline_gate_confidence,
        gate_suppressed_raw_lesion=gate_suppressed_raw_lesion,
    )

    vlm_summary = _build_vlm_clinical_summary(
        case_id=case_id,
        post_gate_any_ich=post_gate_any,
        case_logit=case_logit,
        tau_logit=tau_logit,
        post_total_vol_ml=post_total_vol_ml,
        post_sub_vols_ml=post_sub_vols_ml,
        post_subtypes=post_subtypes,
        post_peak_slice=post_peak_slice,
        post_pos_slices=post_pos_slices,
        num_slices=num_slices,
        triage_priority=triage_priority,
        flags=clinical_review_flags,
        consistency_status=consistency_status,
        raw_suppressed_vol_ml=raw_suppressed_vol_ml,
        raw_suppressed_subtypes=raw_suppressed_subtypes,
        raw_peak_slice=raw_peak_slice,
    )

    discrepancy_alert = {
        "consistency_status": consistency_status,
        "triage_priority": triage_priority,
        "needs_clinician_review": bool(any_alert),
        "clinical_review_flags": clinical_review_flags,
        "gate_audit": {
            "gate_space": "logit",
            "gate_score_source": str(sg["gate_score_source"]),
            "case_any_ich_prob": round(float(np.clip(top20[0], 0.0, 1.0)), 6),
            "case_any_ich_logit": round(case_logit, 4),
            "tau_logit": round(tau_logit, 4),
            "logit_margin_from_tau": round(case_logit - tau_logit, 4),
            "borderline_logit_range": [round(tau_logit - borderline_hw, 4), round(tau_logit + borderline_hw, 4)],
            "sigmoid_of_tau_logit_ref": round(sigmoid_scalar(tau_logit), 6),
        },
        "raw_suppressed_details": {
            "raw_seg_any_ich_voxels": int(raw_ca[0]),
            "raw_suppressed_vol_ml": raw_suppressed_vol_ml,
            "raw_suppressed_subtype_vols_ml": raw_suppressed_sub_vols_ml,
            "raw_suppressed_subtypes": raw_suppressed_subtypes,
            "raw_positive_slices_0based": raw_pos_slices if gate_suppressed_raw_lesion else [],
            "raw_peak_slice_0based": raw_peak_slice if gate_suppressed_raw_lesion else None,
        },
        "post_gate_quantification": {
            "coordinate_system": coordinate_system,
            "num_slices": num_slices,
            "post_gate_any_ich_voxels": int(post_ca[0]),
            "post_gate_total_vol_ml": post_total_vol_ml,
            "post_gate_subtype_vols_ml": post_sub_vols_ml,
            "post_gate_subtypes": post_subtypes,
            "post_gate_positive_slices_0based": post_pos_slices,
            "post_gate_peak_slice_0based": post_peak_slice,
        },
        "vlm_clinical_summary": vlm_summary,
    }

    # Build strict findings.schema.json v1.0 document (additionalProperties: false at root!).
    space_id = f"{case_id}:block2:v1"
    presence_label = (
        independent_cls_presence_label
        if independent_cls_presence_label in ("positive", "negative", "uncertain")
        else ("positive" if cls_any else "negative")
    )
    subtypes_block = {}
    for idx, s_name in enumerate(SUBTYPES):
        sub_score = float(np.clip(top20[idx + 1], 0.0, 1.0))
        subtypes_block[s_name] = {
            "score": round(sub_score, 6),
            "present": bool(s_name in cls_subs),
        }

    ts_utc = created_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_cfg = config["model"]
    doc: dict[str, Any] = {
        "schema_version": "1.0",
        "case_id": str(case_id),
        "status": "ok",
        "created_at_utc": ts_utc,
        "source_artifact_ids": list(source_artifact_ids) if source_artifact_ids is not None else [f"block3:{case_id}"],
        "model_name": f"{model_cfg['trainer']}__{model_cfg['plans']}__{model_cfg['configuration']}",
        "model_version": str(config["variant_id"]),
        "weights_hash": str(weights_hash),
        "config_hash": compute_config_hash(config),
        "input_space_id": space_id,
        "presence": {
            "label": presence_label,
            "score": round(float(np.clip(top20[0], 0.0, 1.0)), 6),
            "threshold": round(sigmoid_scalar(tau_logit), 6),
        },
        "subtypes": subtypes_block,
        "masks": {
            "ich": {"artifact": f"{case_id}_mask_ich.nii.gz", "space_id": space_id} if post_gate_any else None,
            "subtype": {"artifact": f"{case_id}_mask_subtype.nii.gz", "space_id": space_id} if post_gate_any else None,
        },
        "localization": {
            "status": "mask-derived" if post_gate_any else "none",
            "side": "unknown" if post_gate_any else None,
            "regions": [],
            "coordinate_system": coordinate_system,
        },
        "heatmaps": [],
        "warnings": [],
        "errors": [],
    }

    doc = attach_consistency_to_findings(doc, consistency_res)
    if any_alert:
        doc["warnings"].append(
            {
                "code": "PHASE4_DISCREPANCY_ALERT",
                "consistency_status": consistency_status,
                "triage_priority": triage_priority,
                "clinical_review_flags": clinical_review_flags,
                "discrepancy_alert": discrepancy_alert,
                "message": vlm_summary,
            }
        )

    schema_errors = validate_findings(doc)
    if schema_errors:
        raise ValueError(f"Generated findings.json v1.0 failed schema validation for {case_id}: {schema_errors}")

    sidecar = {
        "schema_version": "1.0",
        "case_id": str(case_id),
        "variant_id": str(config["variant_id"]),
        "config_hash": doc["config_hash"],
        "consistency_status": consistency_status,
        "triage_priority": triage_priority,
        "clinical_review_flags": clinical_review_flags,
        "discrepancy_alert": discrepancy_alert,
        "vlm_clinical_summary": vlm_summary,
    }
    return doc, sidecar


def assess_case_from_3d_probs(
    case_id: str,
    probs_6zyx: np.ndarray,
    voxel_vol_mm3: float,
    config: dict[str, Any],
    axcodes: str = "LAS",
    **kwargs: Any,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    """End-to-end 3D Pure P5 inference helper: (6, Z, Y, X) softmax -> (findings_v1, sidecar, post_gate_mask_zyx)."""
    if axcodes != "LAS":
        raise ValueError(f"Expected LAS volume orientation, got {axcodes!r}")
    probs = np.asarray(probs_6zyx, dtype=np.float32)
    if probs.ndim != 4 or probs.shape[0] != 6:
        raise ValueError(f"Expected probs_6zyx shape (6, Z, Y, X), got {probs.shape}")

    raw_mask = np.argmax(probs, axis=0).astype(np.uint8)
    raw_ca, raw_sl = count_mask_voxels_by_class(raw_mask)

    z_len = int(raw_mask.shape[0])
    ich_prob = np.clip(1.0 - probs[0], 0.0, 1.0)
    sl_top20 = np.zeros((z_len, 6), dtype=np.float64)
    for z in range(z_len):
        sl_top20[z, 0] = spatial_topk_mean(ich_prob[z], 20)
        for seg_ch, cls_col in SEG_TO_CLS_IDX.items():
            sl_top20[z, cls_col] = spatial_topk_mean(probs[seg_ch, z], 20)
    ca_top20 = aggregate_z_scores(sl_top20, mode="top2_mean")

    findings_doc, sidecar = build_phase4_case_output(
        case_id=case_id,
        raw_seg_case_voxels=raw_ca,
        raw_seg_slice_voxels=raw_sl,
        dir_a_top20_case_prob=ca_top20,
        voxel_volume_ml=float(voxel_vol_mm3) / 1000.0,
        config=config,
        coordinate_system=axcodes,
        **kwargs,
    )
    post_gate_any = sidecar["discrepancy_alert"]["post_gate_quantification"]["post_gate_any_ich_voxels"] > 0
    post_mask = raw_mask if post_gate_any else np.zeros_like(raw_mask, dtype=np.uint8)
    return findings_doc, sidecar, post_mask


def evaluate_phase4_npz_cohort(
    npz_path: Path,
    config: dict[str, Any],
    *,
    gate_mode: str = "frozen_single_tau",
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Process a Phase 3B-2 NPZ bundle through Phase 4 alerts & strict schema v1.0 validation.

    Zero-Trust guard:
    - `seg_case_voxels` / `seg_slice_voxels` are RAW pre-gate voxels.
    - `seg_vote_case_voxels` / `seg_vote_slice_voxels` are POST-GATE OOF voxels.
    - `gate_mode="frozen_single_tau"` (default) applies frozen `tau_logit = 3.3589` to RAW voxels
      and cross-checks 1-1 against `seg_vote_case_voxels` (OOF post-gate).
    - `gate_mode="oof_npz"` uses `seg_vote_case_voxels` directly as post-gate while retaining RAW for suppression alerts.
    """
    if gate_mode not in ("frozen_single_tau", "oof_npz"):
        raise ValueError(f"Unsupported gate_mode={gate_mode!r}; expected 'frozen_single_tau' or 'oof_npz'")

    with np.load(npz_path, allow_pickle=False) as d:
        label_names = [str(x) for x in d["label_names"].tolist()]
        if tuple(label_names) != CLS_LABEL_NAMES:
            raise ValueError(f"NPZ label_names mismatch: {label_names} != {list(CLS_LABEL_NAMES)}")
        case_ids = [str(x) for x in d["case_ids"].tolist()]
        is_nb80 = d["is_nb80"].astype(bool)
        voxel_vol_ml = d["voxel_volume_ml"].astype(np.float64)
        ptr = d["case_slice_ptr"].astype(np.int64)
        raw_ca_all = d["seg_case_voxels"].astype(np.int64)
        raw_sl_all = d["seg_slice_voxels"].astype(np.int64)
        oof_post_ca_all = d["seg_vote_case_voxels"].astype(np.int64)
        oof_post_sl_all = d["seg_vote_slice_voxels"].astype(np.int64)
        top20_ca_all = d["dir_a_top20_case_prob"].astype(np.float64)

    n_cases = len(case_ids)
    findings_docs: list[dict[str, Any]] = []
    sidecar_records: list[dict[str, Any]] = []
    schema_pass_count = 0
    single_vs_oof_exact_matches = 0
    arithmetic_integrity_exact_matches = 0

    triage_counts = {k: 0 for k in TRIAGE_PRIORITIES}
    consistency_counts: dict[str, int] = {}
    flag_case_ids: dict[str, list[dict[str, Any]]] = {
        "cls_seg_conflict": [],
        "borderline_gate_confidence": [],
        "gate_suppressed_raw_lesion": [],
        "micro_volume_finding": [],
    }

    for i in range(n_cases):
        s0, s1 = int(ptr[i]), int(ptr[i + 1])
        cid = case_ids[i]
        is_nb = bool(is_nb80[i])

        override_ca = oof_post_ca_all[i] if gate_mode == "oof_npz" else None
        override_sl = oof_post_sl_all[s0:s1] if gate_mode == "oof_npz" else None

        doc, sidecar = build_phase4_case_output(
            case_id=cid,
            raw_seg_case_voxels=raw_ca_all[i],
            raw_seg_slice_voxels=raw_sl_all[s0:s1],
            dir_a_top20_case_prob=top20_ca_all[i],
            voxel_volume_ml=float(voxel_vol_ml[i]),
            config=config,
            post_gate_case_voxels_override=override_ca,
            post_gate_slice_voxels_override=override_sl,
            created_at_utc=created_at_utc,
            source_artifact_ids=[f"phase3b2:{cid}"],
        )

        # Explicit double-check against findings.schema.json v1.0.
        assert validate_findings(doc) == []
        schema_pass_count += 1

        pq = sidecar["discrepancy_alert"]["post_gate_quantification"]
        post_any = pq["post_gate_any_ich_voxels"] > 0
        oof_any = int(oof_post_ca_all[i, 0]) > 0
        if post_any == oof_any:
            single_vs_oof_exact_matches += 1

        sub_vol_sum = round(sum(pq["post_gate_subtype_vols_ml"].values()), 6)
        if abs(pq["post_gate_total_vol_ml"] - sub_vol_sum) < 1e-9:
            arithmetic_integrity_exact_matches += 1

        triage = sidecar["triage_priority"]
        triage_counts[triage] = triage_counts.get(triage, 0) + 1
        c_stat = sidecar["consistency_status"]
        consistency_counts[c_stat] = consistency_counts.get(c_stat, 0) + 1

        flags = sidecar["clinical_review_flags"]
        ga = sidecar["discrepancy_alert"]["gate_audit"]
        rs = sidecar["discrepancy_alert"]["raw_suppressed_details"]
        meta_row = {
            "case_id": cid,
            "cohort": "NB80" if is_nb else "BHSD_Val",
            "case_any_ich_logit": ga["case_any_ich_logit"],
            "post_gate_any_ich": post_any,
            "post_gate_total_vol_ml": pq["post_gate_total_vol_ml"],
            "raw_suppressed_vol_ml": rs["raw_suppressed_vol_ml"],
            "raw_suppressed_subtypes": rs["raw_suppressed_subtypes"],
            "post_gate_subtypes": pq["post_gate_subtypes"],
            "triage_priority": triage,
        }
        for fk in flag_case_ids:
            if flags[fk]:
                flag_case_ids[fk].append(meta_row)

        findings_docs.append(doc)
        sidecar_records.append(sidecar)

    def _split_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        bhsd = sum(1 for r in rows if r["cohort"] == "BHSD_Val")
        nb = sum(1 for r in rows if r["cohort"] == "NB80")
        return {"total": len(rows), "bhsd_val": bhsd, "nb80": nb}

    audit_summary = {
        "phase": "Phase 4 — Discrepancy & Uncertainty Alert + Block 5 VLM Handoff",
        "source_npz": str(npz_path),
        "gate_mode": gate_mode,
        "variant_id": str(config["variant_id"]),
        "config_hash": compute_config_hash(config),
        "tau_logit": float(config["sync_gate"]["tau_logit"]),
        "sigmoid_of_tau_logit_ref": float(config["sync_gate"]["sigmoid_of_tau_logit"]),
        "test_csv_touched": False,
        "total_cases": n_cases,
        "bhsd_val_cases": int(np.sum(~is_nb80)),
        "nb80_cases": int(np.sum(is_nb80)),
        "schema_v1_pass_count": schema_pass_count,
        "schema_v1_all_passed": schema_pass_count == n_cases,
        "single_tau_vs_oof_exact_matches": single_vs_oof_exact_matches,
        "arithmetic_integrity_all_exact": arithmetic_integrity_exact_matches == n_cases,
        "consistency_status_counts": consistency_counts,
        "triage_priority_counts": triage_counts,
        "flag_counts": {k: _split_counts(v) for k, v in flag_case_ids.items()},
        "flagged_cases": flag_case_ids,
    }
    return {
        "audit_summary": audit_summary,
        "findings_v1_docs": findings_docs,
        "sidecar_records": sidecar_records,
    }
