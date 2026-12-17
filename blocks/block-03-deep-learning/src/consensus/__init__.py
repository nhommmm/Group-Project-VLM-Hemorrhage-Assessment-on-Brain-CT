"""Block 3 Consensus package (Phase 4 Discrepancy & Uncertainty Alert + Block 5 VLM Exporter)."""

from .phase4_discrepancy_alert import (
    DEFAULT_FROZEN_CONFIG_PATH,
    TRIAGE_PRIORITIES,
    apply_frozen_logit_gate,
    assess_case_from_3d_probs,
    build_phase4_case_output,
    compute_config_hash,
    evaluate_phase4_npz_cohort,
    load_frozen_phase3_config,
    prob_to_logit_scalar,
    sigmoid_scalar,
)

__all__ = [
    "DEFAULT_FROZEN_CONFIG_PATH",
    "TRIAGE_PRIORITIES",
    "apply_frozen_logit_gate",
    "assess_case_from_3d_probs",
    "build_phase4_case_output",
    "compute_config_hash",
    "evaluate_phase4_npz_cohort",
    "load_frozen_phase3_config",
    "prob_to_logit_scalar",
    "sigmoid_scalar",
]
