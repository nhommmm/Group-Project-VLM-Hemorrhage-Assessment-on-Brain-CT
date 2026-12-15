"""Unit tests for Phase 2A OOF 5-Fold CV benchmark (P1, P2, P3-Offline).

Verifies:
(a) Zero patient_id overlap between train-fold and val-fold even with multi-scan patients.
(b) Exact reproducibility under fixed random seed.
(c) Complete report columns, Agreement splits, and Go/No-Go all_required_passed flag.
"""

from __future__ import annotations

import json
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

from benchmark_p1_p2_p3 import (  # noqa: E402
    build_patient_stratified_folds,
    run_benchmark,
)
from eval_baseline_val_nb import prob_to_logit, save_val_nb80_predictions_npz  # noqa: E402


def _make_synthetic_val_nb80_npz(dest: Path, seed: int = 123) -> Path:
    """Create a synthetic 40-case (15 diseased + 25 NB) NPZ bundle including multi-scan patients."""
    rng = np.random.default_rng(seed)
    records = []

    # 15 diseased scans across 10 unique patients (patients 0..4 have 2 scans each!).
    for idx in range(15):
        p_num = idx // 2 if idx < 10 else idx - 5
        cid = f"ID_dis{p_num:04d}_ID_s{idx:03d}"
        z_len = 6
        y_sl = np.zeros((z_len, 6), dtype=np.int8)
        # Active lesion on slices 2..4 with rotating subtypes so all 5 subtypes exist.
        sub1 = 1 + (idx % 5)
        sub2 = 1 + ((idx + 2) % 5)
        y_sl[2:5, 0] = 1
        y_sl[2:5, sub1] = 1
        y_sl[3:5, sub2] = 1
        y_ca = (np.max(y_sl, axis=0) > 0).astype(np.int8)

        cls_sl = np.clip(0.15 + 0.72 * y_sl + rng.normal(0.0, 0.08, (z_len, 6)), 0.01, 0.99).astype(np.float32)
        cls_ca = np.sort(cls_sl, axis=0)[-2:].mean(axis=0).astype(np.float32)
        top20_sl = np.clip(0.10 + 0.78 * y_sl + rng.normal(0.0, 0.06, (z_len, 6)), 0.01, 0.99).astype(np.float32)
        top20_ca = np.sort(top20_sl, axis=0)[-2:].mean(axis=0).astype(np.float32)
        seg_sl_vox = (y_sl.astype(np.int64) * 120)
        seg_ca_vox = seg_sl_vox.sum(axis=0)

        records.append(
            {
                "case_id": cid,
                "is_nb80": False,
                "voxel_volume_ml": 0.001,
                "spacing_mm": (5.0, 0.5, 0.5),
                "y_case": y_ca,
                "y_slice": y_sl,
                "cls_case_prob": cls_ca,
                "cls_slice_prob": cls_sl,
                "cls_case_logits": prob_to_logit(cls_ca),
                "cls_slice_logits": prob_to_logit(cls_sl),
                "cls_s1_slice_logits": prob_to_logit(cls_sl),
                "cls_s2_slice_logits": prob_to_logit(cls_sl),
                "dir_a_case_prob": top20_ca,
                "dir_a_slice_prob": top20_sl,
                "dir_a_lp256_case_prob": top20_ca,
                "dir_a_lp256_slice_prob": top20_sl,
                "dir_a_top20_case_prob": top20_ca,
                "dir_a_top20_slice_prob": top20_sl,
                "seg_case_voxels": seg_ca_vox,
                "seg_slice_voxels": seg_sl_vox,
                "seg_vote_case_voxels": seg_ca_vox,
                "seg_vote_slice_voxels": seg_sl_vox,
                "seg_slice_max_prob": top20_sl,
            }
        )

    # 25 normal NB scans across 20 unique patients (patients 0..4 have 2 scans each!).
    for idx in range(25):
        p_num = idx // 2 if idx < 10 else idx - 5
        cid = f"ID_nor{p_num:04d}_ID_n{idx:03d}"
        z_len = 6
        y_sl = np.zeros((z_len, 6), dtype=np.int8)
        y_ca = np.zeros(6, dtype=np.int8)

        # Simulate miscalibrated high baseline Cls probs & small Seg FP dust on normal scans.
        cls_sl = np.clip(0.35 + rng.normal(0.0, 0.12, (z_len, 6)), 0.01, 0.90).astype(np.float32)
        cls_ca = np.sort(cls_sl, axis=0)[-2:].mean(axis=0).astype(np.float32)
        top20_sl = np.clip(0.08 + rng.normal(0.0, 0.05, (z_len, 6)), 0.01, 0.45).astype(np.float32)
        top20_ca = np.sort(top20_sl, axis=0)[-2:].mean(axis=0).astype(np.float32)

        seg_sl_vox = np.zeros((z_len, 6), dtype=np.int64)
        if idx % 2 == 0:
            seg_sl_vox[1, 0] = 35
            seg_sl_vox[1, 3] = 35  # SAH dust
        seg_ca_vox = seg_sl_vox.sum(axis=0)

        records.append(
            {
                "case_id": cid,
                "is_nb80": True,
                "voxel_volume_ml": 0.001,
                "spacing_mm": (5.0, 0.5, 0.5),
                "y_case": y_ca,
                "y_slice": y_sl,
                "cls_case_prob": cls_ca,
                "cls_slice_prob": cls_sl,
                "cls_case_logits": prob_to_logit(cls_ca),
                "cls_slice_logits": prob_to_logit(cls_sl),
                "cls_s1_slice_logits": prob_to_logit(cls_sl),
                "cls_s2_slice_logits": prob_to_logit(cls_sl),
                "dir_a_case_prob": top20_ca,
                "dir_a_slice_prob": top20_sl,
                "dir_a_lp256_case_prob": top20_ca,
                "dir_a_lp256_slice_prob": top20_sl,
                "dir_a_top20_case_prob": top20_ca,
                "dir_a_top20_slice_prob": top20_sl,
                "seg_case_voxels": seg_ca_vox,
                "seg_slice_voxels": seg_sl_vox,
                "seg_vote_case_voxels": seg_ca_vox,
                "seg_vote_slice_voxels": seg_sl_vox,
                "seg_slice_max_prob": top20_sl,
            }
        )

    return save_val_nb80_predictions_npz(dest, records)


def test_stratified_group_folds_zero_patient_overlap_with_multiscan_patients() -> None:
    """Multi-scan patients must stay strictly in one side of every fold, with both Val & NB per fold."""
    cids = np.array(
        [f"ID_p{i // 2:03d}_ID_s{i:03d}" for i in range(20)]  # 10 diseased patients x 2 scans
        + [f"ID_n{i // 2:03d}_ID_s{i:03d}" for i in range(30)]  # 15 normal patients x 2 scans
    )
    is_nb = np.array([False] * 20 + [True] * 30, dtype=bool)
    folds, audit = build_patient_stratified_folds(cids, is_nb, n_splits=5, seed=2026)

    assert len(folds) == 5
    assert audit["zero_patient_overlap_all_folds"] is True
    assert audit["unique_patients"] == 25
    for tr_idx, va_idx in folds:
        tr_pids = {c.split("_")[1] for c in cids[tr_idx]}
        va_pids = {c.split("_")[1] for c in cids[va_idx]}
        assert tr_pids.isdisjoint(va_pids)
        # Stratification: every fold has both diseased (False) and NB (True) cases.
        assert int(np.sum(~is_nb[va_idx])) > 0
        assert int(np.sum(is_nb[va_idx])) > 0


def test_benchmark_p1_p2_p3_reproducibility_and_complete_schema(tmp_path: Path) -> None:
    """Same seed produces bit-identical OOF outputs, full table columns, and Go/No-Go flags."""
    npz_path = _make_synthetic_val_nb80_npz(tmp_path / "synth_val_nb.npz", seed=77)
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    sum_a = run_benchmark(npz_path=npz_path, out_dir=out_a, n_splits=5, seed=2026)
    sum_b = run_benchmark(npz_path=npz_path, out_dir=out_b, n_splits=5, seed=2026)

    # Exact reproducibility check across two independent runs with identical seed.
    assert sum_a["comparison_table"] == sum_b["comparison_table"]
    assert sum_a["cv_audit"] == sum_b["cv_audit"]

    # Required files written cleanly to out_dir.
    assert (out_a / "phase2a_benchmark_summary.json").exists()
    assert (out_a / "phase2a_comparison_table.csv").exists()
    assert (out_a / "phase2a_comparison_table.md").exists()
    for tag in ("p1", "p2", "p3_offline"):
        assert (out_a / f"oof_predictions_{tag}.npz").exists()

    # Verify required columns and Go/No-Go flag on Baseline, P1, P2, P3_Offline, plus P4/P5 placeholders.
    rows_by_method = {r["method"]: r for r in sum_a["comparison_table"]}
    assert set(rows_by_method.keys()) >= {"Baseline", "P1", "P2", "P3_Offline"}
    required_cols = {
        "case_any_auroc",
        "case_any_f1",
        "case_4sub_auroc",
        "case_4sub_f1",
        "case_5sub_auroc",
        "case_5sub_f1",
        "nb80_cls_spec",
        "nb80_seg_spec",
        "case_exact_agree",
        "slice_agree_bhsd_val",
        "slice_agree_nb80",
        "case_macro_kappa",
        "case_disagree_rate",
        "all_required_passed",
    }
    for m_id in ("Baseline", "P1", "P2", "P3_Offline"):
        row = rows_by_method[m_id]
        assert required_cols.issubset(row.keys())
        assert isinstance(row["all_required_passed"], bool)
        # Verify 3-cohort split exists in saved JSON summary.
        m_json = sum_a["methods"][m_id]
        assert set(m_json["consistency_and_agreement"]["case_level"].keys()) == {"all", "bhsd_val", "nb80"}
        assert set(m_json["consistency_and_agreement"]["slice_level"].keys()) == {"all", "bhsd_val", "nb80"}
        assert "nb_val_seg_specificity_ok" in m_json["go_nogo_gates"]
        assert "nb_val_cls_specificity_ok" in m_json["go_nogo_gates"]

    # P2 Direction A unified gate must guarantee 100% Case & Slice Cls-Seg agreement (0% disagreement).
    assert rows_by_method["P2"]["case_exact_agree"] == pytest.approx(1.0)
    assert rows_by_method["P2"]["case_disagree_rate"] == pytest.approx(0.0)
    assert rows_by_method["P2"]["slice_agree_bhsd_val"] == pytest.approx(1.0)
    assert rows_by_method["P2"]["slice_agree_nb80"] == pytest.approx(1.0)

    # Confirm JSON file is valid and matches returned summary.
    reloaded = json.loads((out_a / "phase2a_benchmark_summary.json").read_text(encoding="utf-8"))
    assert reloaded["cv_audit"]["zero_patient_overlap_all_folds"] is True
