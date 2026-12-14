"""Unit tests for Cls-Seg consensus metrics, Go/No-Go Seg Spec gate, and NPZ export helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import eval_baseline_val_nb as eval_nb  # noqa: E402
from evaluate_block3 import (  # noqa: E402
    CaseEvalRecord,
    compute_binary_agreement,
    compute_case_level_agreement,
    compute_cohens_kappa,
    compute_slice_level_agreement,
    evaluate_cohort,
    evaluate_go_nogo_gates,
)
from postproc_and_metrics import CLS_LABEL_NAMES  # noqa: E402


def test_cohens_kappa_hand_calculated_and_matches_sklearn():
    # Hand calculation:
    # N = 6, both_pos = 2, both_neg = 2, cls_only = 1, seg_only = 1
    # p_o = 4/6 = 2/3, a_pos = 3, b_pos = 3 => p_e = (9 + 9)/36 = 0.5
    # kappa = (2/3 - 1/2) / (1 - 1/2) = 1/3
    a = np.array([1, 1, 0, 0, 1, 0], dtype=int)
    b = np.array([1, 0, 0, 0, 1, 1], dtype=int)
    res = compute_binary_agreement(a, b)
    assert res["n"] == 6
    assert res["agreement_rate"] == pytest.approx(4.0 / 6.0, abs=1e-6)
    assert res["disagreement_rate"] == pytest.approx(2.0 / 6.0, abs=1e-6)
    assert res["cohens_kappa"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert res["cohens_kappa"] == pytest.approx(float(cohen_kappa_score(a, b)), abs=1e-6)
    assert (res["both_pos"], res["both_neg"], res["cls_only_pos"], res["seg_only_pos"]) == (2, 2, 1, 1)

    # Perfect non-constant agreement -> kappa = 1.0
    p_a = np.array([1, 0, 1, 0])
    assert compute_cohens_kappa(p_a, p_a) == pytest.approx(1.0)
    assert compute_cohens_kappa(p_a, p_a) == pytest.approx(float(cohen_kappa_score(p_a, p_a)))

    # Exact opposite non-constant -> kappa = -1.0
    p_b = np.array([0, 1, 0, 1])
    assert compute_cohens_kappa(p_a, p_b) == pytest.approx(-1.0)
    assert compute_cohens_kappa(p_a, p_b) == pytest.approx(float(cohen_kappa_score(p_a, p_b)))


def test_cohens_kappa_degenerate_edge_cases_no_nan_or_crash():
    # Empty arrays -> None
    empty = np.array([], dtype=int)
    empty_res = compute_binary_agreement(empty, empty)
    assert empty_res["n"] == 0
    assert empty_res["agreement_rate"] is None
    assert empty_res["disagreement_rate"] is None
    assert empty_res["cohens_kappa"] is None

    # Both all-0 -> undefined 0/0 -> None (never NaN!), agreement_rate == 1.0
    z4 = np.zeros(4, dtype=int)
    z_res = compute_binary_agreement(z4, z4)
    assert z_res["agreement_rate"] == 1.0
    assert z_res["disagreement_rate"] == 0.0
    assert z_res["cohens_kappa"] is None

    # Both all-1 -> undefined 0/0 -> None (never NaN!), agreement_rate == 1.0
    o4 = np.ones(4, dtype=int)
    o_res = compute_binary_agreement(o4, o4)
    assert o_res["agreement_rate"] == 1.0
    assert o_res["disagreement_rate"] == 0.0
    assert o_res["cohens_kappa"] is None

    # Opposite constant arrays (all-0 vs all-1) -> p_o = 0, p_e = 0 => kappa = 0.0
    opp_res = compute_binary_agreement(z4, o4)
    assert opp_res["agreement_rate"] == 0.0
    assert opp_res["disagreement_rate"] == 1.0
    assert opp_res["cohens_kappa"] == 0.0
    assert opp_res["cohens_kappa"] == pytest.approx(float(cohen_kappa_score(z4, o4)))

    # One constant (all-0), one mixed -> p_o = p_e = 0.5, 1 - p_e = 0.5 => kappa = 0.0
    mixed = np.array([0, 1, 0, 1], dtype=int)
    m0_res = compute_binary_agreement(z4, mixed)
    assert m0_res["agreement_rate"] == 0.5
    assert m0_res["disagreement_rate"] == 0.5
    assert m0_res["cohens_kappa"] == 0.0
    assert m0_res["cohens_kappa"] == pytest.approx(float(cohen_kappa_score(z4, mixed)))

    # One constant (all-1), one mixed -> kappa = 0.0
    m1_res = compute_binary_agreement(o4, mixed)
    assert m1_res["agreement_rate"] == 0.5
    assert m1_res["cohens_kappa"] == 0.0
    assert m1_res["cohens_kappa"] == pytest.approx(float(cohen_kappa_score(o4, mixed)))


def test_case_and_slice_agreement_three_cohort_splits():
    # 2 diseased cases (is_normal=False) + 2 NB80 cases (is_normal=True)
    # Columns: [Any_ICH, EDH, SDH, SAH, IPH, IVH]
    cls_case = np.array(
        [
            [1, 0, 1, 0, 1, 0],  # d1: disagrees on SDH vs seg
            [1, 0, 0, 1, 1, 0],  # d2: exact match
            [0, 0, 0, 0, 0, 0],  # n1: exact match (both clean)
            [0, 0, 0, 0, 0, 0],  # n2: seg_only on Any_ICH + IPH
        ],
        dtype=int,
    )
    seg_case = np.array(
        [
            [1, 0, 0, 0, 1, 0],  # d1
            [1, 0, 0, 1, 1, 0],  # d2
            [0, 0, 0, 0, 0, 0],  # n1
            [1, 0, 0, 0, 1, 0],  # n2
        ],
        dtype=int,
    )
    is_nb = np.array([False, False, True, True], dtype=bool)

    case_ag = compute_case_level_agreement(cls_case, seg_case, is_nb)
    assert case_ag["all"]["n"] == 4
    assert case_ag["bhsd_val"]["n"] == 2
    assert case_ag["nb80"]["n"] == 2

    # Exact-all-labels agreement: d2 and n1 match -> 2/4 all, 1/2 bhsd_val, 1/2 nb80
    assert case_ag["all"]["exact_all_labels_agreement_rate"] == pytest.approx(0.5)
    assert case_ag["all"]["exact_all_labels_disagreement_rate"] == pytest.approx(0.5)
    assert case_ag["bhsd_val"]["exact_all_labels_agreement_rate"] == pytest.approx(0.5)
    assert case_ag["nb80"]["exact_all_labels_agreement_rate"] == pytest.approx(0.5)

    # On bhsd_val, Any_ICH is [1, 1] vs [1, 1] -> agreement 1.0, kappa None (constant)
    assert case_ag["bhsd_val"]["per_label"]["Any_ICH"]["agreement_rate"] == 1.0
    assert case_ag["bhsd_val"]["per_label"]["Any_ICH"]["cohens_kappa"] is None
    # On all, Any_ICH is [1, 1, 0, 0] vs [1, 1, 0, 1] -> p_o = 3/4, p_e = (2*3 + 2*1)/16 = 0.5 -> kappa = 0.5
    assert case_ag["all"]["per_label"]["Any_ICH"]["cohens_kappa"] == pytest.approx(0.5)

    # Slice-level: 2 diseased slices (1 disagree, 1 agree) + 6 clean NB80 slices (all 0 vs all 0)
    # Shows why splitting avoids NB80 clean slices inflating BHSD_Val slice agreement!
    cls_sl = np.zeros((8, 6), dtype=int)
    seg_sl = np.zeros((8, 6), dtype=int)
    cls_sl[0, [0, 2]] = 1  # diseased slice 0: cls predicts SDH, seg predicts IPH
    seg_sl[0, [0, 4]] = 1
    cls_sl[1, [0, 4]] = 1  # diseased slice 1: both agree on Any_ICH + IPH
    seg_sl[1, [0, 4]] = 1
    sl_is_nb = np.array([False, False, True, True, True, True, True, True], dtype=bool)

    sl_ag = compute_slice_level_agreement(cls_sl, seg_sl, sl_is_nb)
    assert sl_ag["all"]["exact_all_labels_agreement_rate"] == pytest.approx(7.0 / 8.0)
    assert sl_ag["bhsd_val"]["exact_all_labels_agreement_rate"] == pytest.approx(0.5)
    assert sl_ag["nb80"]["exact_all_labels_agreement_rate"] == pytest.approx(1.0)
    assert sl_ag["nb80"]["macro_cohens_kappa"] is None  # all NB80 slices are constant 0


def test_go_nogo_gate_requires_seg_specificity_on_nb_val():
    # Regression test mirroring direction_a_lp256_top2_val_opt in step3b1_baseline_val_plus_nb80.json:
    # Cls Any_ICH Spec = 0.9625 (>= 0.90), BUT Seg Any_ICH Spec = 0.075 (< 0.90)!
    mock_report = {
        "group_a_whole_ich": {
            "diseased": {"dice": {"mean": 0.575951}},
            "normal_scans": {"num_cases": 80, "seg_any_ich_specificity": 0.075},
        },
        "group_c_classification": {
            "case_level": {"Any_ICH": {"specificity": 0.9625}},
        },
        "group_d_consistency_and_system": {
            "latency_mean_s": 2.8089,
            "latency_max_s": 5.1784,
            "schema_v1_check_passed": True,
        },
    }
    gates = evaluate_go_nogo_gates(mock_report)
    assert gates["tier1_smoke_dice_ok"] is True
    assert gates["latency_ok"] is True
    assert gates["nb_val_cls_specificity_ok"] is True
    assert gates["nb_val_seg_specificity_ok"] is False
    assert gates["all_required_passed"] is False

    # When Seg Specificity also crosses 0.90, all_required_passed becomes True.
    mock_report["group_a_whole_ich"]["normal_scans"]["seg_any_ich_specificity"] = 0.925
    gates_ok = evaluate_go_nogo_gates(mock_report)
    assert gates_ok["nb_val_seg_specificity_ok"] is True
    assert gates_ok["all_required_passed"] is True

    # Diseased-only cohort (no normal scans): seg_nb_ok is None, gate stays valid.
    mock_report["group_a_whole_ich"]["normal_scans"] = {"num_cases": 0, "seg_any_ich_specificity": None}
    mock_report["group_c_classification"]["case_level"]["Any_ICH"]["specificity"] = None
    gates_dis_only = evaluate_go_nogo_gates(mock_report)
    assert gates_dis_only["nb_val_cls_specificity_ok"] is None
    assert gates_dis_only["nb_val_seg_specificity_ok"] is None
    assert gates_dis_only["all_required_passed"] is True


def test_evaluate_cohort_populates_cls_seg_agreement_without_breaking_existing_metrics():
    ths = {k: 0.5 for k in CLS_LABEL_NAMES}
    gt = np.zeros((4, 8, 8), dtype=np.uint8)
    gt[1:3, 2:6, 2:6] = 2  # IPH
    pred_dis = gt.copy()
    pred_nb_fp = np.zeros((4, 8, 8), dtype=np.uint8)
    pred_nb_fp[0, 1:3, 1:3] = 5  # SDH FP on normal scan

    cls_sl_dis = np.zeros((4, 6), dtype=np.float64)
    cls_sl_dis[1:3, 0] = 0.9
    cls_sl_dis[1:3, 4] = 0.9  # IPH
    y_sl_dis = np.zeros((4, 6), dtype=np.float32)
    y_sl_dis[1:3, 0] = 1.0
    y_sl_dis[1:3, 4] = 1.0

    rec_dis = CaseEvalRecord(
        case_id="val_1",
        is_normal=False,
        pred_zyx=pred_dis,
        gt_zyx=gt,
        spacing_zyx=(5.0, 1.0, 1.0),
        voxel_vol_mm3=5.0,
        y_case=np.array([1, 0, 0, 0, 1, 0], dtype=int),
        cls_case_prob=np.array([0.9, 0.05, 0.05, 0.05, 0.9, 0.05]),
        cls_any_pred=True,
        cls_subtypes_pred=["IPH"],
        y_slice=y_sl_dis,
        cls_slice_prob=cls_sl_dis,
        latency_s=2.0,
    )
    rec_nb = CaseEvalRecord(
        case_id="nb_1",
        is_normal=True,
        pred_zyx=pred_nb_fp,
        gt_zyx=None,
        spacing_zyx=(5.0, 1.0, 1.0),
        voxel_vol_mm3=5.0,
        y_case=np.zeros(6, dtype=int),
        cls_case_prob=np.array([0.05, 0.02, 0.02, 0.02, 0.02, 0.02]),
        cls_any_pred=False,
        cls_subtypes_pred=[],
        y_slice=np.zeros((4, 6), dtype=np.float32),
        cls_slice_prob=np.full((4, 6), 0.02, dtype=np.float64),
        latency_s=1.5,
    )

    rep = evaluate_cohort([rec_dis, rec_nb], case_thresholds=ths, slice_thresholds=ths)
    # Existing Cls Spec = 1.0 (NB clean by Cls), Seg Spec = 0.0 (NB FP by Seg) -> gate MUST fail!
    assert rep["go_nogo_gates"]["nb_val_cls_specificity_ok"] is True
    assert rep["go_nogo_gates"]["nb_val_seg_specificity_ok"] is False
    assert rep["go_nogo_gates"]["all_required_passed"] is False

    ag = rep["group_d_consistency_and_system"]["cls_seg_agreement"]
    assert ag["case_level"]["bhsd_val"]["exact_all_labels_agreement_rate"] == 1.0
    assert ag["case_level"]["nb80"]["exact_all_labels_agreement_rate"] == 0.0
    assert ag["slice_level"]["bhsd_val"]["exact_all_labels_agreement_rate"] == 1.0
    assert ag["slice_level"]["nb80"]["exact_all_labels_agreement_rate"] == pytest.approx(3.0 / 4.0)


def test_npz_prediction_export_and_reload_pure_numpy(tmp_path: Path):
    # Verify count_mask_voxels_by_class aligns strictly to CLS_LABEL_NAMES = [Any_ICH, EDH, SDH, SAH, IPH, IVH].
    mask_val = np.zeros((3, 6, 6), dtype=np.uint8)
    mask_val[0, 0, 0:2] = 1  # EDH (col 1): 2 vox
    mask_val[1, 0, 0:3] = 5  # SDH (col 2): 3 vox
    mask_val[1, 1, 0:4] = 4  # SAH (col 3): 4 vox
    mask_val[2, 0, 0:5] = 2  # IPH (col 4): 5 vox
    mask_val[2, 1, 0:1] = 3  # IVH (col 5): 1 vox

    ca_v, sl_v = eval_nb.count_mask_voxels_by_class(mask_val)
    assert ca_v.tolist() == [15, 2, 3, 4, 5, 1]
    assert sl_v[0].tolist() == [2, 2, 0, 0, 0, 0]
    assert sl_v[1].tolist() == [7, 0, 3, 4, 0, 0]
    assert sl_v[2].tolist() == [6, 0, 0, 0, 5, 1]

    # Verify prob_to_logit clips safely without inf/nan.
    logits = eval_nb.prob_to_logit(np.array([0.0, 0.5, 1.0]))
    assert np.all(np.isfinite(logits))
    assert logits[1] == pytest.approx(0.0, abs=1e-6)
    assert logits[0] < -10.0 and logits[2] > 10.0

    # Round-trip save/load with 1 Val case (3 slices) + 1 NB80 case (2 slices).
    rec_val = {
        "case_id": "ID_val_case_1",
        "is_nb80": False,
        "voxel_volume_ml": 0.00125,
        "spacing_mm": (5.0, 0.5, 0.5),
        "y_case": np.array([1, 1, 1, 1, 1, 1], dtype=np.int8),
        "y_slice": np.ones((3, 6), dtype=np.int8),
        "cls_case_prob": np.full(6, 0.8, dtype=np.float32),
        "cls_slice_prob": np.full((3, 6), 0.7, dtype=np.float32),
        "cls_case_logits": eval_nb.prob_to_logit(np.full(6, 0.8)),
        "cls_slice_logits": eval_nb.prob_to_logit(np.full((3, 6), 0.7)),
        "cls_s1_slice_logits": np.full((3, 6), 0.6, dtype=np.float32),
        "cls_s2_slice_logits": np.full((3, 6), 1.1, dtype=np.float32),
        "dir_a_case_prob": np.full(6, 0.85, dtype=np.float32),
        "dir_a_slice_prob": np.full((3, 6), 0.75, dtype=np.float32),
        "dir_a_lp256_case_prob": np.full(6, 0.9, dtype=np.float32),
        "dir_a_lp256_slice_prob": np.full((3, 6), 0.88, dtype=np.float32),
        "dir_a_top20_case_prob": np.full(6, 0.82, dtype=np.float32),
        "dir_a_top20_slice_prob": np.full((3, 6), 0.8, dtype=np.float32),
        "seg_case_voxels": ca_v,
        "seg_slice_voxels": sl_v,
        "seg_vote_case_voxels": ca_v,
        "seg_vote_slice_voxels": sl_v,
        "seg_slice_max_prob": np.full((3, 6), 0.91, dtype=np.float32),
    }
    rec_nb = {
        "case_id": "ID_nb_case_1",
        "is_nb80": True,
        "voxel_volume_ml": 0.00125,
        "spacing_mm": (5.0, 0.5, 0.5),
        "y_case": np.zeros(6, dtype=np.int8),
        "y_slice": np.zeros((2, 6), dtype=np.int8),
        "cls_case_prob": np.full(6, 0.05, dtype=np.float32),
        "cls_slice_prob": np.full((2, 6), 0.05, dtype=np.float32),
        "cls_case_logits": eval_nb.prob_to_logit(np.full(6, 0.05)),
        "cls_slice_logits": eval_nb.prob_to_logit(np.full((2, 6), 0.05)),
        "cls_s1_slice_logits": np.full((2, 6), -3.0, dtype=np.float32),
        "cls_s2_slice_logits": np.full((2, 6), -2.5, dtype=np.float32),
        "dir_a_case_prob": np.zeros(6, dtype=np.float32),
        "dir_a_slice_prob": np.zeros((2, 6), dtype=np.float32),
        "dir_a_lp256_case_prob": np.full(6, 0.02, dtype=np.float32),
        "dir_a_lp256_slice_prob": np.full((2, 6), 0.02, dtype=np.float32),
        "dir_a_top20_case_prob": np.full(6, 0.01, dtype=np.float32),
        "dir_a_top20_slice_prob": np.full((2, 6), 0.01, dtype=np.float32),
        "seg_case_voxels": np.zeros(6, dtype=np.int64),
        "seg_slice_voxels": np.zeros((2, 6), dtype=np.int64),
        "seg_vote_case_voxels": np.zeros(6, dtype=np.int64),
        "seg_vote_slice_voxels": np.zeros((2, 6), dtype=np.int64),
        "seg_slice_max_prob": np.full((2, 6), 0.04, dtype=np.float32),
    }

    npz_path = eval_nb.save_val_nb80_predictions_npz(tmp_path / "preds.npz", [rec_val, rec_nb])
    assert npz_path.is_file()
    loaded = eval_nb.load_val_nb80_predictions_npz(npz_path)

    for key in eval_nb.PREDS_NPZ_REQUIRED_KEYS:
        assert key in loaded
    assert loaded["label_names"].tolist() == list(CLS_LABEL_NAMES)
    assert loaded["case_ids"].tolist() == ["ID_val_case_1", "ID_nb_case_1"]
    assert loaded["is_nb80"].tolist() == [False, True]
    assert loaded["case_slice_ptr"].tolist() == [0, 3, 5]
    assert loaded["spacing_mm"].shape == (2, 3)
    assert loaded["voxel_volume_ml"].shape == (2,)
    assert loaded["cls_case_prob"].shape == (2, 6)
    assert loaded["cls_slice_prob"].shape == (5, 6)
    assert loaded["cls_s1_slice_logits"].shape == (5, 6)
    assert loaded["cls_s2_slice_logits"].shape == (5, 6)
    assert loaded["seg_slice_max_prob"].shape == (5, 6)

    # Verify slice offset pointer maps case 0 -> slices [0:3] and case 1 -> slices [3:5]
    p0, p1, p2 = loaded["case_slice_ptr"]
    assert np.all(loaded["y_slice"][p0:p1] == 1)
    assert np.all(loaded["y_slice"][p1:p2] == 0)
    assert loaded["seg_case_voxels"][0].tolist() == [15, 2, 3, 4, 5, 1]
    assert loaded["seg_case_voxels"][1].tolist() == [0, 0, 0, 0, 0, 0]
