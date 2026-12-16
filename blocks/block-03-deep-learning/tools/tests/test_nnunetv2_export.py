"""Pure-Python/NumPy/Nibabel unit tests for P5 nnU-Net v2 export, anti-leakage, and streaming eval."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pytest

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
TOOLS_SCRIPTS = BLOCK3_ROOT / "tools" / "scripts"
for _p in (TOOLS_SRC, TOOLS_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_baseline_val_nb import load_val_nb80_predictions_npz  # noqa: E402
from eval_nnunetv2_val_nb import (  # noqa: E402
    build_arg_parser as build_p5_eval_arg_parser,
    build_nnunetv2_predict_cmd,
    evaluate_nnunetv2_val_nb80,
    extract_compact_case_features_from_nnunet,
    resolve_nnunetv2_results_dir,
)
from export_tier1_to_nnunetv2 import (  # noqa: E402
    NNUNET_LABELS,
    export_tier1_to_nnunetv2,
)


def _make_las_nifti(path: Path, data: np.ndarray, zooms: tuple[float, float, float] = (0.5, 0.5, 5.0)) -> None:
    """Write a synthetic LAS-oriented 3D NIfTI file (X, Y, Z)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # LAS affine: -X (Left), +Y (Anterior), +Z (Superior).
    affine = np.diag([-zooms[0], zooms[1], zooms[2], 1.0])
    nii = nib.Nifti1Image(data, affine)
    nii.header.set_zooms(zooms)
    assert "".join(nib.aff2axcodes(nii.affine)) == "LAS"
    nib.save(nii, str(path))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _build_synthetic_tier1_tree(root: Path) -> dict[str, Path]:
    """Build a minimal synthetic Tier-1 + BHSD Val + NB80 + fake Test directory."""
    raw_bhsd = root / ".data_raw" / "raw_bhsd" / "label_192"
    nb_tr_dir = root / ".data_raw" / "tier1_las" / "nb_train250"
    nb_va_dir = root / ".data_raw" / "tier1_las" / "nb_val80"
    shape_xyz = (16, 16, 4)

    # 2 diseased train + 1 normal train
    tr_dis_1 = "ID_aaaa0001_ID_s001"
    tr_dis_2 = "ID_aaaa0002_ID_s002"
    tr_nb_1 = "ID_aaaa0003_ID_s003"
    # 1 BHSD val (with SDH = 5) + 1 NB80 val
    va_bhsd_1 = "ID_bbbb0001_ID_s004"
    va_nb_1 = "ID_bbbb0002_ID_s005"
    # 1 frozen test (never exported!)
    te_fake_1 = "ID_cccc0001_ID_s006"

    for cid, sub_val, base_dir, is_nb in [
        (tr_dis_1, 1, raw_bhsd, False),   # EDH
        (tr_dis_2, 2, raw_bhsd, False),   # IPH
        (tr_nb_1, 0, nb_tr_dir, True),    # Normal
        (va_bhsd_1, 5, raw_bhsd, False),  # SDH
        (va_nb_1, 0, nb_va_dir, True),    # Normal
    ]:
        img = np.full(shape_xyz, 40.0, dtype=np.float32)
        if is_nb:
            _make_las_nifti(base_dir / f"{cid}.nii.gz", img)
        else:
            _make_las_nifti(base_dir / "images" / f"{cid}.nii.gz", img)
            mask = np.zeros(shape_xyz, dtype=np.uint8)
            mask[4:8, 4:8, 1:3] = sub_val
            _make_las_nifti(base_dir / "ground truths" / f"{cid}.nii.gz", mask)

    tier1_fields = [
        "case_id", "patient_id", "source_dataset", "is_normal", "has_voxel_mask",
        "EDH", "SDH", "SAH", "IPH", "IVH", "rel_image_path", "rel_mask_path",
    ]
    tier1_csv = root / "manifests" / "splits" / "tier1_train_manifest.csv"
    _write_csv(
        tier1_csv,
        tier1_fields,
        [
            {
                "case_id": tr_dis_1, "patient_id": "ID_aaaa0001", "source_dataset": "bhsd_train",
                "is_normal": 0, "has_voxel_mask": 1, "EDH": 1, "SDH": 0, "SAH": 0, "IPH": 0, "IVH": 0,
                "rel_image_path": f".data_raw/raw_bhsd/label_192/images/{tr_dis_1}.nii.gz",
                "rel_mask_path": f".data_raw/raw_bhsd/label_192/ground truths/{tr_dis_1}.nii.gz",
            },
            {
                "case_id": tr_dis_2, "patient_id": "ID_aaaa0002", "source_dataset": "bhsd_train",
                "is_normal": 0, "has_voxel_mask": 1, "EDH": 0, "SDH": 0, "SAH": 0, "IPH": 1, "IVH": 0,
                "rel_image_path": f".data_raw/raw_bhsd/label_192/images/{tr_dis_2}.nii.gz",
                "rel_mask_path": f".data_raw/raw_bhsd/label_192/ground truths/{tr_dis_2}.nii.gz",
            },
            {
                "case_id": tr_nb_1, "patient_id": "ID_aaaa0003", "source_dataset": "mbh_case_normal",
                "is_normal": 1, "has_voxel_mask": 0, "EDH": 0, "SDH": 0, "SAH": 0, "IPH": 0, "IVH": 0,
                "rel_image_path": f".data_raw/tier1_las/nb_train250/{tr_nb_1}.nii.gz",
                "rel_mask_path": "",
            },
        ],
    )

    nb_val_csv = root / "manifests" / "splits" / "nb_val_manifest.csv"
    _write_csv(
        nb_val_csv,
        tier1_fields,
        [
            {
                "case_id": va_nb_1, "patient_id": "ID_bbbb0002", "source_dataset": "mbh_case_normal",
                "is_normal": 1, "has_voxel_mask": 0, "EDH": 0, "SDH": 0, "SAH": 0, "IPH": 0, "IVH": 0,
                "rel_image_path": f".data_raw/tier1_las/nb_val80/{va_nb_1}.nii.gz",
                "rel_mask_path": "",
            }
        ],
    )

    bhsd_fields = ["case_id", "source_uri", "split"]
    val_csv = root / "manifests" / "splits" / "validation.csv"
    _write_csv(
        val_csv,
        bhsd_fields,
        [{"case_id": "bhsd_val1", "source_uri": f"hf://BHSD/{va_bhsd_1}.nii.gz", "split": "validation"}],
    )
    test_csv = root / "manifests" / "splits" / "test.csv"
    _write_csv(
        test_csv,
        bhsd_fields,
        [{"case_id": "bhsd_test1", "source_uri": f"hf://BHSD/{te_fake_1}.nii.gz", "split": "test"}],
    )

    return {
        "root": root,
        "raw_bhsd": raw_bhsd,
        "tier1_csv": tier1_csv,
        "val_csv": val_csv,
        "nb_val_csv": nb_val_csv,
        "test_csv": test_csv,
    }


def test_export_tier1_to_nnunetv2_dataset_json_and_locked_splits(tmp_path: Path) -> None:
    """Export produces valid nnU-Net v2 dataset.json, locked Fold 0 splits_final.json, and 0 test cases."""
    paths = _build_synthetic_tier1_tree(tmp_path / "block3")
    nn_raw = tmp_path / "nnUNet_raw"
    nn_pre = tmp_path / "nnUNet_preprocessed"

    summary = export_tier1_to_nnunetv2(
        nnunet_raw_dir=nn_raw,
        nnunet_preprocessed_dir=nn_pre,
        block3_root=paths["root"],
        tier1_manifest=paths["tier1_csv"],
        val_manifest=paths["val_csv"],
        nb_val_manifest=paths["nb_val_csv"],
        test_manifest=paths["test_csv"],
        raw_bhsd_dir=paths["raw_bhsd"],
        dataset_id=501,
        dataset_name="BHSD_Tier1",
        link_mode="copy",
    )

    ds_dir = nn_raw / "Dataset501_BHSD_Tier1"
    ds_json = json.loads((ds_dir / "dataset.json").read_text(encoding="utf-8"))
    assert ds_json["channel_names"] == {"0": "CT"}
    assert ds_json["labels"] == NNUNET_LABELS
    assert ds_json["labels"] == {"background": 0, "EDH": 1, "IPH": 2, "IVH": 3, "SAH": 4, "SDH": 5}
    assert ds_json["numTraining"] == 5
    assert ds_json["file_ending"] == ".nii.gz"
    assert ds_json["overwrite_image_reader_writer"] == "NibabelIO"

    splits = json.loads((nn_pre / "Dataset501_BHSD_Tier1" / "splits_final.json").read_text(encoding="utf-8"))
    assert len(splits) == 1
    assert len(splits[0]["train"]) == 3
    assert len(splits[0]["val"]) == 2
    assert set(splits[0]["train"]).isdisjoint(set(splits[0]["val"]))
    assert "ID_cccc0001_ID_s006" not in splits[0]["train"]
    assert "ID_cccc0001_ID_s006" not in splits[0]["val"]
    assert summary["leakage_audit"]["zero_leakage_verified"] is True
    assert summary["leakage_audit"]["test_cases_exported"] == 0

    # Normal case received an all-zero uint8 mask matching image shape.
    nb_mask = np.asarray(nib.load(str(ds_dir / "labelsTr" / "ID_bbbb0002_ID_s005.nii.gz")).dataobj)
    assert nb_mask.shape == (16, 16, 4)
    assert int(np.count_nonzero(nb_mask)) == 0

    # Diseased BHSD Val case preserved SDH label 5.
    sdh_mask = np.asarray(nib.load(str(ds_dir / "labelsTr" / "ID_bbbb0001_ID_s004.nii.gz")).dataobj)
    assert set(int(v) for v in np.unique(sdh_mask)) == {0, 5}


def test_export_anti_leakage_rejects_train_val_or_test_overlap(tmp_path: Path) -> None:
    """Any shared patient_id between Train, Val/NB80, or Test must raise ValueError immediately."""
    # Case 1: Train patient leaks into Test.
    paths = _build_synthetic_tier1_tree(tmp_path / "leak_test")
    _write_csv(
        paths["test_csv"],
        ["case_id", "source_uri", "split"],
        [{"case_id": "bhsd_leak", "source_uri": "hf://BHSD/ID_aaaa0001_ID_s999.nii.gz", "split": "test"}],
    )
    with pytest.raises(ValueError, match="Patient overlap"):
        export_tier1_to_nnunetv2(
            nnunet_raw_dir=tmp_path / "nn_raw_1",
            block3_root=paths["root"],
            tier1_manifest=paths["tier1_csv"],
            val_manifest=paths["val_csv"],
            nb_val_manifest=paths["nb_val_csv"],
            test_manifest=paths["test_csv"],
            raw_bhsd_dir=paths["raw_bhsd"],
        )

    # Case 2: Train patient leaks into NB80 Val.
    paths2 = _build_synthetic_tier1_tree(tmp_path / "leak_nb")
    with paths2["nb_val_csv"].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys())
    rows[0]["patient_id"] = "ID_aaaa0003"  # collides with tr_nb_1
    _write_csv(paths2["nb_val_csv"], fields, rows)
    with pytest.raises(ValueError, match="Patient overlap"):
        export_tier1_to_nnunetv2(
            nnunet_raw_dir=tmp_path / "nn_raw_2",
            block3_root=paths2["root"],
            tier1_manifest=paths2["tier1_csv"],
            val_manifest=paths2["val_csv"],
            nb_val_manifest=paths2["nb_val_csv"],
            test_manifest=paths2["test_csv"],
            raw_bhsd_dir=paths2["raw_bhsd"],
        )


def test_eval_nnunetv2_streaming_sdh_mapping_and_cleanup_raw_npz(tmp_path: Path) -> None:
    """Streaming eval deletes raw 3D .npz, preserves SDH->col2 mapping, and saves valid Phase-1 NPZ."""
    paths = _build_synthetic_tier1_tree(tmp_path / "eval_tree")
    pred_dir = tmp_path / "nn_preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    va_bhsd_1 = "ID_bbbb0001_ID_s004"
    va_nb_1 = "ID_bbbb0002_ID_s005"
    shape_xyz = (16, 16, 4)  # -> Z=4, Y=16, X=16

    # Predicted diseased mask (exact SDH = 5 match) + nnU-Net v2 probabilities (6, Z, Y, X).
    pred_dis = np.zeros(shape_xyz, dtype=np.uint8)
    pred_dis[4:8, 4:8, 1:3] = 5
    _make_las_nifti(pred_dir / f"{va_bhsd_1}.nii.gz", pred_dis)

    probs_dis = np.zeros((6, 4, 16, 16), dtype=np.float32)
    probs_dis[0] = 1.0
    probs_dis[0, 1:3, 4:8, 4:8] = 0.05
    probs_dis[5, 1:3, 4:8, 4:8] = 0.95  # SDH channel 5
    raw_npz_dis = pred_dir / f"{va_bhsd_1}.npz"
    np.savez_compressed(raw_npz_dis, probabilities=probs_dis)

    # Predicted normal NB mask (clean all-zero) + probabilities (6, Z, Y, X).
    pred_nb = np.zeros(shape_xyz, dtype=np.uint8)
    _make_las_nifti(pred_dir / f"{va_nb_1}.nii.gz", pred_nb)
    probs_nb = np.zeros((6, 4, 16, 16), dtype=np.float32)
    probs_nb[0] = 1.0
    raw_npz_nb = pred_dir / f"{va_nb_1}.npz"
    np.savez_compressed(raw_npz_nb, probabilities=probs_nb)

    case_specs = [
        {
            "case_id": va_bhsd_1,
            "is_normal": False,
            "img_path": paths["raw_bhsd"] / "images" / f"{va_bhsd_1}.nii.gz",
            "gt_path": paths["raw_bhsd"] / "ground truths" / f"{va_bhsd_1}.nii.gz",
        },
        {
            "case_id": va_nb_1,
            "is_normal": True,
            "img_path": paths["root"] / ".data_raw" / "tier1_las" / "nb_val80" / f"{va_nb_1}.nii.gz",
            "gt_path": None,
        },
    ]

    out_json = tmp_path / "p5_eval.json"
    out_npz = tmp_path / "p5_val_nb80_preds.npz"
    payload = evaluate_nnunetv2_val_nb80(
        case_specs=case_specs,
        pred_dir=pred_dir,
        output_json=out_json,
        save_preds_npz=out_npz,
        cleanup_raw_npz=True,
        disable_tta=True,
        timing_by_case={va_bhsd_1: 12.5, va_nb_1: 10.0},
    )

    # Heavy raw .npz files must be deleted; lightweight masks remain.
    assert not raw_npz_dis.exists()
    assert not raw_npz_nb.exists()
    assert (pred_dir / f"{va_bhsd_1}.nii.gz").exists()
    assert (pred_dir / f"{va_nb_1}.nii.gz").exists()

    assert payload["nnunet_settings"]["tta_enabled"] is False
    rep = payload["p5_nnunetv2_mask_gt0"]
    assert rep["group_a_whole_ich"]["diseased"]["dice"]["mean"] == pytest.approx(1.0)
    assert rep["group_a_whole_ich"]["normal_scans"]["seg_any_ich_specificity"] == pytest.approx(1.0)
    assert rep["go_nogo_gates"]["nb_val_seg_specificity_ok"] is True
    assert rep["go_nogo_gates"]["latency_ok"] is True
    assert "cls_seg_agreement" in rep["group_d_consistency_and_system"]
    assert len(rep["per_case_metrics"]) == 1
    assert rep["per_case_metrics"][0]["case_id"] == va_bhsd_1
    assert rep["nb80_fp_vol_ml"] == {va_nb_1: 0.0}
    assert payload["nnunet_settings"]["edh_sdh_voting"] == "off"

    # Validate Phase-1 NPZ bundle and verify SDH landed strictly in col 2 (not IPH col 4).
    bundle = load_val_nb80_predictions_npz(out_npz)
    assert bundle["case_ids"].tolist() == [va_bhsd_1, va_nb_1]
    assert bundle["is_nb80"].tolist() == [False, True]
    assert bundle["dir_a_case_prob"][0, 0] == pytest.approx(0.95, abs=1e-5)  # Any_ICH
    assert bundle["dir_a_case_prob"][0, 2] == pytest.approx(0.95, abs=1e-5)  # SDH (col 2)
    assert bundle["dir_a_case_prob"][0, 4] == pytest.approx(0.0, abs=1e-6)   # IPH (col 4)
    assert np.allclose(bundle["dir_a_case_prob"][1], 0.0)                    # NB80 clean


def test_eval_nnunetv2_trainer_flag_cmd_and_results_dir(tmp_path: Path) -> None:
    """--trainer must flow into nnUNetv2_predict (-tr) and nnUNet_results path resolution."""
    cmd_notta = build_nnunetv2_predict_cmd(
        input_dir=tmp_path / "in",
        output_dir=tmp_path / "out",
        dataset_id=501,
        config="3d_fullres",
        plans="nnUNetResEncUNetMPlans",
        trainer="nnUNetTrainer_250epochs",
        fold="0",
        disable_tta=True,
    )
    assert "-tr" in cmd_notta
    assert cmd_notta[cmd_notta.index("-tr") + 1] == "nnUNetTrainer_250epochs"
    assert cmd_notta[cmd_notta.index("-p") + 1] == "nnUNetResEncUNetMPlans"
    assert "--disable_tta" in cmd_notta
    assert "--save_probabilities" in cmd_notta

    cmd_tta = build_nnunetv2_predict_cmd(
        input_dir=tmp_path / "in",
        output_dir=tmp_path / "out",
        dataset_id=501,
        trainer="nnUNetTrainer",
        disable_tta=False,
    )
    assert cmd_tta[cmd_tta.index("-tr") + 1] == "nnUNetTrainer"
    assert "--disable_tta" not in cmd_tta

    # Results directory lookup with existing custom dataset folder name.
    res_root = tmp_path / "nnUNet_results"
    expected = (
        res_root
        / "Dataset501_BHSD_Tier1"
        / "nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__3d_fullres"
    )
    expected.mkdir(parents=True)
    resolved = resolve_nnunetv2_results_dir(
        res_root,
        dataset_id=501,
        trainer="nnUNetTrainer_250epochs",
        plans="nnUNetResEncUNetMPlans",
        config="3d_fullres",
    )
    assert resolved == expected


def test_eval_nnunetv2_default_edh_sdh_voting_is_off_and_on_still_works(tmp_path: Path) -> None:
    """--edh-sdh-voting defaults to 'off' (preserving EDH touching SDH), while 'on' remains available for A/B."""
    parser = build_p5_eval_arg_parser()
    args_default = parser.parse_args(["--pred-dir", str(tmp_path), "--output-json", str(tmp_path / "out.json")])
    assert args_default.edh_sdh_voting == "off"
    args_3b2 = parser.parse_args(
        [
            "--pred-dir",
            str(tmp_path),
            "--output-json",
            str(tmp_path / "out.json"),
            "--trainer",
            "nnUNetTrainer_500epochs_NBCalib",
        ]
    )
    assert args_3b2.trainer == "nnUNetTrainer_500epochs_NBCalib"
    assert args_3b2.edh_sdh_voting == "off"
    args_on = parser.parse_args(
        ["--pred-dir", str(tmp_path), "--output-json", str(tmp_path / "out.json"), "--edh-sdh-voting", "on"]
    )
    assert args_on.edh_sdh_voting == "on"

    # Build a 3D mask where 8 EDH (1) voxels touch 16 SDH (5) voxels.
    pred_xyz = np.zeros((16, 16, 4), dtype=np.uint8)
    pred_xyz[4:6, 4:6, 1:3] = 1  # 8 EDH voxels
    pred_xyz[6:8, 4:8, 1:3] = 5  # 16 SDH voxels
    pred_nii = tmp_path / "case_edh.nii.gz"
    _make_las_nifti(pred_nii, pred_xyz)

    probs = np.zeros((6, 4, 16, 16), dtype=np.float32)
    probs[0] = 1.0
    probs[0, 1:3, 4:6, 4:6] = 0.05
    probs[1, 1:3, 4:6, 4:6] = 0.95
    probs[0, 1:3, 4:8, 6:8] = 0.05
    probs[5, 1:3, 4:8, 6:8] = 0.95
    pred_npz = tmp_path / "case_edh.npz"
    np.savez_compressed(pred_npz, probabilities=probs)

    # Default (no edh_sdh_voting arg) MUST keep EDH intact (voting=off).
    feat_default = extract_compact_case_features_from_nnunet(
        case_id="case_edh",
        is_normal=False,
        pred_nii_path=pred_nii,
        pred_npz_path=pred_npz,
        gt_zyx=None,
        spacing_zyx=(5.0, 0.5, 0.5),
        voxel_vol_mm3=1.25,
    )
    assert int(np.count_nonzero(feat_default["mask_vote_zyx"] == 1)) == 8
    assert int(np.count_nonzero(feat_default["mask_vote_zyx"] == 5)) == 16

    # Explicit edh_sdh_voting="on" still merges EDH into SDH for A/B testing.
    feat_on = extract_compact_case_features_from_nnunet(
        case_id="case_edh",
        is_normal=False,
        pred_nii_path=pred_nii,
        pred_npz_path=pred_npz,
        gt_zyx=None,
        spacing_zyx=(5.0, 0.5, 0.5),
        voxel_vol_mm3=1.25,
        edh_sdh_voting="on",
    )
    assert int(np.count_nonzero(feat_on["mask_vote_zyx"] == 1)) == 0
    assert int(np.count_nonzero(feat_on["mask_vote_zyx"] == 5)) == 24
