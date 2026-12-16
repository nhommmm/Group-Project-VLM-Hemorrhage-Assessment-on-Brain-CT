#!/usr/bin/env python3
"""Export Tier-1 Train (434) + Locked Val (28 BHSD Val + 80 NB80) to nnU-Net v2 format.

Pure Python + NumPy + Nibabel (runs cleanly locally for tests and on Colab Pro for data prep).

Strict anti-leakage guarantees:
- Verifies zero patient_id overlap across Train (434), BHSD Val (28), NB80 Val (80),
  and frozen Test (test.csv) before exporting any file.
- Exports 0 Test cases; writes locked Fold 0 splits_final.json holding out the exact
  108 Val+NB80 cases as validation and 434 Tier-1 cases as training.
- Writes nnU-Net v2 dataset.json with exact BHSD label order:
  0:background, 1:EDH, 2:IPH, 3:IVH, 4:SAH, 5:SDH.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys

import nibabel as nib
import numpy as np

BLOCK3_ROOT = Path(__file__).resolve().parents[2]
TOOLS_SRC = BLOCK3_ROOT / "tools" / "src"
if str(TOOLS_SRC) not in sys.path:
    sys.path.insert(0, str(TOOLS_SRC))

from prepare_tier1_data import extract_patient_id, verify_zero_patient_overlap  # noqa: E402

SPLITS_DIR = BLOCK3_ROOT / "manifests" / "splits"
DEFAULT_TIER1_MANIFEST = SPLITS_DIR / "tier1_train_manifest.csv"
DEFAULT_VAL_MANIFEST = SPLITS_DIR / "validation.csv"
DEFAULT_NB_VAL_MANIFEST = SPLITS_DIR / "nb_val_manifest.csv"
DEFAULT_TEST_MANIFEST = SPLITS_DIR / "test.csv"
DEFAULT_RAW_BHSD = BLOCK3_ROOT / ".data_raw" / "raw_bhsd" / "label_192"

NNUNET_LABELS: dict[str, int] = {
    "background": 0,
    "EDH": 1,
    "IPH": 2,
    "IVH": 3,
    "SAH": 4,
    "SDH": 5,
}


def _read_bhsd_split_rows(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stem = r["source_uri"].split("/")[-1].replace(".nii.gz", "")
            rows.append(
                {
                    "case_id": stem,
                    "patient_id": extract_patient_id(stem),
                    "split": r.get("split", ""),
                }
            )
    rows.sort(key=lambda item: item["case_id"])
    return rows


def verify_tier1_export_no_leakage(
    train_rows: list[dict],
    bhsd_val_rows: list[dict],
    nb_val_rows: list[dict],
    test_rows: list[dict],
) -> dict:
    """Assert zero patient_id and case_id leakage between Train, Val, NB80, and Test."""
    train_pids = {str(r["patient_id"]) for r in train_rows}
    bhsd_val_pids = {str(r["patient_id"]) for r in bhsd_val_rows}
    nb_val_pids = {str(r["patient_id"]) for r in nb_val_rows}
    test_pids = {str(r["patient_id"]) for r in test_rows}

    verify_zero_patient_overlap(
        {
            "tier1_train": train_pids,
            "bhsd_val": bhsd_val_pids,
            "nb_val80": nb_val_pids,
            "frozen_test": test_pids,
        }
    )

    train_cids = {str(r["case_id"]) for r in train_rows}
    val_cids = {str(r["case_id"]) for r in bhsd_val_rows} | {str(r["case_id"]) for r in nb_val_rows}
    test_cids = {str(r["case_id"]) for r in test_rows}

    if not train_cids.isdisjoint(val_cids):
        overlap = sorted(train_cids & val_cids)[:5]
        raise ValueError(f"Case ID overlap between Train and Val: {overlap}")
    exported_cids = train_cids | val_cids
    if not exported_cids.isdisjoint(test_cids):
        overlap = sorted(exported_cids & test_cids)[:5]
        raise ValueError(f"Frozen Test case(s) leaked into export set: {overlap}")

    return {
        "zero_leakage_verified": True,
        "train_cases": len(train_cids),
        "train_patients": len(train_pids),
        "val_bhsd_cases": len(bhsd_val_rows),
        "val_nb80_cases": len(nb_val_rows),
        "val_total_cases": len(val_cids),
        "val_patients": len(bhsd_val_pids | nb_val_pids),
        "frozen_test_cases_checked": len(test_cids),
        "test_cases_exported": 0,
    }


def _copy_or_link_file(src: Path, dst: Path, link_mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link_mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def _export_single_case(
    case_id: str,
    img_src: Path,
    mask_src: Path | None,
    images_tr_dir: Path,
    labels_tr_dir: Path,
    link_mode: str,
    verify_las: bool = True,
) -> dict:
    """Validate and export one LAS NIfTI image + uint8 label (zeros for normal cases)."""
    if not img_src.exists():
        raise FileNotFoundError(f"Missing image NIfTI for {case_id}: {img_src}")

    img_nii = nib.load(str(img_src))
    ax = "".join(nib.aff2axcodes(img_nii.affine))
    if verify_las and ax != "LAS":
        raise ValueError(f"Case {case_id} image must be LAS oriented, got {ax}")
    img_shape = tuple(int(d) for d in img_nii.shape[:3])
    img_zooms = tuple(float(z) for z in img_nii.header.get_zooms()[:3])

    dst_img = images_tr_dir / f"{case_id}_0000.nii.gz"
    dst_lbl = labels_tr_dir / f"{case_id}.nii.gz"
    _copy_or_link_file(img_src, dst_img, link_mode=link_mode)

    if mask_src is None:
        mask_arr = np.zeros(img_shape, dtype=np.uint8)
    else:
        if not mask_src.exists():
            raise FileNotFoundError(f"Missing mask NIfTI for {case_id}: {mask_src}")
        m_nii = nib.load(str(mask_src))
        m_ax = "".join(nib.aff2axcodes(m_nii.affine))
        if verify_las and m_ax != "LAS":
            raise ValueError(f"Case {case_id} mask must be LAS oriented, got {m_ax}")
        mask_arr = np.clip(np.asarray(m_nii.dataobj, dtype=np.uint8), 0, 5).astype(np.uint8)
        if mask_arr.shape[:3] != img_shape:
            raise ValueError(
                f"Shape mismatch for {case_id}: image={img_shape} vs mask={mask_arr.shape[:3]}"
            )

    # Save label using exact image affine and zooms so nnU-Net v2 spacing verification passes.
    lbl_nii = nib.Nifti1Image(mask_arr, img_nii.affine)
    lbl_nii.set_data_dtype(np.uint8)
    lbl_nii.header.set_zooms(img_zooms)
    tmp_lbl = dst_lbl.with_name(f".tmp_{dst_lbl.name}")
    nib.save(lbl_nii, str(tmp_lbl))
    tmp_lbl.replace(dst_lbl)

    return {
        "case_id": case_id,
        "shape_xyz": list(img_shape),
        "zooms_xyz_mm": [round(z, 6) for z in img_zooms],
        "has_fg": bool(np.any(mask_arr > 0)),
    }


def export_tier1_to_nnunetv2(
    nnunet_raw_dir: Path,
    block3_root: Path = BLOCK3_ROOT,
    tier1_manifest: Path = DEFAULT_TIER1_MANIFEST,
    val_manifest: Path = DEFAULT_VAL_MANIFEST,
    nb_val_manifest: Path = DEFAULT_NB_VAL_MANIFEST,
    test_manifest: Path = DEFAULT_TEST_MANIFEST,
    raw_bhsd_dir: Path = DEFAULT_RAW_BHSD,
    nnunet_preprocessed_dir: Path | None = None,
    dataset_id: int = 501,
    dataset_name: str = "BHSD_Tier1",
    link_mode: str = "copy",
    verify_las: bool = True,
) -> dict:
    """Build nnU-Net v2 raw dataset + locked Fold 0 splits_final.json with anti-leakage checks."""
    if link_mode not in ("copy", "symlink"):
        raise ValueError(f"Unsupported link_mode={link_mode!r}; expected 'copy' or 'symlink'")

    with tier1_manifest.open(encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    bhsd_val_rows = _read_bhsd_split_rows(val_manifest)
    with nb_val_manifest.open(encoding="utf-8") as f:
        nb_val_rows = list(csv.DictReader(f))
    test_rows = _read_bhsd_split_rows(test_manifest)

    leakage_audit = verify_tier1_export_no_leakage(train_rows, bhsd_val_rows, nb_val_rows, test_rows)

    folder_name = f"Dataset{int(dataset_id):03d}_{dataset_name}"
    dataset_dir = Path(nnunet_raw_dir) / folder_name
    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    train_case_ids: list[str] = []
    val_case_ids: list[str] = []

    # 1. Export Tier-1 Train cases (434).
    for row in train_rows:
        cid = str(row["case_id"])
        img_src = block3_root / row["rel_image_path"]
        is_normal = int(row["is_normal"]) == 1
        mask_src = None if (is_normal or not row.get("rel_mask_path")) else (block3_root / row["rel_mask_path"])
        _export_single_case(cid, img_src, mask_src, images_tr, labels_tr, link_mode, verify_las=verify_las)
        train_case_ids.append(cid)

    # 2. Export 28 BHSD Val cases.
    for row in bhsd_val_rows:
        cid = str(row["case_id"])
        img_src = raw_bhsd_dir / "images" / f"{cid}.nii.gz"
        mask_src = raw_bhsd_dir / "ground truths" / f"{cid}.nii.gz"
        _export_single_case(cid, img_src, mask_src, images_tr, labels_tr, link_mode, verify_las=verify_las)
        val_case_ids.append(cid)

    # 3. Export 80 NB80 Val normal cases (all-zero masks).
    for row in nb_val_rows:
        cid = str(row["case_id"])
        img_src = block3_root / row["rel_image_path"]
        _export_single_case(cid, img_src, None, images_tr, labels_tr, link_mode, verify_las=verify_las)
        val_case_ids.append(cid)

    train_case_ids = sorted(train_case_ids)
    val_case_ids = sorted(val_case_ids)
    total_cases = len(train_case_ids) + len(val_case_ids)

    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": dict(NNUNET_LABELS),
        "numTraining": total_cases,
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "NibabelIO",
    }
    (dataset_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")

    # Fold 0 locked split: Train = exact 434 Tier-1 cases, Val = exact 108 (28 BHSD Val + 80 NB80).
    splits_payload = [{"train": train_case_ids, "val": val_case_ids}]
    splits_locked_path = dataset_dir / "splits_final_locked.json"
    splits_locked_path.write_text(json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8")

    splits_preproc_path: Path | None = None
    if nnunet_preprocessed_dir is not None:
        preproc_ds = Path(nnunet_preprocessed_dir) / folder_name
        preproc_ds.mkdir(parents=True, exist_ok=True)
        splits_preproc_path = preproc_ds / "splits_final.json"
        splits_preproc_path.write_text(json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8")

    summary = {
        "dataset_folder": folder_name,
        "dataset_dir": str(dataset_dir),
        "splits_locked_path": str(splits_locked_path),
        "splits_preprocessed_path": None if splits_preproc_path is None else str(splits_preproc_path),
        "dataset_json": dataset_json,
        "leakage_audit": leakage_audit,
    }
    (dataset_dir / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Block 3 Tier-1 + Val/NB80 to nnU-Net v2.")
    parser.add_argument("--nnunet-raw", type=Path, required=True, help="Root nnUNet_raw directory.")
    parser.add_argument("--nnunet-preprocessed", type=Path, default=None, help="Optional nnUNet_preprocessed dir.")
    parser.add_argument("--block3-root", type=Path, default=BLOCK3_ROOT)
    parser.add_argument("--tier1-manifest", type=Path, default=DEFAULT_TIER1_MANIFEST)
    parser.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--nb-val-manifest", type=Path, default=DEFAULT_NB_VAL_MANIFEST)
    parser.add_argument("--test-manifest", type=Path, default=DEFAULT_TEST_MANIFEST)
    parser.add_argument("--raw-bhsd-dir", type=Path, default=DEFAULT_RAW_BHSD)
    parser.add_argument("--dataset-id", type=int, default=501)
    parser.add_argument("--dataset-name", type=str, default="BHSD_Tier1")
    parser.add_argument("--link-mode", choices=("copy", "symlink"), default="copy")
    args = parser.parse_args()

    summary = export_tier1_to_nnunetv2(
        nnunet_raw_dir=args.nnunet_raw,
        block3_root=args.block3_root,
        tier1_manifest=args.tier1_manifest,
        val_manifest=args.val_manifest,
        nb_val_manifest=args.nb_val_manifest,
        test_manifest=args.test_manifest,
        raw_bhsd_dir=args.raw_bhsd_dir,
        nnunet_preprocessed_dir=args.nnunet_preprocessed,
        dataset_id=args.dataset_id,
        dataset_name=args.dataset_name,
        link_mode=args.link_mode,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
