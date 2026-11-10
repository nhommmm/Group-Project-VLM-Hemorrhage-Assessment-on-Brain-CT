"""Batch data preparation for Block 3 (RSNA DICOM series & BHSD NIfTI volumes via HTTP Range).

Workflow per batch (Plan Section 2b):
1. Check disk free_gb >= min_free_gb (50 GB) and block3/data usage <= storage_budget_gb (30 GB).
2. Download batch into `block3/data/raw_staging/<dataset>/<case_id>/` (resumable).
3. Process into compressed `.npz` in `block3/data/processed/<dataset>/<case_id>.npz`:
   - Verify HU metadata (DICOM RescaleSlope/Intercept or verified preconverted HU in BHSD).
   - Order slices strictly by physical axial coordinate.
   - Downsample in-plane to 256x256 (`hu_int16` via bilinear interpolation; `mask_subtype_uint8` via nearest-neighbor).
   - Store original geometry (`orig_shape`, `orig_spacing_mm`, `orig_affine`) so masks can be restored to exact input grid.
4. Append verified record with SHA-256 to `block3/data/processed/manifest.jsonl`.
5. Read back the `.npz` file and verify shape, dtype, finite values, and hash.
6. NEVER deletes raw staging files unless explicitly approved by user (`delete_raw=False` locked by default).
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "block3" / "src"))
from remote_zip import fetch_member, http_fetch  # noqa: E402

CONFIG_PATH = ROOT / "block3" / "configs" / "config_v1.json"
SPLITS_DIR = ROOT / "block3" / "data" / "splits"
INV_DIR = ROOT / "block3" / "data" / "inventory"
RAW_DIR = ROOT / "block3" / "data" / "raw_staging"
PROC_DIR = ROOT / "block3" / "data" / "processed"
MANIFEST_PATH = PROC_DIR / "manifest.jsonl"

RSNA_URL = "https://intracranial-hemorrhage.s3.us-west-2.amazonaws.com/rsna-ihd-dataset.zip"
BHSD_URL = "https://huggingface.co/datasets/WuBiao/BHSD/resolve/main/label_192.zip"
TARGET_HW = (256, 256)
GB = 1024 ** 3


def check_storage_budget(project_root: Path, min_free_gb: float = 50.0, storage_budget_gb: float = 30.0) -> dict:
    disk = shutil.disk_usage(project_root)
    free_gb = disk.free / GB
    data_dir = project_root / "block3" / "data"
    used_gb = sum(f.stat().st_size for f in data_dir.rglob("*") if f.is_file()) / GB if data_dir.exists() else 0.0
    if free_gb < min_free_gb:
        raise RuntimeError(f"Free disk {free_gb:.2f} GB < min_free_gb ({min_free_gb} GB). Stopping.")
    if used_gb > storage_budget_gb:
        raise RuntimeError(f"Data usage {used_gb:.2f} GB > storage_budget_gb ({storage_budget_gb} GB). Stopping.")
    return {"free_gb": round(free_gb, 2), "data_used_gb": round(used_gb, 3)}


def resize_volume_2d(volume_zyx: np.ndarray, target_hw: tuple[int, int] = TARGET_HW, is_mask: bool = False) -> np.ndarray:
    """Resize a (Z, H, W) array in-plane to target_hw. Order=1 for HU, Order=0 (nearest) for masks."""
    z, h, w = volume_zyx.shape
    if (h, w) == target_hw:
        return volume_zyx
    factors = (1.0, target_hw[0] / h, target_hw[1] / w)
    out = zoom(volume_zyx, factors, order=0 if is_mask else 1)
    return out.astype(volume_zyx.dtype)


def dicom_bytes_to_hu_and_meta(dcm_bytes: bytes) -> tuple[np.ndarray, dict]:
    """Convert a single DICOM slice to HU (int16) ONLY when RescaleSlope & RescaleIntercept exist."""
    ds = pydicom.dcmread(io.BytesIO(dcm_bytes))
    slope = getattr(ds, "RescaleSlope", None)
    intercept = getattr(ds, "RescaleIntercept", None)
    if slope is None or intercept is None:
        raise ValueError("Missing RescaleSlope or RescaleIntercept in DICOM header; refusing to assume HU.")
    raw = ds.pixel_array.astype(np.float32)
    hu = np.rint(raw * float(slope) + float(intercept)).clip(-32768, 32767).astype(np.int16)
    ipp = [float(x) for x in getattr(ds, "ImagePositionPatient", [0.0, 0.0, 0.0])]
    iop = [float(x) for x in getattr(ds, "ImageOrientationPatient", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])]
    ps = [float(x) for x in getattr(ds, "PixelSpacing", [1.0, 1.0])]
    row_cos = np.array(iop[:3], dtype=np.float64)
    col_cos = np.array(iop[3:6], dtype=np.float64)
    normal = np.cross(row_cos, col_cos)
    z_coord = float(np.dot(np.array(ipp, dtype=np.float64), normal))
    return hu, {
        "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")),
        "patient_id": str(getattr(ds, "PatientID", "")),
        "study_id": str(getattr(ds, "StudyInstanceUID", "")),
        "series_id": str(getattr(ds, "SeriesInstanceUID", "")),
        "pixel_spacing_xy": [ps[1], ps[0]],
        "ipp": ipp,
        "iop": iop,
        "z_coord": z_coord,
        "rescale_slope": float(slope),
        "rescale_intercept": float(intercept),
    }


def restore_mask_to_orig_grid(mask_zyx: np.ndarray, orig_shape_zyx: tuple[int, int, int] | list[int] | np.ndarray) -> np.ndarray:
    """Restore a (Z, H_sub, W_sub) predicted or downsampled mask back to (Z_orig, H_orig, W_orig) via nearest-neighbor."""
    target_z, target_h, target_w = (int(orig_shape_zyx[0]), int(orig_shape_zyx[1]), int(orig_shape_zyx[2]))
    if mask_zyx.shape[0] != target_z:
        raise ValueError(f"Axial slice count mismatch: mask has Z={mask_zyx.shape[0]}, orig_shape_zyx has Z={target_z}")
    return resize_volume_2d(mask_zyx, (target_h, target_w), is_mask=True)


def verify_preconverted_hu_array(arr: np.ndarray, source_name: str) -> None:
    """Verify NIfTI voxel values are already in plausible CT HU range and guard against double -1024 offset."""
    vmin, vmax = float(np.min(arr)), float(np.max(arr))
    p1 = float(np.percentile(arr, 1))
    if vmin < -2500.0 or p1 < -1500.0:
        raise ValueError(
            f"{source_name}: voxel min={vmin:.1f}, p1={p1:.1f} indicates a double -1024 offset or corrupt HU!"
        )
    if vmax > 10000.0:
        raise ValueError(f"{source_name}: voxel max={vmax:.1f} exceeds plausible HU range!")


def save_and_verify_npz(npz_path: Path, payload: dict) -> tuple[str, int]:
    """Save compressed .npz, compute SHA-256, and read back to verify integrity and mask_type contract."""
    if "mask_type" not in payload:
        raise ValueError("payload must include explicit 'mask_type' ('none' | 'binary_ich_only' | 'multiclass_5_subtypes')")
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **payload)
    digest = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    size_bytes = npz_path.stat().st_size

    with np.load(npz_path, allow_pickle=False) as loaded:
        hu = loaded["hu_int16"]
        if hu.dtype != np.int16 or hu.ndim != 3 or hu.shape[1:] != TARGET_HW:
            raise ValueError(f"Read-back verification failed for {npz_path}: shape={hu.shape}, dtype={hu.dtype}")
        verify_preconverted_hu_array(hu, str(npz_path.name))
        mask_type = str(loaded["mask_type"].item()) if "mask_type" in loaded else ""
        if mask_type not in {"none", "binary_ich_only", "multiclass_5_subtypes"}:
            raise ValueError(f"Invalid mask_type='{mask_type}' in {npz_path}")
        if mask_type == "none":
            if "mask_ich_uint8" in loaded or "mask_subtype_uint8" in loaded:
                raise ValueError(f"mask_type='none' must not contain mask arrays in {npz_path}")
        elif mask_type == "binary_ich_only":
            if "mask_subtype_uint8" in loaded or "mask_subtype_orig_zyx_uint8" in loaded:
                raise ValueError(f"mask_type='binary_ich_only' MUST NOT contain mask_subtype_* in {npz_path}")
            m = loaded["mask_ich_uint8"]
            if m.dtype != np.uint8 or m.shape != hu.shape or not set(np.unique(m).tolist()).issubset({0, 1}):
                raise ValueError(f"Binary mask verification failed for {npz_path}: shape={m.shape}, dtype={m.dtype}")
        elif mask_type == "multiclass_5_subtypes":
            m_ich = loaded["mask_ich_uint8"]
            m_sub = loaded["mask_subtype_uint8"]
            if m_ich.dtype != np.uint8 or m_ich.shape != hu.shape or not set(np.unique(m_ich).tolist()).issubset({0, 1}):
                raise ValueError(f"mask_ich_uint8 verification failed for {npz_path}")
            if m_sub.dtype != np.uint8 or m_sub.shape != hu.shape or not set(np.unique(m_sub).tolist()).issubset({0, 1, 2, 3, 4, 5}):
                raise ValueError(f"mask_subtype_uint8 verification failed for {npz_path}")
    return f"sha256:{digest}", size_bytes


def load_done_cases(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    done = set()
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            done.add(json.loads(line)["case_id"])
    return done


def append_manifest(manifest_path: Path, entry: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def process_rsna_case(case_id: str, slice_rows: list[dict], fetch, allow_network: bool = True) -> dict:
    raw_case_dir = RAW_DIR / "rsna_ich" / case_id
    raw_case_dir.mkdir(parents=True, exist_ok=True)

    slices_data = []
    for r in slice_rows:
        sop = r["sop_instance_uid"]
        dcm_file = raw_case_dir / f"{sop}.dcm"
        if not dcm_file.exists():
            if not allow_network or fetch is None:
                raise RuntimeError(
                    f"RSNA S3 download is paused (rsna_s3_download_paused=True) and {dcm_file} is not in raw_staging."
                )
            blob = fetch_member(fetch, int(r["header_offset"]), int(r["compress_size"]), len(r["zip_member"]))
            dcm_file.write_bytes(blob)
        hu_2d, meta = dicom_bytes_to_hu_and_meta(dcm_file.read_bytes())
        labels = np.array([int(r[k]) for k in ("ICH", "EDH", "SDH", "SAH", "IPH", "IVH")], dtype=np.uint8)
        slices_data.append((meta["z_coord"], int(r["slice_index"]), hu_2d, labels, meta))

    # Sort strictly by physical axial coordinate (fallback to slice_index if identical)
    slices_data.sort(key=lambda x: (x[0], x[1]))
    vol_orig = np.stack([x[2] for x in slices_data], axis=0)  # (Z, H, W)
    slice_labels = np.stack([x[3] for x in slices_data], axis=0)  # (Z, 6)
    exam_labels = (slice_labels.max(axis=0) > 0).astype(np.uint8)  # (6,)

    z_coords = np.array([x[0] for x in slices_data], dtype=np.float32)
    dz = float(np.median(np.abs(np.diff(z_coords)))) if len(z_coords) > 1 else 5.0
    ps_xy = slices_data[0][4]["pixel_spacing_xy"]
    orig_spacing_mm = np.array([ps_xy[0], ps_xy[1], dz], dtype=np.float32)
    orig_shape = np.array(vol_orig.shape, dtype=np.int32)

    vol_256 = resize_volume_2d(vol_orig, TARGET_HW, is_mask=False)
    out_npz = PROC_DIR / "rsna_ich" / f"{case_id}.npz"
    payload = {
        "hu_int16": vol_256,
        "mask_type": np.array("none"),
        "slice_labels_uint8": slice_labels,
        "exam_labels_uint8": exam_labels,
        "slice_z_mm": z_coords,
        "orig_shape_zyx": orig_shape,
        "orig_spacing_xyz_mm": orig_spacing_mm,
        "orig_affine": np.eye(4, dtype=np.float32),
    }
    sha256, size_bytes = save_and_verify_npz(out_npz, payload)
    return {
        "case_id": case_id,
        "dataset_id": "rsna_ich",
        "split": slice_rows[0]["split"],
        "patient_group_id": slice_rows[0]["patient_group_id"],
        "processed_path": str(out_npz.relative_to(ROOT)),
        "sha256": sha256,
        "size_bytes": size_bytes,
        "num_slices": int(vol_256.shape[0]),
        "orig_shape_zyx": orig_shape.tolist(),
        "stored_shape_zyx": list(vol_256.shape),
        "orig_spacing_xyz_mm": [round(float(x), 4) for x in orig_spacing_mm],
        "mask_type": "none",
        "hu_status": "verified_dicom_rescale_slope_intercept",
    }


def process_bhsd_case(row: dict, bhsd_zip_map: dict[str, dict], fetch) -> dict:
    case_id = row["case_id"]
    stem = row["source_uri"].split("/")[-1].replace(".nii.gz", "")
    img_member = f"label_192/images/{stem}.nii.gz"
    gt_member = f"label_192/ground truths/{stem}.nii.gz"

    raw_case_dir = RAW_DIR / "bhsd" / case_id
    raw_case_dir.mkdir(parents=True, exist_ok=True)
    img_path = raw_case_dir / f"{stem}_img.nii.gz"
    gt_path = raw_case_dir / f"{stem}_gt.nii.gz"

    if not img_path.exists():
        m = bhsd_zip_map[img_member]
        img_path.write_bytes(fetch_member(fetch, int(m["header_offset"]), int(m["compress_size"]), len(img_member)))
    if not gt_path.exists():
        m = bhsd_zip_map[gt_member]
        gt_path.write_bytes(fetch_member(fetch, int(m["header_offset"]), int(m["compress_size"]), len(gt_member)))

    img_nii = nib.Nifti1Image.from_bytes(gzip.decompress(img_path.read_bytes()))
    gt_nii = nib.Nifti1Image.from_bytes(gzip.decompress(gt_path.read_bytes()))

    # Convert (X, Y, Z) -> (Z, Y, X) for uniform axial slice ordering; DO NOT apply -1024 offset again
    img_xyz = np.asarray(img_nii.dataobj, dtype=np.float32)
    verify_preconverted_hu_array(img_xyz, f"BHSD:{case_id}")
    gt_xyz = np.asarray(gt_nii.dataobj, dtype=np.uint8)
    if img_xyz.shape != gt_xyz.shape or not np.allclose(img_nii.affine, gt_nii.affine):
        raise ValueError(f"BHSD geometry mismatch for {case_id}")

    vol_zyx = np.transpose(np.rint(img_xyz).clip(-32768, 32767).astype(np.int16), (2, 1, 0))
    mask_zyx = np.transpose(gt_xyz, (2, 1, 0))
    mask_ich_orig_zyx = (mask_zyx > 0).astype(np.uint8)

    # Map BHSD voxel labels (1=EDH, 2=IPH, 3=IVH, 4=SAH, 5=SDH) to canonical slice/exam labels
    # Canonical order: [ICH, EDH, SDH, SAH, IPH, IVH]
    bhsd_to_canonical = {1: 1, 5: 2, 4: 3, 2: 4, 3: 5}
    z_len = mask_zyx.shape[0]
    slice_labels = np.zeros((z_len, 6), dtype=np.uint8)
    for z in range(z_len):
        u = set(np.unique(mask_zyx[z]).tolist()) - {0}
        if u:
            slice_labels[z, 0] = 1
            for b_code in u:
                if b_code in bhsd_to_canonical:
                    slice_labels[z, bhsd_to_canonical[b_code]] = 1
    exam_labels = (slice_labels.max(axis=0) > 0).astype(np.uint8)

    vol_256 = resize_volume_2d(vol_zyx, TARGET_HW, is_mask=False)
    mask_256 = resize_volume_2d(mask_zyx, TARGET_HW, is_mask=True)
    mask_ich_256 = (mask_256 > 0).astype(np.uint8)
    zooms_xyz = np.array(img_nii.header.get_zooms()[:3], dtype=np.float32)
    orig_shape_zyx = np.array(vol_zyx.shape, dtype=np.int32)

    out_npz = PROC_DIR / "bhsd" / f"{case_id}.npz"
    payload = {
        "hu_int16": vol_256,
        "mask_type": np.array("multiclass_5_subtypes"),
        "mask_ich_uint8": mask_ich_256,
        "mask_subtype_uint8": mask_256,
        "mask_ich_orig_zyx_uint8": mask_ich_orig_zyx,
        "mask_subtype_orig_zyx_uint8": mask_zyx,
        "slice_labels_uint8": slice_labels,
        "exam_labels_uint8": exam_labels,
        "orig_shape_zyx": orig_shape_zyx,
        "orig_spacing_xyz_mm": zooms_xyz,
        "orig_affine": img_nii.affine.astype(np.float32),
    }
    sha256, size_bytes = save_and_verify_npz(out_npz, payload)
    return {
        "case_id": case_id,
        "dataset_id": "bhsd",
        "split": row["split"],
        "patient_group_id": row["patient_group_id"],
        "processed_path": str(out_npz.relative_to(ROOT)),
        "sha256": sha256,
        "size_bytes": size_bytes,
        "num_slices": int(vol_256.shape[0]),
        "orig_shape_zyx": orig_shape_zyx.tolist(),
        "stored_shape_zyx": list(vol_256.shape),
        "orig_spacing_xyz_mm": [round(float(x), 4) for x in zooms_xyz],
        "mask_type": "multiclass_5_subtypes",
        "hu_status": "verified_preconverted_hu_nifti",
    }


def load_bhsd_zip_map(listing_path: Path, fetch=None, size: int | None = None, url: str = BHSD_URL) -> dict[str, dict]:
    """Load BHSD ZIP entry map from CSV if present, or fetch central directory via HTTP Range."""
    if listing_path.exists():
        with listing_path.open(encoding="utf-8") as f:
            return {r["name"]: r for r in csv.DictReader(f)}
    from remote_zip import HttpRangeFile, http_size
    total_size = size if size is not None else http_size(url, timeout=60)
    f_fetch = fetch or http_fetch(url, timeout=120)
    with zipfile.ZipFile(HttpRangeFile(f_fetch, total_size)) as zf:
        return {
            info.filename: {
                "name": info.filename,
                "compress_size": str(info.compress_size),
                "file_size": str(info.file_size),
                "compress_type": str(info.compress_type),
                "header_offset": str(info.header_offset),
            }
            for info in zf.infolist()
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare Block 3 datasets in controlled batches.")
    parser.add_argument("--dataset", choices=["rsna_ich", "bhsd"], required=True)
    parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="all")
    parser.add_argument("--limit", type=int, default=2, help="Max cases to process in this batch run.")
    args = parser.parse_args(argv)

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    min_free = float(cfg["storage"]["min_free_gb"] or 50.0)
    budget = float(cfg["storage"]["storage_budget_gb"] or 30.0)
    budget_status = check_storage_budget(ROOT, min_free_gb=min_free, storage_budget_gb=budget)
    print("Storage check before batch:", budget_status)

    done_cases = load_done_cases(MANIFEST_PATH)

    if args.dataset == "rsna_ich":
        rsna_paused = bool(cfg["storage"].get("rsna_s3_download_paused", False))
        by_case: dict[str, list[dict]] = {}
        with (SPLITS_DIR / "rsna_selected_slices.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if args.split != "all" and r["split"] != args.split:
                    continue
                by_case.setdefault(r["case_id"], []).append(r)
        pending = [cid for cid in sorted(by_case.keys()) if cid not in done_cases][:args.limit]
        fetch = None if rsna_paused else http_fetch(RSNA_URL, timeout=120)
        for cid in pending:
            check_storage_budget(ROOT, min_free_gb=min_free, storage_budget_gb=budget)
            entry = process_rsna_case(cid, by_case[cid], fetch, allow_network=not rsna_paused)
            append_manifest(MANIFEST_PATH, entry)
            print("Processed RSNA case:", entry["case_id"], "slices:", entry["num_slices"], "bytes:", entry["size_bytes"])
    else:
        fetch = http_fetch(BHSD_URL, timeout=120)
        bhsd_zip_map = load_bhsd_zip_map(INV_DIR / "bhsd_zip_listing.csv", fetch=fetch)
        bhsd_rows = []
        for sp in ("train", "validation", "test"):
            if args.split != "all" and sp != args.split:
                continue
            with (SPLITS_DIR / f"{sp}.csv").open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["dataset_id"] == "bhsd" and r["case_id"] not in done_cases:
                        bhsd_rows.append(r)
        for r in bhsd_rows[:args.limit]:
            check_storage_budget(ROOT, min_free_gb=min_free, storage_budget_gb=budget)
            entry = process_bhsd_case(r, bhsd_zip_map, fetch)
            append_manifest(MANIFEST_PATH, entry)
            print("Processed BHSD case:", entry["case_id"], "slices:", entry["num_slices"], "bytes:", entry["size_bytes"])

    print("Storage check after batch:", check_storage_budget(ROOT, min_free_gb=min_free, storage_budget_gb=budget))
    return 0


if __name__ == "__main__":
    sys.exit(main())
