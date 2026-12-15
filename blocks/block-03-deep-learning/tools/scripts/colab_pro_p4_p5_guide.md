# Hướng dẫn chạy P4 (Multi-task 2.5D) & P5 (nnU-Net v2 ResEnc M) trên Google Colab Pro

> **Lưu ý an toàn:** Toàn bộ lệnh dưới đây chỉ dùng tập **Tier-1 Train (434 ca)** và **Val + NB80 (108 ca)**. Tuyệt đối **KHÔNG** chấm điểm trên tập `test.csv` ở Phase 2.

---

## Cell 1 — Mount Google Drive, cài thư viện & Clone đúng nhánh vào `/content/repo`

```python
# Cell 1A (Python): Mount Google Drive
from google.colab import drive
drive.mount("/content/drive")
```

```bash
%%bash
# Cell 1B (Bash): Kiểm tra GPU, cài gói (có pydicom), clone fork về /content/repo
set -e

nvidia-smi --query-gpu=name,memory.total --format=csv

pip install -q monai nibabel pydicom scikit-learn scipy tqdm jsonschema pytest

REPO_DIR="/content/repo"
if [ ! -d "$REPO_DIR" ]; then
  git clone -b feat/block3-consensus \
    https://github.com/nhommmm/Group-Project-VLM-Hemorrhage-Assessment-on-Brain-CT.git \
    "$REPO_DIR"
else
  cd "$REPO_DIR" && git fetch origin && git checkout feat/block3-consensus && git pull --ff-only
fi
```

---

## Cell 2 — Smoke Test PyTorch & Anti-Leakage ngay trên Colab (BẮT BUỘC trước khi train)

Kiểm thử tự động các test PyTorch/MONAI của P4 (khóa ánh xạ SDH kênh 5 -> cột 2, `FixedConsistencyLoss`, `detach_seg`) và test xuất dữ liệu/chống rò rỉ + cờ `--trainer` của P5:

```bash
%%bash
set -e
cd /content/repo/blocks/block-03-deep-learning
pytest -v tools/tests/test_p4_multitask_loss.py tools/tests/test_nnunetv2_export.py tools/tests/test_consensus_metrics_and_npz.py
```

*(Kỳ vọng: **100% PASSED, 0 SKIPPED, 0 ERROR** trên Colab GPU.)*

---

## Cell 3 — Chuẩn bị dữ liệu đầu vào từ Google Drive & kiểm tra đủ 434 ca Train + 108 ca Val/NB80

Cell này chép checkpoint Part 2 (`Block3_Part2_Segmentation_Results.zip`, và Part 1 nếu có) từ `/content/drive/MyDrive/Block3_Data/` vào `results/experiments/`, giải nén BHSD (`label_192.zip`) + `tier1_las_bundle.tar` vào `.data_raw/`, rồi kiểm tra tự động đủ toàn bộ file ảnh & mask của **434 ca Train** và **108 ca Val+NB80** trước khi bấm train:

```bash
%%bash
set -e
REPO_B3="/content/repo/blocks/block-03-deep-learning"
DRIVE_DATA="/content/drive/MyDrive/Block3_Data"   # Sửa nếu thư mục trên Drive của bạn đặt tên khác

mkdir -p "$REPO_B3/.data_raw/raw_bhsd" "$REPO_B3/.data_raw/tier1_las" "$REPO_B3/results/experiments"

# 1. Copy zip checkpoint nền (Part 2 dùng để warm-start P4; Part 1 dùng nếu cần chạy baseline)
cp -n "$DRIVE_DATA/Block3_Part2_Segmentation_Results.zip" "$REPO_B3/results/experiments/"
if [ -f "$DRIVE_DATA/Block3_Part1_Classification_Results.zip" ]; then
  cp -n "$DRIVE_DATA/Block3_Part1_Classification_Results.zip" "$REPO_B3/results/experiments/"
fi

# 2. Giải nén BHSD label_192.zip vào .data_raw/raw_bhsd/
if [ ! -d "$REPO_B3/.data_raw/raw_bhsd/label_192/images" ]; then
  unzip -q "$DRIVE_DATA/label_192.zip" -d "$REPO_B3/.data_raw/raw_bhsd/"
fi

# 3. Giải nén tier1_las_bundle.tar vào .data_raw/
if [ ! -d "$REPO_B3/.data_raw/tier1_las/nb_val80" ]; then
  tar -xf "$DRIVE_DATA/tier1_las_bundle.tar" -C "$REPO_B3/.data_raw/"
fi

# 4. Kiểm tra nhanh đủ 434 ca Train + 108 ca Val/NB80 (28 BHSD Val + 80 NB80), KHÔNG đụng test.csv
python - <<'PY'
import csv
from pathlib import Path

root = Path("/content/repo/blocks/block-03-deep-learning")
raw_bhsd = root / ".data_raw/raw_bhsd/label_192"

def check_exists(p: Path, missing: list[str]) -> None:
    if not p.exists():
        missing.append(str(p))

missing = []
with (root / "manifests/splits/tier1_train_manifest.csv").open(encoding="utf-8") as f:
    tr_rows = list(csv.DictReader(f))
for r in tr_rows:
    check_exists(root / r["rel_image_path"], missing)
    if int(r["is_normal"]) == 0 and r.get("rel_mask_path"):
        check_exists(root / r["rel_mask_path"], missing)

with (root / "manifests/splits/validation.csv").open(encoding="utf-8") as f:
    va_bhsd = list(csv.DictReader(f))
for r in va_bhsd:
    stem = r["source_uri"].split("/")[-1].replace(".nii.gz", "")
    check_exists(raw_bhsd / "images" / f"{stem}.nii.gz", missing)
    check_exists(raw_bhsd / "ground truths" / f"{stem}.nii.gz", missing)

with (root / "manifests/splits/nb_val_manifest.csv").open(encoding="utf-8") as f:
    va_nb = list(csv.DictReader(f))
for r in va_nb:
    check_exists(root / r["rel_image_path"], missing)

p2_zip = root / "results/experiments/Block3_Part2_Segmentation_Results.zip"
check_exists(p2_zip, missing)

print(f"Tier-1 Train: {len(tr_rows)} ca | BHSD Val: {len(va_bhsd)} ca | NB80 Val: {len(va_nb)} ca (Val+NB80 = {len(va_bhsd)+len(va_nb)} ca)")
assert len(tr_rows) == 434, f"Expected 434 Train cases, got {len(tr_rows)}"
assert len(va_bhsd) + len(va_nb) == 108, f"Expected 108 Val+NB80 cases, got {len(va_bhsd) + len(va_nb)}"
assert not missing, f"Thieu {len(missing)} file! Vi du: {missing[:5]}"
print("OK: Du 434 ca Train + 108 ca Val/NB80 va Part2 zip san sang!")
PY
```

---

## Phần A — Chạy P4 (Multi-task 2.5D SegResNetDS + FixedConsistencyLoss)

- **L4 (24 GB VRAM):** dùng `BATCH_SIZE=16`
- **A100 (40 GB / 80 GB VRAM):** dùng `BATCH_SIZE=32`
- Checkpoint `last.pt` và `best.pt` lưu trực tiếp lên Google Drive (`--output-dir`). Nếu Colab ngắt giữa chừng, chỉ cần chạy lại **đúng lệnh này kèm cờ `--resume`**.

```bash
%%bash
set -e
REPO_B3="/content/repo/blocks/block-03-deep-learning"
OUT_P4="/content/drive/MyDrive/Block3_Runs/p4_multitask_tier1_topk12"

# Đổi BATCH_SIZE=32 nếu chạy A100, giữ 16 nếu chạy L4
BATCH_SIZE=16

python "$REPO_B3/tools/scripts/train_p4_multitask_tier1.py" \
  --block3-root "$REPO_B3" \
  --cache-dir /content/tier1_p4_cache \
  --output-dir "$OUT_P4" \
  --init-seg-ckpt "$REPO_B3/results/experiments/Block3_Part2_Segmentation_Results.zip" \
  --epochs 50 \
  --batch-size "$BATCH_SIZE" \
  --lr 2e-4 \
  --cons-pool topk \
  --cons-topk 12 \
  --any-pos-weight 1.0 \
  --cons-warmup-epochs 5 \
  --lambda-cls 0.5 \
  --lambda-cons 0.3 \
  --eval-every 2 \
  --resume
```

*(Đầu ra trên Drive: `$OUT_P4/best.pt`, `$OUT_P4/last.pt`, `$OUT_P4/p4_val_nb80_eval.json`, và `$OUT_P4/val_nb80_preds.npz` đúng chuẩn Phase 1.)*

---

## Phần B — Chạy P5 (nnU-Net v2 ResEnc M `3d_fullres`)

### B.1. Cài nnU-Net v2, cấu hình biến môi trường & Xuất Dataset501

- Để `nnUNet_raw` và `nnUNet_preprocessed` trên **SSD cục bộ `/content/`** (tốc độ đọc nhanh gấp 10 lần Drive).
- Đặt **`nnUNet_results` trực tiếp trên Google Drive** để giữ checkpoint an toàn khi Colab ngắt kết nối.

```bash
%%bash
set -e
pip install -q nnunetv2

REPO_B3="/content/repo/blocks/block-03-deep-learning"

export nnUNet_raw="/content/nnunet_work/nnUNet_raw"
export nnUNet_preprocessed="/content/nnunet_work/nnUNet_preprocessed"
export nnUNet_results="/content/drive/MyDrive/Block3_Runs/nnUNet_results"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

# 1. Xuất 434 Tier-1 Train + 108 Val/NB80 (0 ca Test, kiểm tra overlap == 0)
python "$REPO_B3/tools/scripts/export_tier1_to_nnunetv2.py" \
  --nnunet-raw "$nnUNet_raw" \
  --nnunet-preprocessed "$nnUNet_preprocessed" \
  --block3-root "$REPO_B3" \
  --dataset-id 501 \
  --dataset-name BHSD_Tier1 \
  --link-mode symlink

# 2. Lập kế hoạch & tiền xử lý với ResEnc M Planner (KHÓA CỨNG -pl nnUNetPlannerResEncM)
nnUNetv2_plan_and_preprocess -d 501 -pl nnUNetPlannerResEncM -c 3d_fullres --verify_dataset_integrity

# 3. KHÓA LẠI splits_final.json Fold 0 (434 Train / 108 Val+NB80) sau khi preprocess xong
cp "$nnUNet_raw/Dataset501_BHSD_Tier1/splits_final_locked.json" \
   "$nnUNet_preprocessed/Dataset501_BHSD_Tier1/splits_final.json"
echo "Da khoa splits_final.json Fold 0 thanh cong!"
```

### B.2. Huấn luyện P5 (Khóa `-p nnUNetResEncUNetMPlans`, KHÔNG bật `--npz` để tránh ghi thừa 7–10 GB lên Drive)

- Chạy bản Smoke Test **250 epoch** (`-tr nnUNetTrainer_250epochs`) trước để so sánh công bằng Top 5. Nếu P5 thắng vào Phase 3, mới chạy đầy đủ 1000 epoch (dùng `-tr nnUNetTrainer`).
- **Không dùng `--npz` ở lệnh train** vì `nnUNet_results` nằm trên Drive; bước B.3 sẽ tự chạy `nnUNetv2_predict --save_probabilities` trên SSD `/content/` kèm `--cleanup-raw-npz`.
- Cờ **`--c`** (continue) nối tiếp an toàn từ `checkpoint_latest.pth` trên Drive nếu Colab bị ngắt kết nối.

```bash
%%bash
set -e
export nnUNet_raw="/content/nnunet_work/nnUNet_raw"
export nnUNet_preprocessed="/content/nnunet_work/nnUNet_preprocessed"
export nnUNet_results="/content/drive/MyDrive/Block3_Runs/nnUNet_results"

# Lần đầu chạy (không bật --npz để tiết kiệm 7-10 GB dung lượng Google Drive):
nnUNetv2_train 501 3d_fullres 0 \
  -p nnUNetResEncUNetMPlans \
  -tr nnUNetTrainer_250epochs
```

```bash
%%bash
# Nếu Colab ngắt giữa chừng -> mount Drive, chạy lại Cell 3 & B.1 (nếu /content bị reset), rồi chạy lệnh RESUME này:
set -e
export nnUNet_raw="/content/nnunet_work/nnUNet_raw"
export nnUNet_preprocessed="/content/nnunet_work/nnUNet_preprocessed"
export nnUNet_results="/content/drive/MyDrive/Block3_Runs/nnUNet_results"

nnUNetv2_train 501 3d_fullres 0 \
  -p nnUNetResEncUNetMPlans \
  -tr nnUNetTrainer_250epochs \
  --c
```

### B.3. Chấm điểm Val + NB80 (108 ca) theo 2 chế độ: Tắt TTA & Bật TTA (khớp `--trainer nnUNetTrainer_250epochs`)

Chạy từng lô nhỏ (`--chunk-size 12`) trên SSD `/content/` và bật `--cleanup-raw-npz` để xóa ngay file `.npz` 3D thô sau mỗi ca (giữ dung lượng SSD `< 1 GB` và không đổ rác lên Drive):

```bash
%%bash
set -e
REPO_B3="/content/repo/blocks/block-03-deep-learning"
OUT_P5="/content/drive/MyDrive/Block3_Runs/p5_nnunetv2_resencm"
mkdir -p "$OUT_P5"

export nnUNet_raw="/content/nnunet_work/nnUNet_raw"
export nnUNet_preprocessed="/content/nnunet_work/nnUNet_preprocessed"
export nnUNet_results="/content/drive/MyDrive/Block3_Runs/nnUNet_results"

# Chế độ 1: TẮT TTA (--disable-tta) — ưu tiên kiểm tra tốc độ <= 60 giây/ca
python "$REPO_B3/tools/scripts/eval_nnunetv2_val_nb.py" \
  --pred-dir /content/nnunet_tmp_pred_notta \
  --output-json "$OUT_P5/p5_val_nb80_eval_notta.json" \
  --save-preds "$OUT_P5/val_nb80_preds_notta.npz" \
  --nnunet-images-tr "$nnUNet_raw/Dataset501_BHSD_Tier1/imagesTr" \
  --dataset-id 501 \
  --config 3d_fullres \
  --plans nnUNetResEncUNetMPlans \
  --trainer nnUNetTrainer_250epochs \
  --fold 0 \
  --run-predict \
  --chunk-size 12 \
  --disable-tta \
  --cleanup-raw-npz

# Chế độ 2: BẬT TTA — so sánh độ chính xác vs thời gian chạy (kiểm tra có vượt mốc 60 giây/ca không)
python "$REPO_B3/tools/scripts/eval_nnunetv2_val_nb.py" \
  --pred-dir /content/nnunet_tmp_pred_tta \
  --output-json "$OUT_P5/p5_val_nb80_eval_tta.json" \
  --save-preds "$OUT_P5/val_nb80_preds_tta.npz" \
  --nnunet-images-tr "$nnUNet_raw/Dataset501_BHSD_Tier1/imagesTr" \
  --dataset-id 501 \
  --config 3d_fullres \
  --plans nnUNetResEncUNetMPlans \
  --trainer nnUNetTrainer_250epochs \
  --fold 0 \
  --run-predict \
  --chunk-size 12 \
  --cleanup-raw-npz
```
