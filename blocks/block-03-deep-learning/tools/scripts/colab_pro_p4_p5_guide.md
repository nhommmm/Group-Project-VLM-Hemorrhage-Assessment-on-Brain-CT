# Hướng dẫn chạy P4 (Multi-task 2.5D) & P5 (nnU-Net v2 ResEnc M) trên Google Colab Pro

> **Lưu ý an toàn:** Toàn bộ lệnh dưới đây chỉ dùng tập **Tier-1 Train (434 ca)** và **Val + NB80 (108 ca)**. Tuyệt đối **KHÔNG** chấm điểm trên tập `test.csv` ở Phase 2.

---

## Cell 1 — Chuẩn bị môi trường, Mount Google Drive & Clone đúng nhánh

```bash
# 1. Mount Google Drive (chạy trong cell Python của Colab)
from google.colab import drive
drive.mount("/content/drive")
```

```bash
%%bash
set -e

# 2. Kiểm tra GPU (L4 24GB hoặc A100 40GB/80GB)
nvidia-smi --query-gpu=name,memory.total --format=csv

# 3. Cài thư viện cần thiết (đã bổ sung pydicom)
pip install -q monai nibabel pydicom scikit-learn scipy tqdm jsonschema pytest

# 4. Clone đúng repo và đúng nhánh feat/block3-consensus
REPO_DIR="/content/Group-Project-VLM-Hemorrhage-Assessment-on-Brain-CT"
if [ ! -d "$REPO_DIR" ]; then
  git clone -b feat/block3-consensus \
    https://github.com/mronion112/Group-Project-VLM-Hemorrhage-Assessment-on-Brain-CT.git \
    "$REPO_DIR"
else
  cd "$REPO_DIR" && git fetch origin && git checkout feat/block3-consensus && git pull --ff-only
fi
```

---

## Cell 2 — Smoke Test PyTorch & Anti-Leakage ngay trên Colab (BẮT BUỘC trước khi train)

Chạy kiểm thử tự động các test PyTorch/MONAI của P4 (kiểm tra ánh xạ SDH kênh 5 -> cột 2, `FixedConsistencyLoss`, gradient `detach_seg`) và test xuất dữ liệu/chống rò rỉ của P5:

```bash
%%bash
set -e
cd /content/Group-Project-VLM-Hemorrhage-Assessment-on-Brain-CT/blocks/block-03-deep-learning
pytest -v tools/tests/test_p4_multitask_loss.py tools/tests/test_nnunetv2_export.py tools/tests/test_consensus_metrics_and_npz.py
```

*(Kỳ vọng: **100% PASSED, 0 SKIPPED, 0 ERROR** trên Colab GPU.)*

---

## Cell 3 — Giải nén dữ liệu từ Google Drive ra SSD `/content`

Điều chỉnh `DRIVE_DATA` theo thư mục trên Drive chứa `label_192.zip`, `tier1_las_bundle.tar`, và 2 file zip kết quả Part 1 / Part 2:

```bash
%%bash
set -e
REPO_B3="/content/Group-Project-VLM-Hemorrhage-Assessment-on-Brain-CT/blocks/block-03-deep-learning"
DRIVE_DATA="/content/drive/MyDrive/Block3_Data"   # Sửa nếu thư mục Drive của bạn đặt tên khác

mkdir -p "$REPO_B3/.data_raw/raw_bhsd" "$REPO_B3/.data_raw/tier1_las" "$REPO_B3/results/experiments"

# Giải nén BHSD label_192 (nếu chưa có)
if [ ! -d "$REPO_B3/.data_raw/raw_bhsd/label_192/images" ]; then
  unzip -q "$DRIVE_DATA/label_192.zip" -d "$REPO_B3/.data_raw/raw_bhsd/"
fi

# Giải nén Tier-1 LAS bundle (mbh_val48, clean2, nb_train250, nb_val80)
if [ ! -d "$REPO_B3/.data_raw/tier1_las/nb_val80" ]; then
  tar -xf "$DRIVE_DATA/tier1_las_bundle.tar" -C "$REPO_B3/.data_raw/"
fi

# Copy 2 file zip checkpoint nền (dùng cho warm-start P4 hoặc baseline NPZ)
cp -n "$DRIVE_DATA/Block3_Part1_Classification_Results.zip" "$REPO_B3/results/experiments/" || true
cp -n "$DRIVE_DATA/Block3_Part2_Segmentation_Results.zip" "$REPO_B3/results/experiments/" || true

ls -lh "$REPO_B3/.data_raw/raw_bhsd/label_192" "$REPO_B3/.data_raw/tier1_las"
```

---

## Phần A — Chạy P4 (Multi-task 2.5D SegResNetDS + FixedConsistencyLoss)

- **L4 (24 GB VRAM):** dùng `--batch-size 16`
- **A100 (40 GB / 80 GB VRAM):** dùng `--batch-size 32`
- Checkpoint `last.pt` và `best.pt` lưu trực tiếp lên Google Drive (`--output-dir`). Nếu Colab ngắt giữa chừng, chỉ cần chạy lại **đúng lệnh đó kèm cờ `--resume`**.

```bash
%%bash
set -e
REPO_B3="/content/Group-Project-VLM-Hemorrhage-Assessment-on-Brain-CT/blocks/block-03-deep-learning"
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

REPO_B3="/content/Group-Project-VLM-Hemorrhage-Assessment-on-Brain-CT/blocks/block-03-deep-learning"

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

### B.2. Huấn luyện P5 (Khóa cờ `-p nnUNetResEncUNetMPlans` + `--c` để Resume an toàn)

- Chạy bản Smoke Test **250 epoch** (`-tr nnUNetTrainer_250epochs`) trước để so sánh công bằng Top 5. Nếu P5 thắng vào Phase 3, mới chạy đầy đủ 1000 epoch (bỏ `-tr nnUNetTrainer_250epochs`).
- Cờ **`--c`** (continue) tự động nối tiếp từ `checkpoint_latest.pth` trong `$nnUNet_results` trên Drive nếu Colab bị đứt session!

```bash
%%bash
set -e
export nnUNet_raw="/content/nnunet_work/nnUNet_raw"
export nnUNet_preprocessed="/content/nnunet_work/nnUNet_preprocessed"
export nnUNet_results="/content/drive/MyDrive/Block3_Runs/nnUNet_results"

# Lần đầu chạy (bỏ --c ở lượt đầu tiên; từ lượt nối tiếp thêm --c):
nnUNetv2_train 501 3d_fullres 0 \
  -p nnUNetResEncUNetMPlans \
  -tr nnUNetTrainer_250epochs \
  --npz
```

```bash
%%bash
# Nếu Colab ngắt giữa chừng -> chỉ cần mount Drive, chạy lại B.1 (nếu /content bị reset), rồi chạy lệnh RESUME này:
export nnUNet_raw="/content/nnunet_work/nnUNet_raw"
export nnUNet_preprocessed="/content/nnunet_work/nnUNet_preprocessed"
export nnUNet_results="/content/drive/MyDrive/Block3_Runs/nnUNet_results"

nnUNetv2_train 501 3d_fullres 0 \
  -p nnUNetResEncUNetMPlans \
  -tr nnUNetTrainer_250epochs \
  --c
```

### B.3. Chấm điểm Val + NB80 (108 ca) theo 2 chế độ: Tắt TTA & Bật TTA (tự dọn `.npz` 3D)

Chạy từng lô nhỏ (`--chunk-size 12`) trên SSD `/content/nnunet_tmp_pred` và bật `--cleanup-raw-npz` để xóa ngay file `.npz` 3D thô sau mỗi ca (giữ dung lượng ổ đĩa `< 1 GB` thay vì phình `7-10 GB`):

```bash
%%bash
set -e
REPO_B3="/content/Group-Project-VLM-Hemorrhage-Assessment-on-Brain-CT/blocks/block-03-deep-learning"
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
  --fold 0 \
  --run-predict \
  --chunk-size 12 \
  --disable-tta \
  --cleanup-raw-npz

# Chế độ 2: BẬT TTA — so sánh độ chính xác vs thời gian chạy (để kiểm tra có vượt mốc 60 giây/ca không)
python "$REPO_B3/tools/scripts/eval_nnunetv2_val_nb.py" \
  --pred-dir /content/nnunet_tmp_pred_tta \
  --output-json "$OUT_P5/p5_val_nb80_eval_tta.json" \
  --save-preds "$OUT_P5/val_nb80_preds_tta.npz" \
  --nnunet-images-tr "$nnUNet_raw/Dataset501_BHSD_Tier1/imagesTr" \
  --dataset-id 501 \
  --config 3d_fullres \
  --plans nnUNetResEncUNetMPlans \
  --fold 0 \
  --run-predict \
  --chunk-size 12 \
  --cleanup-raw-npz
```
