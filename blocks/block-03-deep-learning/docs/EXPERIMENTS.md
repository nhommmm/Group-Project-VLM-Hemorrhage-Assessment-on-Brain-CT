# EXPERIMENTS & ABLATION LOG (Block 3 — CPU-Only)

Tài liệu này ghi nhận kết quả thực nghiệm có kiểm soát của Block 3 trên máy phát triển **Lenovo ThinkBook 14 G8** (`Intel Core i5-13420H`, 8 nhân / 12 luồng, RAM `15.55 GB`, không có GPU rời/CUDA, chạy trên `PyTorch 2.15.0+cpu`, `Python 3.14.0`).

Mọi số liệu dưới đây được trích xuất nguyên văn từ [smoke_test_cpu.json](../block3/results/latency/smoke_test_cpu.json) và [phase2_budget_benchmark.json](../block3/results/latency/phase2_budget_benchmark.json).

---

## 0. Quyết định Nguồn Dữ Liệu Chính Thức & Loại Trừ RSNA (`rsna_enabled = false`)

1. **RSNA ICH Stage 2 — Đã khảo sát, KHÔNG sử dụng (`rsna_enabled = false`):**
   - Đã khảo sát danh mục ZIP trên S3 (`874,035` DICOMs, chỉ có nhãn mức ảnh 2D, không có mask pixel) và tải thử **1 ca duy nhất** (`rsna_0007c6017e8b082b`, 42 lát).
   - Theo quyết định Phase 2: đặt `rsna_enabled = false` trong [config_v1.json](../block3/configs/config_v1.json), loại RSNA khỏi `manifest.jsonl`, khỏi các file split (`splits/*.csv`) và mọi thí nghiệm. Các file RSNA đã khảo sát được tách riêng tại chỗ kèm ghi chú `"surveyed_not_used"`.
   - **Hệ quả:** Mô hình phân loại của Block 3 **chỉ huấn luyện và đánh giá nội bộ trên BHSD (192 ca / 191 bệnh nhân)**; kết quả không áp dụng cho bộ RSNA.
2. **Tập nội bộ chính thức — BHSD (`192` volume / `191` bệnh nhân duy nhất, chia theo `patient_group_id`):**
   - Kiểm kê tổng hợp toàn bộ 192 ground-truth mask ([bhsd_inventory_summary.json](../block3/data/inventory/bhsd_inventory_summary.json)) xác nhận có **191 bệnh nhân duy nhất**: `1` bệnh nhân (`pgrp_a20fb3dd43f9e801`) có **2 volume** (đều được xếp cùng vào `train`), `190` bệnh nhân còn lại mỗi người `1` volume.
   - Tổng cộng **`6,404` lát axial** (`2,368` lát dương tính = `36.98%`, `4,036` lát âm tính = `63.02%`).

| Tập (Split theo `patient_group_id`) | Số volume | Số bệnh nhân duy nhất | Tổng số lát | Lát dương (`ICH=1`) | Lát âm (`ICH=0`) | Phân bố volume theo Subtype (`IPH / SAH / IVH / SDH / EDH`) |
|---|---:|---:|---:|---:|---:|---|
| **`train`** | `134` | `133` | `4,437` | `1,663` (`37.48%`) | `2,774` (`62.52%`) | `IPH: 89, SAH: 75, IVH: 74, SDH: 48, EDH: 16` |
| **`validation`** *(giữ 100% lát tự nhiên)* | `28` | `28` | `952` | `341` (`35.82%`) | `611` (`64.18%`) | `IPH: 20, SAH: 20, IVH: 16, SDH: 10, EDH: 3` |
| **`test`** *(giữ 100% lát tự nhiên, khóa)* | `30` | `30` | `1,015` | `364` (`35.86%`) | `651` (`64.14%`) | `IPH: 18, SAH: 14, IVH: 14, SDH: 12, EDH: 4` |
| **Tổng BHSD** | **`192`** | **`191`** | **`6,404`** | **`2,368`** | **`4,036`** | `IPH: 127, SAH: 109, IVH: 104, SDH: 70, EDH: 23` |

3. **Tập đánh giá ngoài (Đã khóa đến Phase 6) — PhysioNet CT-ICH v1.3.1 (`75` ca):**
   - `36` ca dương tính (`EDH: 21, IPH: 16, SAH: 7, IVH: 5, SDH: 4`) và `39` ca âm tính (`2,814` lát). Chỉ mở đúng 1 lần ở Phase 6 sau Gate 4.

---

## 1. Hiệu ứng Giảm Độ Phân Giải Mặt Phẳng (`512x512 → 256x256 → 512x512`) lên Dice và HD95

### 1.1. Kết quả đo thực nghiệm trần lượng tử hóa (Upper-Bound Quantization Effect)
Đánh giá trực tiếp việc hạ mẫu mask ground-truth từ `512x512` xuống `256x256` rồi khôi phục lại `512x512` (`order=0`) so với chính mask gốc `512x512` (với `spacing = (0.4883, 0.4883, 5.0) mm`):

| Mẫu kiểm thử | Số voxel dương trên lưới gốc `(Z, 512, 512)` | Dice trên lưới gốc (`512x512`) | Sai số trần `1 - Dice` do giảm phân giải | `HD95` trên lưới gốc (`mm`) | Nhận xét kỹ thuật |
|---|---:|---:|---:|---:|---|
| **Tổn thương trung bình tổng hợp** (`r = 16 px ≈ 7.81 mm`, 4 lát) | `3,188` | **`0.957489`** | `-0.0425` | **`0.4883 mm`** | Tổn thương khối lớn (`~3.05 mL`) bị ảnh hưởng nhẹ ở biên (1 pixel gốc). |
| **Ca thật BHSD** (`bhsd_009adb6527f7500c`, 33 lát) | `504` | **`0.877510`** | `-0.1225` | **`0.4883 mm`** | Tổn thương thật kích thước nhỏ–vừa (`504` voxel ≈ `0.60 mL`) mất ~`12.25%` trần Dice chỉ riêng do bước lưới `2x` ở biên. |
| **Tổn thương nhỏ tổng hợp** (`r = 4 px ≈ 1.95 mm`, 2 lát) | `98` | **`0.845361`** | `-0.1546` | **`0.4883 mm`** | Tổn thương rất nhỏ (`98` voxel ≈ `0.12 mL`) nhạy cảm với sai số biên 1 pixel. |
| **Liềm mỏng sát sọ tổng hợp** (dày `2 px ≈ 0.98 mm`, mô phỏng SDH/SAH mỏng) | `4,516` | **`0.684980`** | `-0.3150` | **`0.4883 mm`** | Tổn thương dạng dải mỏng `2 px` chịu suy giảm trần Dice mạnh nhất (`ceiling = 0.6850`). |

---

## 2. Đo Thực Nghiệm Tốc Độ & RAM trên CPU (Trước và Sau Khi Giải Phóng RAM Nền)

### 2.1. Tác động quyết định của RAM trống (`0.40–3.28 GB` trống vs `8.78–8.86 GB` trống)
- Khi máy còn mở ứng dụng nền (`RAM used = 78%–97%`, trống `0.40–3.28 GB`), tiến trình Python bị đẩy sang Windows pagefile (`peak_pagefile_mb = 2,809 MB`), làm `mobilenet_v3_small` mất `307.43 ms/lát` và `TinyUNet2D` mất `662.78 ms/lát`.
- Sau khi đóng ứng dụng nền (**`RAM used = 43%`, trống `8.78–8.86 GB / 15.55 GB`**), toàn bộ tensor nằm trong RAM vật lý, giúp tốc độ CPU **tăng vọt từ `7.5x` đến `13.8x`** ([phase2_budget_benchmark.json](../block3/results/latency/phase2_budget_benchmark.json)):

### 2.2. Bảng đo tốc độ Classification (`256x256`, `batch_size = 8`, 8 luồng CPU, khi RAM trống `8.78 GB`)

| Mô hình & Chế độ huấn luyện | Tốc độ thực tế (`ms / lát`) | Thời gian / Epoch với `2,500` lát train | Thời gian / Epoch với `3,326` lát train (1:1 pos:neg) | Peak RSS (`MB`) | Peak Pagefile (`MB`) |
|---|---:|---:|---:|---:|---:|
| **`mobilenet_v3_small` — Last-block + Head** | **`7.41 ms`** | **`0.31 phút` (`18.5 s`)** | **`0.41 phút` (`24.6 s`)** | `588.26 MB` | `1,366.78 MB` |
| **`mobilenet_v3_small` — Full Fine-tune** | **`22.19 ms`** | **`0.92 phút` (`55.5 s`)** | **`1.23 phút` (`73.8 s`)** | `587.34 MB` | `1,366.19 MB` |
| **`resnet18` — Last-block + Head** | **`48.82 ms`** | **`2.03 phút`** | **`2.71 phút`** | `791.41 MB` | `1,784.48 MB` |
| **`resnet18` — Full Fine-tune** | **`91.13 ms`** | **`3.80 phút`** | **`5.05 phút`** | `791.41 MB` | `1,784.48 MB` |

### 2.3. Đánh giá 3 Phương án Độ phân giải cho `TinyUNet2D` (`base = 16`, `batch_size = 4`, khi RAM trống `8.78 GB`)

| Phương án U-Net | Huấn luyện (Input) | Suy luận (Input) | Trần Dice (liềm mỏng `2px` / ca BHSD `504` vox) | Tốc độ Train (`ms / mẫu`) | Thời gian 1 Epoch (`2,495` lát: `1,663` dương + `832` âm) | Thời gian 15 Epochs | Suy luận 1 volume (`33` lát) | Peak RSS (`MB`) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **U1 — Thu nhỏ `256x256`** | Lát thu nhỏ `256x256` | Lát `256x256` → phóng `512x512` (`order=0`) | `0.6850` / `0.8775` *(bị chặn trần)* | **`88.65 ms`** | **`3.69 phút`** | **`55.3 phút`** | **`1.030 s`** | `982.65 MB` |
| **U2 — Crop `256x256` trên lưới gốc `512x512` + Suy luận `512x512` (Khuyến nghị)** | Patch `256x256` cắt trực tiếp từ ảnh gốc `512x512` (không giảm phân giải) | Lát nguyên gốc `512x512` (không cần nội suy) | **`1.0000` / `1.0000`** *(không mất phân giải)* | **`88.65 ms`** *(bằng hệt U1)* | **`3.69 phút`** | **`55.3 phút`** | **`4.181 s`** *(28 ca val = `1.95 phút`)* | `1,314.57 MB` |
| **U3 — Full-slice `512x512`** | Toàn lát gốc `512x512` | Lát nguyên gốc `512x512` | `1.0000` / `1.0000` | `381.95 ms` *(chậm gấp `4.3x`)* | `15.88 phút` | `238.2 phút` (`~4.0 giờ`) | `4.181 s` | `2,075.53 MB` |
