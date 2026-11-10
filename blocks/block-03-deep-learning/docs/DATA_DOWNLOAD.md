# DATA DOWNLOAD & BATCH PREPARATION GUIDE (Block 3)

Tài liệu này mô tả chi tiết nguồn dữ liệu, giấy phép, điều kiện truy cập, dung lượng thực tế đã đo ở Phase 1–2, và quy trình kiểm thử không cần tải dữ liệu (`--synthetic`) cũng như cách đồng đội tự chuẩn bị **BHSD** (nội bộ) và **PhysioNet CT-ICH** (đánh giá ngoài, bắt buộc tự đăng ký) trong ngân sách `storage_budget_gb = 30` GB (`min_free_gb = 50` GB).

> **Chốt Phase 2 (`block3/configs/config_v1.json`):** `rsna_enabled = false`. Tập nội bộ chính thức là **BHSD (192 volume / 191 bệnh nhân)** chia theo `patient_group_id` (`block3/data/splits/{train,validation,test}.csv`); **PhysioNet CT-ICH v1.3.1 (75 ca)** được khóa làm đánh giá ngoài ở Phase 6. Đồng đội **KHÔNG cần tải RSNA** và có thể chạy toàn bộ kiểm thử + pipeline bằng dữ liệu tổng hợp (`--synthetic`) ngay khi vừa clone repo.

---

## 1. Tổng quan các Dataset và Điều kiện Truy cập

| Dataset | Nguồn & Link | Điều khoản / Giấy phép | Dung lượng nén / Giải nén | Vai trò hiện tại trong Block 3 |
|---|---|---|---|---|
| **BHSD (192 volumes / 191 bệnh nhân)** | Hugging Face (`https://huggingface.co/datasets/WuBiao/BHSD/resolve/main/label_192.zip`) | Công khai, không cần tài khoản (`MIT` trên Hugging Face; `AIML` trong `dataset.json`; dẫn xuất từ RSNA nên trích dẫn cả BHSD 2023 và RSNA 2020). | Toàn bộ `label_192.zip`: **1.45 GB** (1.35 GiB) / Giải nén: **~4.20 GB** (192 CT `.nii.gz` + 192 mask 5-subtype). | **Tập nội bộ chính thức (`train/validation/test`)** cho Presence, 5-Subtype và Segmentation (`mask_ich.nii.gz`, `mask_subtype.nii.gz`). |
| **PhysioNet CT-ICH v1.3.1 (75 ca)** | PhysioNet (`https://physionet.org/content/ct-ich/1.3.1/`) | **Restricted Access** (*PhysioNet Restricted Health Data License 1.5.0*). Bắt buộc tài khoản PhysioNet cá nhân + ký DUA. **Nghiêm cấm chia sẻ dữ liệu cho nhau** qua Git, Google Drive hay bất kỳ kênh nào. | **0.60 GB** (0.56 GiB) zip nén / **2.95 GB** (2.75 GiB) giải nén (157 tệp: 75 CT `.nii` + 75 mask nhị phân `.nii` + metadata). | **Chỉ đánh giá ngoài ở Phase 6** (đã khóa khỏi train/val/chọn ngưỡng; `mask_type = "binary_ich_only"`). |
| **RSNA ICH (Stage 2)** | AWS Open Data (`s3://intracranial-hemorrhage/rsna-ihd-dataset.zip`, vùng `us-west-2`) | Không cần tài khoản AWS (`DOI: 10.1148/ryai.2020190211`). | Toàn bộ zip: **194.67 GB** (874,035 DICOMs). | **Đã khảo sát ở Phase 1 (1 ca), KHÔNG sử dụng (`rsna_enabled = false`)** — giữ code `remote_zip.py` để tham chiếu, đồng đội không cần tải. |
| **CQ500** | Kaggle (`crawford/qureai-headct`) | Cần tài khoản Kaggle + `CC BY-NC-SA 4.0`. | **28.66 GB** nén / **~62 GB** giải nén (491 exams). | Chưa tải (quá sát trần 30 GB). |
| **INSTANCE 2022 / M3D** | Grand Challenge / BAAI | Cần duyệt email thủ công / `>150 GB`. | `1.20 GB` / `>150 GB`. | **Không sử dụng**. |

---

## 2. Ghi chú Kỹ thuật về HTTP Range (BHSD & RSNA)

- `block3/src/remote_zip.py` đọc trực tiếp Central Directory và từng thành viên của file `.zip` từ xa qua HTTP Range (không cần tải toàn bộ file zip lớn).
- **RSNA (`194.67 GB` trên S3):** Vì chỉ có 1 file zip duy nhất (`rsna-ihd-dataset.zip`), không dùng được `aws s3 cp --include/--exclude`. Khảo sát Phase 1 đã đọc danh mục và thử 1 ca; Phase 2 đã chốt `rsna_enabled = false` nên không tải thêm.
- **BHSD (`1.45 GB` trên Hugging Face):** `block3/src/prepare_data.py --dataset bhsd` tự đọc Central Directory từ Hugging Face qua HTTP Range và chỉ tải/giải nén đúng số ca theo `--limit`, theo đúng split `block3/data/splits/{train,validation,test}.csv` (`134` train / `28` val / `30` test, `overlap_count = 0`).

---

## 3. PhysioNet CT-ICH v1.3.1 — Quy định Restricted Access (Bắt buộc cho Đồng đội & Người kiểm tra)

- **Trạng thái bản quyền:** Dataset này là **Restricted Access** thuộc **PhysioNet Restricted Health Data License 1.5.0**. Theo điều khoản số 3 của `LICENSE.txt` (*"The LICENSEE will not share access to PhysioNet restricted data with anyone else"*), **tuyệt đối không được chia sẻ dữ liệu này cho nhau** qua repo Git, Google Drive, hay bất kỳ kênh truyền tệp nào. Các thư mục dữ liệu (`raw_external/`, `raw_staging/`, `processed/`, `*.nii*`, `*.dcm`, `*.zip`) đều đã được khóa ngoài Git.
- **Hướng dẫn đồng đội / người kiểm tra tự đăng ký và tải hợp lệ:**
  1. Tự đăng ký tài khoản cá nhân tại `https://physionet.org/register/` và hoàn tất xác minh email/tài khoản theo quy trình của PhysioNet.
  2. Truy cập `https://physionet.org/content/ct-ich/1.3.1/`, đọc kỹ và tự ký thỏa thuận sử dụng dữ liệu (**Sign the Data Use Agreement — DUA**).
  3. Sau khi được cấp quyền, tự tải file zip `computed-tomography-images-for-intracranial-hemorrhage-detection-and-segmentation-1.3.1.zip` (`0.60 GB`) từ tài khoản cá nhân của bạn và giải nén vào `block3/data/raw_external/physionet_ct_ich/` (gồm `ct_scans/`, `masks/`, `hemorrhage_diagnosis_raw_ct.csv`, `Patient_demographics.csv`, `SHA256SUMS.txt`, `LICENSE.txt`).
  4. Xác minh toàn vẹn `156/156` tệp theo `SHA256SUMS.txt` trước khi chạy đánh giá Phase 6 (và có thể xóa file `.zip` sau khi đã kiểm hash khớp đủ 156/156 để tiết kiệm dung lượng).
- **Trích dẫn bắt buộc khi sử dụng hoặc báo cáo kết quả:**
  - Dataset: Hssayeni, M. (2020). *Computed Tomography Images for Intracranial Hemorrhage Detection and Segmentation* (version 1.3.1). PhysioNet. RRID:SCR_007345. `https://doi.org/10.13026/4nae-zg36`.
  - Bài báo gốc: Hssayeni, M. D., Croock, M. S., Salman, A. D., Al-khafaji, H. F., Yahya, Z. A., & Ghoraani, B. (2020). *Intracranial Hemorrhage Segmentation Using A Deep Convolutional Model*. Data, 5(1), 14. `https://www.mdpi.com/2306-5729/5/1/14`.

---

## 4. Lệnh Chạy Cho Đồng đội

Chạy từ thư mục gốc của Block 3 (`blocks/block-03-deep-learning/`):

```powershell
# 0. Chạy ngay KHÔNG CẦN DỮ LIỆU THẬT: unit tests + smoke test tổng hợp end-to-end
python -m pytest block3/tests -q
python block3/src/smoke_test.py --synthetic

# 1. Kiểm tra lại split theo patient_group_id (0 overlap) và xem tóm tắt kiểm kê
python block3/src/check_splits.py
python block3/src/inventory.py

# 2. (Tùy chọn nếu muốn tải dữ liệu thật) Tải & xử lý thử 1 ca BHSD từ Hugging Face qua HTTP Range
python block3/src/prepare_data.py --dataset bhsd --limit 1
```

Mọi ca BHSD đã xử lý được lưu cục bộ vào `block3/data/processed/bhsd/<case_id>.npz` (bỏ qua khỏi Git) và ghi nhận checksum `sha256` vào `block3/data/processed/manifest.jsonl` (hỗ trợ chạy tiếp nếu bị ngắt).
