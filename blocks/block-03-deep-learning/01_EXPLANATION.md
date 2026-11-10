# 01_EXPLANATION — Giải Thích Thiết Kế, Dữ Liệu & Giới Hạn Kỹ Thuật (Block 3)

Tài liệu này giải thích rõ phạm vi của **Block 3 (Deep Learning)** trong dự án *"VLM Hemorrhage Assessment on Brain CT"*, các quyết định dữ liệu và kiến trúc dưới ràng buộc phần cứng thực tế (CPU-only, 16 GB RAM), và những hệ quả/giới hạn cần hiểu đúng khi đọc kết quả.

---

## 1. Block 3 làm gì và KHÔNG làm gì

### Block 3 chịu trách nhiệm:
1. **Phát hiện xuất huyết nội sọ (ICH Presence — 3 trạng thái):** Dự đoán xác suất xuất huyết và ánh xạ sang `positive` / `negative` / `uncertain` theo quy tắc khóa ở Gate 4.
2. **Phân loại đa nhãn 5 subtype (`EDH`, `SDH`, `SAH`, `IPH`, `IVH`):** Xuất vector điểm tin cậy $\mathbf{p} = [p_{\text{EDH}}, p_{\text{SDH}}, p_{\text{SAH}}, p_{\text{IPH}}, p_{\text{IVH}}]$ ở mức lát cắt (slice-level) và tổng hợp lên mức ca chụp (exam-level aggregation: `max` vs `top-k mean`).
3. **Phân đoạn tổn thương (Segmentation):**
   - Xuất mask nhị phân 3D `mask_ich.nii.gz` ($M(x,y,z) \in \{0,1\}$) khớp đúng `shape`, `affine`, `spacing` của volume đầu vào.
   - Xuất mask đa lớp 5 subtype `mask_subtype.nii.gz` ($\{0..5\}$) khi huấn luyện trên BHSD.
4. **Xuất `findings.json` hợp lệ theo `docs/INTERFACE_CONTRACT.md` (`schema_version: "1.0"`):**
   - Không tự ý thay đổi schema dùng chung của nhóm.
   - Thông tin bounding box 3D theo voxel (`extent`) và bên (`left`/`right`/`bilateral` từ mask) được ghi vào một **file phụ riêng của Block 3**, trong khi `findings.json#/localization` giữ `side` và để `regions: []` kèm cảnh báo rõ ràng (vì suy luận vùng giải phẫu sâu cần đăng ký chuẩn atlas, không thuộc Block 3).

### Block 3 KHÔNG làm:
- **Không tính thể tích máu bằng mL (`volume_ml`)**: thuộc **Block 4**. Block 3 chỉ đảm bảo mask NIfTI xuất ra bảo toàn nguyên vẹn kích thước lưới và `voxel_spacing_mm`.
- **Không sinh báo cáo ngôn ngữ tự nhiên bằng VLM**: thuộc **Block 5**.
- **Không chạy khử nhiễu chuyển động bằng Diffusion (`diffusion-based motion correction`)**: tùy chọn mở rộng ngoài phạm vi.

---

## 2. Dữ liệu sử dụng, Quy tắc Chia tập theo Bệnh nhân & Hệ quả

### 2.1. Các bộ dữ liệu chính thức dùng trong Block 3
1. **BHSD (`WuBiao/BHSD`, `label_192.zip` — Nội bộ `train / validation / test`):**
   - Gồm **192 volume 3D NIfTI** kèm **192 mask 3D gán nhãn 5 subtype ở mức voxel** (`0=background, 1=EDH, 2=IPH, 3=IVH, 4=SAH, 5=SDH`), tổng cộng **`6,404` lát axial** (`2,368` lát dương tính = `36.98%`, `4,036` lát âm tính = `63.02%`).
   - **Kiểm tra định danh bệnh nhân:** Tên file có cấu trúc `ID_<patient>_ID_<study>.nii.gz`. Kiểm kê toàn bộ 192 volume xác nhận có **191 bệnh nhân duy nhất**: bệnh nhân `ID_2db7ee14` có **2 volume** (`ID_2db7ee14_ID_2591d00dfc` và `ID_2db7ee14_ID_f27e38fdfd`), 190 bệnh nhân còn lại mỗi người 1 volume.
   - **Chia tập theo bệnh nhân (`patient_group_id`, tỷ lệ 70/15/15, `seed = 2026`, phân tầng theo subtype hiếm nhất):**
     - `train`: **134 volume / 133 bệnh nhân** (`4,437` lát: `1,663` dương, `2,774` âm; cả 2 volume của `ID_2db7ee14` đều nằm trong `train`).
     - `validation`: **28 volume / 28 bệnh nhân** (`952` lát: `341` dương, `611` âm).
     - `test`: **30 volume / 30 bệnh nhân** (`1,015` lát: `364` dương, `651` âm).
     - Kiểm tra tự động bằng [block3/src/check_splits.py](block3/src/check_splits.py): `overlap_count = 0`.
2. **PhysioNet CT-ICH v1.3.1 (`75` volume NIfTI — Chỉ dùng làm Đánh giá ngoài ở Phase 6):**
   - Thuộc giấy phép **Restricted Access** (*PhysioNet Restricted Health Data License 1.5.0*), lưu cục bộ trong `block3/data/raw_external/physionet_ct_ich/` (đã khóa trong `.gitignore`, tuyệt đối không chia sẻ lên Git/Drive).
   - Chỉ có mask ICH nhị phân (`[0, 254]` → nhị phân hóa `{0, 1}`, `mask_type = "binary_ich_only"`) và nhãn 5 subtype theo lát (`2,814` lát).
   - **Không dùng để huấn luyện hay chọn ngưỡng**, chỉ mở đúng 1 lần ở Phase 6 sau khi khóa cấu hình ở Gate 4. Vì chỉ có 75 ca (36 dương tính: `EDH=21, IPH=16, SAH=7, IVH=5, SDH=4`; 39 âm tính), báo cáo bắt buộc kèm khoảng tin cậy 95% và ghi rõ số liệu theo từng subtype đơn lẻ trên PhysioNet có cỡ mẫu quá nhỏ nên không đủ độ tin cậy thống kê.

### 2.2. Ghi chú rõ về RSNA ICH (`rsna_enabled = false` — Đã khảo sát, KHÔNG sử dụng)
- Ở Phase 1, dự án đã khảo sát bộ **RSNA Stage 2** trên AWS S3 (`rsna-ihd-dataset.zip`, `194.67 GB` nén, `874,035` file DICOM, chỉ có nhãn mức ảnh 2D, không có mask pixel) và tải thử **1 ca duy nhất** (`rsna_0007c6017e8b082b`, 42 lát DICOM).
- **Quyết định ở Phase 2:** Đặt `rsna_enabled = false` trong [block3/configs/config_v1.json](block3/configs/config_v1.json), loại RSNA khỏi `manifest.jsonl`, khỏi các file split (`splits/*.csv`) và mọi thí nghiệm huấn luyện/đánh giá. Các file RSNA đã khảo sát được giữ nguyên tại chỗ kèm trạng thái `"surveyed_not_used"`.
- **Hệ quả khoa học bắt buộc lưu ý:**
  1. Mô hình phân loại (Presence & 5 Subtypes) của Block 3 **chỉ được huấn luyện và đánh giá nội bộ trên BHSD (192 ca / 191 bệnh nhân)**; do đó **kết quả không đại diện và không áp dụng trực tiếp cho toàn bộ phân phối RSNA (>25,000 exam)**.
  2. Trong BHSD `label_192`, cả `192/192` volume đều là các ca có xuất huyết (`0` volume hoàn toàn âm tính ở mức ca chụp), mặc dù ở **mức lát cắt** có `4,036/6,404` lát âm tính (`63.02%`) và ở **mức ca theo từng subtype** đều có đầy đủ các ca dương tính và âm tính (ví dụ `EDH`: 23 ca dương / 169 ca âm; `SDH`: 70 ca dương / 122 ca âm). Vì vậy, trên BHSD nội bộ, các chỉ số `Specificity` và `AUROC` cho bài toán `any ICH` được đo đầy đủ ở **mức lát cắt**, còn ở **mức ca chụp (`exam-level any ICH`)** cần đối chiếu bổ sung trên tập đánh giá ngoài **PhysioNet CT-ICH** (nơi có 36 ca dương tính và 39 ca âm tính).

---

## 3. Vì sao chọn Mô hình 2D Nhẹ & Chiến lược lấy mẫu chỉ ở tập Train

- **Ràng buộc phần cứng:** Máy phát triển chỉ có CPU `Intel Core i5-13420H` (8 nhân, 12 luồng), GPU tích hợp Intel UHD (không có CUDA) và RAM `15.55 GB` (trần cho phép của pipeline `ram_cap_gb = 6.0`, `num_workers = 0`).
- **Chiến lược lấy mẫu lát âm:** Chỉ giảm mẫu lát âm ở tập **TRAIN** để cân bằng lớp và giảm thời gian mỗi epoch trên CPU; tập **VALIDATION** (`952` lát) và **TEST** (`1,015` lát) **giữ nguyên 100% số lát với tỷ lệ tự nhiên** để `Sensitivity`, `Specificity`, `AUROC`, `AUPRC` phản ánh đúng thực tế.
