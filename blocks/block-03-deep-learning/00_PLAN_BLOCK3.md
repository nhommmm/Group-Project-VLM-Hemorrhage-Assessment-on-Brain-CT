# KẾ HOẠCH CHI TIẾT — BLOCK 3: DEEP LEARNING (v5: đã đối chiếu đề bài + phần cứng + chiến lược lưu trữ ~10 GB)

**Trạng thái:** CHỜ DUYỆT LẦN CUỐI. Antigravity KHÔNG được thực thi gì trước khi người dùng xác nhận.
**Repo:** https://github.com/nhommmm/Group-Project-VLM-Hemorrhage-Assessment-on-Brain-CT
**Đề bài:** `Report_Pipeline_Gr_Project.pdf` trong repo (người dùng gửi kèm cho Antigravity).
**Máy thực hiện:** ThinkBook 14 G8, Intel Core i5-13420H, RAM 16 GB, ổ 474.7 GB, GPU tích hợp Intel UHD Graphics (không có GPU rời, không có CUDA) → huấn luyện bằng CPU.

---

## 0. Nguyên tắc chính (thay đổi so với v2)

1. **Block 3 chạy độc lập.** Không chờ, không phụ thuộc đầu ra của Block 1 hoặc Block 2. Block 3 tự lo: tải dữ liệu, kiểm kê, chia tập, tiền xử lý, huấn luyện, đánh giá. Các phần này là sản phẩm chính thức của Block 3, **không còn gắn nhãn TEMPORARY**.
2. **Benchmark là của riêng Block 3**, đo trên dữ liệu, split và máy của Block 3. Không phụ thuộc số liệu block khác.
3. **Tài liệu là trọng tâm.** Mục tiêu: một người kiểm tra, chưa từng thấy dự án, có thể làm theo tài liệu để cài đặt, chạy thử và tái lập kết quả mà không cần hỏi lại.
4. Đầu vào của Block 3: một ca CT (NIfTI hoặc chuỗi DICOM) do chính Block 3 đọc bằng loader riêng. Đầu ra: `findings.json` + mask. Schema `findings.json` lấy từ INTERFACE_CONTRACT.md (xem mục 3).

---

## 1. Đối chiếu đề bài (đã đọc đủ 10 trang)

Figure 1 của đề: 3D CT → Preprocessing → **Deep Learning (detection, subtype classification, masks)** → Structured Findings → VLM. Block 3 chính là ô Deep Learning.

| Yêu cầu của đề | Mục trong đề | Block 3 xử lý thế nào |
|---|---|---|
| Phát hiện xuất huyết, 3 trạng thái: positive / negative / uncertain | 1, 6 | **Làm** |
| 5 subtype, vector p = [pEDH, pSDH, pSAH, pIPH, pIVH], multi-label | 5.1 | **Làm** |
| Chọn kiến trúc bằng **thí nghiệm có kiểm soát** (CNN/ViT, 2D + aggregation / 3D), không mặc định kiến trúc nào tốt nhất | 5.1 | **Làm ở quy mô CPU:** so sánh ít nhất 2 backbone cùng split, cùng ngân sách (Phase 2) |
| Segmentation mask M(x,y,z) ∈ {0,1}. nnU-Net 3D là ứng viên, phải đánh giá theo **ngân sách tính toán** | 5.2 | **Làm** 2D U-Net; viết phân tích khả thi nnU-Net 3D trên máy này (không bắt buộc chạy) |
| Thể tích mL từ mask và voxel spacing | 5.3 | **Không** (Block 4). Block 3 chỉ đảm bảo mask cùng hệ tọa độ, spacing đúng |
| Tiền xử lý: đổi HU **chỉ khi metadata cho phép (không giả định)**, giữ orientation/spacing, nhiều cửa sổ gồm cửa sổ nhạy SDH, giữ thứ tự lát | 3.2 | **Làm** trong `preprocess.py`, kèm ablation cửa sổ |
| Diffusion-based motion-artifact correction | 3.2, 7.3 | **Không** (tùy chọn, ngoài phạm vi Block 3) |
| Chia tập theo patient/exam, đánh giá ngoài khi có dữ liệu tương thích | 4, 9.2 | **Làm** |
| Structured findings: presence, subtype + confidence, location, volume | 6 | Block 3 cung cấp presence, subtype + score, mask. **Location: xem câu hỏi mở bên dưới** |
| VLM sinh báo cáo | 6, 9.2 | **Không** (Block 5) |

**Câu hỏi mở về location:** đề yêu cầu location gồm vùng giải phẫu, bên, mức độ lan "derived from validated predictions and masks", nhưng không nói block nào tính. Antigravity phải đọc INTERFACE_CONTRACT.md và OWNERSHIP.md để xác định. Mặc định nếu contract giao cho Block 3: chỉ xuất extent (bounding box theo voxel) và bên trái/phải khi orientation trong header đáng tin cậy. **Không suy ra vùng giải phẫu** (cần atlas) nếu contract không yêu cầu.

---

## 2. Phần cứng và hệ quả (đã xác nhận)

| Thành phần | Giá trị | Hệ quả |
|---|---|---|
| CPU | i5-13420H (8 nhân, 12 luồng) | Train mô hình nhỏ, chậm |
| GPU | **Intel UHD Graphics tích hợp** (bộ nhớ chia sẻ 7.8 GB lấy từ RAM) | **Không có CUDA.** Dùng PyTorch bản CPU. Không dựa vào GPU tích hợp |
| RAM | 16 GB (15.6 GB dùng được). **Ảnh Task Manager cho thấy đang dùng 14.4/15.6 GB (92%) khi chưa chạy gì của dự án** | Chỉ còn khoảng 1 GB trống. Đây là rủi ro lớn nhất |
| Ổ cứng | 474.7 GB tổng, SSD NVMe. **Đo thực tế tại Phase 0: trống 235.19 GB** (ước lượng ~10 GB ban đầu là sai) | Đặt `storage_budget_gb = 30`, `min_free_gb = 50`. Áp dụng chiến lược mục 2b |

Hệ quả thiết kế:
- **Giải phóng RAM trước khi chạy:** đóng trình duyệt và ứng dụng nền. Chính Antigravity (IDE) cũng tốn RAM, nên các lệnh train dài nên chạy khi đã đóng bớt ứng dụng.
- Đặt trần RAM cho pipeline (khoảng 6–8 GB) trong config. `num_workers` thấp, batch nhỏ, đọc từng ca.
- **Mọi lệnh train phải có checkpoint định kỳ và resume được** (máy xách tay có thể ngủ, treo hoặc hết pin). Cắm sạc, chọn chế độ hiệu năng cao, ghi nhận nếu CPU bị hạ xung nhịp do nhiệt.
- Dùng 2D U-Net nhỏ thay nnU-Net 3D. Classification dùng backbone nhỏ pretrained, ưu tiên trích đặc trưng rồi huấn luyện đầu phân loại nhẹ.
- Dùng tập con có kiểm soát. **Kích thước tập con được chọn sau smoke test:** đo thời gian/epoch thực tế rồi chọn sao cho toàn bộ quá trình train nằm trong khả năng máy. Không đoán trước con số.
- Latency đo trên CPU này. Kết quả có thể thấp hơn các nghiên cứu tham khảo trong đề, phải báo trung thực, không so trực tiếp.

---

## 2b. Chiến lược lưu trữ (cập nhật theo số đo thật 235.19 GB trống): ngân sách 30 GB, tải theo lô

Các con số dưới đây đã được **cập nhật sau khi đo thực tế ở Phase 0** (`free_gb = 235.19`). Ngân sách dự án khóa ở `storage_budget_gb = 30` (gồm cả `processed/` và `raw_staging/`) và ngưỡng an toàn `min_free_gb = 50`.

| Hạng mục | Thực tế / Ngân sách | Ghi chú |
|---|---|---|
| Môi trường Python (`.venv`) + PyTorch CPU | **1.048 GB** (đã đo) | Trọng số pretrained nhỏ sẽ cộng thêm vài trăm MB |
| Ngưỡng trống tối thiểu (`min_free_gb`) | **50 GB** | Dừng ngay nếu ổ C: còn dưới 50 GB |
| Tổng ngân sách dữ liệu (`storage_budget_gb`) | **30 GB** | Bao gồm `processed/` + `raw_staging/` |

**Quy trình cho mỗi lô**:
1. Kiểm tra dung lượng trống ≥ `min_free_gb` (50 GB) và tổng dung lượng `block3/data/` ≤ `storage_budget_gb` (30 GB). Nếu không đạt thì dừng và hỏi người dùng.
2. Tải một lô nhỏ (qua HTTP Range request từ zip trên S3) vào `block3/data/raw_staging/`.
3. Xử lý: đọc DICOM, đổi HU chỉ khi metadata cho phép, giữ ID, spacing, orientation, thông tin rescale, giảm độ phân giải, lưu nén vào `block3/data/processed/`.
4. Ghi manifest của lô: ID, số lát, hash file đã lưu, metadata cần thiết.
5. Đọc lại một mẫu từ file đã lưu để xác nhận hợp lệ.
6. **Không cần xóa dữ liệu gốc của lô nếu tổng dung lượng vẫn nằm trong ngân sách 30 GB.** Nếu cần xóa để giải phóng ngân sách: chỉ xóa khi bước 1–5 đều đạt, trình bày định dạng lưu cho người dùng duyệt trước, chỉ xóa bên trong `raw_staging/`, và in đường dẫn tuyệt đối để người dùng xác nhận trước lệnh xóa đầu tiên.
7. Script phải resume được theo manifest nếu bị gián đoạn.

**Định dạng lưu (quyết định TRƯỚC khi xóa gốc vì không đảo ngược được):**
- Ưu tiên lưu HU dạng int16 nén ở độ phân giải đã giảm, để vẫn áp được cửa sổ khác cho thí nghiệm E1. Ví dụ tính nhanh: một lát 256x256 int16 khoảng 128 KiB trước nén, 10.000 lát khoảng 1.25 GB trước nén.
- Nếu không đủ chỗ, lưu sẵn 3 cửa sổ cố định dạng uint8 và **ghi rõ không thể thử cửa sổ khác về sau**.
- Dataset segmentation (ít ca): kiểm tra dung lượng trên trang tải trước. Mask phải resample bằng nearest-neighbor, cùng lưới với ảnh.

**Tái lập khi dữ liệu gốc đã bị xóa:** `prepare_data.py` phải xác định (deterministic) theo seed và file danh sách ID. `DATA_DOWNLOAD.md` hướng dẫn người kiểm tra chạy lại trên tập rất nhỏ (smoke test) hoặc tập đầy đủ nếu họ có dung lượng.

**Google Drive:** chỉ dùng để sao lưu code, docs, config, manifest, split, checkpoint, kết quả. Chép thủ công vào cuối mỗi phase. **Không** đặt thư mục làm việc hoặc thư mục dữ liệu trong thư mục đồng bộ Drive (gây xung đột file, chậm máy, tốn RAM). Không đưa dữ liệu gốc lên Drive để chia sẻ nếu điều khoản không cho phép.

**Dọn dẹp:** xóa file zip sau khi giải nén, chạy `pip cache purge`, đặt cache trọng số vào một thư mục có kiểm soát.

**Đánh giá ngoài (CQ500):** kiểm tra dung lượng trên trang tải. Nếu vượt ngân sách thì bỏ và ghi rõ trong tài liệu là không có đánh giá ngoài. Không dùng tập giữ lại cùng nguồn rồi gọi là đánh giá ngoài.

---

## 3. Hiện trạng và khoảng trống

| Hạng mục | Trạng thái | Xử lý |
|---|---|---|
| Đề bài | **Đã đọc đủ** | Đã đối chiếu ở mục 1 |
| Phần cứng | **Đã xác nhận** (CPU-only, RAM eo hẹp) | Mục 2 |
| Model, weights, benchmark | Chưa có | Làm từ đầu |
| Ngưỡng chấp nhận định lượng | Người dùng tự quyết | Đặt và khóa ở Gate 4 |
| Định nghĩa "tổn thương nhỏ" (đề yêu cầu báo riêng) | Đề không định nghĩa | Người dùng quyết. Đề xuất: theo thể tích tổn thương, ví dụ tứ phân vị thấp nhất trong tập train. Khóa trong config trước khi mở test |
| INTERFACE_CONTRACT.md | Chưa đọc được | Antigravity đọc trước khi viết findings.json. Không đọc được thì hỏi người dùng, không tự bịa schema |
| OWNERSHIP.md | Chưa đọc | Đọc để xác nhận phạm vi và câu hỏi location |
| Quyền truy cập dataset | Chưa xác nhận | Phụ lục A |
| Dung lượng ổ trống | Khoảng 10 GB (người dùng ước lượng) | Đo lại ở Phase 0, áp dụng mục 2b |

---

## 4. Dataset

Đề yêu cầu: tập con dùng được, định dạng nhãn, giấy phép và cách biểu diễn ảnh **phải được kiểm tra trước khi triển khai**. Quy mô dưới đây theo đề hoặc nguồn công bố, chưa xác nhận trên bản tải thực tế.

| Dataset | Nhãn (theo đề) | Vai trò trong Block 3 | Lưu ý |
|---|---|---|---|
| RSNA ICH | >25.000 exam, 874.035 ảnh 2D, nhãn mức ảnh: ICH + 5 subtype | Presence + subtype | **Không phải mask pixel.** Nhãn mức exam phải tự suy ra từ nhãn ảnh (exam dương nếu có ảnh dương), ghi rõ trong tài liệu. Rất lớn, chỉ dùng tập con |
| CQ500 | 491 exam, nhãn cấp exam | Đánh giá ngoài (presence) | Không có mask |
| PhysioNet CT-ICH | Tập nhỏ, nhãn subtype + vùng do bác sĩ khoanh | Segmentation, đánh giá | Cohort chấn thương, nhỏ. Kiểm tra bản phát hành |
| BHSD | 192 volume, mask pixel 5 subtype | Ứng viên chính cho subtype segmentation | Kiểm tra bản phát hành, giấy phép, **định nghĩa split**. Nghiên cứu tham khảo (Paper 1 trong đề) từng chia theo lát gây nguy cơ rò rỉ, nên nếu split chính thức theo lát hoặc không rõ, **tự chia lại theo patient** |
| M3D-Seg | Mask ở các tập con được hỗ trợ | **Tùy chọn, ưu tiên thấp** | Chỉ xét nếu xác nhận có ca CT sọ và mask xuất huyết. Dung lượng lớn với máy này |
| M3D-Cap | Ảnh 3D kèm text | Không dùng cho Block 3 | Thuộc nhánh báo cáo (Block 5) |
| INSTANCE 2022 | Mask ICH nhị phân | Segmentation ICH tổng | **Không có trong danh sách của đề.** Lấy từ Guide Block 3 của repo. Cần kiểm tra điều kiện tải |

Khoảng trống: chưa xác nhận dataset nào vừa có mask ICH vừa có nhãn 5 subtype ở mức voxel. Ghép theo nhiệm vụ: RSNA cho phân loại, PhysioNet/INSTANCE cho mask ICH tổng, BHSD cho mask subtype nếu truy cập được. Nếu không có BHSD, **không xuất `mask_subtype.nii.gz`**, `findings.json` ghi rõ "không hỗ trợ". Không tạo mask subtype từ nhãn cấp exam hoặc heatmap.

---

## 5. Kế hoạch thực thi (có gate)

Chỉ sang phase sau khi gate đạt.

### Phase 0 — Xác nhận đầu vào
- Đọc INTERFACE_CONTRACT.md và OWNERSHIP.md. Giải quyết câu hỏi location (mục 1).
- Đo thực tế: ổ trống, RAM trống sau khi đóng ứng dụng, số luồng CPU, phiên bản PyTorch bản CPU. Ghi `block3/configs/hardware.json`.
- Đặt `storage_budget_gb` và `min_free_gb` trong config theo mục 2b.
- Khóa schema findings.json.
- **Gate 0:** có schema, có hardware.json, biết dataset nào đã tải được.

### Phase 1 — Dữ liệu: tải, kiểm kê, chia tập
- Tải theo Phụ lục A **và theo quy trình lô ở mục 2b** (tải → xử lý → lưu gọn → xóa gốc). Hỏi người dùng trước khi tải dữ liệu cần tài khoản/điều khoản.
- Kiểm kê từng dataset gồm: nguồn, phiên bản, ngày tải, **giấy phép**, số ca/lát, spacing, **biểu diễn HU (có RescaleSlope/Intercept hay đã đổi sẵn, không giả định)**, **định danh bệnh nhân**, loại nhãn, split chính thức (nếu có), dung lượng.
- Bảng ánh xạ nhãn giữa các dataset (`label_map.json`). Ghi cách suy nhãn mức exam từ nhãn ảnh của RSNA.
- Chọn tập con có kiểm soát, ghi seed và tiêu chí.
- Chia theo patient/study TRƯỚC khi trích lát. Script kiểm tra không trùng patient.
- **Gate 1:** kiểm kê đầy đủ, split sạch, dung lượng phù hợp.

### Phase 2 — Tiền xử lý + presence/subtype (CPU)
- `preprocess.py`: đổi HU chỉ khi metadata cho phép; giữ orientation, spacing, thứ tự lát; các cửa sổ: não, **cửa sổ nhạy SDH**, xương.
- **Smoke test** để đo thời gian/epoch và RAM, rồi chốt kích thước tập con.
- **Thí nghiệm có kiểm soát** (ghi trong `docs/EXPERIMENTS.md`, cùng split, cùng ngân sách, cùng seed):
  - E1 — cửa sổ: chỉ cửa sổ não vs não + SDH vs cả 3 cửa sổ.
  - E2 — kiến trúc: ít nhất 2 backbone nhỏ (ví dụ một CNN và một biến thể khác). 3D chỉ ghi nhận khả thi hay không trên máy này, không ép chạy.
  - Chọn trên validation, không chọn trên test.
- Đầu ra: vector p cho 5 subtype + ICH. Aggregation lát → exam (thử max và top-k), báo riêng mức lát và mức exam.
- Nếu thời gian cho phép, chạy ≥3 seed cho cấu hình được chọn để đo độ lặp lại.
- **Gate 2:** baseline và kết quả E1/E2 có số liệu validation.

### Phase 3 — Segmentation (CPU)
- 2D U-Net nhỏ, độ phân giải giảm, dữ liệu PhysioNet/INSTANCE cho mask ICH tổng. Subtype segmentation chỉ khi có BHSD.
- Ghép lát thành volume 3D, giữ shape/affine/spacing đúng input.
- **Phân tích khả thi nnU-Net 3D** (đề yêu cầu đánh giá theo ngân sách tính toán): ước lượng RAM và thời gian trên máy này, đo thử nếu rẻ, ghi vào `docs/EXPERIMENTS.md`. Chỉ cân nhắc nnU-Net cấu hình 2D nếu đo thử cho thấy khả thi.
- **Gate 3:** Dice validation có số liệu, mask khớp geometry.

### Phase 4 — Calibration và khóa cấu hình
- Brier/ECE, reliability plot. Chọn threshold trên validation.
- Người dùng đặt ngưỡng chấp nhận và định nghĩa "tổn thương nhỏ", khóa trong config có hash.
- **Gate 4:** config đông cứng. Chưa mở test trước gate này.

### Phase 5 — Xuất output
- `findings.json`: presence 3 trạng thái, score và threshold từng subtype, model_version, warnings/errors, location theo kết luận ở Phase 0.
- `mask_ich.nii.gz`; `mask_subtype.nii.gz` chỉ khi thật sự có; heatmap tùy chọn, gắn nhãn saliency.
- Thiếu input thì trả partial/failed kèm mã lỗi, không tự tạo giá trị thay thế.
- Validator tự động kiểm tra schema, shape, affine.
- **Gate 5:** chạy end-to-end ít nhất 1 ca, output hợp lệ.

### Phase 6 — Benchmark (mở test một lần), theo mục 9.1 của đề
- **Detection:** sensitivity, specificity, AUROC, AUPRC, mức patient/exam (tách riêng mức lát).
- **Subtype:** sensitivity và specificity từng subtype, macro-F1, confusion matrix.
- **Segmentation:** Dice, HD95, lesion-level sensitivity, kết quả riêng cho tổn thương nhỏ.
- **Reliability:** độ lặp lại giữa các lần chạy (số seed thực tế, kiểm tra suy luận lặp lại cho cùng kết quả), tỉ lệ "uncertain" và kết quả mâu thuẫn.
- Thêm: calibration, latency trên CPU.
- Báo riêng từng subtype, chú ý SDH, EDH, SAH và tổn thương nhỏ. Đánh giá ngoài (CQ500) nếu tương thích.
- MAE/RMSE thể tích thuộc Block 4, không báo ở đây.
- Ghi: cohort, exclusions, prevalence, split, seed, version, threshold, phần cứng, khoảng tin cậy.
- Không so trực tiếp với số trong các nghiên cứu tham khảo của đề (khác dữ liệu, khác split, một số có nguy cơ rò rỉ).
- **Gate 6:** bảng đầy đủ, ô không đo được phải ghi lý do.

### Phase 7 — Tài liệu và kiểm tra chạy thử
- Viết toàn bộ tài liệu ở mục 6.
- **Dry-run của người kiểm tra:** môi trường sạch (venv mới), làm đúng theo README/RUN_GUIDE từ đầu đến cuối, sửa mọi chỗ thiếu hoặc sai.
- **Gate 7:** chạy được từ môi trường sạch theo tài liệu, kết quả khớp `docs/RESULTS.md` trong sai số đã ghi.

Diffusion correction và ROI prefilter: không làm lần này.

---

## 6. Tài liệu bắt buộc (trọng tâm)

| File | Nội dung |
|---|---|
| `README.md` | Tổng quan 1 trang, yêu cầu máy, Quickstart 5 lệnh, cấu trúc thư mục |
| `docs/SETUP.md` | Phiên bản Python, tạo môi trường, cài thư viện (pin phiên bản), kiểm tra cài đặt thành công |
| `docs/DATA_DOWNLOAD.md` | Từng dataset: link, điều khoản, lệnh tải, dung lượng, cấu trúc thư mục kỳ vọng, cách kiểm tra tải đủ; quy trình tải-xử lý-xóa theo lô và cách chạy lại để tái lập (vì dữ liệu gốc bị xóa) |
| `docs/RUN_GUIDE.md` | Lệnh chạy từng bước: kiểm kê, chia tập, huấn luyện, đánh giá, suy luận 1 ca. Mỗi lệnh ghi đầu vào, đầu ra, thời gian dự kiến trên CPU |
| `docs/RESULTS.md` | Bảng kết quả benchmark, kèm cấu hình tái lập (seed, split, version, phần cứng) |
| `docs/EXPERIMENTS.md` | Thí nghiệm có kiểm soát (E1 cửa sổ, E2 kiến trúc), phân tích khả thi nnU-Net 3D, đo thời gian và RAM |
| `docs/TROUBLESHOOTING.md` | Lỗi thường gặp (hết RAM khi máy đã dùng ~92%, thiếu dữ liệu, sai phiên bản, máy ngủ giữa chừng và cách resume) |
| `01_EXPLANATION.md` | Giải thích cho người đọc: xem mục 7 |

Yêu cầu chất lượng tài liệu:
- Mọi lệnh phải chạy được nguyên văn khi sao chép.
- Có **chế độ chạy nhanh (smoke test)** trên rất ít ca để người kiểm tra thấy pipeline chạy trong vài phút.
- Đóng gói **checkpoint đã huấn luyện** (nếu dung lượng nhỏ) để người kiểm tra chạy suy luận mà không phải huấn luyện lại. Ghi hash của checkpoint.
- Không đưa dữ liệu gốc vào repo nếu điều khoản không cho phép. Chỉ đưa hướng dẫn tải và danh sách ID ca đã dùng (file split) để người kiểm tra tái lập đúng tập.
- Ghi rõ các giới hạn và điều chưa làm.

---

## 7. File giải thích (01_EXPLANATION.md)

1. Block 3 làm gì, không làm gì.
2. Dataset nào, tập con nào, vì sao, hạn chế, và vì sao dữ liệu gốc không được giữ lại.
3. Vì sao chọn mô hình nhỏ và 2D (giới hạn CPU, 16 GB RAM).
4. Giải thích các lựa chọn thiết kế: aggregation, threshold, cách xử lý "không chắc".
5. Kết quả thật, ghi chú không so trực tiếp với mốc trong tài liệu.
6. Những gì chưa làm được và lý do.
7. Cách tái lập (trỏ tới RUN_GUIDE).

---

## 8. Cấu trúc thư mục kết quả (lưu trong group_project)

```
group_project/
  00_PLAN_BLOCK3.md
  01_EXPLANATION.md
  README.md
  requirements.txt
  docs/
    SETUP.md  DATA_DOWNLOAD.md  RUN_GUIDE.md  RESULTS.md  EXPERIMENTS.md  TROUBLESHOOTING.md
  block3/
    configs/            # hardware.json, config có version, seed, threshold
    data/
      inventory/        # bảng kiểm kê
      label_map.json
      splits/           # danh sách ID theo patient (không chứa dữ liệu ảnh)
      raw_staging/      # vùng đệm tạm cho một lô, bị xóa sau khi xử lý (không đưa vào repo)
      processed/        # dữ liệu đã xử lý gọn + manifest lô (không đưa vào repo)
    src/
      prepare_data.py  preprocess.py  train_classifier.py  train_segmentation.py
      aggregate.py  calibrate.py  export_findings.py  validate_output.py
      smoke_test.py
    checkpoints/        # kèm hash, nếu dung lượng nhỏ
    results/{validation,test,latency}/
    tests/
```

---

## 9. Tiêu chí hoàn thành

- [ ] Chạy độc lập, không cần đầu ra Block 1/2.
- [ ] findings.json khớp contract, có validator. Câu hỏi location đã được giải quyết.
- [ ] Split theo patient, có script kiểm tra không trùng.
- [ ] Kiểm kê có đủ giấy phép, biểu diễn HU, định danh bệnh nhân.
- [ ] Có E1 (cửa sổ) và E2 (kiến trúc) với kết quả validation.
- [ ] Config khóa trước khi mở test, gồm ngưỡng và định nghĩa tổn thương nhỏ.
- [ ] Metric đúng mục 9.1 của đề (gồm AUPRC, HD95, lesion-level sensitivity, confusion matrix, độ lặp lại), phân tầng theo subtype.
- [ ] Mask đúng shape/affine/spacing.
- [ ] Latency đo trên máy này, ghi cấu hình.
- [ ] Có phân tích khả thi nnU-Net 3D.
- [ ] Không số liệu nguồn ngoài được báo như kết quả của dự án.
- [ ] Dry-run từ môi trường sạch thành công (Gate 7).
- [ ] Đủ tài liệu ở mục 6 và 01_EXPLANATION.md.

---

## 10. Rủi ro

| Rủi ro | Mức | Xử lý |
|---|---|---|
| **RAM chỉ còn khoảng 1 GB trống khi máy đang dùng bình thường** | Cao | Đóng ứng dụng nền, đặt trần RAM, batch nhỏ, đọc theo ca |
| Không có GPU, train chậm | Cao | Mô hình nhỏ, tập con, giảm độ phân giải, smoke test để chọn quy mô |
| Máy ngủ, treo hoặc hết pin giữa lúc train | Trung bình | Checkpoint định kỳ, resume được, cắm sạc |
| Ổ cứng không đủ (~10 GB) | Cao | Quy trình lô mục 2b, `min_free_gb`, chỉ tải tập con |
| Xóa nhầm dữ liệu hoặc xóa trước khi xử lý xong | Cao | Chỉ xóa trong `raw_staging/` sau khi bước 1–5 đạt, in đường dẫn trước khi xóa lần đầu |
| Xóa gốc rồi mới thấy cần cửa sổ CT khác | Trung bình | Quyết định định dạng lưu trước khi xóa (ưu tiên HU int16 nén) |
| Leakage (lát cùng ca, hoặc split BHSD theo lát) | Cao | Split theo patient trước khi trích lát, kiểm tra bằng script |
| Không truy cập được BHSD/PhysioNet | Trung bình | Bỏ mask subtype, ghi rõ |
| HU không còn nguyên trong dữ liệu phát hành | Trung bình | Kiểm tra metadata, không giả định, ghi vào kiểm kê |
| Chọn threshold trên test | Cao | Khóa ở Gate 4 |
| Tài liệu thiếu bước | Cao | Dry-run môi trường sạch (Gate 7) |
| Kết quả thấp hơn các nghiên cứu tham khảo | Trung bình | Báo trung thực, nêu giới hạn phần cứng |
| Không rõ block nào tính location | Trung bình | Đọc contract; nếu vẫn mơ hồ thì hỏi người dùng |

---

## 11. Quy tắc bắt buộc cho Antigravity

1. Đọc repo, **toàn bộ 10 trang đề bài (PDF)**, INTERFACE_CONTRACT.md, OWNERSHIP.md trước. Không đọc được file nào thì báo người dùng, không đoán nội dung.
2. Trình bày kế hoạch thực thi chi tiết và **chờ người dùng duyệt** trước khi viết code hoặc tải dữ liệu.
3. Không bịa số liệu, không điền kết quả khi chưa chạy thật.
4. Không chọn threshold hay chỉnh mô hình dựa trên test set.
5. Không tạo mask từ heatmap hoặc nhãn cấp exam. Không giả định HU nguyên vẹn.
6. Hỏi người dùng khi cần tài khoản, điều khoản hoặc token. Không tự đăng ký, không yêu cầu dán token vào chat.
7. Mọi lệnh trong tài liệu phải được tự chạy thử trước khi ghi vào.
8. Trước mỗi lệnh train dài, kiểm tra RAM trống và nhắc người dùng đóng ứng dụng nền.
9. Lưu mọi kết quả vào thư mục `group_project` (nằm ngoài thư mục đồng bộ Google Drive).
10. Không xóa dữ liệu gốc của một lô trước khi lô đó đã được xử lý, ghi manifest và đọc lại kiểm tra thành công. Chỉ xóa bên trong `raw_staging/`, và in rõ đường dẫn tuyệt đối trước khi chạy lệnh xóa đầu tiên.
11. Quyết định định dạng lưu dữ liệu đã xử lý PHẢI được trình bày cho người dùng duyệt trước khi xóa bất kỳ dữ liệu gốc nào.

---

# PHỤ LỤC A — HƯỚNG DẪN LẤY DỮ LIỆU

Ghi chú về độ tin cậy: việc RSNA nằm trên Kaggle và trên AWS Open Data (không cần tài khoản AWS) đã được xác minh qua tìm kiếm. Các bước giao diện Kaggle/PhysioNet chưa được kiểm tra trực tiếp. Nếu giao diện khác, làm theo hướng dẫn trên trang. Cấu trúc thư mục trong S3 chưa được xem, Antigravity phải liệt kê trước khi tải.

## A1. RSNA ICH — AWS S3 qua HTTP Range Request (đã xác minh thực tế ở Phase 0–1)
1. Bucket `s3://intracranial-hemorrhage/` (vùng `us-west-2`) **không chứa các thư mục/file rời** mà chỉ chứa **1 file zip duy nhất**: `rsna-ihd-dataset.zip` (194,671,162,157 bytes ≈ 181.30 GiB). Do đó **không dùng được** `aws s3 cp --include/--exclude` để tải tập con.
2. Phương án chính thức: dùng HTTP Range request (`block3/src/remote_zip.py` + `block3/src/list_rsna_zip.py`) đọc Central Directory ở cuối file zip (~124.7 MB) để lấy danh mục toàn bộ 874,037 entries (`rsna_zip_listing.csv`), sau đó tải chính xác từng thành phần cần thiết (file nhãn `stage_2_train.csv` và các file DICOM thuộc tập con đã chọn) theo `header_offset` và `compress_size` mà không cần tải cả file zip 194.67 GB.
3. Ghi lại danh sách ID đã tải vào file split và manifest.
4. Nếu chia sẻ hoặc phân phối lại dữ liệu, phải ghi trích dẫn: Flanders AF, et al. The RSNA Brain CT Hemorrhage Dataset. Radiology: Artificial Intelligence 2020;2:3 (DOI 10.1148/ryai.2020190211).
5. Kiểm tra dung lượng đã dùng trước khi tải tiếp (nằm trong `storage_budget_gb = 30`).

## A2. RSNA ICH — Kaggle (phương án thay thế)
1. Tạo tài khoản kaggle.com, xác minh email.
2. Mở trang dữ liệu cuộc thi `rsna-intracranial-hemorrhage-detection`, tham gia và chấp nhận điều khoản.
3. Tạo API token trong Settings > API. **Token là thông tin cá nhân, không dán vào chat hay đưa vào repo.** Lưu theo hướng dẫn trên trang.
4. `pip install kaggle`. Toàn bộ dữ liệu lớn (~156 GB theo nguồn bên thứ ba). **Với ngân sách ~10 GB, không dùng phương án này cho RSNA.**

## A3. CQ500 (Kaggle)
1. Dùng tài khoản Kaggle ở trên.
2. Dataset: `crawford/qureai-headct` (link trong README của repo). Xem dung lượng và điều khoản trên trang.
3. `kaggle datasets download -d crawford/qureai-headct`.
4. Chỉ dùng cho đánh giá ngoài (presence). Nếu dung lượng vượt ngân sách (mục 2b) thì bỏ và ghi rõ là không có đánh giá ngoài.

## A4. PhysioNet CT-ICH v1.3.1
1. Tạo tài khoản PhysioNet.
2. Đọc điều khoản trên trang dataset (một số dataset yêu cầu đồng ý điều khoản hoặc cấp quyền) và làm đúng.
3. Tải theo hướng dẫn trên trang (75 volume NIfTI theo nguồn đã đọc).

## A5. INSTANCE 2022 và BHSD
1. Tìm trang chính thức của từng dataset, đọc điều kiện tải và giấy phép.
2. Xác nhận phiên bản, số ca có nhãn, định dạng nhãn.
3. Nếu không truy cập được, ghi rõ trong `DATA_DOWNLOAD.md` và bỏ phần phụ thuộc (không xuất mask subtype).

## A5b. M3D-Seg / M3D-Cap
Đề liệt kê hai tập này là nguồn tiềm năng. M3D-Cap (ảnh kèm text) thuộc nhánh báo cáo, không dùng cho Block 3. M3D-Seg chỉ xét khi xác nhận có ca CT sọ kèm mask xuất huyết, và dung lượng phù hợp ổ cứng. Nếu không xác nhận được thì ghi rõ trong `DATA_DOWNLOAD.md` và bỏ qua.

## A6. Việc người dùng phải tự làm
- Tạo tài khoản (Kaggle, PhysioNet), chấp nhận điều khoản dataset.
- Tạo và giữ bí mật token.
- Cho Antigravity biết dataset nào đã tải xong và thư mục lưu.
