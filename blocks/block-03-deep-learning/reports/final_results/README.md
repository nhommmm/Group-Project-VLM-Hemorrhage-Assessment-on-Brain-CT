# Kết Quả Chính Thức Block 3 Deep Learning (Bản Text Nhẹ Cho Báo Cáo & Tích Hợp Block 5 VLM)

> **Trạng thái:** `COMPLETED / CLOSED` | **Mô hình đóng băng:** `TrackA_P5_voteoff_cc0__nb_quantile` (`nnUNetTrainer_500epochs_NBCalib`, `nnUNetResEncUNetMPlans`, `3d_fullres`, `fold 0`, `-chk checkpoint_final.pth`, `use_tta = False`, `vote = off`, `min_cc_mm3 = 0.0`, `tau_logit = 3.3589`, `logit_eps = 1e-5`)  
> **Config hash:** `sha256:96c99372b2df5f2d0300ff25c8631179695ea6702dd8a6688ebe3440fd92011d` | **Commit đóng băng code:** `478a229` (`zero_retuning_verified = True`)

---

## 1. Bảng So Sánh Nhanh: Val Khóa Cứng (108 ca) vs Test Ẩn One-Shot (30 ca BHSD, 0 Re-Tuning)

| Chỉ số (3D Mask Thật, Post-Gate) | Phase 3B-2 Val + NB80 (`108` ca: `28` BHSD + `80` NB) | Phase 5 One-Shot Frozen Test (`30` ca BHSD, `0` NB) | Cổng Go/No-Go |
| :--- | :---: | :---: | :--- |
| **Whole-ICH 3D Dice (Mean / Median)** | **0.6189** / 0.5924 | **0.5795** / 0.6228 | `>= 0.5560` (**PASS**) |
| **NSD @ 2mm (Mean)** | 0.7116 | 0.6786 | Tham chiếu |
| **HD95 (Median)** | 8.44 mm | 9.84 mm | Tham chiếu |
| **Volume MAE (mL)** | **3.71 mL** | **13.76 mL** *(Median AE = 2.89 mL; xem ghi chú 1)* | Tham chiếu |
| **Case Any_ICH Sensitivity** | **96.43%** (`27/28`, mất 1 ca `raw=0`) | **93.33%** (`28/30`, mất 2 ca `raw=0`) | `>= 92.8%` (**PASS**) |
| **NB80 Cls / Seg Specificity** | **93.75% / 93.75%** (`75/80` sạch) | `N/A` (`not_applicable_bhsd_only_test`, `n_normal=0`) | `>= 90.0%` (Val **PASS**) |
| **Case / Slice Exact Agreement** | **100.0% / 100.0%** | **100.0% / 100.0%** | `>= 95.0%` (**PASS**) |
| **Case Macro Cohen's Kappa** | **1.0000** | **1.0000** | `>= 0.90` (**PASS**) |
| **Latency Mean / Max (s/ca)** | **9.84 s** | **10.30 s / 12.57 s** | `<= 60.0 s` (**PASS**) |
| **Schema `findings.schema.json v1.0`** | **108/108 PASS** (`0` lỗi) | **30/30 PASS** (`0` lỗi) | `100% PASS` (**PASS**) |
| **5-Subtype Global 3D Dice** | `IPH 0.850`, `IVH 0.732`, `SAH 0.409`, `SDH 0.359`, `EDH 0.279` | `IPH 0.806`, `IVH 0.625`, `SDH 0.420`, `SAH 0.362`, **`EDH 0.0016`** *(xem ghi chú 2)* | Tham chiếu |
| **Tổng kết Go/No-Go** | **PASS 9/9 cổng** (`0 P4 bias`) | **PASS 7/7 cổng khả dụng** (`0 re-tuning`) | **ĐẠT** |

### Ghi chú minh bạch cho báo cáo khoa học (Limitations trên 30 ca Test)
1. **Về `Volume MAE = 13.76 mL`:** Sai số trung vị thực tế rất thấp (**`Median AE = 2.89 mL`**, tương quan thể tích **`Pearson r = 0.8806`**). Trung bình MAE bị kéo cao bởi đúng **2 ca máu tụ khổng lồ** (`ID_05331dc6_ID_47213b7e2e`: GT `162.16 mL` vs Pred `22.99 mL`; `ID_30d19531_ID_cf607a5cd7`: GT `260.02 mL` vs Pred `173.37 mL`) chiếm **`54.7%`** tổng sai số; loại 2 ca cực lớn này thì MAE trên `28` ca còn lại là **`6.68 mL`**.
2. **Về `EDH Global 3D Dice = 0.0016` (`4` ca Test, `AUROC = 0.4423`):** Do mẫu `EDH` trong Tier-1 Train rất hiếm (`19/434 = 4.38%`) và dễ nhầm ranh giới xuất huyết ngoài trục `EDH ↔ SDH/SAH`. Mô hình vẫn phát hiện đúng xuất huyết ở **3/4 ca EDH** (`Whole Dice 0.365–0.515`) nhưng gán chủ yếu sang `SDH`/`SAH`, chỉ 1 ca (`ID_6a6976ae`, `3.19 mL`) bị `raw = 0`.
3. **Kiểm toán header BHSD:** Có `1` ca cảnh báo header lành tính (`ID_089596a9_ID_ea71b57820`, `gt_sform_code = 0`, `img_sform_code = 1`, `max_zoom_diff = 0.0`, `Whole Dice = 0.5373`), lưới voxel khớp chuẩn 1-1.

---

## 2. Danh Mục Từng File Trong Thư Mục Này

| Đường dẫn | Dành cho ai / Dùng để làm gì |
| :--- | :--- |
| **`phase3b2_val108/phase3b1_report.md`** | Đọc nhanh bảng A/B `cc0 / cc50 / cc100` và 9/9 cổng Go/No-Go Phase 3B-2 trên 108 ca Val. |
| **`phase3b2_val108/phase3b1_comparison_table.csv`** | Nạp thẳng vào Excel / biểu đồ so sánh 6 biến thể Phase 3B-2. |
| **`phase3b2_val108/phase3b1_summary.json`** | Dữ liệu JSON chi tiết đầy đủ (gồm `per_case_metrics`, `fold_thresholds`, `logit_threshold_sensitivity_sweep` dải `[-1.0, +1.5]`). |
| **`phase4_val108/phase4_val108_report.md`** | Báo cáo phân bố 4 cờ cảnh báo & 4 mức `triage_priority` trên 108 ca Val (`108/108 PASS` schema v1.0). |
| **`phase4_val108/phase4_val108_audit_summary.json`** | Tổng hợp JSON chi tiết các ca bắn cờ (`borderline=7`, `suppressed=24`, `micro_volume=4`) trên Val. |
| **`phase5_frozen_test/phase5_test_report.md`** | **Báo cáo chính thức One-Shot Frozen Test** (30 ca BHSD, PASS 7/7 cổng khả dụng) — trích trực tiếp vào slide/report. |
| **`phase5_frozen_test/phase5_test_summary.json`** | Số liệu JSON đầy đủ 30 ca Test (Post-Gate & Raw, `per_case_metrics`, `go_nogo_gates`, `spatial_alignment_audit`). |
| **`phase5_frozen_test/phase5_alerts_summary.json`** | Thống kê cảnh báo Phase 4 trên 30 ca Test (`STAT=27`, `URGENT_BORDERLINE=1 [ID_f335b6db]`, `CLEAR_NORMAL=2`, `micro_volume=2`). |
| **`phase5_frozen_test/findings_v1.jsonl`** | **Gói bàn giao Block 5 (Chuẩn hợp đồng):** 30 dòng JSON đạt `30/30 PASS` lược đồ `findings.schema.json v1.0`. |
| **`phase5_frozen_test/phase4_vlm_sidecar.jsonl`** | **Gói bàn giao Block 5 (Đầu vào chính cho VLM):** 30 dòng JSON giàu ngữ cảnh (`triage_priority`, 4 cờ cảnh báo, thể tích mL từng subtype, lát 0-based LAS, tóm tắt lâm sàng có cấu trúc). |

---

## 3. Vị Trí Các File Nặng Lưu Ngoài GitHub (Google Drive)

Để giữ kho Git gọn nhẹ (0 file nhị phân, giữ sạch `blocks/block-03-deep-learning/results/`), các tệp nặng được lưu tại Google Drive `/content/drive/MyDrive/Block3_Runs/`:
- **Trọng số mô hình đóng băng (~1.1 GB):** `/MyDrive/Block3_Runs/nnUNet_results/Dataset501_BHSD_Tier1/nnUNetTrainer_500epochs_NBCalib__nnUNetResEncUNetMPlans__3d_fullres/fold_0/checkpoint_final.pth`
- **Mảng dự đoán `.npz` & 30 file JSON tách lẻ Phase 5:** `/MyDrive/Block3_Runs/phase5_frozen_test_final/phase5_test_preds.npz` và `/MyDrive/Block3_Runs/phase5_frozen_test_final/findings_per_case/`
- **Mảng dự đoán `.npz` Phase 3B-2 Val:** `/MyDrive/Block3_Runs/phase3b2_pure_p5_500ep_nbcalib/phase3b1_best_val_nb80_preds.npz`
