# Phase 5 — Đánh Giá One-Shot Khóa Cứng Tập Test Ẩn (0 Re-Tuning)

- **Variant đóng băng:** `TrackA_P5_voteoff_cc0__nb_quantile` | **Config hash:** `sha256:96c99372b2df5f2d0300ff25c8631179695ea6702dd8a6688ebe3440fd92011d`
- **Chế độ tập Test:** `bhsd_only_test` (`n_diseased=30`, `n_normal=0`)
- **Mô hình:** `nnUNetTrainer_500epochs_NBCalib` / `nnUNetResEncUNetMPlans` / `3d_fullres` / `fold 0` / `-chk checkpoint_final.pth` (`use_tta=False`, `vote=off`, `min_cc_mm3=0.0`)
- **Cổng đồng bộ khóa cứng (0 re-tune):** `gate_space=logit`, `tau_logit = 3.3589` (`logit_eps = 1e-05`, `sigmoid(tau)` tham chiếu = `0.966395`)
- **Kiểm toán căn chỉnh không gian:** `30` ca LAS (`reoriented_to_las=0`), `pred_vs_img max_affine_diff = 0.000000` (`<= 1e-3`), `gt_affine_header_warnings = 1` ca (đã khớp 1-1 shape/LAS/zooms; dùng `img_affine` & `img_zooms` làm chuẩn vật lý thống nhất), `max_simplex_err = 0.000000` (`<= 1e-5`), `0` NaN/Inf, `zero_retuning_verified = True`
- **Schema `findings.schema.json v1.0`:** **`30/30 PASS`** (`0` lỗi)

## 1. Kết quả 3D Thật Trên Tập Test (Post-Gate vs Raw)

| Metric | Post-Gate (Chính thức) | Raw (Trước cổng) |
| :--- | :---: | :---: |
| **Whole-ICH 3D Dice (Mean)** | **0.5795** | 0.5795 |
| Whole-ICH 3D Dice (Median) | 0.6228 | 0.6228 |
| Volume MAE (mL) | 13.76 | 13.76 |
| NSD @ 2mm (Mean) | 0.6786 | 0.6786 |
| HD95 (mm, Median) | 9.84 | 9.84 |
| Case Any_ICH Sensitivity | 0.9333 | 0.9333 |
| NB Cls / Seg Specificity | N/A / N/A | N/A / N/A |
| Case / Slice Exact Agreement | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| Case Macro Cohen's Kappa | 1.0000 | 1.0000 |
| Latency Mean / Max (s) | 10.30 / 12.57 | - |

## 2. Per-Subtype Global 3D Dice & Present Median Dice (Post-Gate)

| Subtype | Present Cases | Global 3D Dice | Mean Present Dice | Median Present Dice | Continuous Case AUROC (`top20`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EDH** | 4 | 0.0016 | 0.0034 | 0.0000 | 0.4423 |
| **IPH** | 18 | 0.8061 | 0.6208 | 0.7456 | 0.9120 |
| **IVH** | 14 | 0.6248 | 0.6293 | 0.6899 | 0.9196 |
| **SAH** | 14 | 0.3624 | 0.3267 | 0.2817 | 0.9375 |
| **SDH** | 12 | 0.4204 | 0.3270 | 0.3260 | 0.8519 |

## 3. Cổng Go/No-Go Phase 5 (7/7 Cổng Khả Dụng PASS)

| Gate | Giá trị | Ngưỡng | Trạng thái |
| :--- | :---: | :---: | :---: |
| `whole_ich_dice_3d` | 0.5795 | >= 0.556 | `PASS` |
| `case_any_ich_sensitivity` | 0.9333 | >= 0.928 | `PASS` |
| `nb_cls_spec` | N/A | >= 0.9 | `not_applicable_bhsd_only_test` |
| `nb_seg_spec` | N/A | >= 0.9 | `not_applicable_bhsd_only_test` |
| `case_exact_agreement` | 1.0000 | >= 0.95 | `PASS` |
| `slice_exact_agreement` | 1.0000 | >= 0.95 | `PASS` |
| `case_macro_kappa` | 1.0000 | >= 0.9 | `PASS` |
| `latency` | 10.30s / 12.57s | <= 60.0s | `PASS` |
| `schema_v1` | 30/30 | 100% PASS | `PASS` |

## 4. Phân Bố Cảnh Báo Phase 4 & Bàn Giao Block 5 VLM (`phase4_vlm_sidecar.jsonl`)

| Triage Priority | Số ca |
| :--- | :---: |
| `STAT_HIGH_CONFIDENCE` | 27 |
| `URGENT_REVIEW_BORDERLINE` | 1 |
| `ROUTINE_REVIEW_SUPPRESSED` | 0 |
| `CLEAR_NORMAL` | 2 |

| Cờ Phase 4 (`clinical_review_flags`) | Tổng số ca |
| :--- | :---: |
| `cls_seg_conflict` | 0 |
| `borderline_gate_confidence` | 1 |
| `gate_suppressed_raw_lesion` | 0 |
| `micro_volume_finding` | 2 |
