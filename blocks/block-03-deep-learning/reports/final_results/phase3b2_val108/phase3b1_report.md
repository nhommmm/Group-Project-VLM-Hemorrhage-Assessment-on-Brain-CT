# Phase 3B-1 — Đánh giá 3D thật: Tắt/bật EDH Voting, lọc cụm vật lý & 3D Softmax Ensemble (108 ca)

- **Khóa căn chỉnh không gian Zero-Silent-Mismatch:** `108/108` ca đạt chuẩn LAS, khớp `(6, Z, Y, X)`, tổng xác suất = 1.0 (`max_err = 0.000000`), 0 NaN/Inf.
- **Độ chính xác đo đạc:** 100% tính trên **3D mask thật** qua `evaluate_block3.evaluate_cohort` (0 ước lượng cận trên). Toàn bộ ngưỡng đồng bộ tối ưu bằng **Stratified Group 5-Fold OOF CV (`patient_id`)** trong **không gian logit**.

## 1. Bảng A/B 3D thô (chưa cổng OOF) — Tác động trực tiếp của EDH Voting, `min_cc_mm3` & Ensemble `w`

| Biến thể | Whole-ICH Dice | MAE (mL) | **EDH Global Dice** | IPH / IVH / SAH / SDH Dice | NB80 Seg Spec | NB80 FP Mean (mL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TrackA_P5_voteoff_cc0__nb_quantile | 0.6189 | 3.71 | **0.2791** | 0.850 / 0.732 / 0.409 / 0.359 | 63.75% | 0.0909 |
| TrackA_P5_voteoff_cc0__max_sens_spec | 0.6189 | 3.71 | **0.2791** | 0.850 / 0.732 / 0.409 / 0.359 | 63.75% | 0.0909 |
| TrackA_P5_voteoff_cc50__nb_quantile | 0.6120 | 3.72 | **0.2795** | 0.850 / 0.732 / 0.406 / 0.359 | 81.25% | 0.0842 |
| TrackA_P5_voteoff_cc50__max_sens_spec | 0.6120 | 3.72 | **0.2795** | 0.850 / 0.732 / 0.406 / 0.359 | 81.25% | 0.0842 |
| TrackA_P5_voteoff_cc100__nb_quantile | 0.6038 | 3.76 | **0.2800** | 0.850 / 0.732 / 0.402 / 0.360 | 90.00% | 0.0765 |
| TrackA_P5_voteoff_cc100__max_sens_spec | 0.6038 | 3.76 | **0.2800** | 0.850 / 0.732 / 0.402 / 0.360 | 90.00% | 0.0765 |

## 2. Bảng sau Cổng Đồng Bộ OOF Logit-Space — Chấm đủ 9/9 cổng Go/No-Go Phase 3 trên 3D mask thật

| Biến thể | Whole-ICH Dice (Thật) | EDH Global Dice | Case Any Sens (Mất/28) | NB80 Cls / Seg Spec | Any / 5-Sub AUROC | Case / Slice Agree | Case Kappa | Lat (s) | Phase-3 Go/No-Go (9/9) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| TrackA_P5_voteoff_cc0__nb_quantile | **0.6189** | 0.2791 | 96.43% (1/28) | 93.75% / 93.75% | 0.9750 / 0.9530 | 100.0% / 100.0% | 1.0000 | 9.84 | **PASS (9/9)** |
| TrackA_P5_voteoff_cc0__max_sens_spec | **0.6156** | 0.2792 | 92.86% (2/28) | 96.25% / 96.25% | 0.9750 / 0.9530 | 100.0% / 100.0% | 1.0000 | 9.84 | **PASS (9/9)** |
| TrackA_P5_voteoff_cc50__nb_quantile | **0.6120** | 0.2795 | 96.43% (1/28) | 93.75% / 93.75% | 0.9750 / 0.9530 | 100.0% / 100.0% | 1.0000 | 9.84 | **PASS (9/9)** |
| TrackA_P5_voteoff_cc50__max_sens_spec | **0.6097** | 0.2795 | 92.86% (2/28) | 96.25% / 96.25% | 0.9750 / 0.9530 | 100.0% / 100.0% | 1.0000 | 9.84 | **PASS (9/9)** |
| TrackA_P5_voteoff_cc100__nb_quantile | **0.6038** | 0.2800 | 92.86% (2/28) | 95.00% / 95.00% | 0.9750 / 0.9530 | 100.0% / 100.0% | 1.0000 | 9.84 | **PASS (9/9)** |
| TrackA_P5_voteoff_cc100__max_sens_spec | **0.6016** | 0.2800 | 89.29% (3/28) | 95.00% / 95.00% | 0.9750 / 0.9530 | 100.0% / 100.0% | 1.0000 | 9.84 | FAIL (clinical_sensitivity_ok) |
