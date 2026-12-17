# Phase 4 — Discrepancy & Uncertainty Alert + Block 5 VLM Handoff Audit (Val 108)

- **Variant đóng băng:** `TrackA_P5_voteoff_cc0__nb_quantile` | **`tau_logit`:** `3.3589` (logit-space; `sigmoid(tau)` tham chiếu = `0.966395`)
- **Chế độ cổng:** `frozen_single_tau` | **Khớp 1-1 single-tau vs OOF:** `108/108`
- **Xác thực `findings.schema.json v1.0`:** **`108/108 PASS`** (`0` lỗi) | **Toàn vẹn số học thể tích (`total == sum(subtypes)`):** `True`
- **Tập đánh giá:** `28 BHSD Val + 80 NB80 = 108 ca` (`test_csv_touched = False`)
- **Quy ước bàn giao Block 5 VLM:** `phase4_vlm_sidecar.jsonl` là nguồn đầu vào chính cho Block 5 VLM (chứa đủ `triage_priority`, `clinical_review_flags`, `discrepancy_alert`, `vlm_clinical_summary`, thể tích post-gate/raw & lát 0-based LAS); `findings_v1.jsonl` giữ chuẩn nghiêm ngặt `findings.schema.json v1.0` (`additionalProperties: false` ở root, nhúng cảnh báo trong `warnings[]`).
- **Lưu ý lâm sàng ca micro-volume tin cậy cao:** Ca thuộc nhóm `STAT_HIGH_CONFIDENCE` nhưng có `micro_volume_finding = True` (như `ID_9ba3be10_ID_1c4e9f3c40`, `0.1225 mL`) **vẫn phát cờ review** trong `warnings[]` (`PHASE4_DISCREPANCY_ALERT`) và `needs_clinician_review = true` trong `phase4_vlm_sidecar.jsonl`.

## 1. Phân bố Triage Priority & Cờ Cảnh Báo Lâm Sàng

| Triage Priority | Số ca |
| :--- | :---: |
| `STAT_HIGH_CONFIDENCE` | 29 |
| `URGENT_REVIEW_BORDERLINE` | 7 |
| `ROUTINE_REVIEW_SUPPRESSED` | 20 |
| `CLEAR_NORMAL` | 52 |

| Cờ Phase 4 (`clinical_review_flags`) | Tổng | BHSD Val (28) | NB80 (80) |
| :--- | :---: | :---: | :---: |
| `cls_seg_conflict` | **0** | 0 | 0 |
| `borderline_gate_confidence` | **7** | 1 | 6 |
| `gate_suppressed_raw_lesion` | **24** | 0 | 24 |
| `micro_volume_finding` | **4** | 2 | 2 |

## 2. Chi tiết `borderline_gate_confidence` (|logit - 3.3589| <= 1.5)

| Case ID | Cohort | Logit | Post-Gate | Vol (mL) | Subtypes | Triage |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `ID_df935041_ID_32b8592d2c` | BHSD_Val | 4.3696 | POS | 0.3291 | EDH, SDH | `URGENT_REVIEW_BORDERLINE` |
| `ID_3335e964_ID_80d6f042a3` | NB80 | 4.0257 | POS | 0.0825 | IVH | `URGENT_REVIEW_BORDERLINE` |
| `ID_738388c3_ID_9e761e10e5` | NB80 | 4.0785 | POS | 0.4348 | EDH, SDH, IVH | `URGENT_REVIEW_BORDERLINE` |
| `ID_80ef001a_ID_a66b94d1d6` | NB80 | 1.9335 | NEG | 0.0000 | SDH, IVH | `URGENT_REVIEW_BORDERLINE` |
| `ID_c852da6e_ID_6500537fb6` | NB80 | 2.7673 | NEG | 0.0000 | SDH | `URGENT_REVIEW_BORDERLINE` |
| `ID_ddc7c3d6_ID_5789fc3e3a` | NB80 | 3.1734 | NEG | 0.0000 | SDH, IVH | `URGENT_REVIEW_BORDERLINE` |
| `ID_fd6b75e4_ID_5fcef93296` | NB80 | 2.1769 | NEG | 0.0000 | SDH, IPH | `URGENT_REVIEW_BORDERLINE` |

## 3. Chi tiết `micro_volume_finding` (post-gate POS & total_vol_ml < 0.5 mL)

| Case ID | Cohort | Logit | Post-Gate | Vol (mL) | Subtypes | Triage |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `ID_9ba3be10_ID_1c4e9f3c40` | BHSD_Val | 9.2614 | POS | 0.1225 | SDH, IPH | `STAT_HIGH_CONFIDENCE` |
| `ID_df935041_ID_32b8592d2c` | BHSD_Val | 4.3696 | POS | 0.3291 | EDH, SDH | `URGENT_REVIEW_BORDERLINE` |
| `ID_3335e964_ID_80d6f042a3` | NB80 | 4.0257 | POS | 0.0825 | IVH | `URGENT_REVIEW_BORDERLINE` |
| `ID_738388c3_ID_9e761e10e5` | NB80 | 4.0785 | POS | 0.4348 | EDH, SDH, IVH | `URGENT_REVIEW_BORDERLINE` |

## 4. Chi tiết `gate_suppressed_raw_lesion` (raw_vox > 0 & post-gate NEG)

| Case ID | Cohort | Logit | Post-Gate | Vol (mL) | Subtypes | Triage |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `ID_1b3d5e46_ID_faaf75f364` | NB80 | -1.6348 | NEG | 0.0031 | IVH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_2375ba1c_ID_ae0af52003` | NB80 | 1.4456 | NEG | 0.5086 | EDH, SDH, SAH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_333ab3dc_ID_6fd10589a4` | NB80 | 1.5295 | NEG | 0.1016 | SDH, IVH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_3907bc05_ID_4e21724869` | NB80 | -0.8118 | NEG | 0.0027 | IPH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_3c48ba20_ID_2e9e749dff` | NB80 | -1.0409 | NEG | 0.0010 | SAH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_3f05329f_ID_c45041db7d` | NB80 | -1.4552 | NEG | 0.0083 | SAH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_4afb22c6_ID_b93144a66e` | NB80 | 0.6046 | NEG | 0.0642 | IPH, IVH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_639764a0_ID_5a1fe75e1d` | NB80 | -1.2041 | NEG | 0.0012 | SAH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_7696f054_ID_5f96a72bca` | NB80 | -0.2988 | NEG | 0.0167 | SAH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_80ef001a_ID_a66b94d1d6` | NB80 | 1.9335 | NEG | 0.1697 | SDH, IVH | `URGENT_REVIEW_BORDERLINE` |
| `ID_8a6fa59e_ID_8b4e08c15c` | NB80 | -0.3167 | NEG | 0.0246 | IPH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_96d951f6_ID_71a7754159` | NB80 | -0.1652 | NEG | 0.0353 | EDH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_a0ac77af_ID_4c8fe18ab6` | NB80 | 0.1742 | NEG | 0.0542 | SDH, IVH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_b2caaa5e_ID_7222e30312` | NB80 | 0.1965 | NEG | 0.0787 | SDH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_c0c1d40d_ID_4044ac4447` | NB80 | 0.0702 | NEG | 0.0262 | IPH, IVH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_c51fc3e0_ID_2c574a808a` | NB80 | 0.2677 | NEG | 0.0508 | IPH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_c852da6e_ID_6500537fb6` | NB80 | 2.7673 | NEG | 0.2345 | SDH | `URGENT_REVIEW_BORDERLINE` |
| `ID_cfc4cbb1_ID_c280cf7e83` | NB80 | 1.6473 | NEG | 0.1085 | SDH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_ddc7c3d6_ID_5789fc3e3a` | NB80 | 3.1734 | NEG | 0.2279 | SDH, IVH | `URGENT_REVIEW_BORDERLINE` |
| `ID_de67cb9b_ID_22d89c381a` | NB80 | -0.4202 | NEG | 0.0110 | SAH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_e638ea82_ID_c526711a4c` | NB80 | -1.3201 | NEG | 0.0051 | SDH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_eb6ba320_ID_6092bc9c89` | NB80 | -1.0532 | NEG | 0.0026 | IPH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_f3ed0ab9_ID_b0e1f277eb` | NB80 | 0.7613 | NEG | 0.0439 | SDH | `ROUTINE_REVIEW_SUPPRESSED` |
| `ID_fd6b75e4_ID_5fcef93296` | NB80 | 2.1769 | NEG | 0.1694 | SDH, IPH | `URGENT_REVIEW_BORDERLINE` |
