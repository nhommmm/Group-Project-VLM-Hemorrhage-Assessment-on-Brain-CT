# Block 3 — Deep Learning (presence, 5 subtype, segmentation)

> **Trạng thái hiện tại: Phase 0–2 (Khung mã nguồn, kiểm kê dataset, chia tập theo bệnh nhân `overlap=0`, tiền xử lý/windowing & smoke test tổng hợp). Chưa phát hành mô hình/weights chính thức.** Mọi benchmark cuối nằm trong [Report.md](Report.md) (giữ nguyên khuôn nhóm) và nhật ký thực nghiệm kỹ thuật ở [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

Đầu ra của Block 3 theo [../../docs/INTERFACE_CONTRACT.md](../../docs/INTERFACE_CONTRACT.md): `findings.json`, `mask_ich.nii.gz`, `mask_subtype.nii.gz` (chỉ khi dataset hỗ trợ). Thể tích mL (Block 4) và báo cáo VLM (Block 5) **không** thuộc Block 3.

- Đặc tả & benchmark protocol chuẩn của nhóm: [Guide.md](Guide.md) | [Report.md](Report.md)
- Kế hoạch & giải thích thiết kế: [00_PLAN_BLOCK3.md](00_PLAN_BLOCK3.md) | [01_EXPLANATION.md](01_EXPLANATION.md)

## Quickstart cho Đồng đội (KHÔNG cần tải dữ liệu thật)

Chạy từ thư mục `blocks/block-03-deep-learning/`:

```bash
# 1. Chạy toàn bộ unit tests (dùng dữ liệu tổng hợp)
python -m pytest block3/tests -q

# 2. Chạy pipeline end-to-end tổng hợp (synthetic 3D HU CT -> preprocess -> train/infer -> restore 512x512 -> NIfTI + findings.json schema check)
python block3/src/smoke_test.py --synthetic

# 3. Kiểm tra phân chia tập BHSD theo patient_group_id (134 train / 28 val / 30 test, 0 overlap)
python block3/src/check_splits.py
```

- Hướng dẫn cài đặt môi trường Python/CPU: [docs/SETUP.md](docs/SETUP.md)
- Hướng dẫn dữ liệu (BHSD công khai & **tự đăng ký PhysioNet CT-ICH Restricted Access**): [docs/DATA_DOWNLOAD.md](docs/DATA_DOWNLOAD.md)

## Yêu cầu máy (đã đo, xem `block3/configs/hardware.json`)
Chỉ CPU, không CUDA (`torch` CPU-only). File phụ của Block 3 (extent/side từ mask) nằm ngoài `findings.json`, vì contract dùng chung không được đổi schema.
