# SETUP (Đã kiểm chứng thực tế trên Python 3.14.0 — Windows 11 CPU-only)

Máy phát triển: Lenovo ThinkBook 14 G8, Intel Core i5-13420H (8 nhân, 12 luồng), RAM 16 GB, ổ C: trống ~235 GB (`block3/configs/hardware.json`).
Python duy nhất trên máy: **Python 3.14.0 (64-bit)**.

## 1. Bảng tương thích thư viện trên Python 3.14 (`cp314-win_amd64`)

Tất cả các thư viện cần cho Block 3 đều đã có binary wheel chính thức cho Python 3.14 trên Windows AMD64 (đã kiểm chứng tải và `import` trực tiếp, không cần biên dịch từ C/C++):

| Thư viện | Phiên bản đã cài / kiểm chứng | Trạng thái trên Python 3.14 |
|---|---|---|
| `torch` (CPU) | `2.15.0+cpu` | Có sẵn binary wheel (`--index-url https://download.pytorch.org/whl/cpu`) |
| `torchvision` (CPU) | `0.29.2+cpu` | Có sẵn binary wheel |
| `numpy` | `2.5.4` | Có sẵn binary wheel |
| `scipy` | `1.18.1` | Có sẵn binary wheel |
| `scikit-learn` | `1.9.1` | Có sẵn binary wheel |
| `pydicom` | `3.0.2` | Pure Python wheel, đọc DICOM RSNA/CQ500 bình thường |
| `nibabel` | `5.5.0` | Pure Python wheel, đọc/ghi NIfTI `.nii.gz` bình thường |
| `Pillow` | `13.0.0` | Có sẵn binary wheel |
| `jsonschema` | `4.26.0` | Có sẵn wheel |
| `pytest` | `9.2.0` | Có sẵn wheel |
| `awscli` | `1.46.3` | Chạy qua `.venv\Scripts\python.exe -m awscli` |
| Tùy chọn mở rộng (`SimpleITK`, `pandas`, `pyarrow`, `matplotlib`, `pylibjpeg`, `tqdm`) | Đã kiểm tra bằng `pip download --only-binary=:all:` | Đều có sẵn binary wheel cho `cp314-win_amd64` nếu cần cài thêm |

## 2. Lệnh tạo môi trường và cài đặt (PowerShell)

Chạy từ thư mục `group_project/`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --no-cache-dir
.venv\Scripts\python.exe -m pip install nibabel pydicom scikit-learn jsonschema pytest awscli --no-cache-dir
```

## 3. Kiểm tra cài đặt thành công

```powershell
.venv\Scripts\python.exe block3\src\check_env.py
.venv\Scripts\python.exe -m pytest block3\tests -q
.venv\Scripts\python.exe -m awscli --version
```

Ghi chú: Trên Windows, không gọi `.venv\Scripts\aws.cmd` (do lỗi liên kết đuôi `.py`); luôn gọi `.venv\Scripts\python.exe -m awscli`.
