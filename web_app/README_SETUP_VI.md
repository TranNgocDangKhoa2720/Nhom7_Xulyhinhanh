# INDUSTRIAL SURFACE DEFECT INSPECTION
## HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY ỨNG DỤNG

### 1. Yêu cầu hệ thống

Trước khi chạy ứng dụng, cần chuẩn bị:

**Phần cứng:**
- Máy tính chạy Windows 10/11 (64-bit).
- RAM khuyến nghị từ 8GB.
- Có thể sử dụng CPU hoặc GPU NVIDIA để chạy mô hình.

**Phần mềm:**
- Python 3.10 hoặc 3.11.
- Visual Studio Code.
- Google Chrome hoặc Microsoft Edge.
- Kết nối Internet để cài đặt thư viện.

**Các thư viện cần thiết:**
- Streamlit: Xây dựng giao diện website.
- PyTorch, Torchvision: Chạy mô hình U-Net.
- Ultralytics: Chạy mô hình YOLOv8.
- OpenCV: Xử lý ảnh.
- NumPy, Pillow và các thư viện hỗ trợ khác.

Các thư viện được khai báo trong file `requirements.txt` và sẽ được cài đặt ở bước tiếp theo.

**File mô hình bắt buộc:**
- `yolo_best.pt`: Trọng số mô hình YOLOv8.
- `unet_best.pth`: Trọng số mô hình U-Net.

Hai file phải được đặt trong thư mục `web_app/models/`.

### 2. Cấu trúc thư mục

```text
Topic5_Member5/
├── .venv/
├── baseline_otsu/
├── data/
├── outputs/
├── references/
└── web_app/
    ├── models/
    │   ├── yolo_best.pt
    │   └── unet_best.pth
    ├── modules/
    │   ├── __init__.py
    │   ├── otsu_module.py
    │   ├── unet_module.py
    │   └── yolo_module.py
    ├── app.py
    ├── requirements.txt
    ├── README.txt
    └── README_SETUP_V1.md
```

### 3. Cài đặt môi trường

Mở thư mục dự án bằng Visual Studio Code, sau đó mở Terminal tại thư mục gốc `Topic5_Member5`.

**Bước 1: Tạo môi trường ảo**

Nếu chưa có môi trường ảo, chạy lệnh:

```powershell
python -m venv .venv
```

**Bước 2: Kích hoạt môi trường ảo**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Bước 3: Cài đặt thư viện**

```powershell
python -m pip install --upgrade pip
python -m pip install -r .\web_app\requirements.txt
```

### 4. Chạy ứng dụng

Tại Terminal, đảm bảo đang ở thư mục gốc dự án và môi trường `.venv` đã được kích hoạt.

Chạy lệnh:

```powershell
python -m streamlit run .\web_app\app.py
```

Sau khi chạy thành công, mở trình duyệt và truy cập:

http://localhost:8501

### 5. Chức năng ứng dụng

- **Otsu:** Phân đoạn ảnh bằng phương pháp ngưỡng tự động, hỗ trợ Gaussian Blur và điều chỉnh polarity.
- **YOLOv8:** Phát hiện khuyết tật, hiển thị bounding box, tên lớp và độ tin cậy.
- **U-Net:** Phân đoạn ảnh thành 4 lớp Background, In, Pa, Sc; hiển thị mask, overlay và thống kê diện tích từng lớp.

### 6. Lưu ý

- Giữ nguyên tên và vị trí các file mô hình trong `web_app/models/`.
- Không xóa các module Python trong thư mục `web_app/modules/`.
- Nếu gặp lỗi thiếu thư viện, kiểm tra lại môi trường ảo và cài đặt theo `requirements.txt`.
- Nếu gặp lỗi tải mô hình, kiểm tra checkpoint và phiên bản thư viện tương ứng.

Để dừng ứng dụng, nhấn `Ctrl + C` tại cửa sổ Terminal.