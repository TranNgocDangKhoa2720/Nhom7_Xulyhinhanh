INDUSTRIAL DEFECT INSPECTION - MEMBER 5

1. Giải nén thư mục.
2. Chép model vào thư mục models:
   - web_app/models/unet_best.pth  -> models/unet_best.pth
   - web_app/models/yolo_best.pt   -> models/yolo_best.pt

3. Mở PowerShell tại thư mục này và cài thư viện:
   python -m pip install -r requirements.txt

   Lưu ý: Nếu máy đã cài PyTorch CPU phù hợp, có thể bỏ torch và torchvision
   khỏi requirements trước khi cài để tránh tải lại phiên bản khác.

4. Chạy ứng dụng:
   cd web_app
   streamlit run app.py

U-Net:
- Kiến trúc được dựng theo UNet.py bạn đã cung cấp.
- base_c mặc định đọc từ config checkpoint (checkpoint của bạn: 16).
- Kích thước ảnh đầu vào đọc từ config (checkpoint của bạn: 640x640).
- Các lớp: Background, In, Pa, Sc.
- Mask màu: Background đen, In đỏ, Pa xanh lá, Sc xanh dương.

YOLO:
- Module dùng ultralytics.YOLO để nạp yolo_best.pt.
- Nếu checkpoint YOLO không tương thích với phiên bản ultralytics cài đặt,
  hãy gửi lỗi đầy đủ để điều chỉnh môi trường.

Ghi chú:
- Không đưa file checkpoint vào ZIP vì dung lượng lớn; tự chép hai file model vào models/.
