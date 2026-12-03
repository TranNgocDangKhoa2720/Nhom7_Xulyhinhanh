# HƯỚNG DẪN SỬ DỤNG PIPELINE TIỀN XỬ LÝ & QUẢN LÝ DỮ LIỆU (THÀNH VIÊN 1)

Thư mục này chứa mã nguồn và hướng dẫn thực thi nhiệm vụ của **Thành viên 1 (Data Owner & Preprocessing)** cho đề tài **Topic 5: Phát hiện và phân vùng lỗi bề mặt sản phẩm công nghiệp bằng AI**.

---

## 1. Danh mục Sản phẩm Bàn giao (Deliverables)

| STT | Sản phẩm bàn giao (theo `phancong.md`) | Vị trí file / thư mục trong dự án                                                                                                                                                              | Mô tả chi tiết                                                                                                                                                                                                                                                                                                                                                                                      |
| :-: | -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | **Dataset đã kiểm tra và chuẩn hóa**   | - `data/NEU_Seg/{train,valid}/`<br>- `data/NEU_DET_metadata/`                                                                                                                                  | - **NEU-Seg (4.166 mẫu):** Đã đồng bộ đủ 5 thư mục con (`images`, `labels`, `masks_binary`, `masks_multiclass`, `colored_masks`) cho cả `train` (3.550 mẫu) và `valid` (616 mẫu); đã dọn file dư thừa `Pa_236...(1).png`.<br>- **NEU-DET (1.798 mẫu hợp lệ / 1.800 mẫu nguồn):** Bộ `split_manifest.json`, `validation_report.json` và `data.yaml` chuẩn hóa theo chính sách `75/15/10`, `seed=42`. |
|  2  | **Demo Set 60 ảnh**                    | - `data/demo_set_60/`<br>- `data/demo_set_60/demo_manifest.json`                                                                                                                               | Bộ **60 ảnh thực tế** trích xuất phân tầng từ tập `valid` (20 ảnh `In`, 20 ảnh `Pa`, 20 ảnh `Sc`; chia đều `200x200` và `640x640`; 60 mã mẫu gốc khác nhau, không trùng lặp), kèm đầy đủ nhãn và mặt nạ.                                                                                                                                                                                            |
|  3  | **Data Card (Thẻ dữ liệu)**            | - `data/DATA_CARD.md`                                                                                                                                                                          | Hồ sơ chi tiết về cấu trúc, quy ước ánh xạ nhãn (`0..5` cho NEU-DET, `0..3` cho NEU-Seg), phân bố lớp, tỷ lệ pixel và chính sách chia tập.                                                                                                                                                                                                                                                          |
|  4  | **Báo cáo kiểm tra dữ liệu**           | - `data/DATA_AUDIT_REPORT.md`<br>- `data/data_audit_summary.json`                                                                                                                              | Báo cáo kết quả rà soát dữ liệu thiếu, trùng lặp, bất thường trên cả NEU-DET và NEU-Seg, kèm số liệu thống kê JSON.                                                                                                                                                                                                                                                                                 |
|  5  | **Script Preprocessing**               | - `data_preprocessing/audit_and_prepare_data.py`<br>- `baseline_otsu/convert_yolo_to_mask.py`<br>- `baseline_otsu/check_binary_masks.py`<br>- `references/gr7-main/gr7-main/yolov8-detection/` | Bộ mã nguồn kiểm tra dữ liệu, chuyển đổi nhãn VOC XML $\rightarrow$ YOLO, chuyển đổi YOLO Polygon $\rightarrow$ Binary/Multiclass/Colored Mask và trích xuất Demo Set 60 ảnh.                                                                                                                                                                                                                       |

---

## 2. Yêu cầu Môi trường & Thư viện

- **Python:** `>= 3.11`
- **Thư viện cần thiết:**
  - `numpy`
  - `opencv-python` (`cv2`)
  - `Pillow` (`PIL`)

Cài đặt nhanh (nếu chưa có):

```powershell
pip install numpy opencv-python Pillow
```

---

## 3. Cách Chạy Script Kiểm tra và Chuẩn hóa

Từ thư mục gốc của dự án (`Topic5_Member5`), chạy lệnh:

```powershell
python data_preprocessing/audit_and_prepare_data.py --project-root .
```

Script sẽ tự động thực hiện 3 bước:

1. **`[1/3]` Kiểm tra NEU-DET:** Quét toàn bộ 1.800 file XML trong `references/gr7-main/gr7-main/NEU-DET/NEU-DET`, đối chiếu và đồng bộ `validation_report.json`, `split_manifest.json`, `data.yaml` vào `data/NEU_DET_metadata/`.
2. **`[2/3]` Kiểm tra & Chuẩn hóa NEU-Seg:** Quét toàn bộ 4.166 ảnh và nhãn tại `data/NEU_Seg/{train,valid}`, kiểm tra mask nhị phân, sinh đầy đủ mặt nạ đa lớp `masks_multiclass` (`0..3` cho U-Net) và `colored_masks`.
3. **`[3/3]` Đóng gói Demo Set 60 ảnh:** Tuyển chọn tất định 60 ảnh đại diện vào `data/demo_set_60/` và xuất `demo_manifest.json` cùng `data/data_audit_summary.json`.
