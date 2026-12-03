# BÁO CÁO KIỂM TRA VÀ CHUẨN HÓA DỮ LIỆU (DATA AUDIT REPORT)

**Đề tài:** Topic 5 — Phát hiện và phân vùng lỗi bề mặt sản phẩm công nghiệp bằng AI  
**Người thực hiện:** Thành viên 1 (Data Owner & Preprocessing)  
**Ngày thực hiện:** 2026-11-26  
**Dữ liệu đầu vào:** Toàn bộ dữ liệu thực tế trong kho dự án `Topic5_Member5` (`data/NEU_Seg`, `references/gr7-main/.../NEU-DET`, `references/neu-det-yolo-v2-main`).  
**File log số liệu gốc:** `data/data_audit_summary.json`

---

## 1. Tóm tắt kết quả kiểm tra (Executive Summary)

Quá trình rà soát tự động bằng script `data_preprocessing/audit_and_prepare_data.py`, `baseline_otsu/check_binary_masks.py` và pipeline `yolov8-detection` trên dữ liệu thực tế đã hoàn tất với các kết quả chính sau:

1. **Bộ dữ liệu NEU-DET (Nhánh Detection — 6 lớp):**
   * Đã kiểm tra toàn bộ **1.800 file chú thích Pascal VOC XML** thực tế trên đĩa (`1.440` file ở `train/annotations` và `360` file ở `validation/annotations`) cùng báo cáo `validation_report.json` và `split_manifest.json` của pipeline Feature 001.
   * **Phát hiện bất thường & xử lý:**
     * Không có file XML hỏng (`invalid_xml = 0`), không có nhãn lớp lạ (`unknown_class = 0`), không có bounding box sai tọa độ (`invalid_bbox = 0`), không có ảnh rỗng đối tượng (`empty_annotation = 0`).
     * Phát hiện **01 nhóm ảnh trùng nội dung SHA-256 nhưng nhãn lệch tọa độ** gồm 2 mẫu `train/patches_101` và `train/patches_105` (`sha256: 4d2de827...`). Cả 2 mẫu này đã được **cách ly (quarantine)** để tránh nhiễu nhãn và rò rỉ dữ liệu.
     * Ghi nhận **174 cảnh báo `filename_mismatch`** (thẻ `<filename>` bên trong XML lệch quy ước hậu tố với tên file ảnh nhưng trùng `stem`, không ảnh hưởng ghép cặp).
     * Tập dữ liệu sạch cuối cùng gồm **1.798 ảnh / 4.183 bounding boxes**, được chia phân tầng đa nhãn với `seed = 42` theo tỷ lệ `75% / 15% / 10%`: **Train = 1.348 ảnh (3.178 boxes)**, **Validation = 270 ảnh (604 boxes)**, **Test = 180 ảnh (401 boxes)**.

2. **Bộ dữ liệu NEU-Seg (Nhánh Segmentation — 3 lớp lỗi + nền):**
   * Đã kiểm tra toàn bộ **4.166 ảnh thực tế** (`3.550` ảnh `train` + `616` ảnh `valid`), **4.166 file nhãn polygon YOLO** (`9.901` đa giác lỗi) và **4.166 mặt nạ nhị phân `masks_binary`**.
   * **Phát hiện bất thường & xử lý:**
     * **Ghép cặp Ảnh – Nhãn – Binary Mask:** Đạt **100% khớp hoàn toàn** (`3.550/3.550` ở `train` và `616/616` ở `valid`). Không có ảnh hỏng (`corrupt = 0`), không có nhãn rỗng (`empty_labels = 0`), không có mặt nạ rỗng (`empty_masks = 0`), không có mặt nạ lệch kích thước ảnh (`size_mismatches = 0`).
     * **Phát hiện file thừa (Orphan/Duplicate File):** Trong thư mục `data/NEU_Seg/train/colored_masks` có **3.551 file** (dư 01 file bản sao `Pa_236_png.rf.8a188e31f686053396d1e5380475fe24(1).png` không có ảnh gốc tương ứng). Đã phát hiện và dọn sạch file dư này để số lượng file đồng bộ đúng `3.550`.
     * **Phát hiện thiếu mặt nạ đa lớp cho U-Net & thiếu `colored_masks` ở tập `valid`:** Trước khi chuẩn hóa, `data/NEU_Seg` chỉ mới có `masks_binary` (`{0, 255}` cho Otsu) mà chưa có thư mục mặt nạ đa lớp `0..3` cho U-Net, đồng thời tập `valid` chưa có `colored_masks`. Thành viên 1 đã chạy script chuẩn hóa sinh đủ **4.166 file `masks_multiclass` (`uint8` giá trị `0..3`)** cho cả `train` (`3.550`) và `valid` (`616`), cùng **616 file `colored_masks`** cho tập `valid`.
     * **Phát hiện đặc trưng đa độ phân giải & bản sao trong cùng một split của bản xuất Roboflow v2:** Tập `NEU_Seg` chứa hai nhóm kích thước ảnh là `640×640` (`3.148` ảnh) và `200×200` (`1.018` ảnh), được sinh từ **903 ảnh gốc duy nhất** (`633` ảnh gốc ở `train` và `270` ảnh gốc ở `valid`). Kiểm tra chéo giữa `train` và `valid` xác nhận **0% rò rỉ dữ liệu (0 ảnh trùng SHA-256 và 0 mã ảnh gốc trùng giữa `train` và `valid`)**.

3. **Quản lý Demo Set 60 ảnh (`data/demo_set_60`):**
   * Đã trích xuất và đóng gói **60 ảnh thực tế** từ tập `valid` (không trùng tập `train`), chia đều **20 ảnh `In` + 20 ảnh `Pa` + 20 ảnh `Sc`** (mỗi lớp gồm 10 ảnh `200×200` và 10 ảnh `640×640` từ 60 mã mẫu gốc khác nhau), kèm đầy đủ nhãn, binary mask, multiclass mask, colored mask và `demo_manifest.json`.

---

## 2. Chi tiết kết quả kiểm tra Bộ dữ liệu NEU-DET

### 2.1. Kiểm tra 1.800 file XML gốc trên đĩa
Kết quả quét trực tiếp 1.800 file XML tại `references/gr7-main/gr7-main/NEU-DET/NEU-DET/{train,validation}/annotations`:

| Tập nguồn | Số file XML | Kích thước khai báo | Tổng số Object | Số ảnh đa nhãn (Multi-label) | XML rỗng | Bbox lỗi tọa độ | Phân bố số Object theo lớp (`Cr / In / Pa / PS / RS / Sc`) |
|---|---:|---|---:|---:|---:|---:|---|
| `train` | 1.440 | `200×200` (100%) | 3.335 | 100 | 0 | 0 | `527 / 852 / 688 / 345 / 496 / 427` |
| `validation` | 360 | `200×200` (100%) | 854 | 23 | 0 | 0 | `162 / 159 / 193 / 87 / 132 / 121` |
| **Tổng cộng** | **1.800** | **`200×200` (100%)** | **4.189** | **123** | **0** | **0** | **`689 / 1.011 / 881 / 432 / 628 / 548`** |

> **Giải trình về lưu ý trong `PROJECT_REVIEW.md` cũ:** Báo cáo rà soát sơ bộ trước đây từng nghi ngờ tập `validation` có 361 file XML. Qua kiểm tra thực tế bằng script Python trên cây thư mục hiện tại, tập `validation/annotations` có **đúng 360 file `.xml`** (tổng hai tập là đúng `1.440 + 360 = 1.800` file `.xml`), hoàn toàn khớp 1-1 với 1.800 ảnh gốc.

### 2.2. Danh sách bất thường đã phát hiện và cách xử lý trên NEU-DET

| Mã bất thường (`code`) | Mức độ | Số lượng | Chi tiết phát hiện | Biện pháp xử lý của Thành viên 1 |
|---|---|---:|---|---|
| `duplicate_content` | **Error (Chặn)** | **2 mẫu** (1 nhóm) | Hai ảnh `train/images/patches/patches_101.jpg` và `train/images/patches/patches_105.jpg` có nội dung pixel giống hệt nhau (`sha256: 4d2de82731b86cdbc7a66f2a9bfb01074bb4cb65e47bccf06b66470d53857071`), nhưng file XML có tọa độ 3 bounding box lệch nhau vài pixel. | **Cách ly (Quarantine)** cả 2 mẫu khỏi tập huấn luyện/đánh giá theo chính sách `content_group_atomic` để tránh xung đột nhãn và rò rỉ dữ liệu. |
| `filename_mismatch` | **Warning** | **174 mẫu** | Thẻ `<filename>` bên trong file XML ghi tên khác quy ước hậu tố với tên file ảnh trên đĩa (ví dụ thiếu đuôi hoặc ghi tên gốc), nhưng tên file `.xml` và `.jpg` vẫn khớp hoàn toàn theo `stem`. | Giữ nguyên mẫu, ghép cặp theo `stem` trong cùng subset và chuẩn hóa sang định dạng nhãn `.txt` của YOLO. |
| `unsupported_file` | **Info** | **2 file** | Các file tiện ích ngoài luồng dữ liệu (như script `check_neudet.py`) nằm trong thư mục gốc dataset. | Bỏ qua khi quét mẫu, không đưa vào manifest huấn luyện. |

---

## 3. Chi tiết kết quả kiểm tra Bộ dữ liệu NEU-Seg (`data/NEU_Seg`)

### 3.1. Kiểm tra tính toàn vẹn cặp dữ liệu (Image – Label – Mask)

| Hạng mục kiểm tra | Tập `train` | Tập `valid` | Tổng cộng | Kết luận |
|---|---:|---:|---:|---|
| Số ảnh hợp lệ (`images/*.jpg`) | 3.550 | 616 | **4.166** | 100% đọc được, hệ màu RGB |
| Số nhãn YOLO polygon (`labels/*.txt`) | 3.550 | 616 | **4.166** | 100% khớp tên file 1-1 với ảnh |
| Số mask nhị phân (`masks_binary/*.png`) | 3.550 | 616 | **4.166** | 100% khớp kích thước ảnh, chỉ chứa `{0, 255}`, 0 mask rỗng |
| Số mask đa lớp (`masks_multiclass/*.png`) | 3.550 | 616 | **4.166** | Đã sinh chuẩn hóa `uint8` giá trị `{0, 1, 2, 3}` cho U-Net |
| Số mask màu (`colored_masks/*.png`) | 3.550 *(đã xóa 1 file dư)* | 616 *(đã sinh bổ sung)* | **4.166** | Đã đồng bộ 100% ở cả 2 tập |
| Lỗi tọa độ đa giác (`polygon_format_errors`) | 0 | 0 | **0** | 100% đa giác có $\ge 3$ đỉnh và tọa độ nằm trong `[0, 1]` |

### 3.2. Phân tích hiện tượng đa kích thước và ảnh trùng trong cùng một split của NEU-Seg
Qua quét mã băm SHA-256 và phân tích tên file Roboflow (`<Lớp>_<ID>_png.rf.<hash>.jpg`), Thành viên 1 ghi nhận các phát hiện kỹ thuật quan trọng sau cho nhóm mô hình (Thành viên 4 & Thành viên 5):

1. **Không có rò rỉ dữ liệu giữa `train` và `valid`:**
   * Tập `train` được tạo từ **633 ảnh lỗi gốc duy nhất** (`base_stem`).
   * Tập `valid` được tạo từ **270 ảnh lỗi gốc duy nhất** (`base_stem`).
   * Giao của hai tập bằng **0** (`0` mã ảnh gốc trùng nhau và `0` mã băm SHA-256 trùng nhau giữa `train` và `valid`). Điều này đảm bảo việc đánh giá U-Net và Otsu trên tập `valid` là hoàn toàn độc lập, không bị data leakage.
2. **Hai nhóm độ phân giải trong cùng bộ dữ liệu:**
   * Trong `train` (3.550 ảnh): có **2.840 ảnh `640×640`** (đã qua bước Resize + Augmentation của Roboflow) và **710 ảnh `200×200`** (kích thước gốc).
   * Trong `valid` (616 ảnh): có **308 ảnh `640×640`** và **308 ảnh `200×200`** (mỗi mẫu gốc có bản `200×200` và bản `640×640`).
   * **Khuyến nghị kỹ thuật cho TV4 (U-Net) & TV5 (Otsu):** DataLoader của U-Net cần resize đồng nhất cả ảnh và mask về kích thước đầu vào của mạng (ví dụ `640×640`, dùng nội suy `BILINEAR` cho ảnh và `NEAREST` cho mask để không làm biến dạng nhãn lớp `0..3`).
3. **Các cặp ảnh trùng SHA-256 nội bộ trong cùng một split (`within-split duplicates`):**
   * Do quá trình xuất/gộp các phiên bản trên Roboflow, trong nội bộ tập `train` có `164` cặp/nhóm trùng SHA-256 (165 file bản sao dư trong tổng 3.550 file) và trong nội bộ tập `valid` có `76` cặp trùng SHA-256 (76 file bản sao trong tổng 616 file). Các cặp này đều thuộc cùng một `base_stem` và nằm gói gọn trong cùng một split (không vắt ngang qua `train` và `valid`).
   * Theo nguyên tắc *"Không tự ý xóa/ghi đè dataset gốc đang được thành viên khác sử dụng"*, Thành viên 1 giữ nguyên 3.550 ảnh `train` và 616 ảnh `valid` để không làm lệch kết quả thực nghiệm Otsu/U-Net đã chạy, đồng thời cung cấp danh sách chi tiết trong `data/data_audit_summary.json` và tuyển chọn **Demo Set 60 ảnh hoàn toàn không chứa bất kỳ ảnh trùng nào**.

---

## 4. Hướng dẫn tái lập kết quả (Reproducibility Guide)

Mọi thành viên trong nhóm có thể chạy lại quy trình kiểm tra dữ liệu và tái tạo mặt nạ chuẩn hóa bằng các lệnh sau từ thư mục gốc dự án:

```powershell
# 1. Chạy toàn bộ quy trình kiểm tra NEU-DET, NEU-Seg, sinh masks_multiclass và tạo Demo Set 60 ảnh
python data_preprocessing/audit_and_prepare_data.py --project-root .

# 2. Kiểm tra độc lập mặt nạ nhị phân NEU-Seg (Baseline Otsu)
python baseline_otsu/check_binary_masks.py --dataset-root data/NEU_Seg
```
