# DATA CARD — DỮ LIỆU DÙNG CHUNG DỰ ÁN (TOPIC 5)

**Đề tài:** Phát hiện và phân vùng lỗi bề mặt sản phẩm công nghiệp bằng AI  
**Phụ trách:** Thành viên 1 — Data Owner & Preprocessing  
**Ngày cập nhật:** 2026-11-26  
**Trạng thái:** Đã kiểm tra, chuẩn hóa và đóng gói từ dữ liệu thực tế trong dự án (không sử dụng dữ liệu ảo).

---

## 1. Tổng quan & Nguyên tắc Quản lý Dữ liệu

Hệ thống AI của nhóm gồm **2 nhánh thị giác máy tính độc lập** sử dụng **2 bộ dữ liệu chuẩn riêng biệt** (không gộp chung thành một dataset, không suy diễn mask từ bounding box):

| Nhánh mô hình | Bộ dữ liệu chuẩn | Số lớp | Định dạng nhãn | Thành viên sử dụng |
|---|---|---:|---|---|
| **Nhánh Detection** (Phát hiện vùng lỗi) | **NEU-DET** (v2 YOLO Official Split) | **6 lớp lỗi** | Pascal VOC XML $\rightarrow$ YOLO Bounding Box (`class_id xc yc w h`) | **TV2** (YOLOv8s), **TV3** (YOLOv8n Baseline) |
| **Nhánh Segmentation** (Phân vùng điểm ảnh) | **NEU-Seg** (Roboflow v2 Export + Chuẩn hóa Mask) | **3 lớp lỗi + 1 lớp nền** | YOLO Polygon $\rightarrow$ Mask đa lớp `0..3` (U-Net) & Mask nhị phân `{0, 255}` (Otsu) | **TV4** (U-Net), **TV5** (Otsu Baseline & Web App) |
| **Tập Demo & Kiểm thử tích hợp** | **Demo Set 60 ảnh** (`data/demo_set_60`) | **3 lớp lỗi** (20 ảnh/lớp) | Đầy đủ Ảnh gốc + YOLO Label + Binary Mask + Multiclass Mask + Colored Mask | **TV5** (Web App Demo), **TV6** (Captioning/VQA & Báo cáo) |

---

## 2. Bộ dữ liệu 1: NEU-DET (Object Detection)

### 2.1. Thông tin chung
* **Nguồn gốc:** Northeastern University Surface Defect Database (NEU-DET).
* **Vị trí lưu trữ trong dự án:**
  * Nhãn gốc Pascal VOC XML (`1.800 file .xml`): `references/gr7-main/gr7-main/NEU-DET/NEU-DET/{train,validation}/annotations/`
  * Bộ metadata, báo cáo kiểm tra & manifest chia tập chính thức: `data/NEU_DET_metadata/` (`data.yaml`, `split_manifest.json`, `validation_report.json`) và `references/neu-det-yolo-v2-main/neu-det-yolo-v2-main/neu-det-yolo-v2/`
  * Pipeline chuẩn bị dữ liệu: `references/gr7-main/gr7-main/yolov8-detection/` (`detection prepare`)
* **Kích thước ảnh gốc:** `200 × 200` pixels (Grayscale lưu dưới dạng RGB 3 kênh `.jpg`).
* **Tổng số mẫu nguồn:** `1.800` ảnh và `1.800` file XML (`4.189` bounding boxes).
* **Số mẫu hợp lệ sau khi cách ly (quarantine) dữ liệu lỗi:** `1.798` ảnh (`4.183` bounding boxes) — đã cách ly 2 mẫu trùng nội dung ảnh nhưng xung đột tọa độ nhãn (`train/patches_101` và `train/patches_105`).

### 2.2. Quy ước ánh xạ lớp (Class Mapping — 6 lớp lỗi)

| Class ID (YOLO) | Tên lớp (`class_name`) | Mô tả tiếng Việt | Tổng số ảnh có chứa lớp (n=1.798) | Tổng số Bounding Boxes (n=4.183) |
|:---:|---|---|---:|---:|
| `0` | `crazing` | Nứt chân chim bề mặt | 300 | 689 |
| `1` | `inclusion` | Tạp chất bề mặt | 382 | 1.011 |
| `2` | `patches` | Đốm mảng bề mặt | 340 | 875 |
| `3` | `pitted_surface` | Rỗ bề mặt | 301 | 432 |
| `4` | `rolled-in_scale` | Vảy cán ép | 300 | 628 |
| `5` | `scratches` | Vết trầy xước | 300 | 548 |

*(Lưu ý: Một ảnh trong NEU-DET có thể chứa nhiều đối tượng thuộc 1 hoặc nhiều lớp lỗi khác nhau — tổng cộng có 123 ảnh đa nhãn trong nguồn).*

### 2.3. Chính sách chia tập (Train / Validation / Test)
* **Phương pháp chia:** Phân tầng đa nhãn tất định (*Deterministic Multi-label Iterative Stratification*) theo tập lớp xuất hiện trên từng ảnh, kết hợp chống rò rỉ nhóm ảnh trùng (*Duplicate-group atomic assignment*).
* **Tỷ lệ mục tiêu:** `75% Train / 15% Validation / 10% Test` với **`seed = 42`**.

| Tập dữ liệu (Split) | Số lượng ảnh | Tỷ lệ thực tế | Tổng số Bounding Box | Phân bố số ảnh theo lớp (`0:Cr / 1:In / 2:Pa / 3:PS / 4:RS / 5:Sc`) | Phân bố số Box theo lớp (`0:Cr / 1:In / 2:Pa / 3:PS / 4:RS / 5:Sc`) |
|---|---:|---:|---:|---|---|
| **Train** | **1.348** | 74,97% | 3.178 | `225 / 317 / 255 / 226 / 225 / 225` | `511 / 805 / 644 / 330 / 473 / 415` |
| **Validation** | **270** | 15,02% | 604 | `45 / 39 / 51 / 45 / 45 / 45` | `102 / 136 / 137 / 63 / 92 / 74` |
| **Test** | **180** | 10,01% | 401 | `30 / 26 / 34 / 30 / 30 / 30` | `76 / 70 / 94 / 39 / 63 / 59` |
| **Tổng hợp lệ** | **1.798** | **100,00%** | **4.183** | **Đạt 8/8 bất biến (`invariants`)** | **0 rò rỉ dữ liệu giữa các tập** |

---

## 3. Bộ dữ liệu 2: NEU-Seg (Semantic Segmentation)

### 3.1. Thông tin chung
* **Nguồn gốc:** NEU-Seg (bản xuất Roboflow v2 `school-4pxkq/neu-seg/dataset/2`, License: Public Domain) kết hợp chuẩn hóa mặt nạ cho U-Net và Otsu.
* **Vị trí lưu trữ trong dự án:** `data/NEU_Seg/`
* **Cấu trúc thư mục đã chuẩn hóa:**
  * `data/NEU_Seg/train/` và `data/NEU_Seg/valid/`, mỗi tập đều có đủ 5 thư mục con đồng bộ:
    1. `images/`: Ảnh bề mặt thép (`.jpg`, RGB).
    2. `labels/`: Nhãn đa giác chuẩn YOLOv8 Segmentation (`.txt`, mỗi dòng `class_id x1 y1 x2 y2 ...` chuẩn hóa trong `[0, 1]`).
    3. `masks_binary/`: Mặt nạ nhị phân 1 kênh `.png` (`uint8`, giá trị `{0, 255}`) phục vụ **Thành viên 5 (Baseline Otsu)**.
    4. `masks_multiclass/`: Mặt nạ phân vùng đa lớp 1 kênh `.png` (`uint8`, giá trị `{0, 1, 2, 3}`) phục vụ **Thành viên 4 (U-Net 4 kênh)**.
    5. `colored_masks/`: Mặt nạ màu trực quan hóa RGB `.png` phục vụ kiểm tra trực quan và báo cáo.

### 3.2. Quy ước ánh xạ lớp và mã hóa Mask (3 lớp lỗi + 1 lớp nền)

| YOLO Class ID (`.txt`) | Giá trị Pixel trên `masks_multiclass` | Giá trị Pixel trên `masks_binary` | Tên viết tắt | Tên đầy đủ | Mã màu RGB (`colored_masks`) |
|:---:|:---:|:---:|:---:|---|---|
| *(Không có polygon)* | `0` | `0` | `Background` | Nền bề mặt không lỗi | `(0, 0, 0)` — Đen |
| `0` | `1` | `255` | `In` | **Inclusion** (Tạp chất) | `(255, 0, 0)` — Đỏ |
| `1` | `2` | `255` | `Pa` | **Patches** (Đốm mảng) | `(0, 255, 0)` — Xanh lá |
| `2` | `3` | `255` | `Sc` | **Scratches** (Trầy xước) | `(0, 0, 255)` — Xanh dương |

### 3.3. Thống kê phân chia tập & Phân bố dữ liệu thực tế (`data/NEU_Seg`)

| Chỉ số thống kê | Tập `train` | Tập `valid` (Đánh giá) | Tổng toàn bộ (`NEU_Seg`) |
|---|---:|---:|---:|
| **Tổng số file ảnh (`images/`)** | **3.550** | **616** | **4.166** |
| **Tổng số file nhãn (`labels/`)** | **3.550** | **616** | **4.166** |
| **Tổng số `masks_binary/` (`{0, 255}`)** | **3.550** | **616** | **4.166** |
| **Tổng số `masks_multiclass/` (`{0..3}`)** | **3.550** | **616** | **4.166** |
| **Số lượng mẫu lỗi gốc duy nhất (Base Stems)** | **633** mẫu gốc | **270** mẫu gốc | **903** mẫu gốc (0 trùng chéo giữa train & valid) |
| **Độ phân giải `640 × 640`** | 2.840 ảnh | 308 ảnh | 3.148 ảnh |
| **Độ phân giải `200 × 200`** | 710 ảnh | 308 ảnh | 1.018 ảnh |
| **Số ảnh lớp `In` (`class_id = 0`)** | 1.430 ảnh (3.552 polygons) | 230 ảnh (570 polygons) | 1.660 ảnh (4.122 polygons) |
| **Số ảnh lớp `Pa` (`class_id = 1`)** | 1.120 ảnh (2.560 polygons) | 186 ảnh (432 polygons) | 1.306 ảnh (2.992 polygons) |
| **Số ảnh lớp `Sc` (`class_id = 2`)** | 1.000 ảnh (2.323 polygons) | 200 ảnh (464 polygons) | 1.200 ảnh (2.787 polygons) |
| **Tỷ lệ diện tích Pixel theo lớp** | Nền: `88,93%` \| In: `2,39%` \| Pa: `6,72%` \| Sc: `1,96%` | Nền: `88,06%` \| In: `2,11%` \| Pa: `7,34%` \| Sc: `2,50%` | Nền chiếm ~88,8%; vùng lỗi chiếm ~11,2% diện tích ảnh |

---

## 4. Bộ Demo Set 60 ảnh (`data/demo_set_60`)

Để phục vụ **Thành viên 5 (Web App Streamlit)** và **Thành viên 6 (Captioning/VQA & Báo cáo)** kiểm thử tích hợp hai nhánh mô hình trên cùng ảnh đầu vào, Thành viên 1 đã trích lọc bộ **Demo Set 60 ảnh** thực tế:
* **Vị trí:** `data/demo_set_60/` (kèm hồ sơ chi tiết `data/demo_set_60/demo_manifest.json`).
* **Nguồn trích xuất:** Lấy từ tập đánh giá độc lập `data/NEU_Seg/valid` (đảm bảo 100% không nằm trong tập `train`).
* **Cấu trúc cân bằng phân tầng (Stratified 60 samples):**
  * **Theo lớp lỗi:** Đúng **20 ảnh `In` (Inclusion)** + **20 ảnh `Pa` (Patches)** + **20 ảnh `Sc` (Scratches)**.
  * **Theo độ phân giải:** Mỗi lớp gồm đúng **10 ảnh kích thước gốc `200 × 200`** và **10 ảnh kích thước chuẩn hóa `640 × 640`**.
  * **Chống trùng lặp:** 60 ảnh thuộc 60 mã mẫu gốc (`base_id`) hoàn toàn khác nhau, không có bất kỳ cặp ảnh nào trùng nội dung SHA-256.
  * **Đầy đủ 5 thành phần cho mỗi mẫu:** `images/`, `labels/`, `masks_binary/`, `masks_multiclass/`, `colored_masks/`.
