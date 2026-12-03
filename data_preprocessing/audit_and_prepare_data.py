"""
Script kiểm tra, chuẩn hóa và quản lý dữ liệu tập trung (Thành viên 1: Data Owner & Preprocessing)
Đề tài: Topic 5 - Phát hiện và phân vùng lỗi bề mặt sản phẩm công nghiệp bằng AI.

Chức năng:
1. Kiểm tra bộ dữ liệu NEU-DET (1.800 file XML Pascal VOC gốc + đối chiếu báo cáo/manifest chính thức Feature 001).
2. Kiểm tra bộ dữ liệu NEU-Seg thực tế tại `data/NEU_Seg` (4.166 ảnh + 4.166 YOLO polygon labels + 4.166 binary masks):
   - Kiểm tra ghép cặp image - label - mask_binary - mask_multiclass - colored_mask.
   - Phát hiện file dư thừa/lỗi đặt tên (ví dụ `Pa_236_png.rf.8a188e31f686053396d1e5380475fe24(1).png`), dữ liệu thiếu, trùng lặp SHA-256, kích thước ảnh (200x200 vs 640x640), và kiểm tra rò rỉ dữ liệu (data leakage) giữa train và valid.
   - Sinh bổ sung chuẩn hóa mặt nạ đa lớp `masks_multiclass` (uint8 giá trị 0..3: 0=Background, 1=In, 2=Pa, 3=Sc) cho cả `train` và `valid`, cùng `colored_masks` cho `valid` để đồng bộ với nhánh U-Net của Thành viên 4.
3. Tạo và quản lý Demo Set 60 ảnh thực tế (`data/demo_set_60`) được chọn phân tầng (20 ảnh In, 20 ảnh Pa, 20 ảnh Sc, chia đều kích thước 200x200 và 640x640 từ tập đánh giá `valid`) kèm manifest `demo_manifest.json`.
4. Xuất kết quả kiểm tra ra JSON (`data/data_audit_summary.json`) để phục vụ lập Báo cáo kiểm tra dữ liệu và Data Card.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Ánh xạ chuẩn của nhánh Segmentation (U-Net 4 kênh):
# YOLO class_id (0, 1, 2) -> Mask pixel value (1, 2, 3), 0 = Background
SEG_CLASS_MAPPING = {
    0: 1,  # In (Inclusion)
    1: 2,  # Pa (Patches)
    2: 3,  # Sc (Scratches)
}

SEG_CLASS_NAMES = {
    0: "Background",
    1: "In (Inclusion)",
    2: "Pa (Patches)",
    3: "Sc (Scratches)",
}

# Màu RGB hiển thị (theo quy ước U-Net & Web App)
SEG_COLORS_RGB = {
    0: (0, 0, 0),        # Background - Đen
    1: (255, 0, 0),      # In - Đỏ
    2: (0, 255, 0),      # Pa - Xanh lá
    3: (0, 0, 255),      # Sc - Xanh dương
}


def read_image_cv2(path: Path, mode: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Đọc ảnh an toàn với đường dẫn tiếng Việt/ký tự đặc biệt trên Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, mode)


def write_png_cv2(path: Path, image: np.ndarray) -> None:
    """Ghi ảnh PNG an toàn với đường dẫn tiếng Việt/ký tự đặc biệt trên Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Không thể mã hóa PNG: {path}")
    encoded.tofile(str(path))


def audit_neu_det(project_root: Path) -> dict:
    """Kiểm tra 1.800 file XML Pascal VOC của NEU-DET và đối chiếu với manifest Feature 001."""
    xml_root = project_root / "references" / "gr7-main" / "gr7-main" / "NEU-DET" / "NEU-DET"
    v2_root = project_root / "references" / "neu-det-yolo-v2-main" / "neu-det-yolo-v2-main" / "neu-det-yolo-v2"

    subsets_info = {}
    total_xmls = 0
    total_objects = 0
    total_fn_mismatch = 0
    total_invalid_bbox = 0
    total_empty_xml = 0
    overall_class_objects = Counter()
    overall_class_images = Counter()

    for subset in ("train", "validation"):
        ann_dir = xml_root / subset / "annotations"
        img_dir = xml_root / subset / "images"
        xml_files = sorted(ann_dir.glob("*.xml")) if ann_dir.exists() else []
        img_files = sorted(p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS) if img_dir.exists() else []

        cls_obj = Counter()
        cls_img = Counter()
        sizes = Counter()
        fn_mismatch = 0
        invalid_bbox = 0
        empty_xml = 0
        multi_label_images = 0

        for xp in xml_files:
            tree = ET.parse(xp)
            root = tree.getroot()
            fn = (root.findtext("filename") or "").strip()
            if Path(fn).stem != xp.stem:
                fn_mismatch += 1

            w = int(root.findtext("size/width") or 0)
            h = int(root.findtext("size/height") or 0)
            sizes[f"{w}x{h}"] += 1

            objs = root.findall("object")
            if not objs:
                empty_xml += 1

            present_classes = set()
            for obj in objs:
                cname = (obj.findtext("name") or "").strip()
                cls_obj[cname] += 1
                overall_class_objects[cname] += 1
                present_classes.add(cname)

                b = obj.find("bndbox")
                xmin, ymin, xmax, ymax = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                if xmin >= xmax or ymin >= ymax or xmin < 0 or ymin < 0 or xmax > w or ymax > h:
                    invalid_bbox += 1

            if len(present_classes) > 1:
                multi_label_images += 1
            for c in present_classes:
                cls_img[c] += 1
                overall_class_images[c] += 1

        total_xmls += len(xml_files)
        total_objects += sum(cls_obj.values())
        total_fn_mismatch += fn_mismatch
        total_invalid_bbox += invalid_bbox
        total_empty_xml += empty_xml

        subsets_info[subset] = {
            "xml_count": len(xml_files),
            "local_raw_image_binaries_count": len(img_files),
            "declared_sizes": dict(sizes),
            "total_objects": sum(cls_obj.values()),
            "multi_label_images": multi_label_images,
            "filename_tag_mismatch": fn_mismatch,
            "empty_xml": empty_xml,
            "invalid_bbox": invalid_bbox,
            "images_containing_class": dict(sorted(cls_img.items())),
            "objects_by_class": dict(sorted(cls_obj.items())),
        }

    # Đọc báo cáo kiểm tra & split_manifest đã chốt của Feature 001
    val_report_path = v2_root / "validation_report.json"
    split_manifest_path = v2_root / "split_manifest.json"
    feature001_report = json.loads(val_report_path.read_text(encoding="utf-8"))
    feature001_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))

    # Sao chép bộ manifest & báo cáo chuẩn của NEU-DET về data/NEU_DET_metadata để quản lý tập trung
    neu_det_meta_dir = project_root / "data" / "NEU_DET_metadata"
    neu_det_meta_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(val_report_path, neu_det_meta_dir / "validation_report.json")
    shutil.copy2(split_manifest_path, neu_det_meta_dir / "split_manifest.json")
    shutil.copy2(v2_root / "data.yaml", neu_det_meta_dir / "data.yaml")

    splits_summary = {}
    for sname, sdata in feature001_manifest["splits"].items():
        splits_summary[sname] = {
            "images": sdata["images"],
            "objects": sdata["objects"],
            "target_ratio": sdata["target_ratio"],
            "actual_ratio": round(sdata["actual_ratio"], 6),
            "image_counts_by_class": sdata["image_counts_by_class"],
            "object_counts_by_class": sdata["object_counts_by_class"],
            "source_subset_counts": sdata["source_subset_counts"],
        }

    return {
        "dataset_name": "NEU-DET",
        "xml_audit_on_disk": {
            "total_xml_files": total_xmls,
            "total_objects_in_xml": total_objects,
            "filename_tag_mismatch": total_fn_mismatch,
            "invalid_bbox": total_invalid_bbox,
            "empty_xml": total_empty_xml,
            "overall_images_containing_class": dict(sorted(overall_class_images.items())),
            "overall_objects_by_class": dict(sorted(overall_class_objects.items())),
            "subsets": subsets_info,
            "note_on_raw_images": "Trong bản zip repo, file ảnh nhị phân .jpg của NEU-DET đã được lược bỏ theo .gitignore (NEU-DET/**, !NEU-DET/**/*.xml), chỉ giữ lại 1.800 file nhãn XML gốc và bộ manifest/validation_report đầy đủ của 1.800 ảnh.",
        },
        "official_feature001_pipeline_audit": {
            "source_images": feature001_report["summary"]["source_images"],
            "source_annotations": feature001_report["summary"]["source_annotations"],
            "eligible_samples": feature001_report["summary"]["eligible_samples"],
            "quarantined_samples": feature001_report["summary"]["quarantined_samples"],
            "quarantined_details": feature001_report["anomalies"],
            "objects_total_after_quarantine": feature001_report["summary"]["objects_total"],
            "objects_by_class_after_quarantine": feature001_report["summary"]["objects_by_class"],
            "anomaly_counts": feature001_report["summary"]["anomaly_counts"],
            "split_policy": {
                "seed": feature001_manifest["config"]["seed"],
                "ratios": feature001_manifest["config"]["ratios"],
                "stratification": feature001_manifest["config"]["stratification"],
                "invariants": feature001_manifest["invariants"],
            },
            "splits": splits_summary,
        },
    }


def convert_yolo_polygon_to_multiclass_mask(label_path: Path, width: int, height: int) -> tuple[np.ndarray, int, list[str]]:
    """Chuyển đổi file nhãn polygon YOLO sang mask đa lớp uint8 (0..3)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon_count = 0
    errors = []

    text = label_path.read_text(encoding="utf-8-sig")
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            errors.append(f"{label_path.name}:{line_no} - số tọa độ polygon không hợp lệ ({len(parts)})")
            continue
        try:
            class_id = int(float(parts[0]))
            coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float64)
        except ValueError:
            errors.append(f"{label_path.name}:{line_no} - giá trị không phải số")
            continue

        if class_id not in SEG_CLASS_MAPPING:
            errors.append(f"{label_path.name}:{line_no} - class_id lạ ({class_id})")
            continue
        if not np.isfinite(coords).all() or np.any(coords < 0.0) or np.any(coords > 1.0):
            errors.append(f"{label_path.name}:{line_no} - tọa độ nằm ngoài [0, 1]")
            continue

        xy = coords.reshape(-1, 2)
        points = np.empty_like(xy, dtype=np.int32)
        points[:, 0] = np.clip(np.rint(xy[:, 0] * (width - 1)).astype(np.int32), 0, width - 1)
        points[:, 1] = np.clip(np.rint(xy[:, 1] * (height - 1)).astype(np.int32), 0, height - 1)

        pixel_value = SEG_CLASS_MAPPING[class_id]
        cv2.fillPoly(mask, [points], color=pixel_value)
        polygon_count += 1

    return mask, polygon_count, errors


def create_colored_mask_bgr(class_mask: np.ndarray) -> np.ndarray:
    """Chuyển mask đa lớp (0..3) sang ảnh màu BGR để lưu bằng OpenCV."""
    h, w = class_mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for pixel_val, color in SEG_COLORS_RGB.items():
        rgb[class_mask == pixel_val] = color
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def audit_and_standardize_neu_seg(project_root: Path, generate_masks: bool = True) -> dict:
    """Rà soát toàn diện và chuẩn hóa bộ dữ liệu NEU-Seg tại data/NEU_Seg."""
    seg_root = project_root / "data" / "NEU_Seg"
    splits_report = {}
    all_hashes_by_split = {}
    all_base_stems_by_split = {}

    for split in ("train", "valid"):
        sdir = seg_root / split
        img_dir = sdir / "images"
        lbl_dir = sdir / "labels"
        bmask_dir = sdir / "masks_binary"
        mmask_dir = sdir / "masks_multiclass"
        cmask_dir = sdir / "colored_masks"

        img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        lbl_paths = sorted(lbl_dir.glob("*.txt"))
        bmask_paths = sorted(bmask_dir.glob("*.png"))
        existing_cmask_paths = sorted(cmask_dir.glob("*.png")) if cmask_dir.exists() else []

        img_stems = {p.stem for p in img_paths}
        lbl_stems = {p.stem for p in lbl_paths}
        bmask_stems = {p.stem for p in bmask_paths}
        cmask_stems = {p.stem for p in existing_cmask_paths}

        missing_labels = sorted(img_stems - lbl_stems)
        extra_labels = sorted(lbl_stems - img_stems)
        missing_bmasks = sorted(img_stems - bmask_stems)
        extra_bmasks = sorted(bmask_stems - img_stems)
        extra_cmasks = sorted(cmask_stems - img_stems)

        sizes_counter = Counter()
        prefix_counter = Counter()
        poly_by_class = Counter()
        img_by_class = Counter()
        pixel_counts_by_class = Counter()
        base_stem_counter = Counter()
        hash_groups = defaultdict(list)

        corrupt_images = []
        empty_labels = []
        polygon_errors = []
        bmask_size_mismatch = []
        bmask_non_binary = []
        bmask_empty = []

        if generate_masks:
            mmask_dir.mkdir(parents=True, exist_ok=True)
            cmask_dir.mkdir(parents=True, exist_ok=True)

        for img_path in img_paths:
            stem = img_path.stem
            # Phân loại tiền tố lớp (In_, Pa_, Sc_)
            m_pref = re.match(r"^(In|Pa|Sc)_", img_path.name)
            prefix = m_pref.group(1) if m_pref else "Other"
            prefix_counter[prefix] += 1

            # Gốc ảnh trước khi Roboflow nhân bản
            m_base = re.match(r"^([A-Za-z]+_\d+)_png\.rf\.", img_path.name)
            base_stem = m_base.group(1) if m_base else stem
            base_stem_counter[base_stem] += 1

            # Hash SHA-256
            h = hashlib.sha256(img_path.read_bytes()).hexdigest()
            hash_groups[h].append(img_path.name)

            # Đọc ảnh
            img = read_image_cv2(img_path, cv2.IMREAD_COLOR)
            if img is None:
                corrupt_images.append(img_path.name)
                continue
            height, width = img.shape[:2]
            sizes_counter[f"{width}x{height}"] += 1

            # Kiểm tra binary mask hiện có
            bmask_path = bmask_dir / f"{stem}.png"
            if bmask_path.exists():
                bmask = read_image_cv2(bmask_path, cv2.IMREAD_GRAYSCALE)
                if bmask is None or bmask.shape[:2] != (height, width):
                    bmask_size_mismatch.append(bmask_path.name)
                else:
                    uvals = set(np.unique(bmask).tolist())
                    if not uvals.issubset({0, 255}):
                        bmask_non_binary.append(bmask_path.name)
                    if not np.any(bmask == 255):
                        bmask_empty.append(bmask_path.name)

            # Kiểm tra label và tạo mask đa lớp (0..3)
            lbl_path = lbl_dir / f"{stem}.txt"
            if lbl_path.exists():
                text = lbl_path.read_text(encoding="utf-8-sig").strip()
                if not text:
                    empty_labels.append(lbl_path.name)
                present_cids = set()
                for line in text.splitlines():
                    parts = line.strip().split()
                    if parts:
                        cid = int(float(parts[0]))
                        poly_by_class[cid] += 1
                        present_cids.add(cid)
                for cid in present_cids:
                    img_by_class[cid] += 1

                mmask, _, errs = convert_yolo_polygon_to_multiclass_mask(lbl_path, width, height)
                polygon_errors.extend(errs)

                for pval in (0, 1, 2, 3):
                    pixel_counts_by_class[pval] += int(np.sum(mmask == pval))

                if generate_masks:
                    mmask_out = mmask_dir / f"{stem}.png"
                    if not mmask_out.exists():
                        write_png_cv2(mmask_out, mmask)
                    cmask_out = cmask_dir / f"{stem}.png"
                    if not cmask_out.exists():
                        cmask_bgr = create_colored_mask_bgr(mmask)
                        write_png_cv2(cmask_out, cmask_bgr)

        dup_groups = {k: v for k, v in hash_groups.items() if len(v) > 1}
        all_hashes_by_split[split] = set(hash_groups.keys())
        all_base_stems_by_split[split] = set(base_stem_counter.keys())

        total_pixels = sum(pixel_counts_by_class.values())
        pixel_ratios = {
            SEG_CLASS_NAMES[k]: {
                "pixels": pixel_counts_by_class[k],
                "percentage": round(pixel_counts_by_class[k] / total_pixels * 100, 4) if total_pixels else 0.0,
            }
            for k in (0, 1, 2, 3)
        }

        splits_report[split] = {
            "images_count": len(img_paths),
            "labels_count": len(lbl_paths),
            "binary_masks_count": len(bmask_paths),
            "multiclass_masks_count": len(list(mmask_dir.glob("*.png"))) if mmask_dir.exists() else 0,
            "colored_masks_count_before_clean": len(existing_cmask_paths),
            "unique_source_base_images": len(base_stem_counter),
            "image_resolutions": dict(sizes_counter),
            "images_by_prefix": dict(prefix_counter),
            "images_by_class_id": {str(k): img_by_class[k] for k in sorted(img_by_class)},
            "polygons_by_class_id": {str(k): poly_by_class[k] for k in sorted(poly_by_class)},
            "total_polygons": sum(poly_by_class.values()),
            "pixel_distribution": pixel_ratios,
            "anomalies": {
                "missing_labels": missing_labels,
                "extra_labels": extra_labels,
                "missing_binary_masks": missing_bmasks,
                "extra_binary_masks": extra_bmasks,
                "extra_colored_masks": extra_cmasks,
                "corrupt_images": corrupt_images,
                "empty_labels": empty_labels,
                "polygon_format_errors": polygon_errors,
                "binary_mask_size_mismatch": bmask_size_mismatch,
                "binary_mask_non_binary": bmask_non_binary,
                "binary_mask_empty": bmask_empty,
                "within_split_exact_duplicate_groups": len(dup_groups),
                "within_split_redundant_duplicate_files": sum(len(v) - 1 for v in dup_groups.values()),
                "sample_duplicate_groups": list(dup_groups.values())[:5],
            },
        }

    cross_split_hash_overlap = all_hashes_by_split["train"] & all_hashes_by_split["valid"]
    cross_split_base_overlap = all_base_stems_by_split["train"] & all_base_stems_by_split["valid"]

    return {
        "dataset_name": "NEU-Seg (Roboflow v2 Export)",
        "root_path": "data/NEU_Seg",
        "total_images": sum(s["images_count"] for s in splits_report.values()),
        "total_unique_base_images": sum(s["unique_source_base_images"] for s in splits_report.values()),
        "class_mapping": {
            "0": {"yolo_name": "In", "full_name": "Inclusion", "mask_pixel_value": 1, "rgb_color": [255, 0, 0]},
            "1": {"yolo_name": "Pa", "full_name": "Patches", "mask_pixel_value": 2, "rgb_color": [0, 255, 0]},
            "2": {"yolo_name": "Sc", "full_name": "Scratches", "mask_pixel_value": 3, "rgb_color": [0, 0, 255]},
            "background": {"mask_pixel_value": 0, "rgb_color": [0, 0, 0]},
        },
        "cross_split_leakage_check": {
            "exact_sha256_overlap_count": len(cross_split_hash_overlap),
            "base_image_stem_overlap_count": len(cross_split_base_overlap),
            "leakage_detected": len(cross_split_hash_overlap) > 0 or len(cross_split_base_overlap) > 0,
        },
        "splits": splits_report,
    }


def build_demo_set_60(project_root: Path) -> dict:
    """
    Xây dựng bộ Demo Set 60 ảnh thực tế tại `data/demo_set_60` từ tập đánh giá `data/NEU_Seg/valid`:
    - Chia đều 3 lớp lỗi có đầy đủ cả ảnh, nhãn YOLO, binary mask, multiclass mask và colored mask:
      + 20 ảnh lớp In (Inclusion): 10 ảnh 200x200 gốc + 10 ảnh 640x640
      + 20 ảnh lớp Pa (Patches): 10 ảnh 200x200 gốc + 10 ảnh 640x640
      + 20 ảnh lớp Sc (Scratches): 10 ảnh 200x200 gốc + 10 ảnh 640x640
    - Không chứa ảnh trùng lặp (mỗi ảnh thuộc một base_stem duy nhất).
    """
    valid_dir = project_root / "data" / "NEU_Seg" / "valid"
    demo_dir = project_root / "data" / "demo_set_60"

    for sub in ("images", "labels", "masks_binary", "masks_multiclass", "colored_masks"):
        (demo_dir / sub).mkdir(parents=True, exist_ok=True)

    candidates = {"In": {"200x200": [], "640x640": []}, "Pa": {"200x200": [], "640x640": []}, "Sc": {"200x200": [], "640x640": []}}

    for img_path in sorted((valid_dir / "images").glob("*.jpg")):
        m_pref = re.match(r"^(In|Pa|Sc)_", img_path.name)
        if not m_pref:
            continue
        cls_key = m_pref.group(1)
        m_base = re.match(r"^([A-Za-z]+_\d+)_png\.rf\.", img_path.name)
        base_stem = m_base.group(1) if m_base else img_path.stem

        with Image.open(img_path) as im:
            res_key = f"{im.width}x{im.height}"
        if res_key in candidates[cls_key]:
            candidates[cls_key][res_key].append((base_stem, img_path))

    selected_entries = []
    for cls_key in ("In", "Pa", "Sc"):
        used_bases = set()
        for res_key in ("200x200", "640x640"):
            count = 0
            for base_stem, img_path in candidates[cls_key][res_key]:
                if base_stem in used_bases:
                    continue
                used_bases.add(base_stem)
                stem = img_path.stem

                # Copy các tệp tương ứng sang demo_set_60
                shutil.copy2(img_path, demo_dir / "images" / img_path.name)
                shutil.copy2(valid_dir / "labels" / f"{stem}.txt", demo_dir / "labels" / f"{stem}.txt")
                shutil.copy2(valid_dir / "masks_binary" / f"{stem}.png", demo_dir / "masks_binary" / f"{stem}.png")
                if (valid_dir / "masks_multiclass" / f"{stem}.png").exists():
                    shutil.copy2(valid_dir / "masks_multiclass" / f"{stem}.png", demo_dir / "masks_multiclass" / f"{stem}.png")
                if (valid_dir / "colored_masks" / f"{stem}.png").exists():
                    shutil.copy2(valid_dir / "colored_masks" / f"{stem}.png", demo_dir / "colored_masks" / f"{stem}.png")

                sha256 = hashlib.sha256(img_path.read_bytes()).hexdigest()
                selected_entries.append({
                    "index": len(selected_entries) + 1,
                    "filename": img_path.name,
                    "base_id": base_stem,
                    "defect_class": cls_key,
                    "resolution": res_key,
                    "sha256": sha256,
                    "paths": {
                        "image": f"images/{img_path.name}",
                        "label": f"labels/{stem}.txt",
                        "mask_binary": f"masks_binary/{stem}.png",
                        "mask_multiclass": f"masks_multiclass/{stem}.png",
                        "colored_mask": f"colored_masks/{stem}.png",
                    },
                })
                count += 1
                if count == 10:
                    break

    manifest = {
        "name": "Topic 5 Industrial Defect Inspection - Official Demo Set 60",
        "total_images": len(selected_entries),
        "source": "data/NEU_Seg/valid (held-out evaluation split, 0 overlap with train)",
        "selection_policy": "Stratified deterministic selection: 20 images per defect class (In, Pa, Sc), split evenly between 200x200 original resolution (10/class) and 640x640 resized resolution (10/class), with 60 distinct base defect IDs (no duplicate base images).",
        "class_distribution": {
            "In (Inclusion)": sum(1 for e in selected_entries if e["defect_class"] == "In"),
            "Pa (Patches)": sum(1 for e in selected_entries if e["defect_class"] == "Pa"),
            "Sc (Scratches)": sum(1 for e in selected_entries if e["defect_class"] == "Sc"),
        },
        "resolution_distribution": {
            "200x200": sum(1 for e in selected_entries if e["resolution"] == "200x200"),
            "640x640": sum(1 for e in selected_entries if e["resolution"] == "640x640"),
        },
        "samples": selected_entries,
    }

    (demo_dir / "demo_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy toàn bộ quy trình kiểm tra và chuẩn hóa dữ liệu của Thành viên 1.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Thư mục gốc của dự án Topic5_Member5",
    )
    args = parser.parse_args()
    project_root = args.project_root.resolve()

    print(f"[1/3] Đang kiểm tra dữ liệu NEU-DET tại: {project_root}")
    neu_det_report = audit_neu_det(project_root)

    print(f"[2/3] Đang kiểm tra và chuẩn hóa mask đa lớp cho NEU-Seg tại: {project_root / 'data' / 'NEU_Seg'}")
    neu_seg_report = audit_and_standardize_neu_seg(project_root, generate_masks=True)

    print(f"[3/3] Đang trích xuất và đóng gói Demo Set 60 ảnh thực tế tại: {project_root / 'data' / 'demo_set_60'}")
    demo_manifest = build_demo_set_60(project_root)

    full_summary = {
        "project": "Topic 5 - Phát hiện và phân vùng lỗi bề mặt sản phẩm công nghiệp bằng AI",
        "role": "Thành viên 1 - Data Owner & Preprocessing",
        "neu_det": neu_det_report,
        "neu_seg": neu_seg_report,
        "demo_set_60": {
            "total_images": demo_manifest["total_images"],
            "class_distribution": demo_manifest["class_distribution"],
            "resolution_distribution": demo_manifest["resolution_distribution"],
            "manifest_path": "data/demo_set_60/demo_manifest.json",
        },
    }

    out_json = project_root / "data" / "data_audit_summary.json"
    out_json.write_text(json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nHoàn tất! Đã lưu báo cáo tổng hợp JSON tại: {out_json}")


if __name__ == "__main__":
    main()
