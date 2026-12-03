from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_image(path: Path) -> np.ndarray:
    """Read an image safely, including paths containing Vietnamese characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Cannot encode PNG: {path}")
    encoded.tofile(str(path))


def polygon_line_to_points(line: str, width: int, height: int, label_path: Path, line_no: int) -> np.ndarray | None:
    """Parse one YOLO segmentation row: class_id x1 y1 x2 y2 ... (normalized)."""
    parts = line.strip().split()
    if not parts:
        return None
    if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
        raise ValueError(
            f"Invalid polygon at {label_path}:{line_no}; expected class_id + at least 3 x/y pairs."
        )

    try:
        class_id = int(float(parts[0]))
        coords = np.asarray([float(value) for value in parts[1:]], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"Non-numeric value at {label_path}:{line_no}") from exc

    if class_id not in (0, 1, 2):
        raise ValueError(f"Unexpected class ID {class_id} at {label_path}:{line_no}; expected 0, 1, or 2.")
    if not np.isfinite(coords).all():
        raise ValueError(f"Non-finite coordinate at {label_path}:{line_no}")
    if np.any(coords < 0.0) or np.any(coords > 1.0):
        raise ValueError(f"Coordinates outside [0, 1] at {label_path}:{line_no}")

    xy = coords.reshape(-1, 2)
    points = np.empty_like(xy, dtype=np.int32)
    points[:, 0] = np.rint(xy[:, 0] * (width - 1)).astype(np.int32)
    points[:, 1] = np.rint(xy[:, 1] * (height - 1)).astype(np.int32)
    return points


def convert_split(dataset_root: Path, split: str, output_folder_name: str) -> dict[str, int]:
    split_dir = dataset_root / split
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    output_dir = split_dir / output_folder_name

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing image folder: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing label folder: {labels_dir}")

    image_paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError(f"No supported images found in: {images_dir}")

    missing_labels: list[str] = []
    polygon_count = 0
    converted_count = 0
    empty_count = 0

    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            missing_labels.append(image_path.name)
            continue

        image = read_image(image_path)
        height, width = image.shape[:2]
        binary_mask = np.zeros((height, width), dtype=np.uint8)

        text = label_path.read_text(encoding="utf-8-sig")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            points = polygon_line_to_points(line, width, height, label_path, line_no)
            if points is None:
                continue
            cv2.fillPoly(binary_mask, [points], 255)
            polygon_count += 1

        if not np.any(binary_mask):
            empty_count += 1

        output_path = output_dir / f"{image_path.stem}.png"
        write_png(output_path, binary_mask)
        converted_count += 1

    if missing_labels:
        sample = ", ".join(missing_labels[:5])
        raise RuntimeError(
            f"{split}: {len(missing_labels)} images have no matching label. Examples: {sample}"
        )

    return {
        "images": len(image_paths),
        "masks_created": converted_count,
        "polygons": polygon_count,
        "empty_masks": empty_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert YOLO polygon segmentation labels to binary Ground Truth masks."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/NEU_Seg"),
        help="Dataset folder containing train/ and valid/ (default: data/NEU_Seg)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid"],
        choices=["train", "valid"],
        help="Dataset splits to convert (default: train valid)",
    )
    parser.add_argument(
        "--output-folder",
        default="masks_binary",
        help="Output folder name inside each split (default: masks_binary)",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    if not dataset_root.is_dir():
        parser.error(f"Dataset folder does not exist: {dataset_root}")

    print(f"Dataset: {dataset_root}")
    print("Output masks: binary (background=0, any defect=255)")

    grand_total = {"images": 0, "masks_created": 0, "polygons": 0, "empty_masks": 0}
    for split in args.splits:
        stats = convert_split(dataset_root, split, args.output_folder)
        print(f"\n[{split.upper()}]")
        for key, value in stats.items():
            print(f"{key}: {value}")
            grand_total[key] += value
        print(f"Saved to: {dataset_root / split / args.output_folder}")

    print("\n[SUMMARY]")
    for key, value in grand_total.items():
        print(f"{key}: {value}")
    print("\nConversion completed successfully.")


if __name__ == "__main__":
    main()
