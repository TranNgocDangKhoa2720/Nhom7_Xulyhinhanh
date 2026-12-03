from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_image(path: Path, mode: int) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, mode)


def check_split(dataset_root: Path, split: str) -> dict[str, int]:
    split_dir = dataset_root / split
    images_dir = split_dir / "images"
    masks_dir = split_dir / "masks_binary"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing image folder: {images_dir}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Missing mask folder: {masks_dir}")

    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    mask_paths = sorted(masks_dir.glob("*.png"))

    missing_masks = []
    unreadable_masks = []
    size_mismatches = []
    non_binary_masks = []
    empty_masks = []
    valid_masks = 0

    expected_stems = {p.stem for p in image_paths}
    actual_stems = {p.stem for p in mask_paths}
    extra_masks = sorted(actual_stems - expected_stems)

    for image_path in image_paths:
        mask_path = masks_dir / f"{image_path.stem}.png"
        if not mask_path.is_file():
            missing_masks.append(image_path.name)
            continue

        image = read_image(image_path, cv2.IMREAD_UNCHANGED)
        mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            unreadable_masks.append(mask_path.name)
            continue

        if image.shape[:2] != mask.shape[:2]:
            size_mismatches.append(mask_path.name)
            continue

        values = set(np.unique(mask).tolist())
        if not values.issubset({0, 255}):
            non_binary_masks.append((mask_path.name, sorted(values)[:10]))
            continue

        if not np.any(mask == 255):
            empty_masks.append(mask_path.name)

        valid_masks += 1

    result = {
        "images": len(image_paths),
        "mask_files": len(mask_paths),
        "valid_masks": valid_masks,
        "missing_masks": len(missing_masks),
        "unreadable": len(unreadable_masks),
        "size_mismatches": len(size_mismatches),
        "non_binary": len(non_binary_masks),
        "empty_masks": len(empty_masks),
        "extra_masks": len(extra_masks),
    }

    print(f"\n[{split.upper()}]")
    for key, value in result.items():
        print(f"{key}: {value}")

    details = [
        ("Missing masks", missing_masks),
        ("Unreadable masks", unreadable_masks),
        ("Size mismatches", size_mismatches),
        ("Non-binary masks (filename, values)", non_binary_masks),
        ("Empty masks", empty_masks),
        ("Extra masks", extra_masks),
    ]
    for title, items in details:
        if items:
            print(f"{title} (first 5): {items[:5]}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify binary Ground Truth masks against source images."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/NEU_Seg"),
        help="Dataset root containing train/ and valid/.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid"],
        choices=["train", "valid"],
    )
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    if not root.is_dir():
        parser.error(f"Dataset folder does not exist: {root}")

    totals = {key: 0 for key in (
        "images", "mask_files", "valid_masks", "missing_masks", "unreadable",
        "size_mismatches", "non_binary", "empty_masks", "extra_masks"
    )}

    for split in args.splits:
        result = check_split(root, split)
        for key, value in result.items():
            totals[key] += value

    print("\n[OVERALL]")
    for key, value in totals.items():
        print(f"{key}: {value}")

    problem_keys = (
        "missing_masks", "unreadable", "size_mismatches", "non_binary", "extra_masks"
    )
    if any(totals[key] for key in problem_keys):
        raise SystemExit("Validation finished with issues. Review the details above.")

    print("\nMask validation passed.")
    if totals["empty_masks"]:
        print("Note: Some masks are empty; inspect these before evaluation.")


if __name__ == "__main__":
    main()
