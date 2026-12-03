from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_gray(path: Path) -> np.ndarray:
    """Read a grayscale image safely, including Windows paths with accents."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Cannot encode PNG: {path}")
    encoded.tofile(str(path))


def calculate_metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float | int]:
    """Calculate binary segmentation metrics for one image."""
    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, np.logical_not(gt)).sum())
    fn = int(np.logical_and(np.logical_not(pred), gt).sum())
    tn = int(np.logical_and(np.logical_not(pred), np.logical_not(gt)).sum())

    union = tp + fp + fn
    precision_den = tp + fp
    recall_den = tp + fn

    iou = tp / union if union else 1.0
    dice_den = 2 * tp + fp + fn
    dice = (2 * tp / dice_den) if dice_den else 1.0
    precision = tp / precision_den if precision_den else 0.0
    recall = tp / recall_den if recall_den else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "gt_foreground_pct": float(gt.mean() * 100.0),
        "pred_foreground_pct": float(pred.mean() * 100.0),
    }


def otsu_masks(gray: np.ndarray, blur: int) -> tuple[float, np.ndarray, np.ndarray]:
    if blur < 0 or (blur > 0 and blur % 2 == 0):
        raise ValueError("--blur must be 0 or a positive odd integer (3, 5, ...).")

    processed = gray
    if blur > 0:
        processed = cv2.GaussianBlur(gray, (blur, blur), 0)

    threshold, bright = cv2.threshold(
        processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    dark = cv2.bitwise_not(bright)
    return float(threshold), bright, dark


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No metric rows to write.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_split(
    dataset_root: Path,
    split: str,
    blur: int,
    output_dir: Path,
    save_predictions: bool,
    sample_count: int,
) -> dict[str, Any]:
    split_dir = dataset_root / split
    images_dir = split_dir / "images"
    masks_dir = split_dir / "masks_binary"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image folder not found: {images_dir}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Ground-truth mask folder not found: {masks_dir}")

    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    rows: list[dict[str, Any]] = []
    totals = {
        polarity: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for polarity in ("bright", "dark")
    }
    threshold_values: list[float] = []
    sample_saved = 0

    for index, image_path in enumerate(image_paths, start=1):
        mask_path = masks_dir / f"{image_path.stem}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing Ground Truth mask for {image_path.name}: {mask_path}")

        gray = read_gray(image_path)
        gt_raw = read_gray(mask_path)
        if gray.shape != gt_raw.shape:
            raise ValueError(
                f"Image/mask size mismatch for {image_path.name}: "
                f"image={gray.shape}, mask={gt_raw.shape}"
            )

        # Ground Truth is binary: 0=background, 255=any defect.
        gt = gt_raw == 255
        threshold, bright_mask, dark_mask = otsu_masks(gray, blur)
        threshold_values.append(threshold)

        for polarity, predicted_mask in (("bright", bright_mask), ("dark", dark_mask)):
            pred = predicted_mask == 255
            metrics = calculate_metrics(pred, gt)
            rows.append({
                "image": image_path.name,
                "polarity": polarity,
                "blur": blur,
                "otsu_threshold": threshold,
                **metrics,
            })
            for key in totals[polarity]:
                totals[polarity][key] += int(metrics[key])

            if save_predictions or sample_saved < sample_count:
                pred_dir = output_dir / "predictions" / polarity
                write_png(pred_dir / f"{image_path.stem}_pred.png", predicted_mask)

        if sample_saved < sample_count:
            # Save a compact visual set: grayscale, GT, bright prediction, dark prediction.
            sample_dir = output_dir / "samples" / image_path.stem
            write_png(sample_dir / "gray.png", gray)
            write_png(sample_dir / "ground_truth.png", gt_raw)
            write_png(sample_dir / "prediction_bright.png", bright_mask)
            write_png(sample_dir / "prediction_dark.png", dark_mask)
            sample_saved += 1

        if index % 100 == 0 or index == len(image_paths):
            print(f"[{split.upper()}] Processed {index}/{len(image_paths)} images...", flush=True)

    per_image_path = output_dir / f"{split}_per_image_metrics.csv"
    write_csv(per_image_path, rows)

    summary_rows: list[dict[str, Any]] = []
    for polarity in ("bright", "dark"):
        selected = [r for r in rows if r["polarity"] == polarity]
        pixel_totals = totals[polarity]
        tp, fp, fn, tn = (pixel_totals[k] for k in ("tp", "fp", "fn", "tn"))
        union = tp + fp + fn
        dice_den = 2 * tp + fp + fn

        summary_rows.append({
            "split": split,
            "polarity": polarity,
            "blur": blur,
            "images": len(image_paths),
            "mean_otsu_threshold": float(np.mean(threshold_values)),
            "macro_iou": float(np.mean([r["iou"] for r in selected])),
            "macro_dice": float(np.mean([r["dice"] for r in selected])),
            "macro_precision": float(np.mean([r["precision"] for r in selected])),
            "macro_recall": float(np.mean([r["recall"] for r in selected])),
            "micro_iou": tp / union if union else 1.0,
            "micro_dice": (2 * tp / dice_den) if dice_den else 1.0,
            "micro_precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "micro_recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })

    summary_path = output_dir / f"{split}_summary.csv"
    write_csv(summary_path, summary_rows)

    text_path = output_dir / f"{split}_summary.txt"
    lines = [
        f"Split: {split}",
        f"Images evaluated: {len(image_paths)}",
        f"Gaussian blur: {blur}",
        f"Mean Otsu threshold: {np.mean(threshold_values):.4f}",
        "",
        "Metrics are reported in two ways:",
        "- Macro: average of per-image metrics.",
        "- Micro: metrics computed from total pixel-level TP/FP/FN across the split.",
        "",
    ]
    for row in summary_rows:
        lines.extend([
            f"[{row['polarity'].upper()}]",
            f"Macro IoU: {row['macro_iou']:.6f}",
            f"Macro Dice: {row['macro_dice']:.6f}",
            f"Macro Precision: {row['macro_precision']:.6f}",
            f"Macro Recall: {row['macro_recall']:.6f}",
            f"Micro IoU: {row['micro_iou']:.6f}",
            f"Micro Dice: {row['micro_dice']:.6f}",
            f"Micro Precision: {row['micro_precision']:.6f}",
            f"Micro Recall: {row['micro_recall']:.6f}",
            "",
        ])
    text_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"\n[{split.upper()} SUMMARY | BLUR={blur}]")
    for row in summary_rows:
        print(
            f"{row['polarity']:>6} | "
            f"Macro IoU={row['macro_iou']:.4f} | "
            f"Macro Dice={row['macro_dice']:.4f} | "
            f"Macro Precision={row['macro_precision']:.4f} | "
            f"Macro Recall={row['macro_recall']:.4f}"
        )
    print(f"Per-image CSV: {per_image_path.resolve()}")
    print(f"Summary CSV:   {summary_path.resolve()}")
    print(f"Summary TXT:   {text_path.resolve()}")
    if sample_count > 0:
        print(f"Visual samples: {(output_dir / 'samples').resolve()}")
    if save_predictions:
        print(f"All predictions: {(output_dir / 'predictions').resolve()}")

    return {"images": len(image_paths), "summary": summary_rows}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate binary Otsu masks against NEU-Seg binary Ground Truth masks."
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("data/NEU_Seg"),
        help="Dataset root containing train/ and valid/ (default: data/NEU_Seg)",
    )
    parser.add_argument(
        "--split", choices=["train", "valid"], default="valid",
        help="Evaluate one split; default is valid.",
    )
    parser.add_argument(
        "--blur", type=int, default=0,
        help="Gaussian blur kernel: 0 (off), or a positive odd number such as 3 or 5.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/otsu_evaluation"),
        help="Output folder for CSV, summary and visual samples.",
    )
    parser.add_argument(
        "--sample-count", type=int, default=12,
        help="Number of first images to save for visual inspection (default: 12; 0 disables).",
    )
    parser.add_argument(
        "--save-predictions", action="store_true",
        help="Save predicted masks for every image (otherwise only visual samples are saved).",
    )
    args = parser.parse_args()

    if args.blur < 0 or (args.blur > 0 and args.blur % 2 == 0):
        parser.error("--blur must be 0 or a positive odd integer.")
    if args.sample_count < 0:
        parser.error("--sample-count cannot be negative.")

    root = args.dataset_root.resolve()
    if not root.is_dir():
        parser.error(f"Dataset root does not exist: {root}")

    output_dir = args.output_dir.resolve() / f"{args.split}_blur{args.blur}"
    print(f"Dataset: {root}")
    print(f"Split: {args.split}")
    print(f"Blur: {args.blur}")
    print("Polarity: bright and dark (evaluated separately; no per-image selection)")
    evaluate_split(
        dataset_root=root,
        split=args.split,
        blur=args.blur,
        output_dir=output_dir,
        save_predictions=args.save_predictions,
        sample_count=args.sample_count,
    )
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
