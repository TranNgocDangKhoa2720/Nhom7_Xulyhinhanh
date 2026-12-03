
import argparse
from pathlib import Path

import cv2
import numpy as np


def read_image(image_path):
    """Đọc ảnh, hỗ trợ đường dẫn có dấu trên Windows."""
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")

    image_data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Không thể đọc ảnh. Hãy kiểm tra định dạng ảnh.")

    return image


def apply_otsu(image, blur=0):
    """Chuyển ảnh xám và áp dụng ngưỡng Otsu."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if blur > 0:
        if blur % 2 == 0:
            raise ValueError("Giá trị blur phải là số lẻ.")
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)

    threshold, mask_bright = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    mask_dark = cv2.bitwise_not(mask_bright)

    return gray, threshold, mask_bright, mask_dark


def create_overlay(image, mask):
    """Tô màu đỏ lên vùng được phân đoạn."""
    overlay = image.copy()
    red = np.zeros_like(image)
    red[:, :, 2] = 255

    blended = cv2.addWeighted(image, 0.55, red, 0.45, 0)
    overlay[mask > 0] = blended[mask > 0]

    return overlay


def save_image(path, image):
    """Lưu ảnh dưới dạng PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    success, encoded = cv2.imencode(".png", image)

    if not success:
        raise IOError(f"Không thể mã hóa ảnh: {path}")

    encoded.tofile(str(path))


def run_otsu(image_path, output_dir, polarity="both", blur=0):
    image_path = Path(image_path)
    image = read_image(image_path)

    gray, threshold, mask_bright, mask_dark = apply_otsu(
        image, blur
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_image(output_dir / f"{image_path.stem}_gray.png", gray)

    masks = {
        "bright": mask_bright,
        "dark": mask_dark
    }

    selected = ["bright", "dark"] if polarity == "both" else [polarity]

    for name in selected:
        mask = masks[name]
        overlay = create_overlay(image, mask)

        save_image(
            output_dir / f"{image_path.stem}_mask_{name}.png",
            mask
        )

        save_image(
            output_dir / f"{image_path.stem}_overlay_{name}.png",
            overlay
        )

        foreground_ratio = np.mean(mask > 0) * 100

        print(f"\nChế độ: {name}")
        print(f"Tỷ lệ pixel foreground: {foreground_ratio:.2f}%")

    summary = [
        f"Image: {image_path.name}",
        f"Image size: {image.shape[1]} x {image.shape[0]}",
        f"Otsu threshold: {threshold:.2f}",
        f"Gaussian blur: {blur}",
        f"Polarity: {polarity}",
        f"Bright foreground: {np.mean(mask_bright > 0) * 100:.2f}%",
        f"Dark foreground: {np.mean(mask_dark > 0) * 100:.2f}%"
    ]

    (output_dir / "summary.txt").write_text(
        "\n".join(summary),
        encoding="utf-8"
    )

    print("\nĐã chạy Otsu thành công!")
    print(f"Ngưỡng Otsu: {threshold:.2f}")
    print(f"Kết quả được lưu tại: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Baseline phân vùng lỗi bề mặt bằng Otsu"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Đường dẫn ảnh đầu vào"
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/otsu",
        help="Thư mục lưu kết quả"
    )

    parser.add_argument(
        "--polarity",
        choices=["bright", "dark", "both"],
        default="both",
        help="Chọn vùng sáng, vùng tối hoặc cả hai"
    )

    parser.add_argument(
        "--blur",
        type=int,
        default=0,
        help="Gaussian Blur: 0 để tắt, hoặc số lẻ như 3, 5"
    )

    args = parser.parse_args()

    try:
        run_otsu(
            args.image,
            args.output_dir,
            args.polarity,
            args.blur
        )
    except (FileNotFoundError, ValueError, IOError) as error:
        parser.exit(1, f"Lỗi: {error}\n")


if __name__ == "__main__":
    main()
