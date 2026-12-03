import cv2
import numpy as np

def run_otsu(image, polarity="dark", blur=5):
    if hasattr(image, "convert"):
        image = np.array(image.convert("RGB"))
    if image is None:
        raise ValueError("Ảnh đầu vào không hợp lệ.")
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif image.ndim == 2:
        gray = image.copy()
    else:
        raise ValueError("Định dạng ảnh không được hỗ trợ.")
    if blur < 0 or (blur > 0 and blur % 2 == 0):
        raise ValueError("Blur phải bằng 0 hoặc số lẻ.")
    processed = cv2.GaussianBlur(gray, (blur, blur), 0) if blur else gray
    threshold, bright_mask = cv2.threshold(
        processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    dark_mask = cv2.bitwise_not(bright_mask)
    result = {"gray": gray, "threshold": float(threshold), "blur": blur}
    if polarity == "bright":
        result["mask"] = bright_mask
    elif polarity == "dark":
        result["mask"] = dark_mask
    elif polarity == "both":
        result["bright"], result["dark"] = bright_mask, dark_mask
    else:
        raise ValueError("Polarity không hợp lệ.")
    return result
