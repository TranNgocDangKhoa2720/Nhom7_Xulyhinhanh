
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from PIL import Image


# =====================================
# 1. MODEL ARCHITECTURE
# =====================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=4, base_c=16):
        super().__init__()

        c1 = base_c
        c2 = base_c * 2
        c3 = base_c * 4
        c4 = base_c * 8
        c5 = base_c * 16

        self.enc1 = DoubleConv(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConv(c1, c2)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = DoubleConv(c2, c3)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = DoubleConv(c3, c4)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(c4, c5)

        self.up4 = nn.ConvTranspose2d(c5, c4, 2, stride=2)
        self.dec4 = DoubleConv(c5, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = DoubleConv(c4, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = DoubleConv(c3, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = DoubleConv(c2, c1)

        self.out_conv = nn.Conv2d(c1, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.bottleneck(self.pool4(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)


# =====================================
# 2. CONFIGURATION
# =====================================

CLASS_NAMES = {
    0: "Background",
    1: "In",
    2: "Pa",
    3: "Sc",
}

CLASS_COLORS = {
    0: (0, 0, 0),
    1: (255, 0, 0),
    2: (0, 255, 0),
    3: (0, 0, 255),
}

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


# =====================================
# 3. LOAD MODEL
# =====================================

def load_unet_model(checkpoint_path):

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {checkpoint_path}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        str(checkpoint_path),
        map_location=device,
        weights_only=False
    )

    config = checkpoint.get("config", {})

    model = UNet(
        in_channels=3,
        num_classes=int(config.get("num_classes", 4)),
        base_c=int(config.get("base_c", 16))
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint
    )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    img_size = config.get("img_size", (640, 640))

    if isinstance(img_size, int):
        target_h = target_w = img_size
    else:
        target_h = int(img_size[0])
        target_w = int(img_size[1])

    mean = np.array(
        config.get("mean", DEFAULT_MEAN),
        dtype=np.float32
    ).reshape(1, 1, 3)

    std = np.array(
        config.get("std", DEFAULT_STD),
        dtype=np.float32
    ).reshape(1, 1, 3)

    return model, device, target_h, target_w, mean, std


# =====================================
# 4. PREPROCESS IMAGE
# =====================================

def preprocess_image(
    image,
    target_h,
    target_w,
    mean,
    std
):

    image = image.convert("RGB")

    original_size = image.size

    resized = image.resize(
        (target_w, target_h),
        Image.Resampling.BILINEAR
    )

    image_np = np.asarray(
        resized,
        dtype=np.float32
    ) / 255.0

    image_np = (image_np - mean) / std

    tensor = torch.from_numpy(
        image_np.transpose(2, 0, 1).copy()
    ).float().unsqueeze(0)

    return tensor, original_size


# =====================================
# 5. MASK TO RGB
# =====================================

def mask_to_rgb(mask):

    h, w = mask.shape

    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, color in CLASS_COLORS.items():
        rgb[mask == class_id] = color

    return rgb


# =====================================
# 6. RUN U-NET
# =====================================

def run_unet(image, checkpoint_path):

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))

    original = image.convert("RGB")

    (
        model,
        device,
        target_h,
        target_w,
        mean,
        std
    ) = load_unet_model(checkpoint_path)

    tensor, original_size = preprocess_image(
        original,
        target_h,
        target_w,
        mean,
        std
    )

    tensor = tensor.to(device)

    with torch.inference_mode():
        logits = model(tensor)

        prediction = torch.argmax(
            logits,
            dim=1
        ).squeeze(0).cpu().numpy().astype(np.uint8)

    # Resize prediction về kích thước ảnh gốc
    mask_image = Image.fromarray(prediction)

    mask_image = mask_image.resize(
        original_size,
        Image.Resampling.NEAREST
    )

    mask = np.asarray(
        mask_image,
        dtype=np.uint8
    )

    # Colored mask
    colored_mask = mask_to_rgb(mask)

    # Overlay
    original_np = np.asarray(
        original,
        dtype=np.float32
    )

    overlay = (
        0.6 * original_np
        + 0.4 * colored_mask.astype(np.float32)
    )

    overlay = np.clip(
        overlay, 0, 255
    ).astype(np.uint8)

    # Statistics
    total_pixels = mask.size

    statistics = {}

    for class_id, class_name in CLASS_NAMES.items():

        pixel_count = int(
            np.sum(mask == class_id)
        )

        percentage = (
            pixel_count / total_pixels * 100
        )

        statistics[class_name] = {
            "pixels": pixel_count,
            "percentage": round(percentage, 2)
        }

    return {
        "mask": mask,
        "colored_mask": Image.fromarray(colored_mask),
        "overlay": Image.fromarray(overlay),
        "statistics": statistics,
        "prediction": prediction
    }
