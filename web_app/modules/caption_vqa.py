
"""
Industrial Surface Defect Captioning and Visual Question Answering.

Primary:
    Industrial-aware caption generation from YOLOv8 and U-Net.

Optional AI:
    BLIP image captioning and BLIP VQA.

Fallback:
    Generates reliable descriptions and answers using actual
    YOLOv8 detections and U-Net segmentation statistics.

Important:
    Generic BLIP captions are not trusted as industrial defect labels.
"""

from collections import Counter
from functools import lru_cache

import torch
from PIL import Image


CAPTION_MODEL_NAME = "Salesforce/blip-image-captioning-base"
VQA_MODEL_NAME = "Salesforce/blip-vqa-base"


# =====================================================
# 1. DEVICE
# =====================================================

def _get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# =====================================================
# 2. LOAD BLIP MODELS
# =====================================================

@lru_cache(maxsize=1)
def _load_caption_model():

    from transformers import (
        BlipProcessor,
        BlipForConditionalGeneration
    )

    device = _get_device()

    processor = BlipProcessor.from_pretrained(
        CAPTION_MODEL_NAME
    )

    model = BlipForConditionalGeneration.from_pretrained(
        CAPTION_MODEL_NAME
    ).to(device)

    model.eval()

    return processor, model, device


@lru_cache(maxsize=1)
def _load_vqa_model():

    from transformers import (
        BlipProcessor,
        BlipForQuestionAnswering
    )

    device = _get_device()

    processor = BlipProcessor.from_pretrained(
        VQA_MODEL_NAME
    )

    model = BlipForQuestionAnswering.from_pretrained(
        VQA_MODEL_NAME
    ).to(device)

    model.eval()

    return processor, model, device


# =====================================================
# 3. IMAGE NORMALIZATION
# =====================================================

def _normalise_image(image):

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    return image.convert("RGB")


# =====================================================
# 4. CLASS NAME TRANSLATION
# =====================================================

CLASS_TRANSLATIONS = {

    "in": "lỗi tạp chất (Inclusion)",
    "inclusion": "lỗi tạp chất (Inclusion)",

    "pa": "lỗi rỗ bề mặt (Patches)",
    "patches": "lỗi rỗ bề mặt (Patches)",
    "patch": "lỗi rỗ bề mặt (Patches)",

    "sc": "lỗi vết xước (Scratches)",
    "scratch": "lỗi vết xước (Scratches)",
    "scratches": "lỗi vết xước (Scratches)",

    "background": "vùng nền"
}


def _translate_class(class_name):

    key = str(class_name).strip().lower()

    return CLASS_TRANSLATIONS.get(
        key,
        str(class_name)
    )


# =====================================================
# 5. YOLO ANALYSIS
# =====================================================

def _analyse_yolo(yolo_detections):

    if yolo_detections is None:
        return {
            "available": False,
            "total": None,
            "classes": {},
            "details": [],
            "summary": "YOLOv8 chưa được chạy."
        }

    counts = Counter()
    details = []

    for item in yolo_detections:

        class_name = str(
            item.get(
                "class_name",
                item.get("class_id", "Unknown")
            )
        )

        counts[class_name] += 1

        details.append({
            "class_name": class_name,
            "confidence": float(
                item.get("confidence", 0)
            ),
            "bbox": [
                item.get("x1"),
                item.get("y1"),
                item.get("x2"),
                item.get("y2")
            ]
        })

    total = len(yolo_detections)

    if total == 0:

        summary = (
            "YOLOv8 không phát hiện đối tượng nào "
            "vượt ngưỡng confidence đã thiết lập."
        )

    else:

        class_text = []

        for name, number in counts.items():

            translated = _translate_class(name)

            class_text.append(
                f"{translated}: {number} vùng"
            )

        summary = (
            f"YOLOv8 phát hiện tổng cộng {total} vùng lỗi. "
            + "; ".join(class_text)
            + "."
        )

    return {
        "available": True,
        "total": total,
        "classes": dict(counts),
        "details": details,
        "summary": summary
    }


# =====================================================
# 6. U-NET ANALYSIS
# =====================================================

def _analyse_unet(unet_statistics):

    if unet_statistics is None:

        return {
            "available": False,
            "classes": {},
            "defect_percentage": None,
            "summary": "U-Net chưa được chạy."
        }

    classes = {}
    defect_percentage = 0.0

    for class_name, values in unet_statistics.items():

        pixels = int(values.get("pixels", 0))

        percentage = float(
            values.get("percentage", 0)
        )

        classes[class_name] = {
            "pixels": pixels,
            "percentage": percentage
        }

        if str(class_name).lower() != "background":

            defect_percentage += percentage

    defect_classes = [

        (name, values["percentage"])

        for name, values in classes.items()

        if (
            str(name).lower() != "background"
            and values["percentage"] > 0
        )
    ]

    defect_classes.sort(
        key=lambda item: item[1],
        reverse=True
    )

    if not defect_classes:

        summary = (
            "U-Net không ghi nhận pixel thuộc các lớp lỗi "
            "khác Background."
        )

    else:

        descriptions = []

        for name, percentage in defect_classes:

            translated = _translate_class(name)

            descriptions.append(
                f"{translated} chiếm {percentage:.2f}%"
            )

        summary = (
            "Kết quả phân vùng U-Net: "
            + "; ".join(descriptions)
            + f". Tổng tỷ lệ pixel lỗi: {defect_percentage:.2f}%."
        )

    return {
        "available": True,
        "classes": classes,
        "defect_percentage": round(
            defect_percentage, 2
        ),
        "summary": summary
    }


# =====================================================
# 7. INDUSTRIAL CAPTION GENERATION
# =====================================================

def _generate_industrial_caption(
    yolo_detections,
    unet_statistics
):

    yolo = _analyse_yolo(yolo_detections)

    unet = _analyse_unet(unet_statistics)

    parts = []

    parts.append(
        "Phân tích ảnh bề mặt công nghiệp."
    )

    if not yolo["available"] and not unet["available"]:

        return (
            "Chưa có kết quả phân tích từ YOLOv8 hoặc U-Net. "
            "Vui lòng chạy ít nhất một mô hình để tạo mô tả "
            "chuyên ngành."
        )

    if yolo["available"]:

        parts.append(yolo["summary"])

    if unet["available"]:

        parts.append(unet["summary"])

    if yolo["available"] and unet["available"]:

        parts.append(
            "Hai mô hình đã được sử dụng để phân tích "
            "cùng một ảnh đầu vào."
        )

    return " ".join(parts)


# =====================================================
# 8. INDUSTRIAL QUESTION ANSWERING
# =====================================================

def _fallback_vqa(
    question,
    yolo_detections,
    unet_statistics
):

    q = str(question).lower().strip()

    yolo = _analyse_yolo(yolo_detections)

    unet = _analyse_unet(unet_statistics)

    # ---------------------------------
    # Count defects
    # ---------------------------------

    count_keywords = [
        "bao nhiêu",
        "số lượng",
        "đếm",
        "how many",
        "number of"
    ]

    if any(key in q for key in count_keywords):

        if not yolo["available"]:

            return (
                "Chưa có dữ liệu YOLOv8 để xác định "
                "số lượng vùng lỗi."
            )

        return (
            f"YOLOv8 phát hiện {yolo['total']} vùng lỗi "
            "vượt ngưỡng confidence."
        )

    # ---------------------------------
    # Defect types
    # ---------------------------------

    type_keywords = [
        "loại lỗi",
        "lỗi gì",
        "loại khuyết tật",
        "phân loại",
        "what defect",
        "which defect",
        "defect type",
        "class"
    ]

    if any(key in q for key in type_keywords):

        answers = []

        if yolo["available"]:

            if yolo["classes"]:

                names = []

                for name, count in yolo["classes"].items():

                    names.append(
                        f"{_translate_class(name)} ({count} vùng)"
                    )

                answers.append(
                    "YOLOv8: " + ", ".join(names)
                )

            else:

                answers.append(
                    "YOLOv8 không phát hiện vùng lỗi."
                )

        if unet["available"]:

            answers.append(
                "U-Net: " + unet["summary"]
            )

        if not answers:

            return (
                "Chưa có kết quả YOLOv8 hoặc U-Net "
                "để xác định loại lỗi."
            )

        return " ".join(answers)

    # ---------------------------------
    # Percentage
    # ---------------------------------

    percentage_keywords = [
        "phần trăm",
        "tỷ lệ",
        "chiếm bao nhiêu",
        "percentage",
        "percent",
        "%"
    ]

    if any(key in q for key in percentage_keywords):

        if not unet["available"]:

            return (
                "Chưa có thống kê U-Net để xác định "
                "tỷ lệ pixel của các lớp lỗi."
            )

        for name, values in unet["classes"].items():

            if str(name).lower() in q:

                return (
                    f"Lớp {_translate_class(name)} chiếm "
                    f"{values['percentage']:.2f}% "
                    "tổng số pixel của ảnh."
                )

        return (
            f"Tổng tỷ lệ pixel lỗi theo U-Net là "
            f"{unet['defect_percentage']:.2f}%."
        )

    # ---------------------------------
    # YOLO questions
    # ---------------------------------

    if any(key in q for key in [
        "yolo",
        "bounding box",
        "confidence",
        "phát hiện",
        "detection"
    ]):

        return yolo["summary"]

    # ---------------------------------
    # U-Net questions
    # ---------------------------------

    if any(key in q for key in [
        "unet",
        "u-net",
        "phân vùng",
        "phân đoạn",
        "segmentation",
        "mask"
    ]):

        return unet["summary"]

    # ---------------------------------
    # General question
    # ---------------------------------

    return _generate_industrial_caption(
        yolo_detections,
        unet_statistics
    )


# =====================================================
# 9. RUN CAPTIONING
# =====================================================

def run_captioning(
    image,
    yolo_detections=None,
    unet_statistics=None
):
    """
    Industrial-aware image captioning.

    Returns:
        {
            "text": str,
            "source": str,
            "error": str or None
        }
    """

    image = _normalise_image(image)

    # Industrial results are the primary source.
    # BLIP is optional and must not override defect labels.

    industrial_caption = _generate_industrial_caption(
        yolo_detections,
        unet_statistics
    )

    if (
        yolo_detections is not None
        or unet_statistics is not None
    ):

        return {
            "text": industrial_caption,
            "source": "YOLOv8 + U-Net Analysis",
            "error": None
        }

    # No model results: attempt generic BLIP.
    try:

        processor, model, device = _load_caption_model()

        inputs = processor(
            images=image,
            return_tensors="pt"
        ).to(device)

        with torch.inference_mode():

            output = model.generate(
                **inputs,
                max_new_tokens=60
            )

        caption = processor.decode(
            output[0],
            skip_special_tokens=True
        ).strip()

        if not caption:

            raise RuntimeError(
                "BLIP trả về mô tả rỗng."
            )

        return {
            "text": (
                "Mô tả hình ảnh tổng quát từ BLIP: "
                + caption
                + ". Lưu ý: Đây không phải kết quả "
                "nhận diện lỗi công nghiệp."
            ),
            "source": "BLIP (General Caption)",
            "error": None
        }

    except Exception as error:

        return {
            "text": industrial_caption,
            "source": "Fallback",
            "error": str(error)
        }


# =====================================================
# 10. RUN VISUAL QUESTION ANSWERING
# =====================================================

def run_vqa(
    image,
    question,
    yolo_detections=None,
    unet_statistics=None
):
    """
    Industrial Visual Question Answering.

    Answers questions using actual YOLOv8 and U-Net
    results. BLIP is only used when no analysis results
    are available.
    """

    image = _normalise_image(image)

    question = str(question).strip()

    if not question:

        return {
            "text": "Vui lòng nhập câu hỏi.",
            "source": "Input validation",
            "error": None
        }

    # Use verified industrial analysis first.
    if (
        yolo_detections is not None
        or unet_statistics is not None
    ):

        return {
            "text": _fallback_vqa(
                question,
                yolo_detections,
                unet_statistics
            ),
            "source": "Industrial Analysis",
            "error": None
        }

    # If no industrial model results exist,
    # try generic BLIP VQA.
    try:

        processor, model, device = _load_vqa_model()

        inputs = processor(
            images=image,
            text=question,
            return_tensors="pt"
        ).to(device)

        with torch.inference_mode():

            output = model.generate(
                **inputs,
                max_new_tokens=40
            )

        answer = processor.decode(
            output[0],
            skip_special_tokens=True
        ).strip()

        if not answer:

            raise RuntimeError(
                "BLIP VQA trả về câu trả lời rỗng."
            )

        return {
            "text": answer,
            "source": "BLIP (General VQA)",
            "error": None
        }

    except Exception as error:

        return {
            "text": (
                "Chưa có kết quả YOLOv8 hoặc U-Net để "
                "trả lời câu hỏi chuyên ngành. "
                "Vui lòng chạy mô hình kiểm tra trước."
            ),
            "source": "Fallback",
            "error": str(error)
        }
