from pathlib import Path
import numpy as np
from PIL import Image

def run_yolo(image, model_path, confidence=0.25):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Chưa cài ultralytics") from exc

    model = YOLO(str(model_path))
    results = model.predict(source=image, conf=float(confidence), verbose=False)
    result = results[0]
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]
    detections = []
    names = result.names
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls.item())
            detections.append({
                "class_id": cls_id,
                "class_name": names.get(cls_id, str(cls_id)),
                "confidence": round(float(box.conf.item()), 4),
                "x1": round(float(box.xyxy[0][0].item()), 1),
                "y1": round(float(box.xyxy[0][1].item()), 1),
                "x2": round(float(box.xyxy[0][2].item()), 1),
                "y2": round(float(box.xyxy[0][3].item()), 1),
            })
    return Image.fromarray(annotated_rgb), detections
