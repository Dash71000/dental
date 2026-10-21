"""
inference.py — YOLOv8 inference module for dental caries detection.

Loads the model once and exposes a single predict() function.
Import this module from app.py; do not load the model inside the UI code.

Research prototype only. NOT a clinical diagnostic system.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

# Model is loaded lazily on first call to load_model() and reused thereafter.
_model = None
_model_path: str | None = None


def load_model(model_path: str) -> tuple[Any, str]:
    """
    Load (or reuse) the YOLOv8 model from *model_path*.

    Returns
    -------
    model : YOLO instance, or None if loading fails
    message : Human-readable status / error string
    """
    global _model, _model_path

    if _model is not None and _model_path == model_path:
        return _model, f"Model already loaded: {model_path}"

    path = Path(model_path)
    if not path.exists():
        return None, (
            f"Model file not found: {model_path}\n"
            "Train a model first with `python train.py`, or update MODEL_PATH in config.yaml."
        )

    try:
        from ultralytics import YOLO
        _model = YOLO(str(path))
        _model_path = model_path
        return _model, f"Model loaded: {path.name}"
    except Exception as exc:  # noqa: BLE001
        _model = None
        return None, f"Failed to load model: {exc}"


def predict(
    image: Image.Image,
    model_path: str,
    confidence_threshold: float = 0.5,
    imgsz: int = 640,
    class_names: list[str] | None = None,
) -> tuple[Image.Image | None, list[dict], float, str]:
    """
    Run inference on a PIL image.

    Parameters
    ----------
    image               : PIL.Image (RGB)
    model_path          : Path to best.pt weights file
    confidence_threshold: Filter detections below this confidence (0.0–1.0)
    imgsz               : Inference image size
    class_names         : List of class names, e.g. ['Caries', 'Tooth']

    Returns
    -------
    annotated_image : PIL.Image with bounding boxes drawn, or None on error
    predictions     : List of dicts: {class_id, class_name, confidence, box_xyxy}
    latency_ms      : Inference time in milliseconds
    status_message  : Human-readable status / error
    """
    if class_names is None:
        class_names = ["Caries", "Tooth"]

    model, msg = load_model(model_path)
    if model is None:
        return None, [], 0.0, msg

    # Convert PIL → numpy BGR for OpenCV annotation
    img_np = np.array(image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    try:
        t0 = time.perf_counter()
        results = model.predict(
            source=img_np,
            imgsz=imgsz,
            conf=confidence_threshold,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        return None, [], 0.0, f"Inference error: {exc}"

    # Parse detections
    predictions: list[dict] = []
    result = results[0]
    if result.boxes is not None and len(result.boxes) > 0:
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(boxes_xyxy, confidences, class_ids):
            name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
            predictions.append(
                {
                    "class_id": int(cls_id),
                    "class_name": name,
                    "confidence": float(conf),
                    "box_xyxy": [float(v) for v in box],
                }
            )

    # Draw bounding boxes
    annotated_bgr = _draw_boxes(img_bgr.copy(), predictions, class_names)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    annotated_image = Image.fromarray(annotated_rgb)

    status = f"Inference OK — {len(predictions)} detection(s) in {latency_ms:.1f} ms"
    return annotated_image, predictions, latency_ms, status


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# Colour palette per class (BGR)
_CLASS_COLOURS = [
    (0, 0, 255),    # Caries  → red
    (0, 200, 0),    # Tooth   → green
    (255, 165, 0),  # fallback
]


def _draw_boxes(
    img_bgr: np.ndarray,
    predictions: list[dict],
    class_names: list[str],
) -> np.ndarray:
    """Draw bounding boxes and labels on a BGR numpy array in-place."""
    for pred in predictions:
        x1, y1, x2, y2 = [int(v) for v in pred["box_xyxy"]]
        cls_id = pred["class_id"]
        colour = _CLASS_COLOURS[cls_id] if cls_id < len(_CLASS_COLOURS) else _CLASS_COLOURS[-1]
        label = f"{pred['class_name']} {pred['confidence']:.2f}"

        # Box
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), colour, 2)

        # Label background
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top_y = max(y1 - th - baseline - 2, 0)
        cv2.rectangle(img_bgr, (x1, top_y), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(
            img_bgr, label, (x1 + 2, y1 - baseline - 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return img_bgr
