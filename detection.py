"""YOLO inference helpers for RoadSight AI."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import streamlit as st
from ultralytics import YOLO


MODEL_PATH = Path(__file__).parent / "runs/detect/runs/roadsight_training/weights/best.pt"


@st.cache_resource(show_spinner="Loading the trained RoadSight model…")
def load_model(model_path: str = str(MODEL_PATH)) -> YOLO:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found: {path}")
    return YOLO(str(path))


class DetectionBox:
    """Small adapter matching the Ultralytics box attributes used by the app."""
    def __init__(self, xyxy, confidence, class_id=0):
        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.conf = torch.tensor([confidence], dtype=torch.float32)
        self.cls = torch.tensor([class_id], dtype=torch.float32)


class DetectionBoxes(list):
    @property
    def xyxy(self):
        return torch.stack([box.xyxy[0] for box in self]) if self else torch.empty((0, 4))

    @property
    def conf(self):
        return torch.stack([box.conf[0] for box in self]) if self else torch.empty((0,))


class CombinedResult:
    def __init__(self, boxes, image_rgb):
        self.boxes = DetectionBoxes(boxes)
        self._image = image_rgb

    def plot(self):
        image = self._image.copy()
        for box in self.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            score = float(box.conf[0])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 80), 2)
            cv2.putText(image, f"pothole {score:.2f}", (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 80), 2)
        return image[:, :, ::-1].copy()  # Ultralytics plot() returns BGR.


def _run(model, image, confidence, image_size, nms_iou=0.70):
    # The app contract is RGB (Pillow/Streamlit), while Ultralytics interprets
    # NumPy HWC inputs as OpenCV BGR and reverses the channels internally.
    # Convert at this boundary so inference sees the same RGB channel order as
    # the training and validation pipeline. Use a copy because a negative
    # stride view is not accepted by all torch/OpenCV paths.
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    predictions = model.predict(source=image_bgr, conf=confidence, iou=nms_iou, imgsz=image_size, verbose=False)
    if not predictions:
        raise RuntimeError("YOLO inference returned no result for the uploaded image")
    return predictions[0]


def _tiles(width, height, tile_size, overlap):
    step = max(1, int(tile_size * (1 - overlap)))
    xs = list(range(0, max(width - tile_size, 0) + 1, step))
    ys = list(range(0, max(height - tile_size, 0) + 1, step))
    if not xs or xs[-1] != max(0, width - tile_size): xs.append(max(0, width - tile_size))
    if not ys or ys[-1] != max(0, height - tile_size): ys.append(max(0, height - tile_size))
    return [(x, y, min(x + tile_size, width), min(y + tile_size, height)) for y in ys for x in xs]


def _tiled(model, image_rgb, confidence, image_size, overlap, nms_iou=0.70):
    height, width = image_rgb.shape[:2]
    tile_size = min(image_size, max(320, min(height, width)))
    candidates = []
    for x1, y1, x2, y2 in _tiles(width, height, tile_size, overlap):
        result = _run(model, image_rgb[y1:y2, x1:x2], confidence, image_size, nms_iou)
        if result.boxes is None: continue
        xyxy = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for coords, score, class_id in zip(xyxy, scores, classes):
            a, b, c, d = coords
            candidates.append([a + x1, b + y1, c + x1, d + y1, float(score), int(class_id)])
    kept = []
    for class_id in sorted({row[5] for row in candidates}):
        group = [row for row in candidates if row[5] == class_id]
        rects = [[r[0], r[1], max(0, r[2] - r[0]), max(0, r[3] - r[1])] for r in group]
        indices = cv2.dnn.NMSBoxes(rects, [r[4] for r in group], confidence, nms_iou)
        if len(indices): kept.extend(group[int(i)] for i in np.asarray(indices).reshape(-1))
    boxes = [DetectionBox(row[:4], row[4], row[5]) for row in kept]
    return CombinedResult(boxes, image_rgb)


def detect_potholes(model, image_rgb, confidence, image_size=640, method="Standard", tile_overlap=0.18, nms_iou=0.70):
    """Run standard, high-resolution, or overlapping tile inference."""
    if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.size == 0:
        raise ValueError("Cannot run inference on an empty image")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("Inference image must be a uint8 RGB array")
    if method == "Tiled":
        result = _tiled(model, image_rgb, confidence, image_size, tile_overlap, nms_iou)
    else:
        result = _run(model, image_rgb, confidence, image_size, nms_iou)
    return result, result.plot()[:, :, ::-1].copy()


def compare_inference(model, image_rgb, confidence, image_size, tile_overlap, nms_iou=0.70):
    """Return counts from standard, high-resolution, and tiled inference."""
    counts = {}
    for label, size, method in (("Standard", 640, "Standard"), ("High-resolution", image_size, "High-resolution"), ("Tiled", image_size, "Tiled")):
        result, _ = detect_potholes(model, image_rgb, confidence, size, method, tile_overlap, nms_iou)
        counts[label] = len(result.boxes) if result.boxes is not None else 0
    return counts
