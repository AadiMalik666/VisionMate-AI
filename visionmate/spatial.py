"""Where things are: left/center/right, and roughly how close.

A single camera cannot measure distance, so two weak cues are combined:

1. Pinhole geometry. If an object's real height is roughly known and the whole object
   is visible, distance = real_height * focal_length / height_in_pixels.
2. MiDaS relative depth. It has no unit, but it tells which things are nearest.

The result is spoken as "close", "near" or "far", never as a guaranteed distance.
"""
from __future__ import annotations

import math
import threading

import cv2
import numpy as np

from .config import Settings
from .detector import Detection

# Typical real heights in metres, only for objects whose size varies little.
TYPICAL_HEIGHT_M = {
    "person": 1.65, "chair": 0.9, "door": 2.0, "bottle": 0.25, "cup": 0.10,
    "sofa": 0.85, "bed": 0.6, "refrigerator": 1.7, "laptop": 0.23, "bicycle": 1.05,
    "motorcycle": 1.1, "car": 1.5, "bus": 3.0, "truck": 3.0, "toilet": 0.75,
    "dog": 0.55, "cat": 0.3, "backpack": 0.45, "suitcase": 0.6, "stop sign": 0.75,
    "mobile phone": 0.15, "book": 0.22, "bench": 0.85, "wheelchair": 0.95,
}

CLOSE_M, NEAR_M = 1.5, 3.5


def horizontal_position(box, width: int) -> str:
    """Third of the image that holds the object's middle."""
    middle = (box[0] + box[2]) / 2 / width
    if middle < 1 / 3:
        return "left"
    if middle > 2 / 3:
        return "right"
    return "center"


def estimate_distance(label, box, width, height, fov_degrees) -> float | None:
    """Approximate metres, or None when the estimate would be meaningless."""
    real = TYPICAL_HEIGHT_M.get(label)
    pixels = box[3] - box[1]
    if real is None or pixels < 12:
        return None
    # Cut off by the image edge: the visible height is not the real height.
    if box[1] <= 3 or box[3] >= height - 3:
        return None
    # Wider than tall: probably only a hand or an arm is visible.
    if label == "person" and pixels < 1.1 * (box[2] - box[0]):
        return None
    # A sitting person is shorter than a standing one; a standing person is slim.
    if label == "person" and pixels < 1.6 * (box[2] - box[0]):
        real = 1.0
    # The angle belongs to the longer side; phones are often held upright.
    focal = (max(width, height) / 2) / math.tan(math.radians(fov_degrees) / 2)
    distance = real * focal / pixels
    return round(distance * 2) / 2 if distance >= 1 else round(distance, 1)


def classify_proximity(distance, nearness, area_ratio) -> str:
    if distance is not None:
        return "close" if distance <= CLOSE_M else "near" if distance <= NEAR_M else "far"
    if area_ratio > 0.30 or (area_ratio > 0.12 and (nearness or 0) > 0.70):
        return "close"
    if area_ratio > 0.06 or (nearness or 0) > 0.55:
        return "near"
    return "far"


def locate(detections: list[Detection], shape, settings: Settings, depth=None) -> list[Detection]:
    """Fill position, distance and proximity on every detection."""
    height, width = shape[:2]
    for d in detections:
        d.position = horizontal_position(d.box, width)
        d.distance_m = estimate_distance(
            d.label, d.box, width, height, settings.horizontal_fov_degrees)
        d.nearness = None
        if depth is not None:
            x1, y1, x2, y2 = d.box
            dx, dy = (x2 - x1) * 0.25, (y2 - y1) * 0.25  # middle of the box
            patch = depth[max(0, int(y1 + dy)):int(y2 - dy) + 1,
                          max(0, int(x1 + dx)):int(x2 - dx) + 1]
            if patch.size:
                d.nearness = float(np.median(patch))
        # Both cues disagree: the object is probably only partly visible.
        if d.distance_m and d.distance_m > NEAR_M and (d.nearness or 0) > 0.6:
            d.distance_m = None
        d.proximity = classify_proximity(d.distance_m, d.nearness, d.area / (width * height))
    return detections


def unknown_obstacle(depth, detections: list[Detection]) -> bool:
    """True when something fills the path ahead that YOLO has no name for."""
    if depth is None:
        return False
    h, w = depth.shape
    x1, x2, y1, y2 = int(w * 0.36), int(w * 0.64), int(h * 0.30), int(h * 0.62)
    zone = depth[y1:y2, x1:x2]
    if float((zone > 0.72).mean()) < 0.65:
        return False
    for d in detections:
        ox = max(0, min(d.box[2], x2) - max(d.box[0], x1))
        oy = max(0, min(d.box[3], y2) - max(d.box[1], y1))
        if ox * oy > 0.3 * (x2 - x1) * (y2 - y1):
            return False  # already named
    return True


class DepthEstimator:
    """MiDaS v2.1 small, run with ONNX Runtime."""

    def __init__(self, settings: Settings):
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            str(settings.midas_path), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self._lock = threading.Lock()

    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """Relative depth the size of the frame: 0 = farthest, 1 = nearest."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32)
        with self._lock:
            raw = self._session.run(None, {self._input: rgb.transpose(2, 0, 1)[None]})[0].squeeze()
        low, high = np.percentile(raw, (2, 98))
        norm = np.clip((raw - low) / max(high - low, 1e-6), 0, 1).astype(np.float32)
        return cv2.resize(norm, (frame.shape[1], frame.shape[0]))


def colourise(depth: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
