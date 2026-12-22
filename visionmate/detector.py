"""Object detection with two YOLO models.

* YOLO11n trained on COCO: people and 79 everyday objects, accurate and fast.
* YOLOv8m trained on Open Images V7: used only for indoor-navigation classes that
  COCO does not contain, most importantly doors and stairs.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .config import MODELS_DIR, Settings

# Open Images class -> the word we speak. Everything else from that model is ignored.
OPENIMAGES_CLASSES = {
    "Door": "door",
    "Stairs": "stairs",
    "Window": "window",
    "Table": "table",
    "Coffee table": "table",
    "Desk": "desk",
    "Cupboard": "cupboard",
    "Drawer": "drawer",
    "Waste container": "waste bin",
    "Wheelchair": "wheelchair",
    "Street light": "street light",
    "Tree": "tree",
}

# COCO names that sound odd when spoken.
SPOKEN_NAMES = {
    "tv": "screen",
    "couch": "sofa",
    "dining table": "table",
    "potted plant": "plant",
    "cell phone": "mobile phone",
}

# Overlapping boxes of these are the same physical thing.
SAME_THING = [{"table", "desk"}, {"cupboard", "drawer"}]


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    position: str = ""                      # left / center / right
    proximity: str = ""                     # close / near / far
    distance_m: float | None = None
    nearness: float | None = None           # MiDaS, 0 = farthest, 1 = nearest

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def as_dict(self) -> dict:
        return {
            "object": self.label,
            "confidence": round(self.confidence, 2),
            "position": self.position,
            "proximity": self.proximity,
            "approx_distance_m": self.distance_m,
            "box": [round(v) for v in self.box],
        }


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_detections(primary: list[Detection], extra: list[Detection]) -> list[Detection]:
    """Add `extra` detections unless `primary` already has the same thing there."""
    merged = list(primary)
    for cand in extra:
        duplicate = any(
            iou(cand.box, kept.box) > 0.45
            and (
                cand.label == kept.label
                or any({cand.label, kept.label} <= group for group in SAME_THING)
            )
            for kept in merged
        )
        if not duplicate:
            merged.append(cand)
    return merged


def _cache_compiled_models(openvino) -> None:
    """Preparing YOLO for Intel graphics takes about 20 s, so keep the result on disk.

    Ultralytics has no setting for this; it creates its own openvino.Core, which is
    therefore replaced by one that has the cache folder switched on.
    """
    if getattr(openvino.Core, "_visionmate", False):
        return
    original = openvino.Core

    class CachedCore(original):
        _visionmate = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_property({"CACHE_DIR": str(MODELS_DIR / "openvino_cache")})

    openvino.Core = CachedCore


class ObjectDetector:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._coco, self.device = self._load(settings.coco_weights)
        self.names = dict(self._coco.names)
        self._oiv7, _ = self._load(settings.openimages_weights)
        self._oiv7_ids = [i for i, n in self._oiv7.names.items() if n in OPENIMAGES_CLASSES]

    def _load(self, weights):
        """Fastest version this computer can run: Intel graphics, else the processor."""
        from ultralytics import YOLO
        from ultralytics import settings as yolo_settings

        if yolo_settings["sync"]:  # no usage statistics to Ultralytics
            yolo_settings.update({"sync": False})
        size = self.settings.image_size
        blank = np.zeros((size, size, 3), np.uint8)
        try:
            import openvino

            _cache_compiled_models(openvino)
            folder = weights.with_name(weights.stem + "_openvino_model")
            if not (folder / f"{weights.stem}.xml").exists():
                YOLO(str(weights)).export(format="openvino", imgsz=size, dynamic=False)
            has_gpu = any(d.startswith("GPU") for d in openvino.Core().available_devices)
            for device in ("xpu", "cpu") if has_gpu else ("cpu",):
                try:
                    model = YOLO(str(folder), task="detect")
                    model.predict(blank, imgsz=size, device=device, verbose=False)
                    return model, device
                except Exception as exc:
                    print(f"YOLO could not start on {device}: {exc}")
        except Exception as exc:
            print(f"OpenVINO is not available, using PyTorch: {exc}")
        return YOLO(str(weights)), "cpu"

    def _run(self, model, frame, conf, names, classes=None) -> list[Detection]:
        result = model.predict(
            frame, conf=conf, imgsz=self.settings.image_size, classes=classes,
            device=self.device, verbose=False
        )[0]
        found = []
        for box, score, cls in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
        ):
            raw = result.names[int(cls)]
            found.append(Detection(names.get(raw, raw), float(score), tuple(box)))
        return found

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect objects in a BGR image, most confident first."""
        with self._lock:
            found = self._run(self._coco, frame, self.settings.confidence, SPOKEN_NAMES)
            if self.settings.use_openimages:
                extra = self._run(
                    self._oiv7, frame, self.settings.door_stairs_confidence,
                    OPENIMAGES_CLASSES, self._oiv7_ids,
                )
                # Missing a door or stairs is worse than missing a window or a table.
                extra = [d for d in extra if d.label in ("door", "stairs")
                         or d.confidence >= self.settings.openimages_confidence]
                found = merge_detections(found, sorted(extra, key=lambda d: -d.confidence))
        return sorted(found, key=lambda d: -d.confidence)


_COLOURS = {"close": (60, 60, 235), "near": (0, 165, 255), "far": (90, 190, 90)}


def draw(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Copy of the frame with labelled boxes, coloured by how close things are."""
    out = frame.copy()
    scale = max(0.5, min(out.shape[:2]) / 900)
    thick = max(1, round(scale * 2))
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        colour = _COLOURS.get(d.proximity, (200, 160, 60))
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick + 1)
        text = f"{d.label} {d.confidence:.0%}"
        if d.distance_m:
            text += f" ~{d.distance_m:g}m"
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        top = max(0, y1 - h - base - 4)
        cv2.rectangle(out, (x1, top), (x1 + w + 6, top + h + base + 4), colour, -1)
        cv2.putText(out, text, (x1 + 3, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out
