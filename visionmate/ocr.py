"""Text reading with EasyOCR."""
from __future__ import annotations

import threading

import cv2
import numpy as np

from .config import MODELS_DIR, Settings


def reading_order(items: list[tuple[list, str, float]]) -> list[str]:
    """Group words into lines, top to bottom and left to right."""
    rows: list[dict] = []
    for points, text, _ in sorted(items, key=lambda i: sum(p[1] for p in i[0]) / 4):
        ys = [p[1] for p in points]
        middle, height = sum(ys) / 4, max(ys) - min(ys)
        left = min(p[0] for p in points)
        if rows and abs(middle - rows[-1]["y"]) < 0.5 * max(height, rows[-1]["h"]):
            rows[-1]["words"].append((left, text))
        else:
            rows.append({"y": middle, "h": height, "words": [(left, text)]})
    return [" ".join(t for _, t in sorted(r["words"])) for r in rows]


class TextReader:
    def __init__(self, settings: Settings):
        import easyocr

        folder = MODELS_DIR / "easyocr"
        folder.mkdir(exist_ok=True)
        self.settings = settings
        self._lock = threading.Lock()
        self._reader = easyocr.Reader(
            list(settings.ocr_languages), gpu=False, verbose=False,
            model_storage_directory=str(folder), user_network_directory=str(folder))

    def read_lines(self, frame: np.ndarray) -> list[str]:
        longest = max(frame.shape[:2])
        if longest < 900:  # small text is easier to read enlarged
            k = 900 / longest
            frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        with self._lock:
            # A smaller picture is twice as fast and enough for signs. Look again in full
            # detail only when something looks like text but is too small to read.
            for size in (960, 2560):
                boxes = self._reader.readtext(frame, canvas_size=size)
                found = [f for f in boxes if f[2] >= self.settings.ocr_confidence]
                if found or not boxes:
                    break
        return reading_order(found)
