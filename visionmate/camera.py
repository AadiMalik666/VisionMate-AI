"""Camera input: a background reader that always holds the newest frame."""
from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np


class Camera:
    """Reads frames in a thread, so slow AI models never see stale images."""

    def __init__(self, source: int | str = 0, width: int = 1280, height: int = 720):
        self.source = source
        # DirectShow opens webcams much faster than the default on Windows.
        if isinstance(source, int) and sys.platform == "win32":
            self._cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(
                f"Could not open camera {source!r}. Check that it is connected, that "
                "no other app is using it, and that Windows Settings > Privacy > "
                "Camera allows desktop apps."
            )
        if isinstance(source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self._delay = 0.0
        else:  # play video files at their own speed
            self._delay = 1.0 / (self._cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._running = True
        self.finished = False
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        failures = 0
        while self._running:
            ok, frame = self._cap.read()
            if ok:
                failures = 0
                with self._lock:
                    self._frame = frame
            else:
                failures += 1
                if failures > 30 or not isinstance(self.source, int):
                    self.finished = True
                    break
                time.sleep(0.05)
            if self._delay:
                time.sleep(self._delay)
        self._cap.release()

    def read(self) -> np.ndarray | None:
        """Newest BGR frame, or None if nothing has arrived yet."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def wait_for_frame(self, timeout: float = 8.0) -> np.ndarray:
        end = time.time() + timeout
        while time.time() < end:
            frame = self.read()
            if frame is not None:
                return frame
            if self.finished:
                break
            time.sleep(0.03)
        raise RuntimeError("The camera opened but did not deliver any image.")

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=3)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
