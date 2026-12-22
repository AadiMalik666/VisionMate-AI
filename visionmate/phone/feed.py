"""The phone as a camera for the dashboard: its newest picture, result and answer."""
from __future__ import annotations

import threading
import time

import numpy as np

from ..engine import Analysis


class PhoneFeed:
    """One phone at a time. The web server fills it, the dashboard reads it."""

    CONNECTED_FOR = 15.0  # seconds without a picture; a spoken question can take this long

    def __init__(self):
        self.active = False  # False while the dashboard uses another camera
        self.latest: Analysis | None = None
        self.fps = 0.0
        self.last_spoken = ""
        self.last_answer: tuple[str, str] | None = None  # question, answer
        self._client = ""
        self._frame: np.ndarray | None = None
        self._frame_time = self._seen = self._result_time = 0.0
        self._working = self._paused = 0
        self._lock = threading.Lock()

    # ---- used by the web server -------------------------------------------
    def receive(self, client: str, frame: np.ndarray) -> str:
        """Keep the picture. Returns why it must not be analysed now, or ''."""
        now = time.time()
        with self._lock:
            if not self.active:
                return "laptop"
            if client != self._client:
                if self._connected(now):
                    return "other"
                self._client, self.latest, self.fps = client, None, 0.0
                self.last_spoken, self.last_answer = "", None
            self._frame, self._frame_time, self._seen = frame, now, now
            return "busy" if self._paused else ""

    def analysed(self, client: str, result: Analysis, spoken: str = "") -> None:
        now = time.time()
        with self._lock:
            if client != self._client:
                return
            gap, self._result_time = now - self._result_time, now
            if gap < 5:
                rate = 1 / max(gap, 1e-3)
                self.fps = 0.8 * self.fps + 0.2 * rate if self.fps else rate
            self.latest = result
            self.last_spoken = spoken or self.last_spoken

    def begin(self, client: str) -> bool:
        """A button was pressed on the phone; it sends no live pictures meanwhile."""
        with self._lock:
            if not self.active or client != self._client:
                return False
            self._working += 1
            return True

    def end(self, question: str = "", answer: str = "") -> None:
        with self._lock:
            self._working = max(0, self._working - 1)
            self._seen = time.time()
            if answer:
                self.last_answer = (question, answer)

    # ---- used by the dashboard --------------------------------------------
    def _connected(self, now: float) -> bool:
        return self._working > 0 or now - self._seen < self.CONNECTED_FOR

    @property
    def running(self) -> bool:
        with self._lock:
            return self.active and self._connected(time.time())

    @property
    def age(self) -> float:
        """Seconds since the last picture."""
        return time.time() - self._frame_time

    def pause(self) -> None:
        """Leave the processor to the question being answered."""
        with self._lock:
            self._paused += 1

    def resume(self) -> None:
        with self._lock:
            self._paused = max(0, self._paused - 1)

    def wait_for_frame(self, timeout: float = 8.0) -> np.ndarray:
        """A picture of now, never an old one."""
        start = time.time()
        while time.time() < start + timeout:
            with self._lock:
                if self._frame is not None and self._frame_time > start - 1.0:
                    return self._frame.copy()
            time.sleep(0.05)
        raise RuntimeError("The phone is not sending a picture. Keep its page open and its "
                           "screen on.")
