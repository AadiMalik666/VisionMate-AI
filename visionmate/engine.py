"""VisionMate: joins all modules behind a few simple methods.

Models load the first time they are needed, so the app starts quickly.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import questions, scene, spatial
from .camera import Camera
from .config import Settings
from .detector import Detection, draw
from .history import History
from .speech import Speaker


@dataclass
class Analysis:
    frame: np.ndarray
    detections: list[Detection]
    depth: np.ndarray | None = None
    unknown_ahead: bool = False
    caption: str = ""
    description: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def annotated(self) -> np.ndarray:
        return draw(self.frame, self.detections)


class VisionMate:
    def __init__(self, settings: Settings | None = None, history: History | None = None):
        self.settings = settings or Settings()
        self.history = history or History()
        self._models: dict[str, object] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(2, thread_name_prefix="depth")

    def preload(self, *names: str) -> None:
        """Load models in the background, so the first use is quick too."""
        def work():
            for name in names:
                try:
                    self._get(name)
                except Exception as exc:  # reported again when the feature is used
                    print(f"Could not load {name}: {exc}")

        threading.Thread(target=work, name="preload", daemon=True).start()

    def _get(self, name: str):
        if name in self._models:
            return self._models[name]
        with self._lock:
            lock = self._locks.setdefault(name, threading.Lock())
        with lock:  # one lock per model: a slow one must not stop the live view
            if name not in self._models:
                self._models[name] = self._build(name)
            return self._models[name]

    def _build(self, name: str):
        if name == "detector":
            from .detector import ObjectDetector as cls
        elif name == "depth":
            from .spatial import DepthEstimator as cls
        elif name == "captioner":
            from .captioner import ImageCaptioner as cls
        elif name == "vqa":
            from .captioner import VisualQA as cls
        elif name == "ocr":
            from .ocr import TextReader as cls
        elif name == "currency":
            from .currency import CurrencyRecognizer as cls
        elif name == "recognizer":
            from .listener import SpeechRecognizer as cls
        else:
            raise KeyError(name)
        return cls(self.settings)

    @property
    def vocabulary(self) -> set[str]:
        from .detector import OPENIMAGES_CLASSES, SPOKEN_NAMES

        names = {SPOKEN_NAMES.get(n, n) for n in self._get("detector").names.values()}
        return names | set(OPENIMAGES_CLASSES.values())

    # ---- seeing ---------------------------------------------------------
    def analyse(self, frame: np.ndarray, with_caption: bool = False,
                with_depth: bool = True) -> Analysis:
        times = {}

        def timed(name, fn):
            start = time.perf_counter()
            value = fn()
            times[name] = (time.perf_counter() - start) * 1000
            return value

        detector = self._get("detector")
        depth_job = None
        if with_depth:  # at the same time: YOLO uses the graphics chip, MiDaS the processor
            estimator = self._get("depth")
            depth_job = self._pool.submit(timed, "depth", lambda: estimator.estimate(frame))
        detections = timed("detection", lambda: detector.detect(frame))
        depth = depth_job.result() if depth_job else None
        spatial.locate(detections, frame.shape, self.settings, depth)
        unknown = spatial.unknown_obstacle(depth, detections)
        caption = ""
        if with_caption:
            captioner = self._get("captioner")
            caption = timed("caption", lambda: captioner.caption(frame))
        text = (scene.combine if with_caption else lambda _c, *a: scene.describe(*a))(
            caption, detections, unknown, self.settings.max_objects_spoken)
        return Analysis(frame, detections, depth, unknown, caption, text, times)

    def describe_scene(self, frame: np.ndarray) -> Analysis:
        result = self.analyse(frame, with_caption=True)
        self.history.add("description", result.description, detections=result.detections)
        return result

    def read_text(self, frame: np.ndarray) -> str:
        lines = self._get("ocr").read_lines(frame)
        text = f"The text says: {'. '.join(lines)}." if lines else (
            "I could not find readable text. Try moving closer and holding still.")
        self.history.add("text", text)
        return text

    def identify_currency(self, frame: np.ndarray) -> str:
        text = self._get("currency").recognise(frame).sentence()
        self.history.add("currency", text)
        return text

    # ---- asking ---------------------------------------------------------
    def ask(self, frame: np.ndarray, question: str) -> str:
        intent = questions.parse(question, self.vocabulary)
        detections: list[Detection] = []
        if intent.kind == "stop":
            return ""
        if intent.kind == "help":
            return questions.HELP
        if intent.kind == "repeat":
            last = self.history.recent(1)
            return last[0]["response"] if last else "I have not said anything yet."
        if intent.kind == "read":
            return self.read_text(frame)
        if intent.kind == "currency":
            return self.identify_currency(frame)
        if intent.kind == "describe":
            result = self.analyse(frame, with_caption=True)
            answer, detections = result.description, result.detections
        elif intent.kind == "vqa":
            raw = self._get("vqa").answer(frame, question)
            answer = f"I think the answer is: {raw}." if raw else "I am not sure."
        else:
            result = self.analyse(frame)
            detections = result.detections
            answer = questions.answer_from_detections(intent, detections, result.unknown_ahead)
        self.history.add("question", answer, question=question, detections=detections)
        return answer

    def transcribe(self, audio) -> str:
        return self._get("recognizer").transcribe(audio)


class Announcer:
    """Decides when a live description is worth speaking."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._last_time = 0.0
        self._last_scene: frozenset | None = None
        self._last_alert = ""
        self._last_alert_time = 0.0
        self._candidate: frozenset | None = None

    def decide(self, result: Analysis, now: float,
               speaking: bool = False) -> tuple[str, bool] | None:
        """(text, urgent), or None to stay quiet.

        While something is still being spoken only a warning may interrupt it. Other news
        waits, and is not counted as already said.
        """
        seen = scene.signature(result.detections)
        stable = seen == self._candidate  # two frames in a row, so flicker is ignored
        self._candidate = seen
        if not stable:
            return None

        alerts = scene.warnings(result.detections, result.unknown_ahead)
        if alerts and (alerts[0] != self._last_alert
                       or now - self._last_alert_time > self.settings.repeat_after_seconds):
            self._last_alert, self._last_alert_time = alerts[0], now
            self._last_time, self._last_scene = now, seen
            return result.description, True
        if speaking or not result.detections:
            return None
        waited = now - self._last_time
        if (seen != self._last_scene and waited >= self.settings.min_gap_seconds) or (
                waited >= self.settings.repeat_after_seconds * 2):
            self._last_time, self._last_scene = now, seen
            return result.description, False
        return None


class LiveSession:
    """Camera + analysis loop in the background, speaking when the scene changes."""

    def __init__(self, mate: VisionMate, speaker: Speaker, source: int | str = 0,
                 announce: bool = True):
        self.mate, self.speaker, self.announce = mate, speaker, announce
        self.camera = Camera(source)
        self.latest: Analysis | None = None
        self.last_spoken = ""
        self.fps = 0.0
        self.error: str | None = None
        self._announcer = Announcer(mate.settings)
        self._paused = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="live", daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        return self._running and self._thread.is_alive()

    def pause(self) -> None:
        """Stay quiet, and leave the processor to the question being answered."""
        self._paused += 1

    def resume(self) -> None:
        self._paused = max(0, self._paused - 1)

    def _loop(self) -> None:
        try:
            self.camera.wait_for_frame()
            while self._running and not self.camera.finished:
                if self._paused:
                    time.sleep(0.05)
                    continue
                start = time.time()
                self.latest = result = self.mate.analyse(self.camera.read())
                if self.announce and not self._paused:  # may have changed meanwhile
                    decision = self._announcer.decide(result, start, self.speaker.busy)
                    if decision:
                        self.last_spoken = decision[0]
                        self.speaker.say(*decision)
                        self.mate.history.add(
                            "warning" if decision[1] else "live", decision[0],
                            detections=result.detections)
                took = time.time() - start
                self.fps = 0.8 * self.fps + 0.2 / max(took, 1e-3) if self.fps else 1 / max(took, 1e-3)
                time.sleep(0.01)
        except Exception as exc:
            self.error = str(exc)
        finally:
            self._running = False
            self.camera.close()

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=10)
