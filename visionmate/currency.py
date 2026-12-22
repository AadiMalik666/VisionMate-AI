"""Banknote recognition.

A MobileNetV2 CNN (Microsoft BankNote-Net encoder) turns the photo into 256 numbers and
our own small neural network, trained by scripts/train_currency.py, names the note.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Settings

CURRENCY_NAMES = {
    "PKR": "Pakistani rupee", "INR": "Indian rupee", "USD": "US dollar", "EUR": "euro",
    "GBP": "British pound", "AUD": "Australian dollar", "CAD": "Canadian dollar",
    "SGD": "Singapore dollar", "NZD": "New Zealand dollar", "JPY": "Japanese yen",
    "TRY": "Turkish lira", "MYR": "Malaysian ringgit", "IDR": "Indonesian rupiah",
    "PHP": "Philippine peso", "BRL": "Brazilian real", "MXN": "Mexican peso",
    "NNR": "Nepalese rupee",
}


@dataclass
class NoteResult:
    recognised: bool
    currency: str = ""
    value: str = ""
    confidence: float = 0.0

    def sentence(self) -> str:
        if not self.recognised:
            return ("I could not recognise a banknote. Hold one note flat, "
                    "filling most of the camera view, and try again.")
        name = CURRENCY_NAMES.get(self.currency, self.currency)
        return f"This appears to be a {self.value} {name} note."


def center_square(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return frame[y:y + s, x:x + s]


class CurrencyRecognizer:
    def __init__(self, settings: Settings):
        import onnxruntime as ort

        self.settings = settings
        self._session = ort.InferenceSession(
            str(settings.banknote_encoder), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        with np.load(settings.banknote_head, allow_pickle=False) as f:
            self._h = {k: f[k] for k in f.files}
        self.labels = [str(x) for x in self._h["labels"]]  # e.g. "PKR_500"
        self._lock = threading.Lock()

    def embed(self, frame: np.ndarray) -> np.ndarray:
        """One embedding for a BGR image."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        with self._lock:
            return self._session.run(None, {self._input: rgb[None]})[0][0]

    def classify(self, embedding: np.ndarray) -> NoteResult:
        h = self._h
        x = (embedding - h["mean"]) / h["std"]
        logits = np.maximum(x @ h["w1"] + h["b1"], 0) @ h["w2"] + h["b2"]
        possible = (*self.settings.currencies, "NONE")  # NONE = no banknote in the picture
        allowed = np.array([l.split("_")[0] in possible for l in self.labels])
        logits = np.where(allowed, logits, -np.inf)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        best = int(p.argmax())
        # Not a banknote at all: far away from every example of that note.
        unit = embedding / (np.linalg.norm(embedding) + 1e-9)
        similarity = float(unit @ h["centroids"][best])
        currency, value = self.labels[best].split("_")
        ok = currency != "NONE" and p[best] >= float(h["min_prob"]) and similarity >= float(h["min_similarity"][best])
        return NoteResult(bool(ok), currency, value, float(p[best]))

    def recognise(self, frame: np.ndarray) -> NoteResult:
        """Try the whole picture and its middle; keep the more certain answer."""
        results = [self.classify(self.embed(f)) for f in (frame, center_square(frame))]
        return max(results, key=lambda r: (r.recognised, r.confidence))
