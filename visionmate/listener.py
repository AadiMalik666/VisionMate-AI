"""Speech recognition with Whisper, running offline."""
from __future__ import annotations

import io
import threading
import time
import wave
from math import gcd

import numpy as np

from .config import MODELS_DIR, Settings

SAMPLE_RATE = 16000
_HINT = ("What is in front of me? Read the text. What is on my left? Describe the scene. "
         "How much money is this? Where is the door?")


def decode_wav(data: bytes) -> np.ndarray:
    """16-bit WAV bytes to the 16 kHz mono samples that Whisper expects."""
    from scipy.signal import resample_poly

    with wave.open(io.BytesIO(data)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("Only 16-bit WAV audio is supported.")
        rate, channels = w.getframerate(), w.getnchannels()
        samples = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    samples = samples.reshape(-1, channels).mean(axis=1) / 32768
    if rate != SAMPLE_RATE:
        k = gcd(rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // k, rate // k)
    return samples.astype(np.float32)


class SpeechRecognizer:
    def __init__(self, settings: Settings):
        from faster_whisper import WhisperModel

        options = dict(device="cpu", compute_type="int8",
                       download_root=str(MODELS_DIR / "whisper"))
        try:  # the copy on disk works offline
            self._model = WhisperModel(settings.whisper_model, local_files_only=True, **options)
        except Exception:
            self._model = WhisperModel(settings.whisper_model, **options)
        self._lock = threading.Lock()

    def transcribe(self, audio: bytes | np.ndarray) -> str:
        """Text from WAV bytes or from 16 kHz mono float samples."""
        source = decode_wav(audio) if isinstance(audio, bytes) else audio
        with self._lock:
            segments, _ = self._model.transcribe(
                source, language="en", beam_size=3, vad_filter=True, initial_prompt=_HINT)
            return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.7).strip()


def record_phrase(max_seconds: float = 8.0, start_timeout: float = 6.0,
                  silence_seconds: float = 0.9, should_stop=lambda: False) -> np.ndarray | None:
    """Record one spoken phrase from the microphone; stops by itself on silence."""
    import sounddevice as sd

    block = int(SAMPLE_RATE * 0.05)
    recorded: list[np.ndarray] = []
    noise: list[float] = []
    started = False
    quiet = 0.0
    began = time.time()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=block) as stream:
        while not should_stop():
            data, _ = stream.read(block)
            data = data[:, 0].copy()
            level = float(np.sqrt(np.mean(data ** 2)))
            if len(noise) < 6:  # the first 0.3 s measures the room
                noise.append(level)
                recorded.append(data)
                continue
            threshold = max(0.008, float(np.median(noise)) * 2.5)
            recorded.append(data)
            if level > threshold:
                if not started:
                    started, began = True, time.time()
                quiet = 0.0
            elif started:
                quiet += 0.05
                if quiet >= silence_seconds:
                    break
            else:
                recorded = recorded[-10:]  # keep half a second before speech
                if time.time() - began > start_timeout:
                    return None
            if started and time.time() - began > max_seconds:
                break
    return np.concatenate(recorded) if started else None
