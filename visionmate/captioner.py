"""BLIP: image captioning and visual question answering."""
from __future__ import annotations

import re
import threading

import cv2
import numpy as np

from .config import Settings


def _load(cls, name: str):
    """Use the copy on disk, so it works offline; download only when it is missing."""
    try:
        return cls.from_pretrained(name, local_files_only=True)
    except OSError:
        return cls.from_pretrained(name)


def _to_pil(frame: np.ndarray):
    from PIL import Image

    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def clean_caption(text: str) -> str:
    """Tidy BLIP output: drop its 'arafed' artefact and stuttered words."""
    text = re.sub(r"\b(arafed|araffe|arafe|araffed)\b", "", text.strip().lower())
    text = re.sub(r"\b(\w+)( \1\b)+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip(" .")


class ImageCaptioner:
    def __init__(self, settings: Settings):
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self._torch = torch
        self._processor = _load(BlipProcessor, settings.caption_model)
        self._model = _load(BlipForConditionalGeneration, settings.caption_model).eval()
        self._lock = threading.Lock()

    def caption(self, frame: np.ndarray) -> str:
        with self._lock, self._torch.inference_mode():
            inputs = self._processor(images=_to_pil(frame), return_tensors="pt")
            out = self._model.generate(**inputs, max_new_tokens=30)
        return clean_caption(self._processor.decode(out[0], skip_special_tokens=True))


class VisualQA:
    def __init__(self, settings: Settings):
        import torch
        from transformers import BlipForQuestionAnswering, BlipProcessor

        self._torch = torch
        self._processor = _load(BlipProcessor, settings.vqa_model)
        self._model = _load(BlipForQuestionAnswering, settings.vqa_model).eval()
        self._lock = threading.Lock()

    def answer(self, frame: np.ndarray, question: str) -> str:
        with self._lock, self._torch.inference_mode():
            inputs = self._processor(
                images=_to_pil(frame), text=question.lower(), return_tensors="pt")
            out = self._model.generate(**inputs, max_new_tokens=15)
        return self._processor.decode(out[0], skip_special_tokens=True).strip()
