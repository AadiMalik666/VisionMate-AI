"""Central settings: paths, model names and thresholds."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
for _d in (MODELS_DIR, DATA_DIR, OUTPUT_DIR):
    _d.mkdir(exist_ok=True)

# Keep every downloaded Hugging Face model inside the project folder.
# This has to be set before `transformers` or `faster_whisper` is imported.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if (MODELS_DIR / "download_complete").exists():
    # Written by scripts/download_models.py: from then on nothing is fetched online.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_DIR))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


@dataclass
class Settings:
    # Object detection
    coco_weights: Path = MODELS_DIR / "yolo11n.pt"
    openimages_weights: Path = MODELS_DIR / "yolov8m-oiv7.pt"
    use_openimages: bool = True          # adds doors, stairs, windows ...
    confidence: float = 0.40
    openimages_confidence: float = 0.35
    door_stairs_confidence: float = 0.15  # chosen with scripts/evaluate_doors.py
    image_size: int = 640

    # Language / vision-language models
    caption_model: str = "Salesforce/blip-image-captioning-base"
    vqa_model: str = "Salesforce/blip-vqa-base"
    whisper_model: str = "base.en"

    # Depth
    midas_path: Path = MODELS_DIR / "midas_v21_small.onnx"

    # Currency
    banknote_encoder: Path = MODELS_DIR / "banknote_encoder.onnx"
    banknote_head: Path = MODELS_DIR / "banknote_head.npz"
    currencies: tuple[str, ...] = ("PKR", "INR")

    # OCR
    ocr_languages: tuple[str, ...] = ("en",)
    ocr_confidence: float = 0.35

    # Live announcements
    repeat_after_seconds: float = 12.0
    min_gap_seconds: float = 3.0
    max_objects_spoken: int = 4

    # Webcams vary; 60 degrees horizontal is typical for a laptop camera.
    horizontal_fov_degrees: float = 60.0

    extra: dict = field(default_factory=dict)
