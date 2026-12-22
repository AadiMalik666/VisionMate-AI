"""Download every model once. After this the assistant works without internet."""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"  # this script may go online
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from visionmate.config import DATA_DIR, MODELS_DIR, Settings  # noqa: E402

YOLO = "https://github.com/ultralytics/assets/releases/latest/download"
BANKNOTE = "https://raw.githubusercontent.com/microsoft/banknote-net/main"
FILES = [
    (f"{YOLO}/yolo11n.pt", MODELS_DIR / "yolo11n.pt", None),
    (f"{YOLO}/yolov8m-oiv7.pt", MODELS_DIR / "yolov8m-oiv7.pt", None),
    ("https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx",
     MODELS_DIR / "midas_v21_small.onnx", None),
    # Checksum published by Microsoft in src/trusted_models.json
    (f"{BANKNOTE}/models/banknote_net_encoder.h5", MODELS_DIR / "banknote_net_encoder.h5",
     "dac0226b785ec22ae3b198a386b0f5842affdf9e18ab49cd4de31cbf8cb28477"),
    (f"{BANKNOTE}/data/banknote_net.feather", DATA_DIR / "banknote_net.feather", None),
]


def fetch(url: str, target: Path, sha256: str | None) -> None:
    if not target.exists():
        print("downloading", target.name, flush=True)
        partial = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(target)
    if sha256 and hashlib.sha256(target.read_bytes()).hexdigest() != sha256:
        target.unlink()
        raise SystemExit(f"{target.name}: checksum mismatch, file removed")
    print("ready", target.name, flush=True)


if __name__ == "__main__":
    for item in FILES:
        fetch(*item)

    settings = Settings()
    from visionmate.captioner import ImageCaptioner, VisualQA
    from visionmate.listener import SpeechRecognizer
    from visionmate.ocr import TextReader

    for cls in (TextReader, SpeechRecognizer, ImageCaptioner, VisualQA):
        print("loading", cls.__name__, flush=True)
        cls(settings)
        print("ready", cls.__name__, flush=True)

    from visionmate.detector import ObjectDetector
    print("preparing YOLO for this computer", flush=True)
    ObjectDetector(settings)
    if not settings.banknote_head.exists():
        print("The banknote classifier is missing: run scripts/train_currency.py")
    (MODELS_DIR / "download_complete").touch()
    print("All models are ready.")
