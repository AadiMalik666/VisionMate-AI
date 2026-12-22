"""Measure the system and write outputs/evaluation.md (shown in the dashboard).

* Detection: precision, recall and mAP on random COCO val2017 photos (not used in training).
* OCR: character error rate on generated signs, clean and degraded.
* Speech recognition: word error rate on spoken commands made with text-to-speech.
* Speed: milliseconds per step on this computer.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from jiwer import cer, wer  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from visionmate.config import DATA_DIR, OUTPUT_DIR, Settings  # noqa: E402
from visionmate.engine import VisionMate  # noqa: E402
from visionmate.speech import synthesise  # noqa: E402

LABELS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
COCO = DATA_DIR / "coco_eval"
SIGNS = ["ROOM 204", "EXIT", "PUSH", "Computer Lab", "No Smoking", "Library 2nd Floor",
         "Caution Wet Floor", "Emergency Exit", "Opening hours 9 to 5", "Department of Physics",
         "Please keep the door closed", "Paracetamol 500 mg"]
COMMANDS = ["What is in front of me?", "What is on my left?", "Read the text.",
            "Describe the scene.", "How much money is this?", "Where is the door?",
            "How many people are there?", "Is there a chair on my right?",
            "How far is the table?", "What color is the bottle?"]


def prepare_coco(count: int) -> Path:
    """Download the labels and `count` random validation photos."""
    images, labels = COCO / "images" / "val", COCO / "labels" / "val"
    archive = DATA_DIR / "coco2017labels.zip"
    if not archive.exists():
        print("downloading COCO labels")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(LABELS_URL, partial)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        members = {Path(n).stem: n for n in z.namelist()
                   if "/labels/val2017/" in n and n.endswith(".txt")}
        chosen = random.Random(0).sample(sorted(members), count)
        shutil.rmtree(labels, ignore_errors=True)
        labels.mkdir(parents=True)
        images.mkdir(parents=True, exist_ok=True)
        for stem in chosen:
            (labels / f"{stem}.txt").write_bytes(z.read(members[stem]))
    for old in images.glob("*.jpg"):
        if old.stem not in chosen:
            old.unlink()

    def fetch(stem):
        target = images / f"{stem}.jpg"
        if not target.exists():
            data = urllib.request.urlopen(
                f"http://images.cocodataset.org/val2017/{stem}.jpg", timeout=60).read()
            target.write_bytes(data)

    print("downloading", count, "photos")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, chosen))
    return images


def evaluate_detection(count: int, settings: Settings) -> dict:
    from visionmate.detector import ObjectDetector

    images = prepare_coco(count)
    detector = ObjectDetector(settings)  # exactly the version that the app uses
    model = detector._coco
    config = COCO / "data.yaml"
    config.write_text(json.dumps({"path": str(COCO), "train": "images/val", "val": "images/val",
                                  "names": detector.names}), encoding="utf-8")
    m = model.val(data=str(config), imgsz=640, batch=1, rect=False, workers=0, device=detector.device, plots=False, verbose=False,
                  project=str(OUTPUT_DIR), name="yolo_val", exist_ok=True).box
    names = list(detector.names.values())
    per_class = {names[c]: round(float(m.ap50[i]), 3) for i, c in enumerate(m.ap_class_index)}
    useful = ["person", "chair", "dining table", "bottle", "couch", "car", "laptop", "cup"]
    return {"photos": len(list(images.glob("*.jpg"))), "precision": round(float(m.mp), 3),
            "recall": round(float(m.mr), 3), "mAP50": round(float(m.map50), 3),
            "mAP50-95": round(float(m.map), 3),
            "AP50_per_class": {k: per_class[k] for k in useful if k in per_class}}


def make_sign(text: str, degraded: bool, rng) -> np.ndarray:
    font = ImageFont.truetype("arialbd.ttf", 64)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("RGB", (right + 160, bottom + 160), (25, 70, 140))
    ImageDraw.Draw(image).text((80, 80), text, font=font, fill="white")
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    if degraded:  # turned, blurred, dark and noisy, like a hand-held camera
        h, w = frame.shape[:2]
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), 0.8)
        frame = cv2.warpAffine(frame, turn, (w, h), borderValue=(120, 120, 120))
        frame = cv2.GaussianBlur(frame, (0, 0), 2.2)
        frame = np.clip(frame * 0.55 + rng.normal(0, 12, frame.shape), 0, 255).astype(np.uint8)
    return frame


def evaluate_ocr(mate: VisionMate) -> dict:
    reader, rng = mate._get("ocr"), np.random.default_rng(0)
    out = {"signs": len(SIGNS)}
    for name, degraded in (("clean", False), ("degraded", True)):
        read = [" ".join(reader.read_lines(make_sign(t, degraded, rng))) for t in SIGNS]
        out[f"CER_{name}"] = round(cer([t.lower() for t in SIGNS],
                                       [r.lower() for r in read]), 3)
        out[f"read_{name}"] = dict(zip(SIGNS, read))
    return out


def evaluate_speech(mate: VisionMate) -> dict:
    def tidy(s):
        return "".join(ch for ch in s.lower() if ch.isalnum() or ch == " ").strip()

    from visionmate.questions import parse
    heard, times = [], []
    mate._get("recognizer")
    for command in COMMANDS:
        audio = synthesise(command)
        start = time.perf_counter()
        heard.append(mate.transcribe(audio))
        times.append((time.perf_counter() - start) * 1000)
    vocabulary = mate.vocabulary
    same = sum(parse(a, vocabulary) == parse(b, vocabulary) for a, b in zip(COMMANDS, heard))
    return {"commands": len(COMMANDS),
            "WER": round(wer([tidy(c) for c in COMMANDS], [tidy(h) for h in heard]), 3),
            "understood_correctly": same, "median_ms": round(float(np.median(times))),
            "heard": dict(zip(COMMANDS, heard))}


def evaluate_speed(mate: VisionMate, photos: list[Path]) -> dict:
    frames = [cv2.imread(str(p)) for p in photos]
    mate.analyse(frames[0], with_caption=True)  # warm up
    collected: dict[str, list[float]] = {}
    for frame in frames:
        for k, v in mate.analyse(frame, with_caption=True).timings_ms.items():
            collected.setdefault(k, []).append(v)
    for name, call in (("live_loop", mate.analyse),
                       ("ocr", lambda f: mate._get("ocr").read_lines(f)),
                       ("currency", lambda f: mate._get("currency").recognise(f)),
                       ("visual_question", lambda f: mate._get("vqa").answer(f, "what is this?"))):
        call(frames[0])
        for frame in frames[:5]:
            start = time.perf_counter()
            call(frame)
            collected.setdefault(name, []).append((time.perf_counter() - start) * 1000)
    return {k: round(float(np.median(v))) for k, v in collected.items()}


def write_report(r: dict) -> None:
    d, o, s, t = r["detection"], r["ocr"], r["speech"], r["speed_ms"]
    live = t["live_loop"]
    lines = [
        f"### Results measured on this computer, {r['date']}", "",
        "#### Object detection (YOLO11n)",
        f"{d['photos']} random photos from COCO val2017, which the model was not trained on.", "",
        "| Precision | Recall | mAP@50 | mAP@50-95 |", "|---|---|---|---|",
        f"| {d['precision']} | {d['recall']} | {d['mAP50']} | {d['mAP50-95']} |", "",
        "AP@50 for useful objects: " + ", ".join(
            f"{k} {v}" for k, v in d["AP50_per_class"].items()) + ".", "",
        "#### Text reading (EasyOCR)",
        f"{o['signs']} computer-generated signs, so real photos may give worse results.", "",
        "| Signs | Character error rate |", "|---|---|",
        f"| Clean | {o['CER_clean']:.1%} |",
        f"| Tilted, blurred, dark and noisy | {o['CER_degraded']:.1%} |", "",
        "#### Voice commands (Whisper)",
        f"{s['commands']} commands spoken by a synthetic voice in silence; real voices and noise "
        "will be harder.", "",
        f"Word error rate {s['WER']:.1%}. The right action was chosen for "
        f"{s['understood_correctly']} of {s['commands']}.", ""]
    doors = OUTPUT_DIR / "door_evaluation.json"
    if doors.exists():
        c = json.loads(doors.read_text())
        lines += [
            "#### Doors and stairs (YOLOv8m, Open Images)",
            "Labelled Open Images validation photos. The model size and threshold were chosen "
            "with the same photos, so the numbers are slightly optimistic.", "",
            "| Object | Found | False alarms on other photos |", "|---|---|---|",
            *(f"| {n} | {c[n]['found']} of {c[n]['photos']} ({c[n]['found'] / c[n]['photos']:.0%}) "
              f"| {c[n + '_alarms']} of {c['other_photos']} |" for n in ("door", "stairs")), ""]
    photos = OUTPUT_DIR / "currency_photo_evaluation.json"
    if photos.exists():
        c = json.loads(photos.read_text())
        lines += [
            "#### Banknotes, real photos",
            f"{c['photos']} photos of Indian rupee notes that were not used for training. Some show "
            "the same physical note as training photos, so your own notes may do worse. "
            "No Pakistani rupee photos were available for this test.", "",
            "| Correct | Wrong note | No answer | False alarms on pictures without a note |",
            "|---|---|---|---|",
            f"| {c['correct']} ({c['correct'] / c['photos']:.0%}) | {c['wrong']} | {c['no_answer']} "
            f"| {c['false_alarms']} of {c['other_pictures']} |", ""]
    path = OUTPUT_DIR / "currency_evaluation.json"
    if path.exists():
        c = json.loads(path.read_text())
        lines += [
            "#### Banknotes, published data (MobileNetV2 + our classifier)",
            "Held-out 20% of the BankNote-Net data. These are embeddings of photos, and similar "
            "photos of one note may be in both parts, so expect less with your own camera.", "",
            "| Currency | Accuracy | Test examples |", "|---|---|---|",
            f"| Pakistani rupee | {c['accuracy_PKR']:.1%} | {c['test_examples_PKR']} |",
            f"| Indian rupee | {c['accuracy_INR']:.1%} | {c['test_examples_INR']} |",
            f"| All 17 currencies | {c['accuracy_all_currencies']:.1%} | {c['test_examples']} |", ""]
    lines += [
        "#### Speed", "Median time per picture. YOLO runs on the Intel graphics chip if there is one, "
        "everything else on the processor.", "",
        "| Step | Milliseconds |", "|---|---|",
        *(f"| {k.replace('_', ' ')} | {v} |" for k, v in t.items() if k != "live_loop"),
        f"| **live loop (detection and depth at the same time)** | **{live}** (about {1000 / live:.1f} per second) |",
        f"| voice command to text | {s['median_ms']} |", "",
        "#### Not measured",
        "Caption quality and usability need human judges. Distance and obstacle warnings "
        "were not measured against a labelled dataset. docs/VisionMate_User_Test_Form_Editable.docx has a form for doing this with people."]
    (OUTPUT_DIR / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=300)
    args = parser.parse_args()
    settings = Settings()
    results = {"date": date.today().isoformat(),
               "detection": evaluate_detection(args.images, settings)}
    engine = VisionMate(settings)
    results["ocr"] = evaluate_ocr(engine)
    results["speech"] = evaluate_speech(engine)
    results["speed_ms"] = evaluate_speed(
        engine, sorted((COCO / "images" / "val").glob("*.jpg"))[:15])
    (OUTPUT_DIR / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results)
    print(json.dumps(results, indent=2))
