"""Measure door and stairs detection on Open Images validation photos.

    python scripts/evaluate_doors.py            the model used by the app
    python scripts/evaluate_doors.py a.pt b.pt  compare other weights

A photo counts as correct when the object is found with at least 30% overlap. False alarms
are counted on the COCO photos of scripts/evaluate.py; a few of those really contain doors.
"""
import csv
import json
import random
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from visionmate.config import DATA_DIR, OUTPUT_DIR, Settings  # noqa: E402
from visionmate.detector import ObjectDetector, iou  # noqa: E402

CSV_URL = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
CLASSES = {"/m/02dgv": "door", "/m/01lynh": "stairs"}
FOLDER = DATA_DIR / "doors_eval"
PER_CLASS = 80


def prepare() -> dict[str, dict[str, list]]:
    """{class: {photo id: boxes}}, boxes as fractions of the photo."""
    FOLDER.mkdir(exist_ok=True)
    table = FOLDER / "boxes.csv"
    if not table.exists():
        partial = table.with_suffix(".part")
        urllib.request.urlretrieve(CSV_URL, partial)
        partial.replace(table)
    truth: dict[str, dict[str, list]] = {c: defaultdict(list) for c in CLASSES.values()}
    with open(table, newline="") as f:
        for r in csv.DictReader(f):
            name = CLASSES.get(r["LabelName"])
            if name and r["IsDepiction"] != "1":
                box = [float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax")]
                truth[name][r["ImageID"]].append(box)
    out = {}
    for name, photos in truth.items():
        # Objects large enough to matter to somebody indoors: 5% of the picture or more.
        usable = sorted(i for i, boxes in photos.items()
                        if max((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) >= 0.05)
        chosen = random.Random(0).sample(usable, min(PER_CLASS, len(usable)))
        out[name] = {i: photos[i] for i in chosen}

    def fetch(i):
        target = FOLDER / f"{i}.jpg"
        if not target.exists():
            target.write_bytes(urllib.request.urlopen(IMAGE_URL.format(i), timeout=60).read())

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, {i for photos in out.values() for i in photos}))
    return out


def measure(detector: ObjectDetector, truth) -> dict:
    result = {}
    for name, photos in truth.items():
        hits = 0
        for i, boxes in photos.items():
            frame = cv2.imread(str(FOLDER / f"{i}.jpg"))
            h, w = frame.shape[:2]
            real = [(b[0] * w, b[1] * h, b[2] * w, b[3] * h) for b in boxes]
            hits += any(d.label == name and any(iou(d.box, r) >= 0.3 for r in real)
                        for d in detector.detect(frame))
        result[name] = {"photos": len(photos), "found": hits}
    others = sorted((DATA_DIR / "coco_eval" / "images" / "val").glob("*.jpg"))
    seen = [{d.label for d in detector.detect(cv2.imread(str(p)))} for p in others]
    result["other_photos"] = len(others)
    result["door_alarms"] = sum("door" in s for s in seen)
    result["stairs_alarms"] = sum("stairs" in s for s in seen)
    return result


if __name__ == "__main__":
    labelled = prepare()
    if len(sys.argv) > 1:
        for weights in sys.argv[1:]:
            for conf in (0.15, 0.2, 0.3):  # 0.15 with the medium model was best
                s = Settings(openimages_weights=Path(weights).resolve(),
                             door_stairs_confidence=conf)
                print(Path(weights).stem, conf, measure(ObjectDetector(s), labelled), flush=True)
    else:
        report = measure(ObjectDetector(Settings()), labelled)
        print(json.dumps(report, indent=2))
        (OUTPUT_DIR / "door_evaluation.json").write_text(json.dumps(report, indent=2))
