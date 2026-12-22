"""Test the whole banknote chain (photo -> CNN -> answer) on real Indian rupee photos.

Photos: Indian Currency Dataset, CC BY 4.0, DOI 10.17632/48ympv8jjf.1.
The test photos are never used by scripts/train_currency.py, which uses other photos of
the same set. Some photos show the same physical note, so expect less with your own notes.
"""
import json
import random
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from visionmate.config import DATA_DIR, OUTPUT_DIR, Settings  # noqa: E402
from visionmate.currency import CurrencyRecognizer  # noqa: E402

REPO = "CaptainNemo18/IndianCurrencyDataset"
FOLDER = DATA_DIR / "inr_photos"
TEST_PER_NOTE, TRAIN_PER_NOTE = 25, 50


def download(part: str) -> list[tuple[str, Path]]:
    url = f"https://huggingface.co/api/datasets/{REPO}"
    files = [f["rfilename"] for f in json.load(urllib.request.urlopen(url, timeout=60))["siblings"]]
    # The set holds several altered copies of each photo: take one copy per photo.
    originals: dict[str, dict[str, str]] = defaultdict(dict)
    for f in files:
        if f.startswith("Rs."):
            folder, name = f.split("/", 1)
            originals[folder[3:]].setdefault(name.rsplit("_", 1)[0], f)
    rng, jobs = random.Random(0), []
    for value, photos in originals.items():
        test = rng.sample(sorted(photos.values()), TEST_PER_NOTE)
        rest = sorted(set(photos.values()) - set(test))
        random.Random(1).shuffle(rest)
        for f in test if part == "test" else rest[:TRAIN_PER_NOTE]:
            jobs.append((value, f, FOLDER / value / (Path(f).stem[-36:] + ".jpg")))

    def fetch(job):
        value, f, target = job
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            link = f"https://huggingface.co/datasets/{REPO}/resolve/main/{urllib.parse.quote(f)}"
            image = urllib.request.urlopen(link, timeout=120).read()
            target.write_bytes(image)
        return value, target

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(fetch, jobs))


def main() -> None:
    model = CurrencyRecognizer(Settings())  # default setting: PKR and INR both possible
    per_note: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for value, path in download("test"):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        r = model.recognise(frame)
        kind = 2 if not r.recognised else 0 if (r.currency, r.value) == ("INR", value) else 1
        per_note[value][kind] += 1
    right, wrong, unsure = (sum(v[i] for v in per_note.values()) for i in range(3))

    # Pictures without any banknote must be refused.
    others = sorted((DATA_DIR / "coco_eval" / "images" / "val").glob("*.jpg"))
    false_alarms = sum(model.recognise(cv2.imread(str(p))).recognised for p in others)
    report = {"photos": right + wrong + unsure, "correct": right, "wrong": wrong,
              "no_answer": unsure, "other_pictures": len(others), "false_alarms": false_alarms,
              "per_note_correct_wrong_noanswer": dict(per_note)}
    print(json.dumps(report, indent=1))
    (OUTPUT_DIR / "currency_photo_evaluation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
