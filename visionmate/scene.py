"""Scene understanding engine: many predictions in, one clear description out."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .detector import Detection

WHERE = {"left": "on your left", "center": "in front of you", "right": "on your right"}
PROXIMITY_RANK = {"close": 0, "near": 1, "far": 2}
# What matters most to someone walking.
PRIORITY = {"stairs": 0, "person": 1, "car": 1, "bus": 1, "truck": 1, "motorcycle": 1,
            "bicycle": 1, "dog": 1, "door": 2, "chair": 3, "table": 3, "desk": 3,
            "sofa": 3, "bed": 3}
OBSTACLES = {"stairs", "person", "car", "bus", "truck", "motorcycle", "bicycle", "dog",
             "door", "chair", "table", "desk", "sofa", "bed", "bench", "suitcase",
             "refrigerator", "plant", "waste bin", "wheelchair", "cupboard", "tree",
             "street light", "fire hydrant", "backpack"}
NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
IRREGULAR = {"person": "people", "knife": "knives", "mouse": "mice", "sheep": "sheep",
             "stairs": "stairs", "scissors": "scissors", "skis": "skis", "bench": "benches",
             "couch": "couches", "sandwich": "sandwiches", "wine glass": "wine glasses",
             "toothbrush": "toothbrushes", "bus": "buses"}
UNCOUNTED = {"stairs", "scissors", "skis"}


def plural(label: str) -> str:
    return IRREGULAR.get(label, label + "s")


def counted(label: str, n: int) -> str:
    """'a chair', 'an apple', 'three people', 'stairs'."""
    if label in UNCOUNTED:
        return label
    if n == 1:
        return f"{'an' if label[0] in 'aeiou' else 'a'} {label}"
    return f"{NUMBERS[n] if n < len(NUMBERS) else n} {plural(label)}"


def is_plural(label: str, n: int) -> bool:
    return n > 1 or label in UNCOUNTED


def join(parts: list[str]) -> str:
    if len(parts) < 2:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


@dataclass
class Group:
    """Identical objects in the same direction, spoken once."""
    label: str
    position: str
    members: list[Detection] = field(default_factory=list)

    @property
    def nearest(self) -> Detection:
        return min(self.members, key=lambda d: (
            PROXIMITY_RANK.get(d.proximity, 3), d.distance_m or 99))


def group(detections: list[Detection]) -> list[Group]:
    found: dict[tuple[str, str], Group] = {}
    for d in detections:
        found.setdefault((d.label, d.position), Group(d.label, d.position)).members.append(d)
    return sorted(found.values(), key=lambda g: (
        PROXIMITY_RANK.get(g.nearest.proximity, 3) + PRIORITY.get(g.label, 4),
        g.position != "center"))


def warnings(detections: list[Detection], unknown_ahead: bool = False) -> list[str]:
    """Close things in the walking direction, most important first."""
    out = []
    for g in group([d for d in detections
                    if d.proximity == "close" and d.position == "center"
                    and d.label in OBSTACLES]):
        n = len(g.members)
        verb = "appear" if is_plural(g.label, n) else "appears"
        out.append(f"Careful, {counted(g.label, n)} {verb} close ahead.")
    if not out and unknown_ahead:
        out.append("Careful, an obstacle appears close ahead.")
    return out


def describe(detections: list[Detection], unknown_ahead: bool = False,
             max_objects: int = 4, with_warnings: bool = True) -> str:
    """'There is a person on your left. A chair is in front of you.'"""
    if not detections:
        return ("Careful, an obstacle appears close ahead, but I cannot name it."
                if unknown_ahead else "I do not recognise any objects right now.")
    alerts = warnings(detections, unknown_ahead)[:1] if with_warnings else []
    warned = {g.label for g in group(detections) if alerts and g.label in alerts[0]}
    sentences = list(alerts)
    by_place: dict[str, list[Group]] = defaultdict(list)
    for g in [g for g in group(detections)
              if not (g.label in warned and g.position == "center")][:max_objects]:
        by_place[g.position].append(g)
    for place in ("center", "left", "right"):
        groups = by_place.get(place)
        if not groups:
            continue
        things = join([counted(g.label, len(g.members)) for g in groups])
        verb = "are" if is_plural(groups[0].label, len(groups[0].members)) else "is"
        far = all(g.nearest.proximity == "far" for g in groups)
        ending = "further ahead" if far and place == "center" else WHERE[place]
        sentences.append(f"There {verb} {things} {ending}.")
    return " ".join(sentences)


def combine(caption: str, detections: list[Detection], unknown_ahead: bool = False,
            max_objects: int = 4) -> str:
    """BLIP gives the overall picture; YOLO adds where things are."""
    parts = []
    if caption:
        parts.append(f"It looks like {caption}.")
    if detections or unknown_ahead or not caption:
        parts.append(describe(detections, unknown_ahead, max_objects))
    return " ".join(parts)


def signature(detections: list[Detection]) -> frozenset:
    """What counts as 'the same scene' when deciding whether to speak again."""
    return frozenset((g.label, g.position, g.nearest.proximity == "close")
                     for g in group(detections))
