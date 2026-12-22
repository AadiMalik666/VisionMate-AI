"""Understanding a question: which part of the system should answer it?

Questions about position, counting, distance, text and money are answered from YOLO, OCR
and the banknote CNN, because those give checkable results. Anything else goes to BLIP.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .detector import Detection
from .scene import (NUMBERS, WHERE, counted, describe, group, is_plural, join, plural)

SYNONYMS = {
    "man": "person", "woman": "person", "someone": "person", "anyone": "person",
    "anybody": "person", "somebody": "person", "people": "person", "human": "person",
    "persons": "person", "boy": "person", "girl": "person", "child": "person",
    "couch": "sofa", "tv": "screen", "television": "screen", "monitor": "screen",
    "phone": "mobile phone", "mobile": "mobile phone", "cellphone": "mobile phone",
    "bike": "bicycle", "motorbike": "motorcycle", "bin": "waste bin", "trash": "waste bin",
    "fridge": "refrigerator", "stair": "stairs", "steps": "stairs", "staircase": "stairs",
    "bag": "backpack", "mug": "cup", "glass": "cup", "exit": "door", "water bottle": "bottle",
}


@dataclass
class Intent:
    kind: str          # describe, direction, read, currency, find, count, distance, stop, help, repeat, vqa
    target: str = ""   # object label or direction


def _has(text: str, *phrases: str) -> bool:
    return any(re.search(rf"\b{p}\b", text) for p in phrases)


def find_object(text: str, vocabulary: set[str]) -> str:
    """The known object named in the question, longest name first."""
    names: dict[str, str] = {}
    for label in vocabulary:
        names[label] = label
        names[plural(label)] = label
    names.update({k: v for k, v in SYNONYMS.items() if v in vocabulary})
    names.update({k + "s": v for k, v in SYNONYMS.items() if v in vocabulary})
    for name in sorted(names, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", text):
            return names[name]
    return ""


def parse(question: str, vocabulary: set[str]) -> Intent:
    q = re.sub(r"[^\w\s']", " ", question.lower())
    q = re.sub(r"\s+", " ", q).strip()
    q = re.sub(r"^(hey |ok |okay )?(vision ?mate|assistant) ?", "", q)
    if not q or _has(q, "help", "what can you do"):
        return Intent("help")
    if re.fullmatch(r"(please )?(stop|quiet|be quiet|silence|shut up|cancel)( talking| speaking)?", q):
        return Intent("stop")
    if _has(q, "repeat", "say (that|it) again", "come again"):
        return Intent("repeat")
    if _has(q, "money", "currency", "rupees?", "banknotes?", "bank note", "cash", "dollars?",
            "(which|what) note", "denomination", "note is this"):
        return Intent("currency")
    if _has(q, "read", "written", "text", "says?", "label", "spell"):
        return Intent("read")

    target = find_object(q, vocabulary)
    if target and _has(q, "how many", "count", "number of"):
        return Intent("count", target)
    if target and _has(q, "how far", "how close", "distance"):
        return Intent("distance", target)
    if target and (_has(q, "where", "find", "locate", "look for", "search for")
                   or re.match(r"(is|are) (there|any)\b", q)
                   or _has(q, "(do|can) you see", "any")):
        return Intent("find", target)

    if not target:
        if _has(q, "left"):
            return Intent("direction", "left")
        if _has(q, "right") and not _has(q, "right now"):
            return Intent("direction", "right")
    if not target and _has(q, "in front", "ahead", "obstacles?", "safe", "path", "clear", "blocking"):
        return Intent("direction", "center")
    if _has(q, "describe", "surroundings?", "around me", "happening", "going on", "the scene",
            "what (do|can) you see", "what is there", "what's there", "where am i", "look around"):
        return Intent("describe")
    return Intent("vqa")


HELP = ("You can ask: what is in front of me, what is on my left, describe the scene, "
        "read the text, how much money is this, where is the door, or how many people are there.")


def _distance(d: Detection) -> str:
    if d.distance_m:
        amount = f"{d.distance_m:g}"
        return f"roughly {amount} metre{'' if d.distance_m == 1 else 's'} away"
    return {"close": "close to you", "near": "a few steps away", "far": "further away"}[d.proximity]


def answer_from_detections(intent: Intent, detections: list[Detection],
                           unknown_ahead: bool = False) -> str:
    if intent.kind == "direction":
        chosen = [d for d in detections if d.position == intent.target]
        ahead = unknown_ahead and intent.target == "center"
        if not chosen and not ahead:
            return f"I do not recognise anything {WHERE[intent.target]}, but please check with your cane."
        return describe(chosen, ahead, max_objects=6)

    found = [d for d in detections if d.label == intent.target]
    n = len(found)
    if intent.kind == "count":
        if not n:
            return f"I cannot see any {plural(intent.target)}."
        return f"I can see {counted(intent.target, n)}."
    if not n:
        # A miss is not proof of absence, so say "I cannot see", not "there is no".
        thing = intent.target if is_plural(intent.target, 1) else counted(intent.target, 1)
        return f"I cannot see {thing} right now. Try turning the camera slowly."
    nearest = min(found, key=lambda d: (d.distance_m or {"close": 1, "near": 3, "far": 6}[d.proximity]))
    verb = "are" if is_plural(intent.target, 1) else "is"
    if intent.kind == "distance" or n == 1:
        lead = "The nearest" if n > 1 else "The"
        return f"{lead} {intent.target} {verb} {WHERE[nearest.position]}, {_distance(nearest)}."
    groups = group(found)
    if len(groups) == 1:
        return f"I can see {counted(intent.target, n)} {WHERE[groups[0].position]}."
    places = join([f"{NUMBERS[len(g.members)] if len(g.members) < 11 else len(g.members)} "
                   f"{WHERE[g.position]}" for g in groups])
    return f"I can see {counted(intent.target, n)}: {places}."
