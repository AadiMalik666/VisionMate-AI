"""Fast tests of the reasoning code. No models, camera or sound needed."""
import numpy as np
import pytest

from visionmate import questions, scene, spatial
from visionmate.captioner import clean_caption
from visionmate.config import Settings
from visionmate.detector import Detection, merge_detections
from visionmate.engine import Analysis, Announcer
from visionmate.history import History
from visionmate.ocr import reading_order

VOCAB = {"person", "chair", "bottle", "door", "stairs", "table", "screen", "mobile phone", "cup"}


def det(label, position="center", proximity="near", distance=None, box=(0, 0, 10, 10)):
    return Detection(label, 0.9, box, position, proximity, distance)


# --- positions and distance
@pytest.mark.parametrize("box,expected", [
    ((0, 0, 100, 50), "left"), ((250, 0, 350, 50), "center"), ((500, 0, 600, 50), "right")])
def test_position(box, expected):
    assert spatial.horizontal_position(box, 600) == expected


def test_distance_halves_when_size_doubles():
    far = spatial.estimate_distance("person", (300, 100, 350, 300), 1280, 720, 60)
    near = spatial.estimate_distance("person", (300, 100, 400, 500), 1280, 720, 60)
    assert far == pytest.approx(near * 2, abs=0.5)


def test_no_distance_for_cut_off_or_unknown_objects():
    assert spatial.estimate_distance("person", (0, 0, 300, 720), 1280, 720, 60) is None
    assert spatial.estimate_distance("kite", (0, 10, 300, 400), 1280, 720, 60) is None


def test_large_cut_off_object_is_close():
    d = Detection("person", 0.9, (300, 0, 900, 720))
    spatial.locate([d], (720, 1280, 3), Settings())
    assert (d.position, d.proximity) == ("center", "close")


def test_unknown_obstacle_only_without_a_named_object():
    depth = np.zeros((90, 160), np.float32)
    assert not spatial.unknown_obstacle(depth, [])
    depth[20:80, 40:120] = 0.9
    assert spatial.unknown_obstacle(depth, [])
    assert not spatial.unknown_obstacle(depth, [det("sofa", box=(40, 20, 120, 80))])


# --- merging the two detectors
def test_merge_drops_same_object_but_keeps_new_one():
    table = Detection("table", 0.9, (0, 0, 100, 100))
    extra = [Detection("desk", 0.8, (5, 5, 100, 100)), Detection("door", 0.6, (0, 0, 95, 100))]
    assert [d.label for d in merge_detections([table], extra)] == ["table", "door"]


# --- sentences
def test_example_from_the_proposal():
    text = scene.describe([det("person", "left"), det("chair"), det("bottle", "right")])
    assert text == ("There is a chair in front of you. There is a person on your left. "
                    "There is a bottle on your right.")


def test_grammar():
    assert scene.counted("person", 3) == "three people"
    assert scene.counted("apple", 1) == "an apple"
    assert scene.describe([det("stairs")]) == "There are stairs in front of you."
    assert "two chairs" in scene.describe([det("chair"), det("chair")])


def test_warning_comes_first_and_is_not_repeated():
    text = scene.describe([det("bottle", "left"), det("chair", proximity="close")])
    assert text == "Careful, a chair appears close ahead. There is a bottle on your left."


def test_no_warning_for_small_things_or_sides():
    assert scene.warnings([det("cup", proximity="close")]) == []
    assert scene.warnings([det("chair", "left", "close")]) == []


def test_empty_scene_never_claims_the_path_is_clear():
    assert "clear" not in scene.describe([])


# --- questions
@pytest.mark.parametrize("text,kind,target", [
    ("What is in front of me?", "direction", "center"),
    ("what's on my left", "direction", "left"),
    ("Vision Mate, what is on my right?", "direction", "right"),
    ("Read the text please", "read", ""),
    ("What does the sign say?", "read", ""),
    ("How much money is this?", "currency", ""),
    ("which note is this", "currency", ""),
    ("How many people are there?", "count", "person"),
    ("Where is the door?", "find", "door"),
    ("Is there anyone here?", "find", "person"),
    ("Is there a chair on my left?", "find", "chair"),
    ("how far is the chair", "distance", "chair"),
    ("Describe the scene", "describe", ""),
    ("what do you see right now", "describe", ""),
    ("What colour is the bottle?", "vqa", ""),
    ("What is the person doing?", "vqa", ""),
    ("stop", "stop", ""),
    ("say that again", "repeat", ""),
    ("help", "help", ""),
])
def test_intents(text, kind, target):
    intent = questions.parse(text, VOCAB)
    assert intent.kind == kind
    assert intent.target == target


def answer(text, detections):
    return questions.answer_from_detections(questions.parse(text, VOCAB), detections)


def test_answers():
    people = [det("person", "left", distance=2.0), det("person", "right", distance=4.0)]
    assert answer("how many people are there", people) == "I can see two people."
    chairs = [det("chair"), det("chair")]
    assert answer("where is the chair", chairs) == "I can see two chairs in front of you."
    assert answer("where is the chair", [det("chair", distance=2.0)]) == (
        "The chair is in front of you, roughly 2 metres away.")
    assert "one on your left and one on your right" in answer("where are the people", people)
    assert answer("how far is the person", people).startswith("The nearest person is on your left")
    assert answer("where is the door", people).startswith("I cannot see a door")
    assert "cane" in answer("what is in front of me", people)


# --- announcements
def test_announcer_is_not_chatty():
    a = Announcer(Settings())
    frame = np.zeros((10, 10, 3), np.uint8)

    def look(detections, now, speaking=False):
        return a.decide(Analysis(frame, detections, description="x"), now, speaking)

    assert look([det("chair")], 100.0) is None            # first sight: may be flicker
    assert look([det("chair")], 100.1, speaking=True) is None  # waits, and is not forgotten
    assert look([det("chair")], 100.2) == ("x", False)    # confirmed
    assert look([det("chair")], 101.0) is None            # nothing new
    look([det("chair", proximity="close")], 101.2)
    assert look([det("chair", proximity="close")], 101.4) == ("x", True)  # warnings do not wait
    assert look([det("chair", proximity="close")], 102.0) is None


# --- others
def test_reading_order():
    def word(x, y, text):
        return ([[x, y], [x + 40, y], [x + 40, y + 10], [x, y + 10]], text, 0.9)
    assert reading_order([word(60, 1, "204"), word(0, 0, "Room"), word(0, 30, "Exit")]) == [
        "Room 204", "Exit"]


def test_caption_cleaning():
    assert clean_caption("arafed man sitting sitting on a chair.") == "man sitting on a chair"


def test_history(tmp_path):
    h = History(tmp_path / "h.db")
    h.add("question", "yes", "is it?", [det("chair")])
    assert h.recent()[0]["objects"] == "chair"
    h.clear()
    assert h.recent() == []
