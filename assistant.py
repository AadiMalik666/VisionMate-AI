"""Eyes-free mode: everything by keyboard or voice, every answer spoken.

    python assistant.py               press keys to use it
    python assistant.py --hands-free  say "Vision Mate, what is in front of me?"
"""
from __future__ import annotations

import argparse
import re
import threading

import cv2

from visionmate.engine import LiveSession, VisionMate
from visionmate.listener import record_phrase
from visionmate.speech import Speaker

# Whisper sometimes hears the name a little differently.
WAKE = re.compile(r"\bvision[\s-]*(mate|made|meet|might|mates)\b[\s,.!?]*", re.I)
KEYS = ("Space: ask a question. D: describe. R: read text. M: identify money. "
        "S: stop speaking. A: announcements on or off. H: help. Q: quit.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0", help="camera number, or path of a video file")
    parser.add_argument("--hands-free", action="store_true", help="listen for 'Vision Mate'")
    parser.add_argument("--quiet", action="store_true", help="no automatic announcements")
    args = parser.parse_args()

    speaker = Speaker()
    speaker.say("VisionMate is starting. Please wait.")
    mate = VisionMate()
    _ = mate.vocabulary  # loads YOLO
    mate._get("recognizer")
    mate.preload("captioner", "ocr", "currency", "vqa")
    try:
        live = LiveSession(mate, speaker,
                           int(args.camera) if args.camera.isdigit() else args.camera,
                           announce=not args.quiet)
    except RuntimeError as exc:
        print(exc)
        speaker.say(str(exc), interrupt=True)
        speaker.wait()
        return

    busy = threading.Lock()
    quitting = threading.Event()

    def answer(action) -> None:
        """Run one task in the background, one at a time."""
        def work():
            if not busy.acquire(blocking=False):
                speaker.say("Still working. Please wait.")
                return
            live.pause()
            if action is not ask_by_voice:  # a blind user must hear that the key worked
                speaker.say("One moment.", interrupt=True)
            try:
                text = action(live.camera.wait_for_frame())
                print(">", text)
                speaker.say(text, interrupt=True) if text else speaker.stop()
                speaker.wait()
            except Exception as exc:
                print("error:", exc)
                speaker.say("Sorry, that did not work.", interrupt=True)
            finally:
                live.resume()
                busy.release()

        threading.Thread(target=work, daemon=True).start()

    def ask_by_voice(_frame) -> str:
        speaker.say("Listening.", interrupt=True)
        speaker.wait(5)
        audio = record_phrase()
        heard = mate.transcribe(audio) if audio is not None else ""
        print("heard:", heard or "(nothing)")
        if not heard:
            return "I did not hear a question."
        return mate.ask(live.camera.wait_for_frame(), heard)

    def hands_free() -> None:
        while not quitting.is_set():
            if speaker.busy or busy.locked():  # do not listen to ourselves
                quitting.wait(0.2)
                continue
            try:
                audio = record_phrase(start_timeout=5, should_stop=lambda: (
                    quitting.is_set() or speaker.busy))
            except Exception as exc:
                print("Microphone problem:", exc)
                speaker.say("The microphone is not working. Please use the keys.")
                return
            if audio is None or speaker.busy:
                continue
            heard = mate.transcribe(audio)
            match = WAKE.search(heard)
            if match:
                question = heard[match.end():].strip()
                print("heard:", question or "(only the name)")
                if question:
                    answer(lambda f, q=question: mate.ask(f, q))
                else:
                    answer(ask_by_voice)
                quitting.wait(0.5)

    if args.hands_free:
        threading.Thread(target=hands_free, daemon=True).start()
        speaker.say("Ready. Say Vision Mate, followed by your question.", interrupt=True)
    else:
        speaker.say("Ready. " + KEYS, interrupt=True)
    print(KEYS)

    window = "VisionMate AI"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 540)
    try:
        while live.running:
            if live.latest is not None:
                cv2.imshow(window, live.latest.annotated)
            key = chr(cv2.waitKey(60) & 0xFF).lower()
            if key == "q" or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == " ":
                answer(ask_by_voice)
            elif key == "d":
                answer(lambda f: mate.describe_scene(f).description)
            elif key == "r":
                answer(mate.read_text)
            elif key == "m":
                answer(mate.identify_currency)
            elif key == "s":
                speaker.stop()
            elif key == "h":
                answer(lambda _f: KEYS)
            elif key == "a":
                live.announce = not live.announce
                speaker.say(f"Announcements {'on' if live.announce else 'off'}.", interrupt=True)
    finally:
        quitting.set()
        if live.error:
            print("Camera problem:", live.error)
        live.close()
        cv2.destroyAllWindows()
        speaker.say("Goodbye.", interrupt=True)
        speaker.wait(5)


if __name__ == "__main__":
    main()
