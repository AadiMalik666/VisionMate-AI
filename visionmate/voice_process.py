"""Child process that owns the pyttsx3 voice. Started by speech.py, not by hand.

Windows speech objects may only be released by the thread that made them. Inside the main
program, Python's garbage collector sometimes did that from another thread, which froze the
whole app. Here one thread makes, uses and releases them, and nothing else can interfere.

Reads one JSON command per line:   {"id": 1, "text": "...", "rate": 175, "file": null}
                                   {"cut": true}  stops the current sentence
Writes one JSON answer per line:   {"id": 1, "error": null}
"""
import gc
import json
import os
import queue
import sys
import threading

gc.disable()  # collected by hand below, always in the main thread

jobs: "queue.Queue[dict]" = queue.Queue()
cut = threading.Event()


def read_commands() -> None:
    for line in sys.stdin.buffer:
        command = json.loads(line)
        if command.get("cut"):
            cut.set()
        else:
            jobs.put(command)
    os._exit(0)  # the main program has ended


def speak(command: dict) -> None:
    import pyttsx3

    pyttsx3._activeEngines.clear()  # a reused engine can stay silent
    engine = pyttsx3.init()
    engine.setProperty("rate", command["rate"])
    if command.get("file"):
        engine.save_to_file(command["text"], command["file"])
    else:
        engine.connect("started-word",
                       lambda name, location, length: engine.stop() if cut.is_set() else None)
        engine.say(command["text"])
    engine.runAndWait()


def main() -> None:
    answers = sys.stdout
    sys.stdout = sys.stderr  # stray prints must not mix with the answers
    threading.Thread(target=read_commands, daemon=True).start()
    while True:
        command = jobs.get()
        cut.clear()
        error = None
        try:
            speak(command)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        gc.collect()
        print(json.dumps({"id": command["id"], "error": error}), file=answers, flush=True)


if __name__ == "__main__":
    main()
