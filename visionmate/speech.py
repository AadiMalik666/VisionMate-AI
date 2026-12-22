"""Offline text-to-speech with pyttsx3, running in its own process (voice_process.py).

Only the newest waiting sentence is kept, because an old description of the surroundings
is worse than none.
"""
from __future__ import annotations

import atexit
import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


class _Voice:
    """Talks to the child process; restarts it if it crashes or gets stuck."""

    def __init__(self):
        self._process: subprocess.Popen | None = None
        self._answers: queue.Queue = queue.Queue()
        self._write_lock = threading.Lock()
        self._turn = threading.Lock()
        self._next_id = 0

    def _ensure_running(self) -> None:
        if self._process and self._process.poll() is None:
            return
        self._process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("voice_process.py"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._answers = answers = queue.Queue()

        def read(stream):
            for line in stream:
                answers.put(json.loads(line))
            answers.put({"id": None, "error": "The voice stopped unexpectedly."})

        threading.Thread(target=read, args=(self._process.stdout,), daemon=True).start()

    def _send(self, command: dict) -> None:
        with self._write_lock:
            self._process.stdin.write(json.dumps(command).encode() + b"\n")
            self._process.stdin.flush()

    def run(self, text: str, rate: int, file: str | None = None) -> None:
        """Speak (or save to a file) and return when finished."""
        with self._turn:
            self._ensure_running()
            self._next_id += 1
            self._send({"id": self._next_id, "text": text, "rate": rate, "file": file})
            try:
                answer = self._answers.get(timeout=20 + 0.2 * len(text) * 175 / rate)
            except queue.Empty:
                self.close()
                raise RuntimeError("The voice did not answer and was restarted.") from None
            if answer["error"]:
                raise RuntimeError(answer["error"])

    def cut(self) -> None:
        if self._process and self._process.poll() is None:
            try:
                self._send({"cut": True})
            except OSError:
                pass

    def close(self) -> None:
        if self._process and self._process.poll() is None:
            self._process.kill()


class Speaker:
    def __init__(self, rate: int = 175, enabled: bool = True):
        self.rate = rate
        self.enabled = enabled
        self.last_error: str | None = None
        self.spoken_count = 0
        self._voice = _Voice()
        self._pending: tuple[str, bool] | None = None
        self._condition = threading.Condition()
        self._speaking = False
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="speech", daemon=True)
        self._thread.start()
        atexit.register(self.close)

    @property
    def busy(self) -> bool:
        with self._condition:
            return self._speaking or self._pending is not None

    def say(self, text: str, interrupt: bool = False) -> None:
        """Speak soon. `interrupt` cuts off the current sentence (answers, warnings)."""
        if not self.enabled or not text.strip():
            return
        with self._condition:
            if self._pending and self._pending[1] and not interrupt:
                return  # never replace an urgent sentence with a routine one
            self._pending = (text, interrupt)
            cut = interrupt and self._speaking
            self._condition.notify()
        if cut:
            self._voice.cut()

    def stop(self) -> None:
        with self._condition:
            self._pending = None
            cut = self._speaking
        if cut:
            self._voice.cut()

    def _loop(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and self._running:
                    self._condition.wait()
                if not self._running:
                    return
                text, _ = self._pending
                self._pending = None
                self._speaking = True
            try:
                self._voice.run(text, self.rate)
                self.spoken_count += 1
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
            finally:
                with self._condition:
                    self._speaking = False

    def wait(self, timeout: float = 30) -> None:
        """Block until everything has been spoken."""
        end = time.time() + timeout
        while self.busy and time.time() < end:
            time.sleep(0.05)

    def close(self) -> None:
        with self._condition:
            self._pending = None
            self._running = False
            self._condition.notify()
        self._voice.close()


_file_voice = _Voice()  # separate, so making a file never waits for live speech
atexit.register(_file_voice.close)


def synthesise(text: str, rate: int = 175) -> bytes:
    """Speech as WAV bytes, for playing in the browser."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "speech.wav"
        _file_voice.run(text, rate, str(path))
        return path.read_bytes()
