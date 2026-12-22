"""Detection history in a small SQLite database. Text only: no pictures are stored."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .config import DATA_DIR


class History:
    def __init__(self, path: Path | str = DATA_DIR / "history.db"):
        self.path = str(path)
        self._lock = threading.Lock()
        with self._lock, closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, time TEXT, "
                "kind TEXT, question TEXT, response TEXT, objects TEXT)")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def add(self, kind: str, response: str, question: str = "", detections=()) -> None:
        with self._lock, closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO events (time, kind, question, response, objects) VALUES (?,?,?,?,?)",
                (datetime.now().isoformat(sep=" ", timespec="seconds"), kind, question, response,
                 json.dumps([d.as_dict() for d in detections])))

    def recent(self, limit: int = 200) -> list[dict]:
        with self._lock, closing(self._connect()) as db:
            rows = db.execute(
                "SELECT time, kind, question, response, objects FROM events "
                "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"time": t, "kind": k, "question": q, "response": r,
                 "objects": ", ".join(o["object"] for o in json.loads(objs))}
                for t, k, q, r, objs in rows]

    def clear(self) -> None:
        with self._lock, closing(self._connect()) as db, db:
            db.execute("DELETE FROM events")
