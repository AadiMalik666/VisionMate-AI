"""Web server for the phone page. Every request must carry the access code."""
from __future__ import annotations

import base64
import binascii
import json
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from ..engine import Announcer, VisionMate
from .feed import PhoneFeed

PAGE = Path(__file__).with_name("page.html")
MAX_BODY = 12_000_000
MAX_PIXELS = 1600
CODE_LETTERS = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # none that look alike


def access_code(path: Path) -> str:
    """Made once and kept, so a phone needs to be connected only one time."""
    if path.exists():
        return path.read_text().strip()
    code = "".join(secrets.choice(CODE_LETTERS) for _ in range(8))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code)
    return code


class BadRequest(Exception):
    pass


def decode_picture(text: str) -> np.ndarray:
    try:
        data = base64.b64decode(text.split(",", 1)[-1], validate=True)
    except (binascii.Error, ValueError):
        raise BadRequest("The picture did not arrive correctly.") from None
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if frame is None:
        raise BadRequest("The picture could not be opened.")
    longest = max(frame.shape[:2])
    if longest > MAX_PIXELS:
        k = MAX_PIXELS / longest
        frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return frame


class PhoneService:
    def __init__(self, mate: VisionMate, code: str, feed: PhoneFeed | None = None):
        self.mate, self.code, self.feed = mate, code, feed  # feed: also shown on the dashboard
        self.ready = False
        self._failures = 0
        self._announcers: OrderedDict[str, Announcer] = OrderedDict()
        self._lock = threading.Lock()

    def load(self) -> None:
        """Runs in the background; the page shows 'getting ready' meanwhile."""
        _ = self.mate.vocabulary
        self.mate._get("depth")
        self.ready = True
        self.mate.preload("captioner", "recognizer", "ocr", "currency", "vqa")

    def allowed(self, given: str) -> bool:
        if secrets.compare_digest(given.strip().upper().encode(), self.code.encode()):
            return True
        self._failures += 1
        time.sleep(min(3.0, 0.2 * self._failures))  # guessing gets slow
        return False

    def announcer(self, client: str) -> Announcer:
        """Every phone has its own memory of what was already said."""
        with self._lock:
            found = self._announcers.pop(client, None) or Announcer(self.mate.settings)
            self._announcers[client] = found
            while len(self._announcers) > 8:
                self._announcers.popitem(last=False)
            return found

    # ---- actions ---------------------------------------------------------
    def look(self, frame, body) -> dict:
        client = str(body.get("client", ""))[:40]
        paused = self.feed.receive(client, frame) if self.feed else ""
        if paused:
            return {"text": "", "urgent": False, "objects": [], "paused": paused}
        result = self.mate.analyse(frame)
        said = self.announcer(client).decide(
            result, time.time(), bool(body.get("speaking"))) if body.get("announce", True) else None
        if said:
            self.mate.history.add("warning" if said[1] else "live", said[0],
                                  detections=result.detections)
        if self.feed:
            self.feed.analysed(client, result, said[0] if said else "")
        h, w = frame.shape[:2]
        return {
            "text": said[0] if said else "", "urgent": bool(said and said[1]),
            "objects": [{
                "label": d.label, "confidence": round(d.confidence, 2), "position": d.position,
                "proximity": d.proximity, "distance": d.distance_m,
                "box": [round(d.box[0] / w, 4), round(d.box[1] / h, 4),
                        round(d.box[2] / w, 4), round(d.box[3] / h, 4)],
            } for d in result.detections]}

    def describe(self, frame, body) -> dict:
        return {"text": self.mate.describe_scene(frame).description}

    def read(self, frame, body) -> dict:
        return {"text": self.mate.read_text(frame)}

    def note(self, frame, body) -> dict:
        return {"text": self.mate.identify_currency(frame)}

    def ask(self, frame, body) -> dict:
        question = str(body.get("question", ""))[:300].strip()
        if body.get("audio"):
            try:
                audio = base64.b64decode(body["audio"], validate=True)
                question = self.mate.transcribe(audio)
            except (binascii.Error, ValueError, EOFError):
                raise BadRequest("The recording did not arrive correctly.") from None
        if not question:
            return {"text": "I did not hear a question. Please try again.", "question": ""}
        return {"text": self.mate.ask(frame, question), "question": question}

    # ---- web -------------------------------------------------------------
    async def page(self, request: Request) -> Response:
        return FileResponse(PAGE, media_type="text/html", headers={
            "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; "
                                       "style-src 'unsafe-inline'; img-src 'self' data: blob:; "
                                       "media-src 'self' blob:; frame-ancestors 'none'"})

    async def status(self, request: Request) -> Response:
        if not await run_in_threadpool(self.allowed, request.headers.get("x-code", "")):
            return JSONResponse({"error": "wrong code"}, 401)
        return JSONResponse({"ready": self.ready})

    async def action(self, request: Request) -> Response:
        if not await run_in_threadpool(self.allowed, request.headers.get("x-code", "")):
            return JSONResponse({"error": "wrong code"}, 401)
        call = {"look": self.look, "describe": self.describe, "read": self.read,
                "note": self.note, "ask": self.ask}.get(request.path_params["name"])
        if call is None:
            return JSONResponse({"error": "unknown action"}, 404)
        if not self.ready:
            return JSONResponse({"error": "The laptop is still loading the AI models."}, 503)
        data = bytearray()
        async for part in request.stream():
            data += part
            if len(data) > MAX_BODY:
                return JSONResponse({"error": "The picture is too large."}, 413)
        try:
            body = json.loads(data)
            if not isinstance(body, dict):
                raise BadRequest("Unexpected request.")

            def work():
                frame = decode_picture(str(body.get("image", "")))
                if call == self.look or not self.feed or not self.feed.begin(
                        str(body.get("client", ""))[:40]):
                    return call(frame, body)
                reply = {}
                try:
                    reply = call(frame, body)
                    return reply
                finally:
                    self.feed.end(reply.get("question", ""), reply.get("text", ""))

            return JSONResponse(await run_in_threadpool(work))
        except (BadRequest, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": str(exc)}, 400)
        except Exception as exc:
            print(f"{request.path_params['name']} failed: {type(exc).__name__}: {exc}")
            return JSONResponse({"error": "Sorry, that did not work on the laptop."}, 500)

    def app(self) -> Starlette:
        return Starlette(routes=[
            Route("/", self.page), Route("/api/status", self.status),
            Route("/api/{name}", self.action, methods=["POST"])])


def certificate_app(authority: Path) -> Starlette:
    """Plain http, because a phone that does not trust the page yet must be able to load it.

    It offers only the public certificate, nothing secret.
    """
    async def certificate(request: Request) -> Response:
        return FileResponse(authority, media_type="application/x-x509-ca-cert",
                            filename="visionmate.crt", content_disposition_type="inline")

    return Starlette(routes=[Route("/", certificate), Route("/visionmate.crt", certificate)])
