"""Tests of the phone server without AI models."""
import base64
import ipaddress
import ssl
import time

import cv2
import numpy as np
import pytest
from cryptography import x509
from starlette.testclient import TestClient

from visionmate import spatial
from visionmate.config import Settings
from visionmate.detector import Detection
from visionmate.engine import Analysis
from visionmate.phone import connect
from visionmate.phone.certificates import ensure_certificates
from visionmate.phone.feed import PhoneFeed
from visionmate.phone.server import PhoneService, access_code, certificate_app

PICTURE = base64.b64encode(cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))[1]).decode()


class FakeMate:
    settings = Settings()

    class history:
        add = staticmethod(lambda *a, **k: None)

    def analyse(self, frame):
        d = Detection("chair", 0.9, (40, 9, 120, 81), "center", "close")
        return Analysis(frame, [d], description="Careful, a chair appears close ahead.")

    def ask(self, frame, question):
        return "answer to " + question

    def read_text(self, frame):
        raise RuntimeError("secret detail")


@pytest.fixture
def web():
    service = PhoneService(FakeMate(), "ABCD2345")
    service.ready = True
    client = TestClient(service.app())
    client.headers["X-Code"] = "ABCD2345"
    return client


def test_code_is_required(web):
    assert web.get("/api/status").json() == {"ready": True}
    assert web.get("/api/status", headers={"X-Code": "WRONG"}).status_code == 401
    assert web.post("/api/look", json={"image": PICTURE}, headers={"X-Code": ""}).status_code == 401
    assert web.get("/").status_code == 200 and "ABCD2345" not in web.get("/").text


def test_live_warning_is_spoken_once(web):
    replies = [web.post("/api/look", json={"image": PICTURE, "client": "a"}).json() for _ in range(3)]
    assert [r["urgent"] for r in replies] == [False, True, False]
    assert replies[0]["objects"][0]["box"] == [0.25, 0.1, 0.75, 0.9]
    other = web.post("/api/look", json={"image": PICTURE, "client": "b"}).json()
    assert other["text"] == ""  # a second phone has its own memory


def test_question_and_bad_input(web):
    r = web.post("/api/ask", json={"image": "data:image/jpeg;base64," + PICTURE, "question": "hi"})
    assert r.json() == {"text": "answer to hi", "question": "hi"}
    assert web.post("/api/ask", json={"image": "%%%"}).status_code == 400
    assert web.post("/api/ask", json={"image": PICTURE, "audio": "QUJD"}).status_code in (400, 500)
    assert web.post("/api/ask", content=b"[1]").status_code == 400
    assert web.post("/api/nothing", json={}).status_code == 404
    failed = web.post("/api/read", json={"image": PICTURE})
    assert failed.status_code == 500 and "secret" not in failed.text


def test_certificates(tmp_path):
    page, key, authority = ensure_certificates(tmp_path, "192.168.1.20")
    first = page.read_bytes()
    assert ensure_certificates(tmp_path, "192.168.1.20")[0].read_bytes() == first
    old_authority = authority.read_bytes()
    ensure_certificates(tmp_path, "172.20.10.2")  # another network
    assert page.read_bytes() != first and authority.read_bytes() == old_authority
    names = x509.load_pem_x509_certificate(page.read_bytes()).extensions.get_extension_for_class(
        x509.SubjectAlternativeName).value
    assert ipaddress.ip_address("172.20.10.2") in names.get_values_for_type(x509.IPAddress)
    ssl.create_default_context(ssl.Purpose.CLIENT_AUTH).load_cert_chain(page, key)
    served = TestClient(certificate_app(authority)).get("/visionmate.crt")
    assert served.headers["content-type"] == "application/x-x509-ca-cert"
    assert b"PRIVATE" not in served.content


def test_access_code_is_kept(tmp_path):
    assert access_code(tmp_path / "c.txt") == access_code(tmp_path / "c.txt")


def test_distance_is_the_same_when_the_phone_is_upright():
    wide = spatial.estimate_distance("chair", (100, 100, 200, 300), 1280, 720, 60)
    tall = spatial.estimate_distance("chair", (100, 100, 200, 300), 720, 1280, 60)
    assert wide == tall


def test_phone_picture_reaches_the_dashboard():
    feed = PhoneFeed()
    service = PhoneService(FakeMate(), "ABCD2345", feed)
    service.ready = True
    web = TestClient(service.app(), headers={"X-Code": "ABCD2345"})

    def look(client="a"):
        return web.post("/api/look", json={"image": PICTURE, "client": client}).json()

    assert look()["paused"] == "laptop" and not feed.running  # laptop camera chosen
    feed.active = True
    assert "paused" not in look() and feed.running
    assert feed.latest.detections[0].label == "chair"
    assert feed.wait_for_frame(0.1).shape == (90, 160, 3)
    assert look("b")["paused"] == "other"
    feed.pause()  # the dashboard is answering a question
    assert look()["paused"] == "busy"
    feed.resume()
    web.post("/api/ask", json={"image": PICTURE, "client": "a", "question": "hi"})
    assert feed.last_answer == ("hi", "answer to hi")
    web.post("/api/read", json={"image": PICTURE, "client": "a"})  # fails
    assert feed._working == 0
    look()
    assert feed.last_spoken.startswith("Careful")
    feed._seen = feed._frame_time = time.time() - 60  # the phone is gone
    assert not feed.running
    with pytest.raises(RuntimeError):
        feed.wait_for_frame(0.1)
    assert "paused" not in look("b")  # now another phone may take over


def test_a_second_phone_server_is_refused(monkeypatch):
    monkeypatch.setattr(connect, "port_free", lambda host, port: False)
    with pytest.raises(RuntimeError, match="already running"):
        connect.PhoneServer(PhoneService(FakeMate(), "ABCD2345"))
