"""Starts the web server for the phone. Used by phone.py and by the dashboard."""
from __future__ import annotations

import html
import io
import logging
import socket
import threading
import time

import segno
import uvicorn

from ..config import DATA_DIR
from .certificates import ensure_certificates, lan_address
from .server import PhoneService, access_code, certificate_app

FOLDER = DATA_DIR / "phone"
PORT = 8443
HOST = "0.0.0.0"  # all networks of this laptop, so that the phone can reach it

GUIDE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Connect your phone</title>
<style>
 body {{ font: 18px/1.5 system-ui, "Segoe UI", sans-serif; max-width: 62rem; margin: 2.5rem auto;
        padding: 0 1.5rem; color: #14171f; background: #fff }}
 h1 {{ font-size: 2.2rem; line-height: 1.15; margin: 0 0 .5rem }} h2 {{ margin: 0 0 .5rem; font-size: 1.25rem }}
 .top {{ display: flex; gap: 2.5rem; align-items: center; flex-wrap: wrap; margin: 1.5rem 0 2.5rem }}
 .top svg {{ width: 17rem; height: 17rem }} .top > div {{ flex: 1; min-width: 18rem }}
 .code {{ font: 700 2rem/1.2 Consolas, monospace; letter-spacing: .15em }}
 .phones {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr)); gap: 2.5rem }}
 ol {{ padding-left: 1.3rem; margin: 0 }} li {{ margin-bottom: .4rem }}
 .phones svg {{ width: 8.5rem; height: 8.5rem }} a {{ color: #0b57c2 }}
</style>
<h1>Connect your phone</h1>
<p>Phone and laptop must be in the same Wi-Fi. No Wi-Fi? Turn on the phone's hotspot, connect the
laptop to it and start this program again.</p>
<div class="top">{qr}<div>
 <h2>1. Scan this with the phone's camera</h2>
 <p>Or type this address: <br><strong>{url}</strong></p>
 <h2>2. If it asks for a code</h2><p class="code">{code}</p>
 <p>Keep the code and this picture private. They open the assistant on your laptop.</p></div></div>
<p>The first time, the phone warns that the connection is not private. That is expected, because this
page comes from your own laptop and not from a company. Continue only when the address is the one above.</p>
<div class="phones">
<section><h2>Android (Chrome)</h2><ol><li>Tap <b>Advanced</b>, then <b>Proceed</b>.</li>
<li>Tap <b>Start</b> and allow the camera.</li><li>Allow the microphone at the first question.</li></ol></section>
<section><h2>iPhone (Safari)</h2><ol><li>Tap <b>Show Details</b>, then <b>visit this website</b>.</li>
<li>Tap <b>Start</b> and allow the camera.</li><li>Allow the microphone at the first question.</li></ol></section>
<section><h2>Only if the iPhone refuses</h2>{certificate_qr}<ol>
<li>Scan this code in Safari and allow the download.</li>
<li>Settings &gt; General &gt; VPN &amp; Device Management &gt; VisionMate &gt; Install.</li>
<li>Settings &gt; General &gt; About &gt; Certificate Trust Settings &gt; turn on VisionMate.</li></ol>
<p>It is valid only for addresses in private networks. You can remove the profile at any time.</p></section>
</div>
<p>On this laptop: <a href="{local}">open the same page here</a>, or choose Phone camera in the dashboard.</p></html>"""


def qr(text: str) -> str:
    return segno.make(text, error="m", micro=False).svg_inline(border=2, omitsize=True)


def port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def qr_png(text: str) -> bytes:
    """The code to scan, as a picture for the dashboard."""
    out = io.BytesIO()
    segno.make(text, error="m", micro=False).save(out, kind="png", scale=8, border=2)
    return out.getvalue()


class PhoneServer:
    """The secure page for the phone, and a small one that hands out the certificate."""

    def __init__(self, service: PhoneService, port: int = PORT):
        if not (port_free(HOST, port) and port_free(HOST, port + 1)):
            raise RuntimeError("The phone app is already running in another window. "
                               "Close that window first, then try again.")
        self.address = lan_address()
        if self.address is None:
            raise RuntimeError("This laptop is in no Wi-Fi network. Connect it to the same Wi-Fi "
                               "as the phone, or to the phone's hotspot, and try again.")
        # Phones often drop connections, for example when the screen turns off. Not an error.
        logging.getLogger("asyncio").setLevel(logging.CRITICAL)
        self.code = service.code
        certificate, key, authority = ensure_certificates(FOLDER, self.address)
        self.url = f"https://{self.address}:{port}"
        self.link = f"{self.url}/#k={self.code}"
        self.guide = FOLDER / "connect.html"
        self.guide.write_text(GUIDE.format(
            qr=qr(self.link), url=html.escape(self.url), code=self.code,
            local=f"https://localhost:{port}/#k={self.code}",
            certificate_qr=qr(f"http://{self.address}:{port + 1}/visionmate.crt")),
            encoding="utf-8")
        self._page = uvicorn.Server(uvicorn.Config(
            service.app(), host=HOST, port=port, log_level="warning",
            ssl_certfile=str(certificate), ssl_keyfile=str(key)))
        self._helper = uvicorn.Server(uvicorn.Config(
            certificate_app(authority), host=HOST, port=port + 1, log_level="error"))
        self._threads: list[threading.Thread] = []

    def run(self) -> None:
        """Stay here until the program is closed."""
        threading.Thread(target=self._helper.run, name="certificate", daemon=True).start()
        self._page.run()

    def start(self) -> None:
        """Run in the background, next to the dashboard."""
        self._threads = [threading.Thread(target=s.run, name="phone", daemon=True)
                         for s in (self._page, self._helper)]
        for thread in self._threads:
            thread.start()
        end = time.time() + 10
        while not self._page.started:
            if time.time() > end or not self._threads[0].is_alive():
                self.close()
                raise RuntimeError("The page for the phone could not be started.")
            time.sleep(0.05)

    @property
    def usable(self) -> bool:
        """False after the laptop moved to another network."""
        return bool(self._threads) and self._threads[0].is_alive() and (
            lan_address() == self.address)

    def close(self) -> None:
        for server in (self._page, self._helper):
            server.should_exit = server.force_exit = True
        for thread in self._threads:
            thread.join(timeout=5)


def new_service(mate, feed=None) -> PhoneService:
    service = PhoneService(mate, access_code(FOLDER / "code.txt"), feed)
    threading.Thread(target=service.load, name="load", daemon=True).start()
    return service
