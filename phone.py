"""Use VisionMate on an iPhone or Android phone. The laptop does the AI work.

    python phone.py

Laptop and phone must be in the same Wi-Fi, or the laptop in the phone's hotspot.
To see the phone's picture on the laptop, use the dashboard and choose "Phone camera".
"""
from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn

from visionmate.config import Settings
from visionmate.engine import VisionMate
from visionmate.phone.connect import PORT, PhoneServer, new_service, port_free


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--only-laptop", action="store_true",
                        help="plain http on this laptop only, for testing")
    parser.add_argument("--no-browser", action="store_true", help="do not open the guide")
    args = parser.parse_args()

    if args.only_laptop:
        if not port_free("127.0.0.1", args.port):
            raise SystemExit(f"Port {args.port} is in use.")
        service = new_service(VisionMate(Settings()))
        print(f"Open http://localhost:{args.port}/#k={service.code}")
        uvicorn.run(service.app(), host="127.0.0.1", port=args.port, log_level="warning")
        return

    if not port_free("0.0.0.0", args.port):
        raise SystemExit("The phone app is already running, in another window or in the dashboard.\n"
                         'In the dashboard, choose "Phone camera" to connect the phone.')
    try:
        server = PhoneServer(new_service(VisionMate(Settings())), args.port)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None

    print(f"\nVisionMate for phones\n\n  Address: {server.url}\n  Code:    {server.code}\n\n"
          "The page that opens now has a code to scan.\n"
          "If Windows asks about network access for Python, choose Allow. Otherwise the phone\n"
          "cannot connect. Close this window to stop.\n", flush=True)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, (server.guide.as_uri(),)).start()
    server.run()


if __name__ == "__main__":
    main()
