"""A small local web server for the live demo.

It serves one page and forwards two calls to the best-of-N API (reached through the IAP tunnel),
so the browser never talks to the API directly and no CORS setup is needed:

- ``GET /api/status`` -> ``GET {api}/admin/status``
- ``POST /api/run``  -> ``POST {api}/v1/best_of_n`` with ``return_candidates`` on and tag ``demo``

Only the standard library is used, so `qj demo` works with the base install.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any

BUCKET = "gs://quantjudge-555719984034"
# The fields the page may set; everything else in the request is fixed by the server.
ALLOWED = {"messages", "n", "max_tokens", "temperature"}


def _call(url: str, body: dict[str, Any] | None = None, timeout: float = 240) -> tuple[int, bytes]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        reason = getattr(exc, "reason", exc)
        detail = {"detail": f"API not reachable: {reason}"}
        return HTTPStatus.BAD_GATEWAY, json.dumps(detail).encode()


def build_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep only the fields the page may set, and always ask for every candidate."""
    body = {k: v for k, v in payload.items() if k in ALLOWED}
    body["return_candidates"] = True
    body["tag"] = "demo"
    return body


def make_handler(api: str) -> type[BaseHTTPRequestHandler]:
    page = files("quantjudge.demo").joinpath("page.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self._send(*_call(f"{api}/admin/status", timeout=10))
            else:
                self._send(404, b'{"detail": "not found"}')

        def do_POST(self) -> None:
            if self.path != "/api/run":
                self._send(404, b'{"detail": "not found"}')
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                self._send(400, b'{"detail": "bad request body"}')
                return
            self._send(*_call(f"{api}/v1/best_of_n", build_request(payload)))

        def log_message(self, format: str, *args: Any) -> None:  # keep the terminal quiet
            pass

    return Handler


def serve(api: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(api.rstrip("/")))


def api_up(api: str) -> bool:
    status, _ = _call(f"{api.rstrip('/')}/healthz", timeout=5)
    return status == 200


def open_tunnel(api_port: int = 8080, wait_s: float = 90) -> subprocess.Popen[bytes]:
    """Open the IAP tunnel to qj-serve (API and Grafana) and wait until the API answers."""
    if shutil.which("gcloud") is None:
        raise RuntimeError("gcloud is not installed; open the tunnel with infra/tunnel.sh")
    zone = subprocess.run(
        ["gcloud", "storage", "cat", f"{BUCKET}/config/qj-serve-zone"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    proc = subprocess.Popen(
        [
            "gcloud",
            "compute",
            "ssh",
            "qj-serve",
            "--zone",
            zone,
            "--tunnel-through-iap",
            "--",
            "-N",
            "-L",
            f"{api_port}:127.0.0.1:8080",
            "-L",
            "3000:127.0.0.1:3000",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("the tunnel exited; is qj-serve running? (infra/hold_serve.sh)")
        if api_up(f"http://127.0.0.1:{api_port}"):
            return proc
        time.sleep(2)
    proc.terminate()
    raise RuntimeError("the API did not answer through the tunnel; is the judge loaded yet?")
