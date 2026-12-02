"""The live demo's local server forwards to the API and always asks for every candidate."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

from quantjudge.demo import server


class FakeAPI(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict]] = []

    def _json(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._json({"judge_version": "v2"} if self.path == "/admin/status" else {"ok": True})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeAPI.seen.append(body)
        self._json({"answer": "b", "index": 1, "scores": [0.1, 0.9], "candidates": ["a", "b"]})

    def log_message(self, *args: object) -> None:
        pass


def _start(httpd: ThreadingHTTPServer) -> str:
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_address[1]}"


def test_the_demo_forwards_a_request_and_shows_every_candidate() -> None:
    api = _start(ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI))
    demo = _start(server.serve(api, 0))

    page = urllib.request.urlopen(demo + "/").read().decode()
    assert "quantjudge" in page

    status = json.loads(urllib.request.urlopen(demo + "/api/status").read())
    assert status["judge_version"] == "v2"

    req = urllib.request.Request(
        demo + "/api/run",
        data=json.dumps(
            {"messages": [{"role": "user", "content": "hi"}], "n": 2, "tag": "x", "evil": 1}
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    out = json.loads(urllib.request.urlopen(req).read())
    assert out["candidates"] == ["a", "b"]
    sent = FakeAPI.seen[-1]
    assert sent["return_candidates"] is True and sent["tag"] == "demo"
    assert "evil" not in sent and sent["n"] == 2


def test_an_unreachable_api_is_reported_not_raised() -> None:
    demo = _start(server.serve("http://127.0.0.1:9", 0))
    try:
        urllib.request.urlopen(demo + "/api/status")
    except urllib.error.HTTPError as exc:
        assert exc.code == 502
        assert "not reachable" in exc.read().decode()
    else:
        raise AssertionError("expected a 502")


def test_background_traffic_sends_small_tagged_requests_until_stopped() -> None:
    sent: list[dict] = []
    stop = threading.Event()

    def send(body: dict) -> None:
        sent.append(body)
        if len(sent) == 3:
            stop.set()

    assert server.background_traffic("http://x", stop, interval_s=0, send=send) == 3
    assert {b["tag"] for b in sent} == {"demo-bg"}
    assert all(b["n"] == 4 and b["max_tokens"] <= 100 for b in sent)


def test_background_traffic_stops_on_its_own() -> None:
    n = server.background_traffic(
        "http://x", threading.Event(), interval_s=0, duration_s=0, send=lambda b: None
    )
    assert n == 0
