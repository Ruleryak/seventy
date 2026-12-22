"""bench/sweep.py counts the output tokens of each stream exactly, from the usage counts that the server sends in
every stream chunk, and stops on a reply that it cannot count. A fake HTTP server streams replies whose chunks carry
token counts and text of unrelated sizes (a chunk of three tokens can have one character), at fixed times. No model,
no GPU."""

import http.server
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GAP = 0.2
"""Seconds between two steps of a fake reply (large against thread start times)."""

STEPS = {
    0: (0.0, [(1, "x" * 40), (3, "y"), (3, "z"), (1, "w" * 40)]),
    1: (GAP * 0.75, [(1, "a" * 40), (3, "b"), (3, "c"), (1, "d" * 40)]),
}
"""Stream number: (delay before its first token, [(tokens of a step, text of that step)]). Stream 1 starts later, so
the window in which both run goes from its first token to the last token of stream 0."""


def _sweep():
    spec = importlib.util.spec_from_file_location("sweep_counts_under_test", ROOT / "bench" / "sweep.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "bench"))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ROOT / "bench"))
    return mod


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    mode = "ok"

    def log_message(self, *args):
        pass

    def _send(self, data: dict) -> None:
        self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        stream = int(body["messages"][0]["content"].split("[stream ")[1].split(",")[0])
        every = (body.get("stream_options") or {}).get("continuous_usage_stats") and self.mode != "no-usage"
        delay, steps = STEPS[stream]
        if self.mode == "short":
            steps = steps[:-1]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        done = 0

        def chunk(delta, reason=None):
            data = {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            if every:
                data["usage"] = {"prompt_tokens": 100, "completion_tokens": done, "total_tokens": 100 + done}
            self._send(data)

        chunk({"role": "assistant", "content": ""})
        time.sleep(delay)
        for i, (n, text) in enumerate(steps):
            if i:
                time.sleep(GAP)
            done += n
            chunk({"content": text})
            if self.mode == "error" and i == 1:
                self._send({"error": {"message": "the engine stopped", "type": "server_error"}})
                return
        chunk({}, "length")
        self._send({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": done,
                                             "total_tokens": 100 + done}})
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    _Handler.mode = "ok"
    srv.shutdown()
    srv.server_close()


def _both(sweep, url: str) -> list[dict]:
    res: list = [None, None]

    def one(j):
        res[j] = sweep.request(url, None, "stub", [{"role": "user", "content": f"[stream {j}, run 0] code"}], 8, True,
                               seed=j)

    threads = [threading.Thread(target=one, args=(j,)) for j in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return res


def test_the_total_counts_the_tokens_inside_the_window_exactly(server):
    sweep = _sweep()
    _, url = server
    res = _both(sweep, url)
    assert [r["out"] for r in res] == [8, 8]
    win0, win1 = max(r["first"] for r in res), min(r["last"] for r in res)
    assert win1 - win0 > GAP
    inside = 7 + 6
    assert sweep.total_rate(res) * (win1 - win0) == pytest.approx(inside, rel=1e-9)
    for r in res:
        assert r["rate"] == pytest.approx(7 / (r["last"] - r["first"]), rel=1e-9)


@pytest.mark.parametrize("mode, words", [("no-usage", "no usage counts"), ("short", "the reply has 7 tokens"),
                                         ("error", "the engine stopped")])
def test_a_reply_that_cannot_be_counted_stops_the_sweep(server, mode, words):
    sweep = _sweep()
    _, url = server
    _Handler.mode = mode
    with pytest.raises(sweep.SweepError, match=words):
        sweep.request(url, None, "stub", [{"role": "user", "content": "[stream 0, run 0] code"}], 8, True, seed=0)


def test_an_error_in_one_stream_stops_the_run(server):
    sweep = _sweep()
    _, url = server

    def send(j):
        if j == 1:
            raise sweep.SweepError("stream 1 failed")
        return sweep.request(url, None, "stub", [{"role": "user", "content": "[stream 0, run 0] code"}], 8, True)

    with pytest.raises(sweep.SweepError, match="stream 1 failed"):
        sweep.together(send, 2)
