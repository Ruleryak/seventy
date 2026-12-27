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


def test_a_run_records_the_hash_of_its_text_and_the_step_counters(server, monkeypatch):
    sweep = _sweep()
    srv, url = server
    res = _both(sweep, url)
    again = _both(sweep, url)
    assert sweep.run_text(res) == sweep.run_text(again)
    assert res[0]["text"] != res[1]["text"]
    assert sweep.run_text(res) != sweep.run_text(res[::-1])

    metrics = "\n".join(["# HELP seventy:spec_plain_steps_total x", "seventy:spec_plain_steps_total 12",
                         "seventy:spec_verify_steps_total 30", "seventy:spec_draft_tokens_total 210",
                         "seventy:spec_accepted_tokens_total 95.0", "seventy:preemptions_total 0",
                         "seventy:prefix_cache_hits_total 8", "seventy:prefix_cache_hit_tokens_total 15992",
                         "seventy:host_cache_hit_tokens_total 0"])

    class Reply:
        def __init__(self, text):
            self.text = text

        def read(self):
            return self.text.encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(sweep.urllib.request, "urlopen", lambda req, timeout=60: Reply(metrics))
    assert sweep.counters(url, None) == {"plain": 12, "verify": 30, "drafted": 210, "accepted": 95, "preempted": 0,
                                         "hits": 8, "hit_tokens": 15992, "host_hit_tokens": 0}
    monkeypatch.setattr(sweep.urllib.request, "urlopen", lambda req, timeout=60: Reply(metrics.split("\n", 2)[2]))
    with pytest.raises(sweep.SweepError, match="spec_plain_steps_total"):
        sweep.counters(url, None)


def test_repeat_tells_runs_of_the_same_text_from_runs_of_other_text():
    spec = importlib.util.spec_from_file_location("report_repeat_under_test", ROOT / "bench" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    a = {"decode": [{"context": 32000, "streams": 4, "per_stream": [140.0, 150.0], "total": [560.0, 600.0],
                     "texts": ["aaaa", "bbbb"], "steps": [{"plain": 0}, {"plain": 5}]}]}
    b = {"decode": [{"context": 32000, "streams": 4, "per_stream": [141.4, 136.5], "total": [565.6, 546.0],
                     "texts": ["aaaa", "cccc"], "steps": [{"plain": 0}, {"plain": 40}]}]}
    lines = report.repeat(a, b)
    assert "run 1" in lines[0] and "same text" in lines[0]
    assert "run 2" in lines[1] and "other text" in lines[1] and "{'plain': 5} / {'plain': 40}" in lines[1]
    assert lines[-2] == "same text: 1 runs, per-stream speed differs by at most 1.0 %"
    assert lines[-1] == "other text: 1 runs, per-stream speed differs by at most 9.9 %"


def test_repeat_pairs_the_totals_of_the_same_runs():
    """A run without a total (null) is not compared, and the totals of the later runs pair with their own runs; a
    results file whose total list leaves runs out (before method 4) gets no total comparison."""
    spec = importlib.util.spec_from_file_location("report_pairs_under_test", ROOT / "bench" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    a = {"decode": [{"context": 256000, "streams": 8, "per_stream": [10.0, 11.0, 12.0, 13.0],
                     "total": [80.0, None, 96.0, 104.0]}]}
    b = {"decode": [{"context": 256000, "streams": 8, "per_stream": [10.0, 11.0, 12.0, 13.0],
                     "total": [80.0, 88.0, 96.0, 104.0]}]}
    lines = report.repeat(a, b)
    assert "run 2" in lines[1] and "total" not in lines[1]
    assert "total 96.0 / 96.0 = 1.000" in lines[2] and "total 104.0 / 104.0 = 1.000" in lines[3]
    old = {"decode": [{**a["decode"][0], "total": [80.0, 96.0, 104.0]}]}
    assert not any("total" in line for line in report.repeat(old, b)[:4])
