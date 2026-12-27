"""bench/sweep.py counts a timed run only when the server's prefix-cache counters show that every stream reused all but
the last token of its prompt from the prefix cache on the GPUs: a run that does not runs again with its pre-sends, and
a second miss stops the sweep. bench/report.py refuses a results file whose records show a miss, and its first-token
column is the median of the runs. The server, the prompts and the requests are stubs; no GPU."""

import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_cached_under_test", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "bench"))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ROOT / "bench"))
    return mod


def cached_server(sweep, request, miss: frozenset = frozenset()):
    """A counters() for a sweep with the stub request: the step counters stay 0, and the prefix-cache counters grow as
    those of a server that reuses all but the last token of each timed prompt (max_tokens > 1) from the GPU prefix
    cache, except for the timed requests whose number (from 0, in the order they are sent) is in miss: those compute
    their whole prompt. Puts a counting wrapper of request into sweep."""
    served = dict.fromkeys(sweep.CACHE_COUNTERS, 0)
    lock, timed = threading.Lock(), [0]

    def counted(url, key, model, messages, max_tokens, think, seed=None):
        with lock:
            number = timed[0] if max_tokens > 1 else None
            timed[0] += max_tokens > 1
        r = request(url, key, model, messages, max_tokens, think, seed)
        if number is not None and number not in miss:
            with lock:
                served["hits"] += 1
                served["hit_tokens"] += r["prompt"] - 1
        return r

    sweep.request = counted
    return lambda url, key: {**dict.fromkeys(sweep.STEP_COUNTERS, 0), **served}


def _run(monkeypatch, tmp_path, miss: frozenset, sent: list):
    """The sweep of one context (2,000 tokens), 1 and 2 streams, two runs, on a stub server whose timed requests in
    miss do not reuse their prompts. sent: (max tokens, run of the prompt's task) of each request."""
    sweep = _load("sweep")

    def get(url, path, key):
        if path == "/v1/models":
            return {"data": [{"id": "stub"}]}
        return {"kv_tokens": 10_000_000, "max_model_len": 1_000_000, "max_num_seqs": 8, "tensor_parallel": 4,
                "model_name": "stub"}

    def request(url, key, model, messages, max_tokens, think, seed=None):
        task = next(i for i, t in enumerate(sweep.TASKS) if messages[0]["content"].endswith(t))
        sent.append((max_tokens, task))
        t = 100.0 + len(sent)
        return {"t0": t, "first": t + 0.1, "last": t + 2.0, "out": max_tokens, "prompt": 2000, "ttft": 0.1,
                "events": [(t + 0.1, 1), (t + 2.0, max_tokens)], "text": "t", "rate": 50.0 if max_tokens > 1 else None}

    class Prompts:
        def __init__(self, url, key):
            pass

        def body(self, tokens, seed):
            return "x"

    monkeypatch.setattr(sweep, "get", get)
    monkeypatch.setattr(sweep, "request", request)
    monkeypatch.setattr(sweep, "Prompts", Prompts)
    monkeypatch.setattr(sweep, "commit", lambda: "test")
    monkeypatch.setattr(sweep, "counters", cached_server(sweep, request, miss))
    out = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["sweep.py", "--contexts", "2000", "--streams", "1,2", "--repeats", "2",
                                      "--release", "9.9.9", "--key", "27b", "--gpus", "stub", "--power-limit",
                                      "250 W", "--out", str(out)])
    return sweep, out


def test_a_run_whose_prompts_were_not_all_cached_is_not_counted_and_runs_again(tmp_path, monkeypatch, capsys):
    """Timed requests 0-1 are the two runs of 1 stream, 2-3 the first run of 2 streams: request 3 misses, so that
    run (task 0) is discarded and runs again with its pre-sends."""
    sent = []
    sweep, out = _run(monkeypatch, tmp_path, frozenset({3}), sent)
    sweep.main()
    r = json.loads(out.read_text())
    two = next(c for c in r["decode"] if c["streams"] == 2)
    assert len(two["per_stream"]) == len(two["cached"]) == 2
    assert [c["discarded"] for c in two["cached"]] == [1, 0]
    assert all(c["hits"] == 2 and c["hit_tokens"] == 2 * 1999 and c["host_hit_tokens"] == 0 for c in two["cached"])
    assert sent[-12:] == [(1, 0), (1, 0), (1024, 0), (1024, 0), (1, 0), (1, 0), (1024, 0), (1024, 0),
                          (1, 1), (1, 1), (1024, 1), (1024, 1)]
    assert "not every prompt was in the prefix cache (1 prefix-cache hits for 2 streams" in capsys.readouterr().out
    _load("report").read(out)


def test_a_run_that_misses_in_every_attempt_stops_the_sweep(tmp_path, monkeypatch):
    sent = []
    sweep, out = _run(monkeypatch, tmp_path, frozenset({3, 5}), sent)
    with pytest.raises(sweep.SweepError, match="run 1: the prompts were not in the prefix cache in 2 attempts"):
        sweep.main()
    r = json.loads(out.read_text())
    assert [(c["streams"], len(c["per_stream"])) for c in r["decode"]] == [(1, 2)]


def test_a_host_fetch_or_a_short_hit_is_a_miss():
    sweep = _load("sweep")
    clean = {"hits": 4, "hit_tokens": 4 * 1999, "host_hit_tokens": 0, "prompt_tokens": 8000}
    assert sweep.cache_miss(clean, 4) is None
    assert sweep.cache_miss(dict(clean, host_hit_tokens=1999), 4) is not None
    assert sweep.cache_miss(dict(clean, hit_tokens=4 * 1999 - 29), 4) is not None
    assert sweep.cache_miss(dict(clean, hits=3, hit_tokens=3 * 1999), 4) is not None


def _results(tmp_path, cached: list | None, ttft: list) -> Path:
    cell = {"context": 512000, "streams": 4, "per_stream": [70.0] * len(ttft), "total": [260.0] * len(ttft),
            "ttft_cached": ttft}
    if cached is not None:
        cell["cached"] = cached
    run = {"format": 1, "method": 4, "release": "9.9.9", "key": "27b", "name": "9.9.9", "note": "", "commit": "test",
           "date": "2026-12-27T00:00Z", "setup": {"gpus": "4 x stub", "power_limit": "250 W"}, "decode": [cell],
           "prefill": [{"context": 512000, "tokens_per_s": [1771]}]}
    path = tmp_path / "9.9.9-27b.json"
    path.write_text(json.dumps(run))
    return path


def test_report_refuses_a_results_file_whose_runs_show_a_miss(tmp_path):
    report = _load("report")
    good = {"hits": 4, "hit_tokens": 4 * 512_060, "host_hit_tokens": 0, "prompt_tokens": 4 * 512_061}
    bad = dict(good, hit_tokens=3 * 512_060)
    path = _results(tmp_path, [good, bad], [0.47, 287.86])
    with pytest.raises(SystemExit, match=r"4 streams at 512,000 tokens, run 2: 4 prefix-cache hits, 1,536,180 of "
                                         r"2,048,240 prompt tokens reused"):
        report.load(tmp_path)
    with pytest.raises(SystemExit, match="1 prefix-cache records for 2 runs"):
        report.read(_results(tmp_path, [good], [0.47, 0.54]))
    assert report.read(_results(tmp_path, [good, good], [0.47, 0.54]))["decode"][0]["cached"] == [good, good]
    assert "cached" not in report.read(_results(tmp_path, None, [0.47, 0.54]))["decode"][0]


def test_the_first_token_column_is_the_median_of_the_runs(tmp_path):
    report = _load("report")
    run = report.read(_results(tmp_path, None, [0.471, 287.862, 0.542, 0.526]))
    assert "<td>0.53 s</td>" in report.run_block(run, None, [], True)
