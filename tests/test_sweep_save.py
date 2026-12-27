"""bench/sweep.py writes its results file after every cell, so a sweep that stops early keeps the cells it finished
(the server, the prompts and the requests are stubs; no GPU)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from test_sweep_cached import cached_server

ROOT = Path(__file__).resolve().parents[1]


def _sweep():
    spec = importlib.util.spec_from_file_location("sweep_under_test", ROOT / "bench" / "sweep.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "bench"))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ROOT / "bench"))
    return mod


class _Stop(Exception):
    pass


def test_a_stopped_sweep_keeps_its_finished_cells(tmp_path, monkeypatch):
    sweep = _sweep()
    calls = {"timed": 0}

    def get(url, path, key):
        if path == "/v1/models":
            return {"data": [{"id": "stub"}]}
        return {"kv_tokens": 10_000_000, "max_model_len": 1_000_000, "max_num_seqs": 8, "tensor_parallel": 4,
                "model_name": "stub"}

    def request(url, key, model, messages, max_tokens, think, seed=None):
        if max_tokens > 1:
            calls["timed"] += 1
        elif calls["timed"] == 3:
            raise _Stop
        t = 100.0 + calls["timed"]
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
    monkeypatch.setattr(sweep, "counters", cached_server(sweep, request))
    out = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["sweep.py", "--contexts", "2000,32000", "--streams", "1", "--repeats", "2",
                                      "--release", "9.9.9", "--key", "27b", "--gpus", "stub", "--power-limit",
                                      "250 W", "--out", str(out)])
    with pytest.raises(_Stop):
        sweep.main()
    r = json.loads(out.read_text())
    cells = {(c["context"], c["streams"]): len(c["per_stream"]) for c in r["decode"]}
    assert cells[(2000, 1)] == 2
    assert cells[(32000, 1)] == 1
    assert [c["context"] for c in r["prefill"]] == [2000, 32000]
