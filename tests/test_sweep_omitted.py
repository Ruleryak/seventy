"""bench/sweep.py never leaves out a cell in silence: a cell that does not fit in the KV cache, a cell with more
streams than the server runs at once, a context length longer than the server's context length and runs without a
total are listed under "omitted" with the cell, the charts that miss it and the reason, and the sweep then exits with
EXIT_OMITTED. bench/report.py writes them under the charts and into the README tables. The server, the prompts and
the requests are stubs; no GPU."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_omitted_under_test", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "bench"))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ROOT / "bench"))
    return mod


class _Prompts:
    def __init__(self, url, key):
        pass

    def body(self, tokens, seed):
        return "x"


def _stub(sweep, monkeypatch, info: dict, apart: set):
    """apart: the context lengths at which the streams of a run start one after another (no common window)."""

    def get(url, path, key):
        return {"data": [{"id": "stub"}]} if path == "/v1/models" else dict(info)

    def request(url, key, model, messages, max_tokens, think, seed=None):
        ctx = int(messages[0]["content"].split("ctx=")[1].split(" ")[0])
        stream = int(messages[0]["content"].split("[stream ")[1].split(",")[0])
        t = 10.0 * (seed - stream if seed else 0) + (3.0 * stream if ctx in apart else 0.0)
        return {"t0": t, "first": t + 0.1, "last": t + 1.1, "out": max_tokens, "prompt": ctx, "ttft": 0.1,
                "events": [(t + 0.1, 1), (t + 1.1, max_tokens)], "text": "t",
                "rate": (max_tokens - 1) / 1.0 if max_tokens > 1 else None}

    class Prompts(_Prompts):
        def body(self, tokens, seed):
            return f"ctx={tokens} "

    monkeypatch.setattr(sweep, "get", get)
    monkeypatch.setattr(sweep, "request", request)
    monkeypatch.setattr(sweep, "Prompts", Prompts)
    monkeypatch.setattr(sweep, "commit", lambda: "test")
    monkeypatch.setattr(sweep, "counters", lambda url, key: dict.fromkeys(sweep.STEP_COUNTERS, 0))


def _argv(monkeypatch, out: Path, contexts: str, streams: str = "1,4,8"):
    monkeypatch.setattr(sys, "argv", ["sweep.py", "--contexts", contexts, "--streams", streams, "--repeats", "2",
                                      "--release", "9.9.9", "--key", "flash-next", "--gpus", "stub",
                                      "--power-limit", "250 W", "--out", str(out)])


def test_every_cell_left_out_is_listed_and_the_sweep_exits_non_zero(tmp_path, monkeypatch):
    sweep = _load("sweep")
    info = {"kv_tokens": 300_000, "max_model_len": 120_000, "max_num_seqs": 6, "tensor_parallel": 4,
            "model_name": "stub", "version": "9.9.8"}
    _stub(sweep, monkeypatch, info, apart={2000})
    out = tmp_path / "r.json"
    _argv(monkeypatch, out, "2000,32000,100000,200000")
    with pytest.raises(SystemExit) as stop:
        sweep.main()
    assert stop.value.code == sweep.EXIT_OMITTED
    r = json.loads(out.read_text())
    cells = {(c["context"], c["streams"]) for c in r["decode"]}
    assert cells == {(2000, 1), (2000, 4), (32000, 1), (32000, 4), (100000, 1)}
    left = {(o["context"], o["streams"]): o for o in r["omitted"]}
    assert set(left) == {(2000, 8), (2000, 4), (32000, 8), (100000, 4), (100000, 8), (200000, None)}
    assert "at most 6 requests" in left[(2000, 8)]["why"]
    assert "KV cache" in left[(100000, 4)]["why"] and "0.40M against 0.30M" in left[(100000, 4)]["why"]
    assert left[(2000, 4)]["charts"] == ["total"] and "in 2 of 2 runs" in left[(2000, 4)]["why"]
    assert left[(200000, None)]["charts"] == ["total", "stream", "prefill"]
    assert all(o["note"] for o in r["omitted"])
    assert r["method"] == sweep.METHOD and r["token_count"].startswith("exact")
    assert r["setup"]["server_version"] == "9.9.8"


def test_a_complete_sweep_exits_zero(tmp_path, monkeypatch):
    sweep = _load("sweep")
    info = {"kv_tokens": 10_000_000, "max_model_len": 300_000, "max_num_seqs": 8, "model_name": "stub"}
    _stub(sweep, monkeypatch, info, apart=set())
    out = tmp_path / "r.json"
    _argv(monkeypatch, out, "2000,32000")
    sweep.main()
    assert "omitted" not in json.loads(out.read_text())


@pytest.mark.parametrize("info", [{}, {"kv_tokens": 10_000, "max_model_len": 4096}])
def test_a_server_that_does_not_say_what_fits_stops_the_sweep(tmp_path, monkeypatch, info):
    sweep = _load("sweep")
    _stub(sweep, monkeypatch, info, apart=set())
    _argv(monkeypatch, tmp_path / "r.json", "2000")
    with pytest.raises(SystemExit, match="max_num_seqs"):
        sweep.main()


RUN = {"format": 1, "method": 4, "release": "9.9.9", "key": "flash-next", "name": "9.9.9", "note": "",
       "commit": "test", "date": "2026-12-22T00:00Z",
       "setup": {"gpus": "4 x stub", "power_limit": "250 W", "tensor_parallel": 4, "drafter": "none"},
       "decode": [{"context": c, "streams": s, "per_stream": [50.0], "total": [50.0 * s], "ttft_cached": [0.1]}
                  for c in (2000, 256000) for s in (1, 4, 8) if (c, s) != (256000, 8)],
       "prefill": [{"context": 2000, "tokens_per_s": [4000]}, {"context": 256000, "tokens_per_s": [3000]}],
       "omitted": [{"context": 256000, "streams": 8, "charts": ["total", "stream"],
                    "why": "8 streams at 256,000 tokens of context need more KV cache than the server has (2.06M "
                           "against 1.96M tokens), so that cell is not measured.",
                    "note": "needs 2.06M KV tokens, the server has 1.96M"}]}


def test_the_charts_and_tables_name_each_cell_left_out():
    report = _load("report")
    for kind in ("total", "stream"):
        svg = report.chart(kind, RUN, None, "light", 880, 380, True)
        assert "Not measured: 8 streams at 256K (needs 2.06M KV tokens, the server has 1.96M)" in svg
    assert "Not measured:" not in report.chart("prefill", RUN, None, "light", 880, 340, True)
    block = report.readme_block(RUN)
    assert "| 256,000 | 8 | not measured | not measured |" in block
    assert "need more KV cache than the server has" in block


def test_old_results_files_with_sentences_are_charted_too():
    report = _load("report")
    run = dict(RUN, omitted=["8 streams at 256,000 tokens of context need more KV cache than the server has (2.06M "
                             "against 1.95M tokens), so that cell is not measured."])
    assert "Not measured: 8 streams at 256K" in report.chart("total", run, None, "light", 880, 380, True)
    assert "| 256,000 | 8 | not measured | not measured |" in report.readme_block(run)


def test_a_chart_names_the_build_that_was_measured():
    report = _load("report")
    carried = dict(RUN, release="1.10.0", name="1.10.0", measured_with="1.9.5")
    assert "seventy 1.10.0 measured with 1.9.5" in report.chart("total", carried, None, "light", 880, 380, True)
    swept = dict(RUN, setup=dict(RUN["setup"], server_version="9.9.8"))
    assert "seventy 9.9.9 measured with 9.9.8" in report.chart("total", swept, None, "light", 880, 380, True)
    same = dict(RUN, setup=dict(RUN["setup"], server_version="9.9.9"))
    assert "measured with" not in report.chart("total", same, None, "light", 880, 380, True)
