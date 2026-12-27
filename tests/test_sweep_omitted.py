"""bench/sweep.py never leaves out a cell in silence: a cell that does not fit in the KV cache, a cell with more streams
than the server runs at once, a context length longer than the server's context length and runs without a total are
listed under "omitted" with the cell, the charts that miss it and the reason, and the sweep then exits with
EXIT_OMITTED. bench/report.py writes them under the charts; the README tables have no row for them. The server, the
prompts and the requests are stubs; no GPU."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from test_sweep_cached import cached_server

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


def _stub(sweep, monkeypatch, info: dict, apart: set, apart_runs: set = frozenset(), first: float = 0.1,
          sent: list | None = None):
    """apart: the context lengths at which the streams of a run start one after another (no common window);
    apart_runs: the runs (0 = the first) in which they do so at every context length. first: the time to the first
    token of the first request that the server gets (later ones: 0.1 s). sent: a list for (stream, context, max
    tokens) of each request."""
    calls = []

    def get(url, path, key):
        return {"data": [{"id": "stub"}]} if path == "/v1/models" else dict(info)

    def request(url, key, model, messages, max_tokens, think, seed=None):
        ctx = int(messages[0]["content"].split("ctx=")[1].split(" ")[0])
        stream = int(messages[0]["content"].split("[stream ")[1].split(",")[0])
        run = sweep.SAMPLE_SEEDS.index(seed - stream) if seed else None
        t = 10.0 * (seed - stream if seed else 0) + (3.0 * stream if ctx in apart or run in apart_runs else 0.0)
        ttft = first if not calls else 0.1
        calls.append((stream, ctx, max_tokens))
        if sent is not None:
            sent.append((stream, ctx, max_tokens))
        return {"t0": t, "first": t + ttft, "last": t + ttft + 1.0, "out": max_tokens, "prompt": ctx, "ttft": ttft,
                "events": [(t + ttft, 1), (t + ttft + 1.0, max_tokens)], "text": "t",
                "rate": (max_tokens - 1) / 1.0 if max_tokens > 1 else None}

    class Prompts(_Prompts):
        def body(self, tokens, seed):
            return f"ctx={tokens} "

    monkeypatch.setattr(sweep, "get", get)
    monkeypatch.setattr(sweep, "request", request)
    monkeypatch.setattr(sweep, "Prompts", Prompts)
    monkeypatch.setattr(sweep, "commit", lambda: "test")
    monkeypatch.setattr(sweep, "counters", cached_server(sweep, request))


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
    assert "speed-flash-next-total-light.svg" in block and "| 256,000 | 4 |" in block
    assert "| 256,000 | 8 |" not in block and "Not measured" not in block and "need more KV cache" not in block


def test_the_readme_block_has_charts_and_collapsed_tables():
    """--markdown prints the README block as the README holds it: the summary names the model, its build and its
    drafter kind; each chart kind is a light and dark picture; under the charts, a collapsed section holds the decode
    table and the prefill table with the mean of the runs of each cell, as the charts show it."""
    report = _load("report")
    run = dict(RUN, key="qwen4-35b-a3b", setup=dict(RUN["setup"], drafter="RadixArk/Qwen4-35B-A3B-Dflash2"),
               decode=[dict(c, per_stream=[50.0, 70.0], total=[50.0 * c["streams"], None]) for c in RUN["decode"]],
               prefill=[{"context": 2000, "tokens_per_s": [4000, 6000]}, {"context": 256000, "tokens_per_s": [3000]}])
    block = report.readme_block(run)
    lines = block.splitlines()
    assert lines[:2] == ["<details>", "<summary><b>Qwen4-35B-A3B</b> (NVFP4, DFlash2)</summary>"]
    assert block.count("<picture>") == 3 and block.count("</picture>") == 3 and block.endswith("</details>")
    assert '<img alt="Qwen4-35B-A3B: decode speed per stream" src="docs/images/speed-qwen4-35b-a3b-stream-light.svg">' \
        in block
    assert block.count("<details>") == 2 and block.count("</details>") == 2
    assert block.index("</picture>") < block.index("<summary>Measured values</summary>")
    assert "| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |" in lines
    assert "| 2,000 | 4 | 60 | 200 |" in lines and "| 256,000 | 1 | 60 | 50 |" in lines
    assert "| Prompt (tokens) | Prefill tokens/s | Prefill time |" in lines
    assert "| 2,000 | 5,000 | 0.4 s |" in lines and "| 256,000 | 3,000 | 85.3 s |" in lines
    assert lines[-3:] == ["", "</details>", "</details>"]
    offload = report.readme_block(dict(RUN, key="flash-next-offload"))
    assert "<summary><b>Qwen3.8 Flash-Next, 25 % of the experts in host memory</b></summary>" in offload
    assert "\n</picture>" in offload and all(len(line) <= 120 for line in offload.splitlines())


def test_old_results_files_with_sentences_are_charted_too():
    report = _load("report")
    run = dict(RUN, omitted=["8 streams at 256,000 tokens of context need more KV cache than the server has (2.06M "
                             "against 1.95M tokens), so that cell is not measured."])
    assert "Not measured: 8 streams at 256K" in report.chart("total", run, None, "light", 880, 380, True)
    block = report.readme_block(run)
    assert "| 256,000 | 8 |" not in block and "Not measured" not in block


def test_a_chart_names_the_build_that_was_measured():
    report = _load("report")
    carried = dict(RUN, release="1.10.0", name="1.10.0", measured_with="1.9.5")
    assert "seventy 1.10.0 measured with 1.9.5" in report.chart("total", carried, None, "light", 880, 380, True)
    swept = dict(RUN, setup=dict(RUN["setup"], server_version="9.9.8"))
    assert "seventy 9.9.9 measured with 9.9.8" in report.chart("total", swept, None, "light", 880, 380, True)
    same = dict(RUN, setup=dict(RUN["setup"], server_version="9.9.9"))
    assert "measured with" not in report.chart("total", same, None, "light", 880, 380, True)


def test_a_run_without_a_total_keeps_its_place_in_the_list(tmp_path, monkeypatch):
    """A run whose streams did not all run together has null in its place in the cell's total list (one entry per
    run), so that a run-by-run comparison pairs the same runs; the means and charts use the runs that have a total."""
    sweep, report = _load("sweep"), _load("report")
    info = {"kv_tokens": 10_000_000, "max_model_len": 300_000, "max_num_seqs": 8, "model_name": "stub"}
    _stub(sweep, monkeypatch, info, apart=set(), apart_runs={0})
    out = tmp_path / "r.json"
    _argv(monkeypatch, out, "2000", "4")
    with pytest.raises(SystemExit):
        sweep.main()
    r = json.loads(out.read_text())
    cell = r["decode"][0]
    assert len(cell["per_stream"]) == 2 and cell["total"][0] is None and cell["total"][1] is not None
    assert "in 1 of 2 runs" in r["omitted"][0]["why"] and r["omitted"][0]["partial"]
    assert report.mean(cell["total"]) == cell["total"][1]
    assert report.series(r, "total") == {4: [(2000, cell["total"][1], cell["total"][1], cell["total"][1], 1)]}


def test_the_first_request_of_the_server_is_not_a_prefill_sample(tmp_path, monkeypatch):
    """The first request that a server gets pays for work done once; the sweep sends one request first that it does
    not count (WARMUP_TOKENS, a prompt that it does not measure), so the first cold prefill sample is like the
    others."""
    sweep = _load("sweep")
    info = {"kv_tokens": 10_000_000, "max_model_len": 300_000, "max_num_seqs": 8, "model_name": "stub"}
    sent = []
    _stub(sweep, monkeypatch, info, apart=set(), first=0.5, sent=sent)
    out = tmp_path / "r.json"
    _argv(monkeypatch, out, "2000,32000", "1")
    sweep.main()
    r = json.loads(out.read_text())
    assert {c["context"]: c["tokens_per_s"] for c in r["prefill"]} == {2000: [20000], 32000: [320000]}
    assert sent[0] == (-1, sweep.WARMUP_TOKENS, 1) and all(s[0] >= 0 for s in sent[1:])
