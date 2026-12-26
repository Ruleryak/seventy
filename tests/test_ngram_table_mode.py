"""The n-gram table mode of a Qwen4-Exp start (memory.ngram_mode, --ngram-table): auto preloads the table only when
the whole host memory of the start (the table, the experts in host memory, the engine's page-locked buffers and a
host tier of the prefix cache set by hand) leaves memory.HOST_SPARE free, else it maps the table; a start that does
not fit even then stops with the host-memory message. The engine's start check, the plan of the control panel and
the Models page choose with this one rule, so they agree at every level of free host memory."""
from types import SimpleNamespace

import pytest
import torch

from seventy import memory

GIB = 1 << 30
FN_TABLE = 28_800_138_240
"""The n-gram tables of Flash-Next FP4-Local (memory.host_table_bytes of its headers; the catalog fact host_table)."""
FN_EXPERTS = 56_535_121_152
"""The experts of Flash-Next FP4-Local in host memory on 1 GPU with --expert-offload 0.8 (memory.offload_split of its
headers)."""
FN_BUFFERS = 515_512_320
"""The engine's page-locked buffers of that start with its MTP drafter and 8 streams (memory.host_memory)."""
LEVELS = (48, 64, 96, 125)
"""GiB of free host memory of the cases."""
OFFLOAD_MODES = {48: "mapped", 64: "mapped", 96: "preload", 125: "preload"}
"""Flash-Next FP4-Local on 1 GPU at 0.8: the table with the rest (79.9 GiB) leaves 4 GiB free from 96 GiB on; below,
the table is read from its file (the rest alone, 53.1 GiB, fits 64 GiB but not 48 GiB)."""
PLAIN_MODES = {48: "mapped", 64: "preload", 96: "preload", 125: "preload"}
"""Flash-Next FP4-Local without experts in host memory: the table (26.8 GiB) takes more than half of 48 GiB."""


def test_auto_preloads_only_when_the_whole_host_memory_of_the_start_fits():
    """auto with the host terms of Flash-Next FP4-Local: preload at 96 and 125 GiB, mapped at 48 and 64 GiB (64 GiB
    picked preload before: the table alone takes less than half); without experts in host memory, preload from 64
    GiB; a host tier of the prefix cache set by hand counts; a mode set by hand stays."""
    rest = FN_EXPERTS + FN_BUFFERS
    for gib in LEVELS:
        assert memory.ngram_mode(None, FN_TABLE, gib * GIB, rest) == OFFLOAD_MODES[gib], gib
        assert memory.ngram_mode("auto", FN_TABLE, gib * GIB, FN_BUFFERS) == PLAIN_MODES[gib], gib
    assert memory.ngram_mode(None, FN_TABLE, 96 * GIB, rest + 20 * GIB) == "mapped"
    assert memory.ngram_mode(None, FN_TABLE, 96 * GIB) == "preload"
    for mode in ("preload", "mapped", "stream"):
        assert memory.ngram_mode(mode, FN_TABLE, 48 * GIB, rest) == mode


def _engine_check(monkeypatch, free: int, offload: float, setting: str | None = None, host_cache_gib=None,
                  table: int = FN_TABLE):
    """engine._check_weights_fit of a start with Flash-Next FP4-Local's host terms on one 32 GB GPU (table: the bytes
    of its n-gram tables)."""
    from seventy.engine import distributed, engine

    from test_engine_checks import tiny_config

    monkeypatch.setattr(memory, "offload_split", lambda path, cfg, tp, share, cpu_layers=frozenset(),
                        pool_layers=frozenset(): (8 * GIB, FN_EXPERTS if share else 0))
    monkeypatch.setattr(memory, "can_offload", lambda cfg, path: True)
    monkeypatch.setattr(memory, "host_table_bytes", lambda path: table)
    monkeypatch.setattr(memory, "host_memory", lambda path, cfg, experts, streams=8, drafts=0:
                        memory.HostMemory(experts, 0, FN_BUFFERS))
    monkeypatch.setattr(memory, "available_host_memory", lambda: free)
    monkeypatch.setattr(distributed, "memory_cap", lambda i, utilization, limit: 32 * GIB)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=32 * GIB))
    if setting is None:
        monkeypatch.delenv("SEVENTY_NGRAM_TABLE", raising=False)
    else:
        monkeypatch.setenv("SEVENTY_NGRAM_TABLE", setting)
    config = SimpleNamespace(model="m", draft_model=None, expert_offload=offload, vision=True,
                             host_cache_gib=host_cache_gib)
    return engine._check_weights_fit(config, [0], tiny_config(False))


def test_the_engine_start_check_chooses_the_mode_from_the_whole_host_memory(monkeypatch):
    """The start check returns the mode for the loaders of all ranks and counts the table only when it preloads it:
    with 64 GiB free the start maps the table and starts (it stopped before: the table counted with the experts); with
    48 GiB even the experts do not fit, and the message names no n-gram table; a mode set by hand stays."""
    for gib in LEVELS:
        free = gib * GIB
        if gib == 48:
            with pytest.raises(RuntimeError, match=r"48\.0 GiB is available") as e:
                _engine_check(monkeypatch, free, 0.8)
            assert "n-gram" not in str(e.value)
        else:
            assert _engine_check(monkeypatch, free, 0.8) == OFFLOAD_MODES[gib], gib
        assert _engine_check(monkeypatch, free, 0.0) == PLAIN_MODES[gib], gib
    assert _engine_check(monkeypatch, 64 * GIB, 0.8, "mapped") == "mapped"
    assert _engine_check(monkeypatch, 64 * GIB, 0.8, "stream") == "stream"
    with pytest.raises(RuntimeError, match=r"n-gram tables take 26\.8 GiB"):
        _engine_check(monkeypatch, 64 * GIB, 0.8, "preload")
    assert _engine_check(monkeypatch, 96 * GIB, 0.8, host_cache_gib=20.0) == "mapped"
    assert _engine_check(monkeypatch, 96 * GIB, 0.8, table=0) is None


def test_the_loaders_take_the_mode_of_the_start_check(monkeypatch):
    """worker.load_shard sets the mode of the start for the table loader of its rank (qwen4_exp.NGRAM_MODE; None:
    the loader chooses), before the model loads; worker_main gives it on, and the engine's start gives the mode of
    its start check to rank 0 and to every worker process."""
    import inspect
    import re

    from seventy.engine import engine, worker
    from seventy.model import qwen4_exp

    from test_engine_checks import tiny_config

    class Stop(Exception):
        """Ends load_shard before it reads weights."""

    def stop(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(worker, "load_config", lambda path, yarn_factor=None, loop=None: tiny_config(False))
    monkeypatch.setattr(worker, "peer_check", stop)
    monkeypatch.setattr(qwen4_exp, "NGRAM_MODE", None)
    for mode in ("mapped", "preload", None):
        with pytest.raises(Stop):
            worker.load_shard("m", 0, 1, "cpu", torch.float32, ngram_mode=mode)
        assert qwen4_exp.NGRAM_MODE == mode
    assert inspect.signature(worker.worker_main).parameters["ngram_mode"].default is None
    assert "ngram_mode=ngram_mode" in inspect.getsource(worker.worker_main)
    start = inspect.getsource(engine.Engine._start)
    assert "ngram = _check_weights_fit(" in start and len(re.findall(r"ngram_mode=ngram\b", start)) == 2


def test_the_catalog_rows_choose_the_mode_of_the_start():
    """The Models page row of Flash-Next FP4-Local on one 32 GB GPU (80 % of the experts in host memory) counts the
    table when the start preloads it; with 64 GiB free the start reads it from its file (tables_in_files) and the row
    runs; with 48 GiB it does not."""
    from seventy.panel import models

    gpu = 34_359_738_368 - 287_178_752
    entry = next(r for r in models.RECOMMENDED if r.get("key") == "flash-next")
    for gib in LEVELS:
        row = models.catalog_rows(entry, gpu, 1, gib * GIB)[0]
        if gib == 48:
            assert row["state"] == "no" and "more than is free" in row["note"]
            continue
        assert row["state"] == "ram" and row["offload"] == 0.8, (gib, row)
        preload = OFFLOAD_MODES[gib] == "preload"
        assert row["host_parts"]["tables"] == (FN_TABLE if preload else 0), gib
        assert row.get("tables_in_files", 0) == (0 if preload else FN_TABLE), gib


def test_the_models_page_counts_the_table_of_the_plan(flash_next_path, monkeypatch):
    """count_plans counts the n-gram table that the plan preloads (host_table) and gives a table that the start reads
    from its file as tables_in_files, which planner.host_fit keeps for the page."""
    from seventy.panel import planner

    from test_panel import fake_inventory

    def plan(s, inv, profiles=None, probes=None):
        return {"ok": True, "errors": [], "warnings": [], "kv_tokens": 300_000, "max_model_len": 262_144,
                "weights_source": "estimate", "host_table": 0, "ngram_bytes": FN_TABLE, "ngram_mode": "mapped",
                "host_experts": FN_EXPERTS, "host_buffers": FN_BUFFERS, "host_tier_min": 0}

    monkeypatch.setattr(planner, "plan", plan)
    rows = planner.count_plans(str(flash_next_path), None, fake_inventory(1))
    assert rows[0]["host_parts"]["tables"] == 0 and rows[0]["tables_in_files"] == FN_TABLE
    assert rows[0]["host"] == FN_EXPERTS + FN_BUFFERS
    assert planner.host_fit(rows, 64 * GIB)["rows"][0]["tables_in_files"] == FN_TABLE


@pytest.mark.model
def test_the_plan_and_the_engine_choose_one_mode_for_flash_next(flash_next_path, monkeypatch):
    """Flash-Next FP4-Local on one GPU with 80 % of its experts in host memory and its MTP drafter, at 48, 64, 96 and
    125 GiB of free host memory: the panel's plan and the engine's start check choose the same mode; with 64 GiB the
    plan starts with the table read from its file (it was refused before); with 48 GiB both refuse."""
    import dataclasses

    from seventy.config import load_config
    from seventy.engine import distributed, engine
    from seventy.panel import planner
    from seventy.panel.supervisor import Settings

    from test_panel import fake_inventory

    cfg = load_config(flash_next_path)
    monkeypatch.delenv("SEVENTY_NGRAM_TABLE", raising=False)
    monkeypatch.setattr(distributed, "memory_cap", lambda i, utilization, limit: 34_072_559_616)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=34_072_559_616))
    config = SimpleNamespace(model=str(flash_next_path), draft_model="mtp", expert_offload=0.8, vision=True)
    for gib in LEVELS:
        inv = dataclasses.replace(fake_inventory(1), ram_available=gib * GIB)
        p = planner.plan(Settings(model=str(flash_next_path), gpus=[0], expert_offload=0.8, draft_model="mtp"), inv)
        monkeypatch.setattr(memory, "available_host_memory", lambda: gib * GIB)
        if gib == 48:
            assert p["host_short"] and "n-gram" not in p["errors"][0], p["errors"]
            with pytest.raises(RuntimeError, match="is available"):
                engine._check_weights_fit(config, [0], cfg)
            continue
        assert p["ngram_mode"] == OFFLOAD_MODES[gib] and not p["host_short"] and not p["errors"], (gib, p["errors"])
        assert engine._check_weights_fit(config, [0], cfg) == p["ngram_mode"], gib
        assert p["ngram_bytes"] == FN_TABLE and p["host_table"] == (FN_TABLE if p["ngram_mode"] == "preload" else 0)


def test_the_start_page_says_how_the_table_is_read():
    """The plan's facts on the Start page name a table that the start reads from its file, why Automatic did not copy
    it, and that a copy in host memory is the fastest; a preloaded table gets no such line."""
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path

    from seventy.panel import planner

    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    web = Path(planner.__file__).parent / "webui"
    fmt = re.search(r"const fmt = \{.*?\n\};\n", (web / "app.js").read_text(), re.S).group(0)
    facts = re.search(r"function sideFacts\(s, p\) \{.*?\n\}\n", (web / "start.js").read_text(), re.S).group(0)
    stubs = ("function capacity() { return { allFull: true, streams: 8, ctx: 262144 }; }\n"
             "function details() { return {}; }\n")
    cases = {"auto": ({"ngram_table": "auto"}, {"ngram_mode": "mapped"}),
             "hand": ({"ngram_table": "stream"}, {"ngram_mode": "stream"}),
             "copy": ({"ngram_table": "auto"}, {"ngram_mode": "preload", "host_table": FN_TABLE})}
    plans = {k: (s, {**p, "ngram_bytes": FN_TABLE}) for k, (s, p) in cases.items()}
    calls = "".join(f"out[{json.dumps(k)}] = sideFacts({json.dumps(s)}, {json.dumps(p)});\n"
                    for k, (s, p) in plans.items())
    script = fmt + stubs + facts + "const out = {};\n" + calls + "console.log(JSON.stringify(out));\n"
    got = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    line = [f for f in got["auto"] if f.startswith("N-gram table")]
    assert line == ["N-gram table (27 GiB) read from the model file as used: the free host memory has no room to "
                    "copy it next to the rest of this start. A copy in host memory is the fastest; keep the model on a "
                    "local disk."], got["auto"]
    assert any(f.startswith("N-gram table (27 GiB) streamed from the model file for each step. A copy")
               for f in got["hand"])
    assert not any(f.startswith("N-gram table") for f in got["copy"])
