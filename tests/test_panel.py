"""The control panel: metrics parsing, the planner, the supervisor (with a stand-in engine) and the HTTP API.

The stand-in engines set Python's SIGINT handler themselves. A process that starts with SIGINT ignored (for
example under a background job of a non-interactive shell) would otherwise not stop on the supervisor's SIGINT."""

import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest

import seventy

from seventy import memory
from seventy.config import load_config
from seventy.panel import hardware, planner, telemetry
from seventy.panel.supervisor import Settings, Supervisor

METRICS = """# HELP seventy:generation_tokens_total x
seventy:generation_tokens_total 1200
seventy:uptime_seconds 50
seventy:time_to_first_token_seconds_bucket{le="0.5"} 2
seventy:time_to_first_token_seconds_bucket{le="1.0"} 6
seventy:time_to_first_token_seconds_bucket{le="+Inf"} 10
seventy:time_to_first_token_seconds_count 10
"""
LOCAL = "http://127.0.0.1:8270"
"""The base URL of the panel test clients: the panel without a token answers requests to this machine only."""


def test_parse_metrics_and_quantile():
    values, buckets = telemetry.parse_metrics(METRICS)
    assert values["seventy:generation_tokens_total"] == 1200
    b = buckets["seventy:time_to_first_token_seconds"]
    assert b[0] == (0.5, 2) and b[-1][0] == float("inf")
    assert telemetry.quantile(None, b, 0.5) == pytest.approx(0.5 + 0.5 * (3 / 4))
    prev = [(0.5, 2), (1.0, 6), (float("inf"), 10)]
    assert telemetry.quantile(prev, b, 0.5) is None


def test_totals_count_from_the_engine_start_and_from_a_reset_of_the_same_run(tmp_path):
    """The totals come from the last reading; the energy counts the engine's GPUs only, from the first reading of the
    run. A reset applies to its engine run only: an engine that started at another time counts from zero again."""
    tele = telemetry.Telemetry(tmp_path, lambda: None, engine_gpus=lambda: [0, 1])
    assert tele.totals() is None

    def reading(t, uptime, generated, cached, joules):
        text = (f"seventy:generation_tokens_total {generated}\nseventy:prefix_cache_hit_tokens_total {cached}\n"
                f"seventy:uptime_seconds {uptime}\n")
        tele._prev_metrics = (t, *telemetry.parse_metrics(text))
        gpus = [{"id": 0, "energy": joules / 2}, {"id": 1, "energy": joules / 2}, {"id": 2, "energy": None}]
        tele._track_energy({"engine": {}, "gpus": gpus})

    reading(1000.0, 100.0, 500, 9000, 12000.0)
    first = tele.totals()
    assert first["since"] == 900.0 and first["energy_from"] == 1000.0
    assert first["totals"]["generated"] == 500 and first["totals"]["cached"] == 9000 and first["totals"]["host"] == 0
    assert first["totals"]["energy"] == 0
    reset = tele.reset()
    assert reset["since"] == 1000.0 and reset["totals"]["generated"] == 0
    reading(1060.0, 160.0, 800, 9500, 13000.0)
    later = tele.totals()
    assert later == {"t": 1060.0, "since": 1000.0, "energy_from": 1000.0,
                     "totals": {**later["totals"], "generated": 300, "cached": 500, "energy": 1000}}
    reading(1200.0, 40.0, 50, 0, 13500.0)
    again = tele.totals()
    assert again["since"] == 1160.0 and again["totals"]["generated"] == 50 and again["totals"]["energy"] == 0


def test_reset_starts_the_history_again_and_the_panel_keeps_it(tmp_path, monkeypatch):
    """After a reset the history has no sample from before it (the last sample stays, so the dashboard has a
    reading), in memory and in SQLite, also for a new panel on the same home."""
    tele = telemetry.Telemetry(tmp_path, lambda: None)
    clock = [10_000.0]
    monkeypatch.setattr(telemetry.time, "time", lambda: clock[0])
    for i in range(10):
        tele.samples.append({"t": 9_000.0 + 100 * i, "cpu": 1.0, "engine": None, "gpus": []})
    tele._store(list(tele.samples)[:5])
    tele._store(list(tele.samples)[5:])
    assert len(tele.history(3600)) == 10
    assert tele.reset() is None and tele.history_from == 9_900.0
    assert [r["t"] for r in tele.history(3600)] == [9_900.0]
    clock[0] = 20_000.0
    again = telemetry.Telemetry(tmp_path, lambda: None)
    assert again.history_from == 9_900.0 and [r["t"] for r in again.history(7 * 86400)] == [9_900.0]


def test_seventy_memory_counts_this_process_and_the_engine_session():
    """The panel process alone, then with the processes of a session (here the test's own session)."""
    alone = hardware.seventy_memory(None)
    assert alone > 0 and hardware.seventy_memory(os.getsid(0)) >= alone


def test_inventory_gives_the_free_host_memory_that_the_engine_sizes_from(monkeypatch):
    """The panel's free RAM is the engine's (less under a cgroup memory limit), so its plan matches the engine."""
    monkeypatch.setattr(memory, "available_host_bytes", lambda notes=None: 5 << 30)
    assert hardware.inventory().ram_available == 5 << 30


def test_settings_command_keeps_the_key_off_the_command_line(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/somewhere")
    s = Settings(model="/m", gpus=[2, 3], api_key="sk-secret", thinking=False, draft_model="/d")
    cmd = s.command()
    assert "sk-secret" not in " ".join(cmd)
    assert cmd[cmd.index("--gpus") + 1] == "2,3" and "--draft-model" in cmd
    assert json.loads(cmd[cmd.index("--default-chat-template-kwargs") + 1]) == {"preserve_thinking": True,
                                                                               "enable_thinking": False}
    env = s.environment()
    assert env["SEVENTY_API_KEY"] == "sk-secret" and env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and "LD_LIBRARY_PATH" not in env
    assert s.public()["api_key"] == "set"


def test_settings_command_passes_the_mtp_tokens_only_to_the_mtp_drafter():
    cmd = Settings(model="/m", gpus=[0], draft_model="mtp", mtp_tokens=3).command()
    assert cmd[cmd.index("--draft-model") + 1] == "mtp" and cmd[cmd.index("--mtp-tokens") + 1] == "3"
    assert "--mtp-tokens" not in Settings(model="/m", gpus=[0], draft_model="/d").command()
    assert "--draft-model" not in Settings(model="/m", gpus=[0]).command()


def test_settings_command_passes_the_host_cache_only_when_set():
    assert "--host-cache-gib" not in Settings(model="/m", gpus=[0]).command()
    cmd = Settings(model="/m", gpus=[0], host_cache_gib=12.5).command()
    assert cmd[cmd.index("--host-cache-gib") + 1] == "12.5"
    cmd = Settings(model="/m", gpus=[0], host_cache_gib=0).command()
    assert cmd[cmd.index("--host-cache-gib") + 1] == "0"
    assert "--host-cache-gib" not in Settings(model="/m", gpus=[0], host_cache_gib=8, prefix_cache=False).command()


def test_settings_command_leaves_the_mtp_tokens_to_the_model_and_passes_the_gguf_options():
    """Without mtp_tokens the engine takes the model's own count; mtp_experts goes only with the MTP drafter."""
    cmd = Settings(model="/m", gpus=[0], draft_model="mtp", mtp_experts="q2_0", gguf_int8=True).command()
    assert "--mtp-tokens" not in cmd and cmd[cmd.index("--mtp-experts") + 1] == "q2_0" and "--gguf-int8" in cmd
    plain = Settings(model="/m", gpus=[0], draft_model="/d", mtp_experts="q2_0").command()
    assert "--mtp-experts" not in plain and "--gguf-int8" not in plain and "--dense-q8" not in plain
    assert "--dense-q8" in Settings(model="/m", gpus=[0], dense_q8=True).command()
    assert "--ngram-table" not in plain
    cmd = Settings(model="/m", gpus=[0], ngram_table="stream").command()
    assert cmd[cmd.index("--ngram-table") + 1] == "stream"


def test_ngram_table_mode_preloads_only_a_table_that_fits():
    """auto preloads a table of at most half of the free host memory and maps a larger one; a set mode stays."""
    gib = 2**30
    assert memory.ngram_mode("auto", 11 * gib, 100 * gib) == "preload"
    assert memory.ngram_mode(None, 21 * gib, 32 * gib) == "mapped"
    assert memory.ngram_mode("stream", 1 * gib, 100 * gib) == "stream"
    assert memory.ngram_mode("preload", 21 * gib, 8 * gib) == "preload"
    with pytest.raises(ValueError):
        memory.ngram_mode("ssd", gib, gib)


RESERVED = {32 << 30: 287_178_752, 16 << 30: 251_527_168}
"""NVML's reserved memory of a V100 by memory size (Gpu.memory_reserved)."""


def fake_inventory(n=4, mem=32 << 30, cc=(7, 0)):
    reserved = RESERVED.get(mem, 0)
    gpus = [hardware.Gpu(i, "Tesla V100-SXM2-32GB", f"u{i}", f"00000000:{i:02x}:00.0", mem, cc,
                         {j: 2 for j in range(n) if j != i}, memory_reserved=reserved) for i in range(n)]
    return hardware.Inventory("580", gpus, "cpu", 32, 128 << 30, 100 << 30, 1 << 40, "/")


MEASURED_KV_4_GPUS = 3_001_808
"""KV tokens on each GPU of a real start of test_plan_for_the_real_checkpoint's settings (Qwen3.8-27B QUASAR NVFP4,
four 32 GB V100s, max_model_len 262,144, no drafter, automatic streams: 8; 24 saved prompt states and 7 checkpoints of
long prompts, which the first plan also counts)."""
MEASURED_KV_MTP_4_GPUS = 2_757_376
"""KV tokens on each GPU of a real start of test_plan_for_the_mtp_drafter's settings (the same checkpoint and GPUs, the
MTP drafter, the default context 262,144, automatic streams: 8; 24 saved prompt states and 7 checkpoints). Its
weights and drafter on GPU 0 (GET /info): 4,950,888,960 and 261,091,840 bytes."""


@pytest.mark.model
def test_plan_for_the_real_checkpoint(model_path, tmp_path):
    """The first plan (no measured start of the family) never promises more KV cache than the real start holds, and
    its high end (the least start overhead and the least reserve) holds it: MEASURED_KV_4_GPUS lies in
    [kv_tokens, kv_tokens_high]."""
    inv = fake_inventory()
    s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], max_model_len=262144)
    p = planner.plan(s, inv, planner.Profiles(tmp_path))
    assert p["errors"] == [] and p["ok"] and not p["measured"]
    assert p["kv_tokens"] <= MEASURED_KV_4_GPUS <= p["kv_tokens_high"], (p["kv_tokens"], p["kv_tokens_high"])
    planner.Profiles(tmp_path).put(s, 32 << 30, {"gpu_total": 31 << 30, "weights": 5 << 30, "drafter": 0,
                                                 "graphs": 1 << 28, "overhead": 1 << 30})
    q = planner.plan(s, inv, planner.Profiles(tmp_path))
    assert q["measured"] and q["kv_tokens"] < p["kv_tokens"]
    three = planner.plan(Settings(model=str(model_path), gpus=[0, 1, 2], max_model_len=262144), inv)
    assert three["errors"] == [] and p["kv_tokens"] > three["kv_tokens"] > 600_000
    bad = planner.plan(Settings(model=str(model_path), gpus=[0, 1, 2, 3, 4, 5]), fake_inventory(8))
    assert any("1, 2, 3, 4 or 8" in e for e in bad["errors"])
    old = planner.plan(Settings(model=str(model_path), gpus=[0]), fake_inventory(cc=(8, 0)))
    assert any("not a V100" in e for e in old["errors"])


@pytest.mark.model
def test_plan_for_the_mtp_drafter(model_path, tmp_path):
    """MTP: no drafter checkpoint, the MTP layer's weights on each GPU with what the drafter keeps beyond them (a plan
    without the MTP drafter leaves both out): the NVFP4 copies of its 16-bit projections (QwenFamily.mtp_drafter_
    growth; 260,641,536 bytes on each of 4 GPUs for the 261,091,840 of the drafter of a real start), one more attention
    layer in the KV cache, a profile of its own; the first plan never promises more KV cache than that start holds,
    and its high end holds it (MEASURED_KV_MTP_4_GPUS); a model without an MTP layer, or a draft count out of range,
    cannot start."""
    from seventy import families
    from seventy.panel import models

    inv = fake_inventory()
    plain = planner.plan(Settings(model=str(model_path), gpus=[0, 1, 2, 3]), inv)
    s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], draft_model="mtp")
    p = planner.plan(s, inv)
    assert p["errors"] == [] and p["ok"]
    cfg = load_config(model_path)
    assert p["weights"] - plain["weights"] == (memory.mtp_layer_bytes(cfg, model_path) // 4
                                               + families.of(cfg).mtp_drafter_growth(cfg, model_path, 4))
    assert p["kv_tokens"] <= MEASURED_KV_MTP_4_GPUS <= p["kv_tokens_high"], (p["kv_tokens"], p["kv_tokens_high"])
    t = load_config(model_path).text
    layers = len(t.attention_layers)
    assert p["kv"] / p["kv_tokens"] == pytest.approx(plain["kv"] / plain["kv_tokens"] * (layers + 1) / layers,
                                                     rel=0.001)
    assert planner.profile_key(s, 1) != planner.profile_key(Settings(model=str(model_path), gpus=[0, 1, 2, 3]), 1)
    assert '"mtp"' in planner.profile_key(s, 1)
    assert any("1 to 7" in e for e in planner.plan(Settings(model=str(model_path), gpus=[0, 1, 2, 3],
                                                             draft_model="mtp", mtp_tokens=0), inv)["errors"])
    assert models.check(model_path).details["mtp"] is True
    assert models.check(model_path).details["mtp_tokens"] == 4
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "config.json").write_text((Path(model_path) / "config.json").read_text())
    (bare / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.x": "a.safetensors"}}))
    no = planner.plan(Settings(model=str(bare), gpus=[0, 1, 2, 3], draft_model="mtp"), inv)
    assert any("no MTP layer" in e for e in no["errors"])


def mixed_inventory(sizes):
    inv = fake_inventory(len(sizes))
    for g, size in zip(inv.gpus, sizes):
        g.memory_total = size
        g.memory_reserved = RESERVED.get(size, 0)
    return inv


@pytest.mark.model
def test_plan_for_gpus_of_different_sizes_uses_the_smallest(model_path):
    s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], max_model_len=262144)
    mixed = planner.plan(s, mixed_inventory([32 << 30, 32 << 30, 16 << 30, 16 << 30]))
    small = planner.plan(s, fake_inventory(mem=16 << 30))
    assert mixed["errors"] == [] and mixed["ok"]
    assert mixed["gpu_bytes"] == small["gpu_bytes"] and mixed["kv_tokens"] == small["kv_tokens"]
    assert any("different memory sizes (16 GiB and 32 GiB)" in w for w in mixed["warnings"])
    assert not any("different memory sizes" in w for w in small["warnings"])


@pytest.mark.model
def test_a_profile_is_kept_per_gpu_memory_size(model_path, tmp_path):
    s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], max_model_len=262144)
    profiles = planner.Profiles(tmp_path)
    profiles.put(s, 32 << 30, {"gpu_total": 31 << 30, "weights": 5 << 30, "drafter": 0, "graphs": 1 << 28,
                               "overhead": 1 << 30})
    assert planner.plan(s, fake_inventory(), profiles)["measured"]
    small = planner.plan(s, fake_inventory(mem=16 << 30), profiles)
    assert not small["measured"] and small["gpu_bytes"] < 16 << 30
    profiles.put(s, 16 << 30, {"gpu_total": 15 << 30, "weights": 5 << 30, "drafter": 0, "graphs": 1 << 28,
                               "overhead": 1 << 30})
    mixed = planner.plan(s, mixed_inventory([32 << 30, 16 << 30, 32 << 30, 16 << 30]), profiles)
    assert mixed["measured"] and mixed["gpu_bytes"] == 15 << 30


def test_prefix_cache_entries_are_counted_as_in_the_engine():
    assert memory.prefix_entries(8, True) == 24
    assert memory.prefix_entries(8, True, 5) == 5
    assert memory.prefix_entries(8, False, 5) == 0


def test_default_cache_entries_shrink_when_memory_is_tight():
    """With the host tier, the default entries take at most a tenth of the room for the KV cache and the states, and
    never fewer than one per stream while those take at most a quarter of the room; a number set by hand and a setup
    without the host tier keep theirs."""
    gib, slot = 2**30, 72 << 20
    assert memory.prefix_entries(8, True, 0, 5 * gib, slot, True) == 8
    assert memory.prefix_entries(8, True, 0, 12 * gib, slot, True) == 17
    assert memory.prefix_entries(8, True, 0, 40 * gib, slot, True) == 24
    assert memory.prefix_entries(8, True, 0, 5 * gib, slot, False) == 24
    assert memory.prefix_entries(8, True, 12, 5 * gib, slot, True) == 12
    assert memory.prefix_entries(8, False, 0, 5 * gib, slot, True) == 0


def test_default_cache_entries_fit_the_kv_cache_without_the_host_tier():
    """Without the host tier, three entries per stream that leave less than the smallest KV cache shrink as with the
    host tier, and further to what fits; none when the states of the streams fill the room. Numbers of Inkling 2
    Mini with its DFlash2 drafter on one GPU (213 MiB per state slot, 264 KiB per KV block)."""
    gib, slot, floor = 2**30, 213 << 20, 64 * (264 << 10)
    assert memory.prefix_entries(8, True, 0, int(5.2 * gib), slot, False, floor) == 8
    assert memory.prefix_entries(8, True, 0, 3 * gib, slot, False, floor) == 5
    assert memory.prefix_entries(8, True, 0, 2 * gib, slot, False, floor) == 0
    assert memory.prefix_entries(8, True, 0, 12 * gib, slot, False, floor) == 24
    assert memory.prefix_entries(8, True, 0, 3 * gib, slot, True, floor) == 3
    assert memory.prefix_entries(8, True, 30, 3 * gib, slot, False, floor) == 30


def test_default_cache_entries_leave_the_kv_cache_room_on_small_gpus():
    """Inkling 2 Mini UD-Q4_K_XL with DFlash2 on two 16 GB V100s (1.6 GiB of room, 95 MB per state slot, 8 streams,
    host tier on): one entry per stream left 5,648 KV tokens in 2.0.1; the default now keeps the entries that fit a
    quarter of the room. A room of 4 GiB keeps one per stream, a large room three."""
    room, slot = int(1.615 * 2**30), 95 * 10**6
    assert memory.prefix_entries(8, True, 0, room, slot, True, 64 * 4096) == 4
    assert memory.prefix_entries(8, True, 0, room // 4, slot, True, 64 * 4096) == 0
    assert memory.prefix_entries(8, True, 0, 4 << 30, slot, True, 64 * 4096) == 8
    assert memory.prefix_entries(8, True, 0, 20 * room, slot, True, 64 * 4096) == 24


@pytest.mark.model
def test_plan_counts_the_state_slots_the_engine_allocates(model_path):
    cfg = load_config(model_path)
    per_slot = memory.state_bytes_per_slot(cfg, 4)
    for prefix_cache, slots in ((True, 8 + 24), (False, 8)):
        s = Settings(model=str(model_path), gpus=[0, 1, 2, 3], max_num_seqs=8, prefix_cache=prefix_cache)
        p = planner.plan(s, fake_inventory())
        assert p["state"] == (slots + p["checkpoints"] + 1) * per_slot
        assert p["checkpoints"] > 0 if prefix_cache else p["checkpoints"] == 0


def test_the_plan_keeps_the_checkpoint_slots_of_the_engine(tmp_path):
    """The plan counts the state slots of the checkpoints of long prompts as the engine sizes them
    (memory.checkpoint_slots with the prefill budget and the mode): its KV tokens are those of memory.kv_blocks of the
    engine, and its state holds the slots of the streams, the entries and the checkpoints. Without the prefix cache
    there are none."""
    (tmp_path / "config.json").write_text(json.dumps(hub_config(max_position_embeddings=1_048_576)))
    cfg = load_config(tmp_path)
    for repeatable in (False, True):
        s = Settings(model=str(tmp_path), gpus=[0, 1, 2, 3], max_num_seqs=8, repeatable=repeatable,
                     kv_cache_dtype="int8")
        p, entries, per_slot, per_block, streams, checkpoints = planner.kv_plan(s, cfg, 4, 32 << 30, 8 << 30,
                                                                                2 << 30, None, 0, False)
        room = (32 << 30) - (8 << 30) - (2 << 30)
        engine = memory.kv_blocks(room, 8, per_slot, per_block, 1_048_576, 16, True, 0, True, s.prefill_budget,
                                  repeatable)
        assert checkpoints == memory.checkpoint_slots(room, 8, entries, per_slot, per_block, 1_048_576, 16,
                                                      s.prefill_budget, repeatable)[1] > 0
        assert (p.blocks, entries) == engine and p.state == (8 + entries + checkpoints + 1) * per_slot
    off = Settings(model=str(tmp_path), gpus=[0, 1, 2, 3], max_num_seqs=8, prefix_cache=False, kv_cache_dtype="int8")
    assert planner.kv_plan(off, cfg, 4, 32 << 30, 8 << 30, 2 << 30, None, 0, False)[5] == 0


def test_a_plan_never_promises_more_kv_cache_than_a_start_with_more_memory(tmp_path):
    """Past one request at the full context, more memory gives the checkpoints more slots, not the KV cache more
    tokens, until they have all of theirs: the engine's KV tokens (memory.kv_blocks) fall by a slot's worth each time
    one more slot fits. There the plan promises one request at the full context (memory.checkpoint_pinned), so no plan
    promises more than the engine keeps with as much memory or more: Mistral 5 Nano MXFP4 on 2 GPUs was planned at
    1,049,968 KV tokens without a slot, and its start kept 7 slots and 1,049,840 tokens."""
    (tmp_path / "config.json").write_text(json.dumps(hub_config(max_position_embeddings=1_048_576)))
    cfg = load_config(tmp_path)
    s = Settings(model=str(tmp_path), gpus=[0, 1, 2, 3], max_num_seqs=8, kv_cache_dtype="int8")
    gpu, reserve = 32 << 30, 2 << 30
    top = int(gpu * s.gpu_memory_utilization) - reserve
    per_slot, per_block = planner.kv_plan(s, cfg, 4, gpu, 8 << 30, reserve, None, 0, False)[2:4]
    engine = lambda room: memory.kv_blocks(room, 8, per_slot, per_block, 1_048_576, 16, True, 0, True,
                                           s.prefill_budget)[0] * 16
    low, high = 0, top
    while high - low > per_block:
        mid = (low + high) // 2
        low, high = (low, mid) if engine(mid) >= 1_048_576 else (mid, high)
    rooms = list(range(high - 2 * per_slot, high + 30 * per_slot, per_slot // 3))
    promised = [planner.kv_plan(s, cfg, 4, gpu, top - r, reserve, None, 0, False)[0].kv_tokens for r in rooms]
    kept = [engine(r) for r in rooms]
    assert any(a > b for a, b in zip(kept, kept[1:]))
    for j in range(len(rooms)):
        assert max(promised[: j + 1]) <= kept[j], (rooms[j] - high, max(promised[: j + 1]), kept[j])


@pytest.mark.model
def test_flash_next_splits_its_kv_heads_on_4_gpus(flash_next_path, monkeypatch):
    """On 4 GPUs the two ranks of each Flash-Next KV head keep half of its tokens each: the K and V part of a block
    halves; the positions and pooled indexer keys stay whole. SEVENTY_KV_SPLIT=0 turns it off."""
    cfg = load_config(flash_next_path)
    assert memory.kv_split(cfg, 4, 16) == 2
    assert memory.kv_split(cfg, 3, 16) == 1 and memory.kv_split(cfg, 2, 16) == 1
    whole = memory.kv_bytes_per_block(cfg, 16, "int8", 4, 1)
    half = memory.kv_bytes_per_block(cfg, 16, "int8", 4, 1, split=2)
    t = cfg.text
    assert whole - half == (len(t.attention_layers) + 1) * 2 * 8 * (t.head_dim + 4)
    monkeypatch.setenv("SEVENTY_KV_SPLIT", "0")
    assert memory.kv_split(cfg, 4, 16) == 1


STUB = r'''
import http.server, signal, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
port = int(sys.argv[sys.argv.index("--port") + 1])
mode = open(sys.argv[-1]).read().strip() if len(sys.argv) > 1 else "serve"
print("seventy-stage: weights loading stub", flush=True)
time.sleep(0.3)
print("seventy-stage: graphs capturing", flush=True)
if mode == "die":
    time.sleep(1.0)
    sys.exit(3)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def stub_engine(tmp_path, monkeypatch):
    script = tmp_path / "stub.py"
    script.write_text(STUB)
    mode = tmp_path / "mode"
    mode.write_text("serve")
    monkeypatch.setattr(Settings, "command",
                        lambda self: [sys.executable, str(script), "--port", str(self.port), str(mode)])
    return mode


def wait_for(sup, states, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if sup.status.state in states:
            return sup.status.state
        time.sleep(0.2)
    raise AssertionError(f"state {sup.status.state}, wanted {states}")


def test_supervisor_start_stop_crash_restart(tmp_path, stub_engine):
    """Start, refuse a second start, stop; a crash with auto restart on writes a report and starts again. The engine
    stops at the end even when an assertion fails (no stub engine outlives the test)."""
    sup = Supervisor(tmp_path / "home")
    s = Settings(model="/m", gpus=[0], port=free_port())
    try:
        sup.start(s)
        assert wait_for(sup, ("ready",)) == "ready"
        assert (tmp_path / "home" / "last_good.json").is_file()
        run_dir = tmp_path / "home" / "runs" / sup.status.run
        assert "seventy-stage: graphs" in (run_dir / "engine.log").read_text()
        with pytest.raises(RuntimeError):
            sup.start(s)
        sup.stop(timeout=10)
        assert sup.status.state == "cold" and sup.proc is None

        stub_engine.write_text("die")
        sup.auto_restart = True
        sup.start(s)
        wait_for(sup, ("crashed",))
        reports = sup.reports()
        assert reports and "exited with code 3" in reports[0]["reason"]
        assert "seventy-stage: weights" in sup.report(reports[0]["name"])["log_tail"]
        stub_engine.write_text("serve")
        assert wait_for(sup, ("ready",), timeout=40) == "ready"
        assert len(sup.status.restarts) == 1
    finally:
        sup.auto_restart = False
        sup.stop(timeout=10)


def hub_config(**text) -> dict:
    """A config.json of a qwen3_5 checkpoint as the Hub serves it, with the dtype in text_config only."""
    t = {"model_type": "qwen3_5_text", "attn_output_gate": True, "head_dim": 256, "hidden_act": "silu",
         "hidden_size": 1024, "intermediate_size": 4096, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
         "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 4,
         "linear_num_value_heads": 8, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
         "num_attention_heads": 8, "num_hidden_layers": 4, "num_key_value_heads": 4, "rms_norm_eps": 1e-6,
         "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                             "mrope_section": [11, 11, 10], "mrope_interleaved": True},
         "vocab_size": 4096, "dtype": "bfloat16"}
    t.update(text)
    return {"architectures": ["Qwen3_5ForCausalLM"], "text_config": t}


def test_classify_targets_and_drafters():
    from seventy.panel import models

    ok = models.classify(hub_config(), "r", "r", 10 << 30, True, True)
    assert ok.ok and ok.kind == "target" and ok.details["mtp"] is True and ok.details["gpu_counts"] == [1, 2, 3, 4]
    rope = {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [6, 5, 5],
            "mrope_interleaved": True}
    small_heads = models.classify(hub_config(head_dim=128, rope_parameters=rope), "r", "r", 1, True)
    assert not small_heads.ok and any("attention head size 128" in r for r in small_heads.reasons)
    moe = hub_config()
    moe["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
    assert not models.classify(moe, "r", "r", 1, True).ok
    assert models.classify(hub_config(), "r", "r", 0, False).reasons == ["no safetensors files", "no tokenizer.json"]
    assert ok.details["fits"] is None
    small = models.classify(hub_config(), "r", "r", 10 << 30, True, gpu_bytes=32 << 30, gpu_count=4)
    big = models.classify(hub_config(), "r", "r", 52 << 30, True, gpu_bytes=32 << 30, gpu_count=4)
    two = models.classify(hub_config(), "r", "r", 52 << 30, True, gpu_bytes=32 << 30, gpu_count=2)
    assert (small.details["fits"], big.details["fits"], two.details["fits"]) == ([1, 2, 3, 4], [2, 3, 4], [2])
    huge = models.classify(hub_config(), "r", "r", 66 << 30, True, gpu_bytes=32 << 30, gpu_count=2)
    assert huge.details["fits"] == []
    untied = models.classify(hub_config(vocab_size=1 << 20), "r", "r", 29 << 30, True, gpu_bytes=32 << 30, gpu_count=4)
    tied = models.classify(hub_config(vocab_size=1 << 20, tie_word_embeddings=True), "r", "r", 29 << 30, True,
                           gpu_bytes=32 << 30, gpu_count=4)
    assert (untied.details["fits"], tied.details["fits"]) == ([1, 2, 3, 4], [2, 3, 4])
    drafter = models.classify({"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}, "d", "d", 5,
                              False)
    assert drafter.ok and drafter.kind == "drafter"
    assert drafter.details["default_with"] is None and drafter.details["note"] is None


def test_a_drafter_named_in_the_recommended_list_carries_its_default_models_and_note():
    """The RadixArk DFlash2 drafter is the default only with RadixArk/Qwen4-35B-A3B-NVFP4, in the Hugging Face cache
    (org/name) and in a folder of its own name; the incoai drafters fit every model of their kind."""
    from seventy.panel import models

    raw = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}
    for name in ("RadixArk/Qwen4-35B-A3B-Dflash2", "Qwen4-35B-A3B-Dflash2"):
        d = models.classify(raw, "d", name, 5, False).details
        assert d["default_with"] == ("RadixArk/Qwen4-35B-A3B-NVFP4",) and "faster than the MTP layer for code" in d["note"]
    assert models.classify(raw, "d", "incoai/Qwen3.8-27B-DFlash2", 5, False).details["default_with"] is None


class FakeHub:
    """HfApi and HfFileSystem for check_remote: a repository's files (name -> bytes) and nothing written anywhere."""

    def __init__(self, files: dict):
        self.files = files

    def api(self, **kw):
        files = self.files

        class Api:
            def model_info(self, repo, revision=None, files_metadata=False):
                sib = [type("S", (), {"rfilename": k, "size": len(v)})() for k, v in files.items()]
                return type("I", (), {"siblings": sib})()
        return Api()

    def fs(self, **kw):
        import io

        files = self.files

        class Fs:
            def read_text(self, path):
                return files[path.split("/", 2)[2]].decode()

            def open(self, path, mode="rb", block_size=0):
                return io.BytesIO(files[path.split("/", 2)[2]])
        return Fs()


def test_check_remote_reads_only_the_config_and_index(monkeypatch, tmp_path):
    import huggingface_hub

    from seventy.panel import models

    index = {"weight_map": {"mtp.fc.weight": "a", "mtp.layers.0.mlp.down_proj.weight": "a"}}
    hub = FakeHub({"config.json": json.dumps(hub_config()).encode(), "tokenizer.json": b"{}",
                   "model.safetensors.index.json": json.dumps(index).encode(), "model-00001.safetensors": b"x" * 100})
    monkeypatch.setattr(huggingface_hub, "HfApi", hub.api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", hub.fs)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    info = models.check_remote("owner/model")
    assert info.ok and info.size == 100 and info.details["mtp"] is True
    assert not (tmp_path / "cache").exists()
    gguf = FakeHub({"model-Q4_K_M.gguf": b"x"})
    monkeypatch.setattr(huggingface_hub, "HfApi", gguf.api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", gguf.fs)
    listed = models.check_remote("owner/gguf")
    assert not listed.ok and listed.kind == "gguf" and "base model" in listed.reasons[0]
    assert listed.details["variants"][0]["reasons"] == []
    picked = models.check_remote("owner/gguf", only="Q4_K_M")
    assert picked.details["variants"][0]["reasons"][0] == \
        "the header cannot be read: the GGUF header ends before its last field (a truncated or partial file)"
    with pytest.raises(ValueError):
        models.check_remote("not a repo")


def _gguf_check(monkeypatch, read_text, model_info, gguf: bytes | None = None):
    """check_gguf_remote of a one-file GGUF repository with these Hub answers; gguf: the bytes of its file, whose
    header the check then reads."""
    import io

    import huggingface_hub

    from seventy.panel import models

    fs = type("Fs", (), {"read_text": read_text, "open": lambda self, path, mode="rb", block_size=0: io.BytesIO(gguf)})
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **kw: fs())
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kw: type("Api", (), {"model_info": model_info})())
    info = type("I", (), {"card_data": type("C", (), {"base_model": "o/base"})()})()
    return models.check_gguf_remote("o/m-GGUF", info, {"m-Q4_K_M.gguf": 100}, None, None, None,
                                    only="Q4_K_M" if gguf else None)


def _missing(*a, **k):
    raise FileNotFoundError("no such file")


def _status(code: int):
    def fail(*a, **k):
        from huggingface_hub.errors import HfHubHTTPError

        response = type("R", (), {"status_code": code, "reason_phrase": "", "headers": {}, "request": None})()
        raise HfHubHTTPError(f"status {code}", response=response)
    return fail


def test_gguf_check_tells_a_failed_hub_request_from_a_missing_base_model(monkeypatch):
    """The base model of a GGUF repository: a base that is not there gives the "names no base model" reason alone; a
    request that fails (no network, a status that is not 404) adds the failure with the repository's name ("tried");
    a program error is not caught."""
    def no_network(*a, **k):
        raise ConnectionError("no route")

    gone = _gguf_check(monkeypatch, _missing, _missing)
    assert not gone.ok and "names no base model with a config.json" in gone.reasons[0]
    assert "tried" not in gone.reasons[0]
    for fail, words in ((no_network, "ConnectionError: no route"), (_status(503), "HfHubHTTPError: status 503")):
        got = _gguf_check(monkeypatch, fail, _missing)
        assert got.reasons[0] == f"{gone.reasons[0]} (tried o/base: {words}; o/m: {words})"
        got = _gguf_check(monkeypatch, _missing, fail)
        assert got.reasons[0].startswith(f"{gone.reasons[0]} (tried o/base: {words}")
    assert _gguf_check(monkeypatch, _status(404), _status(404)).reasons[0] == gone.reasons[0]

    def bug(*a, **k):
        raise AttributeError("a program error")

    with pytest.raises(AttributeError):
        _gguf_check(monkeypatch, bug, _missing)


def test_gguf_check_reports_a_failed_mtp_file_lookup(monkeypatch, tmp_path):
    """The MTP file of ggml-org's repository of the base model: found, it joins the download; a repository that is
    not there means no MTP file; a failed request is in the details (mtp_problem), which the Models page shows."""
    from test_gguf import random_blocks, write_gguf

    config = json.dumps(hub_config())
    write_gguf(tmp_path / "m.gguf", {"general.architecture": "qwen4exp"},
               [("blk.1.ffn_gate_exps.weight", (32, 4, 2), "Q8_0", random_blocks("Q8_0", 4 * 2, 1).tobytes())])
    gguf = (tmp_path / "m.gguf").read_bytes()

    def found(self, repo, **k):
        return type("I", (), {"siblings": [type("S", (), {"rfilename": "mtp-base-Q8_0.gguf"})()]})()

    def check(model_info):
        return _gguf_check(monkeypatch, lambda self, path: config, model_info, gguf).details

    d = check(found)
    assert d["mtp_file"] == {"repo": "ggml-org/base-GGUF", "file": "mtp-base-Q8_0.gguf"} and d["mtp_problem"] is None
    d = check(_missing)
    assert d["mtp_file"] is None and d["mtp_problem"] is None
    d = check(_status(500))
    assert d["mtp_file"] is None
    assert d["mtp_problem"] == ("the MTP file of ggml-org/base-GGUF was not looked up (the download source "
                                "answered 500)")


def test_check_remote_refuses_packed_integer_weights_under_another_config(monkeypatch, tmp_path):
    """A repository whose config.json names a format that seventy reads, while its index holds GPTQ or AWQ tensors
    (Pentium95/Inkling-2-Mini-W4A16-g128-gptq: ModelOpt NVFP4 in config.json, w13_qweight experts), is refused
    before its download."""
    import huggingface_hub

    from seventy.panel import models

    index = {"weight_map": {"model.language_model.layers.0.mlp.experts.w13_qweight": "a"}}
    hub = FakeHub({"config.json": json.dumps(hub_config()).encode(), "tokenizer.json": b"{}",
                   "model.safetensors.index.json": json.dumps(index).encode(), "model-00001.safetensors": b"x" * 100})
    monkeypatch.setattr(huggingface_hub, "HfApi", hub.api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", hub.fs)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    info = models.check_remote("owner/model")
    assert not info.ok and "packed integers" in info.reasons[-1] and "w13_qweight" in info.reasons[-1]


def test_downloads_check_the_repository_first(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel import models

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    bad = models.ModelInfo("o/m", "o/m", "target", False, 1, ["architecture X is not supported"])
    monkeypatch.setattr(models, "check_remote", lambda *a, **k: bad)
    monkeypatch.setattr(models, "remote_is_gguf", lambda *a, **k: False)
    started = []
    monkeypatch.setattr(models.Downloads, "start",
                        lambda self, *a, **k: started.append(a) or models.Download("i", a[0], None, None))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        r = c.post("/api/downloads", json={"repo": "o/m"})
        assert r.status_code == 422 and "architecture X" in r.json()["detail"] and not started
        assert c.post("/api/downloads", json={"repo": "o/m", "force": True}).status_code == 200 and started
        assert c.post("/api/models/check-remote", json={"repo": "o/m"}).json()["reasons"] == bad.reasons


def test_forced_download_stops_when_the_file_list_cannot_be_read(tmp_path, monkeypatch):
    """A forced download asks the Hub for the file list (a GGUF repository downloads one variant only). When that
    request fails, the download does not start and the answer gives the failure."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel import models

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])

    def no_hub(*a, **k):
        raise ConnectionError("no route")

    monkeypatch.setattr(models, "remote_is_gguf", no_hub)
    started = []
    monkeypatch.setattr(models.Downloads, "start",
                        lambda self, *a, **k: started.append(a) or models.Download("i", a[0], None, None))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        r = c.post("/api/downloads", json={"repo": "o/g", "force": True})
        assert r.status_code == 502 and not started
        assert r.json()["detail"] == ("the file list of o/g cannot be read, so the download does not start: the "
                                      "download source cannot be reached")


def test_gguf_downloads_need_a_variant_and_reuse_the_check(tmp_path, monkeypatch):
    """A GGUF repository downloads only a chosen variant (never the whole repository, also with force). The download
    uses an earlier check of the repository (which lists the variants without reading their files) and reads the
    header of the chosen variant only; without an earlier check, it checks only the chosen variant."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel import models

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    variants = [{"name": n, "files": [f"{n}/m.gguf"], "size": 1, "reasons": []} for n in ("Q4_K_M", "Q8_0")]
    gguf = models.ModelInfo("o/g", "o/g", "gguf", True, 2, [],
                            {"variants": variants, "base_model": "o/base", "mtp_file": None, "mmproj_file": None})
    checks = []

    def check(*a, **k):
        if a[6]:
            a[6]("Reading the headers of the GGUF files", 1, 2)
        checks.append(a[7])
        return gguf

    monkeypatch.setattr(models, "check_remote", check)
    monkeypatch.setattr(models, "remote_is_gguf", lambda *a, **k: True)
    started = []
    monkeypatch.setattr(models.Downloads, "start",
                        lambda self, *a, **k: started.append(k["gguf"]) or models.Download("i", a[0], None, None))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "a"), base_url=LOCAL) as c:
        r = c.post("/api/downloads", json={"repo": "o/g"})
        assert r.status_code == 422 and "2 variants (Q4_K_M, Q8_0)" in r.json()["detail"] and not started
        r = c.post("/api/downloads", json={"repo": "o/g", "force": True})
        assert r.status_code == 422 and "GGUF repository" in r.json()["detail"] and not started
        assert c.post("/api/downloads", json={"repo": "o/g", "variant": "Q8_0"}).status_code == 200
        assert started[-1]["variant"] == "Q8_0" and checks == [None, "Q8_0"]
        assert c.get("/api/models/check-progress?id=x").json() == {}
    checks.clear()
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "b"), base_url=LOCAL) as c:
        assert c.post("/api/downloads", json={"repo": "o/g", "variant": "Q4_K_M", "check_id": "x"}).status_code == 200
        assert started[-1]["variant"] == "Q4_K_M" and checks == ["Q4_K_M"]


def test_a_gguf_download_takes_the_chosen_ngram_table(tmp_path, monkeypatch):
    """A build whose split model keeps its last file apart (ISTA-DASLab's ngram/ tables) downloads with the table that
    the Models page pill chose (body "table"), else the variant's first (largest) one, linked under the missing file's
    name; a file that is not one of its tables is refused before the download."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel import models

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    as_name = "m-Q4_K_S-00002-of-00002.gguf"
    tables = [{"file": "ngram/m-ngram-BF16.gguf", "size": 41, "as": as_name},
              {"file": "ngram/m-ngram-Q8_0.gguf", "size": 22, "as": as_name}]
    variant = {"name": "Q4_K_S", "files": ["m-Q4_K_S-00001-of-00002.gguf"], "size": 61, "reasons": [],
               "tables": tables, "table": tables[0]["file"]}
    gguf = models.ModelInfo("o/g", "o/g", "gguf", True, 2, [],
                            {"variants": [variant], "base_model": "o/base", "mtp_file": None, "mmproj_file": None})
    monkeypatch.setattr(models, "check_remote", lambda *a, **k: gguf)
    started = []
    monkeypatch.setattr(models.Downloads, "start",
                        lambda self, *a, **k: started.append(k["gguf"]) or models.Download("i", a[0], None, None))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "a"), base_url=LOCAL) as c:
        assert c.post("/api/downloads", json={"repo": "o/g", "variant": "Q4_K_S"}).status_code == 200
        assert started[-1]["table"] == {"file": "ngram/m-ngram-BF16.gguf", "as": as_name}
        body = {"repo": "o/g", "variant": "Q4_K_S", "table": "ngram/m-ngram-Q8_0.gguf"}
        assert c.post("/api/downloads", json=body).status_code == 200
        assert started[-1]["table"] == {"file": "ngram/m-ngram-Q8_0.gguf", "as": as_name}
        r = c.post("/api/downloads", json=dict(body, table="ngram/other.gguf"))
        assert r.status_code == 422 and "not one of its n-gram tables" in r.json()["detail"] and len(started) == 2


def test_panel_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    with TestClient(panel.create_app("0.0.0.0", tmp_path / "lan")) as c:
        assert c.get("/api/state").json()["token_required"] is False
    open_app = panel.create_app("0.0.0.0", tmp_path / "net", require_token=True)
    with TestClient(open_app) as c:
        assert c.get("/api/state").status_code == 401
        token = (tmp_path / "net" / "ui_token").read_text().strip()
        r = c.get("/api/state", headers={"X-Seventy-Token": token})
        assert r.status_code == 200 and r.json()["token_required"] is True
        assert c.get("/").status_code == 200
    assert oct((tmp_path / "net").stat().st_mode & 0o777) == "0o700"
    local = panel.create_app("127.0.0.1", tmp_path / "local")
    with TestClient(local, base_url=LOCAL) as c:
        st = c.get("/api/state").json()
        assert st["status"]["state"] == "cold" and st["token_required"] is False
        assert "app.js" in c.get("/").text
        assert c.get("/static/app.css").status_code == 200
        assert c.get("/static/../app.py").status_code == 404
        r = c.post("/api/plan", json={"model": str(tmp_path / "nothing"), "gpus": [0]})
        assert r.status_code == 200 and r.json()["errors"]
        assert c.post("/api/start", json={"model": str(tmp_path / "nothing"), "gpus": [0]}).status_code == 400
        prefs = c.post("/api/prefs", json={"instance_name": "lab", "hf_endpoint": "https://example.invalid"}).json()
        assert prefs["instance_name"] == "lab"
        assert c.get("/api/state").json()["instance_name"] == "lab"
        assert c.post("/api/downloads", json={"repo": "not a repo"}).status_code == 400
        assert c.post("/api/api_key").json()["api_key"].startswith("sk-")
        assert isinstance(c.get("/api/history?seconds=300").json(), list)
        assert c.get("/api/totals").json() is None
        assert c.post("/api/totals/reset").json() is None


TREE_STUB = r'''
import http.server, signal, subprocess, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
port = int(sys.argv[sys.argv.index("--port") + 1])
worker = subprocess.Popen([sys.executable, "-c",
                           "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(600)"])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *a):
        pass
try:
    http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
except KeyboardInterrupt:
    time.sleep(1.0)
    worker.terminate()
    worker.wait()
    print(f"stub: stopped cleanly, worker {worker.pid}", flush=True)
'''


def test_panel_shutdown_stops_the_engine_and_waits_for_its_processes(tmp_path, monkeypatch):
    """The panel's shutdown (Ctrl+C, systemctl stop) stops the engine and its workers before the panel exits."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    script = tmp_path / "tree.py"
    script.write_text(TREE_STUB)
    monkeypatch.setattr(Settings, "command", lambda self: [sys.executable, str(script), "--port", str(self.port)])
    monkeypatch.setattr(hardware, "sample", lambda: [])
    app = panel.create_app("127.0.0.1", tmp_path / "home")
    with TestClient(app, base_url=LOCAL):
        sup = app.state.supervisor
        sup.start(Settings(model="/m", gpus=[0], port=free_port()))
        assert wait_for(sup, ("ready",)) == "ready"
        pid, run = sup.status.pid, sup.status.run
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)
    log = (tmp_path / "home" / "runs" / run / "engine.log").read_text()
    assert "stub: stopped cleanly" in log
    assert sup.status.state == "cold" and sup.status.exit_code == 0


def test_vision_off_in_the_command_the_profile_and_the_plan(model_path, tmp_path):
    """The Vision tower option: off adds --no-vision to the engine command and gives a memory profile of its own
    (on keeps the profile key of earlier versions); the plan's weights shrink by the vision tower's share of each
    GPU, so the KV cache grows."""
    assert "--no-vision" not in Settings(model="/m", gpus=[0]).command()
    assert "--no-vision" in Settings(model="/m", gpus=[0], vision=False).command()
    on = Settings(model=str(model_path), gpus=[0])
    off = Settings(model=str(model_path), gpus=[0], vision=False)
    key = [str(Path(model_path).resolve()), None, 1, "int8", 1]
    assert planner.profile_key(on, 1) == json.dumps(key)
    assert planner.profile_key(off, 1) != planner.profile_key(on, 1)
    inv = fake_inventory()
    for gpus in ([0], [0, 1, 2, 3]):
        a = planner.plan(Settings(model=str(model_path), gpus=gpus), inv)
        b = planner.plan(Settings(model=str(model_path), gpus=gpus, vision=False), inv)
        assert a["ok"] and b["ok"]
        assert a["weights"] - b["weights"] == memory.vision_bytes(model_path) // len(gpus) > 0
        assert b["kv_tokens"] > a["kv_tokens"]


def test_vision_bytes_counts_only_the_vision_tower(tmp_path):
    """memory.vision_bytes: the model.visual.* tensors of the checkpoint files."""
    import torch
    from safetensors.torch import save_file

    save_file({"model.visual.blocks.0.w": torch.zeros(10, 4, dtype=torch.float16),
               "model.language_model.layers.0.w": torch.zeros(100, 4, dtype=torch.float16)},
              str(tmp_path / "model.safetensors"))
    assert memory.vision_bytes(tmp_path) == 10 * 4 * 2


def test_expert_offload_in_the_command_the_profile_and_the_plan(tmp_path):
    """Experts in host memory: the engine option, a memory profile of its own, an error for models whose experts
    cannot leave the GPU, and for a MoE checkpoint less GPU memory and the experts' bytes in host memory."""
    assert "--expert-offload" not in Settings(model="/m", gpus=[0]).command()
    cmd = Settings(model="/m", gpus=[0], expert_offload=0.25).command()
    assert cmd[cmd.index("--expert-offload") + 1] == "0.25"
    key = planner.profile_key(Settings(model="/m", gpus=[0], expert_offload=0.25), 1)
    assert "expert offload" in key and key != planner.profile_key(Settings(model="/m", gpus=[0]), 1)


def test_expert_offload_plan_for_the_real_moe_checkpoint(flash_next_path):
    from seventy.config import load_config

    inv = fake_inventory()
    base = planner.plan(Settings(model=str(flash_next_path), gpus=[0, 1, 2, 3]), inv)
    off = planner.plan(Settings(model=str(flash_next_path), gpus=[0, 1, 2, 3], expert_offload=0.25), inv)
    assert base["ok"] and off["ok"] and off["errors"] == []
    cfg = load_config(flash_next_path)
    gpu, host = memory.offload_split(flash_next_path, cfg, 4, 0.25)
    assert off["weights"] < base["weights"] and off["host_experts"] == host > 0
    assert off["kv_tokens"] > base["kv_tokens"]
    assert base["host_table"] == memory.host_table_bytes(flash_next_path) > 0


def test_expert_offload_is_refused_for_a_dense_model(model_path):
    p = planner.plan(Settings(model=str(model_path), gpus=[0], expert_offload=0.25), fake_inventory())
    assert any("host memory" in e for e in p["errors"])


def test_a_drafter_for_another_model_is_refused(model_path, flash_next_path, drafter_path, tmp_path):
    """The 27B's DFlash2 drafter fits the 27B; a drafter of another hidden size that reads a layer past the 27B's
    64 does not; nor does the 27B's drafter fit Flash-Next (a Qwen4-Exp model: its card names a model of the other
    architecture, and its hidden size differs): the plan refuses it."""
    from seventy.config import load_config

    assert memory.drafter_problems(load_config(model_path), drafter_path) == []
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 2560,
                                                      "dflash_config": {"target_layer_ids": [1, 70]}}))
    bad = memory.drafter_problems(load_config(model_path), tmp_path)
    assert any("hidden size 2560" in b for b in bad) and any("reads layer 70" in b for b in bad)
    bad = memory.drafter_problems(load_config(flash_next_path), drafter_path)
    assert any("another architecture" in b for b in bad) and any("hidden size 5120" in b for b in bad)
    p = planner.plan(Settings(model=str(flash_next_path), gpus=[0, 1, 2, 3], draft_model=str(drafter_path)),
                     fake_inventory())
    assert any("another architecture" in e for e in p["errors"])


def test_probes_run_in_the_background_and_feed_the_plan(model_path, tmp_path, monkeypatch):
    """Probes.run measures in a process of its own (here a fake that prints the JSON) and keeps the result per model
    and GPU count; the plan then takes its weights from the probe; a failed probe is reported and not run again."""
    import subprocess

    calls = []
    from seventy import memory

    result = {"version": memory.PROBE_VERSION, "seventy": seventy.__version__, "tp": 4, "vision": 0, "base": 1 << 30,
              "mtp": 0, "layer": {"x": 1 << 28},
              "experts": {"x": 0}, "experts_per_rank": 0, "count": {"x": 64}}

    def fake_run(cmd, env, **kw):
        calls.append((cmd, env["CUDA_VISIBLE_DEVICES"]))
        return subprocess.CompletedProcess(cmd, 0, "noise\n" + json.dumps(result) + "\n", "")

    monkeypatch.setattr(planner.subprocess, "run", fake_run)
    probes = planner.Probes(tmp_path)
    s = Settings(model=str(model_path), gpus=[2, 3, 0, 1])
    assert probes.status(s.model, 4) == "none"
    probes.run(s.model, 4, 2)
    for _ in range(100):
        if not probes.running:
            break
        time.sleep(0.05)
    assert probes.status(s.model, 4) == "measured" and calls[0][1] == "2" and "seventy.probe" in calls[0][0]
    p = planner.plan(s, fake_inventory(), None, probes)
    assert p["weights_source"] == "probe" and p["weights"] == (1 << 30) + 64 * (1 << 28)
    stored = json.loads((tmp_path / "probes.json").read_text())
    (tmp_path / "probes.json").write_text(json.dumps({k: {**v, "version": 1} for k, v in stored.items()}))
    assert probes.get(s.model, 4) is None and probes.status(s.model, 4) == "none"
    from test_panel_families import OOM_IDLE

    monkeypatch.setattr(planner.subprocess, "run",
                        lambda cmd, env, **kw: subprocess.CompletedProcess(cmd, 1, "", OOM_IDLE + "\n"))
    probes.run(s.model, 2, 0)
    for _ in range(100):
        if not probes.running:
            break
        time.sleep(0.05)
    assert probes.status(s.model, 2) == "failed: does not fit on 2 GPUs: one GPU's share is more than its memory"
    probes.run(s.model, 2, 0)
    assert not probes.running


def test_settings_command_has_every_engine_option():
    """The options of the Start page reach the engine command: YaRN, the activation reserve, the prefix cache
    entries, the reply limit, the expert profile and the chat template options (with thinking off and the toggle of
    earlier thinking merged in: the toggle wins over the same key in the options)."""
    s = Settings(model="/m", gpus=[0], yarn_factor=2.0, activation_reserve=1.5, cache_entries=12,
                 max_tokens_default=4096, expert_offload=0.25, expert_profile="/p.json", thinking=False,
                 preserve_thinking=False,
                 chat_template_kwargs={"reasoning_effort": "medium", "preserve_thinking": True})
    cmd = s.command()
    pairs = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith("--")}
    assert pairs["--yarn-factor"] == "2" and pairs["--activation-reserve"] == "1.5"
    assert pairs["--cache-entries"] == "12" and pairs["--max-tokens-default"] == "4096"
    assert pairs["--expert-profile"] == "/p.json"
    assert json.loads(pairs["--default-chat-template-kwargs"]) == {"reasoning_effort": "medium",
                                                                   "preserve_thinking": False, "enable_thinking": False}
    plain = Settings(model="/m", gpus=[0], yarn_factor=1.0).command()
    for option in ("--yarn-factor", "--activation-reserve", "--cache-entries", "--max-tokens-default",
                   "--expert-profile", "--temperature", "--top-k", "--presence-penalty", "--repetition-penalty"):
        assert option not in plain
    assert json.loads(plain[plain.index("--default-chat-template-kwargs") + 1]) == {"preserve_thinking": True}


def test_settings_command_has_prefetch_only_where_it_runs():
    """Expert prefetch reaches the engine command only with experts in host memory."""
    on = Settings(model="/m", gpus=[0, 1], expert_offload=0.5, expert_prefetch=2).command()
    pairs = {on[i]: on[i + 1] for i in range(len(on) - 1) if on[i].startswith("--")}
    assert pairs["--expert-prefetch"] == "2"
    off = Settings(model="/m", gpus=[0], expert_offload=0.0, expert_prefetch=2).command()
    assert "--expert-prefetch" not in off


def test_settings_command_has_the_sampling_settings():
    """The sampling fields of the Start page reach the engine command under the OpenAI and vLLM field names, the
    values that change nothing included (the panel starts the engine with the values that it shows)."""
    s = Settings(model="/m", gpus=[0], temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=2.0,
                 frequency_penalty=0.0, repetition_penalty=1.0)
    cmd = s.command()
    pairs = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith("--")}
    assert {k: pairs[k] for k in ("--temperature", "--top-p", "--top-k", "--min-p", "--presence-penalty",
                                  "--frequency-penalty", "--repetition-penalty")} == {
        "--temperature": "1", "--top-p": "0.95", "--top-k": "20", "--min-p": "0", "--presence-penalty": "2",
        "--frequency-penalty": "0", "--repetition-penalty": "1"}
    assert Settings.from_dict({"model": "/m", "gpus": [0], "presence_penalty": 1.5}).presence_penalty == 1.5
    s = Settings(model="/m", gpus=[0], penalty_window=64, thinking_budget=16384)
    cmd = s.command()
    assert cmd[cmd.index("--penalty-window") + 1] == "64" and cmd[cmd.index("--thinking-budget") + 1] == "16384"
    assert "--penalty-window" not in Settings(model="/m", gpus=[0], penalty_window=0).command()


def test_model_details_have_the_sampling_of_generation_config():
    """The panel fills its sampling fields from the model's generation_config.json: only the sampling settings."""
    from seventy.panel import models

    gen = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5,
           "eos_token_id": [1, 2], "repetition_penalty": None}
    info = models.classify(hub_config(), "r", "r", 10 << 30, True, True, gen)
    assert info.details["sampling"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
    assert models.classify(hub_config(), "r", "r", 10 << 30, True, True).details["sampling"] == {}


@pytest.mark.model
def test_plan_follows_yarn_the_reserve_and_the_cache_entries(model_path):
    """YaRN raises the context limit, a reserve set by hand replaces the estimate (with a warning when it is below
    it), and more prefix cache entries take KV cache memory."""
    inv = fake_inventory()
    base = planner.plan(Settings(model=str(model_path), gpus=[0, 1]), inv)
    yarn = planner.plan(Settings(model=str(model_path), gpus=[0, 1], yarn_factor=2.0, max_model_len=524288), inv)
    assert base["max_model_len"] == 262144 and yarn["errors"] == [] and yarn["max_model_len"] == 524288
    assert planner.plan(Settings(model=str(model_path), gpus=[0, 1], max_model_len=524288), inv)["errors"]
    assert planner.plan(Settings(model=str(model_path), gpus=[0, 1], yarn_factor=9.0), inv)["errors"]
    low = planner.plan(Settings(model=str(model_path), gpus=[0, 1], activation_reserve=0.25), inv)
    assert low["reserve"] == 1 << 28 and low["kv_tokens"] > base["kv_tokens"]
    assert any("set by hand" in w for w in low["warnings"])
    more = planner.plan(Settings(model=str(model_path), gpus=[0, 1], cache_entries=64), inv)
    assert more["state"] > base["state"] and more["kv_tokens"] < base["kv_tokens"]


def test_recommended_models_are_found_installed(tmp_path):
    """The recommended list marks a model installed when the scan has its Hugging Face cache folder, and a GGUF
    variant when the scan has the folder that the panel's download makes for it, or another folder whose source file
    names the variant."""
    from seventy.panel import models

    org, name = models.RECOMMENDED[0]["repo"].split("/")
    gguf = next(r for r in models.RECOMMENDED if r["variant"])
    folder = tmp_path / f"{gguf['repo'].split('/')[-1]}-{gguf['variant']}"
    folder.mkdir()
    found = [models.ModelInfo(f"/cache/models--{org}--{name}/snapshots/abc", name, "target", True, 1),
             models.ModelInfo(str(folder), folder.name, "target", False, 1, ["no"])]
    rec = {r["key"]: r for r in models.recommended(found, tmp_path)}
    assert rec[models.RECOMMENDED[0]["key"]]["installed"] and rec[models.RECOMMENDED[0]["key"]]["ok"]
    assert rec[gguf["key"]]["installed"] and not rec[gguf["key"]]["ok"]
    assert not any(r["installed"] for r in rec.values() if r["drafter"])
    assert {r["key"] for r in models.RECOMMENDED} == {"27b", "qwen4-35b-a3b-nvfp4",
                                                      "qwen4-35b-a3b", "flash-next", "flash-next-coder", "nano",
                                                      "nano-mxfp4", "nano-ud-q3", "nano-ud-iq2", "inkling-2-mini",
                                                      "inkling-2-mini-q4",
                                                      "inkling-2-mini-nvfp4", "inkling-2-mini-q4km", "minicpm5-15b",
                                                      "minicpm5-15b-q8", "minicpm5-15b-q4", "minicpm5-2b-q8",
                                                      "minicpm5-1b-q8"}
    source = tmp_path / "elsewhere"
    source.mkdir()
    (source / models.GGUF_SOURCE).write_text(f"{gguf['repo']}\n{gguf['variant']}\n")
    rec = {r["key"]: r for r in models.recommended([models.ModelInfo(str(source), "e", "target", True, 1)], None)}
    assert rec[gguf["key"]]["installed"] and rec[gguf["key"]]["path"] == str(source)


def test_a_folder_with_missing_weight_files_is_not_ready(tmp_path):
    from seventy.panel import models

    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"")
    assert models.missing_files(tmp_path) == ["model-00002-of-00002.safetensors"]


def test_gguf_gpu_bytes_counts_the_blocks_that_stay_on_the_gpu():
    """Experts, projections (the Gated DeltaNet output projection too) and the output head as stored; norms at FP16;
    the PLE table and a block-quantized embedding table in host memory; a tied head as a GPU copy of the embedding
    table."""
    q = memory.gguf_gpu_bytes
    gpu, host = q([("blk.0.ffn_up_exps.weight", (256, 8, 4), "Q4_K"), ("blk.0.attn_qkv.weight", (256, 64), "Q8_0"),
                   ("blk.0.ssm_out.weight", (256, 64), "Q8_0"), ("blk.0.attn_norm.weight", (256,), "F32"),
                   ("token_embd.weight", (256, 100), "Q8_0"), ("output.weight", (256, 100), "Q6_K"),
                   ("per_layer_token_embd.weight", (256, 10), "Q8_0")])
    assert host == 10 * 8 * 34 + 100 * 8 * 34
    assert gpu == 32 * 144 + 64 * 8 * 34 + 64 * 8 * 34 + 2 * 256 + 100 * 210
    tied, tied_host = q([("token_embd.weight", (256, 100), "Q8_0")])
    assert (tied, tied_host) == (100 * 8 * 34, 100 * 8 * 34)


def test_gguf_gpu_bytes_of_inkling_count_the_embedding_and_the_head_in_fp16():
    """Inkling 2 keeps the embedding table and the output head of a GGUF file in FP16 on the GPU (unsloth's
    UD-Q4_K_XL: the engine's weights were 1.6 GiB over the estimate of the blocks). Other families keep a
    block-quantized embedding table in host memory and the head in its blocks."""
    tensors = [("blk.0.ffn_up_exps.weight", (256, 8, 4), "Q4_K"), ("token_embd.weight", (256, 100), "Q8_0"),
               ("output.weight", (256, 100), "Q8_0")]
    gpu, host = memory.gguf_gpu_bytes(tensors, fp16_tables=True)
    assert (gpu, host) == (32 * 144 + 2 * (2 * 256 * 100), 0)
    tied, _ = memory.gguf_gpu_bytes(tensors[:2], fp16_tables=True)
    assert tied == 32 * 144 + 2 * (2 * 256 * 100)
    assert memory.gguf_tables_on_gpu("inkling2_loop")
    assert not any(memory.gguf_tables_on_gpu(a) for a in ("minicpm5_moe", "llama", "qwen35moe", "nemochonk", None))


def test_expert_profile_check_takes_only_a_profile_of_the_model_or_a_new_file(qwen4_path, model_path, tmp_path):
    """The panel uses an expert profile file only after this check: a profile of the selected model, or a new file in
    a folder that can be written; not a folder, a file that is not a profile (it would stop the engine at start), a
    profile of another model (it would be replaced), or a path in a missing folder."""
    from seventy.config import load_config
    from seventy.model.moe import PROFILE_VERSION, profile_key
    from seventy.panel import models

    cfg = load_config(qwen4_path).text
    key = profile_key(cfg)
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"version": PROFILE_VERSION, "key": key,
                                "counts": {"model.layers.0.mlp": [1] * cfg.num_experts}}))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"version": PROFILE_VERSION, "key": {**key, "experts": key["experts"] + 1},
                                 "counts": {}}))
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    check = lambda p, m=qwen4_path: models.check_expert_profile(str(p), str(m))
    assert check(good)["ok"] and check(good)["path"] == str(good)
    assert check(tmp_path / "new.json")["ok"]
    assert not check(other)["ok"] and "another model" in check(other)["message"]
    assert not check(broken)["ok"] and not check(tmp_path)["ok"] and not check(tmp_path / "no" / "x.json")["ok"]
    assert not check("")["ok"] and not check(good, model_path)["ok"]


def test_drafter_base_from_its_card(tmp_path):
    """memory.drafter_base reads base_model from a model card's front matter (a value or the first list item);
    drafter_for_exp tells the Qwen4-Exp bases (Qwen4, Flash-Next) from the others."""
    (tmp_path / "README.md").write_text("---\nlibrary_name: sglang\nbase_model: Qwen/Qwen4-35B-A3B\n---\n# x\n")
    assert memory.drafter_base(tmp_path) == "Qwen/Qwen4-35B-A3B" and memory.drafter_for_exp("Qwen/Qwen4-35B-A3B")
    (tmp_path / "README.md").write_text("---\nbase_model:\n  - Qwen/Qwen3.6-35B-A3B\ninference: false\n---\n")
    assert memory.drafter_base(tmp_path) == "Qwen/Qwen3.6-35B-A3B"
    assert memory.drafter_for_exp("Qwen/Qwen3.6-35B-A3B") is False and memory.drafter_for_exp(None) is None
    (tmp_path / "README.md").write_text("# no front matter\n")
    assert memory.drafter_base(tmp_path) is None


def test_history_buckets_keep_their_values_from_one_refresh_to_the_next(tmp_path, monkeypatch):
    """The dashboard asks for the history every 2 seconds. Buckets counted from the clock keep their means when a new
    sample arrives, so the chart lines do not move; only the newest bucket (and the oldest, as the range moves on)
    changes."""
    from seventy.panel import telemetry

    tele = telemetry.Telemetry(tmp_path, lambda: None)
    clock = [10_000.0]
    monkeypatch.setattr(telemetry.time, "time", lambda: clock[0])
    for i in range(1800):
        tele.samples.append({"t": 10_000.0 - 3600 + 2 * i, "cpu": float(i % 7), "engine": None, "gpus": []})
    before = {round(r["t"], 3): r["cpu"] for r in tele.history(3600, 600)}
    tele.samples.append({"t": 10_002.0, "cpu": 50.0, "engine": None, "gpus": []})
    clock[0] = 10_002.0
    after = {round(r["t"], 3): r["cpu"] for r in tele.history(3600, 600)}
    common = sorted(set(before) & set(after))[1:-1]
    assert len(common) > 590 and all(before[t] == after[t] for t in common)


def test_gguf_folders_of_two_owners_with_one_repository_name_stay_apart(tmp_path):
    """Two owners' GGUF repositories of the same name and variant get two model folders, not one with both sets of
    links; the first keeps the short name."""
    from seventy.panel import models

    first = models.gguf_folder(tmp_path, "AtomicChat/M-GGUF", "Q4_K_M")
    assert first == tmp_path / "M-GGUF-Q4_K_M"
    first.mkdir()
    (first / models.GGUF_SOURCE).write_text("AtomicChat/M-GGUF\nQ4_K_M\n")
    assert models.gguf_folder(tmp_path, "AtomicChat/M-GGUF", "Q4_K_M") == first
    assert models.gguf_folder(tmp_path, "OpenUncensored/M-GGUF", "Q4_K_M") == tmp_path / "OpenUncensored-M-GGUF-Q4_K_M"
    assert models.gguf_folder(tmp_path, "o/M-GGUF", "sub/Q4") == tmp_path / "M-GGUF-sub-Q4"


def test_download_source_pills_and_saved_settings(tmp_path, monkeypatch):
    """The Settings page's download source: settings of 1.10 and 2.0 (hf_endpoint only) load as a custom mirror when
    they name an address, else as Hugging Face; HF_ENDPOINT shows as the custom address; Hugging Face uses
    huggingface.co even when HF_ENDPOINT is set; a custom mirror needs an http or https address."""
    import json

    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    old = tmp_path / "old"
    old.mkdir()
    (old / "prefs.json").write_text(json.dumps({"hf_endpoint": "http://mirror.invalid:8088", "instance_name": "lab"}))
    with TestClient(panel.create_app("127.0.0.1", old), base_url=LOCAL) as c:
        p = c.get("/api/prefs").json()
        assert (p["download_source"], p["hf_endpoint"], p["instance_name"]) == ("custom", "http://mirror.invalid:8088",
                                                                                 "lab")
        st = c.get("/api/state").json()
        assert st["download_endpoint"] == "http://mirror.invalid:8088"
        p = c.post("/api/prefs", json={"download_source": "huggingface", "hf_endpoint": "http://mirror.invalid:8088"})
        assert p.json()["download_source"] == "huggingface"
        assert c.get("/api/state").json()["download_endpoint"] == panel.HUB_URL
        assert c.get("/api/prefs").json()["hf_endpoint"] == "http://mirror.invalid:8088"
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "prefs.json").write_text(json.dumps({"hf_endpoint": "", "autostart": False}))
    with TestClient(panel.create_app("127.0.0.1", empty), base_url=LOCAL) as c:
        p = c.get("/api/prefs").json()
        assert (p["download_source"], p["hf_endpoint"], p["autostart"]) == ("huggingface", "", False)
        assert c.post("/api/prefs", json={"download_source": "custom", "hf_endpoint": " "}).status_code == 400
        assert c.post("/api/prefs", json={"download_source": "custom", "hf_endpoint": "mirror:80"}).status_code == 400
        assert c.post("/api/prefs", json={"download_source": "elsewhere"}).status_code == 400
        assert c.get("/api/prefs").json()["download_source"] == "huggingface"
        monkeypatch.setenv("HF_ENDPOINT", "http://env-mirror.invalid")
        p = c.get("/api/prefs").json()
        assert (p["download_source"], p["hf_endpoint"]) == ("custom", "http://env-mirror.invalid")
        c.post("/api/prefs", json={"download_source": "huggingface", "hf_endpoint": p["hf_endpoint"]})
        assert c.get("/api/state").json()["download_endpoint"] == panel.HUB_URL
        c.post("/api/prefs", json={"download_source": "custom", "hf_endpoint": "https://other.invalid/ "})
        assert c.get("/api/state").json()["download_endpoint"] == "https://other.invalid/"


def test_automatic_starts_are_independent_settings(tmp_path, monkeypatch):
    """The two automatic start switches of the Settings page are independent: the crash restart does not need the
    start of the last good engine at panel start, so the page enables both switches always."""
    from dataclasses import asdict

    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    home = tmp_path / "home"
    home.mkdir()
    (home / "prefs.json").write_text(json.dumps({"autostart": False, "auto_restart": True}))
    (home / "last_good.json").write_text(json.dumps(asdict(Settings(model="/m", gpus=[0], port=free_port()))))
    with TestClient(panel.create_app("127.0.0.1", home), base_url=LOCAL) as c:
        st = c.get("/api/state").json()
        assert (st["status"]["state"], st["autostart"], st["auto_restart"]) == ("cold", False, True)
        assert st["last_good"] is not None
        for autostart, auto_restart in ((False, True), (True, False), (False, False), (True, True)):
            c.post("/api/prefs", json={"autostart": autostart, "auto_restart": auto_restart})
            st = c.get("/api/state").json()
            assert (st["autostart"], st["auto_restart"]) == (autostart, auto_restart)


def test_a_failed_automatic_start_is_reported(tmp_path, monkeypatch):
    """The automatic start of the last good settings at panel start: when it fails before the engine process runs,
    the status says so with the reason and an error report holds the traceback (it was dropped without a word)."""
    from dataclasses import asdict

    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel import supervisor

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])

    def no_disk(self, settings):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(supervisor.Supervisor, "_launch", no_disk)
    home = tmp_path / "home"
    home.mkdir()
    (home / "prefs.json").write_text(json.dumps({"autostart": True}))
    (home / "last_good.json").write_text(json.dumps(asdict(Settings(model="/m", gpus=[0], port=free_port()))))
    with TestClient(panel.create_app("127.0.0.1", home), base_url=LOCAL) as c:
        st = c.get("/api/state").json()["status"]
        assert st["state"] == "crashed"
        assert st["detail"] == "the engine did not start: OSError: [Errno 28] No space left on device"
        report = c.get("/api/reports").json()[0]
        assert report["reason"] == st["detail"] and report["name"] == st["last_report"]


def test_settings_page_shows_the_mirror_address_always_and_groups_the_automatic_starts():
    """The Settings page keeps its layout when a choice changes: the mirror address field is always shown and is
    disabled unless "Custom mirror" is selected; the two automatic start switches are in one group with a heading and
    a tooltip, and neither switch disables the other."""
    import re

    web = Path(planner.__file__).parent / "webui"
    html = (web / "index.html").read_text()
    js = (web / "app.js").read_text()
    field = re.search(r'<label class="field" id="s-endpoint-field"[^>]*>.*?</label>', html).group(0)
    assert " hidden" not in field and re.search(r'<input id="s-endpoint"[^>]* disabled>', field)
    assert '$("s-endpoint").disabled = downloadSource !== "custom";' in js
    assert '"s-endpoint-field").hidden' not in js
    group = re.search(r'<div class="field" role="group" aria-labelledby="s-auto-label">.*?</div></div>', html, re.S)
    assert group and 'id="s-autostart"' in group.group(0) and 'id="s-restart"' in group.group(0)
    assert 'data-tip="autostarts"' in group.group(0) and "autostarts: [" in js
    assert not re.search(r'\$\("s-(autostart|restart)"\)\.disabled', js)


def test_the_cpu_experts_switch_keeps_its_place_and_says_why_it_is_off():
    """The Start page's switch "CPU computes the host experts" follows "Experts in host memory" and is always shown
    (the layout does not shift): a switch that is disabled, with the reason (a dense model: the dense reason, as its
    other expert fields give), unless the model is a GGUF build or an NVFP4 checkpoint of a model with the option, on any number of GPUs, with experts in host memory and the CPU has
    the kernels' features. Its tooltip gives measured speeds. A switch that is on but disabled is not sent (the plan
    and the start get gpu). The inventory tells the page whether this CPU has the features."""
    import re
    import shutil
    import subprocess

    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    fields = re.findall(r'\{ id: "(\w+)", g: "gpus"', js)
    assert fields.index("expert_compute") == fields.index("expert_offload") + 1
    block = re.search(r'\{ id: "expert_compute".*?\n  \} \},', js, re.S).group(0)
    assert "hidden" not in block and "switchEl(" in block and "disabled: why" in block and "na: !!why" in block
    assert 'expert_compute: "gpu"' in js
    assert 'if (out.expert_compute === "cpu" && cpuExpertsBlock(out, d)) out.expert_compute = "gpu";' in js
    assert 'cpuexperts: ["CPU computes the host experts",' in js
    assert "cpu_experts" in hardware.Inventory("580", [], "cpu", 32, 1, 1, 1, "/").to_dict()
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    rule = re.search(r"function cpuExpertsBlock\(s, d\) \{.*?\n\}", js, re.S).group(0)
    cases = [
        ({"moe": False, "cpu_experts_family": True, "cpu_experts": False}, {"gpus": [0], "expert_offload": 0}, True,
         "This model is dense: it has no experts."),
        ({"cpu_experts_family": True, "cpu_experts": True}, {"gpus": [0], "expert_offload": 0.9}, True, None),
        ({"cpu_experts_family": True, "cpu_experts": True}, {"gpus": [0, 1], "expert_offload": 0.9}, True, None),
        ({"cpu_experts_family": True, "cpu_experts": True}, {"gpus": [0], "expert_offload": 0}, True,
         "On with experts in host memory (above)."),
        ({"cpu_experts_family": True, "cpu_experts": False}, {"gpus": [0], "expert_offload": 0.9}, True,
         "Only GGUF builds and NVFP4 or MXFP4 checkpoints of this model have this option."),
        ({}, {"gpus": [0], "expert_offload": 0.9}, True,
         "This model does not have this option."),
        ({"cpu_experts_family": True, "cpu_experts": True}, {"gpus": [0], "expert_offload": 0.9}, False,
         "This CPU does not have AVX2, FMA, F16C and BMI2."),
        ({"cpu_experts_family": True, "cpu_experts": True, "cpu_expert_layers": {"cpu": 0, "moe": 28,
                                                                                  "refused": ["Q4_K", "Q5_K"]}},
         {"gpus": [0], "expert_offload": 0.9}, True,
         "The CPU cannot compute the Q4_K and Q5_K experts of this build."),
        ({"cpu_experts_family": True, "cpu_experts": True, "cpu_expert_layers": {"cpu": 20, "moe": 28,
                                                                                  "refused": ["Q4_K"]}},
         {"gpus": [0], "expert_offload": 0.9}, True, None),
    ]
    join = re.search(r"function listJoin\(items\) \{.*?\}\n", js, re.S).group(0)
    script = "const START = { inv: {} };\n" + join + rule + "\nconst out = [];\n" + "".join(
        f"START.inv.cpu_experts = {json.dumps(cpu)}; "
        f"out.push(cpuExpertsBlock({json.dumps(s)}, {json.dumps({'moe': True, **d})}));\n"
        for d, s, cpu, _ in cases) + "console.log(JSON.stringify(out));\n"
    got = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    assert got == [want for *_, want in cases]


def test_the_cpu_experts_switch_turns_the_automatic_drafter_off():
    """The automatic drafter is not part of a start with "CPU computes the host experts" on: a verify step makes the CPU
    read about 2.3 times the experts of a plain step (docs/MOE.md; Mistral 5 Nano UD-IQ2_XXS on one V100, all experts
    on the CPU, 4 chat prompts: 21 to 30 tok/s with the MTP layer, 32 to 33 without). Turning the switch on sets the
    drafter to None when it is the automatic one; turning it off gives the automatic drafter again. A drafter set by
    hand that is not the automatic one, and None set by hand, stay. A model without a drafter does not change. The
    switch's help text says so."""
    import re
    import shutil
    import subprocess

    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    block = re.search(r'\{ id: "expert_compute".*?\n  \} \},', js, re.S).group(0)
    assert "(v) => setCpuExperts(v, set)" in block and "sets the automatic drafter to None" in block
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    parts = [re.search(r"const same = .*?;\n", js).group(0),
             re.search(r"function setValue\(key, value, quiet\) \{.*?\n\}\n", js, re.S).group(0),
             re.search(r"function cpuSwitchDrafter\(on, over, base, byCpu\) \{.*?\n\}\n", js, re.S).group(0),
             re.search(r"function setCpuExperts\(on, set\) \{.*?\n\}\n", js, re.S).group(0)]
    steps = {
        "auto": [("cpu", True), ("cpu", False)],
        "other": [("hand", "/drafters/other"), ("cpu", True), ("cpu", False)],
        "none": [("hand", None), ("cpu", True), ("cpu", False)],
        "picked": [("cpu", True), ("hand", "mtp"), ("cpu", False)],
        "plain": [("cpu", True)],
    }
    script = ("const START = { base: null, over: {}, cpuDrafterOff: false };\nfunction schedulePlan() {}\n"
              + "".join(parts) + "const set = (k, v) => setValue(k, v, true);\nconst out = {};\n")
    for name, seq in steps.items():
        base = {"draft_model": None if name == "plain" else "mtp", "expert_compute": "gpu"}
        script += (f"START.base = {json.dumps(base)}; START.over = {{}}; START.cpuDrafterOff = false;\n"
                   f"out.{name} = [];\n")
        for kind, value in seq:
            call = f"setCpuExperts({json.dumps(value)}, set)" if kind == "cpu" else \
                f"setValue('draft_model', {json.dumps(value)}, true)"
            script += f"{call}; out.{name}.push({{ ...START.base, ...START.over }});\n"
    script += "console.log(JSON.stringify(out));\n"
    got = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    pairs = {k: [(s["draft_model"], s["expert_compute"]) for s in v] for k, v in got.items()}
    assert pairs["auto"] == [(None, "cpu"), ("mtp", "gpu")]
    assert pairs["other"] == [("/drafters/other", "gpu"), ("/drafters/other", "cpu"), ("/drafters/other", "gpu")]
    assert pairs["none"] == [(None, "gpu"), (None, "cpu"), (None, "gpu")]
    assert pairs["picked"] == [(None, "cpu"), ("mtp", "cpu"), ("mtp", "gpu")]
    assert pairs["plain"] == [(None, "cpu")]


def test_the_panel_answers_its_own_names_and_refuses_rebound_names(tmp_path, monkeypatch, capsys):
    """DNS rebinding, always on and with no token: a request whose Host header is a name that a web site controls
    gets 403 on every path (the page and the API); the names of the machine on the local network pass, for a panel
    on all addresses, on its LAN address and on loopback: the LAN IP, myhost, myhost.local, localhost, 127.0.0.1,
    [::1] and the listen address. The token stays opt-in (--require-token), as in 2.0.1."""
    import socket

    from fastapi.testclient import TestClient

    from seventy import __main__ as cli
    from seventy.panel import app as panel

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    monkeypatch.setattr(socket, "gethostname", lambda: "myhost")
    monkeypatch.setattr(socket, "getfqdn", lambda *a: "myhost")
    own = ("192.0.2.10:8270", "myhost:8270", "myhost.local:8270", "myhost.lan:8270", "localhost:8270",
           "127.0.0.1:8270", "[::1]:8270", "app.localhost", "198.51.100.23", "testserver")
    foreign = ("attacker.example:8270", "rebind.attacker.example", "192.0.2.10.nip.io:8270", "myhost.example.com")
    for bound in ("0.0.0.0", "192.0.2.10", "127.0.0.1", "panel.example.org"):
        app = panel.create_app(bound, tmp_path / bound.replace(".", "_"))
        assert app.state.need_token is False
        for host in own + ((bound + ":8270",) if bound[0].isalpha() else ()):
            c = TestClient(app, base_url=f"http://{host}")
            assert c.get("/api/state").status_code == 200, (bound, host)
            assert c.post("/api/stop", headers={"Origin": f"http://{host}"}).status_code == 200, (bound, host)
        for host in foreign:
            c = TestClient(app, base_url=f"http://{host}")
            for path in ("/", "/api/state", "/static/app.js"):
                r = c.get(path)
                assert r.status_code == 403 and host.split(":")[0] in r.json()["error"], (bound, host, path)
            assert c.post("/api/stop", headers={"Origin": f"http://{host}"}).status_code == 403
            assert c.post("/api/prefs", json={"model_dirs": [str(tmp_path)]}).status_code == 403
    assert panel.create_app("0.0.0.0", tmp_path / "tok", require_token=True).state.need_token is True
    with pytest.raises(SystemExit):
        cli.main(["panel", "--no-token"])
    assert "--no-token" in capsys.readouterr().err


def test_cross_site_requests_cannot_change_the_panel(tmp_path, monkeypatch):
    """CSRF: a POST whose Origin (or, without one, Referer) is another origin gets 403 and changes nothing: the
    bodiless /api/stop, /api/restart and /api/totals/reset as simple text/plain requests, and /api/prefs; with or
    without the token. The panel's own page (same origin, at whatever address it was opened: LAN IP, myhost,
    myhost.local, localhost) and clients without either header pass."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    app = panel.create_app("127.0.0.1", tmp_path / "home")
    sup = app.state.supervisor
    calls = []
    monkeypatch.setattr(sup, "stop", lambda *a, **k: calls.append("stop"))
    monkeypatch.setattr(app.state.telemetry, "reset", lambda: calls.append("reset") or {})
    evil = [{"Origin": "https://attacker.example"}, {"Origin": "null"},
            {"Referer": "https://attacker.example/page.html"}, {"Origin": "http://127.0.0.1:9999"}]
    with TestClient(app, base_url=LOCAL) as c:
        for headers in evil:
            for path in ("/api/stop", "/api/restart", "/api/totals/reset"):
                r = c.post(path, content=b"", headers={**headers, "Content-Type": "text/plain"})
                assert r.status_code == 403 and "another web site" in r.json()["error"], (path, headers)
            r = c.post("/api/prefs", json={"instance_name": "pwned"}, headers=headers)
            assert r.status_code == 403
        assert calls == [] and c.get("/api/prefs").json()["instance_name"] == ""
        own = {"Origin": LOCAL, "Referer": LOCAL + "/#start"}
        assert c.post("/api/stop", headers=own).status_code == 200
        assert c.post("/api/stop", headers={"Referer": LOCAL + "/#dashboard"}).status_code == 200
        assert c.post("/api/totals/reset").status_code == 200
        assert c.post("/api/prefs", json={"instance_name": "lab"}, headers=own).json()["instance_name"] == "lab"
        assert calls == ["stop", "stop", "reset"]
    net = panel.create_app("0.0.0.0", tmp_path / "net", require_token=True)
    with TestClient(net, base_url="http://192.0.2.10:8270") as c:
        r = c.post(f"/api/stop?token={net.state.token}", headers={"Origin": "https://attacker.example"})
        assert r.status_code == 403
    lan = panel.create_app("0.0.0.0", tmp_path / "lan")
    for host in ("192.0.2.10:8270", "myhost:8270", "myhost.local:8270", "localhost:8270"):
        c = TestClient(lan, base_url=f"http://{host}")
        assert c.post("/api/totals/reset", headers={"Origin": f"http://{host}", "Referer": f"http://{host}/#dashboard"}
                      ).status_code == 200, host
        r = c.post("/api/totals/reset", headers={"Origin": "http://myhost.local:9999" if "local:" not in host
                                                  else "http://myhost:8270"})
        assert r.status_code == 403, host


def test_the_api_key_stays_out_of_last_good_json(tmp_path):
    """The last good settings keep the engine's API key in the file api_key (mode 0600, as ui_token), not in
    last_good.json, and a restart reads it from there; a start without a key removes the file; a last_good.json of
    2.0.1 with the key in it moves the key to api_key when it is read. The page's note says where the key is."""
    from dataclasses import asdict

    sup = Supervisor(tmp_path)
    sup._save_good(Settings(model="/m", gpus=[0], api_key="sk-secret"))
    assert "sk-secret" not in sup.last_good_file.read_text()
    assert sup.key_file.read_text() == "sk-secret" and oct(sup.key_file.stat().st_mode & 0o777) == "0o600"
    assert sup.last_good().api_key == "sk-secret" and sup.last_good().public()["api_key"] == "set"
    sup._save_good(Settings(model="/m", gpus=[0]))
    assert not sup.key_file.exists() and sup.last_good().api_key is None
    sup.last_good_file.write_text(json.dumps(asdict(Settings(model="/old", gpus=[1], api_key="sk-old"))))
    good = sup.last_good()
    assert good.model == "/old" and good.api_key == "sk-old" and good.environment()["SEVENTY_API_KEY"] == "sk-old"
    assert "sk-old" not in sup.last_good_file.read_text() and sup.key_file.read_text() == "sk-old"
    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    assert "does not store it" not in js


def test_a_mirror_address_of_2_0_1_without_a_scheme_does_not_block_saving(tmp_path, monkeypatch):
    """An address that 2.0.1 saved without http:// gets http:// when the settings are read, so every Settings save
    works again (with Hugging Face selected the address is not checked); a new custom address without a scheme is
    still refused with the reason."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    (home / "prefs.json").write_text(json.dumps({"hf_endpoint": "198.51.100.7:8080", "download_source": "huggingface"}))
    save = {"instance_name": "lab", "download_source": "huggingface", "hf_endpoint": "198.51.100.7:8080",
            "autostart": True, "auto_restart": True}
    with TestClient(panel.create_app("127.0.0.1", home), base_url=LOCAL) as c:
        assert c.get("/api/prefs").json()["hf_endpoint"] == "http://198.51.100.7:8080"
        r = c.post("/api/prefs", json=save)
        assert r.status_code == 200 and r.json()["instance_name"] == "lab"
        r = c.post("/api/prefs", json={**save, "hf_endpoint": "http://198.51.100.7:8080", "download_source": "custom"})
        assert r.status_code == 200 and r.json()["download_source"] == "custom"
        assert c.get("/api/state").json()["download_endpoint"] == "http://198.51.100.7:8080"
        r = c.post("/api/prefs", json={**save, "hf_endpoint": "203.0.113.1:80", "download_source": "custom"})
        assert r.status_code == 400 and "http://" in r.json()["detail"]
        assert c.post("/api/prefs", json={"autostart": "yes"}).status_code == 400
        assert c.post("/api/prefs", json={"ui_token": "x"}).status_code == 400
    assert panel.normal_address("https://m.example/") == "https://m.example/" and panel.normal_address("") == ""


def start_rule(js: str, *names: str) -> str:
    """The source of the functions names of the Start page's script (each up to its closing line)."""
    import re

    return "\n".join(re.search(rf"function {n}\(.*?\n\}}\n", js, re.S).group(0) for n in names)


def run_rules(script: str) -> list:
    """The JSON that a node script prints, or a skip without node."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rules")
    return json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)


def test_the_start_page_names_each_family_with_an_ngram_table_and_a_dense_model_has_no_expert_cache():
    """The n-gram table field and its help name both families whose models have one (Qwen4 and Qwen3.8 Flash-Next:
    the Qwen4-Exp models with hyper-connection streams); a dense model's GPU expert cache gives the dense reason, as
    its other expert fields do, not the reason of the CPU switch."""
    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    assert 'ngram: ["N-gram table", "Where the large table of Qwen4 and Flash-Next models stays' in js
    assert '"Only Qwen4 and Qwen3.8 Flash-Next models have an n-gram table."' in js
    assert "Only Qwen4 models" not in js
    body = js[js.index("function expertCacheBlock(s, d) {"):].split("\n")
    assert body[1].strip() == 'if (!d.moe) return "This model is dense: it has no experts.";'


def test_start_page_fields_stay_in_place_and_say_why_they_are_off():
    """No field of the Start page hides itself (each one is always shown, disabled with the reason when it does not
    apply): Draft tokens per step, Experts of the MTP layer (Qwen GGUF MoE only), the n-gram table, the expert profile
    (pills, no empty-box rule), the sliders of "Set by hand" and of the sampling values, the API key row and the served
    name; YaRN is off with the family's reason, the 8-bit GGUF products with experts in host memory; the API key pill
    selects at once (the key is made in the page); the template options are pills. A disabled field keeps the room of
    its Guided tag, and the overrides row has one height, so no click moves the page."""
    import re

    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    fields = re.search(r"const FIELDS = \[(.*?)\n\];", js, re.S).group(1)
    assert "hidden:" not in fields and "f.hidden" not in js
    for fid in ("mtp_tokens", "mtp_experts", "ngram_table", "expert_profile", "yarn_factor", "gguf_int8",
                "chat_template_kwargs", "api_key", "served_model_name", "activation_reserve", "host_cache_gib"):
        block = re.search(rf'\{{ id: "{fid}".*?\n  \}} \}},', fields, re.S).group(0)
        assert "disabled" in block or "{ na: !" in block, fid
        assert "return [ctl];" not in block and "if (!on) return" not in block and "if (!custom) return" not in block
        assert "hand ? sliderEl" not in block and '"hand" ? sliderEl' not in block, fid
    assert "tipButton(f.tip, f.label, said)" in js
    css = (Path(planner.__file__).parent / "webui" / "app.css").read_text()
    assert "height: 40px" in css
    assert 'if (tag && opts.na) { tag.style.visibility = "hidden";' in js and "samp-chip" not in js
    assert "Leave the box clear" not in js and "Empty uses" not in js and "TIPS.pixels[2]" not in js
    assert ('pillsEl([["builtin", d.builtin_profile ? "Built-in profile" : "Expert number order"], '
            '["mine", "My profile file", why]]') in js
    assert 'pillsEl([["none", "None"], ["mine", "My options"]]' in js
    assert 'await api("/api/api_key"' not in js and "newApiKey()" in js
    rules = start_rule(js, "listJoin", "mtpTokensBlock", "mtpExpertsBlock", "int8Block", "newApiKey")
    qwen = {"weights": "gguf", "moe": True, "mtp": True, "mtp_experts_q2": True, "family_name": "Qwen"}
    nano = {**qwen, "mtp_experts_q2": False, "family_name": "Mistral 5 Nano", "mtp_name": "MTP layer"}
    cases = [
        ("mtpTokensBlock", {"draft_model": "mtp"}, {"mtp": True}),
        ("mtpTokensBlock", {"draft_model": None}, {"mtp": True}),
        ("mtpTokensBlock", {"draft_model": "mtp"}, {"mtp": False}),
        ("mtpExpertsBlock", {"draft_model": "mtp"}, qwen),
        ("mtpExpertsBlock", {"draft_model": "mtp"}, nano),
        ("mtpExpertsBlock", {"draft_model": None}, qwen),
        ("mtpExpertsBlock", {"draft_model": "mtp"}, {"weights": "nvfp4", "moe": True, "mtp": True}),
        ("int8Block", {"expert_offload": 0}, {"weights": "gguf", "offload": True}),
        ("int8Block", {"expert_offload": 0.25}, {"weights": "gguf", "offload": True}),
        ("int8Block", {"expert_offload": 0}, {"weights": "nvfp4"}),
    ]
    script = "const crypto = globalThis.crypto;\n" + rules + "\nconsole.log(JSON.stringify([" + ", ".join(
        f"{f}({json.dumps(s)}, {json.dumps(d)})" for f, s, d in cases) + ", newApiKey(), newApiKey()]));"
    got = run_rules(script)
    assert got[0] is None and "MTP layer as drafter" in got[1] and "no MTP layer" in got[2]
    assert got[3] is None and "Mistral 5 Nano" in got[4] and "Qwen GGUF" in got[4]
    assert "drafter" in got[5] and "GGUF mixture-of-experts" in got[6]
    assert got[7] is None and got[8] is None and "Only GGUF" in got[9]
    assert all(re.fullmatch(r"sk-[A-Za-z0-9_-]{32}", k) for k in got[10:]) and got[10] != got[11]
    body = re.search(r"function body\(\) \{.*?\n\}", js, re.S).group(0)
    for line in ('if (out.gguf_int8 && int8Block(out, d)) out.gguf_int8 = false;',
                 'if (mtpExpertsBlock(out, d)) out.mtp_experts = "model";',
                 "if (d.yarn_problem) out.yarn_factor = null;",
                 "if (!(out.expert_offload > 0)) out.expert_profile = null;"):
        assert line in body, line


def test_dashboard_shows_the_slower_paths_of_the_engine():
    """The dashboard shows each slower path that the running engine reported (/info "fallbacks"), each with its
    reason, in a box that stays hidden when there is none (and when no engine runs)."""
    import re

    web = Path(planner.__file__).parent / "webui"
    html = (web / "index.html").read_text()
    js = (web / "app.js").read_text()
    assert '<div id="fallbacks" class="msg warn banner stack tight" role="status" hidden></div>' in html
    assert "renderFallbacks(info && info.fallbacks ? info.fallbacks : []);" in js
    body = re.search(r"function renderFallbacks\(list\) \{.*?\n\}", js, re.S).group(0)
    script = ("const box = { dataset: {}, hidden: true, rows: [], replaceChildren(...r) { this.rows = r; } };"
              "const $ = () => box;"
              "const el = (tag, attrs, ...kids) => kids.map((k) => (typeof k === 'string' ? k : k.join(''))).join('');"
              + body +
              "const out = [];"
              "renderFallbacks(['every all-reduce uses NCCL without peer-to-peer transfers']);"
              "out.push([box.hidden, box.rows]);"
              "renderFallbacks([]);"
              "out.push([box.hidden, box.rows]);"
              "console.log(JSON.stringify(out));")
    got = run_rules(script)
    assert got == [[False, ["Slower path: every all-reduce uses NCCL without peer-to-peer transfers"]], [True, []]]


FULL_DISK_WRITE = """
import resource, signal, sys
from pathlib import Path
from seventy.panel import app, planner
from seventy.panel.supervisor import Settings, Supervisor

home = Path(sys.argv[1])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
big = "x" * 20000
writers = {
    "profiles": lambda: planner.Profiles(home).put(Settings(model="/m", gpus=[0]), 1, {"note": big}),
    "prefs": lambda: app.Prefs(home).update(instance_name=big),
    "last_good": lambda: Supervisor(home)._save_good(Settings(model="/m" + big, gpus=[0])),
}
try:
    writers[sys.argv[2]]()
except OSError as e:
    print("refused", e.errno)
"""


@pytest.mark.parametrize("name", ["profiles", "prefs", "last_good"])
def test_a_write_that_fails_halfway_keeps_the_earlier_file(tmp_path, name):
    """The panel's JSON files are replaced in one step (store.write_json): a write that fails halfway (here a full
    file system: the process may write only 4 KiB per file) leaves the earlier file as it was, so that the measured
    profiles, the settings and the last good settings survive a crash or a full disk."""
    import subprocess

    from seventy.panel import app as panel
    from seventy.panel.supervisor import Supervisor

    home = tmp_path / "home"
    home.mkdir()
    first = Settings(model="/first", gpus=[0])
    planner.Profiles(home).put(first, 1, {"weights": 7})
    panel.Prefs(home).update(instance_name="lab", autostart=False)
    Supervisor(home)._save_good(first)
    files = {"profiles": "profiles.json", "prefs": "prefs.json", "last_good": "last_good.json"}
    before = (home / files[name]).read_text()
    r = subprocess.run([sys.executable, "-c", FULL_DISK_WRITE, str(home), name], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and r.stdout.startswith("refused"), r.stderr[-2000:]
    assert (home / files[name]).read_text() == before
    assert planner.Profiles(home).get(first, 1) == {"weights": 7}
    assert panel.Prefs(home).load()["autostart"] is False and Supervisor(home).last_good().model == "/first"
    assert not [p for p in home.iterdir() if p.name.endswith(".tmp")]


def test_a_damaged_file_is_kept_aside_reported_and_stops_the_automatic_start(tmp_path, monkeypatch):
    """A prefs.json, profiles.json, probes.json or last_good.json that is not valid JSON is not read as empty and then
    replaced: the panel keeps it as NAME.damaged-TIME with its bytes, lists the problem in GET /api/state (the
    dashboard shows it until the user dismisses it) and, with damaged settings, makes no automatic start (the file
    held that choice)."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel.supervisor import Supervisor

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    started = []
    monkeypatch.setattr(Supervisor, "start", lambda self, s: started.append(s))
    home = tmp_path / "home"
    home.mkdir()
    Supervisor(home)._save_good(Settings(model="/m", gpus=[0]))
    prefs = '{"autostart": false, "model_dirs": ["/data/mod'
    (home / "prefs.json").write_text(prefs)
    with TestClient(panel.create_app("127.0.0.1", home), base_url=LOCAL) as c:
        assert started == []
        problems = c.get("/api/state").json()["problems"]
        assert [p["key"] for p in problems] == ["file:prefs.json", "autostart"]
        kept = [p for p in home.iterdir() if p.name.startswith("prefs.json.damaged-")]
        assert len(kept) == 1 and kept[0].read_text() == prefs and str(kept[0]) in problems[0]["text"]
        r = c.post("/api/problems/dismiss", json={"key": "autostart"})
        assert r.status_code == 200 and [p["key"] for p in r.json()["problems"]] == ["file:prefs.json"]
        assert c.post("/api/problems/dismiss", json={"key": "autostart"}).status_code == 404
    damaged = {"profiles.json": '{"[\\"/m\\"', "probes.json": "\x00\x00\x00",
               "last_good.json": '{"model": "/m", "gpus": [0'}
    for name, text in damaged.items():
        (home / name).write_text(text)
    problems = panel.store.Problems()
    profiles, probes = planner.Profiles(home, problems), planner.Probes(home, problems)
    assert profiles.get(Settings(model="/m", gpus=[0]), 1) is None and probes.get("/m", 1) is None
    assert Supervisor(home, problems=problems).last_good() is None
    profiles.put(Settings(model="/m", gpus=[0]), 1, {"weights": 7})
    assert [p["key"] for p in problems.items()] == ["file:profiles.json", "file:probes.json", "file:last_good.json"]
    for name, text in damaged.items():
        kept = [p for p in home.iterdir() if p.name.startswith(name + ".damaged-")]
        assert len(kept) == 1 and kept[0].read_text() == text, name
    assert profiles.get(Settings(model="/m", gpus=[0]), 1) == {"weights": 7}


def test_allocator_retries_of_the_engine_show_in_the_panels_problems_in_bursts(tmp_path, monkeypatch):
    """An engine whose allocators retried allocations (seventy:gpu_alloc_retries_total: a step needed more memory than
    the activation reserve holds) puts an entry in the panel's problems when RETRY_BURST retries or more fell in the
    last RETRY_WINDOW_S seconds (each retry stops the GPU for a moment); a few retries over a long run show only in
    the readings, and the entry clears when the window has no burst any more (also for a new engine run)."""
    import io

    from seventy.panel import store

    problems = store.Problems()
    tele = telemetry.Telemetry(tmp_path, lambda: "http://127.0.0.1:9", problems=problems)
    count, up = [3], [5]

    def urlopen(url, timeout=None):
        return io.BytesIO(f"seventy:gpu_alloc_retries_total {count[0]}\nseventy:uptime_seconds {up[0]}\n".encode())

    def entries():
        return [p for p in problems.items() if p["key"] == "alloc_retries"]

    monkeypatch.setattr(telemetry.urllib.request, "urlopen", urlopen)
    assert tele._engine(1.0)["alloc_retries"] == 3
    assert entries() == []
    count[0], up[0] = 3 + telemetry.RETRY_BURST, 65
    tele._engine(61.0)
    [entry] = entries()
    assert f"retried {telemetry.RETRY_BURST} allocations in the last 10 minutes" in entry["text"]
    up[0] = 5 + telemetry.RETRY_WINDOW_S + 70
    tele._engine(1.0 + telemetry.RETRY_WINDOW_S + 70)
    assert entries() == []
    count[0], up[0] = 0, 5
    tele._engine(2000.0)
    assert entries() == []


def test_failed_readings_show_as_not_read_never_as_zero_or_no_engine(tmp_path, monkeypatch):
    """A reading that fails is None with its error (sample["errors"]): the GPUs, the memory in use, the engine's
    /metrics (which then keeps the energy baseline of the run instead of reading as "no engine") and seventy's
    memory. From the third failure in a row the panel's problems list it, and the next good reading clears it."""
    from seventy.panel import store

    problems = store.Problems()
    url = ["http://127.0.0.1:9"]
    tele = telemetry.Telemetry(tmp_path, lambda: url[0], problems=problems)

    def broken():
        raise RuntimeError("NVML: GPU is lost")

    monkeypatch.setattr(hardware, "sample", broken)
    monkeypatch.setattr(hardware, "ram_used", lambda: (_ for _ in ()).throw(OSError("meminfo")))
    monkeypatch.setattr(hardware, "seventy_memory", lambda pid: (_ for _ in ()).throw(PermissionError("proc")))
    tele._run_energy = (100.0, 5.0, 101.0)
    tele._energy = 9.0
    s = tele.read()
    assert s["gpus"] is None and s["ram_used"] is None and s["engine"] is None and s["seventy_ram"] is None
    assert set(s["errors"]) == {"gpus", "ram_used", "engine", "seventy_ram"} and "GPU is lost" in s["errors"]["gpus"]
    assert tele._energy == 9.0 and tele._run_energy == (100.0, 5.0, 101.0)
    assert problems.items() == []
    tele.read()
    tele.read()
    assert {p["key"] for p in problems.items()} == {"reading:gpus", "reading:ram_used", "reading:engine",
                                                     "reading:seventy_ram"}
    monkeypatch.setattr(hardware, "sample", lambda: [])
    url[0] = None
    s = tele.read()
    assert s["gpus"] == [] and s["engine"] is None and "gpus" not in s["errors"] and "engine" not in s["errors"]
    assert {p["key"] for p in problems.items()} == {"reading:ram_used", "reading:seventy_ram"}
    rows = [{"t": 1.0, "engine": {"ttft_p95": None}}, {"t": 2.0, "engine": {"ttft_p95": None}}]
    assert telemetry.Telemetry._mean(rows)["engine"]["ttft_p95"] is None


def test_a_history_that_cannot_be_stored_is_reported_with_its_time(tmp_path, monkeypatch):
    """The telemetry loop does not drop a failed store of the history: the panel's problems say since when the
    history is not stored, and the problem goes when a store works again."""
    from seventy.panel import store

    problems = store.Problems()
    tele = telemetry.Telemetry(tmp_path, lambda: None, problems=problems)
    monkeypatch.setattr(tele, "read", lambda: {"t": time.time(), "cpu": 1.0, "engine": None, "gpus": []})
    real = tele._store
    monkeypatch.setattr(tele, "_store", lambda rows: (_ for _ in ()).throw(__import__("sqlite3").OperationalError(
        "database or disk is full")))
    for _ in range(telemetry.STORE_EVERY):
        tele.step(time.time(), time.time())
    assert [p["key"] for p in problems.items()] == ["history"]
    assert "not stored since" in problems.items()[0]["text"] and "disk is full" in problems.items()[0]["text"]
    monkeypatch.setattr(tele, "_store", real)
    tele.step(time.time(), time.time())
    assert problems.items() == []


class FakeNvmlError(Exception):
    def __init__(self, value):
        self.value = value


def fake_nvml(link_error=None, missing=()):
    """A stand-in pynvml with 2 GPUs joined by one NVLink link; link_error: the NVML error code of every link query
    of GPU 0 after its first link; missing: the readings that raise "not supported"."""
    from types import SimpleNamespace

    def maybe(name, value):
        def get(h, *a):
            if name in missing:
                raise FakeNvmlError(3)
            return value
        return get

    def state(h, link):
        if link == 0:
            return 1
        raise FakeNvmlError(link_error if h == 0 and link_error is not None else 3)

    return SimpleNamespace(
        NVMLError=FakeNvmlError, NVML_ERROR_NOT_SUPPORTED=3, NVML_ERROR_INVALID_ARGUMENT=2, NVML_TEMPERATURE_GPU=0,
        NVML_CLOCK_SM=1, nvmlDeviceGetCount=lambda: 2, nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetPciInfo=lambda h: SimpleNamespace(busId=f"0000:0{h}:00.0"),
        nvmlDeviceGetNvLinkState=state,
        nvmlDeviceGetNvLinkRemotePciInfo=lambda h, link: SimpleNamespace(busId=f"0000:0{1 - h}:00.0"),
        nvmlDeviceGetUtilizationRates=maybe("util", SimpleNamespace(gpu=50)),
        nvmlDeviceGetMemoryInfo=maybe("memory", SimpleNamespace(used=1 << 30, total=32 << 30)),
        nvmlDeviceGetTemperature=maybe("temperature", 40), nvmlDeviceGetPowerUsage=maybe("power", 100_000),
        nvmlDeviceGetEnforcedPowerLimit=maybe("limit", 250_000), nvmlDeviceGetClockInfo=maybe("clock", 1380),
        nvmlDeviceGetTotalEnergyConsumption=maybe("energy", 5_000_000))


def test_gpu_readings_and_nvlink_links_that_nvml_cannot_give_are_unknown(monkeypatch):
    """A GPU reading that NVML cannot give is None (the dashboard shows "–", never 0 W or 0 °C); an NVLink query
    that fails with another error than "not supported" makes the links unknown, and the plan says that it could
    not read them instead of "not every GPU pair has NVLink"."""
    nv = fake_nvml(missing=("power", "temperature"))
    monkeypatch.setattr(hardware, "_nvml", lambda: nv)
    g = hardware.sample()[0]
    assert g.power is None and g.temperature is None and g.util == 50 and g.power_limit == 250.0
    assert g.energy == 5000.0 and g.memory_used == 1 << 30
    assert hardware.nvlinks(nv, 0, {"0000:01:00.0": 1}) == {1: 1}
    lost = fake_nvml(link_error=15)
    assert hardware.nvlinks(lost, 0, {"0000:01:00.0": 1}) is None
    inv = fake_inventory(2)
    inv.gpus[0].links = None
    assert hardware.nvlink_full(inv, [0, 1]) is None
    assert inv.to_dict()["gpus"][0]["links"] is None
    inv.gpus[0].links = {}
    assert hardware.nvlink_full(inv, [0, 1]) is False


def test_the_disk_free_is_that_of_the_hub_cache_with_hf_home(tmp_path, monkeypatch):
    """With HF_HOME set and HF_HUB_CACHE not set, the disk figure is that of $HF_HOME/hub, where downloads go."""
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    (tmp_path / "hf" / "hub").mkdir(parents=True)
    monkeypatch.setattr(hardware, "driver_version", lambda: (_ for _ in ()).throw(RuntimeError("no NVML")))
    assert hardware.inventory().disk_path == str(tmp_path / "hf" / "hub")


def test_unreadable_reports_logs_and_a_failed_autostart_are_shown(tmp_path, monkeypatch):
    """An error report that cannot be read is listed with its error (not left out, so the page does not say "No
    error reports"), and opening it gives the error; an engine log that cannot be read and an automatic start that
    fails are panel problems."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel import store
    from seventy.panel.supervisor import Supervisor

    home = tmp_path / "home"
    sup = Supervisor(home, problems=(problems := store.Problems()))
    (home / "reports" / "20261222-1.json").write_text('{"time": 1')
    (home / "reports" / "20261222-2.json").write_text(json.dumps({"time": 2.0, "reason": "crash", "stage": "cache"}))
    listed = sup.reports()
    assert [r["name"] for r in listed] == ["20261222-2.json", "20261222-1.json"]
    assert listed[1]["error"].startswith("the report cannot be read") and listed[0]["reason"] == "crash"
    assert sup.report("20261222-1.json")["error"].startswith("the report cannot be read")
    assert sup.report("none.json") is None
    log = home / "a-folder"
    log.mkdir()
    assert sup._follow(home / "missing.log", 0) == 0 and problems.items() == []
    assert sup._follow(log, 7) == 7 and [p["key"] for p in problems.items()] == ["engine-log"]

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])

    def fails(self, s):
        raise RuntimeError("GPU 3 is gone")

    monkeypatch.setattr(Supervisor, "start", fails)
    Supervisor(home)._save_good(Settings(model="/m", gpus=[0]))
    with TestClient(panel.create_app("127.0.0.1", home), base_url=LOCAL) as c:
        got = c.get("/api/state").json()["problems"]
        assert [p["key"] for p in got] == ["autostart"] and "GPU 3 is gone" in got[0]["text"]
        assert c.get("/api/reports/20261222-1.json").json()["error"].startswith("the report cannot be read")


def test_the_dashboard_names_the_drafter_method_and_the_held_memory():
    """The dashboard's verify tile takes the drafter method from the engine (/info draft_method of the drafter
    class), never a fixed "DFlash2"; the GPUs field warns about the memory that other programs hold
    (Gpu.memory_held, which the plan leaves out)."""
    from seventy.model.dflash2 import Drafter
    from seventy.model.dspark import DSparkDrafter
    from seventy.model.inkling2_dspark import Inkling2Drafter
    from seventy.model.mtp import MtpDrafter
    from seventy.model.nemochonk_mtp import NanoMtpDrafter

    assert (Drafter.method, DSparkDrafter.method, Inkling2Drafter.method, MtpDrafter.method,
            NanoMtpDrafter.method) == ("DFlash2", "DSpark", "DSpark", "MTP", "MTP")
    core = (Path(planner.__file__).parent.parent / "api" / "core.py").read_text()
    assert '"draft_method": engine.drafter.method' in core
    web = Path(planner.__file__).parent / "webui"
    js = "".join((web / f).read_text() for f in ("app.js", "models.js", "start.js"))
    assert '"DFlash2 verify"' not in js and '|| "DFlash2"' not in js and "info.draft_method" in js
    assert "g.memory_used > 1 << 30" not in js and "g.memory_held > 1 << 30" in js
    assert "the plan counts the whole GPU" not in js


def test_unknown_settings_keys_are_refused_with_their_names(tmp_path, monkeypatch):
    """POST /api/plan, /api/start and /api/probe refuse a key that is no setting (a misspelled or newer setting would
    start with the default) with its name; the request keys of the Start page (guided, probe, ladder, check_id) pass.
    Saved settings of an older version still load without their old keys."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    monkeypatch.setattr(Supervisor, "start", lambda self, s: None)
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        for path in ("/api/plan", "/api/start", "/api/probe"):
            r = c.post(path, json={"model": "/m", "gpus": [0], "max_num_seq": 4, "kv_dtype": "int8"})
            assert r.status_code == 400
            assert r.json()["detail"] == "bad settings: unknown settings: kv_dtype, max_num_seq"
        r = c.post("/api/plan", json={"model": "/m", "gpus": [0], "guided": {}, "probe": False, "ladder": [4],
                                      "check_id": "x"})
        assert r.status_code == 200
    s = Settings.from_dict({"model": "/m", "gpus": [0], "an_old_setting": 1})
    assert s.model == "/m"
    with pytest.raises(ValueError, match="unknown settings: an_old_setting"):
        Settings.from_dict({"model": "/m", "gpus": [0], "an_old_setting": 1}, strict=True)


def test_unknown_host_memory_figures_are_plan_warnings(tmp_path, monkeypatch):
    """A cgroup with a memory limit whose memory in use cannot be read counts its whole limit as free (an upper
    bound, as before), and says so: the notes go to the inventory and the plan's warnings. /proc/meminfo that
    cannot be read is a note too."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       524288000 kB\nMemAvailable:   419430400 kB\n")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/job\n")
    leaf = tmp_path / "cgroup" / "job"
    leaf.mkdir(parents=True)
    (leaf / "memory.max").write_text(f"{48 << 30}\n")
    (leaf / "memory.current").write_text("not a number\n")
    notes: list[str] = []
    assert memory.available_host_bytes(str(tmp_path / "cgroup"), str(proc_cg), str(meminfo), notes=notes) == 48 << 30
    assert len(notes) == 1 and "memory.current" in notes[0] and "counts that whole limit as free" in notes[0]
    notes = []
    assert memory.available_host_memory(str(tmp_path / "none"), str(proc_cg), str(tmp_path / "none"),
                                        notes=notes) is None
    assert notes[0].startswith("MemAvailable of") and notes[-1].startswith("the free host memory is not known")
    monkeypatch.setattr(memory, "available_host_bytes", lambda notes=None: notes.append("a note") or 7)
    inv = hardware.inventory()
    assert inv.ram_available == 7 and inv.ram_notes == ["a note"]


def test_files_that_cannot_be_read_are_errors_not_zero_bytes(tmp_path):
    """A loop adapter, a drafter configuration, Inkling's DSpark drafter configuration and the files of a GGUF folder
    that cannot be read raise memory.UnreadableFile with the file named (the plan shows it as its error), instead of
    counting 0 bytes; a drafter card that is there but cannot be read too. A drafter without a card has no base."""
    from types import SimpleNamespace

    from seventy.families.inkling2 import Inkling2Family

    bad = tmp_path / "adapter.safetensors"
    bad.write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00{not json}")
    cfg = SimpleNamespace(text=SimpleNamespace(loop=SimpleNamespace(adapter=str(bad)), hidden_size=8))
    for fn in (memory.loop_adapter_bytes, lambda c: memory.loop_activation_bytes(c, 16)):
        with pytest.raises(memory.UnreadableFile, match="adapter.safetensors cannot be read"):
            fn(cfg)
    (tmp_path / "ink").mkdir()
    (tmp_path / "ink" / "config.json").write_text(json.dumps({"mtp_config": {"block_size": 8}}))
    with pytest.raises(memory.UnreadableFile, match="mtp_config of .*config.json"):
        Inkling2Family().mtp_ring_bytes(tmp_path / "ink")
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    (gguf / "mmproj-F16.gguf").write_bytes(b"")
    with pytest.raises(memory.UnreadableFile, match="has no GGUF model file"):
        memory.head_in_fp16(None, gguf)
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    assert memory.drafter_base(drafter) is None
    (drafter / "README.md").mkdir()
    with pytest.raises(memory.UnreadableFile, match="README.md cannot be read"):
        memory.drafter_base(drafter)


def test_the_printed_address_opens_from_where_the_user_is(tmp_path, monkeypatch, capsys):
    """At start the panel prints an address that opens: on one listen address, that address; on every address, the
    machine's network address; in a container (Docker, Podman), not the container's own address (on Docker's bridge
    network, which neither the machine nor the network opens) but the published port; when the machine's address is
    not known, the loopback URL for this machine and the form for other computers, not a loopback URL as if for
    everyone."""
    import socket

    import uvicorn

    from seventy.panel import app as panel

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "CONTAINER_MARKERS", (str(tmp_path / "none"),))

    class Route:
        def __init__(self, address):
            self.address = address

        def __call__(self, *a, **k):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def connect(self, target):
            if self.address is None:
                raise OSError("Network is unreachable")

        def getsockname(self):
            return (self.address, 40000)

    def printed(host, address):
        monkeypatch.setattr(socket, "socket", Route(address))
        panel.run(host, 8270, tmp_path / "home")
        return capsys.readouterr().out.splitlines()[0]

    assert printed("127.0.0.1", "203.0.113.5").endswith(": http://127.0.0.1:8270/")
    assert printed("0.0.0.0", "203.0.113.5").endswith(": http://203.0.113.5:8270/")
    unknown = printed("0.0.0.0", None)
    assert "not known" in unknown and "http://ADDRESS:8270/" in unknown
    (tmp_path / "dockerenv").touch()
    monkeypatch.setattr(hardware, "CONTAINER_MARKERS", (str(tmp_path / "dockerenv"),))
    docker = printed("0.0.0.0", "198.51.100.7")
    assert "198.51.100.7" not in docker and "in a container" in docker and "docker run -p" in docker


def test_in_a_container_the_engine_listens_where_the_published_port_reaches_it(tmp_path, monkeypatch):
    """Docker and Podman forward a published port (docker run -p 127.0.0.1:8000:8000, README.md) to the container's
    network address, not to its loopback address: an engine that the panel starts on 127.0.0.1 in a container answers
    nothing through the published API port. In a container the panel starts it on 0.0.0.0, and the publish flags
    decide who reaches it; outside one the setting stays as it is. The panel's own checks keep 127.0.0.1."""
    monkeypatch.setattr(hardware, "CONTAINER_MARKERS", (str(tmp_path / "none"),))

    def host(**kw):
        cmd = Settings(model="/m", gpus=[0], **kw).command()
        return cmd[cmd.index("--host") + 1]

    assert host() == "127.0.0.1" and host(host="0.0.0.0") == "0.0.0.0" and host(host="192.0.2.4") == "192.0.2.4"
    (tmp_path / "dockerenv").touch()
    monkeypatch.setattr(hardware, "CONTAINER_MARKERS", (str(tmp_path / "dockerenv"),))
    assert host() == "0.0.0.0" and host(host="localhost") == "0.0.0.0" and host(host="0.0.0.0") == "0.0.0.0"
    assert host(host="192.0.2.4") == "192.0.2.4"
    assert Settings(model="/m", gpus=[0]).url == "http://127.0.0.1:8000"
