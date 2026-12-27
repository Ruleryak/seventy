"""The PyTorch allocator counters in the engine's stats (seventy.api.core.AllocatorCounters) and their lines in
/metrics: allocations retried after the allocator freed its cached memory, allocations that failed, the most
memory that the steps allocated beyond the memory allocated at ready, and the most growth of the memory in use
outside PyTorch's pool since ready. The test of
the activation reserve under a long mixed load (tests/test_reserve_margin.py) reads them from a real server."""

import types

from seventy.api import core
from seventy.engine.engine import EngineConfig


def test_the_allocator_counters_are_read_at_most_once_per_period(monkeypatch):
    """The counters come from torch.cuda.memory_stats (num_alloc_retries, num_ooms, and the peak of allocated memory
    since the engine was ready, less what was allocated then) of the engine's first GPU and are read again only when
    the period has passed: the engine builds its stats after every step. The growth outside the pool is the memory in
    use (cudaMemGetInfo) less the pool's, against its value at ready, the most of the reads (here 100 bytes)."""
    import torch

    calls = []

    def stats(device):
        calls.append(device)
        return {"num_alloc_retries": len(calls), "num_ooms": 2 * len(calls),
                "allocated_bytes.all.peak": 1000 + 100 * len(calls)}

    monkeypatch.setattr(torch.cuda, "memory_stats", stats)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 900)
    resets = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: resets.append(device))
    gpu = {"free": 500, "reserved": 4000}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (gpu["free"], 10_000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: gpu["reserved"])
    counters = core.AllocatorCounters("cuda:0", period=1.0)
    assert counters.read(99.0)["activation_peak"] == 0
    counters.at = None
    counters.mark_ready()
    assert resets == ["cuda:0"]
    gpu["free"], gpu["reserved"] = 300, 4100
    assert counters.read(100.0) == {"alloc_retries": 2, "alloc_ooms": 4, "activation_peak": 300, "outside_growth": 100}
    gpu["free"] = 400
    assert counters.read(100.9) == {"alloc_retries": 2, "alloc_ooms": 4, "activation_peak": 300, "outside_growth": 100}
    assert counters.read(101.0) == {"alloc_retries": 3, "alloc_ooms": 6, "activation_peak": 400, "outside_growth": 100}
    assert calls == ["cuda:0"] * 3


def test_metrics_show_the_allocator_counters(tmp_path, monkeypatch):
    """/metrics gives the engine's allocator counters as Prometheus counters (0 before the first stats)."""
    from fastapi.testclient import TestClient

    from seventy.api import server

    cfg = types.SimpleNamespace(image_token_id=None, video_token_id=None, vision_start_token_id=None,
                                vision_end_token_id=None, text=types.SimpleNamespace(vocab_size=1000))
    setup = types.SimpleNamespace(tokenizer=None, closing=((), -1), images=None, reply_format=None)
    family = types.SimpleNamespace(chat=lambda path, c: setup, sampling_defaults={})
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda path: {})

    class StandIn:
        def __init__(self, config):
            self.info, self.stats, self.dead = {"vision": False}, {}, None
            self.ttft, self.latency = core.Histogram((1.0,)), core.Histogram((1.0,))

        async def start(self):
            pass

        async def shutdown(self):
            pass

    monkeypatch.setattr(server, "EngineClient", StandIn)
    config = server.ServerConfig(engine=EngineConfig(model=str(tmp_path), max_model_len=4096),
                                 served_model_name="m")
    app = server.create_app(config)
    with TestClient(app) as client:
        lines = client.get("/metrics").text.splitlines()
        assert "seventy:gpu_alloc_retries_total 0" in lines and "seventy:gpu_alloc_ooms_total 0" in lines
        app.state.client.stats = {"alloc_retries": 3, "alloc_ooms": 1, "activation_peak": 2_000_000,
                                  "outside_growth": 4_194_304}
        lines = client.get("/metrics").text.splitlines()
    assert "# TYPE seventy:gpu_alloc_retries_total counter" in lines
    assert "seventy:gpu_alloc_retries_total 3" in lines and "seventy:gpu_alloc_ooms_total 1" in lines
    assert "# TYPE seventy:gpu_activation_peak_bytes gauge" in lines
    assert "seventy:gpu_activation_peak_bytes 2000000" in lines
    assert "# TYPE seventy:gpu_outside_pool_growth_bytes gauge" in lines
    assert "seventy:gpu_outside_pool_growth_bytes 4194304" in lines
