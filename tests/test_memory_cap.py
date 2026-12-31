"""The GPU memory cap (--gpu-memory, --gpu-memory-utilization): the engine plans with the capped size and holds
PyTorch's allocator below the cap less the memory in use outside it. CPU tests with the CUDA queries replaced."""

from types import SimpleNamespace

import pytest
import torch

from seventy import memory
from seventy.engine import distributed
from seventy.engine.scheduler import Plan

GIB = 2**30
TOTAL = 34089730048
"""The memory that CUDA reports for a 32 GB V100."""


@pytest.fixture
def gpu(monkeypatch):
    """A 32 GB V100 with used bytes in use (state["used"]), of which PyTorch's pool holds state["reserved"]; the
    memory fractions set (state["fractions"]); the allocations that the allocator retried (state["retries"])."""
    state = {"used": 2 * GIB, "reserved": int(1.5 * GIB), "fractions": [], "retries": 0}
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(total_memory=TOTAL))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (TOTAL - state["used"], TOTAL))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: state["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda d=None: {"num_alloc_retries": state["retries"]})
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction",
                        lambda f, d=None: state["fractions"].append(f))
    return state


def test_the_cap_is_the_smaller_of_the_limit_and_the_gpu_times_the_share(gpu):
    dev = torch.device("cuda", 0)
    assert distributed.memory_size(dev) == TOTAL
    assert distributed.memory_size(dev, 12 * GIB) == 12 * GIB
    assert distributed.memory_size(dev, 40 * GIB) == TOTAL
    assert distributed.memory_cap(dev, 1.0, 12 * GIB) == 12 * GIB
    assert distributed.memory_cap(dev, 0.5, 12 * GIB) == 6 * GIB
    assert distributed.memory_cap(dev, 0.5) == TOTAL // 2


def test_the_kv_budget_comes_from_the_cap(gpu):
    """The KV cache gets the cap less all memory in use (also other programs') less the activation reserve; the size
    that the engine reports is the capped one (the panel's profiles and plans compare it with the GPU size)."""
    dev = torch.device("cuda", 0)
    budget, size = distributed.memory_budget(dev, 1.0, GIB, 12 * GIB)
    assert (budget, size) == (12 * GIB - 2 * GIB - GIB, 12 * GIB)
    assert distributed.memory_budget(dev, 1.0, GIB) == (TOTAL - 3 * GIB, TOTAL)


def test_hold_cap_limits_the_allocator_to_the_cap_less_the_memory_outside_it(gpu):
    """PyTorch's pool may hold the cap less the memory outside it (here 0.5 GiB: the CUDA context and libraries).
    Without a cap below the GPU's memory there is no limit; memory outside the pool above the cap stops the start."""
    dev = torch.device("cuda", 0)
    distributed.hold_cap(dev, 12 * GIB)
    assert gpu["fractions"] == [(12 * GIB - GIB // 2) / TOTAL]
    gpu["used"] = 3 * GIB
    distributed.hold_cap(dev, 12 * GIB)
    assert gpu["fractions"][-1] == (12 * GIB - int(1.5 * GIB)) / TOTAL
    distributed.hold_cap(dev, TOTAL)
    assert len(gpu["fractions"]) == 2
    gpu["used"], gpu["reserved"] = 13 * GIB, 0
    with pytest.raises(RuntimeError, match=r"13\.00 GiB of the GPU is already in use outside seventy's tensors"):
        distributed.hold_cap(dev, 12 * GIB)


def test_with_expandable_segments_the_pool_limit_leaves_room_for_whole_pages(gpu, monkeypatch):
    """With expandable segments, PyTorch maps whole pages of 20 MiB but checks the memory fraction against an
    allocation's size, a multiple of 2 MiB: one allocation can pass the fraction by 18 MiB. hold_cap sets the pool's
    limit that much lower, so that the memory in use stays at the cap or less; without expandable segments the pool
    may hold the cap less the memory outside it."""
    dev = torch.device("cuda", 0)
    assert distributed.EXPANDABLE_PASS == 18 * 2**20
    distributed.hold_cap(dev, 12 * GIB)
    assert gpu["fractions"] == [(12 * GIB - GIB // 2) / TOTAL]
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    distributed.hold_cap(dev, 12 * GIB)
    assert gpu["fractions"][-1] == (12 * GIB - GIB // 2 - distributed.EXPANDABLE_PASS) / TOTAL


def test_the_weights_check_uses_the_cap(gpu, monkeypatch):
    """A model of 14 GiB fits a 32 GB V100, but not the same GPU capped to 12 GiB (--gpu-memory) or to 40 % of its
    memory (--gpu-memory-utilization): the engine stops before it loads, and the message names the cap."""
    from test_engine_checks import tiny_config

    from seventy.engine import engine

    monkeypatch.setattr(memory, "checkpoint_bytes", lambda path: 14 * GIB)
    monkeypatch.setattr(memory, "can_offload", lambda cfg, path: False)
    engine._check_weights_fit(SimpleNamespace(model="m", draft_model=None), [0], tiny_config(False))
    for capped in (SimpleNamespace(model="m", draft_model=None, gpu_memory_limit=12 * GIB),
                   SimpleNamespace(model="m", draft_model=None, gpu_memory_utilization=0.4)):
        with pytest.raises(RuntimeError, match=r"does not fit on 1 GPU: it needs about 14\.0 GiB per GPU") as e:
            engine._check_weights_fit(capped, [0], tiny_config(False))
        assert memory.CAP_NOTE in str(e.value)


def test_shortage_messages_name_the_cap():
    assert memory.CAP_NOTE in memory.load_shortage("the model", 11 * GIB, 12 * GIB, 1, False, True, True)
    assert memory.CAP_NOTE not in memory.load_shortage("the model", 11 * GIB, 12 * GIB, 1, False, True)
    assert memory.CAP_NOTE in memory.activation_shortage(11 * GIB, 12 * GIB, 8192, False, True, True, True)
    assert "--gpu-memory" in memory.kv_shortage(-GIB, GIB, 8, 0)


def test_the_engine_refuses_a_cap_that_is_not_a_size(monkeypatch, capsys):
    from seventy.__main__ import main

    for name in ("PYTORCH_CUDA_ALLOC_CONF", "NCCL_GRAPH_REGISTER", "CUDA_DEVICE_ORDER"):
        monkeypatch.setenv(name, "x")
    assert main(["engine", "--model", "m", "--gpu-memory", "0"]) == 1
    assert "--gpu-memory is a memory size in GiB above 0" in capsys.readouterr().err
    assert main(["engine", "--model", "m", "--gpu-memory-utilization", "1.5"]) == 1
    assert "--gpu-memory-utilization is a share from 0 to 1" in capsys.readouterr().err


def test_the_start_peak_bounds_the_memory_in_use_of_the_whole_start(gpu, monkeypatch):
    """distributed.start_peak: the memory outside PyTorch's pool now (it only grows during a start) plus the largest
    pool of the start, also from before the last reset of the peak statistics."""
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: 5 * GIB)
    assert distributed.start_peak(dev, 0) == GIB // 2 + 5 * GIB
    assert distributed.start_peak(dev, 9 * GIB) == GIB // 2 + 9 * GIB


def test_the_cap_is_held_again_while_the_engine_serves(gpu, capsys):
    """Memory outside PyTorch's pool that appears after the start (CUDA loads the code of a kernel when it first runs)
    counts against the cap while the engine serves: a step after engine.CAP_CHECK_SECONDS holds the cap again on
    every rank (the pool's limit becomes the cap less the memory outside it now), memory["in_use"] becomes the
    fullest GPU's memory in use now, and a GPU above the cap gives one line with the numbers for each new highest.
    A step before the period ends checks nothing."""
    import multiprocessing
    import time

    from seventy.engine import engine as eng

    e = object.__new__(eng.Engine)
    mine, theirs = multiprocessing.Pipe()
    e.device, e._cap, e._capped, e._keep = torch.device("cuda", 0), 12 * GIB, True, memory.SERVE_KEEP
    e._peers, e.workers = [mine], [SimpleNamespace(is_alive=lambda: True, name="worker-1")]
    e.memory, e.requests = {"cap": 12 * GIB, "in_use": 2 * GIB}, {}
    e.stats = {"steps": 0, "prompt_tokens": 0, "cache_hits": 0, "cache_hit_tokens": 0, "preemptions": 0}
    e.model, e.config = SimpleNamespace(par=SimpleNamespace(custom=None)), SimpleNamespace(expert_disk=0.0)
    e.runner = SimpleNamespace(graphs=None, spec_graphs=None)
    e.scheduler = SimpleNamespace(schedule=Plan,
                                  cache=SimpleNamespace(hits=0, hit_tokens=0, host=None), preempted=0)

    def step(worker_in_use: int, due: bool = True) -> None:
        e._cap_checked = time.monotonic() - (eng.CAP_CHECK_SECONDS if due else 0)
        if due:
            theirs.send(("cap", (worker_in_use, 0, 0)))
        e.step()

    gpu["used"] = 3 * GIB
    step(int(11.5 * GIB))
    assert gpu["fractions"] == [(12 * GIB - int(1.5 * GIB) - memory.SERVE_KEEP) / TOTAL]
    assert theirs.recv_bytes() and e.memory["in_use"] == int(11.5 * GIB)
    assert capsys.readouterr().out == ""
    step(13 * GIB)
    assert e.memory["in_use"] == 13 * GIB and len(gpu["fractions"]) == 2
    assert "a GPU has 13.00 GiB in use while serving" in capsys.readouterr().out
    step(13 * GIB)
    assert capsys.readouterr().out == ""
    gpu["used"] = 4 * GIB
    step(0, due=False)
    assert len(gpu["fractions"]) == 3 and e.memory["in_use"] == 13 * GIB


def test_the_pool_keeps_memory_free_outside_it_also_without_a_cap(gpu, monkeypatch):
    """PyTorch's allocator gives its cached blocks back only to its own allocations: without a limit, its cache took
    every free byte under a long mixed load, and a cuBLAS kernel that ran for the first time could not load its code
    (CUBLAS_STATUS_INTERNAL_ERROR in Inkling 2 Mini's vision tower on one GPU). While the engine serves, the pool's
    limit is the cap (here the whole GPU) less the memory outside the pool less memory.SERVE_KEEP, held again every
    engine.CAP_CHECK_SECONDS, with no line about a cap; with expandable segments the keep holds the pass of a
    segment above the limit. The start's steps (keep 0) and a whole-GPU cap still set no limit."""
    import time

    from seventy.engine import engine as eng

    dev = torch.device("cuda", 0)
    assert memory.SERVE_KEEP > distributed.EXPANDABLE_PASS
    distributed.hold_cap(dev, TOTAL)
    assert gpu["fractions"] == []
    distributed.hold_cap(dev, TOTAL, memory.SERVE_KEEP)
    assert gpu["fractions"] == [(TOTAL - GIB // 2 - memory.SERVE_KEEP) / TOTAL]
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    distributed.hold_cap(dev, TOTAL, memory.SERVE_KEEP)
    assert gpu["fractions"][-1] == gpu["fractions"][0]
    e = object.__new__(eng.Engine)
    e.device, e._cap, e._capped, e._keep = dev, TOTAL, False, memory.SERVE_KEEP
    e._peers, e.workers, e.requests = [], [], {}
    e.memory = {"cap": TOTAL, "in_use": 2 * GIB}
    e.stats = {"steps": 0, "prompt_tokens": 0, "cache_hits": 0, "cache_hit_tokens": 0, "preemptions": 0}
    e.model, e.config = SimpleNamespace(par=SimpleNamespace(custom=None)), SimpleNamespace(expert_disk=0.0)
    e.runner = SimpleNamespace(graphs=None, spec_graphs=None)
    e.scheduler = SimpleNamespace(schedule=Plan,
                                  cache=SimpleNamespace(hits=0, hit_tokens=0, host=None), preempted=0)
    gpu["used"] = 5 * GIB
    e._cap_checked = time.monotonic() - eng.CAP_CHECK_SECONDS
    e.step()
    assert gpu["fractions"][-1] == (TOTAL - int(3.5 * GIB) - memory.SERVE_KEEP) / TOTAL
    assert e.memory["in_use"] == 5 * GIB


def test_a_retried_allocation_on_any_rank_shows_in_the_engine_facts_and_its_log(gpu, capsys):
    """The memory check of a step after engine.CAP_CHECK_SECONDS also reads the allocator retries of every rank
    (distributed.alloc_retries): memory["alloc_retries"] counts those of all ranks since the engine was ready (the
    start's own are in memory["start_alloc_retries"]), peer_alloc_retries gives the other ranks' totals to the
    engine's stats (seventy:gpu_alloc_retries_total), and each time the count grows one line names the ranks. Before,
    only the first GPU's retries reached the stats, and no line showed them."""
    import multiprocessing
    import time

    from seventy.engine import engine as eng

    e = object.__new__(eng.Engine)
    mine, theirs = multiprocessing.Pipe()
    e.device, e._cap, e._capped, e._keep = torch.device("cuda", 0), TOTAL, False, memory.SERVE_KEEP
    e._peers, e.workers = [mine], [SimpleNamespace(is_alive=lambda: True, name="worker-1")]
    e._retries_ready = [3, 5]
    e.memory, e.requests = {"cap": TOTAL, "in_use": 2 * GIB, "reserve": 3 * GIB, "alloc_retries": 0}, {}
    e.stats = {"steps": 0, "prompt_tokens": 0, "cache_hits": 0, "cache_hit_tokens": 0, "preemptions": 0}
    e.model, e.config = SimpleNamespace(par=SimpleNamespace(custom=None)), SimpleNamespace(expert_disk=0.0)
    e.runner = SimpleNamespace(graphs=None, spec_graphs=None)
    e.scheduler = SimpleNamespace(schedule=Plan,
                                  cache=SimpleNamespace(hits=0, hit_tokens=0, host=None), preempted=0)

    def step(own: int, worker: int) -> str:
        gpu["retries"] = own
        e._cap_checked = time.monotonic() - eng.CAP_CHECK_SECONDS
        theirs.send(("cap", (2 * GIB, 0, worker)))
        e.step()
        assert theirs.recv_bytes()
        return capsys.readouterr().out

    assert step(3, 5) == ""
    assert e.memory["alloc_retries"] == 0 and e.peer_alloc_retries == [5]
    out = step(3, 7)
    assert e.memory["alloc_retries"] == 2 and e.memory["alloc_retries_ranks"] == [0, 2] and e.peer_alloc_retries == [7]
    assert "the allocator retried 2 allocation(s) since the start (rank 1: 2)" in out and "3.00 GiB" in out
    out = step(4, 7)
    assert e.memory["alloc_retries"] == 3 and "retried 3 allocation(s) since the start (rank 0: 1, rank 1: 2)" in out
    assert step(4, 7) == ""


def test_the_engine_stats_count_the_retries_of_every_rank(monkeypatch):
    """seventy:gpu_alloc_retries_total counts the retries of the first GPU (read by AllocatorCounters) and of the
    other ranks (Engine.peer_alloc_retries, from their last memory check)."""
    from seventy.api.core import AllocatorCounters

    monkeypatch.setattr(torch.cuda, "memory_stats", lambda d=None: {"num_alloc_retries": 4})
    counters = AllocatorCounters(torch.device("cuda", 0))
    assert counters.read(10.0, [2, 1])["alloc_retries"] == 7


def test_the_steps_of_the_start_check_no_cap(gpu):
    """The start's own steps (the activation profile, Engine._measure_reserve) come before memory exists and often
    more than engine.CAP_CHECK_SECONDS after the cap was set (the weights load in between): they hold no cap. Before,
    such a step failed the start (no attribute memory)."""
    import time

    from seventy.engine import engine as eng

    e = object.__new__(eng.Engine)
    e.device, e._cap, e._capped, e._keep = torch.device("cuda", 0), 12 * GIB, True, 0
    e._peers, e.workers, e.requests = [], [], {}
    e.stats = {"steps": 0, "prompt_tokens": 0, "cache_hits": 0, "cache_hit_tokens": 0, "preemptions": 0}
    e.model, e.config = SimpleNamespace(par=SimpleNamespace(custom=None)), SimpleNamespace(expert_disk=0.0)
    e.runner = SimpleNamespace(graphs=None, spec_graphs=None)
    e.scheduler = SimpleNamespace(schedule=Plan,
                                  cache=SimpleNamespace(hits=0, hit_tokens=0, host=None), preempted=0)
    e._cap_checked = time.monotonic() - 2 * eng.CAP_CHECK_SECONDS
    gpu["used"] = 3 * GIB
    e.step()
    assert gpu["fractions"] == [] and e.stats["steps"] == 1


def test_info_has_the_memory_in_use_of_the_latest_check():
    """/info's memory.in_use is the value of the engine's latest cap check (sent with its counters), not the value
    at the start."""
    from seventy.api import core

    client = object.__new__(core.EngineClient)
    client.info, client.stats = {"memory": {"cap": 12 * GIB, "in_use": 11 * GIB}}, {}
    client.take_stats({"steps": 5, "memory_in_use": 12 * GIB + 1})
    assert client.info["memory"]["in_use"] == 12 * GIB + 1 and client.stats["steps"] == 5
    client.take_stats({"steps": 6})
    assert client.info["memory"]["in_use"] == 12 * GIB + 1 and client.stats == {"steps": 6}


def test_info_has_the_allocator_retries_of_the_latest_check():
    """/info's memory.alloc_retries and alloc_retries_ranks are those of the engine's latest memory check (every rank
    since ready), not the zeros of the start."""
    from seventy.api import core

    client = object.__new__(core.EngineClient)
    client.info = {"memory": {"alloc_retries": 0, "alloc_retries_ranks": [0, 0]}}
    client.take_stats({"memory_alloc_retries": 3, "memory_alloc_retries_ranks": [1, 2]})
    assert client.info["memory"]["alloc_retries"] == 3 and client.info["memory"]["alloc_retries_ranks"] == [1, 2]
