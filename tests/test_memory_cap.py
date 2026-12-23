"""The GPU memory cap (--gpu-memory, --gpu-memory-utilization): the engine plans with the capped size and holds
PyTorch's allocator below the cap less the memory in use outside it. CPU tests with the CUDA queries replaced."""

from types import SimpleNamespace

import pytest
import torch

from seventy import memory
from seventy.engine import distributed

GIB = 2**30
TOTAL = 34089730048
"""The memory that CUDA reports for a 32 GB V100."""


@pytest.fixture
def gpu(monkeypatch):
    """A 32 GB V100 with used bytes in use (state["used"]), of which PyTorch's pool holds state["reserved"]; the
    memory fractions set (state["fractions"])."""
    state = {"used": 2 * GIB, "reserved": int(1.5 * GIB), "fractions": []}
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(total_memory=TOTAL))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (TOTAL - state["used"], TOTAL))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: state["reserved"])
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
