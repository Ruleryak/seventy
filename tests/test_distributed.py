"""The rendezvous store of rank 0 keeps its port from before the workers start until the process group ends; a CPU
process group starts and ends without CUDA."""

import errno
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from seventy.engine import distributed

WAIT = 600
"""Seconds that a step of these tests may take on a loaded machine (the process group's own timeout)."""


def _worker(rank, size, port, queue):
    distributed.init(rank, size, port, "gloo")
    t = torch.tensor([float(rank + 1)])
    dist.all_reduce(t)
    queue.put(float(t))
    distributed.shutdown()


def test_master_store_holds_its_port_and_workers_join():
    store = distributed.master_store(2)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(OSError) as e:
            s.bind(("127.0.0.1", store.port))
        assert e.value.errno == errno.EADDRINUSE
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    p = ctx.Process(target=_worker, args=(1, 2, store.port, queue))
    p.start()
    try:
        distributed.init(0, 2, store.port, "gloo", store)
        t = torch.tensor([1.0])
        dist.all_reduce(t)
        assert float(t) == 3.0 and queue.get(timeout=WAIT) == 3.0
        distributed.shutdown()
        p.join(timeout=WAIT)
        assert p.exitcode == 0
    finally:
        distributed.shutdown()
        if p.is_alive():
            p.kill()
            p.join(timeout=WAIT)


def test_a_cpu_group_ends_without_touching_cuda(monkeypatch):
    """shutdown() of a gloo group does not wait for the GPU, so a CUDA error that an earlier user of the process left
    (a full test run: GPU tests before this one) does not fail it."""

    def broken():
        raise RuntimeError("CUDA error: CUDA-capable device(s) is/are busy or unavailable")

    distributed.init(0, 1, 0, "gloo", distributed.master_store(1))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", broken)
    try:
        distributed.shutdown()
    finally:
        monkeypatch.undo()
        distributed.shutdown()
    assert not dist.is_initialized()


def test_store_keys_count_per_process_group():
    """store_key counts from 0 in each process group, so rank 0 of a second group in the same process (an engine
    after another one in a test run) takes the same keys as the new worker processes."""
    keys = []
    for _ in range(2):
        distributed.init(0, 1, 0, "gloo", distributed.master_store(1))
        try:
            keys.append([distributed.store_key("seventy/ar") for _ in range(2)])
        finally:
            distributed.shutdown()
    assert keys == [["seventy/ar/0", "seventy/ar/1"]] * 2


@pytest.mark.parametrize("conf, given, want", [
    ("expandable_segments:True", None, "0"), ("expandable_segments:True", "1", "0"),
    ("max_split_size_mb:64,expandable_segments:True", None, "0"), ("expandable_segments:False", None, None),
    ("", "1", "1")])
def test_nccl_does_not_register_graph_buffers_in_expandable_segments(monkeypatch, capsys, conf, given, want):
    """nccl_environment (every NCCL process group, also of Engine used as a library): with expandable segments,
    NCCL_GRAPH_REGISTER=0 (a registered all-gather captured in a CUDA graph writes the wrong memory; GPU test in
    test_graph_gather_gpu.py); a user's other value is replaced with a message; without them, NCCL's own default."""
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", conf)
    if given is None:
        monkeypatch.delenv("NCCL_GRAPH_REGISTER", raising=False)
    else:
        monkeypatch.setenv("NCCL_GRAPH_REGISTER", given)
    distributed.nccl_environment()
    import os

    assert os.environ.get("NCCL_GRAPH_REGISTER") == want
    assert ("is replaced by 0" in capsys.readouterr().out) == (given == "1" and want == "0")
