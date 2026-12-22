"""The setup of the peer-to-peer all-reduce (allreduce.CustomAllReduce) on the CPU over gloo, with a stand-in kernel
library: when opening a peer's buffer fails on one rank (a host that reports peer access that it does not give),
every rank ends the setup at once with the same problem, no rank runs the start check, and NCCL is set to run
without peer-to-peer transfers; rank 0 reports this slower path with its reason (seventy.fallbacks, /info). No rank
stops with the error or waits for the other."""

import ctypes
import os
import time

import torch.multiprocessing as mp
from conftest import from_ranks

WAIT = 60
"""Seconds for the result of the ranks: the setup takes well under a second; the old code waited in the store for
the failed rank (the process group's time limit, 600 s)."""


class FakeLib:
    """The allreduce entry points of the kernel library: every call works, except opening a peer's buffer on the
    rank that fail_open names (CUDA error 217, peer access not supported)."""

    def __init__(self, rank: int, fail_open: int):
        self.rank, self.fail_open, self.calls = rank, fail_open, []

    def seventy_ar_alloc(self, world, slot, ptr, handle):
        ptr._obj.value = 4096 * (self.rank + 1)
        ctypes.memmove(handle, bytes([self.rank + 1]) * 64, 64)
        return 0

    def seventy_ar_open(self, handle, ptr):
        self.calls.append("open")
        if self.rank == self.fail_open:
            return 217
        ptr._obj.value = 4096 * (ord(handle[0]) + 8)
        return 0

    def seventy_ar_context(self, rank, world, ptrs, slot, ctx):
        self.calls.append("context")
        ctx._obj.value = 1
        return 0

    def seventy_ar_guard(self, ctx, page, timeout):
        self.calls.append("guard")
        return 0

    def seventy_error_string(self, code):
        return b"peer access is not supported between these two devices"


def run_rank(rank: int, size: int, port: int, queue) -> None:
    from seventy.engine import allreduce, distributed
    from seventy.ops import _lib

    fake = FakeLib(rank, fail_open=1)
    allreduce.lib = _lib.lib = lambda: fake
    allreduce.CustomAllReduce.check = lambda self: "the start check ran"
    os.environ.pop("NCCL_P2P_DISABLE", None)
    distributed.init(rank, size, port, "gloo")
    t0 = time.monotonic()
    ar = allreduce.CustomAllReduce(rank, size, "cuda:0", dim=256)
    took = time.monotonic() - t0
    from seventy import fallbacks

    queue.put((rank, (ar.usable, ar.problem, os.environ.get("NCCL_P2P_DISABLE"), fake.calls, took,
                      fallbacks.taken())))
    distributed.shutdown()


def test_a_peer_buffer_that_does_not_open_turns_the_kernels_off_on_every_rank():
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, 3, port, queue)) for r in range(3)]
    for p in procs:
        p.start()
    try:
        got = dict(from_ranks(queue, procs, WAIT) for _ in range(3))
    finally:
        for p in procs:
            p.join(timeout=WAIT)
            if p.is_alive():
                p.kill()
    want = ("GPU 1: ar_open failed: peer access is not supported between these two devices (code 217) (the buffer "
            "of GPU 0)")
    for rank, (usable, problem, p2p_off, calls, took, reasons) in got.items():
        assert not usable and p2p_off == "1", (rank, got[rank])
        assert problem == want, (rank, problem)
        assert took < 10, (rank, took)
        assert reasons == ([f"the GPUs report peer access, but the peer-to-peer check failed ({want}); every "
                            "all-reduce uses NCCL without peer-to-peer transfers (NCCL_P2P_DISABLE=1), which is "
                            "slower"] if rank == 0 else []), (rank, reasons)
    assert "guard" in got[0][3] and "guard" not in got[1][3]
    assert all(p.exitcode == 0 for p in procs)
