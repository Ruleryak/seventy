"""The failure word of a tensor-parallel group (seventy.engine.distributed.FailureWord) on the CPU over gloo: a rank
that fails records its reason, and every other rank's watch thread reads the word and aborts its collectives within
a fraction of a second; the first failure stays the reason; the waits of the peer-to-peer all-reduce kernels write
the same word."""

import time

import pytest
import torch.multiprocessing as mp
from conftest import from_ranks

WAIT = 600
"""Seconds that the ranks of a test may take on a loaded machine."""


def run_rank(rank: int, size: int, port: int, queue, events, failed_at) -> None:
    from seventy.engine import distributed

    aborts = []
    distributed.abort_collectives = lambda: aborts.append(time.monotonic())
    distributed.ABORT_WAIT_S = 5.0
    distributed.init(rank, size, port, "gloo")
    events["ready"].wait(WAIT)
    if rank == 1:
        failed_at.value = time.monotonic()
        distributed.fail("ValueError: the step of rank 1 failed")
        events["failed"].set()
        events["checked"].wait(WAIT)
    else:
        events["failed"].wait(WAIT)
        start = time.monotonic()
        while not aborts and time.monotonic() - start < 5:
            time.sleep(0.01)
        distributed.fail("RuntimeError: NCCL communicator was aborted")
    queue.put((rank, distributed.failure_reason(), len(aborts), aborts[0] - failed_at.value if aborts else -1))
    if rank == 0:
        events["checked"].set()
    distributed.shutdown()


def test_a_failed_rank_stops_the_others_with_its_reason():
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    events = {k: ctx.Event() for k in ("ready", "failed", "checked")}
    failed_at = ctx.Value("d", 0.0)
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, 3, port, queue, events, failed_at)) for r in range(3)]
    for p in procs:
        p.start()
    events["ready"].set()
    try:
        got = {r: rest for r, *rest in (from_ranks(queue, procs, WAIT) for _ in range(3))}
    finally:
        for p in procs:
            p.join(timeout=WAIT)
    for rank, (reason, aborts, after) in got.items():
        assert reason == "rank 1 stopped: ValueError: the step of rank 1 failed", rank
        assert aborts == 1 and 0 <= after < 2 * distributed.WATCH_S + 0.5, (rank, aborts, after)
    assert all(p.exitcode == 0 for p in procs)


def test_the_word_of_an_all_reduce_wait_and_the_engine_check(monkeypatch):
    """A wait of the peer-to-peer all-reduce that gave up writes site << 8 | rank + 1 (csrc/allreduce.cu); the engine's
    check after each step tells it from a failed rank."""
    from seventy.engine import distributed
    from seventy.engine.engine import Engine

    aborts = []
    monkeypatch.setattr(distributed, "abort_collectives", lambda: aborts.append(1))
    store = distributed.master_store(1)
    group = distributed.FailureWord(store, "test/failure", 0, 1)
    monkeypatch.setattr(distributed, "_failure", group)
    Engine._check_collectives(None)
    group.page.map[0:4] = ((4 << 8) | 2).to_bytes(4, "little")
    with pytest.raises(RuntimeError, match="peer-to-peer all-reduce stopped: rank 1 waited more than the time "
                                           "limit for two-shot flags"):
        Engine._check_collectives(None)
    deadline = time.monotonic() + 5
    while not aborts and time.monotonic() < deadline:
        time.sleep(0.01)
    assert aborts == [1]
    group.page.map[0:4] = ((distributed.FAILED << 8) | 1).to_bytes(4, "little")
    group.fail("OSError: no space left on device")
    with pytest.raises(RuntimeError, match="^tensor parallel stopped: rank 0 stopped: OSError: no space left"):
        Engine._check_collectives(None)
    group.abort_thread.join(5)
    assert aborts == [1]
    group.close()


def test_a_failed_step_records_its_reason_and_names_the_first_failure(monkeypatch):
    """Engine.step: a step that fails writes its reason into the failure word (so the other ranks stop at once); when
    another rank failed first (this rank's collective was aborted), the error names that rank's reason."""
    from types import SimpleNamespace

    from seventy.engine import distributed
    from seventy.engine.engine import CollectiveFailure, Engine

    aborts = []
    monkeypatch.setattr(distributed, "abort_collectives", lambda: aborts.append(1))
    store = distributed.master_store(1)

    def failing(error):
        def step():
            raise error
        return SimpleNamespace(_step=step)

    group = distributed.FailureWord(store, "test/step-own", 0, 1)
    monkeypatch.setattr(distributed, "_failure", group)
    with pytest.raises(ValueError, match="bad request state"):
        Engine.step(failing(ValueError("bad request state")))
    group.abort_thread.join(5)
    assert group.reason() == "rank 0 stopped: ValueError: bad request state" and aborts == [1]
    group.close()

    group = distributed.FailureWord(store, "test/step-first", 0, 1)
    group.reason_bytes = (4096 - distributed.REASON_AT) // 2
    at = distributed.REASON_AT + group.reason_bytes
    group.page.map[at : at + 18] = b"OOM in the expert\0"
    group.page.map[0:4] = ((distributed.FAILED << 8) | 2).to_bytes(4, "little")
    monkeypatch.setattr(distributed, "_failure", group)
    with pytest.raises(CollectiveFailure, match="^tensor parallel stopped: rank 1 stopped: OOM in the expert$"):
        Engine.step(failing(RuntimeError("NCCL communicator was aborted")))
    group.close()


def test_the_abort_runs_beside_the_caller_and_shutdown_waits_for_it(monkeypatch, capsys):
    """NCCL's abort returns only when no CUDA graph with its work is left: fail() starts it in a thread of its own,
    so the caller can drop its graphs; shutdown waits for it (ABORT_WAIT_S) and leaves the process group alone when it
    does not end."""
    import threading

    from seventy.engine import distributed

    released = threading.Event()
    monkeypatch.setattr(distributed, "abort_collectives", lambda: released.wait(30))
    monkeypatch.setattr(distributed, "ABORT_WAIT_S", 0.5)
    store = distributed.master_store(1)
    group = distributed.FailureWord(store, "test/abort-thread", 0, 1)
    monkeypatch.setattr(distributed, "_failure", group)
    t0 = time.monotonic()
    distributed.fail("RuntimeError: a step failed")
    assert time.monotonic() - t0 < 0.5 and group.abort_thread.is_alive()
    distributed.shutdown()
    assert "the abort of the NCCL communicators did not end in" in capsys.readouterr().out
    released.set()
    group.abort_thread.join(5)
    assert not group.abort_thread.is_alive() and distributed.failure() is None
