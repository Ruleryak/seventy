"""The all-reduce without the peer-to-peer kernels (Parallel.all_reduce with custom=None) on the CPU over gloo. In
the row-invariant mode (seventy.parallel.ordered_all_reduce) every value is the FP32 sum of the ranks' values in rank
order, rounded once, as in csrc/allreduce.cu. So equal rows get equal sums wherever they are in the message, also
when the message size changes, for the gathered (small) and the exchanged (large) form. In the default mode it is the
backend's own all-reduce (NCCL on GPUs), which is faster on prompt steps."""

import io

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

WAIT = 600
"""Seconds that the ranks of a test may take on a loaded machine."""

DIM = 640


def inputs(rank: int, rows: int, dtype: torch.dtype) -> torch.Tensor:
    """Rank rank's partial sums [rows, DIM]: rows 0 and rows - 1 are the same row (a second copy of one request in
    the step), the values span many exponents, so FP16 sums that round at every step differ from one rounding."""
    g = torch.Generator().manual_seed(1000 + rank)
    x = torch.randn(rows, DIM, generator=g) * torch.exp2(torch.randint(-6, 6, (rows, DIM), generator=g).float())
    x[rows - 1] = x[0]
    if not dtype.is_floating_point:
        return (x * 100).to(dtype)
    return x.to(dtype)


def want(world: int, rows: int, dtype: torch.dtype) -> torch.Tensor:
    """The sum in rank order in FP32 (FP64 for FP64), rounded once; integers summed exactly."""
    if not dtype.is_floating_point:
        return sum(inputs(r, rows, dtype) for r in range(world))
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    total = inputs(0, rows, dtype).to(wide)
    for r in range(1, world):
        total = total + inputs(r, rows, dtype).to(wide)
    return total.to(dtype)


CASES = [(rows, dtype) for rows in (3, 17, 1201) for dtype in (torch.float16, torch.bfloat16, torch.float32)] + \
    [(17, torch.int32), (5, torch.float64)]
"""(rows, dtype): 3 and 17 rows take the gather form (GATHER_SUM_BYTES), 1201 rows the exchange form, whose shards
do not split evenly over 3 ranks."""


def run_rank(rank: int, size: int, port: int, queue, row_invariant: bool = True) -> None:
    """Rank rank's results of Parallel.all_reduce for CASES and a strided tensor, in the row-invariant mode or the
    default mode; in the default mode each entry also holds the backend's all_reduce of the same input."""
    torch.set_num_threads(2)
    from seventy.engine import distributed
    from seventy.ops import kernels
    from seventy.parallel import GATHER_SUM_BYTES, Parallel

    kernels.ROW_INVARIANT = row_invariant
    distributed.init(rank, size, port, "gloo")
    par = Parallel(rank, size)
    results = []
    for rows, dtype in CASES:
        x = inputs(rank, rows, dtype)
        big = x.numel() * x.element_size() > GATHER_SUM_BYTES
        got = par.all_reduce(x)
        backend = inputs(rank, rows, dtype)
        torch.distributed.all_reduce(backend)
        results.append((rows, str(dtype), big, got.data_ptr() == x.data_ptr(), got.clone(), backend))
    strided = inputs(rank, 9, torch.float16).t()
    par.all_reduce(strided)
    backend = inputs(rank, 9, torch.float16).t().contiguous()
    torch.distributed.all_reduce(backend)
    results.append((9, "strided", False, True, strided.t().contiguous(), backend.t().contiguous()))
    buf = io.BytesIO()
    torch.save(results, buf)
    queue.put((rank, buf.getvalue()))
    distributed.shutdown()


def run_ranks(size: int, row_invariant: bool) -> dict:
    """Each rank's run_rank results."""
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, size, port, queue, row_invariant)) for r in range(size)]
    for p in procs:
        p.start()
    try:
        return {r: torch.load(io.BytesIO(b)) for r, b in (from_ranks(queue, procs, WAIT) for _ in range(size))}
    finally:
        for p in procs:
            p.join(timeout=WAIT)


@pytest.mark.parametrize("size", [2, 3])
def test_the_all_reduce_adds_the_ranks_in_rank_order(size):
    got = run_ranks(size, True)
    forms = set()
    for rank in range(size):
        for (rows, name, big, in_place, out, _), (_, dtype) in zip(got[rank], CASES + [(9, torch.float16)]):
            forms.add(big)
            expected = want(size, rows, dtype)
            assert in_place, (rank, rows, name)
            assert torch.equal(out, expected), (rank, rows, name)
            assert torch.equal(out[0], out[rows - 1]), (rank, rows, name)
    assert forms == {False, True}


def test_the_default_mode_takes_the_backends_own_all_reduce():
    """Without the row-invariant mode, Parallel.all_reduce gives the bits of the backend's all-reduce (NCCL on GPUs,
    here gloo), in place, also for a strided tensor: on 3 ranks some of its FP16 sums differ from the rank-order sum,
    so this fails while the default mode takes ordered_all_reduce."""
    got = run_ranks(3, False)
    for rank in range(3):
        for rows, name, big, in_place, out, backend in got[rank]:
            assert in_place, (rank, rows, name)
            assert torch.equal(out, backend), (rank, rows, name)


def test_the_exchange_shards_are_whole_multiples_of_shard_align(monkeypatch):
    """The exchange form cuts the message into shards of whole multiples of SHARD_ALIGN values, also when the ranks
    do not split it evenly: on 3 V100s, shards of n / 3 values (not 128-byte aligned) made an 8192 x 2048 FP16 sum
    take 2.39 ms, aligned shards 1.34 ms, with equal bits (2 and 4 GPUs: equal times)."""
    from seventy import parallel

    shards = []

    def exchange(out, inp, group=None):
        shards.append(out.numel() // 3)
        out.copy_(inp)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 3)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor",
                        lambda out, inp, group=None: out.copy_(inp.repeat(3)))
    parallel.ordered_all_reduce(torch.ones(1201, DIM, dtype=torch.float16))
    assert shards and shards[0] % parallel.SHARD_ALIGN == 0


SCATTER_ROWS = 7
"""Rows of each rank's part in the reduce-scatter test."""


def run_scatter_rank(rank: int, size: int, port: int, queue) -> None:
    torch.set_num_threads(2)
    from seventy.engine import distributed
    from seventy.ops import kernels
    from seventy.parallel import reduce_scatter_sum

    kernels.ROW_INVARIANT = True
    distributed.init(rank, size, port, "gloo")
    results = []
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        x = inputs(rank, size * SCATTER_ROWS, dtype)
        out = torch.empty(SCATTER_ROWS, DIM, dtype=dtype)
        got = reduce_scatter_sum(out, x)
        results.append((str(dtype), got.data_ptr() == out.data_ptr(), got.clone()))
    buf = io.BytesIO()
    torch.save(results, buf)
    queue.put((rank, buf.getvalue()))
    distributed.shutdown()


@pytest.mark.parametrize("size", [2, 3])
def test_the_reduce_scatter_has_the_sums_of_the_all_reduce(size):
    """In the row-invariant mode the sequence-parallel prefill (qwen4_exp._forward_sp) returns the blocks' partial
    sums with parallel.reduce_scatter_sum: each rank's rows must be those of that mode's all-reduce of the replicated
    path, bit for bit (the FP32 sum in rank order, rounded once)."""
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_scatter_rank, args=(r, size, port, queue)) for r in range(size)]
    for p in procs:
        p.start()
    try:
        got = {r: torch.load(io.BytesIO(b)) for r, b in (from_ranks(queue, procs, WAIT) for _ in range(size))}
    finally:
        for p in procs:
            p.join(timeout=WAIT)
    for rank in range(size):
        rows = slice(rank * SCATTER_ROWS, (rank + 1) * SCATTER_ROWS)
        for (name, in_out, out), dtype in zip(got[rank], (torch.float16, torch.bfloat16, torch.float32)):
            assert in_out, (rank, name)
            assert torch.equal(out, want(size, size * SCATTER_ROWS, dtype)[rows]), (rank, name)


def test_the_default_mode_reduce_scatter_is_nccls(monkeypatch):
    """Without the row-invariant mode, reduce_scatter_sum takes NCCL's reduce-scatter (the default mode's all-reduce
    is NCCL's too); in that mode, the all_to_all and the rank-order sum."""
    from seventy import parallel
    from seventy.ops import kernels

    calls = []
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 3)
    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor",
                        lambda out, x, group=None: calls.append("reduce_scatter") or out.copy_(x[: out.shape[0]]))
    monkeypatch.setattr(torch.distributed, "all_to_all_single",
                        lambda out, x, group=None: calls.append("all_to_all") or out.copy_(x))
    x = torch.ones(3 * SCATTER_ROWS, DIM, dtype=torch.float16)
    out = torch.empty(SCATTER_ROWS, DIM, dtype=torch.float16)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    parallel.reduce_scatter_sum(out, x)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    parallel.reduce_scatter_sum(out, x)
    assert calls == ["reduce_scatter", "all_to_all"]
