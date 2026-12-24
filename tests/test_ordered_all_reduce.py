"""The all-reduce without the peer-to-peer kernels (Parallel.all_reduce with custom=None, seventy.parallel
.ordered_all_reduce) on the CPU over gloo: every value is the FP32 sum of the ranks' values in rank order, rounded
once, as in csrc/allreduce.cu. So equal rows get equal sums wherever they are in the message, also when the
message size changes, for the gathered (small) and the exchanged (large) form."""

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


def run_rank(rank: int, size: int, port: int, queue) -> None:
    torch.set_num_threads(2)
    from seventy.engine import distributed
    from seventy.parallel import GATHER_SUM_BYTES, Parallel

    distributed.init(rank, size, port, "gloo")
    par = Parallel(rank, size)
    results = []
    for rows, dtype in CASES:
        x = inputs(rank, rows, dtype)
        big = x.numel() * x.element_size() > GATHER_SUM_BYTES
        got = par.all_reduce(x)
        results.append((rows, str(dtype), big, got.data_ptr() == x.data_ptr(), got.clone()))
    strided = inputs(rank, 9, torch.float16).t()
    par.all_reduce(strided)
    results.append((9, "strided", False, True, strided.t().contiguous()))
    buf = io.BytesIO()
    torch.save(results, buf)
    queue.put((rank, buf.getvalue()))
    distributed.shutdown()


@pytest.mark.parametrize("size", [2, 3])
def test_the_all_reduce_adds_the_ranks_in_rank_order(size):
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, size, port, queue)) for r in range(size)]
    for p in procs:
        p.start()
    try:
        got = {r: torch.load(io.BytesIO(b)) for r, b in (from_ranks(queue, procs, WAIT) for _ in range(size))}
    finally:
        for p in procs:
            p.join(timeout=WAIT)
    forms = set()
    for rank in range(size):
        for (rows, name, big, in_place, out), (_, dtype) in zip(got[rank], CASES + [(9, torch.float16)]):
            forms.add(big)
            expected = want(size, rows, dtype)
            assert in_place, (rank, rows, name)
            assert torch.equal(out, expected), (rank, rows, name)
            assert torch.equal(out[0], out[rows - 1]), (rank, rows, name)
    assert forms == {False, True}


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
