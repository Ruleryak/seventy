"""Expert rebalancing of prompt steps on 2, 3 or 4 GPUs (MoE._large with seventy/model/rebalance.py): with routing that
loads one GPU's experts more, the GPUs move slots of replicated experts, and every GPU's MoE output (its partial sum
before the all-reduce) keeps the bits of the same step without rebalancing, over prompt steps of several sizes. Every
floating-point buffer of torch.empty and torch.empty_like holds NaN before a kernel writes it, so a row that no kernel
writes cannot take the values of an earlier step from the caching allocator."""

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available():
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs CUDA GPUs")]

HIDDEN, WIDTH, EXPERTS, TOP_K = 256, 64, 32, 4


def _full_stack(g, n, k):
    return (torch.randint(0, 256, (EXPERTS, n, k // 2), generator=g, dtype=torch.uint8),
            torch.randint(0x30, 0x40, (EXPERTS, n, k // 16), generator=g, dtype=torch.uint8),
            torch.rand(EXPERTS, n, generator=g) * 0.002 + 0.0005)


def _layer(rank, world, dev):
    """A MoE layer of this rank's experts (32 experts, top 4, NVFP4 repacked) whose router favors the experts of
    GPU 0, with gate_up replicas of 3 experts of each other GPU."""
    from types import SimpleNamespace

    from seventy.model.moe import ExpertStack, MoE
    from seventy.parallel import Parallel
    from seventy.split import balanced

    g = torch.Generator().manual_seed(17)
    gate_up, down = _full_stack(g, 2 * WIDTH, HIDDEN), _full_stack(g, HIDDEN, WIDTH)
    router = torch.randn(EXPERTS, HIDDEN, generator=g) * 0.05
    router[: EXPERTS // world] += 0.04
    router = router.bfloat16().float()
    shared_gate = (torch.randn(1, HIDDEN, generator=g) * 0.05).bfloat16().float()
    wgu = (torch.randn(2 * WIDTH, HIDDEN, generator=g) * 0.05).half().to(dev)
    wd = (torch.randn(HIDDEN, WIDTH, generator=g) * 0.05).half().to(dev)
    m = MoE.__new__(MoE)
    m.cache, m.prefix = None, "layer"
    m.cfg = SimpleNamespace(num_experts=EXPERTS, experts_per_token=TOP_K, norm_topk_prob=True)
    m.par = Parallel(rank, world)
    m.top_k, m.dtype, m.device = TOP_K, torch.float16, dev
    m.e0, m.e1 = balanced(EXPERTS, world, rank)
    m.router, m.shared_gate = router.to(dev), shared_gate.to(dev)
    m.gates, m.gate_scale = None, 1.0
    m.use_fp16_gates()

    def stack(full, experts):
        packed, scales, alpha = full
        return ExpertStack(packed=packed[experts].to(dev), scales=scales[experts].to(dev), alpha=alpha[experts].to(dev))

    m.gate_up, m.down = stack(gate_up, list(range(m.e0, m.e1))), stack(down, list(range(m.e0, m.e1)))
    m.gate_up.to_gemm()
    m.down.to_gemm()
    m.shared_gate_up = lambda x: x @ wgu.T
    m.shared_down = lambda x: x @ wd.T
    ranking = list(range(EXPERTS))
    m.set_replicas(lambda mine: stack(gate_up, mine), 3, ranking)
    return m


def _poison(make):
    """torch.empty or torch.empty_like whose floating-point results hold NaN."""

    def empty(*args, **kwargs):
        t = make(*args, **kwargs)
        return t.fill_(float("nan")) if t.is_floating_point() else t

    return empty


def run_rank(rank, world, port, queue):
    from seventy.engine import distributed
    from seventy.model import moe

    torch.empty, torch.empty_like = _poison(torch.empty), _poison(torch.empty_like)
    torch.cuda.set_device(rank)
    distributed.init(rank, world, port, "nccl")
    dev = torch.device("cuda", rank)
    errors = []
    m = _layer(rank, world, dev)
    rb = m.rebalance
    moe.REBALANCE_ROWS = 1
    g = torch.Generator().manual_seed(23)
    for step, tokens in enumerate((700, 129, 2048, 333, 1500, 2600)):
        x = (torch.randn(tokens, HIDDEN, generator=g) + 0.5).half().to(dev)
        moves = rb.moves
        if step % 2:
            m.rebalance = rb
            got = m._large(x)
            m.rebalance = None
            want = m._large(x)
        else:
            m.rebalance = None
            want = m._large(x)
            m.rebalance = rb
            got = m._large(x)
        torch.cuda.synchronize()
        if torch.isnan(want.float()).any():
            errors.append(f"{tokens} tokens: NaN in the output without rebalancing")
        if not torch.equal(got, want):
            bad = int((got != want).any(dim=1).sum())
            errors.append(f"{tokens} tokens ({rb.moves - moves} moves): rebalanced output differs in {bad} rows")
    if rb.moves == 0:
        errors.append("no step moved any slot")
    queue.put((rank, errors))
    distributed.shutdown()


@pytest.mark.parametrize("world", [2, 3, 4])
def test_rebalanced_prompt_steps_keep_the_bits(world):
    from seventy.engine import distributed

    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(from_ranks(queue, procs, 300) for _ in range(world))
    for p in procs:
        p.join(timeout=60)
    assert all(not e for e in results.values()), results
