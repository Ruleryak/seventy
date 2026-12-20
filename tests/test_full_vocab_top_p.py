"""Top-p sampling over the whole vocabulary in the speculative graphs (seventy.engine.spec: nucleus_floor raises a
row's min_p to the weight of the last token of its nucleus, then FullVocab and full_vocab_accept sample as for
min_p). The floor is checked against a sort of the whole vocabulary (from the top logits and by the radix passes,
also on tensor-parallel shards, gloo), the acceptance against a float64 reference with the same random numbers and
against the host verify path (spec.accept) by the distribution of its tokens on fixed seeds, and on a GPU against the
CPU (the radix kernel, the eager path and a CUDA graph)."""

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

from seventy.engine.sampling import RowState, SamplingParams
from seventy.engine.spec import FullVocab, accept, full_vocab_accept, nucleus_floor


def _sorted_floor(logits: torch.Tensor, temp: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    """The weight exp((tau - top) / temp) of the last logit tau of each row's nucleus, by a float64 sort (as
    sampling._filter keeps the nucleus); 0 for rows with top_p 1."""
    out = torch.zeros(logits.shape[0], dtype=torch.float64)
    for i in range(logits.shape[0]):
        if float(top_p[i]) >= 1.0:
            continue
        x = logits[i].double() / float(temp[i])
        p = torch.softmax(x, -1)
        sp, order = torch.sort(p, descending=True)
        kept = int(((torch.cumsum(sp, -1) - sp) <= float(top_p[i])).sum())
        tau = logits[i, order[kept - 1]].double()
        out[i] = torch.exp((tau - logits[i].double().max()) / float(temp[i]))
    return out


def _rows(seed: int, rows: int = 48, v: int = 5000):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, v, generator=g) * (torch.rand(rows, 1, generator=g) * 3 + 0.2)
    logits[: rows // 3, :20] += 5.0
    temp = torch.rand(rows, generator=g) + 0.4
    top_p = torch.rand(rows, generator=g) * 0.6 + 0.35
    top_p[::7] = 1.0
    return logits, temp, top_p


def _assert_nucleus_floors(got, logits, temp, top_p, rel: float = 1e-5):
    """Each floor in got keeps a nucleus: the tokens above it weigh at most top_p of the total and the tokens down to
    it at least top_p, both within rel of the total (float64; the floor of a sum within FP32 rounding of top_p may
    pick either neighbour)."""
    for i in range(logits.shape[0]):
        if float(top_p[i]) >= 1.0:
            assert float(got[i]) == 0.0
            continue
        w = torch.exp((logits[i].double() - logits[i].double().max()) / float(temp[i]))
        floor = float(got[i]) / (1 - 2.0 ** -20)
        kept = w >= floor * (1 - 1e-6)
        last = w[kept].min()
        total, goal = float(w.sum()), float(top_p[i]) * float(w.sum())
        assert float(w[kept].sum() - last) <= goal + rel * total
        assert float(w[kept].sum()) >= goal - rel * total


@pytest.mark.parametrize("with_top", [True, False])
@pytest.mark.parametrize("seed", [0, 1])
def test_floor_matches_a_sort_of_the_vocabulary(seed, with_top):
    logits, temp, top_p = _rows(seed)
    vals = torch.topk(logits, 64).values if with_top else None
    got = nucleus_floor(logits, logits.max(-1).values, temp, top_p, None, vals).double()
    want = _sorted_floor(logits, temp, top_p)
    assert torch.allclose(got, want * (1 - 2.0 ** -20), rtol=1e-5, atol=0)
    held = torch.softmax(logits / temp[:, None], -1).topk(64).values.sum(-1) > top_p
    assert held.any() and (~held & (top_p < 1)).any()


def _case(seed: int, b: int = 64, k: int = 3, v: int = 3000, c: int = 8, device: str = "cpu"):
    """Logits [b, k + 1, v], drafts, q, cand, temperature, min_p, top_p and the random numbers of one verify step."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, k + 1, v, generator=g) * torch.rand(b, 1, 1, generator=g) * 3
    logits[: b // 4, :, :12] += 6.0
    drafts = torch.randint(0, v, (b, k), generator=g)
    keep = torch.rand(b, k, generator=g) < 0.6
    drafts[keep] = logits[:, :k].argmax(-1)[keep]
    cand = torch.stack([torch.randperm(v, generator=g)[:c] for _ in range(b * k)]).view(b, k, c)
    cand[..., 0] = drafts
    q = torch.softmax(torch.randn(b, k, c, generator=g) * 2, -1)
    temp = torch.rand(b, generator=g) + 0.3
    min_p = torch.where(torch.rand(b, generator=g) < 0.5, torch.zeros(b), torch.rand(b, generator=g) * 0.02)
    top_p = torch.where(torch.rand(b, generator=g) < 0.2, torch.ones(b), torch.rand(b, generator=g) * 0.5 + 0.45)
    u_accept, u_residual = torch.rand(b, k, generator=g), torch.rand(b, k + 1, generator=g)
    out = (logits, drafts, q, cand, temp, min_p, top_p, u_accept, u_residual)
    return tuple(t.to(device) for t in out)


def _full(logits, drafts, temp, min_p, top_p):
    b, blk, v = logits.shape
    probe = torch.cat((drafts, drafts.new_full((b, 1), -1)), dim=1).view(-1)
    return FullVocab(temp.repeat_interleave(blk), min_p.repeat_interleave(blk), probe,
                     top_p=top_p.repeat_interleave(blk))


def run_device(logits, drafts, q, cand, temp, min_p, top_p, u_accept, u_residual):
    full = _full(logits, drafts, temp, min_p, top_p)
    local = logits.reshape(-1, logits.shape[-1]).float()
    full.measure(local, (0, local.shape[1]), local.max(-1).values, None, vals=torch.topk(local, 64).values)
    return full_vocab_accept(full, drafts, q, cand, u_accept, u_residual)


def _target(logits_row: torch.Tensor, temp: float, min_p: float, top_p: float) -> torch.Tensor:
    """The target distribution of _filter in float64: softmax at the temperature, min_p, then the nucleus."""
    p = torch.softmax(logits_row.double() / temp, -1)
    keep = p >= min_p * p.max(-1, keepdim=True).values
    sp, order = torch.sort(p, dim=-1, descending=True)
    drop = (torch.cumsum(sp, -1) - sp) > top_p
    keep &= ~torch.zeros_like(drop).scatter(-1, order, drop)
    p = torch.where(keep, p, torch.zeros_like(p))
    return p / p.sum(-1, keepdim=True)


def run_reference(logits, drafts, q, cand, temp, min_p, top_p, u_accept, u_residual):
    """Rejection sampling over the whole vocabulary in float64, one row at a time, with the same random numbers."""
    b, k = drafts.shape
    ns, news = [], []
    for i in range(b):
        p = _target(logits[i], float(temp[i]), float(min_p[i]), float(top_p[i]))
        n = 0
        while n < k:
            d = int(drafts[i, n])
            qd = float(q[i, n][cand[i, n] == d].sum())
            if not (qd > 0 and float(u_accept[i, n]) * qd <= float(p[n, d])):
                break
            n += 1
        w = p[n].clone()
        if n < k:
            qfull = torch.zeros_like(w).scatter_add_(0, cand[i, n], q[i, n].double())
            resid = (w - qfull).clamp(min=0)
            if resid.sum() > 0:
                w = resid
        cdf = torch.cumsum(w, 0)
        pick = int((cdf <= float(u_residual[i, n]) * float(cdf[-1])).sum().clamp(max=w.shape[0] - 1))
        ns.append(n)
        news.append(drafts[i, :n].tolist() + [pick])
    return ns, news


def _agree(got, want, rows: int) -> float:
    n, new = got
    same = sum(int(n[i]) == want[0][i] and new[i, : want[0][i] + 1].tolist() == want[1][i] for i in range(rows))
    return same / rows


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_acceptance_matches_the_float64_reference(seed):
    case = _case(seed)
    got = run_device(*case)
    want = run_reference(*case)
    assert [int(x) for x in got[0]] == want[0]
    assert _agree(got, want, case[0].shape[0]) >= 0.98


def _exact(logits, drafts, q, cand, temp, min_p, top_p):
    """P(accepted = j, new token = t) [k + 1, v] of one verify block with fixed drafts (float64)."""
    k, v = drafts.shape[0], logits.shape[-1]
    p = _target(logits, temp, min_p, top_p)
    out = torch.zeros(k + 1, v, dtype=torch.float64)
    reach = 1.0
    for j in range(k + 1):
        if j == k:
            out[j] = reach * p[j]
            break
        d = int(drafts[j])
        qd = float(q[j][cand[j] == d].sum())
        a = min(1.0, float(p[j, d]) / qd) if qd > 0 else 0.0
        resid = (p[j] - torch.zeros(v, dtype=torch.float64).scatter_add_(0, cand[j], q[j].double())).clamp(min=0)
        resid = resid / resid.sum() if resid.sum() > 0 else p[j]
        out[j] = reach * (1 - a) * resid
        reach *= a
    return out


def _frequencies(n, new, k, v):
    out = torch.zeros(k + 1, v, dtype=torch.float64)
    for j in range(k + 1):
        out[j] = torch.bincount(new[n == j, j], minlength=v).double()
    return out / n.shape[0]


def test_same_distribution_as_the_host_verify_path():
    """The accepted count and the new token of one verify block with fixed drafts: the device path and the host path
    (spec.accept), each on its own fixed seed, against the exact distribution of rejection sampling, with a nucleus
    of more than 64 tokens."""
    torch.manual_seed(5)
    k, v, trials = 2, 300, 20000
    logits = torch.randn(1, k + 1, v) * 0.8
    cand = torch.randperm(v)[:8].view(1, 1, 8).expand(1, k, 8).clone()
    q = torch.softmax(torch.randn(1, k, 8) * 2, -1)
    drafts = cand[:, :, 0]
    params = SamplingParams(temperature=0.8, top_p=0.9)
    want = _exact(logits[0], drafts[0], q[0], cand[0], 0.8, 0.0, 0.9)
    g = torch.Generator().manual_seed(7)
    dev = run_device(logits.expand(trials, -1, -1).contiguous(), drafts.expand(trials, -1).contiguous(),
                     q.expand(trials, -1, -1).contiguous(), cand.expand(trials, -1, -1).contiguous(),
                     torch.full((trials,), 0.8), torch.zeros(trials), torch.full((trials,), 0.9),
                     torch.rand(trials, k, generator=g), torch.rand(trials, k + 1, generator=g))
    gen = torch.Generator().manual_seed(8)
    host = [accept(logits[0], drafts[0].tolist(), q[0], cand[0], RowState(params, [1], [], gen), ())
            for _ in range(trials)]
    host_n = torch.tensor([h[0] for h in host])
    host_new = torch.tensor([h[1] + [0] * (k + 1 - len(h[1])) for h in host])
    bound = 5 * (want * (1 - want) / trials).sqrt() + 2.0 / trials
    for got in (_frequencies(dev[0], dev[1], k, v), _frequencies(host_n, host_new, k, v)):
        assert ((got - want).abs() <= bound).all()
    assert (_target(logits[0, 0], 0.8, 0.0, 0.9) > 0).sum() > 64


def _rank(rank, size, port, queue):
    from seventy.engine import distributed
    from seventy.parallel import Parallel
    from seventy.split import balanced

    torch.set_num_threads(2)
    distributed.init(rank, size, port, "gloo")
    try:
        logits, drafts, q, cand, temp, min_p, top_p, u_accept, u_residual = _case(4, v=3001)
        lo, hi = balanced(logits.shape[-1], size, rank, 1)
        full = _full(logits, drafts, temp, min_p, top_p)
        local = logits.reshape(-1, logits.shape[-1])
        full.measure(local[:, lo:hi].contiguous(), (lo, hi), local.max(-1).values, Parallel(rank, size),
                     vals=torch.topk(local, 64).values)
        n, new = full_vocab_accept(full, drafts, q, cand, u_accept, u_residual)
        if rank == 0:
            queue.put((n.numpy(), new.numpy(), full.min_p.numpy()))
    finally:
        distributed.shutdown()


@pytest.mark.parametrize("size", [2, 3])
def test_shards_give_the_single_rank_result(size):
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=_rank, args=(r, size, port, queue)) for r in range(size)]
    for p in procs:
        p.start()
    n, new, floor = from_ranks(queue, procs, 300)
    for p in procs:
        p.join(timeout=60)
    case = _case(4, v=3001)
    single = run_device(*case)
    full = _full(case[0], case[1], case[4], case[5], case[6])
    local = case[0].reshape(-1, case[0].shape[-1])
    full.measure(local, (0, local.shape[1]), local.max(-1).values, None, vals=torch.topk(local, 64).values)
    assert torch.allclose(torch.from_numpy(floor), full.min_p, rtol=1e-5, atol=0)
    assert (torch.from_numpy(n) == single[0]).all()
    assert (torch.from_numpy(new) == single[1]).all(-1).float().mean() >= 0.98


@pytest.mark.gpu
def test_gpu_radix_kernel_and_graph_match_the_cpu():
    logits, temp, top_p = _rows(3, rows=40, v=70001)
    top = logits.max(-1).values
    gpu = nucleus_floor(logits.cuda(), top.cuda(), temp.cuda(), top_p.cuda(), None, None).cpu()
    _assert_nucleus_floors(gpu, logits, temp, top_p)
    case = _case(6, b=32, v=40000)
    want = run_device(*case)
    gpu_case = tuple(t.cuda() for t in case)
    eager = run_device(*gpu_case)
    assert torch.equal(eager[0].cpu(), want[0])
    assert (eager[1].cpu() == want[1]).all(-1).float().mean() >= 0.98
    static = tuple(t.clone() for t in gpu_case)
    run_device(*static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run_device(*static)
    for s, t in zip(static, gpu_case):
        s.copy_(t)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out[0].cpu(), eager[0].cpu()) and torch.equal(out[1].cpu(), eager[1].cpu())


@pytest.mark.gpu
def test_gpu_radix_pass_kernel_matches_the_reference():
    from seventy.engine.spec import _radix_hist, ordered_keys
    from seventy.ops import kernels

    logits, temp, top_p = _rows(4, rows=12, v=30001)
    logits[2, 7] = float("-inf")
    top, inv = logits.max(-1).values, 1.0 / temp
    active = top_p < 1
    prefix = torch.zeros(12, dtype=torch.int64)
    for shift in (24, 16):
        want = _radix_hist(logits, top, inv, prefix, shift, active)
        got = kernels.vocab_radix_hist(logits.cuda(), top.cuda(), inv.cuda(), prefix.cuda(), shift, active.cuda())
        assert torch.allclose(got.cpu(), want, rtol=1e-4, atol=1e-6)
        prefix = (ordered_keys(logits.max(-1).values) >> shift)


class _TwoRanksOneShard:
    """A Parallel of size 2 whose second rank holds no logits (its parts are zeros): the multi-rank steps of
    nucleus_floor on one GPU."""

    size, rank = 2, 0

    def all_gather(self, t: torch.Tensor) -> list[torch.Tensor]:
        return [t, torch.zeros_like(t)]


@pytest.mark.gpu
@pytest.mark.parametrize("with_top", [True, False])
def test_gpu_multi_rank_steps_match_the_cpu(with_top):
    logits, temp, top_p = _rows(5, rows=24, v=20001)
    top = logits.max(-1).values
    vals = torch.topk(logits, 64).values if with_top else None
    got = nucleus_floor(logits.cuda(), top.cuda(), temp.cuda(), top_p.cuda(), _TwoRanksOneShard(),
                        vals.cuda() if vals is not None else None)
    _assert_nucleus_floors(got.cpu(), logits, temp, top_p)
