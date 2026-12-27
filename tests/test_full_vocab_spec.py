"""Speculative acceptance over the whole vocabulary (seventy.engine.spec.FullVocab, full_vocab_accept): rows of top_k
0 and top_p 1 (plain temperature sampling, min_p sampling) keep the target's distribution however many tokens the
filter keeps. Checked against a float64 reference that uses the same random numbers, against the host verify path
(spec.accept) by the distribution of its tokens on fixed seeds, on tensor-parallel shards (gloo, 2 and 3 ranks, the
vocabulary split unevenly), and on a GPU (the chunk-sum kernel, the eager path and a CUDA graph)."""

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

from seventy.engine.sampling import RowState, SamplingParams
from seventy.engine.spec import FULL_CHUNK, FullVocab, accept, full_vocab_accept
from seventy.ops import reference


def _case(seed: int, b: int = 64, k: int = 3, v: int = 3000, c: int = 8, device: str = "cpu"):
    """Logits [b, k + 1, v], drafts, q, cand, temperature, min_p and the random numbers of one verify step."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, k + 1, v, generator=g) * torch.rand(b, 1, 1, generator=g) * 3
    logits[: b // 4, :, :12] += 6.0
    drafts = torch.randint(0, v, (b, k), generator=g)
    keep = torch.rand(b, k, generator=g) < 0.6
    drafts[keep] = logits[:, :k].argmax(-1)[keep]
    cand = torch.stack([torch.randperm(v, generator=g)[:c] for _ in range(b * k)]).view(b, k, c)
    cand[..., 0] = drafts
    cand[b // 2 :, :, 1] = logits[b // 2 :, :k].argmax(-1)
    q = torch.softmax(torch.randn(b, k, c, generator=g) * 2, -1)
    temp = torch.rand(b, generator=g) + 0.3
    min_p = torch.where(torch.rand(b, generator=g) < 0.3, torch.zeros(b), torch.rand(b, generator=g) * 0.05)
    u_accept, u_residual = torch.rand(b, k, generator=g), torch.rand(b, k + 1, generator=g)
    out = (logits, drafts, q, cand, temp, min_p, u_accept, u_residual)
    return tuple(t.to(device) for t in out)


def _full(logits, drafts, temp, min_p):
    b, blk, v = logits.shape
    probe = torch.cat((drafts, drafts.new_full((b, 1), -1)), dim=1).view(-1)
    return FullVocab(temp.repeat_interleave(blk), min_p.repeat_interleave(blk), probe)


def run_device(logits, drafts, q, cand, temp, min_p, u_accept, u_residual):
    full = _full(logits, drafts, temp, min_p)
    local = logits.reshape(-1, logits.shape[-1]).float()
    full.measure(local, (0, local.shape[1]), local.max(-1).values, None)
    return full_vocab_accept(full, drafts, q, cand, u_accept, u_residual)


def run_reference(logits, drafts, q, cand, temp, min_p, u_accept, u_residual):
    """Rejection sampling over the whole vocabulary in float64, one row at a time, with the same random numbers."""
    b, k = drafts.shape
    ns, news = [], []
    for i in range(b):
        x = logits[i].double() / float(temp[i])
        p = torch.softmax(x, -1)
        p = torch.where(p >= float(min_p[i]) * p.max(-1, keepdim=True).values, p, torch.zeros_like(p))
        p = p / p.sum(-1, keepdim=True)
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
def test_matches_the_float64_reference(seed):
    case = _case(seed)
    got = run_device(*case)
    want = run_reference(*case)
    assert [int(x) for x in got[0]] == want[0]
    assert _agree(got, want, case[0].shape[0]) == 1.0


def test_kept_tokens_beyond_the_top_64_are_sampled():
    torch.manual_seed(3)
    b, k, v = 4000, 1, 2048
    logits = (torch.randn(1, k + 1, v) * 0.5).expand(b, -1, -1).contiguous()
    drafts = torch.zeros(b, k, dtype=torch.long)
    q = torch.zeros(b, k, 4)
    q[..., 0] = 1.0
    cand = torch.zeros(b, k, 4, dtype=torch.long)
    temp, min_p = torch.ones(b), torch.full((b,), 0.005)
    n, new = run_device(logits, drafts, q, cand, temp, min_p, torch.rand(b, k), torch.rand(b, k + 1))
    kept = (torch.softmax(logits[0, 0], -1) >= 0.005 * torch.softmax(logits[0, 0], -1).max()).sum()
    assert kept > 1000
    rejected = n == 0
    assert len(set(new[rejected, 0].tolist())) > 500


def _host(logits_row, drafts_row, q_row, cand_row, params, gen):
    row = RowState(params, [1], [], gen)
    return accept(logits_row, drafts_row.tolist(), q_row, cand_row, row, ())


def _exact(logits, drafts, q, cand, temp, min_p):
    """P(accepted = j, new token = t) [k + 1, v] of one verify block with fixed drafts (float64)."""
    k, v = drafts.shape[0], logits.shape[-1]
    p = torch.softmax(logits.double() / temp, -1)
    p = torch.where(p >= min_p * p.max(-1, keepdim=True).values, p, torch.zeros_like(p))
    p = p / p.sum(-1, keepdim=True)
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
    (spec.accept), each on its own fixed seed, against the exact distribution of rejection sampling."""
    torch.manual_seed(5)
    k, v, trials = 2, 300, 20000
    logits = torch.randn(1, k + 1, v) * 1.2
    cand = torch.randperm(v)[:8].view(1, 1, 8).expand(1, k, 8).clone()
    q = torch.softmax(torch.randn(1, k, 8) * 2, -1)
    drafts = cand[:, :, 0]
    params = SamplingParams(temperature=0.8, min_p=0.02)
    want = _exact(logits[0], drafts[0], q[0], cand[0], 0.8, 0.02)
    g = torch.Generator().manual_seed(7)
    dev = run_device(logits.expand(trials, -1, -1).contiguous(), drafts.expand(trials, -1).contiguous(),
                     q.expand(trials, -1, -1).contiguous(), cand.expand(trials, -1, -1).contiguous(),
                     torch.full((trials,), 0.8), torch.full((trials,), 0.02), torch.rand(trials, k, generator=g),
                     torch.rand(trials, k + 1, generator=g))
    gen = torch.Generator().manual_seed(8)
    host = [_host(logits[0], drafts[0], q[0], cand[0], params, gen) for _ in range(trials)]
    host_n = torch.tensor([h[0] for h in host])
    host_new = torch.tensor([h[1] + [0] * (k + 1 - len(h[1])) for h in host])
    bound = 5 * (want * (1 - want) / trials).sqrt() + 2.0 / trials
    for got in (_frequencies(dev[0], dev[1], k, v), _frequencies(host_n, host_new, k, v)):
        assert ((got - want).abs() <= bound).all()
    assert (want > 0).sum() > 64


def _rank(rank, size, port, queue):
    from seventy.engine import distributed
    from seventy.parallel import Parallel
    from seventy.split import balanced

    torch.set_num_threads(2)
    distributed.init(rank, size, port, "gloo")
    try:
        logits, drafts, q, cand, temp, min_p, u_accept, u_residual = _case(4, v=3001)
        lo, hi = balanced(logits.shape[-1], size, rank, 1)
        full = _full(logits, drafts, temp, min_p)
        local = logits.reshape(-1, logits.shape[-1])
        full.measure(local[:, lo:hi].contiguous(), (lo, hi), local.max(-1).values, Parallel(rank, size))
        n, new = full_vocab_accept(full, drafts, q, cand, u_accept, u_residual)
        if rank == 0:
            queue.put((n.numpy(), new.numpy()))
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
    n, new = from_ranks(queue, procs, 300)
    for p in procs:
        p.join(timeout=60)
    single = run_device(*_case(4, v=3001))
    assert (torch.from_numpy(n) == single[0]).all()
    assert (torch.from_numpy(new) == single[1]).all()


def test_chunk_sums_reference_matches_a_direct_sum():
    x = torch.randn(3, 2500) * 3
    top, temp, min_p = x.max(-1).values, torch.tensor([1.0, 0.5, 0.0]), torch.tensor([0.0, 0.01, 0.0])
    sums = reference.vocab_chunk_sums(x, top, temp, min_p, FULL_CHUNK)
    assert sums.shape == (3, 3) and (sums[2] == 0).all()
    e = torch.exp((x[1] - top[1]) / 0.5)
    assert torch.allclose(sums[1].sum(), e[e >= 0.01].sum())


@pytest.mark.gpu
def test_chunk_sum_kernel_matches_the_reference():
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(2)
    x = torch.randn(37, 70001, generator=g) * 4
    x[3, 5] = float("-inf")
    top = x.max(-1).values
    temp = torch.rand(37, generator=g) + 0.2
    temp[::5] = 0.0
    min_p = torch.rand(37, generator=g) * 0.02
    want = reference.vocab_chunk_sums(x, top, temp, min_p, FULL_CHUNK)
    got = kernels.vocab_chunk_sums(x.cuda(), top.cuda(), temp.cuda(), min_p.cuda(), FULL_CHUNK).cpu()
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
def test_gpu_eager_and_graph_match_the_cpu():
    case = _case(6, b=32, v=40000)
    cpu = run_device(*case)
    gpu_case = tuple(t.cuda() for t in case)
    eager = run_device(*gpu_case)
    assert torch.equal(eager[0].cpu(), cpu[0])
    assert (eager[1].cpu() == cpu[1]).all()
    static = tuple(t.clone() for t in gpu_case)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run_device(*static)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run_device(*static)
    other = tuple(t.cuda() for t in _case(9, b=32, v=40000))
    for dst, src in zip(static, other, strict=True):
        dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    want = run_device(*other)
    assert torch.equal(out[0], want[0]) and torch.equal(out[1], want[1])


def _step_inputs(case, stops: bool = True):
    logits, drafts, q, cand, temp, min_p, u_accept, u_residual = case
    b, k1, _ = logits.shape
    g = torch.Generator().manual_seed(17)
    stop = torch.full((b, 8), -1, dtype=torch.long)
    if stops:
        stop[::3, 0] = drafts[::3, 1].cpu()
    limit = torch.randint(1, k1 + 2, (b,), generator=g)
    wide = torch.where(torch.arange(b) % 4 == 3, torch.zeros(b), temp.cpu())
    n0 = torch.randint(0, k1, (b,), generator=g)
    new0 = torch.randint(0, 50, (b, k1), generator=g)
    dev = logits.device
    return stop.to(dev), limit.to(dev), wide.to(dev), n0.to(dev), new0.to(dev)


def _sharded_step(case, size: int, kernels_on: bool, monkeypatch):
    """full_vocab_step of a case on `size` vocabulary shards in one process: each rank's shard measured and stepped
    in turn, the collectives replaced by the stacked results of all shards (what the all-gathers deliver)."""
    from seventy.engine import spec
    from seventy.split import balanced

    monkeypatch.setattr(spec, "FULL_KERNELS", kernels_on)
    logits, drafts, q, cand, temp, min_p, u_accept, u_residual = case
    stop, limit, wide, n0, new0 = _step_inputs(case)
    local = logits.reshape(-1, logits.shape[-1]).float()
    top = local.max(-1).values
    fulls = []
    for rank in range(size):
        lo, hi = balanced(local.shape[1], size, rank, 1)
        fv = _full(logits, drafts, wide, min_p)
        fv.measure(local[:, lo:hi].contiguous(), (lo, hi), top, None)
        fulls.append(fv)
    stats = torch.stack([fv.stats for fv in fulls]).sum(0)
    for fv in fulls:
        fv.stats, fv.total, fv.probe_e = stats, stats[:, 0], stats[:, 1]
    if not kernels_on:
        fv = _full(logits, drafts, wide, min_p)
        fv.measure(local, (0, local.shape[1]), top, None)
        return spec.full_vocab_step(fv, drafts, q, cand, u_accept, u_residual, stop, limit, wide, n0.clone(),
                                    new0.clone())
    from seventy.ops import kernels

    totals, accepted = [], []
    for fv in fulls:
        out = kernels.full_vocab_accept(fv.stats, fv.sums, fv.local, fv.span[0], drafts, q, cand, u_accept, fv.top,
                                        fv.temp, fv.min_p)
        accepted.append(out)
        totals.append(out[1])
    every = torch.stack(totals)
    picks, owners = [], []
    for rank, (fv, (n_full, _, corr, corr_col)) in enumerate(zip(fulls, accepted, strict=True)):
        pick, owner = kernels.full_vocab_pick(every, rank, n_full, corr, corr_col, fv.sums, fv.local, fv.span[0],
                                              u_residual, fv.top, fv.temp, fv.min_p)
        picks.append(pick)
        owners.append(owner)
    assert all(torch.equal(o, owners[0]) for o in owners)
    n, new = n0.clone(), new0.clone()
    kernels.full_vocab_finish(n, new, torch.stack(picks), owners[0], accepted[0][0], drafts, stop, limit, wide)
    return n, new


ROUNDING = 2.0**-14
"""The relative margin within which the FP32 sums of the device steps (over up to 70,000 weights, in other orders and
shards than the float64 reference) can flip a decision: about 1,000 times the FP32 unit roundoff. A row may differ
from the float64 reference only when one of its decisions (an acceptance test u_accept * q(draft) <= p(draft), or the
CDF point of its new token) lies within this margin of its boundary."""


def _float64_rows(case, stop, limit, wide):
    """Per row with wide > 0, in float64 with the random numbers of the case: (accepted drafts after the cut, the new
    tokens up to them, the smallest relative margin of the row's decisions: each acceptance test that ran, and the
    distance of the CDF point from the edges of the picked token's interval); None for the other rows."""
    from seventy.engine.spec import cut_host

    logits, drafts, q, cand, temp, min_p, u_accept, u_residual = (t.cpu() for t in case)
    b, k = drafts.shape
    out = []
    for i in range(b):
        if not wide[i] > 0:
            out.append(None)
            continue
        x = logits[i].double()
        e = torch.exp((x - x.max(-1, keepdim=True).values) / float(temp[i]))
        e = torch.where(e >= float(min_p[i]), e, torch.zeros_like(e))
        total = e.sum(-1)
        margins, n = [], 0
        while n < k:
            d = int(drafts[i, n])
            qd = float(q[i, n][cand[i, n] == d].double().sum())
            pd = float(e[n, d] / total[n])
            if qd > 0:
                lhs = float(u_accept[i, n]) * qd
                margins.append(abs(lhs - pd) / max(lhs, pd))
            if not (qd > 0 and float(u_accept[i, n]) * qd <= pd):
                break
            n += 1
        w = e[n].clone()
        if n < k:
            q_tok = torch.zeros_like(w).scatter_add_(0, cand[i, n], q[i, n].double())
            res = (w - torch.minimum(w, q_tok * total[n])).clamp(min=0)
            if res.sum() > 0:
                w = res
        cum = torch.cumsum(w, 0)
        point = float(u_residual[i, n]) * float(cum[-1])
        last = int(torch.nonzero(w > 0).max())
        pick = min(int((cum <= point).sum()), last)
        low = float(cum[pick - 1]) if pick > 0 else 0.0
        margins.append(min(abs(point - low), abs(float(cum[pick]) - point)) / float(cum[-1]))
        new = drafts[i, :n].tolist() + [pick]
        stops = {int(t) for t in stop[i].tolist() if t >= 0}
        n_cut = cut_host(n, new, stops, int(limit[i]))
        out.append((n_cut, new[: n_cut + 1], min(margins)))
    return out


def _check_rows(got, ref, n0, new0, wide):
    """Every row equals the float64 reference unless one of its decisions lies within ROUNDING of its boundary; rows
    that do not take the whole vocabulary keep their values. Returns the rows that differ."""
    n, new = got[0].cpu(), got[1].cpu()
    differ = []
    for i, r in enumerate(ref):
        if r is None:
            assert int(n[i]) == int(n0[i]) and new[i].tolist() == new0[i].tolist(), i
            continue
        if (int(n[i]), new[i, : int(n[i]) + 1].tolist()) != (r[0], r[1]):
            assert r[2] <= ROUNDING, (i, int(n[i]), new[i].tolist(), r)
            differ.append(i)
    return differ


@pytest.mark.gpu
@pytest.mark.parametrize("size", [1, 3])
def test_kernel_steps_match_the_pytorch_steps(size, monkeypatch):
    """The kernels (one shard or three) and the PyTorch steps give each row the float64 reference's accepted count
    and tokens, except rows with a decision within FP32 rounding of its boundary (ROUNDING)."""
    case = tuple(t.cuda() for t in _case(12, b=192, v=70000, c=16))
    stop, limit, wide, n0, new0 = _step_inputs(case)
    ref = _float64_rows(case, stop.cpu(), limit.cpu(), wide.cpu())
    torch_rows = _check_rows(_sharded_step(case, 1, False, monkeypatch), ref, n0.cpu(), new0.cpu(), wide.cpu())
    kernel_rows = _check_rows(_sharded_step(case, size, True, monkeypatch), ref, n0.cpu(), new0.cpu(), wide.cpu())
    assert sum(r is not None for r in ref) > 100
    assert len(torch_rows) <= 2 and len(kernel_rows) <= 2, (torch_rows, kernel_rows)


def test_float64_rows_follow_the_rejection_rule():
    """_float64_rows on a small case: its rows agree with run_reference (the same rule without the cut)."""
    case = _case(3, b=32, v=500)
    stop, limit, wide, _, _ = _step_inputs(case, stops=False)
    limit = torch.full_like(limit, 10)
    ref = _float64_rows(case, stop, limit, wide)
    ns, news = run_reference(*case)
    for i, r in enumerate(ref):
        if r is not None:
            assert (r[0], r[1]) == (ns[i], news[i]) and r[2] > 0


@pytest.mark.gpu
def test_a_rank_without_weight_never_owns_the_token(monkeypatch):
    """Two vocabulary shards, the second without weight (every logit -inf, as a grammar mask leaves it), and
    u_residual = 1 (the bound of the uniform numbers): the CDF point is the whole sum, and the token comes from the
    first shard, the last one with weight."""
    logits, drafts, q, cand, temp, min_p, u_accept, u_residual = _case(13, b=32, v=70000, c=16)
    logits[:, :, 35000:] = float("-inf")
    case = tuple(t.cuda() for t in (logits, drafts, q, cand, temp, min_p, u_accept, torch.ones_like(u_residual)))
    n, new = _sharded_step(case, 2, True, monkeypatch)
    wide = (_step_inputs(case)[2] > 0).cpu()
    n, new = n.cpu(), new.cpu()
    for i in torch.nonzero(wide)[:, 0].tolist():
        kept = new[i, : int(n[i]) + 1]
        assert bool((kept < 35000).all()), (i, kept)
