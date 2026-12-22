import pytest
import torch

from seventy.engine.sampling import RowState, SamplingParams
from seventy.engine.spec import KMAX, accept, device_accept


def test_greedy_device_accept_matches_host():
    torch.manual_seed(0)
    b, k, v = 5, 7, 300
    logits = torch.randn(b, k + 1, v)
    pred = logits.argmax(-1)
    drafts = pred[:, :k].clone()
    drafts[1, 3] = (drafts[1, 3] + 1) % v
    drafts[2, 0] = (drafts[2, 0] + 1) % v
    q = torch.zeros(b, k, 16)
    q[..., 0] = 1
    cand = drafts[..., None].expand(b, k, 16).clone()
    z = torch.zeros(b)
    n, new = device_accept(logits, drafts, q, cand, z, torch.ones(b, dtype=torch.long), torch.ones(b), z,
                           torch.rand(b, k), torch.rand(b, k + 1))
    for i in range(b):
        row = RowState(SamplingParams(temperature=0), [1], [], None)
        hn, hnew = accept(logits[i], drafts[i].tolist(), None, None, row, ())
        assert int(n[i]) == hn and new[i, : hn + 1].tolist() == hnew


def test_sampled_device_accept_preserves_target_distribution():
    torch.manual_seed(1)
    v, k, trials = 12, 1, 40000
    logits = torch.randn(1, k + 1, v).expand(trials, -1, -1).contiguous()
    cand = torch.arange(16).remainder(v)[None, None].expand(trials, k, 16).clone()
    qraw = torch.softmax(torch.randn(16), 0)
    q = qraw[None, None].expand(trials, k, 16).clone()
    drafts = cand[:, 0].gather(1, torch.multinomial(qraw, trials, replacement=True)[:, None])
    t = torch.ones(trials)
    n, new = device_accept(logits, drafts, q, cand, t, torch.full((trials,), 5), torch.full((trials,), 0.9),
                           torch.zeros(trials), torch.rand(trials, k), torch.rand(trials, k + 1))
    first = new[:, 0]
    counts = torch.bincount(first, minlength=v).float() / trials
    vals, idx = torch.topk(logits[0, 0], 5)
    p = torch.softmax(vals, 0)
    keep = (torch.cumsum(p, 0) - p) < 0.9
    p = p * keep
    p = p / p.sum()
    want = torch.zeros(v).scatter(0, idx, p)
    assert (counts - want).abs().max() < 0.01, (counts, want)


def test_cut_at_stops_matches_host():
    from seventy.engine.spec import cut_at_stops, cut_host

    g = torch.Generator().manual_seed(5)
    for _ in range(200):
        b, k1 = 4, 8
        new = torch.randint(0, 6, (b, k1), generator=g)
        n = torch.randint(0, k1, (b,), generator=g)
        stop = torch.full((b, 3), -1, dtype=torch.long)
        stop[:, 0] = 5
        stop[1, 1] = 4
        limit = torch.randint(1, k1 + 2, (b,), generator=g)
        got = cut_at_stops(n, new, stop, limit)
        for i in range(b):
            want = cut_host(int(n[i]), new[i].tolist(), {t for t in stop[i].tolist() if t >= 0}, int(limit[i]))
            assert int(got[i]) == want
            assert int(got[i]) <= int(n[i]) and int(got[i]) + 1 <= max(1, int(limit[i]))


def test_merge_top_of_shards_matches_full_logits():
    from seventy.engine.spec import merge_top, top_of

    g = torch.Generator().manual_seed(9)
    logits = torch.randn(6, 9, 400, generator=g)
    logits[0, 0, 7] = logits[0, 0, 301] = 50.0
    shards = logits.split(100, dim=-1)
    vals, ids = [], []
    for s, part in enumerate(shards):
        v, i = torch.topk(part, 16, dim=-1)
        vals.append(v)
        ids.append(i + 100 * s)
    pred, v, i = merge_top(vals, ids, 16)
    want_pred, want_v, want_i = top_of(logits, 16)
    assert torch.equal(pred, want_pred) and pred[0, 0] == 7
    assert torch.equal(v, want_v)
    assert torch.equal(torch.gather(logits, -1, i), want_v)


def test_logprobs_of_in_row_blocks_matches_one_block():
    import torch

    from seventy.engine.sampling import logprobs_of

    torch.manual_seed(0)
    logits = torch.randn(300, 1000) * 3
    tokens = torch.randint(0, 1000, (300,))
    a = logprobs_of(logits, tokens, 3, rows=128)
    b = logprobs_of(logits, tokens, 3, rows=1000)
    assert len(a) == 300
    key = lambda rows: [(x.token, x.rank, [t for t, _ in x.top]) for x in rows]
    assert key(a) == key(b)
    assert max(abs(x.logprob - y.logprob) for x, y in zip(a, b)) < 1e-5


def _random_batch(g, b, k, v, c, sampled):
    logits = torch.randn(b, k + 1, v, generator=g) * 2
    vals, idx = torch.topk(logits, KMAX, dim=-1)
    pred = logits.argmax(-1)
    drafts = pred[:, :k].clone()
    flip = torch.rand(b, k, generator=g) < 0.25
    drafts[flip] = idx[:, :k, 1][flip]
    cand = torch.stack([torch.randperm(v, generator=g)[:c] for _ in range(b * k)]).view(b, k, c)
    cand[..., 0] = drafts
    q = torch.softmax(torch.randn(b, k, c, generator=g), -1)
    temp = (torch.rand(b, generator=g) + 0.2) if sampled else torch.zeros(b)
    if sampled:
        temp[::3] = 0.0
    top_k = torch.randint(1, KMAX + 1, (b,), generator=g)
    top_p = torch.rand(b, generator=g) * 0.5 + 0.5
    min_p = torch.rand(b, generator=g) * 0.1
    stop = torch.full((b, 8), -1, dtype=torch.long)
    stop[:, 0] = drafts[:, 2]
    stop[::2, 0] = -1
    limit = torch.randint(1, k + 3, (b,), generator=g)
    return (pred, vals, idx, drafts, q, cand, temp, top_k, top_p, min_p, torch.rand(b, k, generator=g),
            torch.rand(b, k + 1, generator=g), stop, limit)


@pytest.mark.gpu
@pytest.mark.parametrize("sampled", [False, True])
def test_spec_accept_kernel_matches_torch(sampled):
    from seventy.engine.spec import cut_at_stops, device_accept_top
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(11 + sampled)
    args = _random_batch(g, 300, 7, 500, 16, sampled)
    n0, new0 = device_accept_top(*args[:12])
    n0 = cut_at_stops(n0, new0, args[12], args[13])
    n1, new1 = kernels.spec_accept(*(a.cuda() for a in args))
    assert torch.equal(n1.cpu(), n0)
    assert torch.equal(new1.cpu(), new0)


@pytest.mark.gpu
def test_spec_accept_kernel_preserves_target_distribution():
    from seventy.ops import kernels

    torch.manual_seed(1)
    v, k, trials = 300, 1, 40000
    logits = (torch.randn(1, k + 1, v) * 2).expand(trials, -1, -1).contiguous()
    vals, idx = torch.topk(logits, KMAX, dim=-1)
    cand = torch.arange(16)[None, None].expand(trials, k, 16).clone()
    qraw = torch.softmax(torch.randn(16), 0)
    q = qraw[None, None].expand(trials, k, 16).clone()
    drafts = cand[:, 0].gather(1, torch.multinomial(qraw, trials, replacement=True)[:, None])
    t = torch.ones(trials)
    stop = torch.full((trials, 8), -1, dtype=torch.long)
    n, new = kernels.spec_accept(*(a.cuda() for a in (
        logits.argmax(-1), vals, idx, drafts, q, cand, t, torch.full((trials,), 5), torch.full((trials,), 0.9),
        torch.zeros(trials), torch.rand(trials, k), torch.rand(trials, k + 1), stop, torch.full((trials,), 8))))
    first = new[:, 0].cpu()
    counts = torch.bincount(first, minlength=v).float() / trials
    tv, ti = torch.topk(logits[0, 0], 5)
    p = torch.softmax(tv, 0)
    keep = (torch.cumsum(p, 0) - p) < 0.9
    p = p * keep
    p = p / p.sum()
    want = torch.zeros(v).scatter(0, ti, p)
    assert (counts - want).abs().max() < 0.01, (counts, want)


@pytest.mark.gpu
@pytest.mark.parametrize("sampled", [False, True])
def test_spec_accept_kernel_takes_steps_without_drafts(sampled):
    """A plain step of the speculative graphs (no drafts, k = 0): the kernel samples each row's token as the torch
    path does, and accepts nothing."""
    from seventy.engine.spec import cut_at_stops, device_accept_top
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(5 + sampled)
    b, v, c = 64, 500, 16
    logits = torch.randn(b, 1, v, generator=g) * 2
    vals, idx = torch.topk(logits, KMAX, dim=-1)
    temp = (torch.rand(b, generator=g) + 0.2) if sampled else torch.zeros(b)
    args = (logits.argmax(-1), vals, idx, torch.zeros(b, 0, dtype=torch.long), torch.zeros(b, 0, c),
            torch.zeros(b, 0, c, dtype=torch.long), temp, torch.randint(1, KMAX + 1, (b,), generator=g),
            torch.rand(b, generator=g) * 0.5 + 0.5, torch.rand(b, generator=g) * 0.1, torch.zeros(b, 0),
            torch.rand(b, 1, generator=g), torch.full((b, 8), -1, dtype=torch.long), torch.full((b,), 4))
    n0, new0 = device_accept_top(*args[:12])
    n0 = cut_at_stops(n0, new0, args[12], args[13])
    n1, new1 = kernels.spec_accept(*(a.cuda() for a in args))
    assert torch.equal(n1.cpu(), n0) and not n0.any()
    assert torch.equal(new1.cpu(), new0)


def _kept_at_top(n, new, idx, temp, top_k):
    """Whether each sampled row's new token (at its accepted count n) is one of its top_k candidates."""
    out = []
    for i in range(n.shape[0]):
        if temp[i] > 0:
            m = int(n[i])
            out.append(int(new[i, m]) in idx[i, m, : int(top_k[i])].tolist())
    return out


def test_device_accept_at_the_top_picks_a_kept_token():
    """u_residual = 1 (the bound of the uniform numbers), where the FP32 cumulative sum of the weights can end below
    it: the new token is the last candidate with weight, never a candidate after it (outside top_k, or masked)."""
    from seventy.engine.spec import device_accept_top

    g = torch.Generator().manual_seed(21)
    args = list(_random_batch(g, 300, 7, 500, 16, True))
    args[6][:] = 0.9
    args[7].clamp_(max=40)
    args[8][:] = 1.0
    args[9][:] = 0.0
    args[11] = torch.ones_like(args[11])
    n, new = device_accept_top(*args[:12])
    assert all(_kept_at_top(n, new, args[2], args[6], args[7]))


@pytest.mark.gpu
def test_spec_accept_kernel_at_the_top_picks_a_kept_token():
    """The kernel with u_residual = 1: as test_device_accept_at_the_top_picks_a_kept_token."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(22)
    args = list(_random_batch(g, 300, 7, 500, 16, True))
    args[6][:] = 0.9
    args[7].clamp_(max=40)
    args[8][:] = 1.0
    args[9][:] = 0.0
    args[11] = torch.ones_like(args[11])
    args[12][:] = -1
    args[13][:] = 8
    n, new = kernels.spec_accept(*(a.cuda() for a in args))
    assert all(_kept_at_top(n.cpu(), new.cpu(), args[2], args[6], args[7]))
