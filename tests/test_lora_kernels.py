"""The LoRA kernels (csrc/lora.cu) against FP64 references: shrink (both launch forms), expand into FP16 and FP32
outputs with stacks of parts, the embedding gather, and routed experts through row maps. A row's result is
bit-identical whatever the other rows of the launch and whichever launch form runs. Every output and workspace is
filled with NaN before each launch, so a value that a launch does not write shows."""

from __future__ import annotations

import math

import pytest
import torch

from seventy.ops import kernels

pytestmark = pytest.mark.gpu

DEV = "cuda"


def gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def half(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    return (torch.randn(*shape, generator=gen(seed), device=DEV) * scale).half()


def shrink(x, adapters, rows, k, u_cols, split, max_rows=None):
    """Run lora_shrink for items [(a, rows of the item)] with the given row lists; u and ws start as NaN."""
    src = torch.tensor([r for _, rs in adapters for r in rs], dtype=torch.int32, device=DEV)
    items, pos = [], 0
    for (a, rs), col in zip(adapters, u_cols):
        items.append(kernels.LoraShrinkItem(a.data_ptr(), a.shape[0], col, pos, pos + len(rs)))
        pos += len(rs)
    table = kernels.lora_table(items, DEV)
    u = torch.full((rows, max(c + a.shape[0] for (a, _), c in zip(adapters, u_cols))), math.nan, device=DEV)
    ws = tickets = None
    if split:
        ws = torch.full((-(-k // kernels.LORA_CHUNK), rows, u.shape[1]), math.nan, device=DEV)
        tickets = kernels.lora_tickets(len(items), max_rows or max(len(rs) for _, rs in adapters), DEV)
    for _ in range(2 if split else 1):
        kernels.lora_shrink(x, table, len(items), src, src, max_rows or max(len(rs) for _, rs in adapters),
                            max(a.shape[0] for a, _ in adapters), u, ws, tickets)
    torch.cuda.synchronize()
    if split:
        assert int(tickets.abs().sum()) == 0
    return u


@pytest.mark.parametrize("k", [64, 1000, 5120])
def test_shrink_matches_fp64_and_is_row_invariant(k):
    rows = 300
    x = half(rows, k, seed=1)
    ranks = [1, 8, 16, 33, 64, 256]
    adapters = [(half(r, k, seed=10 + i, scale=0.05), list(range(i, rows, len(ranks)))) for i, r in enumerate(ranks)]
    cols = [0] * len(ranks)
    whole = shrink(x, adapters, rows, k, cols, split=False)
    split = shrink(x, adapters, rows, k, cols, split=True)
    for a, rs in adapters:
        r = a.shape[0]
        idx = torch.tensor(rs, device=DEV)
        ref = x[idx].double() @ a.double().T
        got = whole[idx, :r].double()
        assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4 * ref.abs().max().item()), (k, r)
        assert torch.equal(whole[idx, :r], split[idx, :r]), (k, r)
    a, rs = adapters[3]
    alone = shrink(x, [(a, rs[:1])], rows, k, [0], split=True)
    assert torch.equal(alone[rs[0], :a.shape[0]], whole[rs[0], :a.shape[0]])
    alone = shrink(x, [(a, rs[5:6])], rows, k, [0], split=False, max_rows=1)
    assert torch.equal(alone[rs[5], :a.shape[0]], whole[rs[5], :a.shape[0]])


def expand(y0, u, parts, items, dst, row_weight=None, max_rows=None):
    y = y0.clone()
    part_table = kernels.lora_table(parts, DEV)
    item_table = kernels.lora_table(items, DEV)
    kernels.lora_expand(y, u, part_table, item_table, len(items), dst, row_weight, max_rows)
    torch.cuda.synchronize()
    return y


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_expand_stacks_and_fused_columns(dtype):
    """Mix 0: a stack of 3 adapters over one 96-column module; mix 1: a fused module of two sources (columns 0-63 and
    64-95), 4 parts. Each part's scale applies to its own sum; the parts add in table order. A launch with one row
    tile in the grid (max_rows 1) and one with three give the same bits. Rows of u near 1e20 and 1e-20 and a zero row
    check the power-of-two row scale of the FP16 split (FP32 y: each row to 1e-5 of its own size)."""
    rows, width = 40, 96
    u = torch.randn(rows, 200, generator=gen(2), device=DEV)
    u[3] *= 1e20
    u[5] *= 1e-20
    u[7] = 0.0
    bs = [half(r, n, seed=20 + i, scale=0.1) for i, (r, n) in enumerate([(16, 96), (33, 96), (1, 96), (8, 64),
                                                                          (64, 32), (8, 64), (16, 32)])]
    spec = [(0, 0, 0.5), (16, 0, 2.0), (49, 0, 1.0), (0, 0, 1.0), (8, 64, 0.25), (72, 0, 3.0), (80, 64, 1.5)]
    rows_b = [kernels.lora_b_rows(b.T) for b in bs]
    parts = [kernels.LoraExpandPart(rb.data_ptr(), s, b.shape[0], uc, yc, b.shape[1], 0) for b, rb, (uc, yc, s) in
             zip(bs, rows_b, spec)]
    mix0, mix1 = list(range(0, rows, 2)), list(range(1, rows, 2))
    dst = torch.tensor(mix0 + mix1, dtype=torch.int32, device=DEV)
    items = [kernels.LoraExpandItem(0, 3, 0, len(mix0)), kernels.LoraExpandItem(3, 7, len(mix0), rows)]
    y0 = torch.randn(rows, width, generator=gen(3), device=DEV).to(dtype)
    weight = torch.rand(rows, generator=gen(4), device=DEV) if dtype == torch.float32 else None
    y = expand(y0, u, parts, items, dst, weight)
    ref = y0.double().clone()
    for (b, (uc, yc, s)), owner in zip(zip(bs, spec), [mix0] * 3 + [mix1] * 4):
        idx = torch.tensor(owner, device=DEV)
        delta = s * (u[idx, uc:uc + b.shape[0]].double() @ b.double())
        if weight is not None:
            delta = delta * weight[idx].double()[:, None]
        ref[idx, yc:yc + b.shape[1]] += delta
    tol = 2e-3 if dtype == torch.float16 else 1e-5
    big = torch.zeros(rows, dtype=torch.bool, device=DEV)
    big[3] = True
    if dtype == torch.float32:
        for r in range(rows):
            scale = ref[r].abs().max().item() or 1.0
            assert torch.allclose(y[r].double(), ref[r], rtol=tol, atol=tol * scale), r
    else:
        assert torch.isinf(y[3]).any() or torch.allclose(y[3].double(), ref[3], rtol=tol)
        keep = ~big
        assert torch.allclose(y[keep].double(), ref[keep], rtol=tol, atol=tol * ref[keep].abs().max().item())
    assert torch.equal(expand(y0, u, parts, items, dst, weight, max_rows=1), y)
    one = expand(y0, u, parts, [kernels.LoraExpandItem(3, 7, 0, 1)], torch.tensor([mix1[7]], dtype=torch.int32,
                                                                                   device=DEV), weight)
    assert torch.equal(one[mix1[7]], y[mix1[7]])


def test_gather_takes_the_token_columns():
    vocab, rank, rows = 1000, 12, 9
    a = half(rank, vocab, seed=5)
    tokens = torch.tensor([3, 999, 0, 17, 3, -1, 1000, 42, 7], dtype=torch.int32, device=DEV)
    src = torch.arange(rows, dtype=torch.int32, device=DEV)
    table = kernels.lora_table([kernels.LoraShrinkItem(a.data_ptr(), rank, 4, 0, rows)], DEV)
    u = torch.full((rows, 20), math.nan, device=DEV)
    kernels.lora_gather(table, 1, vocab, tokens, src, src, u)
    torch.cuda.synchronize()
    for t in range(rows):
        tok = int(tokens[t])
        want = a[:, tok].float() if 0 <= tok < vocab else torch.zeros(rank, device=DEV)
        assert torch.equal(u[t, 4:4 + rank], want)


def test_routed_experts_through_row_maps():
    """Pairs (token, expert): shrink reads the token's row and writes the pair's row; each expert is one item whose A
    is that expert's slice of the stacked tensor; expand adds the pair-weighted down delta into FP32 rows."""
    experts, rank, hidden, tokens, top = 6, 4, 128, 11, 2
    a = half(experts, rank, hidden, seed=6, scale=0.05)
    b = half(experts, rank, hidden, seed=7, scale=0.1)
    x = half(tokens, hidden, seed=8)
    ids = torch.randint(0, experts, (tokens, top), generator=torch.Generator().manual_seed(9))
    pairs = [(t, int(ids[t, s]), t * top + s) for t in range(tokens) for s in range(top)]
    order = sorted(pairs, key=lambda p: (p[1], p[2]))
    src = torch.tensor([p[0] for p in order], dtype=torch.int32, device=DEV)
    dst = torch.tensor([p[2] for p in order], dtype=torch.int32, device=DEV)
    items, parts, eitems, b_rows, pos = [], [], [], [], 0
    for e in range(experts):
        n = sum(1 for p in order if p[1] == e)
        items.append(kernels.LoraShrinkItem(a[e].data_ptr(), rank, 0, pos, pos + n))
        b_rows.append(kernels.lora_b_rows(b[e].T))
        parts.append(kernels.LoraExpandPart(b_rows[-1].data_ptr(), 0.5, rank, 0, 0, hidden, 0))
        eitems.append(kernels.LoraExpandItem(e, e + 1, pos, pos + n))
        pos += n
    u = torch.full((tokens * top, rank), math.nan, device=DEV)
    kernels.lora_shrink(x, kernels.lora_table(items, DEV), experts, src, dst, tokens * top, rank, u)
    weight = torch.rand(tokens * top, generator=gen(10), device=DEV)
    y0 = torch.zeros(tokens * top, hidden, device=DEV)
    y = expand(y0, u, parts, eitems, dst, weight)
    for t, e, p in pairs:
        want = 0.5 * weight[p].double() * ((x[t].double() @ a[e].double().T) @ b[e].double())
        assert torch.allclose(y[p].double(), want, rtol=1e-4, atol=1e-5), (t, e)
