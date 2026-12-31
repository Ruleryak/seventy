"""The LoRA kernels (csrc/lora.cu) against FP64 references: shrink (both launch forms, several grids), expand into FP16
and FP32 outputs with stacks of parts, the embedding gather, routed experts through row maps, and slot tables built by
seventy.lora_mix replayed in a CUDA graph while the step table, the rows and a slot change. A row's result is
bit-identical whatever the other rows of the launch and whichever launch form or grid runs. Every u and workspace is
filled with NaN before each launch, so a value that a launch does not write shows."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seventy import lora, lora_mix
from seventy.ops import kernels

pytestmark = pytest.mark.gpu

DEV = "cuda"
U_LD = lora_mix.LORA_U_COLS


def gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def half(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    return (torch.randn(*shape, generator=gen(seed), device=DEV) * scale).half()


def tables(slots: dict[int, list[tuple]], stride: int = 8):
    """Device tables of one projection: {index: [(a, b_rows, scale, rank, u_col, y_col, n)]} -> (parts, heads)."""
    n_index = max(slots) + 1
    parts = np.zeros(n_index * stride, dtype=kernels.LORA_PART_DTYPE)
    heads = np.zeros((n_index, 2), dtype=np.int32)
    for i, ps in slots.items():
        for j, (a, b, s, r, uc, yc, n) in enumerate(ps):
            parts[i * stride + j] = (0 if a is None else a.data_ptr(), 0 if b is None else b.data_ptr(), s, r, uc,
                                     yc, n, 0)
        heads[i] = (len(ps), sum((p[3] + 7) // 8 for p in ps))
    return (torch.from_numpy(parts.view(np.uint8)).to(DEV), torch.from_numpy(heads.reshape(-1)).to(DEV))


def step(row_index: list[int], capacity: int = 64):
    """(entries, rows, n) on the GPU for rows whose row t uses table index row_index[t] (-1: none)."""
    entries, rows = lora_mix.step_entries(row_index, capacity)
    n = len({i for i in row_index if i >= 0})
    return torch.from_numpy(entries).to(DEV), torch.from_numpy(rows).to(DEV), n


def shrink(x, tabs, row_index, split, blocks, stride=8, src=None):
    """lora_shrink into a NaN u [rows, U_LD]; the split form (NaN workspace) runs twice: its tickets must return to
    0."""
    parts, heads = tabs
    entries, rows, n = step(row_index)
    u = torch.full((len(row_index), U_LD), math.nan, device=DEV)
    ws = tickets = None
    if split:
        ws = torch.full((-(-x.shape[1] // kernels.LORA_CHUNK), len(row_index), U_LD), math.nan, device=DEV)
        tickets = kernels.lora_tickets(DEV)
    for _ in range(2 if split else 1):
        kernels.lora_shrink(parts, 0, stride, heads, 0, 1, entries, n, rows if src is None else src, rows, x, u,
                            blocks, ws, tickets)
    torch.cuda.synchronize()
    if split:
        assert int(tickets.abs().sum()) == 0
    return u


@pytest.mark.parametrize("k", [64, 1000, 5120, 17408])
def test_shrink_matches_fp64_and_is_row_invariant(k):
    """Six mixes of one part (ranks 1 to 256) and one of three parts (consecutive u columns), 60 rows: FP64 match;
    split form and one-block-per-unit form, each with grids of 1, 7 or 13, 200 or 500 blocks and the occupancy grid
    (0), give the same bits; a row alone gives the bits it has in the batch."""
    rows = 60
    x = half(rows, k, seed=1)
    ranks = [1, 8, 16, 33, 64, 256]
    a = [half(r, k, seed=10 + i, scale=0.05) for i, r in enumerate(ranks)]
    slots = {i: [(a[i], None, 1.0, r, 0, 0, 2)] for i, r in enumerate(ranks)}
    slots[6] = [(a[2], None, 1.0, 16, 0, 0, 2), (a[3], None, 1.0, 33, 16, 0, 2), (a[0], None, 1.0, 1, 49, 0, 2)]
    tabs = tables(slots)
    row_index = [t % 8 if t % 8 < 7 else -1 for t in range(rows)]
    runs = [shrink(x, tabs, row_index, split, blocks) for split, blocks in
            ((True, 1), (True, 7), (True, 200), (True, 0), (False, 1), (False, 13), (False, 500), (False, 0))]
    for i, ps in slots.items():
        idx = torch.tensor([t for t in range(rows) if row_index[t] == i], device=DEV)
        for pa, _, _, r, uc, _, _ in ps:
            ref = x[idx].double() @ pa.double().T
            got = runs[0][idx, uc:uc + r]
            assert torch.allclose(got.double(), ref, rtol=1e-4, atol=1e-4 * ref.abs().max().item()), (k, i, r)
            for other in runs[1:]:
                assert torch.equal(other[idx, uc:uc + r], got), (k, i, r)
    for t in (4, 6, 13):
        alone = [-1] * rows
        alone[t] = row_index[t]
        cols = sum(p[3] for p in slots[row_index[t]])
        for split in (True, False):
            assert torch.equal(shrink(x, tabs, alone, split, 3)[t, :cols], runs[0][t, :cols]), t


def test_shrink_many_rows_one_block_per_unit():
    """300 rows in 6 mixes of 50 (beyond the split form's 64): FP64 match, and grids of 1 and 1000 blocks agree."""
    rows, k = 300, 1000
    x = half(rows, k, seed=2)
    ranks = [1, 8, 16, 33, 64, 256]
    a = [half(r, k, seed=30 + i, scale=0.05) for i, r in enumerate(ranks)]
    tabs = tables({i: [(a[i], None, 1.0, r, 0, 0, 2)] for i, r in enumerate(ranks)})
    row_index = [t % 6 for t in range(rows)]
    one, many = shrink(x, tabs, row_index, False, 1), shrink(x, tabs, row_index, False, 1000)
    for i, r in enumerate(ranks):
        idx = torch.tensor(list(range(i, rows, 6)), device=DEV)
        ref = x[idx].double() @ a[i].double().T
        assert torch.allclose(one[idx, :r].double(), ref, rtol=1e-4, atol=1e-4 * ref.abs().max().item()), r
        assert torch.equal(one[idx, :r], many[idx, :r]), r


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_expand_stacks_and_fused_columns(dtype):
    """Mix 3: a stack of 3 parts over one 96-column output; mix 7: two sources (columns 0-63 and 64-95), 4 parts. Each
    part's scale applies to its own sum; the parts add in table order. Grids of 1, 5 and the occupancy grid (0), and
    units of 8 or 32 rows, give the same bits, and so does a row alone. Rows of u near 1e20 and 1e-20 and a zero row check the power-of-two row scale
    of the FP16 split (FP32 y: each row to 1e-5 of its own size; FP32 y also takes row weights)."""
    rows, width = 40, 96
    u = torch.randn(rows, U_LD, generator=gen(2), device=DEV)
    u[3] *= 1e20
    u[5] *= 1e-20
    u[7] = 0.0
    bs = [half(r, n, seed=20 + i, scale=0.1) for i, (r, n) in enumerate([(16, 96), (33, 96), (1, 96), (8, 64),
                                                                          (64, 32), (8, 64), (16, 32)])]
    spec = [(0, 0, 0.5), (16, 0, 2.0), (49, 0, 1.0), (0, 0, 1.0), (8, 64, 0.25), (72, 0, 3.0), (80, 64, 1.5)]
    rows_b = [kernels.lora_b_rows(b.T) for b in bs]
    entries = [(rb, s, b.shape[0], uc, yc, b.shape[1]) for b, rb, (uc, yc, s) in zip(bs, rows_b, spec)]
    tabs = tables({3: [(None, rb, s, r, uc, yc, n) for rb, s, r, uc, yc, n in entries[:3]],
                   7: [(None, rb, s, r, uc, yc, n) for rb, s, r, uc, yc, n in entries[3:]]})
    row_index = [3 if t % 2 == 0 else 7 for t in range(rows)]
    y0 = torch.randn(rows, width, generator=gen(3), device=DEV).to(dtype)
    weight = torch.rand(rows, generator=gen(4), device=DEV) if dtype == torch.float32 else None

    def run(blocks, index=row_index, unit_rows=32):
        y = y0.clone()
        e, r, n = step(index)
        kernels.lora_expand(*tabs[:1], 0, 8, tabs[1], 0, 1, e, n, r, u, y, blocks, weight, unit_rows)
        torch.cuda.synchronize()
        return y

    y = run(5)
    ref = y0.double().clone()
    for (b, (uc, yc, s)), owner in zip(zip(bs, spec), [0] * 3 + [1] * 4):
        idx = torch.tensor(list(range(owner, rows, 2)), device=DEV)
        delta = s * (u[idx, uc:uc + b.shape[0]].double() @ b.double())
        if weight is not None:
            delta = delta * weight[idx].double()[:, None]
        ref[idx, yc:yc + b.shape[1]] += delta
    tol = 2e-3 if dtype == torch.float16 else 1e-5
    if dtype == torch.float32:
        for r in range(rows):
            scale = ref[r].abs().max().item() or 1.0
            assert torch.allclose(y[r].double(), ref[r], rtol=tol, atol=tol * scale), r
    else:
        keep = torch.ones(rows, dtype=torch.bool, device=DEV)
        keep[3] = False
        assert torch.allclose(y[keep].double(), ref[keep], rtol=tol, atol=tol * ref[keep].abs().max().item())
    assert torch.equal(run(1), y) and torch.equal(run(0), y) and torch.equal(run(0, unit_rows=8), y)
    alone = [-1] * rows
    alone[9] = row_index[9]
    assert torch.equal(run(2, alone)[9], y[9])


def test_expand_fp32_odd_columns_and_views():
    """FP32 y takes each column on its own: a part of 257 columns (a router of 257 logits), a part of 1 column at an
    odd column (the shared expert's gate) into a one-column view of a matrix with an odd row stride, and the columns
    and rows that no part holds keep their bits (NaN and -0.0 included)."""
    rows, width = 12, 259
    u = torch.randn(rows, U_LD, generator=gen(40), device=DEV)
    b_router, b_gate = half(16, 257, seed=41, scale=0.1), half(8, 1, seed=42, scale=0.1)
    rb_router, rb_gate = kernels.lora_b_rows(b_router.T), kernels.lora_b_rows(b_gate.T)
    base = torch.randn(rows, width, generator=gen(43), device=DEV)
    base[:, 258] = math.nan
    base[:, 257] = -0.0
    row_index = [2 if t % 3 else -1 for t in range(rows)]
    e, r, n = step(row_index)
    router = tables({2: [(None, rb_router, 0.75, 16, 0, 0, 257)]})
    gate = tables({2: [(None, rb_gate, 1.25, 8, 16, 0, 1)]})
    y = base.clone()
    kernels.lora_expand(router[0], 0, 8, router[1], 0, 1, e, n, r, u, y)
    view = y[:, 257:258]
    assert view.stride(0) == width and width % 2
    kernels.lora_expand(gate[0], 0, 8, gate[1], 0, 1, e, n, r, u, view)
    torch.cuda.synchronize()
    on = torch.tensor([t for t in range(rows) if row_index[t] >= 0], device=DEV)
    off = torch.tensor([t for t in range(rows) if row_index[t] < 0], device=DEV)
    ref = base.double().clone()
    ref[on, :257] += 0.75 * (u[on, :16].double() @ b_router.double())
    ref[on, 257:258] += 1.25 * (u[on, 16:24].double() @ b_gate.double())
    assert torch.allclose(y[on, :258].double(), ref[on, :258], rtol=1e-5, atol=1e-5 * ref[:, :258].abs().max().item())
    assert torch.equal(y[off].view(torch.int32), base[off].view(torch.int32))
    assert torch.equal(y[:, 258].isnan(), torch.ones(rows, dtype=torch.bool, device=DEV))


def test_gather_takes_the_token_columns():
    vocab, rank, rows = 1000, 12, 9
    a = half(rank, vocab, seed=5)
    tokens = torch.tensor([3, 999, 0, 17, 3, -1, 1000, 42, 7], dtype=torch.int32, device=DEV)
    parts, heads = tables({0: [(a, None, 1.0, rank, 4, 0, 2)]})
    e, r, n = step([0] * rows)
    u = torch.full((rows, 20), math.nan, device=DEV)
    kernels.lora_gather(parts, 0, 8, heads, 0, 1, e, n, tokens, r, r, vocab, u, 3)
    torch.cuda.synchronize()
    for t in range(rows):
        tok = int(tokens[t])
        want = a[:, tok].float() if 0 <= tok < vocab else torch.zeros(rank, device=DEV)
        assert torch.equal(u[t, 4:4 + rank], want)


def test_routed_experts_through_row_maps():
    """Pairs (token, expert): shrink reads the token's row (src) and writes the pair's row (dst); each expert is one
    table index whose A and B are that expert's slices; expand adds the pair-weighted delta into FP32 rows."""
    experts, rank, hidden, tokens, top = 6, 4, 128, 11, 2
    a = half(experts, rank, hidden, seed=6, scale=0.05)
    b = half(experts, hidden, rank, seed=7, scale=0.1)
    b_rows = [kernels.lora_b_rows(b[e]) for e in range(experts)]
    x = half(tokens, hidden, seed=8)
    ids = torch.randint(0, experts, (tokens, top), generator=torch.Generator().manual_seed(9))
    weight = torch.rand(tokens * top, generator=gen(10), device=DEV)
    tabs = tables({e: [(a[e], b_rows[e], 0.5, rank, 0, 0, hidden)] for e in range(experts)})
    pair_expert = ids.reshape(-1).tolist()
    entries, dst, n = step(pair_expert)
    src = (dst // top).to(torch.int32)
    u = torch.full((tokens * top, U_LD), math.nan, device=DEV)
    kernels.lora_shrink(*tabs[:1], 0, 8, tabs[1], 0, 1, entries, n, src, dst, x, u, 5)
    y = torch.zeros(tokens * top, hidden, device=DEV)
    kernels.lora_expand(*tabs[:1], 0, 8, tabs[1], 0, 1, entries, n, dst, u, y, 3, weight)
    torch.cuda.synchronize()
    for p, e in enumerate(pair_expert):
        ref = 0.5 * weight[p].double() * ((x[p // top].double() @ a[e].double().T) @ b[e].double().T)
        assert torch.allclose(y[p].double(), ref, rtol=1e-4, atol=1e-5), p


def test_slot_tables_in_a_cuda_graph():
    """Two projections (a fused q/k/v and an o) with slot tables from lora_mix.SlotLayout: one shrink and one expand
    per projection captured in a CUDA graph with a step table of 8 entries for 16 rows. Replays with other rows,
    other mixes and a slot written after the capture match the FP64 model of the tables (lora_mix.reference), and a
    replay gives the bits of the same launches run without the graph."""
    rows, hidden = 16, 256
    lin1 = SimpleNamespace(row_map=[("m.layers.0.q", 0, 96, 0), ("m.layers.0.k", 0, 32, 96)])
    lin2 = SimpleNamespace(row_map=[("m.layers.0.o", 0, 48, 0)])
    layout = lora_mix.SlotLayout([lin1, lin2])
    g = torch.Generator().manual_seed(1)
    spec = {"A": [("q", 16, hidden, 96, 2.0), ("o", 8, 64, 48, 1.0)], "B": [("k", 33, hidden, 32, 0.5),
                                                                          ("q", 1, hidden, 96, 1.0)]}
    terms = {key: {f"layers.0.{m}": lora.Term(f"layers.0.{m}", "linear", "", torch.randn(r, kk, generator=g) * 0.05,
                                              torch.randn(n, r, generator=g) * 0.1, s) for m, r, kk, n, s in sp}
             for key, sp in spec.items()}
    by_site = {key: {s.index: lora_mix.linear_parts(s.linear, t, "m.", DEV) for s in layout.sites} for key, t in
               terms.items()}
    tensors = {}
    for parts in by_site.values():
        for ps in parts.values():
            for p in ps:
                tensors[p.a.data_ptr()], tensors[p.b_rows.data_ptr()] = p.a, p.b_rows
    slots, n_sites, stride = 4, len(layout.sites), layout.stride
    host_parts = np.zeros(slots * stride, dtype=kernels.LORA_PART_DTYPE)
    host_heads = np.zeros((slots * n_sites, 2), dtype=np.int32)
    parts_dev = torch.zeros(slots * stride * kernels.LORA_PART_DTYPE.itemsize, dtype=torch.uint8, device=DEV)
    heads_dev = torch.zeros(slots * n_sites * 2, dtype=torch.int32, device=DEV)

    def write(slot, stack):
        p, h, _ = layout.block([(by_site[k], w) for k, w in stack])
        host_parts[slot * stride:(slot + 1) * stride], host_heads[slot * n_sites:(slot + 1) * n_sites] = p, h
        parts_dev.copy_(torch.from_numpy(host_parts.view(np.uint8)))
        heads_dev.copy_(torch.from_numpy(host_heads.reshape(-1)))

    x1, x2 = half(rows, hidden, seed=11), half(rows, 64, seed=12)
    base1, base2 = half(rows, 128, seed=13), half(rows, 48, seed=14)
    y1, y2 = base1.clone(), base2.clone()
    entries = torch.zeros(8, 4, dtype=torch.int32, device=DEV)
    row_list = torch.zeros(rows, dtype=torch.int32, device=DEV)
    u = torch.full((rows, U_LD), math.nan, device=DEV)
    ws = torch.full((1, rows, U_LD), math.nan, device=DEV)
    tickets = kernels.lora_tickets(DEV)

    def launches():
        for site, x, y in ((layout.sites[0], x1, y1), (layout.sites[1], x2, y2)):
            kernels.lora_shrink(parts_dev, site.offset, stride, heads_dev, site.index, n_sites, entries, 8, row_list,
                                row_list, x, u, 64, ws, tickets)
            kernels.lora_expand(parts_dev, site.offset, stride, heads_dev, site.index, n_sites, entries, 8,
                                row_list, u, y, 2)

    def set_step(row_slots):
        e, r = lora_mix.step_entries(row_slots, 8)
        entries.copy_(torch.from_numpy(e))
        row_list.copy_(torch.from_numpy(r[:rows]))
        y1.copy_(base1)
        y2.copy_(base2)
        return e, r

    write(0, [("A", 1.0)])
    set_step([-1] * rows)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        launches()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launches()
    for row_slots, new in (([0 if t % 3 else -1 for t in range(rows)], None),
                           ([t % 3 - 1 for t in range(rows)], (1, [("B", 1.0), ("A", 0.5)])),
                           ([2 if t < 5 else 1 for t in range(rows)], (2, [("B", 2.0)]))):
        if new is not None:
            write(*new)
        e, r = set_step(row_slots)
        graph.replay()
        torch.cuda.synchronize()
        got = (y1.clone(), y2.clone())
        for site, x, base, y in ((layout.sites[0], x1, base1, got[0]), (layout.sites[1], x2, base2, got[1])):
            ref = lora_mix.reference(x, base, host_parts, host_heads, site, n_sites, stride, e, r, tensors)
            tol = 2e-3 * max(1.0, ref.abs().max().item())
            assert torch.allclose(y.double().cpu(), ref, rtol=2e-3, atol=tol), (row_slots, site.index)
        set_step(row_slots)
        launches()
        torch.cuda.synchronize()
        assert torch.equal(y1, got[0]) and torch.equal(y2, got[1]), row_slots


def gemm_lora_case(m: int, k: int, n: int, seed: int, wide: bool = False):
    """An NVFP4 weight [n, k], x [m, k] and three slots: one part over all columns (rank 16); a stack of two parts on
    overlapping column ranges (ranks 5 and 24: 5 of the 8 padded ranks used); one part on 64 columns. Rows cycle
    through slots 0, none, 1, 2. wide: also a stack of 5 parts on all columns and 6 slots of rank 64 on all columns,
    rows cycling through 0, none, 1 .. 9 (many mixes in one step)."""
    from seventy import nvfp4

    torch.manual_seed(seed)
    w = nvfp4.pack_for_gemm([nvfp4.quantize(torch.randn(n, k) * 0.02).to(DEV)])
    x = half(m, k, seed=seed)
    specs = {0: [(16, 0, n, 0.5)], 1: [(5, 0, 2048, 2.0), (24, 1024, n - 1024, 0.25)], 2: [(8, 4096, 64, 1.0)]}
    if wide:
        specs[3] = [(4, 0, n, 0.5 + 0.25 * j) for j in range(5)]
        specs.update({s: [(64, 0, n, 0.125 * s)] for s in range(4, 10)})
    keep, slots, terms = [], {}, {}
    for s, ps in specs.items():
        u_col = 0
        for j, (r, y_col, cols, scale) in enumerate(ps):
            a = half(r, k, seed=seed + 10 * s + j + 1, scale=0.05)
            b = half(cols, r, seed=seed + 10 * s + j + 5, scale=0.05)
            b_rows = kernels.lora_b_rows(b)
            keep += [a, b_rows]
            slots.setdefault(s, []).append((a, b_rows, scale, r, u_col, y_col, cols))
            terms.setdefault(s, []).append((a, b, scale, y_col, cols))
            u_col += (r + 7) // 8 * 8
    cycle = (0, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9) if wide else (0, -1, 1, 2)
    row_slot = [cycle[t % len(cycle)] for t in range(m)]
    return w, x, tables(slots), terms, row_slot, keep


def gemm_lora(w, x, tabs, row_slot, blocks):
    """The LoRA product of x through w on its fused path (nvfp4_gemm_lora: the shrink in front blocks of the GEMM
    launch, then lora_expand) and on its separate path (lora_shrink, nvfp4_gemm, lora_expand), with NaN u and
    workspaces (values that a launch must not read): (out, u) of each."""
    parts, heads = tabs
    entries, rows, n = step(row_slot)
    m, k = x.shape
    chunks = -(-k // kernels.LORA_CHUNK)
    res = []
    for fused in (True, False):
        u = torch.full((m, U_LD), math.nan, device=DEV)
        ws = torch.full((chunks, m, U_LD), math.nan, device=DEV)
        tickets = kernels.lora_tickets(DEV)
        if fused:
            out = kernels.nvfp4_gemm_lora(x, w, kernels.lora_gemm(parts, 0, 8, heads, 0, 1, entries, n, rows, x, u, ws,
                                                                  tickets, blocks))
        else:
            kernels.lora_shrink(parts, 0, 8, heads, 0, 1, entries, n, rows, rows, x, u, blocks, ws, tickets)
            out = kernels.nvfp4_gemm(x, w)
        kernels.lora_expand(parts, 0, 8, heads, 0, 1, entries, n, rows, u, out, unit_rows=8)
        torch.cuda.synchronize()
        assert not tickets.any()
        res.append((out, u))
    return res


@pytest.mark.parametrize("row_invariant", [False, True])
@pytest.mark.parametrize("m, k, wide", [(1, 1024, False), (8, 1024, False), (13, 1024, False), (40, 1024, False),
                                        (1, 5120, False), (8, 5120, True), (13, 5120, True), (40, 1024, True)])
def test_gemm_with_lora_shrink(m, k, wide, row_invariant, monkeypatch):
    """The NVFP4 GEMM with the LoRA shrink in its launch, then the expand: the same u and the same output bits as the
    separate shrink, GEMM and expand, for every front block count; rows without an adapter and columns that no part
    holds keep the bits of nvfp4_gemm, the others change; in the row-invariant mode each row has the bits it gets
    alone."""
    monkeypatch.setattr(kernels, "ROW_INVARIANT", row_invariant)
    n = 6400
    w, x, tabs, terms, row_slot, _keep = gemm_lora_case(m, k, n, seed=m + k, wide=wide)
    plain = kernels.nvfp4_gemm(x, w)
    got = None
    for blocks in (40, 1, 3):
        (out, u), (out_s, u_s) = gemm_lora(w, x, tabs, row_slot, blocks)
        assert torch.equal(u.view(torch.int32), u_s.view(torch.int32))
        assert torch.equal(out, out_s)
        if got is None:
            got = out
        assert torch.equal(out, got)
    covered = torch.zeros(m, n, dtype=torch.bool, device=DEV)
    for t, s in enumerate(row_slot):
        for _a, _b, _scale, y_col, cols in terms.get(s, []):
            covered[t, y_col:y_col + cols] = True
    assert torch.equal(got[~covered], plain[~covered])
    assert bool((got[covered] != plain[covered]).any())
    if row_invariant:
        for t in range(m):
            (alone, _), _ = gemm_lora(w, x[t:t + 1].contiguous(), tabs, [row_slot[t]], 40)
            assert torch.equal(alone[0], got[t]), t


def moe_case(tokens: int, k: int, n: int, seed: int):
    """Routed experts 4 .. 11 of 16 local, top 4 picks per token, two mixes: slot 0 one adapter (gate and up parts of
    rank 16 on the two halves of n), slot 1 a stack of two adapters (ranks 8 and 5, the second only on the up half);
    tokens cycle through slots 0, none, 1. Returns the tables, the FP64 terms per (slot, part) and the inputs."""
    torch.manual_seed(seed)
    e0, e1, experts, top_k = 4, 12, 16, 4
    half_n = n // 2
    specs = {0: [(16, 0, half_n, 0.5), (16, half_n, half_n, 0.75)], 1: [(8, 0, n, 2.0), (5, half_n, half_n, 0.25)]}
    keep, slots, terms = [], {}, {}
    for s, ps in specs.items():
        u_col = 0
        for j, (r, y_col, cols, scale) in enumerate(ps):
            a = torch.stack([half(r, k, seed=seed + 100 * s + 10 * j + e, scale=0.05) for e in range(e1 - e0)])
            b = torch.stack([half(cols, r, seed=seed + 100 * s + 10 * j + 50 + e, scale=0.05) for e in range(e1 - e0)])
            b_rows = torch.stack([kernels.lora_b_rows(b[e]) for e in range(e1 - e0)])
            keep += [a, b_rows]
            slots.setdefault(s, []).append((a, b_rows, scale, r, u_col, y_col, cols))
            terms.setdefault(s, []).append((a, b, scale, y_col, cols))
            u_col += r
    ids = torch.randint(0, experts, (tokens * top_k,), generator=torch.Generator().manual_seed(seed)).int().to(DEV)
    row_slot = [(0, -1, 1)[t % 3] for t in range(tokens)]
    return tables(slots), terms, ids, row_slot, keep, (e0, e1, top_k)


def moe_terms(x, terms, ids, row_slot, e0, e1, top_k, n, x_rows):
    """FP64 terms d [pairs, n] and the sum of absolute products per value; x_rows(t, p): the x row of pair p."""
    pairs = len(row_slot) * top_k
    d = torch.zeros(pairs, n, dtype=torch.float64, device=DEV)
    size = torch.zeros(pairs, n, dtype=torch.float64, device=DEV)
    for t, s in enumerate(row_slot):
        for j in range(top_k):
            p = t * top_k + j
            e = int(ids[p])
            if s < 0 or not e0 <= e < e1:
                continue
            xr = x[x_rows(t, p)].double()
            for a, b, scale, y_col, cols in terms.get(s, []):
                u = xr @ a[e - e0].double().T
                d[p, y_col:y_col + cols] += scale * (u @ b[e - e0].double().T)
                size[p, y_col:y_col + cols] += abs(scale) * ((xr.abs() @ a[e - e0].double().abs().T)
                                                             @ b[e - e0].double().abs().T)
    return d, size


@pytest.mark.parametrize("tokens", [1, 8, 23])
def test_moe_terms_match_fp64_and_are_row_invariant(tokens):
    """Routed-expert terms: gate/up into FP16 h rows of pairs (decode rows) and down into FP32 y with pair weights on
    a permuted row map (prompt rows): the FP64 terms within the FP32 bound ((k + 64) 2^-24 of the absolute products)
    and the FP16 rounding of the result; pairs of other experts and rows without an adapter keep their values; each
    token alone gets the bits it gets in the batch."""
    k, n = 512, 128
    (parts, heads), terms, ids, row_slot, _keep, (e0, e1, top_k) = moe_case(tokens, k, n, seed=tokens)
    entries, rows, n_entries = step(row_slot)
    pairs = tokens * top_k
    x = half(tokens, k, seed=7)
    h0 = half(pairs, n, seed=8)

    def gate_up(x_, ids_, h_init, entries_, rows_, n_):
        u = torch.full((x_.shape[0] * top_k, U_LD), math.nan, device=DEV)
        h = h_init.clone()
        kernels.lora_moe_shrink(parts, 0, 8, heads, 0, 1, entries_, n_, rows_, ids_, top_k, e0, e1, None, x_, False, u)
        kernels.lora_moe_expand(parts, 0, 8, heads, 0, 1, entries_, n_, rows_, ids_, top_k, e0, e1, None, u, h)
        return h

    h = gate_up(x, ids, h0, entries, rows, n_entries)
    d, size = moe_terms(x, terms, ids, row_slot, e0, e1, top_k, n, lambda t, p: t)
    covered = size > 0
    assert torch.equal(h[~covered], h0[~covered])
    want = h0.double() + d
    bound = 2.0 ** -11 * want.abs() + (k + 64) * 2 ** -24 * size + 2 ** -24
    assert bool(((h.double() - want).abs() <= bound)[covered].all())
    for t in range(tokens):
        span = slice(t * top_k, (t + 1) * top_k)
        alone = gate_up(x[t:t + 1].contiguous(), ids[span].contiguous(), h0[span], *step([row_slot[t]]))
        assert torch.equal(alone, h[span]), t
    prow = torch.randperm(pairs, generator=torch.Generator().manual_seed(3)).int().to(DEV)
    a = half(pairs, k, seed=9)
    y0 = torch.randn(pairs, n, device=DEV)
    w = torch.rand(pairs, device=DEV)
    u = torch.full((pairs, U_LD), math.nan, device=DEV)
    y = y0.clone()
    kernels.lora_moe_shrink(parts, 0, 8, heads, 0, 1, entries, n_entries, rows, ids, top_k, e0, e1, prow, a, True, u)
    kernels.lora_moe_expand(parts, 0, 8, heads, 0, 1, entries, n_entries, rows, ids, top_k, e0, e1, prow, u, y, w)
    d, size = moe_terms(a, terms, ids, row_slot, e0, e1, top_k, n, lambda t, p: int(prow[p]))
    order = prow.long()
    want = y0[order].double() + w.double()[:, None] * d
    got = y[order].double()
    bound = (k + 64) * 2 ** -24 * w.double()[:, None] * size + 2 ** -23 * want.abs()
    assert bool(((got - want).abs() <= bound).all())
    assert torch.equal(y[order][size == 0], y0[order][size == 0])


def _term_model(hidden: int, vocab: int, span: tuple[int, int], experts: int):
    """A model object with the three sites of terms outside the decoder Linears (layers.LoraSite.term): a router
    with a shared-expert gate under the text prefix, the token embedding and this rank's span of the output head."""
    from seventy.model.layers import LoraSite

    node = type("Node", (), {"__module__": "seventy.model.test"})
    model, mlp = node(), node()
    mlp.lora_router = LoraSite.term("model.layers.0.mlp.gate", (0, experts), experts, "router")
    mlp.lora_shared_gate = LoraSite.term("model.layers.0.mlp.shared_expert_gate", (0, 1), 1, "router")
    model.layers = [mlp]
    model.lora_embed = LoraSite.term("embed_tokens", (0, hidden), hidden, "embedding", vocab=vocab)
    model.lora_head = LoraSite.term("lm_head", span, vocab, "head")
    return model, mlp


def test_router_embedding_and_head_terms_of_the_runtime():
    """The runtime places an adapter's router, shared-expert gate, embedding and head terms (the head's B rows of the
    rank's vocabulary span, A and the embedding's A whole) and adds them as the FP64 reference does: router logits
    FP32 before the top k, the gate's one column, the embedding rows (A's column of each token), and the logits of
    an eager step's logit rows, also from a row offset (host logits in parts). Rows without an adapter keep their
    bits; an embedding of another vocabulary size is refused."""
    from seventy import lora_runtime

    hidden, vocab, experts, span = 64, 96, 10, (32, 96)
    model, mlp = _term_model(hidden, vocab, span, experts)
    g = torch.Generator().manual_seed(5)

    def rn(*shape, scale=0.2):
        return torch.randn(*shape, generator=g) * scale

    def h16(t):
        return t.half().double()

    terms = [lora.Term("layers.0.mlp.gate", "router", "", rn(8, hidden), rn(experts, 8), 1.5),
             lora.Term("layers.0.mlp.shared_expert_gate", "router", "", rn(4, hidden), rn(1, 4), 0.5),
             lora.Term("embed_tokens", "embedding", "", rn(16, vocab), rn(hidden, 16), 2.0),
             lora.Term("lm_head", "head", "", rn(8, hidden), rn(vocab, 8), 0.75)]
    rt = lora_runtime.LoraRuntime(model, "model.", hidden, DEV)
    assert {s.linear.kind for s in rt.layout.sites} == {"router", "embedding", "head"}
    rt.add(lora.Adapter("t", Path("t"), "peft", "", terms, "0"))
    rt.write(0, (("t", 1.0),))
    rows, slots = 6, [0, -1, 0, 0, -1, 0]
    logit_rows = [1, 2, 5]
    st = rt.eager_step(slots, [slots[r] for r in logit_rows])
    x = half(rows, hidden, seed=50)
    ids = torch.tensor([3, 7, 95, 0, 40, 64], device=DEV)
    on = [t for t in range(rows) if slots[t] >= 0]
    with rt.run(st):
        logits = torch.randn(rows, experts + 1, generator=gen(51), device=DEV)
        base = logits.clone()
        mlp.lora_router.add_terms(x, logits)
        mlp.lora_shared_gate.add_terms(x, logits[:, experts:experts + 1])
        emb = half(rows, hidden, seed=52)
        emb0 = emb.clone()
        rt.embed_terms(model.lora_embed, ids, emb)
        h = x[logit_rows]
        out = torch.randn(len(logit_rows), span[1] - span[0], generator=gen(53), device=DEV)
        out0 = out.clone()
        rt.head_terms(model.lora_head, h, out, 0)
        part = out0[1:].clone()
        rt.head_terms(model.lora_head, h[1:], part, 1)
    torch.cuda.synchronize()
    xd = x.double().cpu()
    ref = base.double().cpu()
    for t in on:
        ref[t, :experts] += 1.5 * (xd[t] @ h16(terms[0].a).T) @ h16(terms[0].b).T
        ref[t, experts] += 0.5 * float((xd[t] @ h16(terms[1].a).T) @ h16(terms[1].b).T)
    assert torch.allclose(logits.double().cpu(), ref, rtol=1e-5, atol=1e-5)
    off = [t for t in range(rows) if slots[t] < 0]
    assert torch.equal(logits[off], base[off]) and torch.equal(emb[off], emb0[off])
    eref = emb0.double().cpu()
    for t in on:
        eref[t] += 2.0 * h16(terms[2].a)[:, int(ids[t])] @ h16(terms[2].b).T
    assert torch.allclose(emb.double().cpu(), eref, rtol=2e-3, atol=2e-3)
    href = out0.double().cpu()
    for i, t in enumerate(logit_rows):
        if slots[t] >= 0:
            href[i] += 0.75 * (xd[t] @ h16(terms[3].a).T) @ h16(terms[3].b)[span[0]:span[1]].T
    assert torch.allclose(out.double().cpu(), href, rtol=1e-5, atol=1e-5)
    assert torch.equal(out[0], out0[0]) and torch.equal(part, out[1:])
    wide = lora.Term("embed_tokens", "embedding", "", rn(16, vocab + 4), rn(hidden, 16), 2.0)
    with pytest.raises(lora.AdapterRefused, match="vocabulary"):
        rt.add(lora.Adapter("w", Path("w"), "peft", "", [wide], "1"))


def test_whole_module_copies_of_the_runtime():
    """An adapter's whole module copies (modules_to_save, lora.SavedWeight) in an eager step: in the rows of its
    requests at weight 1 a product site gives the copy's product (a router in FP32, a decoder projection of this
    rank's input columns, this rank's span of the head) and the embedding the copy's rows, only where the copy
    differs from the base weights; weight 0.5 gives half of each; LoRA terms of another adapter in the same mix add
    on top; rows without these adapters keep their bits. A move to host memory and back keeps the copies; a graph
    step without the slot of each row (not a copy graph) has no copies; a copy of a module that the model does not
    have and an embedding copy of another vocabulary are refused."""
    from seventy import lora_runtime
    from seventy.model.layers import LoraSite

    hidden, vocab, experts, span = 64, 96, 10, (32, 96)
    model, mlp = _term_model(hidden, vocab, span, experts)
    q = LoraSite()
    q.row_map = [("model.layers.0.self_attn.q_proj", 0, 24, 0), ("model.layers.0.self_attn.k_proj", 0, 8, 24)]
    q.module_rows, q.cols = {"model.layers.0.self_attn.q_proj": 24, "model.layers.0.self_attn.k_proj": 8}, (16, 48)
    mlp.q = q
    g = torch.Generator().manual_seed(9)

    def rn(*shape, scale=0.2):
        return torch.randn(*shape, generator=g) * scale

    base_q, base_emb = rn(24, 64), rn(vocab, hidden)
    copy_q, copy_emb = base_q.clone(), base_emb.clone()
    copy_q[[3, 17]] += 0.5
    copy_emb[[7, 64]] = rn(2, hidden)
    bases = {"model.layers.0.self_attn.q_proj": base_q, "model.embed_tokens": base_emb}
    saved = [lora.SavedWeight("layers.0.mlp.gate", "router", rn(experts, hidden), None, "g"),
             lora.SavedWeight("layers.0.self_attn.q_proj", "linear", copy_q, None, "q"),
             lora.SavedWeight("embed_tokens", "embedding", copy_emb, None, "e"),
             lora.SavedWeight("lm_head", "head", rn(vocab, hidden), rn(vocab), "h")]
    terms = [lora.Term("lm_head", "head", "", rn(8, hidden), rn(vocab, 8), 0.75)]
    rt = lora_runtime.LoraRuntime(model, "model.", hidden, DEV)
    rt.base_weight = lambda m, a, b: bases[m if m in bases else f"model.{m}"][a:b] if (
        m in bases or f"model.{m}" in bases) else None
    rt.add(lora.Adapter("c", Path("c"), "peft", "", [], "0", saved))
    rt.add(lora.Adapter("t", Path("t"), "peft", "", terms, "1"))
    qsite = rt.layout.by_id[id(q)].index
    assert rt.adapters["c"].copies[qsite].cols.tolist() == [3, 17]
    emb_site = rt.layout.by_id[id(model.lora_embed)].index
    assert torch.nonzero(rt.adapters["c"].copies[emb_site].cols >= 0).flatten().tolist() == [7, 64]
    rt._to_host("c")
    rt._to_gpu("c")
    mixes = [(("c", 1.0),), (("c", 0.5),), (("c", 1.0), ("t", 1.0)), (("t", 1.0),)]
    for s, m in enumerate(mixes):
        rt.write(s, m)
    assert rt.copies_in([mixes[0]]) and not rt.copies_in([mixes[3], ()])
    slots = [0, -1, 1, 2, 3, 0]
    rows = len(slots)
    st = rt.eager_step(slots)
    x = half(rows, hidden, seed=60)
    xq = x[:, 16:48].contiguous()
    ids = torch.tensor([7, 7, 64, 3, 64, 40], device=DEV)
    with rt.run(st):
        logits = torch.randn(rows, experts + 1, generator=gen(61), device=DEV)
        lg0 = logits.clone()
        mlp.lora_router.add_terms(x, logits)
        yq = half(rows, 32, seed=62)
        yq0 = yq.clone()
        mlp.q.add_terms(xq, yq)
        emb = half(rows, hidden, seed=63)
        emb0 = emb.clone()
        rt.embed_terms(model.lora_embed, ids, emb)
        out = torch.randn(rows, span[1] - span[0], generator=gen(64), device=DEV)
        out0 = out.clone()
        rt.head_terms(model.lora_head, x, out, 0)
    torch.cuda.synchronize()
    w = [1.0, 0.0, 0.5, 1.0, 0.0, 1.0]
    xd = x.double().cpu()
    gate = saved[0].weight.double()
    qv = saved[1].weight[:, 16:48].half().double()
    hv, hb = saved[3].weight[span[0]:span[1]].half().double(), saved[3].bias[span[0]:span[1]].double()
    for t in range(rows):
        c = w[t]
        ref = (1 - c) * lg0[t, :experts].double().cpu() + c * (xd[t] @ gate.T)
        assert torch.allclose(logits[t, :experts].double().cpu(), ref, rtol=1e-5, atol=1e-5)
        assert torch.equal(logits[t, experts], lg0[t, experts])
        refq = yq0[t].double().cpu()
        for j in (3, 17):
            refq[j] = (1 - c) * refq[j] + c * float(xq[t].double().cpu() @ qv[j])
        assert torch.allclose(yq[t].double().cpu(), refq, rtol=2e-3, atol=2e-3)
        keep = [j for j in range(32) if j not in (3, 17)]
        assert torch.equal(yq[t, keep], yq0[t, keep])
        tok = int(ids[t])
        erow = (1 - c) * emb0[t].double().cpu() + c * copy_emb[tok].half().double() if tok in (7, 64) else \
            emb0[t].double().cpu()
        assert torch.allclose(emb[t].double().cpu(), erow, rtol=2e-3, atol=2e-3)
        href = (1 - c) * out0[t].double().cpu() + c * (xd[t] @ hv.T + hb)
        if slots[t] in (2, 3):
            href += 0.75 * (xd[t] @ terms[0].a.half().double().T) @ terms[0].b.half().double()[span[0]:span[1]].T
        assert torch.allclose(out[t].double().cpu(), href, rtol=1e-4, atol=1e-4)
    assert torch.equal(emb[0], copy_emb[7].half().to(DEV)) and torch.equal(emb[5], emb0[5])
    for t in (1, 4):
        for got, before in ((logits, lg0), (yq, yq0), (emb, emb0)):
            assert torch.equal(got[t], before[t])
    assert torch.equal(out[1], out0[1])
    graph = rt.graph_step(st.entries, st.rows, rows)
    assert graph.copy is None
    with pytest.raises(lora.AdapterRefused, match="the model has no module layers.0.mlp.experts"):
        rt.add(lora.Adapter("x", Path("x"), "peft", "", [], "2",
                            [lora.SavedWeight("layers.0.mlp.experts", "linear", rn(4, hidden), None, "x")]))
    with pytest.raises(lora.AdapterRefused, match="has 100 tokens, but the model's vocabulary has 96"):
        rt.add(lora.Adapter("v", Path("v"), "peft", "", [], "3",
                            [lora.SavedWeight("embed_tokens", "embedding", rn(100, hidden), None, "v")]))


def test_terms_of_ranks_above_one_part():
    """A term of rank 300 (above lora_mix.PART_RANK) on a projection of two sources becomes two parts per source (256
    and 44 ranks), the slot layout grows to hold LORA_STACK x those parts, and the step adds the term's product as
    the FP64 reference does; a stack with a plain adapter of rank 8 on the same projection adds both."""
    from seventy import lora_runtime
    from seventy.model.layers import LoraSite

    hidden = 64
    model, _ = _term_model(hidden, 96, (0, 96), 4)
    q = LoraSite()
    q.row_map = [("model.layers.0.self_attn.q_proj", 0, 24, 0), ("model.layers.0.self_attn.k_proj", 0, 8, 24)]
    q.module_rows, q.cols = {"model.layers.0.self_attn.q_proj": 24, "model.layers.0.self_attn.k_proj": 8}, None
    model.q = q
    g = torch.Generator().manual_seed(13)

    def rn(*shape, scale=0.05):
        return torch.randn(*shape, generator=g) * scale

    big = [lora.Term("layers.0.self_attn.q_proj", "linear", "", rn(300, hidden), rn(24, 300), 0.5),
           lora.Term("layers.0.self_attn.k_proj", "linear", "", rn(300, hidden), rn(8, 300), 0.25)]
    small = [lora.Term("layers.0.self_attn.q_proj", "linear", "", rn(8, hidden, scale=0.2), rn(24, 8), 2.0)]
    rt = lora_runtime.LoraRuntime(model, "model.", hidden, DEV)
    site = rt.layout.by_id[id(q)]
    assert site.capacity == lora_mix.LORA_STACK * 2
    rt.add(lora.Adapter("big", Path("big"), "peft", "", big, "0"))
    rt.add(lora.Adapter("small", Path("small"), "peft", "", small, "1"))
    assert [p.rank for p in rt.adapters["big"].parts[site.index]] == [256, 44, 256, 44]
    assert site.capacity == lora_mix.LORA_STACK * 4 and rt.parts.numel() == (
        lora_runtime.SLOTS * rt.layout.stride * kernels.LORA_PART_DTYPE.itemsize)
    rt.write(0, (("big", 1.0),))
    rt.write(1, (("big", 0.5), ("small", 1.0)))
    slots = [0, -1, 1, 0, 1]
    x = half(len(slots), hidden, seed=70)
    y = half(len(slots), 32, seed=71)
    y0 = y.clone()
    with rt.run(rt.eager_step(slots)):
        q.add_terms(x, y)
    torch.cuda.synchronize()

    def h(t):
        return t.half().double()

    xd = x.double().cpu()
    ref = y0.double().cpu()
    for t, s in enumerate(slots):
        if s < 0:
            continue
        w = 1.0 if s == 0 else 0.5
        ref[t, :24] += w * 0.5 * (xd[t] @ h(big[0].a).T) @ h(big[0].b).T
        ref[t, 24:] += w * 0.25 * (xd[t] @ h(big[1].a).T) @ h(big[1].b).T
        if s == 1:
            ref[t, :24] += 2.0 * (xd[t] @ h(small[0].a).T) @ h(small[0].b).T
    assert torch.allclose(y.double().cpu(), ref, rtol=2e-3, atol=2e-3)
    assert torch.equal(y[1], y0[1])


def test_trainable_tokens_replace_their_rows():
    """Trainable tokens (lora.SavedWeight with rows): in the rows of the adapter's requests the embedding of a trained
    token is its new row and the head's logit of a trained token in this rank's span is the new row's product; other
    tokens and other rows keep their bits."""
    from seventy import lora_runtime

    hidden, vocab, span = 64, 96, (32, 96)
    model, _ = _term_model(hidden, vocab, span, 4)
    g = torch.Generator().manual_seed(17)
    new = torch.randn(3, hidden, generator=g) * 0.3
    tokens = torch.tensor([5, 40, 90])
    saved = [lora.SavedWeight("embed_tokens", "embedding", new, None, "k", tokens),
             lora.SavedWeight("lm_head", "head", new, None, "k", tokens)]
    rt = lora_runtime.LoraRuntime(model, "model.", hidden, DEV)
    rt.add(lora.Adapter("tok", Path("tok"), "peft", "", [], "0", saved))
    head = rt.layout.by_id[id(model.lora_head)].index
    assert rt.adapters["tok"].copies[head].cols.tolist() == [8, 58]
    rt.write(0, (("tok", 1.0),))
    slots = [0, -1, 0, 0]
    ids = torch.tensor([5, 5, 7, 90], device=DEV)
    x = half(4, hidden, seed=80)
    with rt.run(rt.eager_step(slots)):
        emb = half(4, hidden, seed=81)
        emb0 = emb.clone()
        rt.embed_terms(model.lora_embed, ids, emb)
        out = torch.randn(4, span[1] - span[0], generator=gen(82), device=DEV)
        out0 = out.clone()
        rt.head_terms(model.lora_head, x, out, 0)
    torch.cuda.synchronize()
    assert torch.equal(emb[0], new[0].half().to(DEV)) and torch.equal(emb[3], new[2].half().to(DEV))
    assert torch.equal(emb[1], emb0[1]) and torch.equal(emb[2], emb0[2])
    for t in (0, 2, 3):
        want = x[t].double().cpu() @ new[[1, 2]].half().double().T
        assert torch.allclose(out[t, [8, 58]].double().cpu(), want, rtol=1e-4, atol=1e-4)
        keep = [c for c in range(64) if c not in (8, 58)]
        assert torch.equal(out[t, keep], out0[t, keep])
    assert torch.equal(out[1], out0[1])


def test_biases_and_two_copies_on_one_projection():
    """On a projection of two sources: the scaled bias of lora_B (Term.bias) and a trained bias (a SavedWeight
    without a weight, less the base bias) add to the rows of their adapters' requests with the mix weight, after
    LoRA terms of the same adapter; whole copies of both sources of one adapter replace both column ranges; rows
    without these adapters keep their bits."""
    from seventy import lora_runtime
    from seventy.model.layers import LoraSite

    hidden = 64
    model, _ = _term_model(hidden, 96, (0, 96), 4)
    q = LoraSite()
    q.row_map = [("model.layers.0.self_attn.q_proj", 0, 24, 0), ("model.layers.0.self_attn.k_proj", 0, 8, 24)]
    q.module_rows, q.cols = {"model.layers.0.self_attn.q_proj": 24, "model.layers.0.self_attn.k_proj": 8}, None
    model.q = q
    g = torch.Generator().manual_seed(21)

    def rn(*shape, scale=0.2):
        return torch.randn(*shape, generator=g) * scale

    term = lora.Term("layers.0.self_attn.q_proj", "linear", "", rn(4, hidden), rn(24, 4), 2.0, bias=rn(24))
    trained, base_k = rn(8), rn(8)
    rt = lora_runtime.LoraRuntime(model, "model.", hidden, DEV)
    rt.base_weight = lambda m, a, b, what="weight": base_k[a:b] if (m.removeprefix("model."), what) == (
        "layers.0.self_attn.k_proj", "bias") else None
    rt.add(lora.Adapter("b", Path("b"), "peft", "", [term], "0",
                        [lora.SavedWeight("layers.0.self_attn.k_proj", "linear", None, trained, "kb")]))
    copies = [lora.SavedWeight("layers.0.self_attn.q_proj", "linear", rn(24, hidden), None, "q"),
              lora.SavedWeight("layers.0.self_attn.k_proj", "linear", rn(8, hidden), None, "k")]
    rt.add(lora.Adapter("c", Path("c"), "peft", "", [], "1", copies))
    site = rt.layout.by_id[id(q)].index
    assert rt.adapters["c"].copies[site].cols.tolist() == list(range(32))
    rt.write(0, (("b", 0.5),))
    rt.write(1, (("c", 1.0),))
    slots = [0, -1, 1, 0]
    x = half(4, hidden, seed=90)
    y = half(4, 32, seed=91)
    y0 = y.clone()
    with rt.run(rt.eager_step(slots)):
        q.add_terms(x, y)
    torch.cuda.synchronize()
    xd = x.double().cpu()
    for t in (0, 3):
        ref = y0[t].double().cpu()
        ref[:24] += 0.5 * 2.0 * ((xd[t] @ term.a.half().double().T) @ term.b.half().double().T + term.bias.double())
        ref[24:] += 0.5 * (trained - base_k).double()
        assert torch.allclose(y[t].double().cpu(), ref, rtol=2e-3, atol=2e-3)
    want = xd[2] @ torch.cat([copies[0].weight, copies[1].weight]).half().double().T
    assert torch.allclose(y[2].double().cpu(), want, rtol=2e-3, atol=2e-3)
    assert torch.equal(y[1], y0[1])


def test_looped_models_list_their_decoder_norms():
    """A looped model (a loop adapter) lists the input, post-attention and final norms for copies too: its loop's
    mixers take the copies after their fused norm (Qwen35TextModel._looped, ops.norm_copies)."""
    from seventy.model.qwen3_5 import Qwen35TextModel

    m = object.__new__(Qwen35TextModel)
    m.layers = [SimpleNamespace(input_norm=torch.ones(4), post_norm=torch.ones(4)) for _ in range(2)]
    m.final_norm, m.loop = torch.ones(4), object()
    assert sorted(m.lora_norms()) == ["layers.0.input_layernorm", "layers.0.post_attention_layernorm",
                                      "layers.1.input_layernorm", "layers.1.post_attention_layernorm", "norm"]


def test_norm_copies_take_the_rows_of_their_adapters():
    """Whole copies of RMS norms (lora.SavedWeight of kind norm) on a model's norms (lora_norms: weight and offset):
    in an eager step whose adapters hold them, ops.rms_norm (with and without a residual) and ops.norm_copies (the
    norm of a fused launch: MoE.__call__, Parallel.reduce_norm) give the rows of those requests the norm with the copy
    (plus the model's offset; weight 0.5: half of each), other rows keep their bits; a copy equal to the model's
    weight takes no place; a norm that the model does not list is refused; outside the step nothing changes."""
    from seventy import lora_runtime, ops
    from seventy.model.layers import LoraSite

    hidden = 64
    model, _ = _term_model(hidden, 96, (0, 96), 4)
    g = torch.Generator().manual_seed(31)
    w_in, w_fin = (torch.rand(hidden, generator=g) + 0.5).cuda(), (torch.rand(hidden, generator=g) + 0.5).cuda()
    model.lora_norms = lambda: {"layers.0.input_layernorm": (w_in, 1.0), "norm": (w_fin, 1.0)}
    copy_in = torch.randn(hidden, generator=g) * 0.1
    rt = lora_runtime.LoraRuntime(model, "model.", hidden, DEV)
    rt.add(lora.Adapter("n", Path("n"), "peft", "", [], "0", [
        lora.SavedWeight("layers.0.input_layernorm", "norm", copy_in, None, "a"),
        lora.SavedWeight("norm", "norm", (w_fin - 1.0).cpu(), None, "b")]))
    assert list(rt.adapters["n"].norms) == [id(w_in)] and rt.copies_in([(("n", 1.0),)])
    with pytest.raises(lora.AdapterRefused, match="which this model does not have"):
        rt.add(lora.Adapter("q", Path("q"), "peft", "", [], "1",
                            [lora.SavedWeight("layers.0.self_attn.q_norm", "norm", copy_in, None, "c")]))
    rt.write(0, (("n", 1.0),))
    rt.write(1, (("n", 0.5),))
    slots = [0, -1, 1, 0]
    x, res = half(4, hidden, seed=100), half(4, hidden, seed=101)
    plain, plain_r = ops.rms_norm(x, w_in, 1e-6), ops.rms_norm(x, w_in, 1e-6, res)
    with rt.run(rt.eager_step(slots)):
        out = ops.rms_norm(x, w_in, 1e-6)
        out_r = ops.rms_norm(x, w_in, 1e-6, res)
        fused = plain_r[0].clone()
        ops.norm_copies(w_in, fused, plain_r[1], 1e-6)
        other = ops.rms_norm(x, w_fin, 1e-6)
    torch.cuda.synchronize()
    assert ops.NORM_HOOK is None
    w_copy = (copy_in + 1.0).cuda()
    alone, alone_r = ops.rms_norm(x, w_copy, 1e-6)[0], ops.rms_norm(plain_r[1], w_copy, 1e-6)[0]
    for t, c in ((0, 1.0), (2, 0.5), (3, 1.0)):
        want = (1 - c) * plain[0][t].float() + c * alone[t].float()
        want_r = (1 - c) * plain_r[0][t].float() + c * alone_r[t].float()
        assert torch.equal(out[0][t], want.half()) and torch.equal(out_r[0][t], want_r.half())
        assert torch.equal(fused[t], want_r.half())
    assert torch.equal(out[0][1], plain[0][1]) and torch.equal(out_r[0][1], plain_r[0][1])
    assert torch.equal(out_r[1], plain_r[1]) and torch.equal(fused[1], plain_r[0][1])
    assert torch.equal(other[0], ops.rms_norm(x, w_fin, 1e-6)[0])


def _norm_runtime(norms: dict, copies: dict):
    """A LoRA runtime of a model with the norms {name: (weight, offset)} and one adapter "n" with copies {name: the
    copy's checkpoint weight}; slot 0 holds it at weight 1, slot 1 at weight 0.5."""
    from seventy import lora_runtime

    model, _ = _term_model(64, 96, (0, 96), 4)
    model.lora_norms = lambda: norms
    rt = lora_runtime.LoraRuntime(model, "model.", 64, DEV)
    rt.add(lora.Adapter("n", Path("n"), "peft", "", [], "0",
                        [lora.SavedWeight(k, "norm", v, None, k) for k, v in copies.items()]))
    rt.write(0, (("n", 1.0),))
    rt.write(1, (("n", 0.5),))
    return rt


def test_q_and_k_norm_copies_rerun_the_fused_prep_on_their_rows():
    """Copies of q_norm and k_norm in an eager step (AttentionLayer._norm_copies after attn_prep): the rows of each
    mix take attn_prep with the mix's weights ((1 - w) W + w copy), queries and the keys and values in the cache;
    the plain row keeps the bits of the step's launch in both."""
    from seventy.model.qwen3_5 import AttentionLayer

    g = torch.Generator().manual_seed(41)
    hq, hkv, d, t, nblk, bs = 2, 1, 256, 4, 4, 8
    qkv = (torch.randn(t, (2 * hq + 2 * hkv) * d, generator=g)).half().to(DEV)
    pos = torch.arange(50, 50 + t, dtype=torch.int64, device=DEV).expand(3, t).contiguous()
    inv = (1.0 / (1e7 ** (torch.arange(0, 64, 2).float() / 64))).to(DEV)
    qn, kn = (torch.rand(d, generator=g) + 0.5).to(DEV), (torch.rand(d, generator=g) + 0.5).to(DEV)
    cq, ck = torch.randn(d, generator=g) * 0.3, torch.randn(d, generator=g) * 0.3
    slots = torch.tensor([3, 9, 17, 30], dtype=torch.int32, device=DEV)
    layer = object.__new__(AttentionLayer)
    layer.q_norm, layer.k_norm, layer.inv_freq, layer.section = qn, kn, inv, (11, 11, 10)
    layer.heads, layer.kv_heads, layer.eps, layer.rope_scale = hq, hkv, 1e-6, 1.0
    rt = _norm_runtime({"layers.0.self_attn.q_norm": (qn, 1.0), "layers.0.self_attn.k_norm": (kn, 1.0)},
                       {"layers.0.self_attn.q_norm": cq, "layers.0.self_attn.k_norm": ck})
    step = SimpleNamespace(positions=pos, kv_slots_t=slots)

    def prep(wq, wk, cache):
        return kernels.attn_prep(qkv, wq, wk, pos, inv, (11, 11, 10), slots, cache.k[0], cache.v[0], hq, hkv, 1e-6)

    def fresh():
        return SimpleNamespace(k={0: torch.zeros(nblk, bs, hkv, d, dtype=torch.float16, device=DEV)},
                               v={0: torch.zeros(nblk, bs, hkv, d, dtype=torch.float16, device=DEV)})

    base_c, got_c, one_c, half_c = fresh(), fresh(), fresh(), fresh()
    base = prep(qn, kn, base_c)
    from seventy import ops

    with rt.run(rt.eager_step([0, -1, 1, 0])):
        got = prep(qn, kn, got_c)
        layer._norm_copies(got, qkv, step, got_c, 0, None, None)
    assert ops.NORM_HOOK is None
    one = prep((cq + 1).to(DEV), (ck + 1).to(DEV), one_c)
    half_w = (0.5 * qn + 0.5 * (cq + 1).to(DEV), 0.5 * kn + 0.5 * (ck + 1).to(DEV))
    half_out = prep(*half_w, half_c)
    flat = [c.k[0].view(-1, hkv, d) for c in (got_c, base_c, one_c, half_c)]
    for t_, want, wc in ((0, one, 2), (3, one, 2), (2, half_out, 3), (1, base, 1)):
        assert torch.equal(got[t_], want[t_]), t_
        assert torch.equal(flat[0][slots[t_]], flat[wc][slots[t_]]), t_


@pytest.mark.parametrize("tokens", [1, 40])
def test_gated_deltanet_norm_copies_take_the_rows_of_their_adapters(tokens):
    """Copies of the Gated DeltaNet norm (linear_attn.norm): on the recurrent path (decode, a launch per mix without
    a commit, then the step's launch) and on the prompt path (gated_rms_norm again on the mix's rows) the rows of each
    mix give the layer's output with the mix's weight, the plain sequence keeps its bits, and the states equal one
    plain step's."""
    from seventy.model.qwen3_5 import GatedDeltaNetLayer

    g = torch.Generator().manual_seed(43 + tokens)
    hk, hv, d = 2, 4, 128
    conv_dim = 2 * hk * d + hv * d
    width = conv_dim + hv * d + 2 * hv
    seqs = 3
    t = seqs * tokens
    y = (torch.randn(t, width, generator=g) * 0.5).half().to(DEV)
    norm = (1.0 + torch.randn(d, generator=g) * 0.1).to(DEV)
    copy = torch.randn(d, generator=g) * 0.2

    def layer(w):
        m = object.__new__(GatedDeltaNetLayer)
        m.hk, m.hv, m.dk, m.dv, m.own, m.tiled_out, m.gdn_index = hk, hv, d, d, None, 0, 0
        m.conv_weight = (torch.randn(conv_dim, 4, generator=torch.Generator().manual_seed(1)) * 0.3).to(DEV)
        m.a_log = (torch.randn(hv, generator=torch.Generator().manual_seed(2)) * 0.5).to(DEV)
        m.dt_bias = (torch.randn(hv, generator=torch.Generator().manual_seed(3)) * 0.5).to(DEV)
        m.norm, m.eps, m.sigmoid_gate = w, 1e-6, False
        m.in_proj = lambda x, out=None: y
        m.out_proj = lambda o: o
        return m

    def cache():
        return SimpleNamespace(conv={0: (torch.randn(4, conv_dim, 3, generator=torch.Generator().manual_seed(4)) * 0.5)
                                         .half().to(DEV)},
                               state={0: (torch.randn(4, hv, d, d, generator=torch.Generator().manual_seed(5)) * 0.05)
                                          .to(DEV)})

    def i32(xs):
        return torch.tensor(xs, dtype=torch.int32, device=DEV)

    step = SimpleNamespace(max_query_len=tokens, query_start_t=i32([s * tokens for s in range(seqs + 1)]),
                           context_lens_t=i32([5, 0, 7]), state_slots_t=i32([2, 0, 3]),
                           query_start=[s * tokens for s in range(seqs + 1)], context_lens=[5, 0, 7],
                           state_slots=[2, 0, 3])
    rt = _norm_runtime({"layers.0.linear_attn.norm": (norm, 0.0)}, {"layers.0.linear_attn.norm": copy})
    x = torch.zeros(t, 8, device=DEV)
    runs = {}
    for name, w in (("base", norm), ("one", copy.to(DEV)), ("half", 0.5 * norm + 0.5 * copy.to(DEV))):
        c = cache()
        runs[name] = (layer(w)(x, step, c, 0, None, None), c)
    c = cache()
    slots = [0] * tokens + [-1] * tokens + [1] * tokens
    with rt.run(rt.eager_step(slots)):
        got = layer(norm)(x, step, c, 0, None, None)
    torch.cuda.synchronize()
    for rows, want in ((range(0, tokens), "one"), (range(tokens, 2 * tokens), "base"),
                       (range(2 * tokens, 3 * tokens), "half")):
        rows = list(rows)
        assert torch.equal(got[rows], runs[want][0][rows]), want
    assert torch.equal(c.state[0], runs["base"][1].state[0]) and torch.equal(c.conv[0], runs["base"][1].conv[0])


@pytest.mark.parametrize("rows", [3, 40])
def test_hyper_connection_norm_copies(tmp_path, rows):
    """Copies of a Qwen4 hyper-connection norm (hc_call): the rows of each mix give the hyper-connection's output and
    injection weights with the mix's norm weight (fused kernels up to 8 rows, cuBLAS above), the plain rows keep
    their bits."""
    from safetensors.torch import save_file

    from seventy.checkpoint import Checkpoint
    from seventy.model import qwen4_exp

    hc, hidden, rank = 4, 1024, 64
    g = torch.Generator().manual_seed(51)
    save_file({"m.hc_norm.weight": (torch.randn(hc * hidden, generator=g) * 0.1).bfloat16(),
               "m.input_mix_weight_down.weight": (torch.randn(rank, hc * hidden, generator=g) * 0.01).bfloat16(),
               "m.input_mix_weight_up.weight": (torch.randn(hc * hidden, rank, generator=g) * 0.2).bfloat16(),
               "m.block_inject_weight.weight": (torch.randn(hc, hc * hidden, generator=g) * 0.01).bfloat16()},
              str(tmp_path / "model.safetensors"))
    cfg = SimpleNamespace(exp=SimpleNamespace(hc_count=hc), hidden_size=hidden, rms_norm_eps=1e-6)
    m = qwen4_exp.HyperConnection(cfg, Checkpoint(tmp_path), "m", torch.float16, DEV)
    copy = torch.randn(hc * hidden, generator=g) * 0.2
    rt = _norm_runtime({"layers.0.attn_hyper_connection.hc_norm": (m.norm, 1.0)},
                       {"layers.0.attn_hyper_connection.hc_norm": copy})
    h = torch.randn(rows, hc * hidden, generator=g).to(DEV)
    slots = [(0, -1, 1)[r % 3] for r in range(rows)]
    base = m(h)
    with rt.run(rt.eager_step(slots)):
        got = qwen4_exp.hc_call(m, h)
    for c, mix in ((1.0, 0), (0.5, 1)):
        rows_c = torch.tensor([r for r in range(rows) if slots[r] == mix], device=DEV)
        saved, m.norm = m.norm, (1 - c) * m.norm + c * (copy + 1.0).to(DEV)
        want = m(h.index_select(0, rows_c))
        m.norm = saved
        assert torch.equal(got[0][rows_c], want[0]) and torch.equal(got[1][rows_c], want[1])
    plain = torch.tensor([r for r in range(rows) if slots[r] < 0], device=DEV)
    assert torch.equal(got[0][plain], base[0][plain]) and torch.equal(got[1][plain], base[1][plain])


def test_nano_and_inkling_norm_copies():
    """Copies of Mistral 5 Nano's read norms (_read_copies: the read again from the updated streams with the mix's
    weight), of its latent MoE norm (LatentMoE._norm_copies) and of Inkling 2's embedding norm (_embed_norm): the
    rows of each mix give the norm with the mix's weight, the plain rows keep their bits."""
    from seventy.model.inkling2 import Inkling2TextModel
    from seventy.model.latent_moe import LatentMoE
    from seventy.model.nemochonk import NemoChonkTextModel
    from seventy.ops import inkling_model as ik
    from seventy.ops import latent_moe as lm
    from seventy.ops.nano_streams import nano_streams

    g = torch.Generator().manual_seed(61)
    hidden, t = 256, 5
    read_w, latent_w, embed_w = ((1 + torch.randn(hidden, generator=g) * 0.1).to(DEV) for _ in range(3))
    names = ("layers.0.attention_norm", "layers.0.routed_expert_norm", "embed_norm")
    copies = {n: torch.randn(hidden, generator=g) * 0.2 for n in names}
    rt = _norm_runtime({"layers.0.attention_norm": (read_w, 0.0), "layers.0.routed_expert_norm": (latent_w, 0.0),
                        "embed_norm": (embed_w, 0.0)}, copies)
    nano = object.__new__(NemoChonkTextModel)
    nano.cfg, nano.dtype, nano.par = SimpleNamespace(rms_norm_eps=1e-5), torch.float16, SimpleNamespace(size=1)
    moe = object.__new__(LatentMoE)
    moe.norm, moe.top_k, moe.spec = latent_w, 2, SimpleNamespace(eps=1e-5)
    ink = object.__new__(Inkling2TextModel)
    ink.fast, ink.ic, ink.embed_norm = True, SimpleNamespace(rms_norm_eps=1e-5), embed_w
    streams = torch.randn(t, 3, hidden, generator=g).to(DEV)
    factors = torch.tensor([0.5, 0.3, 0.2], device=DEV)
    sums = torch.randn(t, hidden, generator=g).to(DEV)
    raw = torch.randn(t, hidden, generator=g).to(DEV)
    slots = [0, -1, 1, 0, -1]
    with rt.run(rt.eager_step(slots)):
        read = nano.streams_op(streams.clone(), None, [(factors, read_w)])[0]
        latent = moe.normalize(sums)
        embed = ink._embed_norm(raw)

    def eff(name, w, c):
        return (1 - c) * w + c * copies[name].to(DEV)

    for r, c in ((0, 1.0), (2, 0.5), (3, 1.0)):
        w = eff("layers.0.attention_norm", read_w, c)
        want = nano_streams(streams[r:r + 1].clone(), None, None, None, [(factors, w)], 1e-5)[0][0]
        assert torch.equal(read[r], want)
        w = eff("layers.0.routed_expert_norm", latent_w, c)
        assert torch.equal(latent[r], lm.moe_latent_norm(None, None, 2, 0, 0, w, 1e-5, sums=sums[r:r + 1])[0])
        w = eff("embed_norm", embed_w, c)
        assert torch.equal(embed[r], ik.rms(raw[r:r + 1], f32=(1e-5, w))[0][0])
    for r in (1, 4):
        assert torch.equal(read[r], nano_streams(streams[r:r + 1].clone(), None, None, None, [(factors, read_w)],
                                                 1e-5)[0][0])
        assert torch.equal(latent[r], lm.moe_latent_norm(None, None, 2, 0, 0, latent_w, 1e-5, sums=sums[r:r + 1])[0])
        assert torch.equal(embed[r], ik.rms(raw[r:r + 1], f32=(1e-5, embed_w))[0][0])


def test_norm_tables_count_against_the_adapter_memory(monkeypatch):
    """The norm tables of copies of norms that layers apply per mix (65 FP32 rows each, made at first use) count
    against the adapter memory from the load: LoraRuntime.norm_table_bytes, room, spare and fits leave them out of
    the budget, copies of norms that apply to the norm's output (lora_output_norms) take none, a load whose tables do
    not fit beside its parts is refused and leaves nothing, and an unload frees them."""
    from seventy import families, lora_runtime

    model, _ = _term_model(64, 96, (0, 96), 4)
    w_out, w_q = (torch.rand(64, generator=gen(221), device=DEV) + 0.5 for _ in range(2))
    model.lora_norms = lambda: {"layers.0.input_layernorm": (w_out, 0.0), "layers.0.self_attn.q_norm": (w_q, 0.0)}
    model.lora_output_norms = lambda: ["layers.0.input_layernorm"]
    adapters = {n: lora.Adapter(n, Path(n), "peft", "", [], n, [lora.SavedWeight(
        m, "norm", torch.randn(64, generator=torch.Generator().manual_seed(i)), None, n) for m in mods])
        for i, (n, mods) in enumerate((("o", ["layers.0.input_layernorm"]),
                                       ("q", ["layers.0.input_layernorm", "layers.0.self_attn.q_norm"])))}
    monkeypatch.setattr(lora, "read", lambda path, family, raw, name=None: adapters[name])
    monkeypatch.setattr(families, "folder_config", lambda path: {})
    monkeypatch.setattr(families, "for_raw", lambda raw: None)
    table = 4 * 65 * 64
    rt = lora_runtime.LoraRuntime(model, "model.", 64, DEV, budget=table + 100)
    lora_runtime.load(rt, "/path/to/model", "o", "/path/to/o")
    assert rt.norm_table_bytes() == 0 and rt.spare() == rt.budget
    lora_runtime.load(rt, "/path/to/model", "q", "/path/to/q")
    assert rt.norm_table_bytes() == table and rt.room() == rt.budget - table and rt.spare() == 100
    assert rt.fits([(("q", 1.0),)])
    rt.write(0, (("q", 0.5),))
    with rt.run(rt.eager_step([0])):
        groups = rt.norm_groups((w_q,))
    assert len(groups) == 1 and rt.norm_table_bytes() == sum(t.numel() * 4 for _, t in rt.norm_tables.values())
    rt.remove("q")
    assert rt.norm_table_bytes() == 0 and not rt.norm_tables and rt.spare() == rt.budget
    rt.budget = table - 1
    with pytest.raises(lora.AdapterRefused, match="needs .* MiB of GPU memory"):
        lora_runtime.load(rt, "/path/to/model", "q", "/path/to/q")
    assert "q" not in rt.adapters and rt.norm_table_bytes() == 0

def _lane_runtime(norms: dict, copies: dict):
    """_norm_runtime (adapter "n": slot 0 at weight 1, slot 1 at weight 0.5), and adapter "o" in slot 2 at weight 1
    with a copy of the norm "other", which only the other site (a row-wise product x * weight, its rows of each lane
    from norm_groups) applies: in a step, the rows of slot 2 take norm lanes with the model's weights at the sites
    under test. Returns (runtime, other site)."""
    from seventy import ops

    other = (torch.rand(64, generator=gen(97), device=DEV) + 0.5)
    rt = _norm_runtime(dict(norms, other=(other, 0.0)), copies)
    rt.add(lora.Adapter("o", Path("o"), "peft", "", [], "9",
                        [lora.SavedWeight("other", "norm", other.cpu() + 0.25, None, "o")]))
    rt.write(2, (("o", 1.0),))

    def other_site(x):
        out = x * other
        for rows, (w,) in (ops.NORM_HOOK.norm_groups((other,)) if ops.NORM_HOOK is not None else ()):
            out[rows] = x.index_select(0, rows) * w
        return out

    return rt, other_site


def _lanes_against_eager(rt, seqs: int, body, slot_sets: list, per_seq: int = 1) -> None:
    """Capture body (no arguments, outputs {name: tensor}; it resets every state that it changes) in a copy graph step
    of seqs sequences of per_seq rows without norm lanes, then with each lane count of rt.lane_counts(seqs). For each
    list of sequence slots of slot_sets: the replay of the graph that the step takes (LoraRuntime.lanes_for; its
    outputs poisoned with NaN first) gives the eager step's outputs bit for bit, and the graph without lanes does not
    for at least one list (it leaves out the norm copies of the sites)."""
    total = seqs * per_seq
    entries = torch.zeros(seqs, 4, dtype=torch.int32, device=DEV)
    rows = torch.zeros(total, dtype=torch.int32, device=DEV)
    slot = torch.full((total,), -1, dtype=torch.int32, device=DEV)
    lanes = torch.full((seqs,), rt.BASE_ROW, dtype=torch.int32, device=DEV)
    graphs = {}

    def capture(g):
        tables = rt.graph_step(entries, rows, seqs, total, row_slot=slot, lanes=lanes[:g] if g else None)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), rt.run(tables):
            body()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), rt.run(tables):
            graphs[g] = (graph, body())

    capture(0)
    counts = rt.lane_counts(seqs)
    assert counts and counts[0] == 1 and counts[-1] == min(seqs, 64)
    for g in counts:
        capture(g)
    rt.mark_copy_graphs("decode")

    def replay(g, row_slots):
        slot.copy_(torch.tensor(row_slots, dtype=torch.int32))
        graph, out = graphs[g]
        for t in out.values():
            if t.is_floating_point():
                t.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        return {k: v.clone() for k, v in out.items()}

    differs = False
    for seq_slots in slot_sets:
        row_slots = [s for s in seq_slots for _ in range(per_seq)]
        g, lane_slots = rt.lanes_for(row_slots, counts)
        lane_slots_of_step = {s for s in seq_slots if s >= 0 and rt.slot_lane[s]}
        assert g == (next(c for c in counts if c >= len(lane_slots_of_step)) if lane_slots_of_step else 0), seq_slots
        lanes[:g].copy_(torch.tensor(lane_slots, dtype=torch.int32))
        got = replay(g, row_slots)
        with rt.run(rt.eager_step(row_slots)):
            want = {k: v.clone() for k, v in body().items()}
        torch.cuda.synchronize()
        for k in want:
            assert torch.equal(got[k], want[k]), (k, seq_slots)
        plain = replay(0, row_slots)
        differs |= any(not torch.equal(plain[k], want[k]) for k in want)
    assert differs


SLOT_SETS = [[0, -1, 1, 0], [2, 0, -1, 2], [1, 1, 1, 1], [0, 1, 2, -1], [-1, -1, 2, -1]]
"""Sequence slots of the lane tests: two mixes with copies, a mix whose copy is of another site's norm (slot 2),
one mix, three mixes (four lanes, one of them again), and slot 2 alone."""


def test_q_and_k_norm_copies_in_the_copy_graphs():
    """Copies of q_norm and k_norm (AttentionLayer._norm_copies after attn_prep) inside a copy graph with norm lanes:
    the queries and the keys and values in the cache of every row have the eager step's bits."""
    from seventy import ops
    from seventy.model.qwen3_5 import AttentionLayer

    g = torch.Generator().manual_seed(141)
    hq, hkv, d, t, nblk, bs = 2, 1, 256, 4, 4, 8
    qkv = (torch.randn(t, (2 * hq + 2 * hkv) * d, generator=g)).half().to(DEV)
    pos = torch.arange(50, 50 + t, dtype=torch.int64, device=DEV).expand(3, t).contiguous()
    inv = (1.0 / (1e7 ** (torch.arange(0, 64, 2).float() / 64))).to(DEV)
    qn, kn = (torch.rand(d, generator=g) + 0.5).to(DEV), (torch.rand(d, generator=g) + 0.5).to(DEV)
    cq, ck = torch.randn(d, generator=g) * 0.3, torch.randn(d, generator=g) * 0.3
    slots = torch.tensor([3, 9, 17, 30], dtype=torch.int32, device=DEV)
    layer = object.__new__(AttentionLayer)
    layer.q_norm, layer.k_norm, layer.inv_freq, layer.section = qn, kn, inv, (11, 11, 10)
    layer.heads, layer.kv_heads, layer.eps, layer.rope_scale = hq, hkv, 1e-6, 1.0
    rt, other_site = _lane_runtime({"layers.0.self_attn.q_norm": (qn, 1.0), "layers.0.self_attn.k_norm": (kn, 1.0)},
                                   {"layers.0.self_attn.q_norm": cq, "layers.0.self_attn.k_norm": ck})
    step = SimpleNamespace(positions=pos, kv_slots_t=slots)
    cache = SimpleNamespace(k={0: torch.zeros(nblk, bs, hkv, d, dtype=torch.float16, device=DEV)},
                            v={0: torch.zeros(nblk, bs, hkv, d, dtype=torch.float16, device=DEV)})
    xo = torch.randn(t, 64, generator=g).to(DEV)

    def body():
        cache.k[0].zero_()
        cache.v[0].zero_()
        q = kernels.attn_prep(qkv, qn, kn, pos, inv, (11, 11, 10), slots, cache.k[0], cache.v[0], hq, hkv, 1e-6)
        if ops.NORM_HOOK is not None:
            layer._norm_copies(q, qkv, step, cache, 0, None, None)
        return {"q": q, "k": cache.k[0], "v": cache.v[0], "other": other_site(xo)}

    _lanes_against_eager(rt, t, body, SLOT_SETS)


@pytest.mark.parametrize("tokens", [1, 3])
def test_gated_deltanet_norm_copies_in_the_copy_graphs(tokens):
    """Copies of the Gated DeltaNet norm inside a copy graph with norm lanes (the recurrent path: a launch per lane
    without a commit, then the step's launch; tokens 3: the verify rows of a speculative step, one mix per
    sequence): the output of every row and the states have the eager step's bits."""
    from seventy.model.qwen3_5 import GatedDeltaNetLayer

    g = torch.Generator().manual_seed(143 + tokens)
    hk, hv, d, seqs = 2, 4, 128, 4
    conv_dim = 2 * hk * d + hv * d
    width = conv_dim + hv * d + 2 * hv
    t = seqs * tokens
    y = (torch.randn(t, width, generator=g) * 0.5).half().to(DEV)
    norm = (1.0 + torch.randn(d, generator=g) * 0.1).to(DEV)
    copy = torch.randn(d, generator=g) * 0.2
    m = object.__new__(GatedDeltaNetLayer)
    m.hk, m.hv, m.dk, m.dv, m.own, m.tiled_out, m.gdn_index = hk, hv, d, d, None, 0, 0
    m.conv_weight = (torch.randn(conv_dim, 4, generator=g) * 0.3).to(DEV)
    m.a_log = (torch.randn(hv, generator=g) * 0.5).to(DEV)
    m.dt_bias = (torch.randn(hv, generator=g) * 0.5).to(DEV)
    m.norm, m.eps, m.sigmoid_gate = norm, 1e-6, False
    m.in_proj = lambda x, out=None: y
    m.out_proj = lambda o: o
    conv0 = (torch.randn(5, conv_dim, 3, generator=g) * 0.5).half().to(DEV)
    state0 = (torch.randn(5, hv, d, d, generator=g) * 0.05).to(DEV)
    cache = SimpleNamespace(conv={0: conv0.clone()}, state={0: state0.clone()})

    def i32(xs):
        return torch.tensor(xs, dtype=torch.int32, device=DEV)

    step = SimpleNamespace(max_query_len=tokens, query_start_t=i32([s * tokens for s in range(seqs + 1)]),
                           context_lens_t=i32([5, 0, 7, 2]), state_slots_t=i32([2, 0, 3, 4]),
                           query_start=[s * tokens for s in range(seqs + 1)], context_lens=[5, 0, 7, 2],
                           state_slots=[2, 0, 3, 4])
    rt, other_site = _lane_runtime({"layers.0.linear_attn.norm": (norm, 0.0)}, {"layers.0.linear_attn.norm": copy})
    x = torch.zeros(t, 8, device=DEV)
    xo = torch.randn(t, 64, generator=g).to(DEV)

    def body():
        cache.conv[0].copy_(conv0)
        cache.state[0].copy_(state0)
        out = m(x, step, cache, 0, None, None)
        return {"out": out, "state": cache.state[0], "conv": cache.conv[0], "other": other_site(xo)}

    _lanes_against_eager(rt, seqs, body, SLOT_SETS, per_seq=tokens)


def test_hyper_connection_norm_copies_in_the_copy_graphs(tmp_path):
    """Copies of a Qwen4 hyper-connection norm (hc_call) inside a copy graph with norm lanes: the output and the
    injection weights of every row have the eager step's bits."""
    from safetensors.torch import save_file

    from seventy.checkpoint import Checkpoint
    from seventy.model import qwen4_exp

    hc, hidden, rank, rows = 4, 1024, 64, 6
    g = torch.Generator().manual_seed(151)
    save_file({"m.hc_norm.weight": (torch.randn(hc * hidden, generator=g) * 0.1).bfloat16(),
               "m.input_mix_weight_down.weight": (torch.randn(rank, hc * hidden, generator=g) * 0.01).bfloat16(),
               "m.input_mix_weight_up.weight": (torch.randn(hc * hidden, rank, generator=g) * 0.2).bfloat16(),
               "m.block_inject_weight.weight": (torch.randn(hc, hc * hidden, generator=g) * 0.01).bfloat16()},
              str(tmp_path / "model.safetensors"))
    cfg = SimpleNamespace(exp=SimpleNamespace(hc_count=hc), hidden_size=hidden, rms_norm_eps=1e-6)
    m = qwen4_exp.HyperConnection(cfg, Checkpoint(tmp_path), "m", torch.float16, DEV)
    copy = torch.randn(hc * hidden, generator=g) * 0.2
    rt, other_site = _lane_runtime({"layers.0.attn_hyper_connection.hc_norm": (m.norm, 1.0)},
                                   {"layers.0.attn_hyper_connection.hc_norm": copy})
    h = torch.randn(rows, hc * hidden, generator=g).to(DEV)
    xo = torch.randn(rows, 64, generator=g).to(DEV)

    def body():
        x, inject = qwen4_exp.hc_call(m, h)
        return {"x": x, "inject": inject, "other": other_site(xo)}

    _lanes_against_eager(rt, rows, body, [s + [-1, 0] for s in SLOT_SETS])


def test_nano_and_inkling_norm_copies_in_the_copy_graphs():
    """Copies of Mistral 5 Nano's read norms (_read_copies), of its latent MoE norm (LatentMoE.normalize) and of
    Inkling 2's embedding norm (_embed_norm) inside a copy graph with norm lanes: every row has the eager step's
    bits."""
    from seventy.model.inkling2 import Inkling2TextModel
    from seventy.model.latent_moe import LatentMoE
    from seventy.model.nemochonk import NemoChonkTextModel

    g = torch.Generator().manual_seed(161)
    hidden, t = 256, 4
    read_w, latent_w, embed_w = ((1 + torch.randn(hidden, generator=g) * 0.1).to(DEV) for _ in range(3))
    names = ("layers.0.attention_norm", "layers.0.routed_expert_norm", "embed_norm")
    copies = {n: torch.randn(hidden, generator=g) * 0.2 for n in names}
    rt, other_site = _lane_runtime({"layers.0.attention_norm": (read_w, 0.0),
                                    "layers.0.routed_expert_norm": (latent_w, 0.0), "embed_norm": (embed_w, 0.0)},
                                   copies)
    nano = object.__new__(NemoChonkTextModel)
    nano.cfg, nano.dtype, nano.par = SimpleNamespace(rms_norm_eps=1e-5), torch.float16, SimpleNamespace(size=1)
    moe = object.__new__(LatentMoE)
    moe.norm, moe.top_k, moe.spec = latent_w, 2, SimpleNamespace(eps=1e-5)
    ink = object.__new__(Inkling2TextModel)
    ink.fast, ink.ic, ink.embed_norm = True, SimpleNamespace(rms_norm_eps=1e-5), embed_w
    streams0 = torch.randn(t, 3, hidden, generator=g).to(DEV)
    streams = streams0.clone()
    factors = torch.tensor([0.5, 0.3, 0.2], device=DEV)
    sums = torch.randn(t, hidden, generator=g).to(DEV)
    raw = torch.randn(t, hidden, generator=g).to(DEV)
    xo = torch.randn(t, 64, generator=g).to(DEV)

    def body():
        streams.copy_(streams0)
        read = nano.streams_op(streams, None, [(factors, read_w)])[0]
        return {"read": read, "latent": moe.normalize(sums), "embed": ink._embed_norm(raw), "other": other_site(xo)}

    _lanes_against_eager(rt, t, body, SLOT_SETS)


def _qsa_pool_inputs(seqs: int, seed: int):
    """Inputs of kernels.qsa_pool for seqs decode rows that each complete a pooled block (compress 4, blocks of 16,
    rings of 8 keys): (pooled, raw, ring, state slots, positions, block tables, query starts, context lengths,
    inv_freq) on the GPU."""
    g = torch.Generator().manual_seed(seed)
    c, bs, nblk = 4, 16, 2 * seqs + 1
    ctx = [4 * (k + 1) - 1 + 4 * (k % 3) for k in range(seqs)]
    tables = torch.tensor([[2 * k + 1, 2 * k + 2] for k in range(seqs)], dtype=torch.int32)
    return (torch.zeros(nblk * bs // c, 128, dtype=torch.float16, device=DEV),
            (torch.randn(seqs, 128, generator=g) * 2).half().to(DEV),
            (torch.randn(seqs + 1, 8, 128, generator=g) * 2).half().to(DEV),
            torch.arange(1, seqs + 1, dtype=torch.int32, device=DEV),
            torch.randint(0, 500, (nblk * bs * 3,), generator=g, dtype=torch.int32).to(DEV),
            tables.to(DEV), torch.arange(seqs + 1, dtype=torch.int32, device=DEV),
            torch.tensor(ctx, dtype=torch.int32, device=DEV),
            (1.0 / (1e4 ** (torch.arange(0, 64, 2).float() / 64))).to(DEV))


def test_qsa_pool_takes_a_key_norm_per_row():
    """kernels.qsa_pool with norm_rows (seventy_qsa_pool_rows: a table of key norm weights and a table row per
    token) gives each token's pooled key the bits of a launch with its row as the weight, and the rings the bits of
    any launch."""
    seqs = 5
    g = torch.Generator().manual_seed(171)
    table = (torch.rand(3, 128, generator=g) + 0.5).to(DEV)
    idx = [2, 0, 1, 2, 1]
    tabs, lens = _qsa_pool_inputs(seqs, 172)[5], _qsa_pool_inputs(seqs, 172)[7]

    def run(weight, norm_rows=None):
        pooled, raw, ring, slots, pos, tabs_, starts, lens_, inv = _qsa_pool_inputs(seqs, 172)
        kernels.qsa_pool(pooled, raw, ring, slots, pos, tabs_, starts, lens_, seqs, weight, inv, (11, 11, 10), 64, 4,
                         16, 1e-6, norm_rows=norm_rows)
        torch.cuda.synchronize()
        return pooled, ring

    got, got_ring = run(table, torch.tensor(idx, dtype=torch.int32, device=DEV))
    for r in range(3):
        want, want_ring = run(table[r])
        assert torch.equal(got_ring, want_ring)
        rows = []
        for t in range(seqs):
            j0 = int(lens[t]) + 1 - 4
            if idx[t] == r:
                rows.append(int(tabs[t, j0 // 16]) * 4 + (j0 % 16) // 4)
        assert rows and want[rows].abs().sum() > 0 and torch.equal(got[rows], want[rows]), r


def test_indexer_key_norm_copies_in_the_copy_graphs():
    """Copies of the Qwen4 indexer's key norm through LoraRuntime.row_norms and qsa_pool's per-row weights (as
    ExpAttention._kernels runs them) inside a copy graph with norm lanes: the pooled keys and the rings have the
    eager step's bits."""
    from seventy import ops

    seqs = 4
    g = torch.Generator().manual_seed(181)
    kn = (torch.rand(128, generator=g) + 0.5).to(DEV)
    rt, other_site = _lane_runtime({"layers.0.self_attn.indexer.k_layernorm": (kn, 0.0)},
                                   {"layers.0.self_attn.indexer.k_layernorm": torch.randn(128, generator=g) * 0.3})
    pooled0, raw, ring0, slots, pos, tabs, starts, lens, inv = _qsa_pool_inputs(seqs, 182)
    pooled, ring = pooled0.clone(), ring0.clone()
    xo = torch.randn(seqs, 64, generator=g).to(DEV)

    def body():
        pooled.copy_(pooled0)
        ring.copy_(ring0)
        rows = ops.NORM_HOOK.row_norms(kn) if ops.NORM_HOOK is not None else None
        kernels.qsa_pool(pooled, raw, ring, slots, pos, tabs, starts, lens, seqs, kn if rows is None else rows[0],
                         inv, (11, 11, 10), 64, 4, 16, 1e-6, norm_rows=None if rows is None else rows[1])
        return {"pooled": pooled, "ring": ring, "other": other_site(xo)}

    _lanes_against_eager(rt, seqs, body, SLOT_SETS)


def test_indexer_query_norm_copies_in_the_copy_graphs():
    """Copies of the Qwen4 indexer's query norm (Indexer.query_copies after prep, as ExpAttention._kernels runs
    them) inside a copy graph with norm lanes: the queries of every row have the eager step's bits."""
    from seventy import ops
    from seventy.model.qwen4_exp import Indexer

    g = torch.Generator().manual_seed(191)
    heads, hidden, t = 2, 128, 4
    ind = object.__new__(Indexer)
    w16 = (torch.randn((heads + 1) * 128, hidden, generator=g) * 0.05).half().to(DEV)
    ind.heads, ind.dim, ind.eps, ind.scale = heads, 128, 1e-6, 1.0
    ind.proj16, ind.proj = kernels.DenseWeight(w16), SimpleNamespace(dense=w16)
    ind.q_norm = (torch.rand(128, generator=g) + 0.5).to(DEV)
    rt, other_site = _lane_runtime({"layers.0.self_attn.indexer.q_layernorm": (ind.q_norm, 0.0)},
                                   {"layers.0.self_attn.indexer.q_layernorm": torch.randn(128, generator=g) * 0.3})
    x = torch.randn(t, hidden, generator=g).half().to(DEV)
    cos, sin = torch.rand(t, 32, generator=g).to(DEV), torch.rand(t, 32, generator=g).to(DEV)
    xo = torch.randn(t, 64, generator=g).to(DEV)

    def body():
        iq, raw = ind.prep(x, cos, sin)
        if ops.NORM_HOOK is not None:
            ind.query_copies(iq, x, cos, sin)
        return {"iq": iq, "raw": raw, "other": other_site(xo)}

    _lanes_against_eager(rt, t, body, SLOT_SETS)


def test_ple_norm_copies_in_the_copy_graphs():
    """Copies of the three norms of a Qwen4 PLE block (PLE.gates with PLE.norm_groups, as PLE._gpu_call runs them)
    inside a copy graph with norm lanes: the gated and normed values of every row have the eager step's bits."""
    from seventy.model.qwen4_exp import PLE

    g = torch.Generator().manual_seed(193)
    hc, hidden, t = 4, 256, 4
    m = object.__new__(PLE)
    m.hc, m.eps = hc, 1e-6
    m.norm_key, m.norm_query, m.norm_conv = ((torch.rand(hc * hidden, generator=g) + 0.5).to(DEV) for _ in range(3))
    names = ("layers.0.ple.norm_key", "layers.0.ple.norm_query", "layers.0.ple.norm_conv")
    rt, other_site = _lane_runtime(dict(zip(names, ((m.norm_key, 0.0), (m.norm_query, 0.0), (m.norm_conv, 0.0)))),
                                   {n: torch.randn(hc * hidden, generator=g) * 0.3 for n in names[::2]})
    key = torch.randn(t, hc * hidden, generator=g).half().to(DEV)
    value = torch.randn(t, hidden, generator=g).half().to(DEV)
    h = torch.randn(t, hc * hidden, generator=g).to(DEV)
    xo = torch.randn(t, 64, generator=g).to(DEV)

    def body():
        gated, normed = m.gates(key, value, h, m.norm_groups())
        return {"gated": gated, "normed": normed, "other": other_site(xo)}

    _lanes_against_eager(rt, t, body, SLOT_SETS)


@pytest.mark.parametrize("tokens", [1, 3])
def test_gated_deltaproduct_norm_copies_in_the_copy_graphs(tokens):
    """Copies of Mistral 5 Nano's GDP output norm (GDPMixer.__call__ on the kernels: a launch per lane without a
    commit, then the step's launch) inside a copy graph with norm lanes: the output of every row and the states have
    the eager step's bits."""
    from seventy.model.nemochonk import GDPMixer
    from seventy.ops import gdp_reference as R

    g = torch.Generator().manual_seed(197 + tokens)
    heads, seqs = 4, 4
    lo = R.GdpLayout(heads)
    m = object.__new__(GDPMixer)
    m.heads, m.steps, m.dk, m.dv, m.eps, m.lower, m.layout = heads, lo.nh, lo.dk, lo.dv, 1e-5, None, None
    m.conv_weight = (torch.randn(lo.conv, 4, generator=g) * 0.3).to(DEV)
    m.a_log = (torch.randn(heads, generator=g) * 0.5).to(DEV)
    m.dt_bias = (torch.randn(heads, generator=g) * 0.5).to(DEV)
    m.norm = (1.0 + torch.randn(heads * lo.dv, generator=g) * 0.1).to(DEV)
    t = seqs * tokens
    y = (torch.randn(t, lo.width, generator=g) * 0.5).half().to(DEV)
    m.in_proj = lambda x, out=None: y
    m.out_proj = lambda o: o
    conv0 = (torch.randn(5, lo.conv, 3, generator=g) * 0.5).half().to(DEV)
    state0 = (torch.randn(5, heads, lo.dv, lo.dk, generator=g) * 0.05).to(DEV)
    conv, state = conv0.clone(), state0.clone()
    cache = SimpleNamespace(state_groups={"gdp_conv": SimpleNamespace(views=lambda: {0: conv}),
                                          "gdp": SimpleNamespace(views=lambda: {0: state})})

    def i32(xs):
        return torch.tensor(xs, dtype=torch.int32, device=DEV)

    step = SimpleNamespace(max_query_len=tokens, query_start_t=i32([s * tokens for s in range(seqs + 1)]),
                           context_lens_t=i32([5, 0, 7, 2]), state_slots_t=i32([2, 0, 3, 4]),
                           query_start=[s * tokens for s in range(seqs + 1)], context_lens=[5, 0, 7, 2],
                           state_slots=[2, 0, 3, 4])
    rt, other_site = _lane_runtime({"layers.0.mixer.o_norm": (m.norm, 0.0)},
                                   {"layers.0.mixer.o_norm": torch.randn(heads * lo.dv, generator=g) * 0.2})
    x = torch.zeros(t, 8, device=DEV)
    xo = torch.randn(t, 64, generator=g).to(DEV)

    def body():
        conv.copy_(conv0)
        state.copy_(state0)
        out = m(x, step, cache, 0)
        return {"out": out, "state": state, "conv": conv, "other": other_site(xo)}

    _lanes_against_eager(rt, seqs, body, SLOT_SETS, per_seq=tokens)


def test_nano_indexer_norm_copies_in_the_copy_graphs():
    """Copies of Mistral 5 Nano's indexer norms inside a copy graph with norm lanes: the query input layer norm
    (DSAMixer.projections) and the key norm of the indexer keys (DSAMixer.index_keys: the queries, the weights and
    the FP8 keys and scales in the cache) of every row have the eager step's bits."""
    from seventy.model.nemochonk import DSAMixer
    from seventy.ops import dsa

    g = torch.Generator().manual_seed(199)
    t, hidden, nblk, bs = 4, 256, 2, 16
    m = object.__new__(DSAMixer)
    m.index_dim, m.index_eps = 128, 1e-6
    m.q_norm = ((1 + torch.randn(hidden, generator=g) * 0.2).to(DEV), (torch.randn(hidden, generator=g) * 0.1).to(DEV))
    m.k_norm = ((1 + torch.randn(128, generator=g) * 0.2).to(DEV), (torch.randn(128, generator=g) * 0.1).to(DEV))
    proj = type("Proj", (), {"block": None, "__call__": lambda self, v: v})
    m.qkv, m.index_q = proj(), proj()
    norms = {"layers.0.attention.indexer.q_input_norm": (m.q_norm[0], 0.0, None, m.q_norm[1]),
             "layers.0.attention.indexer.k_norm": (m.k_norm[0], 0.0, None, m.k_norm[1])}
    rt, other_site = _lane_runtime(norms, {"layers.0.attention.indexer.q_input_norm":
                                           torch.randn(hidden, generator=g) * 0.3,
                                           "layers.0.attention.indexer.k_norm": torch.randn(128, generator=g) * 0.3})
    x = torch.randn(t, hidden, generator=g).half().to(DEV)
    q_raw = torch.randn(t, 512, generator=g).half().to(DEV)
    kw = torch.randn(t, 132, generator=g).half().to(DEV)
    slots = torch.tensor([3, 17, 9, 30], dtype=torch.int32, device=DEV)
    idx_k = torch.zeros(nblk, bs, 128, dtype=torch.uint8, device=DEV)
    idx_s = torch.zeros(nblk, bs, dtype=torch.float32, device=DEV)
    xo = torch.randn(t, 64, generator=g).to(DEV)

    def body():
        idx_k.zero_()
        idx_s.zero_()
        _, normed = m.projections(x)
        q8, w = m.index_keys(dsa, q_raw, kw, slots, idx_k, idx_s)
        return {"normed": normed, "q8": q8, "w": w, "idx_k": idx_k, "idx_s": idx_s, "other": other_site(xo)}

    _lanes_against_eager(rt, t, body, SLOT_SETS)


def test_inkling_gate_norm_copies_in_the_copy_graphs():
    """Copies of Inkling 2's input and MLP norms inside its message gates (_gates_copies: the attention inputs' three
    gates, then the MLP gate) inside a copy graph with norm lanes: the gated inputs of every row have the eager step's
    bits."""
    from seventy.model.inkling2 import Inkling2TextModel

    g = torch.Generator().manual_seed(211)
    hidden, rank, t = 256, 16, 4
    norms = tuple((1 + torch.randn(hidden, generator=g) * 0.1).to(DEV) for _ in range(4))
    down = torch.randn(4, rank, 2 * hidden, generator=g) * 0.05
    fg = torch.randn(4, 2, hidden, rank, generator=g) * 0.2
    layer = SimpleNamespace(in_norms=norms[:3], mlp_norm=norms[3], gate_norms=torch.stack(norms),
                            gate_down16=down.bfloat16().to(DEV), gate_fg16=fg.bfloat16().to(DEV),
                            gate_down=down.bfloat16().float().to(DEV),
                            gate_fg=fg.bfloat16().float().reshape(4, 2 * hidden, rank).to(DEV))
    ink = object.__new__(Inkling2TextModel)
    ink.ic = SimpleNamespace(rms_norm_eps=1e-5)
    names = ("layers.0.q_input_norm", "layers.0.k_input_norm", "layers.0.v_input_norm", "layers.0.mlp_norm")
    rt, other_site = _lane_runtime({n: (w, 0.0) for n, w in zip(names, norms)},
                                   {n: torch.randn(hidden, generator=g) * 0.3 for n in names[1:]})
    x = torch.randn(4, t, hidden, generator=g).to(DEV)
    msg = torch.randn(4, t, hidden, generator=g).to(DEV)
    xo = torch.randn(t, 64, generator=g).to(DEV)

    def body():
        inputs = ink._gates_copies(layer, slice(0, 3), x[:3], msg[:3])
        mlp = ink._gates_copies(layer, slice(3, 4), x[3:], msg[3:])
        return {"inputs": inputs, "mlp": mlp, "other": other_site(xo)}

    _lanes_against_eager(rt, t, body, SLOT_SETS)


def test_inkling_block_norm_copies_in_the_copy_graphs():
    """Copies of Inkling 2's input, MLP and final norms with the launches of Inkling2TextModel._layer_fast and
    _forward_fast (inkling_model.rms of a first layer, inkling_model.mix over the block states with the attention
    queries of a global layer, the MLP query and the final query, each again on the rows of each norm lane) inside a
    copy graph with norm lanes: every row has the eager step's bits."""
    from seventy.model.inkling2 import _groups, _rows
    from seventy.ops import inkling_model as ik

    g = torch.Generator().manual_seed(213)
    hidden, t, eps = 256, 4, 1e-5
    w_first, w_q, w_k, w_v, w_mlp, w_final = ((1 + torch.randn(hidden, generator=g) * 0.1).to(DEV) for _ in range(6))
    names = ("layers.0.attn_norm", "layers.1.q_input_norm", "layers.1.k_input_norm", "layers.1.v_input_norm",
             "layers.1.mlp_norm", "norm")
    weights = (w_first, w_q, w_k, w_v, w_mlp, w_final)
    rt, other_site = _lane_runtime({n: (w, 0.0) for n, w in zip(names, weights)},
                                   {n: torch.randn(hidden, generator=g) * 0.3 for n in names[::2] + names[1:2]})
    cur = torch.randn(t, hidden, generator=g).to(DEV)
    states = torch.randn(3, t, hidden, generator=g).to(DEV)
    attn_query, mlp_query, final_query = (torch.randn(q, hidden, generator=g).to(DEV) for q in (3, 1, 1))
    in_norms = (w_q, w_k, w_v)
    xo = torch.randn(t, 64, generator=g).to(DEV)

    def body():
        first = ik.rms(cur, None, (eps, w_first))[1]
        for rows, (w,) in _groups((w_first,)):
            first[rows] = ik.rms(cur.index_select(0, rows), None, (eps, w))[1]
        x16 = ik.mix(states, cur, attn_query, torch.stack(in_norms), mixed=False, norm_eps=eps, query_major=True)[1]
        for rows, eff in _groups(in_norms):
            x16[:, rows] = ik.mix(_rows(states, rows), cur.index_select(0, rows), attn_query, torch.stack(eff),
                                  mixed=False, norm_eps=eps, query_major=True)[1]
        m16 = ik.mix(states, cur, mlp_query, w_mlp, mixed=False, norm_eps=eps)[1][:, 0]
        for rows, (w,) in _groups((w_mlp,)):
            m16[rows] = ik.mix(_rows(states, rows), cur.index_select(0, rows), mlp_query, w, mixed=False,
                               norm_eps=eps)[1][:, 0]
        fin = ik.mix(states, cur, final_query, w_final, mixed=False, norm_eps=eps)[1][:, 0]
        for rows, (w,) in _groups((w_final,)):
            fin[rows] = ik.mix(_rows(states, rows), cur.index_select(0, rows), final_query, w, mixed=False,
                               norm_eps=eps)[1][:, 0]
        return {"first": first, "x16": x16, "m16": m16, "final": fin, "other": other_site(xo)}

    _lanes_against_eager(rt, t, body, SLOT_SETS)


class _GraphMoe:
    """A MoE layer as the LoRA runtime sees it, for the copy graph test: 6 experts of 16 inputs, 8 gate and 8 up
    outputs and 16 down outputs, top 2, the weights it computes with (lora_dense)."""

    __module__ = "seventy.model.test"

    def __init__(self, weights: dict):
        self.prefix, self.e0, self.e1, self.top_k, self.cpu, self.weights = "model.layers.0.mlp", 0, 6, 2, None, weights

    def lora_experts(self):
        return {"module": f"{self.prefix}.experts", "gate_up": [("gate", 16, 0, 8), ("up", 16, 8, 8)],
                "down": [("down", 8, 0, 16)]}

    def lora_dense(self, proj, e):
        return self.weights[proj][e].float()


@pytest.mark.parametrize("row_invariant", [True, False])
def test_whole_copies_in_a_cuda_graph(row_invariant, monkeypatch):
    """A copy graph (LoraRuntime.graph_step with row_slot, the CopyStep of graph_copy): whole copies of a router, a
    projection, the embedding and the head, added values, a norm copy (ops.rms_norm) and whole copies of routed
    experts, beside LoRA terms of another adapter, captured once and replayed with the mix slot of each row: the rows
    get the eager step's values (its bits in the row-invariant mode; the expert copies always, they take one sum order
    per pick), and the rows without copies keep their bits. A replay with other slots follows them. The norms of
    launches per mix (norm_groups) that adapters hold copies of are recorded in lane_norms by the capture, and the
    copy graphs then take those adapters too (norm lanes)."""
    from seventy import lora_runtime, ops
    from seventy.model.layers import LoraSite

    monkeypatch.setattr(kernels, "ROW_INVARIANT", row_invariant)
    hidden, vocab, experts, span = 64, 96, 10, (32, 96)
    model, mlp = _term_model(hidden, vocab, span, experts)
    q = LoraSite()
    q.row_map = [("model.layers.0.self_attn.q_proj", 0, 24, 0)]
    q.module_rows, q.cols = {"model.layers.0.self_attn.q_proj": 24}, (16, 48)
    mlp.q = q
    g = torch.Generator().manual_seed(19)

    def rn(*shape, scale=0.2):
        return torch.randn(*shape, generator=g) * scale

    w_norm, w_group = (torch.rand(hidden, generator=g) + 0.5).cuda(), (torch.rand(hidden, generator=g) + 0.5).cuda()
    model.lora_norms = lambda: {"norm": (w_norm, 0.0), "layers.0.self_attn.q_norm": (w_group, 0.0)}
    moe_w = {"gate_up": rn(6, 16, 16).half(), "down": rn(6, 16, 8).half()}
    moe = _GraphMoe(moe_w)
    model.moe = moe
    copy_gu = moe_w["gate_up"].float().clone()
    copy_gu[[1, 4]] += rn(2, 16, 16)
    saved = [lora.SavedWeight("layers.0.mlp.gate", "router", rn(experts, hidden), None, "g"),
             lora.SavedWeight("layers.0.self_attn.q_proj", "linear", rn(24, 64), rn(24), "q"),
             lora.SavedWeight("embed_tokens", "embedding", rn(vocab, hidden), None, "e"),
             lora.SavedWeight("lm_head", "head", rn(vocab, hidden), rn(vocab), "h"),
             lora.SavedWeight("norm", "norm", w_norm.cpu() + rn(hidden, scale=0.3), None, "n"),
             lora.SavedWeight("layers.0.mlp.experts", "experts", copy_gu, None, "gu", part="gate_up"),
             lora.SavedWeight("layers.0.mlp.experts", "experts", moe_w["down"].float() + rn(6, 16, 8), None, "dn",
                              part="down")]
    terms = [lora.Term("lm_head", "head", "", rn(8, hidden), rn(vocab, 8), 0.75),
             lora.Term("layers.0.self_attn.q_proj", "linear", "", rn(8, 64), rn(24, 8), 0.5)]
    rt = lora_runtime.LoraRuntime(model, "model.", hidden, DEV)
    rt.add(lora.Adapter("c", Path("c"), "peft", "", [], "0", saved))
    rt.add(lora.Adapter("t", Path("t"), "peft", "", terms, "1"))
    rt.add(lora.Adapter("gn", Path("gn"), "peft", "", [], "2", [
        lora.SavedWeight("layers.0.self_attn.q_norm", "norm", w_group.cpu() + 0.25, None, "gq")]))
    assert rt.has_copies() and rt.copy_names == ["c", "gn"]
    mixes = [(("c", 1.0),), (("c", 0.5),), (("c", 1.0), ("t", 1.0)), (("t", 1.0),)]
    for s, m in enumerate(mixes):
        rt.write(s, m)
    rows = 6
    x = half(rows, hidden, seed=70)
    ids = torch.tensor([7, 7, 64, 3, 64, 40], device=DEV)
    picks = torch.tensor([[1, 4], [0, 4], [1, 2], [4, 5], [3, 1], [4, 0]], dtype=torch.int32, device=DEV)
    pw = torch.rand(rows * 2, generator=gen(71), device=DEV)
    hmid = half(rows * 2, 8, seed=72)
    x16 = half(rows, 16, seed=79)
    starts = {"lg": torch.randn(rows, experts + 1, generator=gen(73), device=DEV), "yq": half(rows, 24, seed=74),
              "emb": half(rows, hidden, seed=75), "out": torch.randn(rows, span[1] - span[0], generator=gen(76),
                                                                       device=DEV),
              "gu": half(rows * 2, 16, seed=77), "dn": torch.randn(rows * 2, 16, generator=gen(78), device=DEV)}
    outs = {k: v.clone() for k, v in starts.items()}

    def body():
        for k, v in starts.items():
            outs[k].copy_(v)
        mlp.lora_router.add_terms(x, outs["lg"])
        mlp.q.add_terms(x[:, 16:48], outs["yq"])
        rt.embed_terms(model.lora_embed, ids, outs["emb"])
        rt.head_terms(model.lora_head, x, outs["out"], 0)
        outs["norm"] = ops.rms_norm(x, w_norm, 1e-6)[0]
        if ops.NORM_HOOK is not None:
            ops.NORM_HOOK.norm_groups((w_group,))
        rt.moe_terms(moe, "gate_up", x16, outs["gu"], picks)
        rt.moe_terms(moe, "down", hmid, outs["dn"], picks, pair_weight=pw)
        return outs

    def eager(slots):
        with rt.run(rt.eager_step(slots)):
            got = {k: v.clone() for k, v in body().items()}
        torch.cuda.synchronize()
        return got

    entries_s = torch.zeros(rows, 4, dtype=torch.int32, device=DEV)
    rows_s = torch.zeros(rows, dtype=torch.int32, device=DEV)
    slot_s = torch.full((rows,), -1, dtype=torch.int32, device=DEV)
    tables = rt.graph_step(entries_s, rows_s, rows, row_slot=slot_s)

    def set_slots(slots):
        e, r = lora_mix.step_entries(slots, rows)
        entries_s.copy_(torch.from_numpy(e))
        rows_s.copy_(torch.from_numpy(r[:rows]))
        slot_s.copy_(torch.tensor(slots, dtype=torch.int32))

    set_slots([0, -1, 1, 2, 3, 0])
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), rt.run(tables):
        body()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), rt.run(tables):
        captured = body()
    assert id(w_group) in rt.lane_norms and rt.copies_in([mixes[2]])
    rt.mark_copy_graphs("decode")
    assert not rt.copies_in([(("gn", 1.0),)]) and not rt.copies_in([mixes[2]])
    assert not rt.copies_in([mixes[0], mixes[3]]) and rt.copies_in([mixes[0]], "spec")
    assert rt.copy_slots() == {0, 1, 2}
    for slots in ([0, -1, 1, 2, 3, 0], [3, 2, -1, -1, 1, 1]):
        set_slots(slots)
        graph.replay()
        torch.cuda.synchronize()
        want = eager(slots)
        for k in want:
            for t, s in enumerate(slots):
                got_t, want_t = captured[k].view(rows, -1)[t], want[k].view(rows, -1)[t]
                if row_invariant or k in ("gu", "dn") or s not in (0, 1, 2):
                    assert torch.equal(got_t, want_t), (k, slots, t)
                else:
                    assert torch.allclose(got_t.float(), want_t.float(), rtol=2e-3, atol=2e-3), (k, slots, t)
        plain = {k: v.view(rows, -1) for k, v in starts.items()}
        for t, s in enumerate(slots):
            if s in (-1,):
                for k in ("lg", "yq", "emb", "out", "gu", "dn"):
                    assert torch.equal(captured[k].view(rows, -1)[t], plain[k][t]), (k, t)


class _GraphStub:
    """A model for DecodeGraphs with one LoRA site: the logits of a step are x W^T (FP32) of the token rows of a fixed
    FP16 table, then the adapters' terms and copies of the site model.layers.0.self_attn.q_proj on them."""

    __module__ = "seventy.model.test"
    vocab_span = (0, 50)
    penalty_ctx = None

    def __init__(self):
        from seventy.model.layers import LoraSite

        self.emb = half(50, 64, seed=90, scale=0.5)
        self.w = half(50, 64, seed=91, scale=0.2)
        self.q = LoraSite.term("model.layers.0.self_attn.q_proj", (0, 50), 50, "linear")

    def forward(self, step, cache):
        x = self.emb[step.token_ids]
        logits = torch.mm(x, self.w.T, out_dtype=torch.float32)
        self.q.add_terms(x, logits)
        return logits, {}


class _NormGraphStub(_GraphStub):
    """_GraphStub whose rows go through a norm-like site first: x * weight in FP32 (the model's norm "layers.0.norm"),
    and in a LoRA step the rows of each mix with copies of it from norm_groups (the norm lanes in a copy graph)."""

    def __init__(self):
        super().__init__()
        self.norm = (torch.rand(64, generator=gen(93), device=DEV) + 0.5)

    def lora_norms(self):
        return {"layers.0.norm": (self.norm, 0.0)}

    def forward(self, step, cache):
        from seventy import ops

        x = self.emb[step.token_ids]
        y = (x.float() * self.norm).half()
        for rows, (w,) in (ops.NORM_HOOK.norm_groups((self.norm,)) if ops.NORM_HOOK is not None else ()):
            y[rows] = (x.index_select(0, rows).float() * w).half()
        return torch.mm(y, self.w.T, out_dtype=torch.float32), {}


def test_norm_copies_in_the_decode_graphs(monkeypatch):
    """An adapter with a copy of a norm that the model applies per mix (norm_groups), loaded while the engine runs:
    its norm is new to the captured graphs (graph_key), so DecodeGraphs.capture_lora captures the copy graphs again
    with norm lanes (1, 2, 4 .. per bucket: LoraRuntime.lane_counts), and steps of one, two and three mixes with the
    copy replay the graph of their lane count (the copy graph's logits) with the eager step's bits; the rows without
    an adapter keep the plain graph's bits, and the copy runs no step outside the graphs (copies_in)."""
    from seventy import families, lora_runtime
    from seventy.engine.graphs import DecodeGraphs
    from test_penalties import _StubCache

    stub = _NormGraphStub()
    copy = stub.norm.cpu() + torch.randn(64, generator=torch.Generator().manual_seed(94)) * 0.3
    adapters = {"n": lora.Adapter("n", Path("n"), "peft", "", [], "0",
                                  [lora.SavedWeight("layers.0.norm", "norm", copy, None, "n")])}
    monkeypatch.setattr(lora, "read", lambda path, family, raw, name=None: adapters[name])
    monkeypatch.setattr(families, "folder_config", lambda path: {})
    monkeypatch.setattr(families, "for_raw", lambda raw: None)
    dev = torch.device(DEV)
    rt = lora_runtime.LoraRuntime(stub, "model.", 64, DEV)
    rt.budget = 1 << 20
    graphs = DecodeGraphs(stub, _StubCache(), dev, 4, buckets=(1, 2, 4), lora=rt)
    graphs.capture()
    captured = rt.graph_key()
    lora_runtime.load(rt, "/path/to/model", "n", "/path/to/n")
    assert not rt.graphs_cover(captured, rt.graph_key())
    graphs.capture_lora()
    assert set(graphs.lane_graphs) == {(1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (4, 4)}
    assert not rt.copies_in([(("n", 0.5),)]) and not rt.copies_in([(("n", 1.0),)], "decode")
    updates = [graphs.table_updates([(s, [0], (f"r{s}", 0)) for s in range(4)])]
    for mixes in ([(("n", 1.0),), (), (("n", 0.5),), (("n", 1.0),)], [(), (("n", 0.25),)],
                  [(("n", 1.0),), (("n", 0.5),), (("n", 0.25),), ()], [(("n", 0.75),)]):
        slots, ops_ = rt.slots_for(list(mixes))
        rt.apply_ops(ops_)
        tokens = [5, 9, 13, 21][:len(mixes)]
        payload = [(tok, i, i, 0, 1.0, 0.0, 1.0) for i, tok in enumerate(tokens)]
        got = graphs.run(payload, updates.pop() if updates else [], lora_slots=slots).clone()
        st = SimpleNamespace(token_ids=torch.tensor(tokens, device=dev))
        with rt.run(rt.eager_step(slots)):
            want = stub.forward(st, None)[0]
        plain = stub.forward(st, None)[0]
        torch.cuda.synchronize()
        assert torch.equal(got, want), mixes
        for i, m in enumerate(mixes):
            assert torch.equal(got[i], plain[i]) != bool(m), (mixes, i)


def test_adapters_load_and_unload_with_the_decode_graphs(monkeypatch):
    """Adapters that load while the engine runs (lora_runtime.load) and unload (LoraRuntime.remove) beside the decode
    graphs: a load with terms on a site that the adapter graphs lack, or with copies, needs the adapter graphs again
    (graph_key, graphs_cover), and DecodeGraphs.capture_lora gives a LoRA set and a copy set whose replays have the
    eager step's bits (row-invariant mode), rows without adapters the bits of the plain graph; an unload that leaves
    the captured launches covered needs no capture, an unload of the copy adapter does (its copies leave the copy
    graphs). A load larger than the budget is refused and leaves nothing."""
    from seventy import families, lora_runtime
    from seventy.engine.graphs import DecodeGraphs
    from test_penalties import _StubCache

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    g = torch.Generator().manual_seed(92)
    adapters = {
        "a": lora.Adapter("a", Path("a"), "peft", "", [lora.Term("layers.0.self_attn.q_proj", "linear", "",
                                                                  torch.randn(8, 64, generator=g) * 0.1,
                                                                  torch.randn(50, 8, generator=g) * 0.1, 1.0)], "0"),
        "c": lora.Adapter("c", Path("c"), "peft", "", [], "1", [
            lora.SavedWeight("layers.0.self_attn.q_proj", "linear", torch.randn(50, 64, generator=g) * 0.2,
                             torch.randn(50, generator=g), "q")]),
        "big": lora.Adapter("big", Path("big"), "peft", "", [lora.Term(
            "layers.0.self_attn.q_proj", "linear", "", torch.randn(256, 64, generator=g),
            torch.randn(50, 256, generator=g), 1.0)], "2")}
    monkeypatch.setattr(lora, "read", lambda path, family, raw, name=None: adapters[name])
    monkeypatch.setattr(families, "folder_config", lambda path: {})
    monkeypatch.setattr(families, "for_raw", lambda raw: None)
    dev = torch.device(DEV)
    stub = _GraphStub()
    rt = lora_runtime.LoraRuntime(stub, "model.", 64, DEV)
    rt.budget = 20_000
    graphs = DecodeGraphs(stub, _StubCache(), dev, 4, buckets=(1, 2), lora=rt)
    graphs.capture()
    captured = rt.graph_key()
    updates = [graphs.table_updates([(1, [0], ("r1", 0)), (2, [0], ("r2", 0))])]

    def step(mixes, tokens=(5, 9)):
        slots, ops = rt.slots_for(list(mixes))
        rt.apply_ops(ops)
        payload = [(t, i, 1 + i, 0, 1.0, 0.0, 1.0) for i, t in enumerate(tokens)]
        got = graphs.run(payload, updates.pop() if updates else [], lora_slots=slots).clone()
        st = SimpleNamespace(token_ids=torch.tensor(tokens, device=dev))
        with rt.run(rt.eager_step(slots)):
            want = stub.forward(st, None)[0]
        plain = stub.forward(st, None)[0]
        torch.cuda.synchronize()
        return got, want, plain

    with pytest.raises(lora.AdapterRefused, match="needs .* MiB of GPU memory"):
        lora_runtime.load(rt, "/path/to/model", "big", "/path/to/big")
    assert not rt.adapters and rt.graph_key() == captured
    lora_runtime.load(rt, "/path/to/model", "a", "/path/to/a")
    assert rt.adapters["a"].on_gpu and not rt.graphs_cover(captured, rt.graph_key())
    graphs.capture_lora()
    captured = rt.graph_key()
    got, want, plain = step([(("a", 1.0),), ()])
    assert torch.equal(got, want) and torch.equal(got[1], plain[1]) and not torch.equal(got[0], plain[0])
    lora_runtime.load(rt, "/path/to/model", "c", "/path/to/c")
    assert not rt.graphs_cover(captured, rt.graph_key()) and not graphs.copy_graphs
    graphs.capture_lora()
    captured = rt.graph_key()
    assert graphs.copies and set(graphs.copy_graphs) == {1, 2} and rt.copy_slots() == set()
    got, want, plain = step([(("c", 1.0),), (("a", 0.5),)])
    assert torch.equal(got, want) and not torch.equal(got[0], plain[0])
    rt.remove("a")
    assert rt.graphs_cover(captured, rt.graph_key()) and ("a", 1.0) not in {m[0] for m in rt.slot_of if m}
    got, want, plain = step([(), (("c", 0.5),)])
    assert torch.equal(got, want) and torch.equal(got[0], plain[0])
    rt.remove("c")
    assert not rt.graphs_cover(captured, rt.graph_key())
    graphs.capture_lora()
    assert not graphs.copies and not graphs.copy_graphs and not rt.adapters
    got, _, plain = step([(), ()])
    assert torch.equal(got, plain)


def test_head_terms_of_an_eager_step_in_parts_without_head_slots():
    """The host logits of a prompt (logits(host=True), LOGIT_ROWS rows at a time) give head_terms an eager step's rows
    in parts also when its logit rows are all its rows (no head_slots): each part takes the terms of its own rows, as
    one call on all rows does; rows without an adapter keep their bits."""
    from seventy import lora_runtime

    hidden, vocab, experts, span = 64, 96, 10, (32, 96)
    model, _ = _term_model(hidden, vocab, span, experts)
    g = torch.Generator().manual_seed(7)
    terms = [lora.Term("lm_head", "head", "", torch.randn(8, hidden, generator=g) * 0.2,
                       torch.randn(vocab, 8, generator=g) * 0.2, 0.75)]
    rt = lora_runtime.LoraRuntime(model, "model.", hidden, DEV)
    rt.add(lora.Adapter("t", Path("t"), "peft", "", terms, "0"))
    rt.write(0, (("t", 1.0),))
    slots = [0, -1, 0, 0, -1, 0]
    st = rt.eager_step(slots)
    x = half(6, hidden, seed=60)
    base = torch.randn(6, span[1] - span[0], generator=gen(61), device=DEV)
    whole, parts = base.clone(), base.clone()
    with rt.run(st):
        rt.head_terms(model.lora_head, x, whole, 0)
        rt.head_terms(model.lora_head, x[:4], parts[:4], 0)
        rt.head_terms(model.lora_head, x[4:], parts[4:], 4)
    torch.cuda.synchronize()
    assert not torch.equal(whole, base)
    assert torch.allclose(parts, whole, rtol=1e-6, atol=1e-6)
    off = [t for t in range(6) if slots[t] < 0]
    assert torch.equal(parts[off], base[off])


def test_norm_lane_graphs_of_a_model_that_runs_in_inference_mode(monkeypatch):
    """The models' forward runs under torch.inference_mode, so the copy graph's logits are an inference tensor: the
    norm-lane graphs copy their logits into it inside inference mode (DecodeGraphs._capture_lora); the norm table
    made at its first use in a forward is a normal tensor, so a new mix written outside inference mode updates it."""
    from seventy import families, lora_runtime
    from seventy.engine.graphs import DecodeGraphs
    from test_penalties import _StubCache

    monkeypatch.setattr(_NormGraphStub, "forward", torch.inference_mode()(_NormGraphStub.forward))
    stub = _NormGraphStub()
    copy = stub.norm.cpu() + torch.randn(64, generator=torch.Generator().manual_seed(95)) * 0.3
    adapters = {"n": lora.Adapter("n", Path("n"), "peft", "", [], "0",
                                  [lora.SavedWeight("layers.0.norm", "norm", copy, None, "n")])}
    monkeypatch.setattr(lora, "read", lambda path, family, raw, name=None: adapters[name])
    monkeypatch.setattr(families, "folder_config", lambda path: {})
    monkeypatch.setattr(families, "for_raw", lambda raw: None)
    rt = lora_runtime.LoraRuntime(stub, "model.", 64, DEV)
    rt.budget = 1 << 20
    graphs = DecodeGraphs(stub, _StubCache(), torch.device(DEV), 4, buckets=(1, 2), lora=rt)
    graphs.capture()
    lora_runtime.load(rt, "/path/to/model", "n", "/path/to/n")
    graphs.capture_lora()
    assert set(graphs.lane_graphs) == {(1, 1), (2, 1), (2, 2)}
    rt.write(1, (("n", 0.5),))  # a new mix outside inference mode writes the norm table made in a forward
    table = next(iter(rt.norm_tables.values()))[1]
    assert not table.is_inference() and not torch.equal(table[1], table[lora_runtime.SLOTS])
