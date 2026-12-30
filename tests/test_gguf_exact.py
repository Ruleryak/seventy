"""The exact GGUF products (csrc/gguf_gemv.cu) against FP64 products of the CPU-dequantized weights: gguf_gemv on dense
rows (also split into 16-row launches, bit for bit) and on expert plans, the fused gate, up and SwiGLU
(gguf_gemv_swiglu), and the prefill expert GEMM (gguf_moe_gemm) in each of its input and output orders; the Q4_K,
Q5_K and Q6_K tiles (gguf_tile_k) on their kernel and, bit for bit as the GGUF rows, on the others; the planar
repacks (gguf_planar, gguf_unplanar) and the Q8_0 and K-quant tiles (gguf_tile, gguf_untile, gguf_untile_k)
round-trip."""

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.ops import kernels_available

GPU = torch.cuda.is_available() and kernels_available()
EXACT = ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "Q2_0", "MXFP4", "Q2_K", "Q3_K",
         "IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ1_M", "Q5_0", "Q4_0", "Q4_1", "Q5_1"]
PLANAR = ["Q6_K", "Q8_0", "IQ4_NL", "Q2_0"]
TILED = ["Q4_K", "Q5_K", "Q6_K"]
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")]


def random_blocks(kind: str, count: int, seed: int) -> np.ndarray:
    """count random blocks of kind with small finite scales (as tests/test_gguf.py)."""
    from test_gguf import random_blocks as blocks

    return blocks(kind, count, seed)


def weights(kind: str, planar: bool, experts: int, n: int, k: int, seed: int):
    """Random GGUF weights [experts, n, k] on the GPU in the kernel's layout (planar: repacked), the kind the kernel
    takes, and the FP64 dequantized weights."""
    from seventy.ops import kernels

    values, _ = gguf.BLOCKS[kind]
    blocks = random_blocks(kind, experts * n * (k // values), seed).reshape(experts, n, -1)
    dense = torch.from_numpy(gguf.dequantize(blocks.reshape(experts * n, -1), kind).astype(np.float64))
    w = torch.from_numpy(blocks).cuda()
    if planar:
        return kernels.gguf_planar(w, kind), kernels.GGUF_PLANAR[kind], dense.reshape(experts, n, k)
    return w, kind, dense.reshape(experts, n, k)


def k_for(kind: str) -> int:
    """A row length with a partial 256-value step for the 32-value types (the tail path), else 512."""
    return 320 if gguf.BLOCKS[kind][0] == 32 else 512


def close(got: torch.Tensor, want: torch.Tensor, rtol: float = 2e-5):
    torch.testing.assert_close(got.double().cpu(), want, rtol=rtol, atol=rtol * float(want.abs().max()))


@pytest.mark.parametrize("kind,planar", [(k, False) for k in EXACT] + [(k, True) for k in PLANAR])
@pytest.mark.parametrize("cols", [1, 3, 8, 20, 29])
def test_dense_rows_match_fp64(kind, planar, cols):
    from seventy.ops import kernels

    n, k = 70, k_for(kind)
    w, wk, dense = weights(kind, planar, 1, n, k, cols + len(kind))
    g = torch.Generator().manual_seed(cols)
    x = (torch.randn(cols, k, generator=g) * 0.3).half()
    out = torch.zeros(cols, n, dtype=torch.float32, device="cuda")
    kernels.gguf_gemv(x.cuda(), w[0], wk, k, out)
    close(out, x.double() @ dense[0].T)


@pytest.mark.parametrize("kind", ["Q2_K", "Q3_K"])
@pytest.mark.parametrize("cols", [17, 24, 32])
def test_split_rows_keep_the_bits(kind, cols, monkeypatch):
    """GGUF_SPLIT_ROWS (Q2_K and Q3_K products of more than 16 rows in launches of 16 rows) against one launch, FP16
    and FP32 outputs, in columns of a wider output: the same bits."""
    from seventy.ops import kernels

    n, k = 96, 768
    w, wk, _ = weights(kind, False, 1, n, k, cols)
    x = (torch.randn(cols, k, generator=torch.Generator().manual_seed(cols)) * 0.3).half().cuda()
    for dtype in (torch.float16, torch.float32):
        outs = []
        for split in ({}, {kind: 16}):
            monkeypatch.setattr(kernels, "GGUF_SPLIT_ROWS", split)
            wide = torch.zeros(cols, n + 32, dtype=dtype, device="cuda")
            kernels.gguf_gemv(x, w[0], wk, k, wide[:, 16 : 16 + n])
            outs.append(wide)
        assert torch.equal(outs[0], outs[1])


@pytest.mark.parametrize("kind,planar", [(k, False) for k in EXACT] + [(k, True) for k in PLANAR])
@pytest.mark.parametrize("tokens", [1, 5])
def test_expert_plan_and_fused_swiglu_match_fp64(kind, planar, tokens):
    from seventy.ops import kernels

    experts, n, top = 6, 96, 2
    k = k_for(kind)
    w, wk, dense = weights(kind, planar, experts, n, k, tokens + len(kind))
    u, _, udense = weights(kind, planar, experts, n, k, 7 * tokens + len(kind))
    g = torch.Generator().manual_seed(tokens)
    x = (torch.randn(tokens, k, generator=g) * 0.3).half()
    ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
    pw = torch.rand(tokens * top, generator=g)
    plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, experts, 8)
    y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
    kernels.gguf_gemv(x.cuda(), w, wk, k, y, plan, row_div=top, pair_weight=pw.cuda())
    pairs = ids.reshape(-1).tolist()
    gate = torch.stack([dense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
    close(y, gate * pw.double()[:, None])
    up = torch.stack([udense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
    f = min(1.0, (3e4 / float(gate.abs().max() * up.abs().max())) ** 0.5)
    xs = (x.double() * f).half()
    gate = torch.stack([dense[e] @ xs[p // top].double() for p, e in enumerate(pairs)])
    up = torch.stack([udense[e] @ xs[p // top].double() for p, e in enumerate(pairs)])
    h = torch.zeros(tokens * top, n, dtype=torch.float16, device="cuda")
    kernels.gguf_gemv_swiglu(xs.cuda(), w, u, wk, k, h, plan, row_div=top)
    g16, u16 = gate.half().double(), up.half().double()
    close(h, g16 / (1 + torch.exp(-g16)) * u16, rtol=2e-3)


@pytest.mark.parametrize("kind,planar", [(k, False) for k in EXACT] + [(k, True) for k in PLANAR])
@pytest.mark.parametrize("tokens,experts", [(90, 6), (200, 3)])
def test_prefill_gemm_matches_fp64(kind, planar, tokens, experts):
    """Slots of up to 64 pairs (full, more than 32 and at most 32 pairs), 160 rows (a partial block of 128), FP32 out
    with pair weights by pair or in plan order (x in plan order too), and FP16 out in plan order."""
    from seventy.ops import kernels

    n, top = 160, 2
    k = k_for(kind)
    w, wk, dense = weights(kind, planar, experts, n, k, tokens + len(kind))
    g = torch.Generator().manual_seed(tokens)
    x = (torch.randn(tokens, k, generator=g) * 0.3).half()
    ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
    pw = torch.rand(tokens * top, generator=g)
    plan, _, _ = kernels.moe_plan_large(ids.reshape(-1).cuda(), 0, experts, 64)
    pairs = ids.reshape(-1).tolist()
    want = torch.stack([dense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
    order = plan[0].cpu().long()
    y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
    kernels.gguf_moe_gemm(x.cuda(), w, wk, k, y, plan, row_div=top, pair_weight=pw.cuda())
    close(y, want * pw.double()[:, None])
    h = torch.zeros(tokens * top, n, dtype=torch.float16, device="cuda")
    kernels.gguf_moe_gemm(x.cuda(), w, wk, k, h, plan, row_div=top, compact=2)
    close(h, want[order], rtol=2e-3)
    xp = x[order // top].cuda()
    kernels.gguf_moe_gemm(xp, w, wk, k, y, plan, pair_weight=pw.cuda(), compact=3)
    close(y, want[order] * pw.double()[order][:, None])


@pytest.mark.parametrize("kind", PLANAR)
def test_planar_repack_round_trips(kind):
    from seventy.ops import kernels

    k = k_for(kind) * 2
    blocks = torch.from_numpy(random_blocks(kind, 2 * 3 * (k // gguf.BLOCKS[kind][0]), 3)).reshape(2, 3, -1).cuda()
    back, base = kernels.gguf_unplanar(kernels.gguf_planar(blocks, kind), kernels.GGUF_PLANAR[kind], k)
    assert base == kind
    assert torch.equal(back, blocks)


def test_linear_rows_past_one_launch_match_single_rows():
    """A GGUF Linear with 40 or 100 rows (a verify step of several sequences: GGUF_ROWS rows per launch) gives each
    row bit for bit what that row gives alone, and the FP64 product of the dequantized weight."""
    from seventy.model.layers import Linear

    from seventy.ops import kernels

    for kind in ("Q8_0", "Q8_0T", "Q4_K"):
        n, k = 96, 512
        w, wk, dense = weights("Q8_0" if kind == "Q8_0T" else kind, False, 1, n, k, 7)
        lin = Linear.from_gguf(kernels.gguf_tile(w[0], k) if kind == "Q8_0T" else w[0], kind, k)
        g = torch.Generator().manual_seed(3)
        for rows in (40, 100):
            x = (torch.randn(rows, k, generator=g) * 0.3).half().cuda()
            y = lin(x)
            alone = torch.cat([lin(x[i : i + 1]) for i in range(rows)])
            assert torch.equal(y, alone), (kind, rows)
            close(y.float(), x.double().cpu() @ dense[0].T, rtol=2e-3)


@pytest.mark.parametrize("n,k", [(96, 320), (64, 64), (2048, 512), (256, 8192), (5120, 512), (6144, 1024),
                                 (12288, 512)])
def test_q8_0_tiles_match_fp64_in_any_rows(n, k):
    """Dense Q8_0 in tiles (Q8_0T): the FP64 product of the dequantized weight for 64 rows, and each row bit for bit
    the same alone and in 2 to 63 rows (the staged kernel up to 6 rows; from 9 rows the kernel of one warp per 8
    rows on weights of 160 tiles or more and above 32 rows on any weight, else the 32-row kernel; its half-step
    variant where that takes fewer waves, e.g. 384 tiles at 25 to 32 rows, and two groups of 8 rows per warp at 41 to
    48 rows on 384 tiles; on fewer than 160 tiles of at least 32 steps (256 x 8192) the 32-row kernel in half steps
    at 9 to 16, 17 to 24 (64 steps or more) and 33 to 40 rows; k 8192 does not fit the staged kernel); an FP16 output
    is the FP32 output rounded."""
    from seventy.ops import kernels

    w, _, dense = weights("Q8_0", False, 1, n, k, n + k)
    t = kernels.gguf_tile(w[0], k)
    g = torch.Generator().manual_seed(k)
    x = (torch.randn(64, k, generator=g) * 0.3).half().cuda()
    full = torch.zeros(64, n, dtype=torch.float32, device="cuda")
    kernels.gguf_gemv(x, t, "Q8_0T", k, full)
    close(full, x.double().cpu() @ dense[0].T)
    for rows in (1, 2, 5, 6, 7, 8, 9, 16, 17, 31, 32, 33, 40, 41, 48, 63):
        part = torch.zeros(rows, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x[:rows], t, "Q8_0T", k, part)
        assert torch.equal(part, full[:rows]), rows
        alone = torch.zeros(1, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x[rows - 1 : rows], t, "Q8_0T", k, alone)
        assert torch.equal(alone[0], full[rows - 1]), rows
    half = torch.zeros(5, n, dtype=torch.float16, device="cuda")
    kernels.gguf_gemv(x[:5], t, "Q8_0T", k, half)
    assert torch.equal(half, full[:5].half())


def test_q8_0_tiles_round_trip():
    """gguf_untile undoes gguf_tile (also for rows in any order), and gguf_dequant reads the tiles as the Q8_0
    rows."""
    from seventy.ops import kernels

    n, k = 160, 192
    w, _, _ = weights("Q8_0", False, 1, n, k, 5)
    t = kernels.gguf_tile(w[0], k)
    assert t.shape == w[0].shape
    assert torch.equal(kernels.gguf_untile(t, k), w[0])
    order = torch.randperm(n, generator=torch.Generator().manual_seed(1)).cuda()
    assert torch.equal(kernels.gguf_untile(t, k, order[:40]), w[0][order[:40]])
    assert torch.equal(kernels.gguf_dequant(t, "Q8_0T", k), kernels.gguf_dequant(w[0], "Q8_0", k))


@pytest.mark.parametrize("k", [256, 512, 1024, 2048])
@pytest.mark.parametrize("tokens", [1, 5])
def test_expert_tiles_match_fp64(tokens, k):
    """Q4_K, Q5_K and Q6_K experts in 32-row tiles (GGUF_TILED) on gguf_kt_kernel, with 1 to 8 steps per row (1
    to 4 splits) and 96 rows (a partial block): a plan's products with pair weights and the fused gate, up and SwiGLU
    match the FP64 products of the dequantized weights, the same from a pointer table, and each pair bit for bit the
    same as in a step of one token."""
    from seventy.ops import kernels

    for kind in TILED:
        experts, n, top = 6, 96, 2
        w, _, dense = weights(kind, False, experts, n, k, tokens + k + len(kind))
        u, _, udense = weights(kind, False, experts, n, k, 7 * tokens + k + len(kind))
        tk = kernels.GGUF_TILED[kind]
        tw, tu = kernels.gguf_tile_k(w, kind), kernels.gguf_tile_k(u, kind)
        g = torch.Generator().manual_seed(tokens + k)
        x = (torch.randn(tokens, k, generator=g) * 0.3).half()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
        pw = torch.rand(tokens * top, generator=g).cuda()
        plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, experts, 8)
        one = kernels.moe_plan(ids[:1].reshape(-1).cuda(), 0, experts, 8)
        pairs = ids.reshape(-1).tolist()
        y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x.cuda(), tw, tk, k, y, plan, row_div=top, pair_weight=pw)
        gate = torch.stack([dense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
        close(y, gate * pw.double().cpu()[:, None])
        ptrs = torch.tensor([tw[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda")
        yp = torch.zeros_like(y)
        kernels.gguf_gemv(x.cuda(), tw, tk, k, yp, plan, row_div=top, pair_weight=pw, ptrs=ptrs)
        assert torch.equal(yp, y), kind
        y1 = torch.zeros(top, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x[:1].cuda(), tw, tk, k, y1, one, row_div=top, pair_weight=pw[:top])
        assert torch.equal(y1, y[:top]), kind
        up = torch.stack([udense[e] @ x[p // top].double() for p, e in enumerate(pairs)])
        f = min(1.0, (3e4 / float(gate.abs().max() * up.abs().max())) ** 0.5)
        xs = (x.double() * f).half()
        gate = torch.stack([dense[e] @ xs[p // top].double() for p, e in enumerate(pairs)])
        up = torch.stack([udense[e] @ xs[p // top].double() for p, e in enumerate(pairs)])
        h = torch.zeros(tokens * top, n, dtype=torch.float16, device="cuda")
        kernels.gguf_gemv_swiglu(xs.cuda(), tw, tu, tk, k, h, plan, row_div=top)
        g16, u16 = gate.half().double(), up.half().double()
        close(h, g16 / (1 + torch.exp(-g16)) * u16, rtol=2e-3)
        uptrs = torch.tensor([tu[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda")
        hp = torch.zeros_like(h)
        kernels.gguf_gemv_swiglu(xs.cuda(), tw, tu, tk, k, hp, plan, row_div=top, gate_ptrs=ptrs, up_ptrs=uptrs)
        assert torch.equal(hp, h), kind
        h1 = torch.zeros(top, n, dtype=torch.float16, device="cuda")
        kernels.gguf_gemv_swiglu(xs[:1].cuda(), tw, tu, tk, k, h1, one, row_div=top)
        assert torch.equal(h1, h[:top]), kind


def test_expert_tiles_in_the_other_kernels():
    """The prefill expert GEMM reads the tiles (GGUF_TILED) bit for bit as the GGUF rows;
    gguf_untile_k undoes gguf_tile_k, and gguf_dequant reads the tiles."""
    from seventy.ops import kernels

    for kind in TILED:
        experts, n, k, top, tokens = 3, 160, 512, 2, 40
        w, _, _ = weights(kind, False, experts, n, k, 11 + len(kind))
        tk = kernels.GGUF_TILED[kind]
        tw = kernels.gguf_tile_k(w, kind)
        back, base = kernels.gguf_untile_k(tw, tk)
        assert base == kind and torch.equal(back, w)
        assert torch.equal(kernels.gguf_dequant(tw[1], tk, k), kernels.gguf_dequant(w[1], kind, k))
        g = torch.Generator().manual_seed(len(kind))
        x = (torch.randn(tokens, k, generator=g) * 0.3).half().cuda()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int().reshape(-1).cuda()
        pw = torch.rand(tokens * top, generator=g).cuda()
        plan, _, _ = kernels.moe_plan_large(ids, 0, experts, 64)
        a, b = (torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda") for _ in range(2))
        kernels.gguf_moe_gemm(x, w, kind, k, a, plan, row_div=top, pair_weight=pw)
        kernels.gguf_moe_gemm(x, tw, tk, k, b, plan, row_div=top, pair_weight=pw)
        assert torch.equal(a, b), kind


@pytest.mark.parametrize("k", [256, 1024, 2048])
def test_dense_tiles_match_fp64(k):
    """Dense Q4_K, Q5_K and Q6_K weights in 32-row tiles on gguf_kt_kernel without a plan (1 to 32 rows of x,
    8 per slot): FP16 and FP32 outputs (the column slice of a wider output) match the FP64 products, and each row of x
    gives the same sums alone as in any number of rows."""
    from seventy.ops import kernels

    for kind in TILED:
        n = 96
        w, _, dense = weights(kind, False, 1, n, k, k + len(kind))
        tw, tk = kernels.gguf_tile_k(w[0], kind), kernels.GGUF_TILED[kind]
        g = torch.Generator().manual_seed(k)
        x = (torch.randn(32, k, generator=g) * 0.3).half().cuda()
        want = x.double().cpu() @ dense[0].T
        alone = torch.zeros(1, n, dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x[5:6], tw, tk, k, alone)
        for m in (1, 5, 8, 13, 32):
            wide = torch.zeros(m, n + 40, dtype=torch.float32, device="cuda")
            kernels.gguf_gemv(x[:m], tw, tk, k, wide[:, 20 : 20 + n])
            close(wide[:, 20 : 20 + n], want[:m])
            assert bool((wide[:, :20] == 0).all()) and bool((wide[:, 20 + n :] == 0).all())
            if m > 5:
                assert torch.equal(wide[5:6, 20 : 20 + n], alone), (kind, m)
            h = torch.zeros(m, n, dtype=torch.float16, device="cuda")
            kernels.gguf_gemv(x[:m], tw, tk, k, h)
            close(h, want[:m].half().double(), rtol=1e-3)


def test_dense_tiles_untile_and_dequant_on_the_gpu():
    """gguf_untile_k_gpu gives the GGUF rows of the tiles (as gguf_untile_k), and gguf_dequant reads the
    tiles."""
    from seventy.ops import kernels

    for kind in TILED:
        n, k = 128, 1024
        w, _, _ = weights(kind, False, 1, n, k, 3 + len(kind))
        tw, tk = kernels.gguf_tile_k(w[0], kind), kernels.GGUF_TILED[kind]
        back, base = kernels.gguf_untile_k_gpu(tw, tk, k)
        assert base == kind and torch.equal(back, w[0])
        assert torch.equal(kernels.gguf_dequant(tw, tk, k), kernels.gguf_dequant(w[0], kind, k))


IQ = ["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_XS"]


def _pairs_alone(kernels, x, w, kind, k, ids, top, pw, half_out=False):
    """Each pair's product on the general kernel without a plan (one activation row: the block shape of the planned
    kernel), times its pair weight (FP32), or FP16 without pair weights."""
    pairs = ids.reshape(-1).tolist()
    out = []
    for p, e in enumerate(pairs):
        alone = torch.zeros(1, w.shape[1], dtype=torch.float16 if half_out else torch.float32, device="cuda")
        kernels.gguf_gemv(x[p // top : p // top + 1], w[e], kind, k, alone)
        out.append(alone[0] if pw is None else alone[0] * pw[p])
    return torch.stack(out)


@pytest.mark.parametrize("k", [512, 768, 1024, 2048, 4096, 1280])
def test_iq_decode_kernel_keeps_the_bits_of_the_general_kernel(k):
    """Planned i-quant decode products on GGUF rows (the general kernel) and on 8-row tiles (GGUF_IQ_TILED:
    gguf_iq_kernel, 1 to 4 steps on one warp per row group with all steps staged, more on 2 warps in staged chunks;
    IQ4_XS on 1 or 4 warps with the activations read directly; k 1280 with 5 steps stays on the general kernel),
    directly and from a pointer table, with pair weights (FP32) and without (FP16): each pair bit for bit what the
    general kernel gives the expert's rows for that activation row alone, for slots of 1 to 8 pairs (an expert with
    more than 8 pairs takes several slots)."""
    from seventy.ops import kernels

    for kind in IQ:
        experts, n, top, tokens = 5, 64, 3, 13
        w, _, _ = weights(kind, False, experts, n, k, k + len(kind))
        tw, tk = kernels.gguf_tile_k(w, kind), kernels.GGUF_IQ_TILED[kind]
        g = torch.Generator().manual_seed(k)
        x = (torch.randn(tokens, k, generator=g) * 0.3).half().cuda()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
        ids[:4] = torch.tensor([0, 1, 2], dtype=torch.int32)
        pw = torch.rand(tokens * top, generator=g).cuda()
        plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, experts, 8)
        want = _pairs_alone(kernels, x, w, kind, k, ids, top, pw)
        want16 = _pairs_alone(kernels, x, w, kind, k, ids, top, None, half_out=True)
        for weight, wk in ((w, kind), (tw, tk)):
            y = torch.full((tokens * top, n), float("nan"), dtype=torch.float32, device="cuda")
            kernels.gguf_gemv(x, weight, wk, k, y, plan, row_div=top, pair_weight=pw)
            assert torch.equal(y, want), (kind, wk)
            ptrs = torch.tensor([weight[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda")
            yp = torch.full_like(y, float("nan"))
            kernels.gguf_gemv(x, weight, wk, k, yp, plan, row_div=top, pair_weight=pw, ptrs=ptrs)
            assert torch.equal(yp, want), (kind, wk)
            h = torch.full((tokens * top, n), float("nan"), dtype=torch.float16, device="cuda")
            kernels.gguf_gemv(x, weight, wk, k, h, plan, row_div=top)
            assert torch.equal(h, want16), (kind, wk)


def _swiglu_alone(kernels, x, w, u, kind, k, ids, top):
    """Each pair's fused gate, up and SwiGLU on the general kernel without a plan (seventy_gguf_gemv_swiglu with one
    activation row: the block shape of the planned kernel), FP16 [pairs, n]."""
    from seventy.ops._lib import check, lib

    n = w.shape[1]
    out = torch.full((ids.numel(), n), float("nan"), dtype=torch.float16, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    for p, e in enumerate(ids.reshape(-1).tolist()):
        row = x[p // top : p // top + 1].contiguous()
        check("gguf_gemv_swiglu", lib().seventy_gguf_gemv_swiglu(
            out[p].data_ptr(), n, row.data_ptr(), 1, k, n, 1, kernels.GGUF_TYPE_IDS[kind], None, w[e].data_ptr(),
            None, u[e].data_ptr(), 0, None, None, None, None, None, 1, 0, stream))
    return out


@pytest.mark.parametrize("k", [512, 1024, 2048, 2560, 2304])
def test_iq_swiglu_keeps_the_bits_of_the_general_kernel(k):
    """Planned fused gate, up and SwiGLU of the i-quant types (gguf_gemv_swiglu on gguf_iq_kernel: 1 to 4 steps on one
    warp, more on two warps when 2 divides the steps; k 2304 with 9 steps stays on the general kernel) on GGUF rows and
    on 8-row tiles, directly and from pointer tables: each pair bit for bit what the general kernel gives the gate and
    up rows of its expert for that activation row alone, for slots of 1 to 8 pairs."""
    from seventy.ops import kernels

    for kind in IQ:
        experts, n, top, tokens = 5, 64, 3, 13
        w, _, _ = weights(kind, False, experts, n, k, k + 3 * len(kind))
        u, _, _ = weights(kind, False, experts, n, k, k + 5 * len(kind))
        tk = kernels.GGUF_IQ_TILED[kind]
        tw, tu = kernels.gguf_tile_k(w, kind), kernels.gguf_tile_k(u, kind)
        g = torch.Generator().manual_seed(k + 1)
        x = (torch.randn(tokens, k, generator=g) * 0.1).half().cuda()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
        ids[:4] = torch.tensor([0, 1, 2], dtype=torch.int32)
        plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, experts, 8)
        want = _swiglu_alone(kernels, x, w, u, kind, k, ids, top)
        assert torch.equal(_swiglu_alone(kernels, x, tw, tu, tk, k, ids, top), want), kind
        for gw, uw, wk in ((w, u, kind), (tw, tu, tk)):
            h = torch.full((tokens * top, n), float("nan"), dtype=torch.float16, device="cuda")
            kernels.gguf_gemv_swiglu(x, gw, uw, wk, k, h, plan, row_div=top)
            assert torch.equal(h, want), (kind, wk)
            gp = torch.tensor([gw[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda")
            up = torch.tensor([uw[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda")
            hp = torch.full_like(h, float("nan"))
            kernels.gguf_gemv_swiglu(x, gw, uw, wk, k, hp, plan, row_div=top, gate_ptrs=gp, up_ptrs=up)
            assert torch.equal(hp, want), (kind, wk)


@pytest.mark.parametrize("k", [2048, 2560])
def test_swiglu_variants_keep_the_bits_of_the_general_kernel(k):
    """Every variant of gguf_gemv_swiglu on the 8-row tiles of the grid i-quant types (kernels.GGUF_SWIGLU_TABLE: 0
    the default rule, 1 the general kernel, 2 all steps staged, 3 steps staged in chunks; 2 at k 2560 does not fit
    and takes the general kernel), directly and from pointer tables: each pair bit for bit what the general kernel
    gives the gate and up rows of its expert for that activation row alone, for slots of 1 to 8 pairs."""
    from seventy.ops import kernels

    for kind in [kind for kind in IQ if kind != "IQ4_XS"]:
        experts, n, top, tokens = 5, 64, 3, 13
        w, _, _ = weights(kind, False, experts, n, k, k + 7 * len(kind))
        u, _, _ = weights(kind, False, experts, n, k, k + 9 * len(kind))
        tk = kernels.GGUF_IQ_TILED[kind]
        tw, tu = kernels.gguf_tile_k(w, kind), kernels.gguf_tile_k(u, kind)
        g = torch.Generator().manual_seed(k + 2)
        x = (torch.randn(tokens, k, generator=g) * 0.1).half().cuda()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
        ids[:4] = torch.tensor([0, 1, 2], dtype=torch.int32)
        plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, experts, 8)
        want = _swiglu_alone(kernels, x, w, u, kind, k, ids, top)
        gp = torch.tensor([tw[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda")
        up = torch.tensor([tu[e].data_ptr() for e in range(experts)], dtype=torch.int64, device="cuda")
        for variant in range(4):
            h = torch.full((tokens * top, n), float("nan"), dtype=torch.float16, device="cuda")
            kernels.gguf_gemv_swiglu(x, tw, tu, tk, k, h, plan, row_div=top, variant=variant)
            assert torch.equal(h, want), (kind, variant)
            hp = torch.full_like(h, float("nan"))
            kernels.gguf_gemv_swiglu(x, tw, tu, tk, k, hp, plan, row_div=top, gate_ptrs=gp, up_ptrs=up,
                                     variant=variant)
            assert torch.equal(hp, want), (kind, variant)


def test_swiglu_variant_follows_the_table(monkeypatch):
    """gguf_swiglu_variant: the entry of the least step of GGUF_PAIR_STEPS that holds the local pairs, 0 past 512
    pairs and for a shape outside the table."""
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "GGUF_SWIGLU_TABLE", {("IQ1_MT", 512, 2048): (0, 1, 2, 3, 2, 1, 3, 2, 1)})
    got = [kernels.gguf_swiglu_variant("IQ1_MT", 512, 2048, p) for p in (1, 2, 3, 4, 5, 8, 9, 33, 512, 513)]
    assert got == [0, 0, 1, 1, 2, 2, 3, 1, 1, 0]
    assert kernels.gguf_swiglu_variant("IQ1_MT", 512, 2560, 4) == 0


@pytest.mark.parametrize("k", [512, 2048])
def test_iq_decode_blocks_that_take_several_slots(k):
    """A plan with more live slots than the grid has block rows (4096 rows: 32 or 64 block rows; 96 experts of about
    7 pairs: each block of gguf_iq_kernel takes several slots, and with the first step loaded early loads the first
    step of its next slot at the end of the current one; k 2048: the fused SwiGLU of 8 steps on gguf_iq_kernel): every
    pair bit for bit the general kernel's product for its activation row alone, with pair weights (FP32), and FP16
    rows for the fused SwiGLU."""
    from seventy.ops import kernels

    for kind in IQ:
        experts, n, top, tokens = 96, 4096, 4, 160
        w = torch.from_numpy(random_blocks(kind, experts * n * k // 256, 31 + len(kind)).reshape(experts, n, -1))
        w = w.cuda()
        tw, tk = kernels.gguf_tile_k(w, kind), kernels.GGUF_IQ_TILED[kind]
        g = torch.Generator().manual_seed(len(kind))
        x = (torch.randn(tokens, k, generator=g) * 0.3).half().cuda()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
        pw = torch.rand(tokens * top, generator=g).cuda()
        plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, experts, 8)
        assert int(plan[4].item()) > 64
        want = _pairs_alone(kernels, x, w, kind, k, ids, top, pw)
        y = torch.full((tokens * top, n), float("nan"), dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x, tw, tk, k, y, plan, row_div=top, pair_weight=pw)
        assert torch.equal(y, want), kind
        u = torch.from_numpy(random_blocks(kind, experts * n * k // 256, 37 + len(kind)).reshape(experts, n, -1))
        u = kernels.gguf_tile_k(u.cuda(), kind)
        h = torch.full((tokens * top, n), float("nan"), dtype=torch.float16, device="cuda")
        kernels.gguf_gemv_swiglu(x, tw, u, tk, k, h, plan, row_div=top)
        assert torch.equal(h, _swiglu_alone(kernels, x, tw, u, tk, k, ids, top)), kind


@pytest.mark.parametrize("k", [512, 2048])
def test_iq_tiles_read_bit_for_bit_as_the_rows(k):
    """The 8-row i-quant tiles (GGUF_IQ_TILED) give the GGUF rows' bits on the general kernel without a plan (1 to
    29 activation rows), in the fused gate, up and SwiGLU, and in the prefill expert GEMM."""
    from seventy.ops import kernels

    for kind in IQ:
        experts, n, top, tokens = 3, 96, 2, 40
        w, _, _ = weights(kind, False, experts, n, k, 5 + len(kind))
        u, _, _ = weights(kind, False, experts, n, k, 9 + len(kind))
        tk = kernels.GGUF_IQ_TILED[kind]
        tw, tu = kernels.gguf_tile_k(w, kind), kernels.gguf_tile_k(u, kind)
        g = torch.Generator().manual_seed(k + len(kind))
        x = (torch.randn(tokens, k, generator=g) * 0.1).half().cuda()
        for cols in (1, 8, 20, 29):
            a, b = (torch.zeros(cols, n, dtype=torch.float32, device="cuda") for _ in range(2))
            kernels.gguf_gemv(x[:cols], w[1], kind, k, a)
            kernels.gguf_gemv(x[:cols], tw[1], tk, k, b)
            assert torch.equal(a, b), (kind, cols)
        ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int().reshape(-1).cuda()
        plan = kernels.moe_plan(ids[: 5 * top], 0, experts, 8)
        h, ht = (torch.zeros(5 * top, n, dtype=torch.float16, device="cuda") for _ in range(2))
        kernels.gguf_gemv_swiglu(x[:5], w, u, kind, k, h, plan, row_div=top)
        kernels.gguf_gemv_swiglu(x[:5], tw, tu, tk, k, ht, plan, row_div=top)
        assert torch.equal(h, ht), kind
        pw = torch.rand(tokens * top, generator=g).cuda()
        big, _, _ = kernels.moe_plan_large(ids, 0, experts, 64)
        a, b = (torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda") for _ in range(2))
        kernels.gguf_moe_gemm(x, w, kind, k, a, big, row_div=top, pair_weight=pw)
        kernels.gguf_moe_gemm(x, tw, tk, k, b, big, row_div=top, pair_weight=pw)
        assert torch.equal(a, b), kind


def test_iq_decode_weights_are_the_reference_values():
    """One-hot activation rows read the i-quant decode kernel's weights out of its products (each sum holds one exact
    product with 1.0): on GGUF rows and on tiles they equal gguf.dequantize (FP32) bit for bit."""
    from seventy.ops import kernels

    for kind in IQ:
        n, k = 32, 512
        w, _, _ = weights(kind, False, 1, n, k, 77 + len(kind))
        ref = torch.from_numpy(gguf.dequantize(w[0].cpu().numpy().reshape(n * k // 256, -1), kind)).reshape(n, k)
        tw, tk = kernels.gguf_tile_k(w, kind), kernels.GGUF_IQ_TILED[kind]
        eye = torch.eye(k, dtype=torch.float16, device="cuda")
        ids = torch.zeros(k, dtype=torch.int32, device="cuda")
        plan = kernels.moe_plan(ids, 0, 1, 8)
        ones = torch.ones(k, device="cuda")
        for weight, wk in ((w, kind), (tw, tk)):
            got = torch.zeros(k, n, dtype=torch.float32, device="cuda")
            kernels.gguf_gemv(eye, weight, wk, k, got, plan, pair_weight=ones)
            assert torch.equal(got.T.cpu(), ref), (kind, wk)


def test_iq_tiles_round_trip_and_dequant():
    """gguf_untile_k (CPU and GPU) undoes gguf_tile_k of the i-quant types, and gguf_dequant reads the tiles as
    the rows."""
    from seventy.ops import kernels

    for kind in IQ:
        n, k = 64, 1024
        w, _, _ = weights(kind, False, 2, n, k, 13 + len(kind))
        tw, tk = kernels.gguf_tile_k(w, kind), kernels.GGUF_IQ_TILED[kind]
        assert tw.shape == w.shape and not torch.equal(tw, w)
        back, base = kernels.gguf_untile_k(tw.cpu(), tk)
        assert base == kind and torch.equal(back, w.cpu())
        back, base = kernels.gguf_untile_k_gpu(tw[1], tk, k)
        assert base == kind and torch.equal(back, w[1])
        assert torch.equal(kernels.gguf_dequant(tw[1], tk, k), kernels.gguf_dequant(w[1], kind, k))


def _q2_0_pair(n: int, k: int, seed: int):
    """Random Q2_0 rows [n, k] on the GPU as GGUF rows and repacked (Q2_0P), and the FP64 dequantized weights."""
    w, _, dense = weights("Q2_0", False, 1, n, k, seed)
    from seventy.ops import kernels

    return w[0], kernels.gguf_planar(w[0], "Q2_0"), dense[0]


@pytest.mark.parametrize("n,k", [(96, 2048), (2056, 2048), (2048, 3072)])
@pytest.mark.parametrize("fp32", [False, True])
def test_q2_0_planar_dense_rows_keep_the_bits_of_the_gguf_rows(n, k, fp32):
    """Dense Q2_0P products of 1 to 32 activation rows (gguf_q2p_kernel from 2048 weight rows, the general kernel with
    2 row tiles per warp below that, the general kernel itself) give each output bit for bit what the general kernel
    gives the same weights as GGUF rows (Q2_0), and match FP64; weight rows past the last block of 32 included."""
    from seventy.ops import kernels

    rows, planar, dense = _q2_0_pair(n, k, n + k)
    g = torch.Generator().manual_seed(k)
    x = (torch.randn(32, k, generator=g) * 0.3).half()
    dtype = torch.float32 if fp32 else torch.float16
    for m in range(1, 33):
        want = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
        kernels.gguf_gemv(x[:m].cuda(), rows, "Q2_0", k, want)
        got = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
        kernels.gguf_gemv(x[:m].cuda(), planar, "Q2_0P", k, got)
        assert torch.equal(got, want), (n, k, m)
        if fp32:
            close(got, x[:m].double() @ dense.T)


@pytest.mark.parametrize("n,k", [(1028, 4096), (2052, 5120), (2048, 17408)])
@pytest.mark.parametrize("fp32", [False, True])
def test_q2_0_planar_short_rows_keep_the_bits_of_the_gguf_rows(n, k, fp32):
    """Dense Q2_0P products of 1 to 8 activation rows with k from 4096 (gguf_q2r_kernel up to 3 rows: 1 chain per
    quad-pair below 2048 weight rows, 2 from there; at k 17408 2 rows without the row of zeros, 3 rows on
    gguf_q2p_kernel) give each output bit for bit what the general kernel gives the same weights as GGUF rows (Q2_0),
    and match FP64; weight counts that are not a multiple of 8 included."""
    from seventy.ops import kernels

    rows, planar, dense = _q2_0_pair(n, k, n + k)
    g = torch.Generator().manual_seed(k + 1)
    x = (torch.randn(8, k, generator=g) * 0.3).half()
    dtype = torch.float32 if fp32 else torch.float16
    for m in range(1, 9):
        want = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
        kernels.gguf_gemv(x[:m].cuda(), rows, "Q2_0", k, want)
        got = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
        kernels.gguf_gemv(x[:m].cuda(), planar, "Q2_0P", k, got)
        assert torch.equal(got, want), (n, k, m)
        if fp32:
            close(got, x[:m].double() @ dense.T)


@pytest.mark.parametrize("n,m", [(1024, 1), (1024, 3), (2048, 1), (2048, 2), (2048, 3)])
def test_q2_0_planar_dense_short_rows_run_on_the_row_block_kernel(n, m):
    """Dense Q2_0P products of 1 to 3 activation rows with 1024 weight rows or more and k from 4096 run on
    gguf_q2r_kernel."""
    from torch.profiler import ProfilerActivity, profile

    from seventy.ops import kernels

    _, planar, _ = _q2_0_pair(n, 4096, m)
    x = torch.randn(m, 4096, device="cuda").half()
    out = torch.empty(m, n, dtype=torch.float16, device="cuda")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        kernels.gguf_gemv(x, planar, "Q2_0P", 4096, out)
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert any("gguf_q2r_kernel" in name for name in names), names


@pytest.mark.parametrize("n,k", [(1028, 2048), (2056, 4096), (2048, 3072)])
@pytest.mark.parametrize("fp32", [False, True])
def test_q2_0_planar_dense_33_to_64_rows_keep_the_bits_of_the_gguf_rows(n, k, fp32):
    """Dense Q2_0P products of 33 to 64 activation rows in one call (gguf_q2w_kernel, or 32 rows and the rest) give
    each output bit for bit what the general kernel gives the same weights as GGUF rows (Q2_0) in calls of 32 rows, and
    match FP64; weight rows past the last block of 32 included."""
    from seventy.ops import kernels

    rows, planar, dense = _q2_0_pair(n, k, n + k + 64)
    g = torch.Generator().manual_seed(k + 64)
    x = (torch.randn(64, k, generator=g) * 0.3).half().cuda()
    dtype = torch.float32 if fp32 else torch.float16
    for m in range(33, 65):
        want = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
        for r0 in range(0, m, 32):
            kernels.gguf_gemv(x[r0:min(m, r0 + 32)], rows, "Q2_0", k, want[r0:min(m, r0 + 32)])
        got = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
        kernels.gguf_gemv(x[:m], planar, "Q2_0P", k, got)
        assert torch.equal(got, want), (n, k, m)
        if fp32:
            close(got, x[:m].double().cpu() @ dense.T)


@pytest.mark.parametrize("m", [33, 40, 41, 48, 57, 64])
def test_q2_0_planar_dense_rows_above_32_run_in_one_launch(m):
    """Dense Q2_0P products of 33 to 48 and of 57 to 64 activation rows with k a multiple of 1024 run in one launch
    of gguf_q2w_kernel."""
    from torch.profiler import ProfilerActivity, profile

    from seventy.ops import kernels

    _, planar, _ = _q2_0_pair(2048, 2048, m)
    x = torch.randn(m, 2048, device="cuda").half()
    out = torch.empty(m, 2048, dtype=torch.float16, device="cuda")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        kernels.gguf_gemv(x, planar, "Q2_0P", 2048, out)
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert sum("gguf_q2w_kernel" in name for name in names) == 1 and not any("gemv" in name for name in names), names


@pytest.mark.parametrize("m", [1, 3, 9, 20, 32])
def test_q2_0_planar_dense_rows_run_on_the_q2_0_kernel(m):
    """Dense Q2_0P products with 2048 weight rows or more and k 2048 run on gguf_q2p_kernel at every step size up to
    32 rows."""
    from torch.profiler import ProfilerActivity, profile

    from seventy.ops import kernels

    _, planar, _ = _q2_0_pair(2048, 2048, m)
    x = torch.randn(m, 2048, device="cuda").half()
    out = torch.empty(m, 2048, dtype=torch.float16, device="cuda")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        kernels.gguf_gemv(x, planar, "Q2_0P", 2048, out)
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert any("gguf_q2p_kernel" in name for name in names), names
