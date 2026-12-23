"""The int8 products of seventy_gguf_gemv (kernels.gguf_gemv with an int8 config, csrc/gguf_gemv.cu) on the layouts
of the exact kernel: for every layout and config, the products of a plan are the exact kernel's products of the
activations rounded to Q8_1 (kernels.gguf_q8_1, then FP16), up to the FP16 rounding of those values; the same bits
in every run; pointer tables and FP16 outputs; configs that do not fit take the exact products; and the table rule
of kernels.gguf_int8_config."""

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.ops import kernels_available

GPU = torch.cuda.is_available() and kernels_available()
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")]
KINDS = ["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0",
         "Q5_0"]
CONFIGS = ([1 | lg << 2 | pf for lg in range(4) for pf in (0, 16)] + [3 | lg << 2 for lg in range(4)])
BOUND = 2e-3
"""Largest difference to the reference over its largest value: the int8 kernels add the integer products exactly,
the reference rounds each Q8_1 value to FP16 (2^-11 relative) before its exact products."""


def random_blocks(kind: str, count: int, seed: int) -> np.ndarray:
    """count random blocks of kind with small finite scales (as tests/test_gguf.py)."""
    from test_gguf import random_blocks as blocks

    return blocks(kind, count, seed)


def layout(w: torch.Tensor, kind: str):
    """The exact kernel's layout of GGUF expert rows w [experts, n, bytes] (as the loaders) and its type name."""
    from seventy.ops import kernels

    if kind in kernels.GGUF_EXPERT_TILED:
        return kernels.gguf_tile_k(w.clone(), kind), kernels.GGUF_EXPERT_TILED[kind]
    if kind in kernels.GGUF_PLANAR:
        return kernels.gguf_planar(w.clone(), kind), kernels.GGUF_PLANAR[kind]
    return w, kind


def rounded(x: torch.Tensor) -> torch.Tensor:
    """x rounded to Q8_1 blocks (kernels.gguf_q8_1) and back to FP16."""
    from seventy.ops import kernels

    q = kernels.gguf_q8_1(x)
    b = q.reshape(q.shape[0], x.shape[1] // 32, 36)
    d = b[:, :, 0:2].contiguous().view(torch.float16).float()
    return (b[:, :, 4:].contiguous().view(torch.int8).float() * d).reshape(x.shape).half()


def case(kind: str, k: int, seed: int, experts: int = 6, n: int = 256, tokens: int = 9, top: int = 3):
    """Weights in the exact layout, activations, routing (slots of 1 to 8 pairs), pair weights and plan."""
    from seventy.ops import kernels

    values = gguf.BLOCKS[kind][0]
    w = torch.from_numpy(random_blocks(kind, experts * n * (k // values), seed).reshape(experts, n, -1)).cuda()
    w, lk = layout(w, kind)
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(tokens, k, generator=g) * 0.5).half().cuda()
    ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int()
    ids[: tokens // 2, 0] = 0
    pw = torch.rand(tokens * top, generator=g).cuda()
    plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, experts, 8)
    return w, lk, x, pw, plan, top, n


@pytest.mark.parametrize("kind", KINDS)
def test_int8_products_are_the_products_of_the_rounded_activations(kind):
    """Every config of the int8 kernels (one weight row per lane with 1 to 8 warps over k and one or two units in
    flight; 8-row tiles, 1 to 8 tiles per warp): within BOUND of the exact kernel on the rounded activations, not the
    exact kernel's output on x, the same bits in a second run. Row lengths with whole 256-value steps, and for the
    32-value types one with a half step."""
    from seventy.ops import kernels

    lengths = [512, 1152] if gguf.BLOCKS[kind][0] == 32 else [512, 2304]
    for k in lengths:
        w, lk, x, pw, plan, top, n = case(kind, k, 7 + k + len(kind))
        ref = torch.full((x.shape[0] * top, n), float("nan"), dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(rounded(x), w, lk, k, ref, plan, row_div=top, pair_weight=pw)
        exact = torch.full_like(ref, float("nan"))
        kernels.gguf_gemv(x, w, lk, k, exact, plan, row_div=top, pair_weight=pw)
        scale = float(ref.abs().max())
        for cfg in CONFIGS:
            got = torch.full_like(ref, float("nan"))
            kernels.gguf_gemv(x, w, lk, k, got, plan, row_div=top, pair_weight=pw, int8=cfg)
            assert torch.isfinite(got).all(), (kind, k, cfg)
            assert float((got - ref).abs().max()) <= BOUND * scale, (kind, k, cfg)
            assert not torch.equal(got, exact), (kind, k, cfg)
            again = torch.full_like(ref, float("nan"))
            kernels.gguf_gemv(x, w, lk, k, again, plan, row_div=top, pair_weight=pw, int8=cfg)
            assert torch.equal(got, again), (kind, k, cfg)


@pytest.mark.parametrize("kind", ["IQ2_XXS", "Q4_K", "Q8_0"])
def test_int8_products_take_pointer_tables_and_fp16_rows(kind):
    """The experts through a pointer table and FP16 output rows (no pair weights): the same values as the stacked
    experts with pair weights of 1."""
    from seventy.ops import kernels

    w, lk, x, _, plan, top, n = case(kind, 512, 3)
    ptrs = torch.tensor([w[e].data_ptr() for e in range(w.shape[0])], dtype=torch.int64, device="cuda")
    ones = torch.ones(x.shape[0] * top, device="cuda")
    for cfg in (1, 1 | 3 << 2 | 16, 3 | 1 << 2):
        want = torch.full((x.shape[0] * top, n), float("nan"), dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x, w, lk, 512, want, plan, row_div=top, pair_weight=ones, int8=cfg)
        got = torch.full((x.shape[0] * top, n), float("nan"), dtype=torch.float16, device="cuda")
        kernels.gguf_gemv(x, w, lk, 512, got, plan, row_div=top, ptrs=ptrs, int8=cfg)
        torch.testing.assert_close(got.float(), want.half().float(), rtol=0, atol=0)


def test_int8_configs_that_do_not_fit_take_the_exact_products():
    """IQ2_S tiles at k 4096 (staged rows and grid over 48 KB of shared memory) and a layout without int8 kernels
    (Q6_KP): the exact kernel's bits."""
    from seventy.ops import kernels

    for kind, lk_force, k in (("IQ2_S", None, 4096), ("Q6_K", "Q6_KP", 512)):
        w, lk, x, pw, plan, top, n = case(kind, k, 5)
        if lk_force is not None:
            raw = torch.from_numpy(random_blocks(kind, 6 * n * (k // 256), 5).reshape(6, n, -1)).cuda()
            w, lk = kernels.gguf_planar(raw, kind), lk_force
        exact = torch.full((x.shape[0] * top, n), float("nan"), dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x, w, lk, k, exact, plan, row_div=top, pair_weight=pw)
        got = torch.full_like(exact, float("nan"))
        kernels.gguf_gemv(x, w, lk, k, got, plan, row_div=top, pair_weight=pw, int8=1)
        assert torch.equal(got, exact), kind


def test_int8_config_follows_the_table(monkeypatch):
    """gguf_int8_config: the entry of the least step of GGUF_INT8_STEPS that holds the tokens, 0 past 64 tokens and
    for a shape outside the table."""
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "GGUF_INT8_TABLE", {("Q4_KT", 4096, 768): (0, 1, 5, 9, 13, 17, 21)})
    got = [kernels.gguf_int8_config("Q4_KT", 4096, 768, t) for t in (1, 2, 3, 4, 5, 8, 9, 33, 64, 65)]
    assert got == [0, 1, 5, 5, 9, 9, 13, 21, 21, 0]
    assert kernels.gguf_int8_config("Q4_KT", 4096, 512, 4) == 0
