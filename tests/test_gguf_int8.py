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


@pytest.mark.parametrize("kind", KINDS)
def test_int8_products_of_a_pair_do_not_depend_on_the_plan(kind):
    """Every int8 config (and the exact kernel) gives a token's pairs the same bits in a plan of 9 tokens (slots of 1
    to 8 pairs) and in the plan of that token alone, so --exact-drafts can give every row of a step the int8 products
    of a 1-token step; also llama.cpp's int8 products of the GGUF rows (moe.gguf_int8_products, and gate and up with
    SwiGLU, kernels.gguf_gate_up) where they take the type. Outputs NaN before each launch."""
    from seventy.model import moe
    from seventy.ops import kernels

    k = 512
    w, lk, x, pw, plan, top, n = case(kind, k, 11 + len(kind))
    g = torch.Generator().manual_seed(len(kind))
    ids = torch.stack([torch.randperm(6, generator=g)[:top] for _ in range(x.shape[0])]).int()
    ids[: x.shape[0] // 2, 0] = 0
    plan = kernels.moe_plan(ids.reshape(-1).cuda(), 0, 6, 8)
    alone_plans = [kernels.moe_plan(ids[t].cuda(), 0, 6, 8) for t in range(x.shape[0])]
    for cfg in [0] + CONFIGS:
        full = torch.full((x.shape[0] * top, n), float("nan"), dtype=torch.float32, device="cuda")
        kernels.gguf_gemv(x, w, lk, k, full, plan, row_div=top, pair_weight=pw, int8=cfg)
        for t in range(x.shape[0]):
            one = torch.full((top, n), float("nan"), dtype=torch.float32, device="cuda")
            kernels.gguf_gemv(x[t : t + 1], w, lk, k, one, alone_plans[t], row_div=top,
                              pair_weight=pw[t * top : (t + 1) * top].contiguous(), int8=cfg)
            assert torch.equal(one, full[t * top : (t + 1) * top]), (kind, cfg, t)
    if not moe.gguf_int8_takes(kind, k):
        return
    raw = torch.from_numpy(random_blocks(kind, 6 * n * (k // gguf.BLOCKS[kind][0]), 13).reshape(6, n, -1)).cuda()
    full = torch.full((x.shape[0] * top, n), float("nan"), dtype=torch.float32, device="cuda")
    moe.gguf_int8_products(x, raw, kind, k, full, plan, row_div=top, pair_weight=pw)
    for t in range(x.shape[0]):
        one = torch.full((top, n), float("nan"), dtype=torch.float32, device="cuda")
        moe.gguf_int8_products(x[t : t + 1], raw, kind, k, one, alone_plans[t], row_div=top,
                               pair_weight=pw[t * top : (t + 1) * top].contiguous())
        assert torch.equal(one, full[t * top : (t + 1) * top]), (kind, "rows", t)
    up = torch.from_numpy(random_blocks(kind, 6 * n * (k // gguf.BLOCKS[kind][0]), 17).reshape(6, n, -1)).cuda()
    xq = kernels.gguf_q8_1(x)
    full = kernels.gguf_gate_up(xq, raw, up, kind, k, plan, x.shape[0] * top, top)
    for t in range(x.shape[0]):
        one = kernels.gguf_gate_up(xq[t : t + 1], raw, up, kind, k, alone_plans[t], top, top)
        assert torch.equal(one, full[t * top : (t + 1) * top]), (kind, "gate_up", t)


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
    """gguf_int8_config: the entry of the least step of GGUF_PAIR_STEPS that holds the local pairs, 0 without pairs,
    past 512 pairs and for a shape outside the table; local_pairs: tokens x experts per token x the local share,
    rounded up, at least 1."""
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "GGUF_INT8_TABLE", {("Q4_KT", 4096, 768): (1, 5, 9, 13, 17, 21, 3, 7, 11)})
    got = [kernels.gguf_int8_config("Q4_KT", 4096, 768, p) for p in (0, 1, 2, 3, 4, 5, 8, 9, 33, 256, 257, 512, 513)]
    assert got == [0, 1, 1, 5, 5, 9, 9, 13, 21, 7, 11, 11, 0]
    assert kernels.gguf_int8_config("Q4_KT", 4096, 512, 4) == 0
    assert [kernels.local_pairs(t, 8, 128, 256) for t in (0, 1, 2, 64)] == [0, 4, 8, 256]
    assert kernels.local_pairs(1, 10, 171, 512) == 4 and kernels.local_pairs(1, 8, 1, 256) == 1


def test_the_repeatable_mode_keeps_the_gguf_products_exact(monkeypatch):
    """--repeatable (kernels.ROW_INVARIANT) with --gguf-int8: the int8 tables pick a config by the step size (local
    pairs, rows of a dense product), so a row would take int8 products in one step and exact ones in another. In the
    mode every int8 lookup gives 0 (the exact products); the SwiGLU variants (the same bits) stay. With
    kernels.PROMPT_DEFAULT (--exact-drafts) the lookups keep the tables, and every step takes the entry of a 1-token
    step (kernels.int8_tokens), so each row gets the products of a 1-token step at the default settings."""
    from seventy.ops import kernels

    entry = (1, 5, 9, 13, 17, 21, 3, 7, 11)
    monkeypatch.setattr(kernels, "GGUF_INT8_TABLE", {("Q4_KT", 4096, 768): entry})
    monkeypatch.setattr(kernels, "GGUF_INT8_SWIGLU_TABLE", {("Q4_KT", 4096, 768): entry})
    monkeypatch.setattr(kernels, "GGUF_SWIGLU_TABLE", {("IQ2_XST", 640, 2560): (0, 0, 3, 3, 3, 3, 3, 3, 3)})
    monkeypatch.setattr(kernels, "GGUF_INT8_DENSE_TABLE", {("Q6_KT", 3072, 512): (13, 13, 13, 13)})
    lookups = (lambda: kernels.gguf_int8_config("Q4_KT", 4096, 768, 4),
               lambda: kernels.gguf_int8_swiglu_config("Q4_KT", 4096, 768, 4),
               lambda: kernels.gguf_int8_dense_config("Q6_KT", 3072, 512, 2))
    assert [f() for f in lookups] == [5, 5, 13]
    assert [kernels.int8_tokens(t) for t in (0, 1, 9, 64)] == [0, 1, 9, 64]
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    assert [f() for f in lookups] == [0, 0, 0]
    assert kernels.gguf_swiglu_variant("IQ2_XST", 640, 2560, 8) == 3
    assert [kernels.int8_tokens(t) for t in (0, 1, 9, 64)] == [0, 1, 9, 64]
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", True)
    assert [f() for f in lookups] == [5, 5, 13]
    assert [kernels.int8_tokens(t) for t in (0, 1, 9, 64)] == [0, 1, 1, 1]


@pytest.mark.parametrize("kinds", [("Q4_K", "Q4_K", "Q6_K"), ("IQ2_XXS", "IQ3_S", "Q4_K"), ("Q4_0", "Q4_0", "Q4_0")])
def test_qwen_moe_int8_takes_the_table_on_the_exact_layouts(kinds, monkeypatch):
    """--gguf-int8 (moe.GGUF_INT8) on moe.MoE (the Qwen family, MiniCPM5, MTP layers): the experts keep the exact
    kernel's layouts; decode steps take the int8 configs of kernels.GGUF_INT8_TABLE (here an entry for each
    projection: within 3e-2 of the exact layer's largest value and not its bits; with an empty table the exact bits);
    gate and up of one type stay on the fused exact kernel unless kernels.GGUF_INT8_SWIGLU_TABLE has their shape;
    prompt steps keep the exact products (the same bits). Rows that the exact kernel does not take (here Q4_0 with
    kernels.gguf_gemv_fits false for it, as for rows of 32 values that are not a multiple of 64) keep llama.cpp's int8
    products of the GGUF rows (gguf_int8)."""
    from seventy.model import moe
    from seventy.ops import cpu_experts, kernels
    from seventy.parallel import Parallel
    from test_moe_host_tiles import CFG, PREFIX, _Checkpoint

    ckpt = _Checkpoint(dict(zip(("gate", "up", "down"), kinds)), 5)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    fits = kernels.gguf_gemv_fits
    monkeypatch.setattr(kernels, "gguf_gemv_fits", lambda kind, k: kind != "Q4_0" and fits(kind, k))
    exact = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    monkeypatch.setattr(moe, "GGUF_INT8", True)
    layer = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    assert [kind for _, kind, _ in layer.gguf.values()] == [kind for _, kind, _ in exact.gguf.values()]
    assert layer.gguf_exact == exact.gguf_exact and layer.int8_configs == exact.gguf_exact
    assert layer.gguf_int8 == (not exact.gguf_exact) and not exact.gguf_int8
    inputs = {t: (torch.randn(t, CFG.hidden_size, generator=torch.Generator().manual_seed(t)) * 0.05).half().cuda()
              for t in (1, 7, 150)}
    if exact.gguf_exact:
        assert all(torch.equal(layer(x), exact(x)) for x in inputs.values())
        monkeypatch.setattr(kernels, "GGUF_INT8_TABLE", {(kind, w.shape[-2], k): (1, 9, 3, 13, 21, 5, 1, 9, 3)
                                                         for w, kind, k in layer.gguf.values()})
    for t, x in inputs.items():
        got, ref = layer(x), exact(x)
        assert torch.isfinite(got).all(), t
        if t <= moe.SMALL_TOKENS:
            assert float((got.float() - ref.float()).abs().max()) <= 3e-2 * float(ref.float().abs().max()), t
            assert not torch.equal(got, ref), t
        else:
            assert torch.equal(got, ref), t
    if exact.gguf_exact and kinds[0] == kinds[1]:
        fused = layer(inputs[1])
        w, kind, k = layer.gguf["gate"]
        monkeypatch.setattr(kernels, "GGUF_INT8_SWIGLU_TABLE", {(kind, w.shape[-2], k): (5,) * 9})
        got, ref = layer(inputs[1]), exact(inputs[1])
        assert float((got.float() - ref.float()).abs().max()) <= 3e-2 * float(ref.float().abs().max())
        assert not torch.equal(got, fused)


DENSE_SCRIPT = """
import sys
import torch
from seventy.model import layers
from test_gguf import random_blocks
g = torch.Generator().manual_seed(3)
x = (torch.randn(5, 512, generator=g) * 0.5).half().cuda()
q6 = torch.from_numpy(random_blocks("Q6_K", 64 * 2, 4).reshape(64, -1)).cuda()
lins = [layers.Linear.from_gguf(q6, "Q6_K", 512),
        layers.Linear.dense_q8((torch.randn(96, 512, generator=g) * 0.02).half().cuda())]
sys.stdout.write(" ".join(str(int(lin(x).view(torch.int16).long().sum())) + lin.gguf[0][1] for lin in lins))
"""


def test_dense_gguf_layers_keep_their_products_with_gguf_int8(tmp_path):
    """--gguf-int8 (SEVENTY_GGUF_INT8=1, read when the modules load) leaves the dense GGUF layers on the exact kernel
    and its layouts outside kernels.GGUF_INT8_DENSE_TABLE (llama.cpp's int8 kernels were slower there): a GGUF part
    (Linear.from_gguf) and a --dense-q8 weight (Linear.dense_q8, the tiles of Q8_0T) give the same bits with and
    without it."""
    import os
    import subprocess
    import sys

    tests = os.path.dirname(os.path.abspath(__file__))
    runs = []
    for flag in ("0", "1"):
        env = {**os.environ, "SEVENTY_GGUF_INT8": flag,
               "PYTHONPATH": os.pathsep.join(p for p in (os.environ.get("PYTHONPATH"), tests) if p)}
        runs.append(subprocess.run([sys.executable, "-c", DENSE_SCRIPT], env=env, capture_output=True, text=True,
                                   check=True).stdout)
    assert runs[0] == runs[1] and "Q8_0T" in runs[0], runs


@pytest.mark.parametrize("kinds", [("IQ2_XXS", "IQ2_XXS", "IQ3_S"), ("Q4_K", "Q4_K", "Q6_K")])
def test_int8_products_read_experts_in_host_memory(kinds, monkeypatch):
    """--gguf-int8 with --expert-offload: the int8 configs read the experts that stay in host memory through the
    pointer tables of the exact layouts. Decode steps of moe.MoE (the Qwen family) and of the latent MoE of Mistral 5
    Nano with half of the experts in host memory give the bits of the same layer with every expert on the GPU, and
    the int8 products (not the exact bits)."""
    from seventy.model import latent_moe as lm
    from seventy.model import moe
    from seventy.ops import cpu_experts, kernels
    from seventy.parallel import Parallel
    from test_latent_moe_gguf import SPEC, _inputs, _layer
    from test_moe_host_tiles import CFG, EXPERTS, PREFIX, _Checkpoint

    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "EXPERT_POOL", 4)
    ckpt = _Checkpoint(dict(zip(("gate", "up", "down"), kinds)), 11)
    _, lckpt = _layer({"w1": kinds[0], "w2": kinds[2]}, 12)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    exact = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    lexact = lm.LatentMoE(SPEC, lckpt, "layers.0", Parallel(), "cuda", offload=0.0)
    monkeypatch.setattr(moe, "GGUF_INT8", True)
    gpu = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    lgpu = lm.LatentMoE(SPEC, lckpt, "layers.0", Parallel(), "cuda", offload=0.0)
    table = {(kind, w.shape[-2], k): (1, 9, 3, 13, 21, 5, 1, 9, 3)
             for layer in (gpu, lgpu) for w, kind, k in layer.gguf.values()}
    monkeypatch.setattr(kernels, "GGUF_INT8_TABLE", table)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    host = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    lhost = lm.LatentMoE(SPEC, lckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    assert host.gate_up.host[0].numel() and host.gate_up.on_gpu < EXPERTS and host.int8_configs
    assert lhost.gate_up.host is not None and lhost.gguf_int8
    for t in (1, 7):
        x = (torch.randn(t, CFG.hidden_size, generator=torch.Generator().manual_seed(t)) * 0.05).half().cuda()
        got = host(x)
        assert torch.isfinite(got).all() and torch.equal(got, gpu(x)) and not torch.equal(got, exact(x)), t
        r, f = (v.cuda() for v in _inputs(t, 30 + t))
        got = lhost(r, f)
        assert torch.isfinite(got).all() and torch.equal(got, lgpu(r, f)) and not torch.equal(got, lexact(r, f)), t


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_dense_int8_products_follow_the_dense_table(kind, monkeypatch):
    """With --gguf-int8, a dense GGUF product of up to 8 rows of x whose shape is in kernels.GGUF_INT8_DENSE_TABLE runs
    on the int8 kernel over the plan of one slot: within 3e-2 of the exact product's largest value and not its bits;
    9 or more rows, or a shape outside the table, give the exact bits."""
    from seventy.model import layers
    from seventy.ops import kernels

    n, k = 256, 2048
    raw = torch.from_numpy(random_blocks(kind, n * (k // 256), 13).reshape(n, -1)).cuda()
    tiled = kernels.gguf_tile_k(raw, kind)
    lk = kernels.GGUF_TILED[kind]
    lin = layers.Linear.from_gguf(tiled, lk, k)
    xs = {t: (torch.randn(t, k, generator=torch.Generator().manual_seed(t)) * 0.3).half().cuda() for t in (1, 3, 8, 9)}
    exact = {t: lin(x) for t, x in xs.items()}
    monkeypatch.setattr(layers, "GGUF_INT8", True)
    assert all(torch.equal(lin(x), exact[t]) for t, x in xs.items())
    monkeypatch.setattr(kernels, "GGUF_INT8_DENSE_TABLE", {(lk, n, k): (1, 5, 9, 29)})
    for t, x in xs.items():
        got = lin(x)
        if t <= 8:
            assert float((got.float() - exact[t].float()).abs().max()) <= 3e-2 * float(exact[t].float().abs().max())
            assert not torch.equal(got, exact[t]), t
        else:
            assert torch.equal(got, exact[t]), t


def test_dense_int8_layers_with_an_fp16_part_load_and_compute(monkeypatch):
    """With --gguf-int8 and a dense int8 table entry, a Linear of a Q4_K part and an FP16 part (rows that the GGUF file
    keeps in BF16 or F16, as the gate rows of a Gated DeltaNet projection) loads (the table lookup skips the FP16
    part) and gives the exact FP16 columns and the int8 product of the Q4_K columns."""
    import numpy as np

    from seventy.model import layers
    from seventy.ops import kernels

    n, k, extra = 256, 2048, 64
    raw = random_blocks("Q4_K", n * (k // 256), 17).reshape(n, -1)
    f16 = (torch.randn(extra, k, generator=torch.Generator().manual_seed(4)) * 0.02).half()

    class Ckpt:
        def out_rows(self, module):
            return n if module == "q" else extra

        def is_nvfp4(self, module):
            return False

        def gguf_part(self, module, rows=None, cols=None):
            return (np.ascontiguousarray(raw), "Q4_K", k) if module == "q" else None

        def linear_part(self, module, rows=None, cols=None):
            return f16

    monkeypatch.setattr(layers, "GGUF_INT8", True)
    monkeypatch.setattr(kernels, "GGUF_INT8_DENSE_TABLE", {("Q4_KT", n, k): (29, 29, 29, 29)})
    lin = layers.Linear(Ckpt(), [layers.Source("q"), layers.Source("g")], torch.float16, "cuda")
    assert [kind for _, kind, _ in lin.gguf] == ["Q4_KT", "F16"]
    x = (torch.randn(3, k, generator=torch.Generator().manual_seed(5)) * 0.3).half().cuda()
    got = lin(x)
    monkeypatch.setattr(layers, "GGUF_INT8", False)
    want = lin(x)
    assert torch.equal(got[:, n:], want[:, n:]) and not torch.equal(got[:, :n], want[:, :n])
    scale = float(want[:, :n].float().abs().max())
    assert float((got[:, :n].float() - want[:, :n].float()).abs().max()) <= 3e-2 * scale
