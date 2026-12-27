"""Routed experts computed on the CPU (seventy/ops/cpu_experts.py, csrc/cpu) against FP64 products of the
CPU-dequantized GGUF blocks: the row kernel of each GGUF type, a layer of experts in both rounding modes (the hidden
values rounded to FP16 where the GPU kernels round them), rows that give the same bits in a call of any number of
rows, the MXFP4 layout of Mistral's checkpoints, the step in a CUDA graph, the GPU's planar and tiled forms of the
GGUF rows, and the gated experts (SwiGLU, SiTU-GLU) with one row per pick. SEVENTY_TEST_NANO_GGUF_DIR (a folder of a
Mistral 5 Nano GGUF build, as for tests/test_nemochonk_gguf.py) adds a check on real expert blocks."""

import ctypes
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from seventy import gguf, mxfp4
from seventy.ops import cpu_experts

pytestmark = pytest.mark.skipif(not cpu_experts.cpu_supported(), reason="needs a CPU with AVX-512")

LATENT, HIDDEN = 768, 4096
KINDS = ["Q8_0", "MXFP4", "IQ4_NL", "IQ4_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M",
         "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q5_0", "Q2_0", "Q4_0", "Q4_1", "Q5_1"]
FORMS = {"Q8_0P": "Q8_0", "IQ4_NLP": "IQ4_NL", "Q2_0P": "Q2_0", "Q6_KP": "Q6_K", "Q4_KT": "Q4_K", "Q5_KT": "Q5_K",
         "Q6_KT": "Q6_K"}


def random_rows(kind: str, rows: int, values: int, seed: int) -> np.ndarray:
    """Random rows uint8 [rows, bytes] of kind with small finite scales (tests/test_gguf.py)."""
    from test_gguf import random_blocks

    per_row = values // gguf.BLOCKS[kind][0]
    return random_blocks(kind, rows * per_row, seed).reshape(rows, -1)


def fp64(rows: np.ndarray, kind: str) -> torch.Tensor:
    """The FP64 dequantized values of GGUF rows."""
    return torch.from_numpy(gguf.dequantize(rows, kind).astype(np.float64))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tokens", [1, 3, 6])
def test_row_kernel_matches_fp64(kind, tokens):
    k = 768
    rows = random_rows(kind, 40, k, seed=len(kind) + tokens)
    x = (torch.randn(tokens, k, generator=torch.Generator().manual_seed(tokens)) * 0.5).half().float()
    got = cpu_experts.dot(kind, rows, x).double()
    w = fp64(rows, kind)
    want = w @ x.double().T
    scale = w.abs() @ x.double().abs().T
    assert float(((got - want).abs() / scale).max()) < 1e-6


def reference(up: dict, down: dict, lat: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, clamp: float,
              mode: int) -> torch.Tensor:
    """FP64 products with the GPU kernels' FP16 roundings of the hidden values (mode: cpu_experts.MODE_*), for the
    experts in up and down (FP64 [hidden, latent] and [latent, hidden] by expert)."""
    t, k = ids.shape
    y = torch.zeros(t, lat.shape[1], dtype=torch.float64)
    x = lat.double()
    for i in range(t):
        for j in range(k):
            e = int(ids[i, j])
            if e not in up:
                continue
            h = up[e] @ x[i]
            if mode == cpu_experts.MODE_GGUF:
                h = h.half().double()
            if clamp > 0:
                h = clamp * torch.tanh(h / clamp)
            h = (torch.relu(h) ** 2).half().double()
            y[i] += float(weights[i, j]) * (down[e] @ h)
    return y


def layer_case(up_kind, down_kind, clamp, mode, tokens, k, experts=6, seed=0):
    layer = cpu_experts.CpuExpertLayer(up_kind, down_kind, experts + 2, LATENT, HIDDEN, clamp, mode=mode)
    up, down = {}, {}
    for e in range(experts):
        u = random_rows(up_kind, HIDDEN, LATENT, seed + 2 * e)
        d = random_rows(down_kind, LATENT, HIDDEN, seed + 2 * e + 1)
        layer.load([e], u, d)
        up[e], down[e] = fp64(u, up_kind), fp64(d, down_kind)
    gen = torch.Generator().manual_seed(seed)
    lat = (torch.randn(tokens, LATENT, generator=gen) * 4.0).half()
    ids = torch.stack([torch.randperm(experts + 2, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    got = layer.run(lat, ids, weights).double()
    want = reference(up, down, lat, ids, weights, clamp, mode)
    return float((got - want).norm() / want.norm())


@pytest.mark.parametrize("up_kind,down_kind", [("IQ2_XXS", "IQ1_S"), ("IQ2_XS", "IQ2_S"), ("MXFP4", "IQ3_S"),
                                               ("MXFP4", "IQ3_XXS"), ("MXFP4", "MXFP4"), ("Q4_K", "Q6_K")])
@pytest.mark.parametrize("mode", [cpu_experts.MODE_GGUF, cpu_experts.MODE_NVFP4])
def test_layer_matches_fp64_with_the_gpu_roundings(up_kind, down_kind, mode):
    err = layer_case(up_kind, down_kind, 16.0, mode, tokens=3, k=4)
    assert err < 1e-4, f"relative error {err:.3e}"


def test_layer_groups_tokens_of_one_expert():
    err = layer_case("IQ2_XXS", "IQ2_XS", 16.0, cpu_experts.MODE_GGUF, tokens=9, k=6, experts=4)
    assert err < 1e-4, f"relative error {err:.3e}"


def test_layer_rows_do_not_depend_on_the_other_rows():
    """Each row gives the same bits alone and in a call of more rows whose earlier rows bring up its experts in
    another order (a plain decode step against a speculative verify step of the same tokens), also with picks of
    experts that the layer does not hold."""
    experts, k, tokens = 6, 4, 8
    layer = cpu_experts.CpuExpertLayer("IQ2_XXS", "IQ2_XS", experts + 2, LATENT, HIDDEN, 16.0)
    for e in range(experts):
        layer.load([e], random_rows("IQ2_XXS", HIDDEN, LATENT, 60 + 2 * e),
                   random_rows("IQ2_XS", LATENT, HIDDEN, 61 + 2 * e))
    gen = torch.Generator().manual_seed(12)
    lat = (torch.randn(tokens, LATENT, generator=gen) * 4.0).half()
    ids = torch.stack([torch.randperm(experts + 2, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    full = layer.run(lat, ids, weights)
    for i in range(tokens):
        assert torch.equal(layer.run(lat[i : i + 1], ids[i : i + 1], weights[i : i + 1])[0], full[i]), f"row {i}"
    for rows in (2, 3, 5):
        assert torch.equal(layer.run(lat[-rows:], ids[-rows:], weights[-rows:]), full[-rows:]), f"{rows} rows"


def gpu_form(rows: np.ndarray, form: str) -> np.ndarray:
    """GGUF rows [experts, rows, bytes] (or [rows, bytes]) of FORMS[form] in the GPU's form (kernels.gguf_planar,
    kernels.gguf_tile_k); rows of a type without one (form = the type) as they are."""
    from seventy.ops import kernels

    if form not in FORMS:
        return rows
    t = torch.from_numpy(np.ascontiguousarray(rows))
    if form.endswith("T"):
        return kernels.gguf_tile_k(t, FORMS[form]).numpy()
    return kernels.gguf_planar(t, FORMS[form]).numpy()


@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("k", [512, 768])
def test_gpu_forms_unpack_to_the_gguf_rows(form, k):
    if k % gguf.BLOCKS[FORMS[form]][0]:
        pytest.skip("rows of whole blocks only")
    rows = random_rows(FORMS[form], 64, k, seed=k + len(form))
    assert np.array_equal(cpu_experts.unpack(form, gpu_form(rows, form), k), rows)


@pytest.mark.parametrize("kind", ["Q8_0", "Q5_0", "Q2_0", "IQ4_NL", "IQ4_XS", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
                                  "Q4_0", "Q4_1", "Q5_1"])
@pytest.mark.parametrize("tokens", [1, 3, 6])
def test_32_row_products_have_the_bits_of_the_row_kernel(kind, tokens):
    """The 32-row block products (GGUF rows, and the GPU forms of the type) give each row's sums in the order of the
    row kernel: the same bits (the GPU pool of the expert cache copies these numerics)."""
    k = 512
    rows = random_rows(kind, 32, k, seed=len(kind) + 7 * tokens)
    x = (torch.randn(tokens, k, generator=torch.Generator().manual_seed(tokens)) * 0.5).half().float()
    want = cpu_experts.dot(kind, rows, x)
    assert torch.equal(cpu_experts.dot32(kind, rows, x), want)
    for form, base in FORMS.items():
        if base == kind:
            assert torch.equal(cpu_experts.dot32(form, gpu_form(rows, form), x), want), form


def gated_reference(gate: dict, up: dict, down: dict, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                    act: int, caps=(1.0, 1.0), scales=None) -> torch.Tensor:
    """FP64 products of gated experts with the GPU kernels' FP16 roundings: one row per pick (zero for experts not in
    gate), the gate and up products times the pick's scale, rounded, the activation rounded."""
    t, k = ids.shape
    y = torch.zeros(t * k, x.shape[1], dtype=torch.float64)
    xd = x.double()
    for i in range(t):
        for j in range(k):
            e = int(ids[i, j])
            if e not in gate:
                continue
            s = 1.0 if scales is None else float(scales[i, j])
            g = (gate[e] @ xd[i] * s).half().double()
            u = (up[e] @ xd[i] * s).half().double()
            if act == cpu_experts.ACT_SWIGLU:
                h = g * torch.sigmoid(g) * u
            else:
                h = caps[0] * torch.tanh(g / caps[0]) * torch.sigmoid(g) * caps[1] * torch.tanh(u / caps[1])
            y[i * k + j] = float(weights[i, j]) * (down[e] @ h.half().double())
    return y


def gated_case(kinds, act, fused, tokens, k, forms=None, caps=(1.0, 1.0), scaled=False, experts=6, seed=3):
    """Relative error of a gated layer (kinds: gate, up, down GGUF types; forms: their GPU forms in the store, or
    None) against gated_reference."""
    dim, width = 512, 1152 if kinds[2] in ("Q8_0", "IQ4_NL", "Q5_0", "MXFP4") else 1024
    stored = forms or kinds
    layer = cpu_experts.CpuExpertLayer(stored[1], stored[2], experts + 2, dim, width, 0.0, act=act,
                                       gate_type=stored[0], fused=int(fused), caps=caps, pairs=True, scaled=scaled)
    gate, up, down = {}, {}, {}
    for e in range(experts):
        g = random_rows(kinds[0], width, dim, seed + 3 * e)
        u = random_rows(kinds[1], width, dim, seed + 3 * e + 1)
        d = random_rows(kinds[2], dim, width, seed + 3 * e + 2)
        gate[e], up[e], down[e] = fp64(g, kinds[0]), fp64(u, kinds[1]), fp64(d, kinds[2])
        if forms:
            g, u, d = gpu_form(g, forms[0]), gpu_form(u, forms[1]), gpu_form(d, forms[2])
        if fused:
            layer.load([e], np.concatenate((g, u)), d)
        else:
            layer.load([e], g, d, u)
    gen = torch.Generator().manual_seed(seed)
    spread = max(float(gate[0].std()), float(up[0].std())) * dim**0.5
    x = (torch.randn(tokens, dim, generator=gen) * 3.0 / spread).half()
    ids = torch.stack([torch.randperm(experts + 2, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    scales = torch.rand(tokens, k, generator=gen) * 4.0 if scaled else None
    got = layer.run(x, ids, weights, scales).double()
    want = gated_reference(gate, up, down, x, ids, weights, act, caps, scales)
    return float((got - want).norm() / want.norm())


@pytest.mark.parametrize("kinds,forms", [(("Q4_K", "Q4_K", "Q6_K"), ("Q4_KT", "Q4_KT", "Q6_KT")),
                                         (("Q5_K", "Q4_K", "Q8_0"), ("Q5_KT", "Q4_KT", "Q8_0P")),
                                         (("IQ2_XXS", "IQ2_XXS", "Q6_K"), ("IQ2_XXS", "IQ2_XXS", "Q6_KP")),
                                         (("Q8_0", "Q8_0", "Q5_0"), ("Q8_0P", "Q8_0P", "Q5_0")),
                                         (("IQ4_XS", "IQ4_XS", "IQ4_NL"), None)])
@pytest.mark.parametrize("tokens,k", [(1, 8), (4, 8), (7, 3)])
def test_swiglu_layer_matches_fp64(kinds, forms, tokens, k):
    err = gated_case(kinds, cpu_experts.ACT_SWIGLU, False, tokens, k, forms)
    assert err < 1e-4, f"relative error {err:.3e}"


@pytest.mark.parametrize("kinds,forms", [(("Q4_K", "Q4_K", "Q5_0"), ("Q4_KT", "Q4_KT", "Q5_0")),
                                         (("IQ1_S", "IQ1_S", "IQ4_NL"), None),
                                         (("Q6_K", "Q6_K", "Q8_0"), ("Q6_KT", "Q6_KT", "Q8_0P"))])
@pytest.mark.parametrize("scaled", [False, True])
def test_situ_layer_matches_fp64(kinds, forms, scaled):
    err = gated_case(kinds, cpu_experts.ACT_SITU, True, 5, 8, forms, caps=(4.0, 6.0), scaled=scaled)
    assert err < 1e-4, f"relative error {err:.3e}"


def nvfp4_gemm(n: int, k: int, seed: int, scale: float = 1.0):
    """(GemmWeight of random NVFP4 rows [n, k] (nvfp4.pack_for_gemm), FP64 weights e2m1 e4m3 [n, k], the row factor
    alpha / 2^7 of the CPU)."""
    from seventy import nvfp4

    g = torch.Generator().manual_seed(seed)
    w = nvfp4.quantize(torch.randn(n, k, generator=g) * scale)
    gemm = nvfp4.pack_for_gemm([w])
    plain = nvfp4.dequantize(nvfp4.Nvfp4Weight(w.packed, w.scales, 1.0), torch.float32).double()
    return gemm, plain, float(gemm.alpha[0]) / nvfp4.GEMM_ALPHA_SHIFT


@pytest.mark.parametrize("tokens", [1, 3, 6])
def test_nvfp4_gemm_tiles_match_fp64(tokens):
    k = 512
    gemm, plain, _ = nvfp4_gemm(64, k, seed=tokens)
    x = (torch.randn(tokens, k, generator=torch.Generator().manual_seed(9)) * 0.5).half().float()
    for tile in range(2):
        got = cpu_experts.dot32("NVFP4G", gemm.wpk[tile].numpy(), x, gemm.wsc[tile].numpy()).double()
        w = plain[32 * tile : 32 * (tile + 1)]
        want, scale = w @ x.double().T, w.abs() @ x.double().abs().T
        assert float(((got - want).abs() / scale).max()) < 1e-6


def nvfp4_gemm32(n: int, k: int, seed: int, scale: float = 1.0):
    """nvfp4_gemm of weights whose scales repeat in pairs (repacked MXFP4), with the GEMM tiles' scales of one per 32
    values (moe.ExpertStack.to_gemm with scale_group 32: Mistral's checkpoint of Nano)."""
    from seventy import nvfp4

    g = torch.Generator().manual_seed(seed)
    w = nvfp4.quantize(torch.randn(n, k, generator=g) * scale)
    sc = w.scales.clone()
    sc[..., 1::2] = sc[..., 0::2]
    w = nvfp4.Nvfp4Weight(w.packed, sc, w.global_scale)
    gemm = nvfp4.pack_for_gemm([w])
    gemm.wsc = gemm.wsc[..., 0::2].contiguous()
    plain = nvfp4.dequantize(nvfp4.Nvfp4Weight(w.packed, sc, 1.0), torch.float32).double()
    return gemm, plain, float(gemm.alpha[0]) / nvfp4.GEMM_ALPHA_SHIFT


@pytest.mark.parametrize("tokens", [1, 4])
def test_nvfp4_tiles_with_a_scale_per_32_values_match_fp64(tokens):
    k = 512
    gemm, plain, _ = nvfp4_gemm32(64, k, seed=tokens + 30)
    x = (torch.randn(tokens, k, generator=torch.Generator().manual_seed(5)) * 0.5).half().float()
    for tile in range(2):
        got = cpu_experts.dot32("NVFP4G32", gemm.wpk[tile].numpy(), x, gemm.wsc[tile].numpy()).double()
        w = plain[32 * tile : 32 * (tile + 1)]
        want, scale = w @ x.double().T, w.abs() @ x.double().abs().T
        assert float(((got - want).abs() / scale).max()) < 1e-6


def test_latent_layer_of_mistral_nvfp4_tiles_matches_fp64():
    """The latent MoE layer of Mistral's checkpoint of Nano in the CPU store as the GPU keeps it (NVFP4 GEMM tiles
    with one scale per 32 values, row factors set per expert): the clamped squared ReLU of the FP32 up product
    (the NVFP4 kernels' rounding), rounded to FP16 once, and the weighted sums per token."""
    latent, hidden, experts, tokens, k, clamp = 256, 512, 4, 3, 2, 6.0
    layer = cpu_experts.CpuExpertLayer("NVFP4G32", "NVFP4G32", experts, latent, hidden, clamp,
                                       mode=cpu_experts.MODE_NVFP4)
    up, down = {}, {}
    for e in range(experts):
        w1, p1, a1 = nvfp4_gemm32(hidden, latent, seed=40 + e, scale=0.05)
        w2, p2, a2 = nvfp4_gemm32(latent, hidden, seed=50 + e, scale=0.05)
        layer.load([e], w1.wpk.numpy()[None], w2.wpk.numpy()[None], None, w1.wsc.numpy()[None], w2.wsc.numpy()[None])
        layer.set_alpha(0, [e], np.full((1, hidden), a1, np.float32))
        layer.set_alpha(1, [e], np.full((1, latent), a2, np.float32))
        up[e], down[e] = p1 * a1, p2 * a2
    gen = torch.Generator().manual_seed(8)
    x = (torch.randn(tokens, latent, generator=gen) * 2.0).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    got = layer.run(x, ids, weights).double()
    want = torch.zeros_like(got)
    for i in range(tokens):
        for j in range(k):
            e = int(ids[i, j])
            u = up[e] @ x[i].double()
            h = torch.relu(clamp * torch.tanh(u / clamp)) ** 2
            want[i] += float(weights[i, j]) * (down[e] @ h.half().double())
    err = float((got - want).norm() / want.norm())
    assert err < 1e-4, f"relative error {err:.3e}"


@pytest.mark.parametrize("interleaved", [False, True])
def test_nvfp4_gated_layer_matches_fp64(interleaved):
    """A gated layer of NVFP4 GEMM tiles: the gate and up rows of one stack (Qwen: the gate rows, then the up rows,
    SwiGLU with FP16 gate and up products; Inkling 2: alternating rows, SiTU-GLU on the FP32 products), the row
    factors set per expert, one row per pick."""
    dim, width, experts, tokens, k = 512, 1024, 4, 3, 2
    act = cpu_experts.ACT_SITU if interleaved else cpu_experts.ACT_SWIGLU
    mode = cpu_experts.MODE_NVFP4 if interleaved else cpu_experts.MODE_GGUF
    fused = cpu_experts.INTERLEAVED if interleaved else cpu_experts.FUSED_ROWS
    caps = (4.0, 6.0)
    layer = cpu_experts.CpuExpertLayer("NVFP4G", "NVFP4G", experts, dim, width, 0.0, act=act, gate_type="NVFP4G",
                                       fused=fused, caps=caps, pairs=True, mode=mode)
    gate, up, down = {}, {}, {}
    for e in range(experts):
        w1, p1, a1 = nvfp4_gemm(2 * width, dim, seed=10 + e, scale=0.05)
        w2, p2, a2 = nvfp4_gemm(dim, width, seed=20 + e, scale=0.05)
        layer.load([e], w1.wpk.numpy()[None], w2.wpk.numpy()[None], None, w1.wsc.numpy()[None], w2.wsc.numpy()[None])
        layer.set_alpha(0, [e], np.full((1, 2 * width), a1, np.float32))
        layer.set_alpha(1, [e], np.full((1, dim), a2, np.float32))
        rows = (p1[0::2], p1[1::2]) if interleaved else (p1[:width], p1[width:])
        gate[e], up[e], down[e] = rows[0] * a1, rows[1] * a1, p2 * a2
    gen = torch.Generator().manual_seed(4)
    x = (torch.randn(tokens, dim, generator=gen) * 0.5).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    got = layer.run(x, ids, weights).double()
    want = torch.zeros_like(got)
    for i in range(tokens):
        for j in range(k):
            e = int(ids[i, j])
            g, u = gate[e] @ x[i].double(), up[e] @ x[i].double()
            if not interleaved:
                g, u = g.half().double(), u.half().double()
                h = g * torch.sigmoid(g) * u
            else:
                h = caps[0] * torch.tanh(g / caps[0]) * torch.sigmoid(g) * caps[1] * torch.tanh(u / caps[1])
            want[i * k + j] = float(weights[i, j]) * (down[e] @ h.half().double())
    err = float((got - want).norm() / want.norm())
    assert err < 1e-4, f"relative error {err:.3e}"


def test_mxfp4_to_ggml_inverts_from_ggml():
    rows = random_rows("MXFP4", 8, 128, seed=3)
    w = mxfp4.from_ggml(torch.from_numpy(rows))
    assert np.array_equal(cpu_experts.mxfp4_to_ggml(w.packed, w.scales), rows)


def test_mxfp4_rows_keep_groups_far_below_the_largest_of_their_row():
    """The ggml rows of MXFP4 experts hold every value as stored, also a group 60 exponents below its row's largest
    (seventy 2.0.1 made such a group zero in these rows)."""
    rng = np.random.default_rng(7)
    packed = torch.from_numpy(rng.integers(0, 256, (16, 384), dtype=np.uint8))
    scales = torch.from_numpy(rng.integers(115, 131, (16, 24), dtype=np.uint8))
    scales[3, 5] = 60
    packed[3, 80:96] = 0x21
    rows = cpu_experts.mxfp4_to_ggml(packed, scales)
    want = mxfp4.dequantize(mxfp4.Mxfp4Weight(packed, scales), torch.float64)
    assert torch.equal(fp64(rows, "MXFP4"), want)
    assert float(want[3, 160:192].abs().min()) > 0.0


@pytest.mark.skipif(not os.environ.get("SEVENTY_TEST_NANO_GGUF_DIR"), reason="SEVENTY_TEST_NANO_GGUF_DIR is not set")
def test_real_nano_experts_match_fp64():
    g = gguf.GGUFFile(gguf.model_files(os.environ["SEVENTY_TEST_NANO_GGUF_DIR"])[0][0])
    up_t = next(t for t in g.tensors.values() if t.name.endswith("ffn_up_exps.weight"))
    down_t = g.tensors[up_t.name.replace("ffn_up_exps", "ffn_down_exps")]
    experts = up_t.dims[2]
    up_all = np.asarray(up_t.data).reshape(experts, HIDDEN, -1)
    down_all = np.asarray(down_t.data).reshape(experts, LATENT, -1)
    picks = [3, 77, 400]
    layer = cpu_experts.CpuExpertLayer(up_t.type, down_t.type, experts, LATENT, HIDDEN, 16.0)
    for e in picks:
        layer.load([e], up_all[e], down_all[e])
    up = {e: fp64(up_all[e], up_t.type) for e in picks}
    down = {e: fp64(down_all[e], down_t.type) for e in picks}
    gen = torch.Generator().manual_seed(4)
    lat = (torch.randn(2, LATENT, generator=gen) * 4.0).half()
    ids = torch.tensor([[3, 77, 5], [400, 3, 9]], dtype=torch.int32)
    weights = torch.rand(2, 3, generator=gen)
    got = layer.run(lat, ids, weights).double()
    want = reference(up, down, lat, ids, weights, 16.0, cpu_experts.MODE_GGUF)
    err = float((got - want).norm() / want.norm())
    assert err < 1e-4, f"{up_t.type}/{down_t.type}: relative error {err:.3e}"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_step_in_a_cuda_graph_matches_run():
    experts, k = 6, 4
    dev = torch.device("cuda")
    layer = cpu_experts.CpuExpertLayer("Q8_0", "Q8_0", experts, LATENT, HIDDEN, 16.0, device=dev, top_k=k)
    for e in range(experts):
        layer.load([e], random_rows("Q8_0", HIDDEN, LATENT, 10 + e), random_rows("Q8_0", LATENT, HIDDEN, 20 + e))
    gen = torch.Generator().manual_seed(6)
    lat = (torch.randn(2, LATENT, generator=gen) * 4.0).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(2)]).int()
    weights = torch.rand(2, k, generator=gen)
    want = layer.run(lat, ids, weights)
    lat_d, ids_d, w_d = lat.to(dev), ids.to(dev), weights.to(dev)
    eager = layer.step(lat_d, ids_d, w_d).clone()
    torch.cuda.synchronize()
    assert torch.equal(eager.cpu(), want)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer.step(lat_d, ids_d, w_d)
    lat_d.copy_(lat_d.flip(0))
    ids_d.copy_(ids_d.flip(0))
    w_d.copy_(w_d.flip(0))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), want.flip(0))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("up_kind,down_kind", [("IQ2_XXS", "IQ1_S"), ("IQ2_XS", "IQ2_S"), ("MXFP4", "IQ3_S")])
def test_cpu_layer_matches_the_gpu_gguf_kernels(up_kind, down_kind):
    """The CPU experts against the GPU's exact GGUF expert kernels (the decode path of LatentMoE._gguf_pairs) on the
    same blocks and inputs: equal up to the order of the FP32 sums (and the rare FP16 rounding of a hidden value
    that this order moves across a rounding boundary)."""
    from seventy.ops import kernels, latent_moe

    experts, tokens, k, dev = 12, 4, 10, torch.device("cuda")
    up = np.stack([random_rows(up_kind, HIDDEN, LATENT, 40 + e) for e in range(experts)])
    down = np.stack([random_rows(down_kind, LATENT, HIDDEN, 80 + e) for e in range(experts)])
    layer = cpu_experts.CpuExpertLayer(up_kind, down_kind, experts, LATENT, HIDDEN, 16.0)
    layer.load(list(range(experts)), up, down)
    gen = torch.Generator().manual_seed(9)
    lat = (torch.randn(tokens, LATENT, generator=gen) * 4.0).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    got = layer.run(lat, ids, weights).double()
    w1, w2 = torch.from_numpy(up).to(dev), torch.from_numpy(down).to(dev)
    flat = ids.reshape(-1).to(dev)
    plan = kernels.moe_plan(flat, 0, experts, 8)
    a = torch.empty(tokens * k, HIDDEN, dtype=torch.float16, device=dev)
    kernels.gguf_gemv(lat.to(dev), w1, up_kind, LATENT, a, plan, row_div=k)
    latent_moe.relu2_clamp(a, 16.0, out=a)
    y = torch.empty(tokens * k, LATENT, dtype=torch.float32, device=dev)
    kernels.gguf_gemv(a, w2, down_kind, HIDDEN, y, plan, pair_weight=weights.reshape(-1).to(dev))
    want = latent_moe.moe_latent_sum(y, flat, k, 0, experts).double().cpu()
    err = float((got - want).norm() / want.norm())
    assert err < 1e-5, f"{up_kind}/{down_kind}: relative difference {err:.3e}"


def test_cpu_expert_types_are_the_cpu_kernel_types():
    """memory.CPU_EXPERT_TYPES (the rule of the engine and the panel, no PyTorch) = the GGUF types of the CPU library
    and NVFP4 (as the GPU's GEMM tiles); every GPU form of memory.GPU_FORM_TYPES has a CPU kernel and counts as its
    GGUF type; the exact GPU kernel's types are all in."""
    from seventy import memory
    from seventy.ops import kernels

    library = {kind for kind in gguf.TYPE_NAMES.values() if cpu_experts.has_type(kind)}
    assert set(memory.CPU_EXPERT_TYPES) == library | {"NVFP4"}
    assert all(cpu_experts.has_type(form) for form in memory.GPU_FORM_TYPES)
    exact = {k for k in kernels.GGUF_TYPE_IDS if k in gguf.TYPE_NAMES.values() and kernels.gguf_gemv_fits(k, 256)}
    assert exact <= set(memory.CPU_EXPERT_TYPES)
    assert memory.cpu_expert_types_ok("IQ2_XXS", "IQ1_S") and memory.cpu_expert_types_ok("Q3_K", "Q4_K")
    assert memory.cpu_expert_types_ok("Q4_KT", "Q8_0P", "NVFP4G") and not memory.cpu_expert_types_ok("F16", "Q8_0")


def _row_kernel_decoder_calls(path: Path) -> dict[str, list[str]] | None:
    """The calls of the row kernels (the functions dot_rows and dot_n) of a CPU library to a block decoder (T::decode
    or Weights<T>::get), from objdump: {kernel: [decoders]}. None without objdump or without row kernel symbols (a
    stripped library)."""
    objdump = shutil.which("objdump")
    if objdump is None:
        return None
    text = subprocess.run([objdump, "-d", "-C", "--no-show-raw-insn", str(path)], capture_output=True, text=True,
                          check=True).stdout
    calls, kernels = {}, 0
    for function in re.split(r"\n(?=[0-9a-f]+ <)", text):
        head = function.split("\n", 1)[0]
        if "::dot_rows<" not in head and "::dot_n<" not in head:
            continue
        kernels += 1
        targets = re.findall(r"\tcall\s+\S+\s+<([^>]*)>", function)
        decoders = sorted({t for t in targets if "::decode(" in t or "Weights<" in t})
        if decoders:
            calls[head] = decoders
    return calls if kernels else None


@pytest.mark.parametrize("name", ["libseventy_cpu.so", "libseventy_cpu_avx2.so"])
def test_row_kernels_inline_the_block_decoders(name):
    """The row kernel of each type holds its whole block decoding: no row kernel calls a decoder. With the decoders
    of IQ2_XXS, IQ1_S, IQ3_XXS and IQ3_S as calls, their rows took 1.5 to 1.8 times as long, and Mistral 5 Nano
    UD-IQ2_XXS with all experts on the CPU decoded 24 instead of 30 tokens per second on one V100. Needs objdump
    and a library with its symbol table (the wheel's libraries are stripped)."""
    path = Path(cpu_experts.library_path()).parent / name
    if not path.is_file():
        pytest.skip(f"no {name} beside the CPU library in use")
    calls = _row_kernel_decoder_calls(path)
    if calls is None:
        pytest.skip("needs objdump and a CPU library with its symbol table")
    assert calls == {}


def _nano_gguf(path, layers: dict[int, tuple[str, str]]) -> None:
    """A GGUF model file with the routed experts of these blocks (block: (up type, down type), one block of values
    each), the MTP block 4 (nextn_predict_layers 1, Q8_0 experts) and 100 small tensors (gguf.model_files takes a
    file with fewer for an MTP file)."""
    from test_gguf import write_gguf

    tensors = [(f"blk.0.norm_{i}.weight", (1,), "F32", bytes(4)) for i in range(100)]
    for block, kinds in {**layers, 4: ("Q8_0", "Q8_0")}.items():
        for proj, kind in zip(("up", "down"), kinds):
            values, size = gguf.BLOCKS[kind]
            tensors.append((f"blk.{block}.ffn_{proj}_exps.weight", (values, 1, 1), kind, bytes(size)))
        tensors.append((f"blk.{block}.ffn_down_exps.scale", (1,), "F32", bytes(4)))
    write_gguf(path, {"general.architecture": "nemochonk", "nemochonk.block_count": 5,
                      "nemochonk.nextn_predict_layers": 1}, tensors)


def test_engine_option_checks(tmp_path, monkeypatch):
    """--expert-compute cpu: the refusals of seventy/__main__.py (offload, GPUs, family, checkpoint format, a build
    whose MoE layers all stay on the GPU path, a library that does not load) and the layers of a build that the CPU
    computes (memory.cpu_expert_layers, without the MTP layer): layers with F16, BF16 or F32 experts stay on the GPU
    path (docs/MOE.md, The CPU computes the experts in host memory)."""
    import argparse
    from types import SimpleNamespace

    from seventy import __main__ as cli
    from seventy import families, memory

    nano = SimpleNamespace(cpu_experts=True, title="Mistral 5 Nano", cpu_experts_model=lambda cfg: True,
                           quant=SimpleNamespace(method="mxfp4"), cpu_expert_pool=True, cpu_expert_pool_default=True)
    nvfp4 = SimpleNamespace(cpu_experts=True, title="Qwen", cpu_experts_model=lambda cfg: True,
                            quant=SimpleNamespace(method="modelopt"))
    monkeypatch.setattr(families, "of", lambda cfg: cfg)
    for name in ("gguf", "q3_k_m", "st", "f32"):
        (tmp_path / name).mkdir()
    _nano_gguf(tmp_path / "gguf" / "m.gguf", {1: ("F16", "Q4_K"), 2: ("IQ3_S", "Q6_K"), 3: ("MXFP4", "IQ1_S")})
    _nano_gguf(tmp_path / "q3_k_m" / "m.gguf", {1: ("F16", "Q4_K"), 2: ("BF16", "Q4_K")})
    _nano_gguf(tmp_path / "f32" / "m.gguf", {1: ("F32", "Q4_K"), 2: ("IQ3_S", "Q6_K")})
    assert memory.cpu_expert_layers(tmp_path / "f32")[:3] == (frozenset({2}), frozenset({1, 2}), ("F32",))
    (tmp_path / "st" / "consolidated-00001.safetensors").write_bytes(b"")
    assert memory.cpu_expert_layers(tmp_path / "gguf")[:3] == (frozenset({2, 3}), frozenset({1, 2, 3}), ("F16",))
    assert memory.cpu_expert_layers(tmp_path / "st")[:3] == (frozenset(), frozenset(), ())
    assert memory.cpu_expert_layers(tmp_path / "gguf").pool == frozenset()
    assert memory.cpu_expert_layers(tmp_path / "gguf", nano).pool == frozenset({2, 3})
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "off")
    assert memory.cpu_expert_layers(tmp_path / "gguf", nano).pool == frozenset()
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
    args = argparse.Namespace(expert_offload=0.5)
    assert cli._cpu_experts_problem(args, 1, nano, tmp_path / "gguf") is None
    assert cli._cpu_experts_problem(args, 1, nano, tmp_path / "q3_k_m") == (
        "computes no layer of this build: every MoE layer has experts of BF16, F16, which stay on the GPU path "
        f"(the CPU computes the expert types {', '.join(memory.CPU_EXPERT_TYPES)}); leave out --expert-compute cpu")
    assert cli._cpu_experts_problem(args, 1, nano, tmp_path / "st") is None
    bf16 = SimpleNamespace(cpu_experts=True, title="Qwen", cpu_experts_model=lambda cfg: True,
                           quant=SimpleNamespace(method=None))
    assert "GGUF build" in cli._cpu_experts_problem(args, 1, bf16, tmp_path / "st")
    assert cli._cpu_experts_problem(args, 1, nvfp4, tmp_path / "st") is None
    assert cli._cpu_experts_problem(args, 2, nano, tmp_path / "gguf") is None
    assert "--expert-offload" in cli._cpu_experts_problem(argparse.Namespace(expert_offload=0.0), 1, nano,
                                                          tmp_path / "gguf")
    other = SimpleNamespace(cpu_experts=False, title="Qwen", cpu_experts_model=lambda cfg: False,
                            quant=SimpleNamespace(method="nvfp4"))
    assert "not available for this model" in cli._cpu_experts_problem(args, 1, other, tmp_path / "gguf")
    monkeypatch.setattr(cpu_experts, "_lib", None)
    monkeypatch.setenv("SEVENTY_CPU_LIB", str(tmp_path / "missing.so"))
    assert cli._cpu_experts_problem(args, 1, nano, tmp_path / "gguf").startswith(
        f"cannot load the CPU expert kernels {tmp_path / 'missing.so'}: ")


def _sysfs(root, nodes: dict[int, str], siblings: dict[int, str]):
    """A fake sysfs folder: node/nodeN/cpulist and cpu/cpuN/topology/thread_siblings_list."""
    for n, text in nodes.items():
        (root / f"node/node{n}").mkdir(parents=True)
        (root / f"node/node{n}/cpulist").write_text(text + "\n")
    for c, text in siblings.items():
        (root / f"cpu/cpu{c}/topology").mkdir(parents=True)
        (root / f"cpu/cpu{c}/topology/thread_siblings_list").write_text(text + "\n")
    return root


def test_worker_plan_uses_the_numa_nodes_that_have_cpus(tmp_path, monkeypatch):
    """Two NUMA nodes with CPUs: one worker per core of each, on its node; a node with memory only (empty cpulist)
    is left out, and the one node with CPUs makes both groups without a NUMA node; SEVENTY_CPU_EXPERT_THREADS limits
    each group and must be 1 or more; the C++ start refuses no workers."""
    siblings = {c: f"{c % 4},{c % 4 + 4}" for c in range(8)}
    two = _sysfs(tmp_path / "two", {0: "0-1,4-5", 1: "2-3,6-7"}, siblings)
    monkeypatch.setattr(cpu_experts, "SYSFS", two)
    assert cpu_experts.worker_plan() == (([0, 1], 0), ([2, 3], 1))
    memory_only = _sysfs(tmp_path / "cxl", {0: "0-3,4-7", 1: ""}, siblings)
    monkeypatch.setattr(cpu_experts, "SYSFS", memory_only)
    assert cpu_experts.worker_plan() == (([0, 1], -1), ([2, 3], -1))
    monkeypatch.setattr(cpu_experts, "THREADS", "1")
    assert cpu_experts.worker_plan() == (([0], -1), ([2], -1))
    for bad in ("0", "-2", "two"):
        monkeypatch.setattr(cpu_experts, "THREADS", bad)
        with pytest.raises(ValueError, match="1 or more"):
            cpu_experts.worker_plan()
        assert "SEVENTY_CPU_EXPERT_THREADS" in cpu_experts.load_problem()
    none = (ctypes.c_int * 1)()
    assert cpu_experts._library().seventy_cpu_experts_init(none, 0, -1, none, 0, -1) == -1


def test_tensor_parallel_ranks_take_their_own_cores(tmp_path, monkeypatch):
    """With several GPUs (one engine process per GPU, each with its own experts) each rank's workers take its part
    of each node group's cores in rank order: the ranks never share a core and together use every core; a group with
    fewer cores than ranks gives each rank one of them. Without a process group a process is rank 0 of 1."""
    siblings = {c: f"{c % 16},{c % 16 + 16}" for c in range(32)}
    nodes = _sysfs(tmp_path / "two", {0: "0-7,16-23", 1: "8-15,24-31"}, siblings)
    monkeypatch.setattr(cpu_experts, "SYSFS", nodes)
    for ranks in (2, 3, 4):
        plans = [cpu_experts.worker_plan(r, ranks) for r in range(ranks)]
        for g, numa in ((0, 0), (1, 1)):
            parts = [plan[g][0] for plan in plans]
            assert all(plan[g][1] == numa and plan[g][0] for plan in plans)
            assert sorted(c for part in parts for c in part) == list(range(8 * g, 8 * g + 8))
    assert cpu_experts.worker_plan(1, 2) == (([4, 5, 6, 7], 0), ([12, 13, 14, 15], 1))
    assert [cpu_experts._rank_part([3, 5], r, 4) for r in range(4)] == [[3], [3], [5], [5]]
    assert [cpu_experts._rank_part([3, 5], r, 3) for r in range(3)] == [[3], [3], [5]]
    assert cpu_experts.tensor_rank() == (0, 1)


def test_the_mxfp8_layers_of_an_nvfp4_checkpoint_stay_on_the_gpu_path(tmp_path):
    """Inkling 2 Mini's checkpoint has NVFP4 expert layers (w13_weight with w13_weight_amax) and MXFP8 expert layers
    (no amax). With --expert-compute cpu the CPU computes the NVFP4 layers only (Inkling2MoE._cpu_nvfp4), so
    memory.cpu_expert_layers leaves the MXFP8 layers out: the memory estimate (offload_split) must count them as GPU
    path layers, with their GPU slots and host copies when --expert-offload moves them as FP16 stacks."""
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from seventy import memory

    tensors = {}
    for layer in range(4):
        p = f"model.layers.{layer}.mlp.experts."
        tensors[p + "w13_weight"] = torch.zeros(2, 4, 8, dtype=torch.uint8)
        tensors[p + "w2_weight"] = torch.zeros(2, 8, 4, dtype=torch.uint8)
        if layer != 2:
            tensors[p + "w13_weight_amax"] = torch.zeros(2)
            tensors[p + "w2_weight_amax"] = torch.zeros(2)
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: shard for n in tensors}}))
    cfg = SimpleNamespace(text=SimpleNamespace(family="inkling2"), quant=SimpleNamespace(method="modelopt"))
    got = memory.cpu_expert_layers(tmp_path, cfg)
    assert got.moe == frozenset(range(4)) and got.cpu == frozenset({0, 1, 3})
    qwen = SimpleNamespace(text=SimpleNamespace(family="qwen"), quant=SimpleNamespace(method="modelopt"))
    assert memory.cpu_expert_layers(tmp_path, qwen).cpu == frozenset(range(4))


@pytest.mark.parametrize("family,method", [("inkling2", "modelopt"), ("qwen", "nvfp4"), ("nemochonk", "mxfp4")])
def test_the_cpu_layers_of_a_checkpoint_have_a_gpu_expert_pool(tmp_path, family, method, monkeypatch):
    """With --expert-cache on the CPU layers of NVFP4 checkpoints (Qwen, Inkling 2) and of Mistral's MXFP4 checkpoint
    of Nano have a GPU expert pool, whose experts the host memory counts too; with auto only Nano's
    (Family.cpu_expert_pool_nvfp4_default); none with off or SEVENTY_CPU_EXPERT_POOL=off."""
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from seventy import memory

    tensors = {f"model.layers.{i}.mlp.experts.0.down_proj.weight": torch.zeros(4, 4, dtype=torch.uint8)
               for i in range(3)}
    save_file(tensors, tmp_path / "model.safetensors")
    cfg = SimpleNamespace(text=SimpleNamespace(family=family), quant=SimpleNamespace(method=method))
    default = frozenset(range(3)) if family == "nemochonk" else frozenset()
    monkeypatch.setattr(memory, "EXPERT_CACHE", "auto")
    assert memory.cpu_expert_layers(tmp_path, cfg).pool == default
    assert memory.cpu_expert_layers(tmp_path, cfg, cache="off").pool == frozenset()
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    got = memory.cpu_expert_layers(tmp_path, cfg)
    assert got.cpu == frozenset(range(3)) and got.pool == got.cpu
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "off")
    assert memory.cpu_expert_layers(tmp_path, cfg).pool == frozenset()


def test_experts_left_to_the_gpu_path_are_a_reported_fallback(capsys):
    """moe.note_gpu_layout (expert types that the CPU kernels do not take with --expert-compute cpu) prints its line
    once and lists it among the engine's fallbacks (seventy.fallbacks, /info)."""
    from seventy import fallbacks
    from seventy.model import moe

    fallbacks.taken()
    moe.note_gpu_layout(("Q4_0", "Q4_1"))
    moe.note_gpu_layout(("Q4_0", "Q4_1"))
    assert capsys.readouterr().out.count("Q4_0/Q4_1 experts stay on the GPU path") == 1
    assert any("Q4_0/Q4_1 experts stay on the GPU path" in r for r in fallbacks.taken())


def test_layers_that_the_cpu_computes_keep_their_i_quants_in_rows(monkeypatch):
    """The GPU keeps i-quant experts as 8-row tiles (kernels.GGUF_IQ_TILED), which the CPU kernels do not read. A
    layer whose host experts the CPU computes (--expert-compute cpu with experts in host memory, types that the CPU
    takes) keeps them in GGUF rows (moe.cpu_reads_rows); the MTP layer, a run without experts in host memory or
    without the CPU path, and a layer of a type that the CPU does not take keep the tiles."""
    from seventy.model import moe

    monkeypatch.setattr(cpu_experts, "has_type", lambda kind: True)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    kinds = ("IQ2_XXS", "IQ2_XXS", "IQ3_S")
    assert moe.cpu_reads_rows(kinds, "model.layers.3.mlp")
    assert not moe.cpu_reads_rows(kinds, "mtp.layers.0.mlp")
    assert not moe.cpu_reads_rows(("F16", "F16", "BF16"), "model.layers.3.mlp")
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    assert not moe.cpu_reads_rows(kinds, "model.layers.3.mlp")
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    assert not moe.cpu_reads_rows(kinds, "model.layers.3.mlp")


def cpu_gated_values(act: int, mode: int, caps: tuple[float, float], g, u, scale) -> np.ndarray:
    """The CPU kernels' FP16 hidden value bits (seventy_cpu_experts_gated_values) of gate and up products g, u."""
    lib = cpu_experts._library()
    fn = lib.seventy_cpu_experts_gated_values
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float] + [ctypes.c_void_p] * 3 + [
        ctypes.c_int, ctypes.c_void_p]
    fn.restype = None
    g, u, scale = (np.ascontiguousarray(v, dtype=np.float32) for v in (g, u, scale))
    out = np.empty(g.size, dtype=np.uint16)
    fn(act, mode, caps[0], caps[1], g.ctypes.data, u.ctypes.data, scale.ctypes.data, g.size, out.ctypes.data)
    return out


@pytest.mark.parametrize("act,caps", [(cpu_experts.ACT_SWIGLU, (1.0, 1.0)), (cpu_experts.ACT_SITU, (4.0, 6.0))])
@pytest.mark.parametrize("mode", [cpu_experts.MODE_GGUF, cpu_experts.MODE_NVFP4])
def test_gated_values_follow_the_shared_exp_and_tanh(act, caps, mode):
    """The CPU's hidden values of the gated forms are those of the shared exp and tanh (csrc/cpu/act_math.h, which the
    GPU expert pool compiles too), bit for bit (tests/act_reference.py: the same operations in NumPy float32): every
    finite FP16 gate value (mode 0) or random FP32 products (mode 1), with and without scale factors."""
    import act_reference

    g, u, scale = act_reference.gated_inputs(mode, seed=act * 2 + mode)
    got = cpu_gated_values(act, mode, caps, g, u, scale)
    want = act_reference.gated(g, u, scale, act, mode, *caps)
    bad = np.flatnonzero(got != want)
    assert bad.size == 0, (f"{bad.size} of {g.size} differ, first g={g[bad[0]]!r} u={u[bad[0]]!r} "
                           f"scale={scale[bad[0]]!r}: {got[bad[0]]:#06x} vs {want[bad[0]]:#06x}")
