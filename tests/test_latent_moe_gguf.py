"""The latent MoE layer of Mistral 5 Nano with routed experts in GGUF blocks (seventy/model/latent_moe.py, the
requantized GGUF builds such as unsloth's UD files) against the FP32 reference of the dequantized blocks: every type
of the exact GGUF kernel, rows that the exact kernel does not take (ODD: not a multiple of 64 values, on the FP32 GGUF
kernel) and the float types (FP16 values on the GPU), decode and prefill, a different type per projection,
expert-parallel ranks, experts in host memory (float experts stay on the GPU) and CUDA graphs. MXFP4 blocks in both
projections take the MXFP4 path of the release's experts."""

import dataclasses

import numpy as np
import pytest
import torch

from seventy import fallbacks, gguf
from seventy.model import latent_moe as lm
from seventy.model import moe
from seventy.ops import kernels_available
from seventy.parallel import Parallel

from test_gguf import random_blocks
from test_latent_moe_layer import DictCheckpoint, random_layer

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

SPEC = lm.LatentMoESpec(hidden=256, latent=256, experts=16, top_k=4, expert_hidden=512, shared_hidden=256,
                        routed_scale=3.16, clamp=16.0, eps=1e-5)
ODD = dataclasses.replace(SPEC, expert_hidden=480)
"""SPEC with down rows of 480 values: not a multiple of 64, so that the exact kernel does not take them (types of 32
values per block only)."""
EXACT = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS",
         "IQ3_S", "IQ4_XS", "IQ4_NL", "MXFP4", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_0"]
FLOAT = ["BF16", "F16", "F32"]


class GGUFExpertCheckpoint(DictCheckpoint):
    """DictCheckpoint with the routed experts of one layer in random GGUF blocks (the expert reading methods of
    seventy.gguf_nemochonk.NemoChonkGGUF)."""

    def __init__(self, tensors, kinds: dict[str, str], seed: int, spec: lm.LatentMoESpec = SPEC):
        super().__init__(tensors)
        self.blocks = {}
        for i, (proj, (n, k)) in enumerate((("w1", (spec.expert_hidden, spec.latent)),
                                            ("w2", (spec.latent, spec.expert_hidden)))):
            kind = kinds[proj]
            values, _ = gguf.BLOCKS[kind]
            raw = random_blocks(kind, spec.experts * n * (k // values), seed + i).reshape(spec.experts, n, -1)
            self.blocks[proj] = (raw, kind, k)

    def expert_kind(self, prefix, proj):
        return self.blocks[proj][1]

    def gguf_experts(self, prefix, proj, e0, e1):
        raw, kind, k = self.blocks[proj]
        return np.ascontiguousarray(raw[e0:e1]), kind, k

    def mxfp4_experts(self, prefix, proj, e0, e1, device=None):
        from seventy.gguf_nemochonk import StackedMxfp4, unpack_mxfp4

        raw, kind, k = self.blocks[proj]
        codes, scales = unpack_mxfp4(raw[e0:e1].reshape(-1, raw.shape[2]), k)
        n = raw.shape[1]
        return StackedMxfp4(torch.from_numpy(codes.reshape(e1 - e0, n, k // 2)),
                            torch.from_numpy(scales.reshape(e1 - e0, n, k // 32)))

    def dense(self, e: int, proj: str) -> torch.Tensor:
        """FP32 weight of expert e (the CPU dequantization of its blocks)."""
        raw, kind, k = self.blocks[proj]
        return torch.from_numpy(gguf.dequantize(raw[e], kind).reshape(raw.shape[1], k))


def _layer(kinds: dict[str, str], seed: int, spec: lm.LatentMoESpec = SPEC) -> tuple[dict, GGUFExpertCheckpoint]:
    t = {n: v for n, v in random_layer(spec, seed).items() if ".experts." not in n}
    return t, GGUFExpertCheckpoint(t, kinds, seed, spec)


def _inputs(tokens: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, SPEC.hidden, generator=g).half(), torch.randn(tokens, SPEC.hidden, generator=g).half()


def _reference(t: dict, ckpt: GGUFExpertCheckpoint, r, f, spec: lm.LatentMoESpec = SPEC) -> torch.Tensor:
    return lm.reference(spec, lambda n: t[f"layers.0.{n}"], r, f, expert_weight=ckpt.dense)


def _close(got, ref, rel=4e-3):
    err = (got.float().cpu() - ref).abs().max().item()
    assert err <= rel * ref.abs().max().item(), (err, ref.abs().max().item())


@pytest.mark.parametrize("kind", EXACT + FLOAT)
@pytest.mark.parametrize("tokens", [1, 7, 100])
def test_layer_with_gguf_experts_matches_reference(kind, tokens):
    t, ckpt = _layer({"w1": kind, "w2": kind}, 11)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda")
    assert (layer.gguf is None) == (kind == "MXFP4")
    assert layer.gguf is None or layer.gguf_exact == (kind in EXACT)
    assert layer.gguf_float == (kind in FLOAT)
    r, f = _inputs(tokens, tokens)
    _close(layer(r.cuda(), f.cuda()), _reference(t, ckpt, r, f))


@pytest.mark.parametrize("kind", ["Q4_0", "Q5_1"])
@pytest.mark.parametrize("tokens", [1, 7, 100])
def test_rows_off_the_exact_kernel_take_the_fp32_kernel(kind, tokens):
    """Down rows of 480 values (ODD): the exact kernel does not take them, so the layer runs on the FP32 GGUF kernel
    in decode steps and one expert at a time with FP16 weights in prompt steps (moe.EXPERT_PATH), reported once."""
    t, ckpt = _layer({"w1": kind, "w2": kind}, 11, ODD)
    fallbacks.taken()
    layer = lm.LatentMoE(ODD, ckpt, "layers.0", Parallel(), "cuda")
    assert layer.gguf is not None and not layer.gguf_exact and not layer.gguf_float
    assert fallbacks.taken() == [f"routed experts in GGUF {kind}: rows of 480 values (the exact kernel takes multiples "
                                 f"of 64); {moe.EXPERT_PATH}"]
    r, f = _inputs(tokens, tokens)
    _close(layer(r.cuda(), f.cuda()), _reference(t, ckpt, r, f, ODD))


@pytest.mark.parametrize("kinds", [("MXFP4", "IQ3_S"), ("IQ2_XXS", "IQ1_S"), ("Q4_K", "Q6_K"), ("MXFP4", "MXFP4"),
                                   ("F16", "Q4_K")])
@pytest.mark.parametrize("tokens", [3, 90])
def test_a_type_per_projection(kinds, tokens):
    t, ckpt = _layer({"w1": kinds[0], "w2": kinds[1]}, 12)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda")
    assert (layer.gguf is None) == (kinds == ("MXFP4", "MXFP4"))
    r, f = _inputs(tokens, 2)
    _close(layer(r.cuda(), f.cuda()), _reference(t, ckpt, r, f))


@pytest.mark.parametrize("size", [3, 4])
@pytest.mark.parametrize("tokens", [5, 100])
def test_expert_parallel_parts_add_up(size, tokens):
    t, ckpt = _layer({"w1": "IQ2_XXS", "w2": "Q4_K"}, 13)
    r, f = _inputs(tokens, 3)
    ranks = [lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(rank=i, size=size), "cuda") for i in range(size)]
    sums = sum(m.routed_sums(r.cuda()) for m in ranks)
    out = sum(m.finish(m.normalize(sums), f.cuda()).float() for m in ranks)
    _close(out, _reference(t, ckpt, r, f))


@pytest.mark.parametrize("kind", ["IQ1_S", "Q4_K", "Q6_K"])
def test_gguf_experts_in_host_memory(kind):
    t, ckpt = _layer({"w1": kind, "w2": kind}, 14)
    saved = moe.EXPERT_POOL
    try:
        moe.EXPERT_POOL = 4
        layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
        assert layer.cache is not None and layer.gate_up.host is not None
        r, f = _inputs(9, 5)
        for _ in range(2):
            _close(layer(r.cuda(), f.cuda()), _reference(t, ckpt, r, f))
        assert moe.link_prefill_stage([layer]) is not None
        r2, f2 = _inputs(150, 6)
        _close(layer(r2.cuda(), f2.cuda()), _reference(t, ckpt, r2, f2))
    finally:
        moe.EXPERT_POOL = saved


@pytest.mark.parametrize("kinds", [("BF16", "F16"), ("F16", "Q8_0"), ("Q4_K", "F16")])
@pytest.mark.parametrize("pool", [4, 0])
def test_float_experts_move_to_host_memory_with_the_bits_of_the_gpu_layer(pool, kinds):
    """--expert-offload moves float experts (FP16 values on the GPU) as it moves blocks (moe.MoE._offload_gguf): the
    GPU bank holds FP16 values, decode steps read the experts through the pointer tables (seventy_moe_gemm_ptrs, with
    the expert cache when there are slots) and prompt steps read the experts in host memory there (Nano links no
    prefill stage); every step gives the bits of the layer with all experts on the GPU. In a layer with one float
    and one block projection the blocks move too: decode steps read them through their table (seventy_gguf_moe) and
    prompt steps dequantize each expert from the bank or from host memory."""
    t, ckpt = _layer({"w1": kinds[0], "w2": kinds[1]}, 17)
    want = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.0)
    saved = moe.EXPERT_POOL
    try:
        moe.EXPERT_POOL = pool
        layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    finally:
        moe.EXPERT_POOL = saved
    assert layer.offloadable and set(layer.gguf_ptrs) == {"w1", "w2"} and (layer.cache is not None) == bool(pool)
    assert all(w.dtype == (torch.float16 if kind in FLOAT else torch.uint8) and w.shape[0] == SPEC.experts // 2
               for w, kind, _ in layer.gguf.values())
    for tokens in (9, 150, 1, 3, 150, 8):
        r, f = (x.cuda() for x in _inputs(tokens, 7 + tokens))
        got = layer(r, f)
        assert torch.equal(got, want(r, f)), tokens
        _close(got, _reference(t, ckpt, r.cpu(), f.cpu()))


def test_host_memory_needs_the_exact_kernel():
    _, ckpt = _layer({"w1": "Q4_0", "w2": "Q4_0"}, 15, ODD)
    with pytest.raises(ValueError, match="host memory"):
        lm.LatentMoE(ODD, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)


@pytest.mark.parametrize("kinds", [("IQ2_XS", "IQ1_M"), ("BF16", "BF16")])
def test_gguf_decode_runs_in_a_cuda_graph(kinds):
    _, ckpt = _layer({"w1": kinds[0], "w2": kinds[1]}, 16)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda")
    r, f = (x.cuda() for x in _inputs(8, 8))
    eager = layer(r, f)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        layer(r, f)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(r, f)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@pytest.mark.parametrize("kinds", [("IQ2_XXS", "IQ3_S"), ("Q4_K", "Q6_K"), ("IQ4_XS", "Q8_0"), ("Q4_0", "Q4_0")])
def test_int8_products_take_the_decode_steps(monkeypatch, kinds):
    """--gguf-int8 (moe.GGUF_INT8) on the latent MoE. Types of the exact kernel keep its layouts (tiles, planes) and
    the decode steps take the int8 configs of kernels.GGUF_INT8_TABLE (here an entry for each projection); rows that
    the exact kernel does not take (here Q4_0 with kernels.gguf_gemv_fits false for it, as for rows of 32 values that
    are not a multiple of 64) stay in their GGUF rows for the int8 products of gguf_mmvq_rows. Decode steps:
    within 3e-2 of the reference's largest value (the bound of the int8 kernel tests in test_gguf.py) and not the
    exact output (the Q8_1 rounding of the activations shows). Prefill steps keep the exact products. Also in a CUDA
    graph."""
    from seventy.ops import kernels

    t, ckpt = _layer({"w1": kinds[0], "w2": kinds[1]}, 18)
    fits = kernels.gguf_gemv_fits
    monkeypatch.setattr(kernels, "gguf_gemv_fits", lambda kind, k: kind != "Q4_0" and fits(kind, k))
    exact = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda")
    monkeypatch.setattr(moe, "GGUF_INT8", True)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda")
    assert not exact.gguf_int8 and not exact.gguf_int8_rows
    assert [kind for _, kind, _ in layer.gguf.values()] == [kind for _, kind, _ in exact.gguf.values()]
    if exact.gguf_exact:
        assert layer.gguf_int8 and not layer.gguf_int8_rows
        monkeypatch.setattr(kernels, "GGUF_INT8_TABLE", {(kind, w.shape[-2], k): (1, 9, 3, 13, 21, 5, 1, 9, 3)
                                                         for w, kind, k in layer.gguf.values()})
    else:
        assert layer.gguf_int8_rows and [kind for _, kind, _ in layer.gguf.values()] == list(kinds)
    for tokens in (1, 7, 100):
        r, f = (x.cuda() for x in _inputs(tokens, 9))
        got = layer(r, f)
        if tokens <= lm.SMALL_TOKENS:
            _close(got, _reference(t, ckpt, r.cpu(), f.cpu()), rel=3e-2)
            assert not torch.equal(got, exact(r, f))
        else:
            assert torch.equal(got, exact(r, f))
    r, f = (x.cuda() for x in _inputs(8, 8))
    eager = layer(r, f)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        layer(r, f)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(r, f)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
