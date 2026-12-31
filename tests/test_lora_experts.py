"""Adapter terms on the routed experts of every GPU expert path (seventy.lora_runtime.LoraRuntime.moe_terms in the MoE
layers of seventy.model.moe and seventy.model.latent_moe), in decode steps and prompt steps, against an FP32 reference
of the adapted weights: the Qwen MoE layer (FP16 stacks of a BF16 checkpoint, GGUF blocks on the exact kernels with
gate and up on the fused SwiGLU launch or apart, and llama.cpp's int8 products), Inkling 2 (NVFP4 experts with
alternating gate and up rows, whose decode launch applies SiTU-GLU in its epilogue; GGUF experts with .scale factors)
and Mistral 5 Nano (MXFP4 experts whose launch applies the clamped squared ReLU; GGUF experts). In the same step, rows
without the adapter keep the bits of the step without adapters, also where the path splits a fused launch. The
activation kernel of the split forms (kernels.lora_act) gives the bits of the fused epilogues."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from seventy import gguf, lora, lora_runtime
from seventy.model import latent_moe as lm
from seventy.model import moe
from seventy.ops import cpu_experts, kernels_available
from seventy.parallel import Parallel

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

RANK = 8


def _adapter(layer, prefix: str, experts: int, seed: int, weight) -> tuple[lora.Adapter, dict]:
    """An adapter with a term on every part of the layer's routed experts (FP16-exact values: the GPU parts are FP16),
    and its FP32 changes {(part): [experts, out, in]}. Each change has a fifth of the spread of the base weight of
    its part (weight(expert, part): FP32 [out, in]), so the terms change the output far above the rounding of the
    products."""
    g = torch.Generator().manual_seed(seed)
    geometry = layer.lora_experts()
    module = geometry["module"][len(prefix):]
    terms, deltas = [], {}
    for proj in ("gate_up", "down"):
        for part, k, _, n in geometry[proj]:
            spread = 0.2 * float(weight(layer.e0, part).float().std()) * math.sqrt(k / RANK) / 0.5
            a = (torch.randn(experts, RANK, k, generator=g) / math.sqrt(k)).half().float()
            b = (torch.randn(experts, n, RANK, generator=g) * spread).half().float()
            terms.append(lora.Term(module, "experts", part, a, b, 0.5))
            deltas[part] = terms[-1].delta()
    return lora.Adapter("t", Path("t"), "peft", "test", terms, f"sha{seed}"), deltas


def _with_terms(layer, prefix: str, hidden: int, adapter: lora.Adapter, rows: list[bool], *args) -> torch.Tensor:
    """layer(*args) in an eager LoRA step whose rows with True take the adapter (the others none)."""
    rt = lora_runtime.LoraRuntime(layer, prefix, hidden, "cuda")
    rt.add(adapter)
    mix = ((adapter.name, 1.0),)
    slots, ops = rt.slots_for([mix if r else () for r in rows])
    rt.apply_ops(ops)
    with rt.run(rt.eager_step(slots)):
        out = layer(*args)
    torch.cuda.synchronize()
    return out


def _check(got: torch.Tensor, plain: torch.Tensor, ref: torch.Tensor, ref_plain: torch.Tensor,
           rows: list[bool]) -> None:
    """Rows without the adapter: the bits of the step without adapters. Rows with it: within the plain path's own
    distance from its reference (doubled), or 2 % of the adapter's change, whichever is larger; the change is ten
    times that distance at least."""
    got, plain = got.float(), plain.float()
    mask = torch.tensor(rows, device=got.device)
    assert torch.isfinite(got).all()
    assert torch.equal(got[~mask], plain[~mask])
    base = float((plain - ref_plain).abs().max())
    change = float((ref[mask] - ref_plain[mask]).abs().max())
    err = float((got[mask] - ref[mask]).abs().max())
    assert change > 10 * base, (change, base)
    assert err <= max(2 * base, 0.02 * change), (err, base, change)


def test_situ_split_keeps_the_fused_bits():
    """moe_mma_situ (gate, up and SiTU-GLU in one launch) and its split form with LoRA terms (the same launch with
    act 0 and unit pair weights into FP32, the gate and up halves, kernels.lora_act) give the same bits."""
    from seventy import nvfp4
    from seventy.model.moe import ExpertStack
    from seventy.ops import kernels, latent_moe

    experts, k, width, hidden = 16, 4, 128, 512
    g = torch.Generator().manual_seed(3)
    parts = [nvfp4.quantize(torch.randn(2 * width, hidden, generator=g)) for _ in range(experts)]
    stack = ExpertStack(packed=torch.stack([p.packed for p in parts]).cuda(),
                        scales=torch.stack([p.scales for p in parts]).cuda(),
                        alpha=torch.stack([torch.full((2 * width,), 1.0 / p.global_scale)
                                           for p in parts]).float().cuda())
    stack.to_gemm()
    for tokens in (1, 2):
        x = (torch.randn(tokens, hidden, generator=g) * 0.05).half().cuda()
        logits = torch.randn(tokens, experts, generator=g).cuda()
        counter = torch.zeros(1, dtype=torch.int32, device="cuda")
        ids, _, plan = latent_moe.moe_route_sigmoid_plan(logits, k, torch.zeros(experts, device="cuda"), 1.0, 0,
                                                         experts, 8, counter, eps=1e-20)
        pairs = ids.numel()
        fused = torch.empty(pairs, width, dtype=torch.float16, device="cuda")
        kernels.moe_mma_situ(x, k, stack, plan, fused, 8, 4.0, 25.0)
        h = torch.full((pairs, 2 * width), math.nan, dtype=torch.float32, device="cuda")
        latent_moe.moe_mma_act(x, k, stack, plan, h, 8, 0.0, pair_weight=torch.ones(pairs, device="cuda"), act=0,
                               wk_steps=min(8, hidden // 64))
        halves = h.view(pairs, width, 2).transpose(1, 2).reshape(pairs, -1).contiguous()
        assert torch.equal(kernels.lora_act(halves, 2, 4.0, 25.0), fused)


@pytest.mark.parametrize("latent, rows", [(128, 8), (1024, 8), (128, 64)])
def test_relu2_split_keeps_the_fused_bits(latent, rows):
    """moe_mma_act with the clamped squared ReLU (act 1) and its split form (act 0 with unit pair weights into FP32,
    then kernels.lora_act act 1) give the same bits: decode slots on the block kernel (k below the warp-split steps)
    and on the warp-split kernel, and prompt slots of 64 on the wide kernel (rows in plan order)."""
    from seventy import mxfp4
    from seventy.ops import kernels, latent_moe

    spec = lm.LatentMoESpec(hidden=256, latent=latent, experts=16, top_k=4, expert_hidden=256, shared_hidden=256,
                            routed_scale=1.0, clamp=16.0, eps=1e-5)
    g = torch.Generator().manual_seed(latent + rows)
    t = {"layers.0.gate.weight": (torch.randn(16, 256, generator=g) * 0.05).bfloat16(),
         "layers.0.router_biases": torch.randn(16, generator=g) * 0.05,
         "layers.0.routed_expert_down_proj.weight": (torch.randn(latent, 256, generator=g) * 0.05).bfloat16(),
         "layers.0.routed_expert_norm.weight": torch.ones(latent).bfloat16(),
         "layers.0.routed_expert_up_proj.weight": (torch.randn(256, latent, generator=g) * 0.05).bfloat16()}
    for name in ("w1", "w2"):
        w = (torch.randn(256, 256, generator=g) * 0.03).bfloat16()
        t[f"layers.0.shared_experts.{name}.weight"] = w
        t[f"layers.0.shared_experts.{name}.qscale_weight"] = torch.exp2(torch.ceil(torch.log2(
            w.float().view(256, -1, 32).abs().amax(-1) / 448)))
    for e in range(16):
        for name, (n, k) in (("w1", (256, latent)), ("w2", (latent, 256))):
            q = mxfp4.quantize(torch.randn(n, k, generator=g) * 0.3)
            t[f"layers.0.experts.{e}.{name}.weight"] = q.packed
            t[f"layers.0.experts.{e}.{name}.weight_scale"] = q.scales
    from test_latent_moe_layer import DictCheckpoint

    layer = lm.LatentMoE(spec, DictCheckpoint(t), "layers.0", Parallel(), "cuda")
    tokens = 3 if rows == 8 else 100
    lat = (torch.randn(tokens, latent, generator=g)).half().cuda()
    ids = torch.randint(0, 16, (tokens * 4,), generator=g, dtype=torch.int32).cuda()
    if rows == 8:
        plan, compact, m = kernels.moe_plan(ids, 0, 16, 8), 0, ids.numel()
    else:
        plan, _, _ = kernels.moe_plan_large(ids, 0, 16, 64)
        compact, m = 2, ids.numel()
    fused = torch.empty(m, 256, dtype=torch.float16, device="cuda")
    latent_moe.moe_mma_act(lat, 4, layer.gate_up, plan, fused, rows, spec.clamp, compact=compact)
    h = torch.full((m, 256), math.nan, dtype=torch.float32, device="cuda")
    latent_moe.moe_mma_act(lat, 4, layer.gate_up, plan, h, rows, 0.0, pair_weight=torch.ones(m, device="cuda"),
                           compact=compact, act=0)
    split = kernels.lora_act(h, 1, spec.clamp)
    written = torch.isfinite(h).all(dim=1)
    assert written.sum() >= tokens * 4 // 2
    assert torch.equal(split[written], fused[written])


# ---- Qwen MoE ----

def _qwen_reference(layer, x: torch.Tensor, weight, deltas: dict | None) -> torch.Tensor:
    """FP32 output of a Qwen MoE layer on one rank: the gated shared expert as the layer computes it, plus the picks'
    weighted SwiGLU experts of weight(e, part) (FP32 [out, in]) with deltas added."""
    ids, w = layer.route(x)
    ids, w = ids.long(), w.float()
    out = layer._shared(x).float()
    xf = x.float()
    for e in sorted(set(ids.reshape(-1).tolist())):
        t, j = (ids == e).nonzero(as_tuple=True)
        ws = {p: weight(e, p).float().cuda() + (deltas[p][e].cuda() if deltas else 0) for p in ("gate", "up", "down")}
        a = F.silu(xf[t] @ ws["gate"].T) * (xf[t] @ ws["up"].T)
        out.index_add_(0, t, (a @ ws["down"].T) * w[t, j, None])
    return out


def _qwen_case(layer, ckpt_weight, seed: int, tokens: int):
    hidden = layer.cfg.hidden_size
    adapter, deltas = _adapter(layer, "", layer.cfg.num_experts, seed, ckpt_weight)
    x = (torch.randn(tokens, hidden, generator=torch.Generator().manual_seed(seed)) * 0.05).half().cuda()
    rows = [i % 3 != 1 for i in range(tokens)]
    plain = layer(x)
    got = _with_terms(layer, "", hidden, adapter, rows, x)
    _check(got, plain, _qwen_reference(layer, x, ckpt_weight, deltas), _qwen_reference(layer, x, ckpt_weight, None),
           rows)


@pytest.mark.parametrize("tokens", [5, 90])
def test_qwen_fp16_experts_take_expert_terms(tokens, monkeypatch):
    """FP16 expert stacks of a BF16 checkpoint: decode steps on moe_gemm (MoE._small), prompt steps one expert at a
    time on cuBLAS (MoE._loop with loop_terms)."""
    from test_moe_offload_float import CFG, _Checkpoint

    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    layer = moe.MoE(CFG, _Checkpoint(["layers.0.mlp"], 21, fused=True), "layers.0.mlp", Parallel(), torch.float16,
                    "cuda", False)
    assert layer.gate_up.gemm is None and layer.gguf is None
    w = CFG.moe_intermediate_size

    def weight(e, p):
        if p == "down":
            return layer._expert_weight(1, e, torch.float32)
        full = layer._expert_weight(0, e, torch.float32)
        return full[:w] if p == "gate" else full[w:]

    _qwen_case(layer, weight, 31, tokens)


@pytest.mark.parametrize("kinds, int8, hidden", [(("Q4_K", "Q4_K", "Q6_K"), False, 512),
                                                 (("Q8_0", "Q8_0", "Q8_0"), False, 512),
                                                 (("IQ2_XXS", "IQ2_XXS", "Q4_K"), False, 2048),
                                                 (("IQ2_XXS", "IQ3_S", "Q4_K"), False, 512),
                                                 (("Q4_0", "Q4_0", "Q4_0"), True, 512)])
@pytest.mark.parametrize("tokens", [3, 150])
def test_qwen_gguf_experts_take_expert_terms(kinds, int8, hidden, tokens, monkeypatch):
    """GGUF experts: gate and up of one type on the fused SwiGLU launch in decode steps, which adds the terms in its
    epilogue (seventy_gguf_gemv_swiglu_lora on the 32-row tiles, the planar rows and the i-quant kernel of k 2048), of
    two types apart, llama.cpp's int8 products (gate, up and SwiGLU in one launch, seventy_gguf_gate_up_lora, which
    also gives the FP16 SwiGLU rows for the down terms); prompt steps on the exact tiled kernel, or one expert at a time
    dequantized (the int8 layer)."""
    from seventy.ops import kernels
    from test_moe_host_tiles import CFG, PREFIX, _Checkpoint

    ckpt = _Checkpoint(dict(zip(("gate", "up", "down"), kinds)), 5, hidden=hidden)
    cfg = SimpleNamespace(**{**vars(CFG), "hidden_size": hidden})
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    if int8:
        fits = kernels.gguf_gemv_fits
        monkeypatch.setattr(kernels, "gguf_gemv_fits", lambda kind, k: kind != "Q4_0" and fits(kind, k))
        monkeypatch.setattr(moe, "GGUF_INT8", True)
    layer = moe.MoE(cfg, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    assert bool(layer.gguf_int8) == int8 and bool(layer.gguf_exact) == (not int8)

    def weight(e, p):
        t = ckpt.blocks[p]
        k, n, _ = t.dims
        raw = np.asarray(t.data).reshape(cfg.num_experts, n, -1)[e]
        return torch.from_numpy(gguf.dequantize(raw, t.type).reshape(n, k))

    _qwen_case(layer, weight, 41, tokens)


# ---- Inkling 2 ----

def _inkling_reference(layer, x: torch.Tensor, deltas: dict | None) -> torch.Tensor:
    """FP32 output of an Inkling 2 MoE layer: the picks' weighted SiTU-GLU experts (the layer's dense weights, gate
    and up rows in the stored order) with deltas added."""
    ids, w = layer.route(x)
    ids, w = ids.long(), w.float()
    out = torch.zeros(x.shape[0], x.shape[1], device="cuda")
    xf = x.float()
    weight = _inkling_weight(layer)
    for e in sorted(set(ids.reshape(-1).tolist())):
        t, j = (ids == e).nonzero(as_tuple=True)
        gate, up, down = (weight(e, p) for p in ("gate", "up", "down"))
        if deltas:
            gate, up, down = gate + deltas["gate"][e].cuda(), up + deltas["up"][e].cuda(), down + deltas["down"][
                e].cuda()
        a = moe.situ_glu(torch.cat((xf[t] @ gate.T, xf[t] @ up.T), dim=1), *layer.caps)
        out.index_add_(0, t, (a @ down.T) * w[t, j, None])
    return out


def _inkling_weight(layer):
    """weight(e, part) of an Inkling 2 MoE layer: its dense weights, gate and up from the stored row order."""
    def weight(e, part):
        if part == "down":
            return layer._dense("down", e, torch.float32).float()
        gu = layer._dense("gate_up", e, torch.float32).float()
        gate, up = (gu[0::2], gu[1::2]) if layer.interleaved else gu.chunk(2)
        return gate if part == "gate" else up

    return weight


def _inkling_case(layer, seed: int, tokens: int, hidden: int):
    from test_expert_disk_families_gpu import INK_EXPERTS

    adapter, deltas = _adapter(layer, "model.llm.", INK_EXPERTS, seed, _inkling_weight(layer))
    x = (torch.randn(tokens, hidden, generator=torch.Generator().manual_seed(seed)) * 0.05).half().cuda()
    rows = [i % 3 != 1 for i in range(tokens)]
    plain = layer(x)
    got = _with_terms(layer, "model.llm.", hidden, adapter, rows, x)
    _check(got, plain, _inkling_reference(layer, x, deltas), _inkling_reference(layer, x, None), rows)


@pytest.mark.parametrize("tokens", [2, 90])
def test_inkling_nvfp4_experts_take_expert_terms(tokens, tmp_path, monkeypatch):
    """NVFP4 experts of the checkpoint with gate and up rows alternating: decode steps split moe_mma_situ (the FP32
    product, the terms on the [gate | up] halves, kernels.lora_act), prompt steps add the terms before the activation
    of the tiled products (Inkling2MoE._large, rows in plan order)."""
    from test_expert_disk_families_gpu import INK_EXPERTS, INK_NV_HIDDEN, INK_PREFIX, INK_TOP_K, INK_WIDTH
    from test_expert_disk_families_gpu import _inkling_safetensors

    cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=INK_WIDTH)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    layer = moe.Inkling2MoE(cfg, _inkling_safetensors("nvfp4", 61, tmp_path / "ckpt"), INK_PREFIX, torch.float16,
                            "cuda", False)
    assert layer.interleaved and layer.gate_up.gemm is not None
    _inkling_case(layer, 71, tokens, INK_NV_HIDDEN)


def _scaled_inkling_checkpoint(kind: str, seed: int, folder):
    """An Inkling 2 MoE layer whose routed experts are GGUF blocks of kind with an F32 .scale factor per expert (as the
    Inkling 2 GGUF builds store them), read back memory-mapped: the layer keeps the blocks and the factors
    (Inkling2MoE.gguf_scale)."""
    from test_expert_disk_families_gpu import INK_EXPERTS, INK_HIDDEN, INK_WIDTH, _InklingFileCheckpoint
    from test_gguf import random_blocks, write_gguf

    ckpt = object.__new__(_InklingFileCheckpoint)
    rng = np.random.default_rng(seed)
    ckpt.router = torch.from_numpy(rng.standard_normal((INK_EXPERTS, INK_HIDDEN)).astype(np.float32)) * 0.1
    ckpt.bias = torch.from_numpy(rng.standard_normal(INK_EXPERTS).astype(np.float32)) * 0.01
    tensors = []
    for i, (w, (k, n)) in enumerate((("gate_up", (INK_HIDDEN, 2 * INK_WIDTH)), ("down", (INK_WIDTH, INK_HIDDEN)))):
        tensors.append((f"blk.0.ffn_{w}_exps.weight", (k, n, INK_EXPERTS), kind,
                        random_blocks(kind, INK_EXPERTS * n * k // gguf.BLOCKS[kind][0], seed + i).tobytes()))
        factor = rng.uniform(0.05, 0.1, INK_EXPERTS).astype(np.float32)
        tensors.append((f"blk.0.ffn_{w}_exps.scale", (INK_EXPERTS,), "F32", factor.tobytes()))
    path = folder / "experts.gguf"
    write_gguf(path, {"general.architecture": "test"}, tensors)
    ckpt.file = gguf.GGUFFile(path)
    ckpt.mapped = {w: ckpt.file.tensors[f"blk.0.ffn_{w}_exps.weight"] for w in ("gate_up", "down")}
    ckpt.mapped |= {f"{w}_scale": ckpt.file.tensors[f"blk.0.ffn_{w}_exps.scale"] for w in ("gate_up", "down")}
    return ckpt


@pytest.mark.parametrize("tokens", [2, 90])
def test_inkling_gguf_experts_with_factors_take_expert_terms(tokens, tmp_path, monkeypatch):
    """GGUF experts with their .scale factor per expert: the gate/up product is FP32 with the factor in, the terms go
    in after it (the adapter changes the true weights, factor included), and the down terms take the routing weight
    only (the down factor is part of the base weight)."""
    from test_expert_disk_families_gpu import INK_EXPERTS, INK_HIDDEN, INK_PREFIX, INK_TOP_K, INK_WIDTH

    cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=INK_WIDTH)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    layer = moe.Inkling2MoE(cfg, _scaled_inkling_checkpoint("Q4_K", 81, tmp_path), INK_PREFIX, torch.float16, "cuda",
                            False)
    assert "gate_up" in layer.gguf_scale and "down" in layer.gguf_scale and not layer.interleaved
    _inkling_case(layer, 91, tokens, INK_HIDDEN)


# ---- Mistral 5 Nano ----

def _nano_case(layer, spec, t: dict, weight, seed: int, tokens: int):
    adapter, deltas = _adapter(layer, "", spec.experts, seed, weight)
    g = torch.Generator().manual_seed(seed)
    r, f = (torch.randn(tokens, spec.hidden, generator=g).half() for _ in range(2))
    rows = [i % 3 != 1 for i in range(tokens)]
    plain = layer(r.cuda(), f.cuda())
    got = _with_terms(layer, "", spec.hidden, adapter, rows, r.cuda(), f.cuda())

    def ref(d):
        w = (lambda e, p: weight(e, p) + d[p][e]) if d else weight
        return lm.reference(spec, lambda n: t[f"layers.0.{n}"], r, f, expert_weight=w).cuda()

    _check(got, plain, ref(deltas), ref(None), rows)


@pytest.mark.parametrize("tokens", [3, 100])
def test_nano_mxfp4_experts_take_expert_terms(tokens):
    """Mistral's MXFP4 experts on the NVFP4 GEMM tiles: moe_mma_act applies the clamped squared ReLU in its launch, so
    steps with terms take its split form (decode slots of 8, prompt slots of 64 in plan order)."""
    from seventy import mxfp4
    from test_latent_moe_layer import SPEC, DictCheckpoint, random_layer

    t = random_layer(SPEC, 7)
    layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(), "cuda")
    assert layer.gguf is None and layer.gate_up.gemm is not None

    def weight(e, p):
        return mxfp4.dequantize(mxfp4.Mxfp4Weight(t[f"layers.0.experts.{e}.{p}.weight"],
                                                  t[f"layers.0.experts.{e}.{p}.weight_scale"]))

    _nano_case(layer, SPEC, t, weight, 17, tokens)


@pytest.mark.parametrize("kind", ["Q4_K", "IQ2_XXS", "F16"])
@pytest.mark.parametrize("tokens", [3, 100])
def test_nano_gguf_experts_take_expert_terms(kind, tokens):
    """GGUF experts of Nano: the terms go into the w1 product before relu2_clamp and into the weighted w2 rows, in
    decode steps and prompt steps (the tiled kernel, or one expert at a time for the types without it)."""
    from test_latent_moe_gguf import SPEC, _layer

    t, ckpt = _layer({"w1": kind, "w2": kind}, 11)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda")
    assert layer.gguf is not None
    _nano_case(layer, SPEC, t, lambda e, p: ckpt.dense(e, p), 27, tokens)
