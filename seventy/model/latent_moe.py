"""The latent mixture-of-experts layer of Mistral 5 Nano (params.json "moe" with expert_latent_dim and
shortcut_moe_pos1), and its FP32 reference.

For a token with routed input r (the normed shortcut read of the block input) and shared input f (the normed FFN
read after the mixer):

    logits = gate r (FP32); s = sigmoid(logits); top = the k largest s + router_biases (score space; logit space
    with bias_on_logits); w_e = s_e / sum_top s * routed_scale
    l = routed_expert_down_proj r                                      [latent]
    y = sum_{e in top} w_e W2_e act(W1_e l)                            [latent]
    out = routed_expert_up_proj rms_norm(y, routed_expert_norm) + shared_w2 act(shared_w1 f)
    act(v) = relu(clamp tanh(v / clamp))^2

The routed experts are MXFP4 (seventy.mxfp4), repacked without rounding for the tensor-core expert products of
seventy/model/moe.py (expert offload and expert profiles included). GGUF files with other expert types (K-quants,
i-quants: unsloth's UD files and the other requantized builds) keep their blocks as stored, on the exact GGUF kernels
of the Qwen GGUF experts (kernels.gguf_gemv for decode, kernels.gguf_moe_gemm for prefill, csrc/gguf_gemv.cu), with
relu2_clamp between the two products; rows that the exact kernel does not take run on the FP32 GGUF kernel (gguf_moe,
reported: kernels.gguf_exact). The shared expert keeps the checkpoint's master weights in FP16, or with fp8_shared
their FP8 block-32 form of Mistral's serving (Fp8BlockWeight: lossy). The router, the latent projections and the norm
stay FP16 and FP32.

Expert and tensor parallel: each rank keeps the experts [e0, e1) (split.balanced), and computes the router and l for
all tokens. The latent norm needs the whole y: routed_sums gives this rank's FP32 part for an all-reduce, normalize
the norm of the reduced sums. Each rank then adds its columns [c0, c1) of the latent through the up projection, and
its part of the shared expert (columns of w1, rows of w2, as a dense MLP): the output is this rank's partial sum for
the all-reduce after the layer. __call__ does all of it, with par.all_reduce for the latent sums.

The math follows Mistral's vLLM implementation (github.com/mistralai, Apache-2.0,
vllm/models/mistral/mistral_large5/nvidia/moe.py, mlp.py and mxfp4_routed_experts.py).
"""

from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass

import numpy as np
import torch

from .. import fallbacks, memory, mxfp4, ops
from ..ops import cpu_experts, expert_pool, kernels, latent_moe
from ..parallel import MLP_ALIGN, Parallel, all_reduce_sum
from ..split import balanced
from ..upload import to_device
from . import moe
from .layers import LORA_HOOK, LoraSite, Source, _to_dtype, side_stream

SMALL_TOKENS = 64
_SUMS_BUFFERS: dict[int, torch.Tensor] = {}


def _sums_view(t: int, width: int, device: torch.device) -> torch.Tensor | None:
    """A view [t, width] of the start of the device's FP32 sums buffer (room for SMALL_TOKENS tokens of the widest
    latent, in whole rows of up to 8192 values), or None for more tokens. The buffer is made at the first call on a
    device; decode warm-ups make that call before any CUDA graph capture."""
    if t > SMALL_TOKENS:
        return None
    key = device.index
    need = -(-SMALL_TOKENS * width // 8192) * 8192
    buf = _SUMS_BUFFERS.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, dtype=torch.float32, device=device)
        _SUMS_BUFFERS[key] = buf
    return buf[: t * width].view(t, width)


_PAIR_BUFFERS: dict[tuple, torch.Tensor] = {}


def prompt_rows() -> int:
    """The rows of the engine's largest prompt step (its prefill budget), which the engine gives its ranks in
    SEVENTY_PROMPT_ROWS before they load the model; 0 without it (the pair buffers are then made at the first prompt
    step)."""
    return int(os.environ.get("SEVENTY_PROMPT_ROWS", "0") or 0)


def _pair_buffer(slot: str, numel: int, dtype: torch.dtype, device) -> torch.Tensor:
    """The device's pair buffer slot ("act": FP16, "sums": FP32) with room for numel values, made once and kept: the
    prompt steps of every latent MoE layer on the device take its start in turn (LatentMoE._pair_buffers). A step
    that needs more makes it again, larger (the smaller one is let go first)."""
    device = torch.device(device)
    key = (device.index if device.index is not None else torch.cuda.current_device(), slot)
    buf = _PAIR_BUFFERS.get(key)
    if buf is None or buf.dtype != dtype or buf.numel() < numel:
        _PAIR_BUFFERS.pop(key, None)
        buf = torch.empty(numel, dtype=dtype, device=device)
        _PAIR_BUFFERS[key] = buf
    return buf


SCALE_GROUP = 32
"""The repacked MXFP4 experts keep one E4M3 scale byte per 32 values (3.34 MB per expert, as stored)."""
FP8_SHARED = os.environ.get("SEVENTY_NANO_FP8", "0") == "1"
"""The shared expert's 16-bit master weights in FP16 (exact; default), or with SEVENTY_NANO_FP8=1 (engine option
--nano-fp8) rounded to FP8 with block-32 scales as Mistral's reference serves them (lossy, half the memory and the
bytes per step; seventy.model.nemochonk.FP8_MASTERS)."""
MXFP4_GGUF = os.environ.get("SEVENTY_NANO_MXFP4_GGUF", "0") == "1"
"""A GGUF file's MXFP4 experts stay GGUF blocks on the exact GGUF kernel (SEVENTY_NANO_MXFP4_GGUF=1; always with the
CPU experts, which then keep one copy in host memory) instead of NVFP4 stacks: the GPU path with the CPU path's
numerics."""


@dataclass(frozen=True)
class LatentMoESpec:
    """The sizes and rules of a latent MoE layer."""

    hidden: int
    latent: int
    experts: int
    top_k: int
    expert_hidden: int
    shared_hidden: int
    routed_scale: float
    clamp: float
    eps: float
    bias_on_logits: bool = False
    router_bias: bool = True


def nano_spec(text) -> LatentMoESpec:
    """The LatentMoESpec of a Nano TextConfig (family_config: NanoConfig of seventy/families/nemochonk.py)."""
    n = text.family_config
    return LatentMoESpec(hidden=text.hidden_size, latent=n.latent_dim, experts=n.num_experts,
                         top_k=n.experts_per_token, expert_hidden=n.expert_hidden,
                         shared_hidden=n.expert_hidden * n.shared_experts, routed_scale=n.routed_scale,
                         clamp=n.clamp, eps=text.rms_norm_eps, bias_on_logits=n.bias_on_logits,
                         router_bias=n.router_bias)


def mm_fp16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [m, k] times w [n, k]^T in FP16: cuBLAS with FP32 sums and one rounding at the end (FP16 reductions of
    split k are turned off for the call), as an FP32 product rounded to FP16, without the FP32 output."""
    matmul = torch.backends.cuda.matmul
    reduced = matmul.allow_fp16_reduced_precision_reduction
    matmul.allow_fp16_reduced_precision_reduction = False
    try:
        return torch.mm(x, w.T)
    finally:
        matmul.allow_fp16_reduced_precision_reduction = reduced


class DenseFP16:
    """An FP16 weight [n, k] for the dense GEMM kernel (up to 64 rows: kernels.dense_gemm) and cuBLAS (prefill:
    unpacked at the call). With q8 (default: the engine option --dense-q8, layers.DENSE_Q8) the weight is kept as
    int8 with an FP16 scale per block of 32 instead (the Q8_0 blocks of --dense-q8, latent_moe.Fp8BlockWeight.from_q8:
    lossy, 1.06 bytes per value) for the block GEMM kernel."""

    def __init__(self, w: torch.Tensor, q8: bool | None = None):
        from .layers import DENSE_Q8

        self.n, self.k = w.shape
        use_q8 = (DENSE_Q8 if q8 is None else q8) and w.is_cuda and self.k % 64 == 0
        self.q8 = latent_moe.Fp8BlockWeight.from_q8(w) if use_q8 else None
        self.packed = kernels.DenseWeight(w) if self.q8 is None else None

    def __call__(self, x: torch.Tensor, out_fp32: bool = False, row_scale: torch.Tensor | None = None,
                 out: torch.Tensor | None = None) -> torch.Tensor:
        """x [m, k] FP16 times the weight^T: FP16 or FP32 [m, n], times row_scale [m] when given. out: a contiguous
        [m, n] tensor of the output dtype to write into, for up to 64 rows (the result is returned)."""
        if out is not None and not (0 < x.shape[0] <= SMALL_TOKENS and out.is_contiguous()):
            out.copy_(self(x, out_fp32=out_fp32, row_scale=row_scale))
            return out
        if self.q8 is not None:
            if 0 < x.shape[0] <= SMALL_TOKENS:
                return latent_moe.fp8_block_gemm(x.contiguous(), self.q8, out_fp32=out_fp32, row_scale=row_scale,
                                                 out=out)
            y = latent_moe.fp8_block_linear(x, self.q8, out_fp32=True)
            if row_scale is not None:
                y = y * row_scale[:, None]
            return y if out_fp32 else y.half()
        if 0 < x.shape[0] <= SMALL_TOKENS:
            return kernels.dense_gemm(x, self.packed, out_fp32=out_fp32, row_scale=row_scale, out=out)
        if not out_fp32 and row_scale is None and x.is_cuda:
            return mm_fp16(x, kernels.dense_unpack(self.packed))
        y = torch.mm(x, kernels.dense_unpack(self.packed).T, out_dtype=torch.float32)
        if row_scale is not None:
            y = y * row_scale[:, None]
        return y if out_fp32 else y.half()


def act_with_terms(runtime, site, pre: torch.Tensor, plain: torch.Tensor | None, clamp: float) -> torch.Tensor:
    """The clamped squared ReLU (FP16) of a product with the LoRA terms that runtime.begin started on site, added
    before the activation; pre: the FP32 product. plain None: the product's own activation is scale_act_f16 of pre
    (FP16 weights), so the terms go into pre and the rows without terms keep their bits. plain: the activated FP16
    output of a fused epilogue (FP8 block weights), whose activation rounds otherwise; the rows that the terms change
    take scale_act_f16 of their sum, the others keep plain's bits."""
    if plain is None:
        runtime.finish(site, pre)
        return latent_moe.scale_act_f16(pre, None, act=1, clamp=clamp)
    summed = pre.clone()
    runtime.finish(site, summed)
    return torch.where((summed != pre).any(dim=1, keepdim=True),
                       latent_moe.scale_act_f16(summed, None, act=1, clamp=clamp), plain)


class BlockLinear:
    """A linear layer of an FP8 block-32 weight (latent_moe.Fp8BlockWeight) or an FP16 one (DenseFP16), with an
    optional clamped squared ReLU on the output (FP32 math and one rounding to FP16 in both forms)."""

    def __init__(self, weight):
        self.weight = weight
        self.n = weight.n

    def __call__(self, x: torch.Tensor, act: int = 0, clamp: float = 0.0, out_fp32: bool = False,
                 addend: torch.Tensor | None = None) -> torch.Tensor:
        """act(x W^T) in FP16 (or FP32); with addend (FP16 [m, n]) the FP16 result plus addend, as the FP16 sum of two
        tensors (in the GEMM's launch for FP8 block weights and up to 64 rows)."""
        if isinstance(self.weight, latent_moe.Fp8BlockWeight):
            if addend is not None and not out_fp32 and 0 < x.shape[0] <= SMALL_TOKENS:
                return latent_moe.fp8_block_gemm(x.contiguous(), self.weight, act=act, clamp=clamp,
                                                 addend=addend.contiguous())
            y = latent_moe.fp8_block_linear(x, self.weight, out_fp32=out_fp32, act=act, clamp=clamp)
            return y if addend is None else y + addend
        y = self.weight(x, out_fp32=act == 1 or out_fp32)
        if act == 1 and not out_fp32 and y.is_cuda:
            y = latent_moe.scale_act_f16(y, None, act=1, clamp=clamp)
        elif act == 1:
            y = latent_moe.relu2_clamp_reference(y, clamp)
        y = y if out_fp32 else y.half()
        return y if addend is None else y + addend


def gguf_q8_weight(ckpt, parts: list[tuple[str, tuple[int, int] | None]], cols: tuple[int, int] | None,
                   device) -> latent_moe.Fp8BlockWeight | None:
    """The rows (module, row range) of a GGUF checkpoint's Q8_0 weights, one under the other, as an fmt 1
    Fp8BlockWeight (the same int8 values and FP16 block scales) on device, or None when a part is not Q8_0 or the
    columns do not make whole 64-column steps."""
    if not hasattr(ckpt, "gguf_part"):
        return None
    values, scales = [], []
    for module, rows in parts:
        if ckpt.gguf_type(module) != "Q8_0":
            return None
        part = ckpt.gguf_part(module, rows=rows, cols=cols)
        if part is None or part[2] % 64:
            return None
        blocks = part[0].reshape(part[0].shape[0], -1, 34)
        scales.append(torch.from_numpy(np.ascontiguousarray(blocks[..., :2])).view(torch.float16).squeeze(-1))
        values.append(torch.from_numpy(np.ascontiguousarray(blocks[..., 2:])).view(torch.int8).reshape(
            blocks.shape[0], -1))
    return latent_moe.Fp8BlockWeight.from_q8_blocks(to_device(torch.cat(values), device),
                                                    to_device(torch.cat(scales), device))


def block_linear(ckpt, module: str, device, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None,
                 fp8: bool = True) -> BlockLinear:
    """The BlockLinear of a checkpoint module ([rows) x [cols) of its weight): FP8 block-32 when the module stores
    FP8 values with block scales (ckpt.mxfp8_blocks), or holds 16-bit masters (ckpt.has_masters) and fp8 (their FP8
    serving form: lossy); the Q8_0 blocks of a GGUF weight (gguf_q8_weight), the blocks of a GGUF weight of another
    type (gguf_shared_linear); else FP16 (the masters as stored). FP8 rows that the block GEMM refuses load in FP16
    and are reported (MXFP8_IN_FP16)."""
    refused = ""
    masters = getattr(ckpt, "has_masters", lambda m: False)(module)
    if (fp8 or not masters) and hasattr(ckpt, "mxfp8_blocks") and ckpt.kind(module) == "mxfp8":
        codes, exps = ckpt.mxfp8_blocks(module, rows=rows, cols=cols)
        try:
            return BlockLinear(latent_moe.Fp8BlockWeight.from_fp8(to_device(codes, device),
                                                                    to_device(exps.to(torch.int32) - 127, device)))
        except ValueError:
            refused = module
            fallbacks.report(MXFP8_IN_FP16, module)
    if torch.device(device).type == "cuda":
        q8 = gguf_q8_weight(ckpt, [(module, rows)], cols, device)
        if q8 is not None:
            return BlockLinear(q8)
    if torch.device(device).type == "cuda":
        lin = gguf_shared_linear(ckpt, module, device, rows, cols)
        if lin is not None:
            return BlockLinear(GGUFLinearWeight(lin))
    w = ckpt.linear_part(module, rows=rows, cols=cols)
    return BlockLinear(DenseFP16(to_device(_fp16(w, refused), device)))


MXFP8_IN_FP16 = ("MXFP8 weights outside the FP8 block GEMM (it takes rows of a multiple of 64 values whose nonzero "
                 "blocks are at most 14 binades apart) load in FP16: twice the GPU memory that the plan counts for "
                 "them")
"""The reason of block_linear (and nemochonk.Projection) for MXFP8 weights in FP16 (seventy.fallbacks)."""
FP16_ROUNDS = "MXFP8 weights in FP16 have values that FP16 does not hold exactly (below its range): they round"
"""The reason of _fp16 for a weight that FP16 rounds (seventy.fallbacks)."""


def _fp16(w: torch.Tensor, module: str = "") -> torch.Tensor:
    """w in FP16; ValueError beyond the FP16 range. With module (an MXFP8 weight that the FP8 block form refused),
    values that FP16 rounds are reported (FP16_ROUNDS)."""
    peak = w.float().abs().max().item() if w.numel() else 0.0
    if peak > 65504.0:
        raise ValueError(f"a weight has values up to {peak:g}, beyond the FP16 range")
    half = w.half()
    if module and not torch.equal(half.float(), w.float()):
        fallbacks.report(FP16_ROUNDS, module)
    return half


def gguf_expert_kinds(ckpt, prefix: str) -> dict[str, str] | None:
    """{"w1": type, "w2": type} of a GGUF checkpoint's routed experts of a MoE sublayer when one of them is not
    MXFP4, or when they stay GGUF blocks for the CPU experts (cpu_experts.enabled) or MXFP4_GGUF (they then load as
    GGUF blocks), else None (MXFP4 experts load as NVFP4 stacks)."""
    if not hasattr(ckpt, "expert_kind"):
        return None
    kinds = {proj: ckpt.expert_kind(prefix, proj) for proj in ("w1", "w2")}
    as_gguf = MXFP4_GGUF or cpu_experts.enabled()
    return kinds if as_gguf or any(kind != "MXFP4" for kind in kinds.values()) else None


def gguf_shared_linear(ckpt, module: str, device, rows: tuple[int, int] | None, cols: tuple[int, int] | None):
    """A GGUF weight of a type other than Q8_0 kept in its blocks (layers.Linear on the exact GGUF kernel, or
    llama.cpp's int8 product for rows that kernel does not take: reported; NVFP4 blocks on the NVFP4 GEMM), or None
    for other weights."""
    from .layers import Linear, Source

    if not hasattr(ckpt, "gguf_part") or ckpt.gguf_type(module) in (None, "Q8_0"):
        return None
    lin = Linear(ckpt, [Source(module, (rows,) if rows else None)], torch.float16, device, cols=cols)
    return lin if lin.gguf is not None or lin.gemm is not None else None


class GGUFLinearWeight:
    """A layers.Linear in GGUF blocks with the call of DenseFP16 (for BlockLinear)."""

    def __init__(self, linear):
        self.linear = linear
        self.n = linear.out_features

    def __call__(self, x: torch.Tensor, out_fp32: bool = False) -> torch.Tensor:
        """x [m, k] FP16 times the weight^T: FP16, or FP32 when out_fp32."""
        y = self.linear(x.contiguous())
        return y.float() if out_fp32 else y


def raw_mxfp4_experts(ckpt, prefix: str, proj: str, e0: int, e1: int,
                      device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(packed codes uint8 [experts, n, k / 2], E8M0 scales uint8 [experts, n, k / 32]) of experts e0 .. e1 - 1 of
    one projection. The checkpoint gives them stacked (ckpt.mxfp4_experts(prefix, proj, e0, e1) ->
    mxfp4.Mxfp4Weight [experts, n, ...]: a GGUF file through mxfp4.from_ggml, unpacked on device when given), or
    per expert (prefix.experts.E.proj.weight and .weight_scale)."""
    if hasattr(ckpt, "mxfp4_experts"):
        w = ckpt.mxfp4_experts(prefix, proj, e0, e1, device=device)
        return w.packed, w.scales
    names = [f"{prefix}.experts.{e}.{proj}" for e in range(e0, e1)]
    first = ckpt.tensor(f"{names[0]}.weight")
    packed = torch.empty(e1 - e0, *first.shape, dtype=torch.uint8)
    scales = torch.empty(e1 - e0, first.shape[0], first.shape[1] // 16, dtype=torch.uint8)
    for i, name in enumerate(names):
        packed[i] = ckpt.tensor(f"{name}.weight").view(torch.uint8)
        scales[i] = ckpt.tensor(f"{name}.weight_scale").view(torch.uint8)
    return packed, scales


def load_mxfp4_experts(ckpt, prefix: str, proj: str, e0: int, e1: int, device,
                       raw: tuple[torch.Tensor, torch.Tensor] | None = None) -> moe.ExpertStack | None:
    """Experts e0 .. e1 - 1 of one projection as an NVFP4 ExpertStack (packed codes, E4M3 scales, alpha per row:
    mxfp4.nvfp4_scales, every value as stored), on device, from raw (raw_mxfp4_experts, read when None). None when
    a row has no NVFP4 form (mxfp4.fits_nvfp4): the experts then stay MXFP4 blocks (mxfp4_block_experts)."""
    packed, scales = raw if raw is not None else raw_mxfp4_experts(ckpt, prefix, proj, e0, e1, device=device)
    dev_scales, dev_packed = to_device(scales, device), to_device(packed, device)
    if not mxfp4.fits_nvfp4(dev_scales, dev_packed):
        return None
    e4m3, alpha = mxfp4.nvfp4_scales(dev_scales, dev_packed)
    del dev_scales
    return moe.ExpertStack(packed=dev_packed, scales=e4m3, alpha=alpha)


def mxfp4_block_experts(ckpt, prefix: str, proj: str, e0: int, e1: int) -> tuple[np.ndarray, str, int]:
    """Experts e0 .. e1 - 1 of an MXFP4 projection as ggml block_mxfp4 rows, every code and scale byte as stored:
    (uint8 [experts, rows, k / 32 * 17], "MXFP4", k), the form of ckpt.gguf_experts. A GGUF file gives its blocks;
    Mistral's packed experts convert without a change of value (cpu_experts.mxfp4_to_ggml)."""
    if hasattr(ckpt, "gguf_experts"):
        return ckpt.gguf_experts(prefix, proj, e0, e1)
    packed, scales = raw_mxfp4_experts(ckpt, prefix, proj, e0, e1)
    return cpu_experts.mxfp4_to_ggml(packed, scales), "MXFP4", 2 * packed.shape[-1]


class LatentMoE(moe.MoE):
    """The latent MoE layer of one rank (module docstring). gate_up and down are the up and down expert stacks (the
    names of moe.MoE, so that its expert offload, expert cache, prefill stage and expert profiles apply)."""

    _pairs: dict | None = None
    """The pair buffers of the prompt step whose routed part begin started on the side stream ("act": FP16, "sums":
    FP32; the device's, _pair_buffers), from begin to end (_pair_tensor)."""

    def __init__(self, spec: LatentMoESpec, ckpt, p: str, par: Parallel, device, fp8_shared: bool | None = None,
                 offload: float | None = None):
        self.spec, self.par, self.device = spec, par, torch.device(device)
        self.prefix = p
        self.top_k = spec.top_k
        self.dtype = torch.float16
        self.cache = None
        self.gguf = None
        self.gguf_float = False
        self.mxfp4_blocks = False
        self.gguf_int8 = self.gguf_int8_rows = False
        self.e0, self.e1 = balanced(spec.experts, par.size, par.rank)
        self.c0, self.c1 = par.span(spec.latent, MLP_ALIGN)
        router = ckpt.tensor(f"{p}.gate.weight").float()
        self._set_router(to_device(router, device))
        self.lora_router = LoraSite.term(f"{p}.gate", (0, router.shape[0]), router.shape[0], "router")
        bias = ckpt.tensor(f"{p}.router_biases").float() if spec.router_bias else None
        self.bias = to_device(bias, device) if bias is not None else None
        self.route_counter = torch.zeros(1, dtype=torch.int32, device=device)
        down = ckpt.tensor(f"{p}.routed_expert_down_proj.weight")
        up = ckpt.tensor(f"{p}.routed_expert_up_proj.weight")[:, self.c0 : self.c1]
        self.lora_down = LoraSite(ckpt, [Source(f"{p}.routed_expert_down_proj", ((0, down.shape[0]),))], side=True)
        self.lora_up = LoraSite(ckpt, [Source(f"{p}.routed_expert_up_proj", ((0, up.shape[0]),))],
                                cols=(self.c0, self.c1)) if self.c1 > self.c0 else LoraSite()
        self.norm = to_device(ckpt.tensor(f"{p}.routed_expert_norm.weight").float(), device)
        cuda = self.device.type == "cuda"
        if cuda:
            self.down_proj = DenseFP16(to_device(_fp16(down), device))
            self.up_proj = DenseFP16(to_device(_fp16(up.contiguous()), device)) if self.c1 > self.c0 else None
        else:
            self.down_proj_w, self.up_proj_w = down.float(), up.float()
        s0, s1 = par.span(spec.shared_hidden, MLP_ALIGN)
        self.shared_cols = s1 - s0
        self.lora_w1 = LoraSite(ckpt, [Source(f"{p}.shared_experts.w1", ((s0, s1),))], side=True) if s1 > s0 \
            else LoraSite()
        self.lora_w2 = LoraSite(ckpt, [Source(f"{p}.shared_experts.w2", ((0, spec.hidden),))], cols=(s0, s1),
                                side=True) if s1 > s0 else LoraSite()
        fp8 = FP8_SHARED if fp8_shared is None else fp8_shared
        if cuda and s1 == s0:
            self.shared_w1 = self.shared_w2 = None
        elif cuda:
            self.shared_w1 = block_linear(ckpt, f"{p}.shared_experts.w1", device, rows=(s0, s1), fp8=fp8)
            self.shared_w2 = block_linear(ckpt, f"{p}.shared_experts.w2", device, cols=(s0, s1), fp8=fp8)
        else:
            self.shared_w1_w = ckpt.linear_part(f"{p}.shared_experts.w1", rows=(s0, s1)).float()
            self.shared_w2_w = ckpt.linear_part(f"{p}.shared_experts.w2", cols=(s0, s1)).float()
        share = moe.EXPERT_OFFLOAD if offload is None else offload
        self.cpu = None
        self.pool = None
        self.mxfp4_src = None
        self._pool_places = None
        self.cpu_mode = cuda and cpu_experts.enabled() and share > 0 and not p.startswith("mtp")
        if gguf_expert_kinds(ckpt, p) is not None:
            self._load_gguf_experts(ckpt, device, share)
            return
        if moe.EXPERT_DISK > 0 and cuda and not hasattr(ckpt, "mxfp4_experts") and hasattr(ckpt, "tensor_span"):
            self.mxfp4_src = (ckpt, p)
        elif moe.EXPERT_DISK > 0 and cuda and hasattr(ckpt, "gguf_expert_tensor") and not p.startswith("mtp"):
            self.mxfp4_src = {proj: ckpt.gguf_expert_tensor(p, proj) for proj in ("w1", "w2")}
        raw_up = raw_mxfp4_experts(ckpt, p, "w1", self.e0, self.e1) if self.cpu_mode else None
        raw_down = raw_mxfp4_experts(ckpt, p, "w2", self.e0, self.e1) if self.cpu_mode else None
        self.gate_up = load_mxfp4_experts(ckpt, p, "w1", self.e0, self.e1, device, raw=raw_up)
        self.down = (load_mxfp4_experts(ckpt, p, "w2", self.e0, self.e1, device, raw=raw_down)
                     if self.gate_up is not None else None)
        if self.down is None:
            del raw_up, raw_down
            self.gate_up = None
            self.mxfp4_blocks = True
            self.mxfp4_src = None
            self._load_gguf_experts(ckpt, device, share)
            return
        if cuda:
            self._to_gemm(share)
            if self.cpu_mode and self.disk_layer is None:
                self._to_cpu()
            torch.cuda.empty_cache()
        del raw_up, raw_down

    def _load_gguf_experts(self, ckpt, device, offload: float) -> None:
        """This rank's routed experts in GGUF blocks (ckpt.gguf_experts): self.gguf maps "w1" and "w2" to (uint8
        [experts, rows, bytes per row], type, values per row). On the exact kernel the K-quants load as 32-row tiles,
        the i-quants as 8-row tiles (kernels.GGUF_IQ_TILED; not in a layer whose experts the CPU computes, which reads
        the GGUF rows as stored) and the types of kernels.GGUF_PLANAR as planes (as the Qwen GGUF experts,
        moe.MoE._load_gguf); with moe.GGUF_INT8 the decode steps take the int8 configs of the exact kernel
        (gguf_int8, kernels.gguf_int8_config), or with types that only the FP32 kernel takes and no offload the int8
        products of the GGUF rows as stored (gguf_int8_rows, moe.gguf_int8_products); with offload, the experts that
        moe.MoE._offload_gguf does not keep in the GPU bank go to pinned host memory. On the CPU the
        blocks stay in host memory for the reference. A projection of a float type (gguf.FLOAT_TYPES) holds FP16
        values [experts, rows, values per row] on the GPU instead (gguf_float: kernels.moe_gemm in decode steps,
        cuBLAS in prefill steps, as moe.MoE computes the experts of BF16 checkpoints); with offload their bytes move as
        the blocks do (moe.MoE._offload_gguf), and the GPU keeps the bank as FP16 values."""
        from .. import gguf
        from ..ops import kernels

        self.gguf = {}
        parts = {proj: self.ckpt_experts(ckpt, proj) for proj in ("w1", "w2")}
        self._gguf_raw = ({proj: ckpt.gguf_expert_tensor(self.prefix, proj) for proj in ("w1", "w2")}
                          if moe.EXPERT_DISK > 0 and hasattr(ckpt, "gguf_expert_tensor") else None)
        self.gguf_float = any(kind in gguf.FLOAT_TYPES for _, kind, _ in parts.values())
        for proj, (rows, kind, k) in parts.items():
            w = torch.from_numpy(rows)
            if self.device.type == "cuda" and kind in gguf.FLOAT_TYPES:
                w = _to_dtype(gguf.float_values(rows, kind), torch.float16)
            self.gguf[proj] = (to_device(w, self.device) if self.device.type == "cuda" else w, kind, k)
        del parts
        self.gate_up = self.down = moe.ExpertStack()
        self.gguf_ptrs = {}
        if self.device.type != "cuda":
            self.gguf_exact = False
            return
        self.gguf_exact = all([kernels.gguf_exact(kind, k, "routed experts", moe.EXPERT_PATH)
                               for _, kind, k in self.gguf.values()])
        self.gguf_int8 = moe.GGUF_INT8 and self.gguf_exact and not self.gguf_float
        self.gguf_int8_rows = (moe.GGUF_INT8 and not self.gguf_exact and not offload and not self.gguf_float
                               and all(moe.gguf_int8_takes(kind, k) for _, kind, k in self.gguf.values()))
        if self.gguf_exact:
            cpu_store = self.cpu_mode and self._cpu_layout()
            for proj, (w, kind, k) in list(self.gguf.items()):
                if (kind in kernels.GGUF_EXPERT_TILED and not (cpu_store and kind in kernels.GGUF_IQ_TILED)
                        and w.shape[1] % 32 == 0 and kernels.gguf_gemv_fits(kernels.GGUF_EXPERT_TILED[kind], k)):
                    for a in range(0, w.shape[0], moe.GGUF_TILE_EXPERTS):
                        w[a : a + moe.GGUF_TILE_EXPERTS] = kernels.gguf_tile_k(w[a : a + moe.GGUF_TILE_EXPERTS], kind)
                    self.gguf[proj] = (w, kernels.GGUF_EXPERT_TILED[kind], k)
                elif kind in kernels.GGUF_PLANAR:
                    self.gguf[proj] = (kernels.gguf_planar(w, kind), kernels.GGUF_PLANAR[kind], k)
                    del w
        n = self.e1 - self.e0
        hosted = int(round(n * offload)) if not self.prefix.startswith("mtp") else 0
        if hosted and moe.EXPERT_DISK > 0 and self.mxfp4_blocks and self._gguf_raw is None:
            raise ValueError(f"{self.prefix}: --expert-disk reads MXFP4 experts in their NVFP4 form, and rows of this "
                             "layer span more exponents than E4M3 scales hold (they stay MXFP4 blocks)")
        if self.gguf_float:
            self.cpu_mode = False
        if hosted and self.gguf_float:
            for proj, (w, kind, k) in list(self.gguf.items()):
                self.gguf[proj] = (w.view(torch.uint8) if w.dtype == torch.float16 else w, kind, k)
            self._offload_gguf(hosted, (("w1", "pad"), ("w2", "pad")))
            for proj, (w, kind, k) in list(self.gguf.items()):
                if kind in gguf.FLOAT_TYPES:
                    self.gguf[proj] = (w.view(torch.float16), kind, k)
        elif hosted:
            if not self.gguf_exact:
                kinds = ", ".join(sorted({kind for _, kind, _ in self.gguf.values()}))
                raise ValueError(f"{self.prefix}: experts of GGUF type {kinds} cannot stay in host memory "
                                 "(--expert-offload needs types of the exact GGUF kernel)")
            if self.cpu_mode and self._cpu_layout():
                self._offload_gguf_cpu(hosted)
            else:
                if self.cpu_mode:
                    moe.note_gpu_layout(tuple(kind for _, kind, _ in self.gguf.values()))
                self.cpu_mode = False
                self._offload_gguf(hosted, (("w1", "pad"), ("w2", "pad")))
        if self.cache is None and moe.EXPERT_COUNT and not self.prefix.startswith("mtp"):
            self.cache = moe.ExpertCache.counting(n, self.device)
        torch.cuda.empty_cache()

    @property
    def offloadable(self) -> bool:
        """Whether --expert-offload can keep a share of this layer's experts in host memory: on the GPU, NVFP4
        experts, GGUF blocks of the exact kernel and float GGUF experts (gguf_float)."""
        return self.device.type == "cuda" and (self.gguf is None or self.gguf_exact or self.gguf_float)

    def _cpu_layout(self) -> bool:
        """Whether the CPU computes this layer's experts (memory.cpu_expert_types_ok of their types, the rule that the
        panel's plan also follows), in the form that the exact GPU kernels read (GGUF rows, or the GPU's planes and
        tiles of them), so that the GPU reads the CPU store in prefill steps."""
        kinds = [kind for _, kind, _ in self.gguf.values()]
        return memory.cpu_expert_types_ok(*kinds) and all(cpu_experts.has_type(kind) for kind in kinds)

    def _offload_gguf_cpu(self, hosted: int) -> None:
        """Expert offload with the experts in host memory computed on the CPU in decode steps (--expert-compute cpu):
        the GPU share of the experts (local - hosted) is a pool of expert_pool.slots_for of it (expert_pool.ExpertPool,
        the LRU slots that the GPU computes with the CPU's numerics; only for the types that the pool kernels read,
        expert_pool.has_types), and the most used experts (_preference) of the rest stay in a GPU bank per projection;
        all others go to the CPU store (cpu_experts.CpuExpertLayer: their rows in the form of the exact GPU kernels,
        one copy, page-locked). The pointer tables (gguf_ptrs) lead to the bank or to the CPU store, so that prefill
        steps read the host experts over PCIe as moe.MoE._offload_gguf does (or from their slot,
        ExpertPool.prefill_pointers). The stand-in stacks present the bank as there. With the expert disk tier
        (--expert-disk) the host experts stay in the model files and the store computes from the tier's staging bank
        (moe.MoE._offload_gguf_cpu); the layer has no pool then (its filler copies experts from host memory after
        their step, when the staging bank holds another layer's experts), so the whole GPU share stays in the bank:
        the bits of SEVENTY_CPU_EXPERT_POOL=off. Without the GPU expert cache (--expert-cache off;
        memory.expert_cache_on) the layer has no pool either."""
        from types import SimpleNamespace

        from .. import families

        local = self.e1 - self.e0
        prefer = self._preference(self.prefix)
        (rows1, kind1, _), (rows2, kind2, _) = self.gguf["w1"], self.gguf["w2"]
        row_bytes = (rows1.shape[-1], rows2.shape[-1])
        disk = moe.EXPERT_DISK > 0 and self.device.type == "cuda" and self._gguf_raw is not None
        cache = memory.expert_cache_on(families.named("nemochonk"), False) and expert_pool.enabled() and not disk
        pooled = cache and expert_pool.has_types(kind1, kind2)
        if cache and not pooled and hosted < local:
            expert_pool.note_no_pool((kind1, kind2))
        slots = expert_pool.slots_for(local - hosted) if pooled else 0
        pooled = slots > 0
        resident = sorted(prefer[: local - hosted - slots])
        keep = set(resident)
        off = [e for e in range(local) if e not in keep]
        bank_index = {e: i for i, e in enumerate(resident)}
        host_index = {e: i for i, e in enumerate(off)}
        cached = [e for e in prefer if e not in keep]
        first = cached[: moe.disk_tier(self.device, self.par.rank).slots(len(off), self.top_k)] if disk else []
        warm = [e for e in prefer if e not in keep][:slots]
        single = pooled and bool(warm) and memory.EXPERT_CACHE_COPY == "single"
        stored = [e for e in off if e not in set(warm)] if single else off
        capacity = len(stored) + (memory.CACHE_COPY_SPARES if single else 0)
        self.cpu = cpu_experts.CpuExpertLayer(kind1, kind2, local, self.spec.latent, self.spec.expert_hidden,
                                              self.spec.clamp, mode=cpu_experts.MODE_GGUF, device=self.device,
                                              top_k=self.top_k, slots=capacity, pairs=pooled)
        if not disk:
            for a in range(0, len(stored), 64):
                part = torch.tensor(stored[a : a + 64], device=rows1.device)
                self.cpu.load(stored[a : a + 64], rows1[part].cpu().numpy(), rows2[part].cpu().numpy())
            self.cpu.pin()
        warm_rows = None
        if single:
            rows = {region: {e: w[e].cpu().numpy() for e in warm} for region, w in ((0, rows1), (1, rows2))}

            def warm_rows(region: int, e: int, rows=rows) -> np.ndarray:
                return rows[region][e]
        del rows1, rows2
        banks, ptrs, arrays = {}, {}, {}
        first_w = self.gguf["w1"][0]
        placeholder = torch.zeros(local, 1, 16, dtype=torch.uint8, device=first_w.device)
        for proj, name in enumerate(("w1", "w2")):
            w = self.gguf[name][0]
            bank = torch.empty((len(resident), *w.shape[1:]), dtype=torch.uint8, device=w.device)
            if resident:
                bank[:] = w[torch.tensor(resident, device=w.device)]
            if disk:
                arrays[name] = w[torch.tensor(first or [0], device=w.device)].cpu()
                ptrs[name] = moe.expert_table([bank[bank_index[e]] if e in keep else None for e in range(local)],
                                              w.device)
            else:
                host = self.cpu.expert_pointers(proj)
                table = [bank[bank_index[e]].data_ptr() if e in keep else host.get(e, 0) for e in range(local)]
                ptrs[name] = torch.tensor(table, dtype=torch.int64, device=w.device)
            banks[name] = bank
            self.gguf[name] = (bank, *self.gguf[name][1:])
            del w
        banks["pad"] = placeholder
        ptrs["pad"] = torch.tensor([placeholder[e].data_ptr() for e in range(local)], dtype=torch.int64,
                                   device=first_w.device)
        del first_w
        torch.cuda.empty_cache()

        def stack(a, b):
            return SimpleNamespace(gemm=SimpleNamespace(wpk=banks[a], wsc=banks[b]), gemm_ptrs=(ptrs[a], ptrs[b]),
                                   host=None, host_index=host_index, bank_index=bank_index, gemm_experts=local,
                                   pool=0, on_gpu=len(resident), nvfp4=False)

        self.gate_up, self.down = stack("w1", "pad"), stack("w2", "pad")
        self.gguf_ptrs = {"w1": ptrs["w1"], "w2": ptrs["w2"]}
        self._set_cpu_mask(off, [e for e in prefer if e not in keep])
        self.gpu_resident = bool(resident)
        if disk:
            arrays["pad"] = torch.zeros(max(1, len(first)), 1, 16, dtype=torch.uint8)
            self.disk_cpu_regions = {"w1": 0, "w2": 1}
            self._disk_register(["w1", "pad", "w2", "pad"], host_index, banks, ptrs, arrays, cached, 0)
            return
        if pooled:
            self.pool = expert_pool.ExpertPool(self.cpu, off, slots, (kind1, kind2), row_bytes, self.spec.clamp,
                                               self.device, [e for e in prefer if e not in keep], e0=self.e0,
                                               single=single, warm_rows=warm_rows)
        if moe.EXPERT_COUNT:
            self.cache = moe.ExpertCache(self.gate_up, self.down, [e for e in prefer if e not in keep], count=True)

    def ckpt_experts(self, ckpt, proj: str) -> tuple:
        """(uint8 [experts, rows, bytes per row], type, values per row) of this rank's experts of proj: the GGUF
        blocks as stored, or the MXFP4 blocks of a layer with a row that has no NVFP4 form (mxfp4_blocks,
        mxfp4_block_experts)."""
        if self.mxfp4_blocks:
            return mxfp4_block_experts(ckpt, self.prefix, proj, self.e0, self.e1)
        return ckpt.gguf_experts(self.prefix, proj, self.e0, self.e1)

    def _set_router(self, router: torch.Tensor) -> None:
        """Keep the router FP32 [E, H] as FP16 times 2^e when that holds it exactly (one FP16 product with FP32 sums,
        scaled back by gate_scale = 2^-e), else FP32."""
        self.router, self.gates, self.gate_scale = router, None, 1.0
        if router.device.type != "cuda":
            return
        top = router.abs().max().item()
        e = math.floor(math.log2(32768.0 / top)) if top > 0 else 0
        scaled = router * 2.0**e
        if torch.equal(scaled.half().float(), scaled):
            self.router = scaled.half()
            self.gates = kernels.DenseWeight(self.router)
            self.gate_scale = 2.0**-e
            self.gate_rows = torch.full((SMALL_TOKENS,), self.gate_scale, device=router.device)

    def _to_gemm(self, offload: float) -> None:
        from .. import families

        n = self.e1 - self.e0
        hosted = int(round(n * offload)) if not self.prefix.startswith("mtp") else 0
        self._pool_slots = 0
        if hosted:
            pool = 0 if self.cpu_mode else moe.gpu_path_slots(n, hosted)
            if self.cpu_mode and self.mxfp4_src is None:
                form = "NVFP4G32"
                self._pool_slots = moe.MoE._cpu_pool_slots(self, n, hosted, (form,), families.named("nemochonk"),
                                                           nvfp4=True)
            prefer = self._preference(self.prefix)
            resident = prefer[: max(0, n - hosted - pool - self._pool_slots)]
            if self.mxfp4_src is not None:
                self._disk_mxfp4(resident, pool, prefer)
                return
            warm = moe.store_order(n, set(resident), prefer, self._pool_slots)[1]
            for stack in (self.gate_up, self.down):
                stack.to_gemm(resident, pool, scale_group=SCALE_GROUP, pin=not self.cpu_mode, last=warm)
            if pool or moe.EXPERT_COUNT:
                self.cache = moe.ExpertCache(self.gate_up, self.down, [e for e in prefer if e not in set(resident)],
                                             count=moe.EXPERT_COUNT)
        else:
            for stack in (self.gate_up, self.down):
                stack.to_gemm(scale_group=SCALE_GROUP)
            if moe.EXPERT_COUNT and not self.prefix.startswith("mtp"):
                self.cache = moe.ExpertCache(self.gate_up, self.down, [], count=True)

    def _disk_mxfp4(self, resident: list[int], pool: int, prefer: list[int]) -> None:
        """Expert offload of MXFP4 experts in their NVFP4 form with the expert disk tier (moe.MoE._disk_gemm): the
        tier reads each offloaded expert's codes and UE8M0 scales from the model files into the GEMM tiles of the
        host banks (scale group 32): Mistral's safetensors experts (prefix.experts.E.w1/w2 .weight and .weight_scale:
        MXFP4_SCALES), or the ggml MXFP4 blocks of a GGUF file (mxfp4_src {"w1": tensor, "w2": tensor}: MXFP4_BLOCKS,
        each expert's blocks read once). With --expert-compute cpu the CPU store of _to_cpu (clamped squared ReLU)
        computes from the staging bank."""
        cpu_layer = ((lambda slots: self._nvfp4_cpu_layer(slots, act=cpu_experts.ACT_RELU2, clamp=self.spec.clamp))
                     if self.cpu_mode else None)
        if isinstance(self.mxfp4_src, dict):
            blocks = {"gate_up": (self.mxfp4_src["w1"], "MXFP4", False), "down": (self.mxfp4_src["w2"], "MXFP4", False)}
            self._disk_gemm(resident, pool, prefer, None, None, None, cpu_layer, group=SCALE_GROUP, blocks=blocks)
            self.mxfp4_src = None
            return
        ckpt, p = self.mxfp4_src

        def name(proj: str, suffix: str):
            return lambda e: f"{p}.experts.{self.e0 + e}.{proj}.{suffix}"

        sources = [[name("w1", "weight")], [name("w1", "weight_scale"), name("w1", "weight")],
                   [name("w2", "weight")], [name("w2", "weight_scale"), name("w2", "weight")]]
        self._disk_gemm(resident, pool, prefer, ckpt, sources, ["codes", "mxfp4_scales", "codes", "mxfp4_scales"],
                        cpu_layer, group=SCALE_GROUP)
        self.mxfp4_src = None

    def _to_cpu(self) -> None:
        """Move the experts in host memory of the repacked NVFP4 stacks (Mistral's MXFP4 checkpoint: GEMM tiles with
        one scale per 32 values) into the CPU store (moe.MoE._nvfp4_to_cpu with the clamped squared ReLU), for the
        decode steps (_cpu_sums, or with GPU expert pool slots _pool_rows): one host copy, which the prefill stage
        reads too."""
        if not self.gate_up.host_index:
            self.cpu_mode = False
            return
        self.pool = moe.MoE._nvfp4_to_cpu(self, self._preference(self.prefix), act=cpu_experts.ACT_RELU2,
                                          clamp=self.spec.clamp, slots=self._pool_slots)

    def _set_cpu_mask(self, hosted: list[int], prefer: list[int]) -> None:
        """cpu_mask (bool [local experts] on the GPU): the host experts that the CPU computes in decode steps, all
        but cpu_experts.gpu_read of them (prefer: the host experts in order of preference); gpu_any: whether the GPU
        computes any expert in decode steps."""
        local = self.e1 - self.e0
        read = set(cpu_experts.gpu_read(prefer))
        mask = torch.zeros(local, dtype=torch.bool)
        mask[[e for e in hosted if e not in read]] = True
        self.cpu_mask = mask.to(self.device)
        self.gpu_any = len(hosted) - int(mask.sum()) + (local - len(hosted)) > 0

    def _pool_normed(self, r: torch.Tensor) -> torch.Tensor:
        """routed_normed of a decode step with the GPU expert pool on one GPU (_pool_rows): moe_latent_norm adds the
        rows of the picks in pick order (as the GPU path) and applies the norm."""
        y, flat = self._pool_rows(r)
        return self._norm_copies(lambda w: latent_moe.moe_latent_norm(y, flat, self.top_k, self.e0, self.e1, w,
                                                                      self.spec.eps))

    def _pool_rows(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(y FP32 [T * k, latent]: the weighted output of each pick of this rank's experts, ids int32 [T * k]) of a
        decode step with the GPU expert pool (expert_pool.ExpertPool): the pool sorts the picks into resident ones
        (the GPU's own kernels), ones in a valid slot (the pool kernels, the CPU's numerics) and misses (the CPU, on
        side stream 5, at the same time; the pool requests fills for some of them). At one pool setting the same bits
        whatever the pool holds (not across settings: resident experts compute with the GPU's own kernels, and a
        layer without a pool takes _cpu_sums). Rows of other ranks' picks are not written. LoRA terms on the routed
        experts (seventy.lora_host): the CPU and the pool add them in one order, the resident rows on the GPU path."""
        t, k, s = r.shape[0], self.top_k, self.spec
        ids, weights = self.route(r)
        lat = self.latent(r)
        lora = moe.expert_lora(self)
        if self.cache is not None and self.cache.uses is not None:
            local = ids.reshape(-1).long() - self.e0
            inside = (local >= 0) & (local < self.cache.uses.numel())
            self.cache.uses.index_add_(0, local.clamp(0, self.cache.uses.numel() - 1), inside.int())
        flat = ids.reshape(-1).contiguous()
        gw = weights.reshape(-1).contiguous()
        cpu_ids = self.cpu.pick_ids(t, k)
        gids, pool_ids, pplan = self.pool.classify(flat, cpu_ids)
        cur = torch.cuda.current_stream(r.device)
        side = side_stream(r.device, 5)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            y_cpu = self.cpu.step_picks(lat, weights, lora=lora.host.step_buffers(self) if lora is not None else None)
        y = torch.empty(t * k, s.latent, dtype=torch.float32, device=r.device)
        if self.gpu_resident:
            self._gpu_rows(lat, gids, gw, y, lora)
        terms = lora.host.pool(self, gw.float().contiguous()) if lora is not None else None
        if self.pool.gated is not None:
            self.pool.gated_rows(lat, pplan, pool_ids, y, k, gw.float(), None, tokens=t, lora=terms)
        elif terms is not None:
            self.pool.relu2_rows(lat, pplan, pool_ids, y, k, gw, t, terms)
        else:
            h = torch.empty(t * k, s.expert_hidden, dtype=torch.float16, device=r.device)
            self.pool.rows(True, lat, pplan, h, row_div=k, tokens=t)
            self.pool.rows(False, h, pplan, y, row_div=1, pair_weight=gw, tokens=t)
        cur.wait_stream(side)
        self.pool.merge(y, y_cpu, cpu_ids)
        return y, flat

    def _gpu_rows(self, lat: torch.Tensor, gids: torch.Tensor, gw: torch.Tensor, y: torch.Tensor, lora) -> None:
        """The weighted rows y (FP32 [T * k, latent]) of the picks gids (int32 [T * k], global expert ids, -1: a pick
        of the CPU or the pool) that the GPU's own kernels compute in a decode step with experts on the CPU
        (_cpu_sums, _pool_rows), with the LoRA terms of the step (lora: the runtime when the step adds terms on the
        layer's experts, else None) before the activation and after the down product."""
        t, k, s = lat.shape[0], self.top_k, self.spec
        plan = kernels.moe_plan(gids, self.e0, self.e1, 8)
        if self.gguf is not None:
            (w1, kind1, k1), (w2, kind2, k2) = self.gguf["w1"], self.gguf["w2"]
            gp = self.gguf_ptrs
            a = torch.empty(t * k, s.expert_hidden, dtype=torch.float16, device=lat.device)
            kernels.gguf_gemv(lat, w1, kind1, k1, a, plan, row_div=k, ptrs=gp.get("w1"))
            if lora is not None:
                lora.moe_terms(self, "gate_up", lat, a, gids)
            latent_moe.relu2_clamp(a, s.clamp, out=a)
            kernels.gguf_gemv(a, w2, kind2, k2, y, plan, pair_weight=gw, ptrs=gp.get("w2"))
        else:
            if lora is not None:
                a = self._act_terms(lora, lat, plan, 8, gids)
            else:
                a = torch.empty(t * k, self.gate_up.n, dtype=torch.float16, device=lat.device)
                latent_moe.moe_mma_act(lat, k, self.gate_up, plan, a, 8, s.clamp)
            latent_moe.moe_mma_act(a, 1, self.down, plan, y, 8, 0.0, pair_weight=gw, act=0)
        if lora is not None:
            lora.moe_terms(self, "down", a, y, gids, pair_weight=gw.float().contiguous())

    def _cpu_sums(self, r: torch.Tensor) -> torch.Tensor:
        """The FP32 latent sums [T, latent] of a decode step with experts on the CPU: the picks of cpu_mask run on the
        CPU (cpu_experts, on side stream 5), the others on the GPU at the same time (the plan and the sum skip the
        CPU picks, whose id becomes -1 there). With expert use counts (--expert-profile), every pick counts (the
        layer has no GPU slots, so the plan needs no cache). A layer of the expert disk tier first gets the host
        experts that the step uses into the staging bank (_stage_disk), before the CPU and the GPU read them. The
        router logits and the latent input come from one launch (logits_and_latent). Without GPU picks (gpu_any False:
        the CPU holds every local expert) the CPU takes the local ids as they are: the library skips the ids of other
        ranks' experts (below 0 or above its experts)."""
        t, k, s = r.shape[0], self.top_k, self.spec
        logits, lat = self.logits_and_latent(r)
        ids, weights = self.route_logits(logits)
        if self.disk_layer is not None:
            self._stage_disk(ids.reshape(-1).to(torch.int32).contiguous())
        if self.cache is not None and self.cache.uses is not None:
            local = ids.reshape(-1).long() - self.e0
            inside = (local >= 0) & (local < self.cache.uses.numel())
            self.cache.uses.index_add_(0, local.clamp(0, self.cache.uses.numel() - 1), inside.int())
        if self.gpu_any:
            host, cpu_ids = self._host_picks(ids)
        else:
            cpu_ids = ids if self.e0 == 0 else ids - self.e0
        lora = moe.expert_lora(self)
        buffers = lora.host.step_buffers(self) if lora is not None else None
        cur = torch.cuda.current_stream(r.device)
        side = side_stream(r.device, 5)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            y_cpu = self.cpu.step(lat, cpu_ids, weights, lora=buffers)
        if not self.gpu_any:
            cur.wait_stream(side)
            return y_cpu
        gids = torch.where(host, -1, ids).int().reshape(-1)
        gw = weights.reshape(-1)
        y = torch.empty(t * k, s.latent, dtype=torch.float32, device=r.device)
        self._gpu_rows(lat, gids, gw, y, lora)
        sums = latent_moe.moe_latent_sum(y, gids, k, self.e0, self.e1)
        cur.wait_stream(side)
        if not torch.cuda.is_current_stream_capturing():
            y_cpu.record_stream(cur)
        return sums + y_cpu

    def logits(self, r: torch.Tensor) -> torch.Tensor:
        """Router logits FP32 [T, E] of the routed input r FP16 [T, H], with the LoRA terms of the step's adapters on
        the router (lora_router)."""
        if self.gates is not None and 0 < r.shape[0] <= SMALL_TOKENS:
            lg = kernels.dense_gemm(r.contiguous(), self.gates, row_scale=self.gate_rows[: r.shape[0]])
        elif self.router.dtype == torch.float16:
            lg = torch.mm(r, self.router.T, out_dtype=torch.float32) * self.gate_scale
        else:
            lg = kernels.router_rows(r, self.router)
            if lg is None:
                lg = r.float() @ self.router.float().T
        return self.lora_router.add_terms(r, lg)

    def route(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(ids int32 [T, k], weights FP32 [T, k]) of the routed input r (moe_route_sigmoid; reference on the CPU)."""
        return self.route_logits(self.logits(r))

    def route_logits(self, lg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """route from the router logits lg FP32 [T, E]."""
        s = self.spec
        if lg.is_cuda:
            return latent_moe.moe_route_sigmoid(lg, s.top_k, self.bias, s.routed_scale, eps=0.0,
                                                bias_on_logits=s.bias_on_logits)
        ids, w = latent_moe.moe_route_sigmoid_reference(lg, s.top_k, self.bias, s.routed_scale,
                                                        bias_on_logits=s.bias_on_logits)
        return ids.int(), w

    def latent(self, r: torch.Tensor) -> torch.Tensor:
        """The latent input l = routed_expert_down_proj r, FP16 [T, latent], plus the LoRA terms of the step's adapters
        (lora_down)."""
        return self.lora_down.add_terms(r, self.down_proj(r))

    def logits_and_latent(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits(r), latent(r)): one launch for both (kernels.dense_gemm_group, the same bits) when both weights take
        the warp-split FP16 kernel for the rows of r, else two."""
        t = r.shape[0]
        packed = getattr(self.down_proj, "packed", None) if r.is_cuda else None
        if (packed is not None and self.gates is not None and 0 < t <= SMALL_TOKENS
                and r.is_contiguous() and kernels.dense_wk_splits(t, self.gates) is not None
                and kernels.dense_wk_splits(t, packed) is not None):
            logits, lat = kernels.dense_gemm_group([(r, self.gates, True, self.gate_rows[:t]),
                                                    (r, packed, False, None)])
            return self.lora_router.add_terms(r, logits), self.lora_down.add_terms(r, lat)
        return self.logits(r), self.latent(r)

    def _expert_pairs(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """(y FP32 [rows, latent]: each local pair's weighted expert output, ids int32 [T * k], rows int32 [T * k]
        of y (prefill) or None (y row = pair))."""
        if self.gguf is not None:
            return self._gguf_pairs(r)
        t, k, s = r.shape[0], self.top_k, self.spec
        lat = None
        if t <= SMALL_TOKENS and self.disk_layer is None:
            logits, lat = self.logits_and_latent(r)
            ids, weights, plan = latent_moe.moe_route_sigmoid_plan(
                logits, k, self.bias, s.routed_scale, self.e0, self.e1, 8, self.route_counter,
                bias_on_logits=s.bias_on_logits, cache=self.cache)
        else:
            ids, weights = self.route(r)
            ids = ids.reshape(-1)
            if t <= SMALL_TOKENS:
                self._stage_disk(ids.to(torch.int32).contiguous())
                plan = kernels.moe_plan(ids, self.e0, self.e1, 8, cache=self.cache)
        if lat is None:
            lat = self.latent(r)
        lora = moe.expert_lora(self)
        if t <= SMALL_TOKENS:
            if lora is not None:
                a = self._act_terms(lora, lat, plan, 8, ids)
            else:
                a = torch.empty(t * k, self.gate_up.n, dtype=torch.float16, device=r.device)
                latent_moe.moe_mma_act(lat, k, self.gate_up, plan, a, 8, s.clamp)
            y = torch.empty(t * k, s.latent, dtype=torch.float32, device=r.device)
            latent_moe.moe_mma_act(a, 1, self.down, plan, y, 8, 0.0, pair_weight=weights.reshape(-1), act=0)
            if lora is not None:
                lora.moe_terms(self, "down", a, y, ids, pair_weight=weights.reshape(-1).float())
            return y, ids, None
        plan, rows, _ = kernels.moe_plan_large(ids, self.e0, self.e1, 64)
        if self.cache is not None:
            self.cache.count_prefill(ids, self.e0)
        m = ids.numel()
        bank = self._prompt_bank(ids)
        ptrs = self.stage_ptrs[bank] if bank is not None else (None, None)
        if bank is None and self.pool is not None:
            ptrs = self._pool_tables()
        spans = lora.prompt_spans(t, k * self.gate_up.n * 4) if lora is not None else [(0, t)]
        if len(spans) > 1:
            y, rows = self._prompt_ranges(lora, lat, ids, weights, ptrs, spans)
            if bank is not None:
                self.stage.release(self, bank)
            return y, ids, rows
        if lora is not None:
            a = self._act_terms(lora, lat, plan, 64, ids, prow=rows, compact=2, ptrs=ptrs[0], m=m)
        else:
            a = self._pair_tensor("act", (m, self.gate_up.n), torch.float16, r.device)
            latent_moe.moe_mma_act(lat, k, self.gate_up, plan, a, 64, s.clamp, compact=2, ptrs=ptrs[0])
        y = self._pair_tensor("sums", (m, s.latent), torch.float32, r.device)
        latent_moe.moe_mma_act(a, 1, self.down, plan, y, 64, 0.0, pair_weight=weights.reshape(-1), compact=3,
                               ptrs=ptrs[1], act=0)
        if lora is not None:
            lora.moe_terms(self, "down", a, y, ids, prow=rows, pair_weight=weights.reshape(-1).float())
        if bank is not None:
            self.stage.release(self, bank)
        return y, ids, rows

    lora_prompt_addend = True
    """Prompt steps take the adapter terms on the experts whole in the fused launch (_act_terms on all pairs):
    LoraRuntime.fixed_bytes counts that addend at a graph step's rows, and eager steps run it in token ranges
    (_prompt_ranges)."""

    def _prompt_ranges(self, lora, lat: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, ptrs: tuple,
                       spans: list) -> tuple[torch.Tensor, torch.Tensor]:
        """The prompt launches of _expert_pairs in the token ranges spans (LoraRuntime.prompt_spans: the FP32 addend
        of a range's picks fits half of the room of adapters loaded while the engine runs): each range plans its
        picks (64-row slots) and runs both launches with its terms (LoraRuntime.rows: the step tables of its rows).
        Returns (y FP32 [pairs, latent]: the ranges' rows one after the other, rows int32 [pairs]: each pick's row
        of y, -1 for picks of other ranks). A pick's products do not depend on the other picks of its slot."""
        k, s = self.top_k, self.spec
        y = self._pair_tensor("sums", (ids.numel(), s.latent), torch.float32, lat.device)
        rows = torch.empty(ids.numel(), dtype=torch.int32, device=lat.device)
        w = weights.reshape(-1)
        for t0, t1 in spans:
            p0, p1 = t0 * k, t1 * k
            part = ids[p0:p1]
            plan, at, _ = kernels.moe_plan_large(part, self.e0, self.e1, 64)
            out = y[p0:p1]
            with lora.rows(t0, t1, (p1 - p0) * self.gate_up.n * 4):
                a = self._act_terms(lora, lat[t0:t1], plan, 64, part, prow=at, compact=2, ptrs=ptrs[0], m=p1 - p0)
                latent_moe.moe_mma_act(a, 1, self.down, plan, out, 64, 0.0, pair_weight=w[p0:p1], compact=3,
                                       ptrs=ptrs[1], act=0)
                lora.moe_terms(self, "down", a, out, part, prow=at, pair_weight=w[p0:p1].float())
            rows[p0:p1] = torch.where(at >= 0, at + p0, at)
        return y, rows

    def _act_terms(self, lora, lat: torch.Tensor, plan: tuple, per: int, ids: torch.Tensor,
                   prow: torch.Tensor | None = None, compact: int = 0, ptrs=None, m: int | None = None
                   ) -> torch.Tensor:
        """The activated w1 rows (FP16 [m, expert_hidden], m = pairs by default) of the NVFP4/MXFP4 experts with the
        step's adapter terms on the experts: the w1 terms (lora.expert_addend, rows as the launch writes them) go
        into the launch's FP32 products before its clamped squared ReLU (act 3 of moe_mma_act), so rows without terms
        keep the bits of the plain launch."""
        m = ids.numel() if m is None else m
        a = self._pair_tensor("act", (m, self.gate_up.n), torch.float16, lat.device)
        latent_moe.moe_mma_act(lat, self.top_k, self.gate_up, plan, a, per, self.spec.clamp, compact=compact,
                               ptrs=ptrs, addend=lora.expert_addend(self, lat, ids, rows=m, prow=prow))
        return a

    def lora_dense(self, proj: str, e: int) -> torch.Tensor:
        """Local expert e's weight FP32 [n, k] of w1 (proj "gate_up") or w2 ("down"), as the layer computes with it
        (moe.MoE.lora_dense)."""
        name = "w1" if proj == "gate_up" else "w2"
        if name in (getattr(self, "gguf", None) or {}):
            return self._expert_fp16(name, e).float()
        return (self.gate_up if proj == "gate_up" else self.down).dense(e, torch.float32)

    def lora_experts(self) -> dict | None:
        """The routed experts as LoRA sites (moe.MoE.lora_experts): w1 (no gate) on the latent input before the
        clamped squared ReLU, w2 back to the latent width after it; None when this rank holds no expert."""
        if self.e1 <= self.e0:
            return None
        s = self.spec
        return {"module": f"{self.prefix}.experts", "gate_up": [("w1", s.latent, 0, s.expert_hidden)],
                "down": [("w2", s.expert_hidden, 0, s.latent)]}

    def _pool_tables(self) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """The pointer tables (codes, scales) of gate_up and down for a prompt step without a prefill stage with the
        GPU expert pool of the NVFP4 GEMM tiles: an expert in a valid slot at its rows in the slot, every other expert
        at its rows in the CPU store (ExpertPool.prefill_table; the same bytes, so the same bits). A pool with one host
        copy (single) moves its experts in the store: the tables start from the store's slot table after the wait of
        moe.stageless_sync (ExpertPool.store_bases)."""
        pool = self.pool
        if self._pool_places is None:
            self._pool_places = [pool.slot_place(s.gemm_ptrs[h]) for s in (self.gate_up, self.down) for h in range(2)]
        bases = [s.gemm_ptrs[h] for s in (self.gate_up, self.down) for h in range(2)]
        if pool.single:
            moe.stageless_sync(pool)
            bases = [pool.store_bases(b, place) for b, place in zip(bases, self._pool_places)]
        none = torch.full_like(pool.slot_of, -1)
        return tuple(tuple(pool.prefill_table(bases[2 * j + h], self._pool_places[2 * j + h], none, pool.slot_of, 0, 0)
                           for h in range(2)) for j in range(2))

    def _gguf_pairs(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """_expert_pairs with GGUF experts: up to SMALL_TOKENS tokens on the exact GGUF kernel with the plan of 8
        pairs per slot (kernels.gguf_gemv; with gguf_int8 its int8 configs, kernels.gguf_int8_config; with
        gguf_int8_rows moe.gguf_int8_products; else the FP32 GGUF kernel, kernels.gguf_moe), more on the tiled kernel
        with slots of 64 pairs in plan order (kernels.gguf_moe_gemm; else one expert at a time, dequantized to FP16, on
        cuBLAS). relu2_clamp runs on the FP16 hidden rows between the products. With float experts (gguf_float) the
        plan has kernels.MOE_ROWS_PER_SLOT pairs per slot for kernels.moe_gemm (_gguf_moe)."""
        from ..ops import kernels

        t, k, s = r.shape[0], self.top_k, self.spec
        (w1, kind1, k1), (w2, kind2, k2) = self.gguf["w1"], self.gguf["w2"]
        gp = self.gguf_ptrs
        if t <= SMALL_TOKENS:
            per = kernels.MOE_ROWS_PER_SLOT if self.gguf_float else 8
            if self.disk_layer is None:
                ids, weights, plan = latent_moe.moe_route_sigmoid_plan(
                    self.logits(r), k, self.bias, s.routed_scale, self.e0, self.e1, per, self.route_counter,
                    bias_on_logits=s.bias_on_logits, cache=self.cache)
            else:
                ids, weights = self.route(r)
                ids = ids.reshape(-1)
                self._stage_disk(ids)
                plan = kernels.moe_plan(ids, self.e0, self.e1, per, cache=self.cache)
            lat = self.latent(r)
            a = torch.empty(t * k, w1.shape[1], dtype=torch.float16, device=r.device)
            y = torch.empty(t * k, s.latent, dtype=torch.float32, device=r.device)
            lora = moe.expert_lora(self)
            if self.gguf_int8_rows:
                moe.gguf_int8_products(lat, w1, kind1, k1, a, plan, row_div=k)
                if lora is not None:
                    lora.moe_terms(self, "gate_up", lat, a, ids)
                latent_moe.relu2_clamp(a, s.clamp, out=a)
                moe.gguf_int8_products(a, w2, kind2, k2, y, plan, pair_weight=weights.reshape(-1))
            elif self.gguf_exact:
                pairs = kernels.local_pairs(kernels.int8_tokens(t), k, self.e1 - self.e0, s.experts)
                c1, c2 = ((kernels.gguf_int8_config(kind1, w1.shape[-2], k1, pairs),
                           kernels.gguf_int8_config(kind2, w2.shape[-2], k2, pairs)) if self.gguf_int8 else (0, 0))
                kernels.gguf_gemv(lat, w1, kind1, k1, a, plan, row_div=k, ptrs=gp.get("w1"), int8=c1)
                if lora is not None:
                    lora.moe_terms(self, "gate_up", lat, a, ids)
                latent_moe.relu2_clamp(a, s.clamp, out=a)
                kernels.gguf_gemv(a, w2, kind2, k2, y, plan, pair_weight=weights.reshape(-1), ptrs=gp.get("w2"),
                                  int8=c2)
            else:
                self._gguf_moe("w1", lat, k, plan, per, a)
                if lora is not None:
                    lora.moe_terms(self, "gate_up", lat, a, ids)
                latent_moe.relu2_clamp(a, s.clamp, out=a)
                self._gguf_moe("w2", a, 1, plan, per, y, pair_weight=weights.reshape(-1))
            if lora is not None:
                lora.moe_terms(self, "down", a, y, ids, pair_weight=weights.reshape(-1).float())
            return y, ids, None
        ids, weights = self.route(r)
        ids = ids.reshape(-1)
        weights = weights.reshape(-1)
        lat = self.latent(r)
        if self.cache is not None:
            self.cache.count_prefill(ids, self.e0)
        lora = moe.expert_lora(self)
        if not self.gguf_exact:
            if lora is not None:
                return self._dequantized_terms(lora, lat, ids, weights), ids, None
            return self._gguf_pairs_dequantized(lat, ids, weights), ids, None
        plan, rows, _ = kernels.moe_plan_large(ids, self.e0, self.e1, 64)
        m = ids.numel()
        bank = self._prompt_bank(ids)
        ptrs = ((self.stage_ptrs[bank][0][0], self.stage_ptrs[bank][1][0]) if bank is not None
                else (gp.get("w1"), gp.get("w2")))
        if bank is None and self.pool is not None:
            static = (gp["w1"], gp["w2"])
            if self.pool.single:
                moe.stageless_sync(self.pool)
                static = tuple(self.pool.store_bases(t, self.pool.slot_place(t)) for t in static)
            ptrs = self.pool.prefill_pointers(*static)
        a = self._pair_tensor("act", (m, w1.shape[1]), torch.float16, r.device)
        kernels.gguf_moe_gemm(lat, w1, kind1, k1, a, plan, row_div=k, compact=2, ptrs=ptrs[0])
        if lora is not None:
            lora.moe_terms(self, "gate_up", lat, a, ids, prow=rows)
        latent_moe.relu2_clamp(a, s.clamp, out=a)
        y = self._pair_tensor("sums", (m, s.latent), torch.float32, r.device)
        kernels.gguf_moe_gemm(a, w2, kind2, k2, y, plan, pair_weight=weights, compact=3, ptrs=ptrs[1])
        if lora is not None:
            lora.moe_terms(self, "down", a, y, ids, prow=rows, pair_weight=weights.float())
        if bank is not None:
            self.stage.release(self, bank)
        return y, ids, rows

    def _prompt_bank(self, ids: torch.Tensor) -> int | None:
        """The prefill stage bank of a prompt step with these picks (ids int32 [pairs]; PrefillStage.acquire), or
        None without a stage; a layer of the expert disk tier without a stage first gets the offloaded experts that
        the step uses into its host banks (the staging bank)."""
        if self.disk_layer is None:
            return self.stage.acquire(self) if self.stage is not None else None
        ids = ids.to(torch.int32).contiguous()
        if self.stage is not None:
            return self.stage.acquire(self, ids)
        self.disk_tier.stage(self.disk_layer, ids, None)
        return None

    def _gguf_moe(self, proj: str, x: torch.Tensor, row_div: int, plan: tuple, per: int, out: torch.Tensor,
                  pair_weight: torch.Tensor | None = None) -> None:
        """One projection of the plan's pairs (slots of up to per pairs) into out, for experts that the exact GGUF
        kernel does not take: FP16 values of float experts on kernels.moe_gemm, other GGUF blocks on
        kernels.gguf_moe; both read offloaded experts through the projection's pointer table (gguf_ptrs)."""
        w, kind, k = self.gguf[proj]
        if w.dtype == torch.float16:
            kernels.moe_gemm(x, row_div, w, None, None, plan, out.shape[0], pair_weight=pair_weight, out=out, rows=per,
                             ptrs=self.gguf_ptrs.get(proj))
        else:
            kernels.gguf_moe(x, row_div, w, kind, k, plan, out, pair_weight=pair_weight, ptrs=self.gguf_ptrs.get(proj))

    def _expert_fp16(self, proj: str, e: int, arrays: list | None = None) -> torch.Tensor:
        """FP16 weight [rows, values per row] of local expert e of a projection that the exact GGUF kernel does not
        take: the FP16 values of float experts, else its blocks dequantized (kernels.gguf_dequant). Offloaded experts
        (moe.MoE._offload_gguf; in a layer with a float projection the other projection's blocks move too): the bank
        row, or for an expert in host memory its copy in arrays (the four arrays of the layer's PrefillStage bank: w1,
        a placeholder, w2, a placeholder) when given, else in host memory; blocks are then dequantized as above."""
        w, kind, k = self.gguf[proj]
        if proj in self.gguf_ptrs:
            stack = self.gate_up if proj == "w1" else self.down
            if e in stack.bank_index:
                raw = w[stack.bank_index[e]]
            elif arrays is not None:
                i = stack.host_index[e]
                per = math.prod(w.shape[1:]) * w.element_size()
                a = arrays[0 if proj == "w1" else 2]
                raw = a[i * per : (i + 1) * per].view(w.dtype).view(w.shape[1:])
            else:
                host, i = moe.host_copy(stack, e)
                raw = host[0][i].view(w.dtype).view(w.shape[1:]).to(w.device)
            return raw if w.dtype == torch.float16 else kernels.gguf_dequant(raw, kind, k)
        return w[e] if w.dtype == torch.float16 else kernels.gguf_dequant(w[e], kind, k)

    def _gguf_pairs_dequantized(self, lat: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """y FP32 [pairs, latent] (row = pair) of GGUF experts of types without the exact kernel: each local
        expert's weights in FP16 (_expert_fp16), its pairs on cuBLAS."""
        k, s = self.top_k, self.spec
        experts = self.e1 - self.e0
        y = self._pair_tensor("sums", (ids.numel(), s.latent), torch.float32, lat.device).zero_()
        local = ids.long() - self.e0
        mine = torch.nonzero((local >= 0) & (local < experts)).reshape(-1)
        order = mine[torch.argsort(local[mine], stable=True)]
        counts = torch.bincount(local[order], minlength=experts).tolist()
        bank = self._prompt_bank(ids)
        arrays = self.stage.banks[bank] if bank is not None else None
        start = 0
        for e, c in enumerate(counts):
            if not c:
                continue
            pairs = order[start : start + c]
            start += c
            h = mm_fp16(lat[pairs // k], self._expert_fp16("w1", e, arrays))
            h = latent_moe.relu2_clamp(h.contiguous(), s.clamp)
            out = torch.mm(h, self._expert_fp16("w2", e, arrays).T, out_dtype=torch.float32)
            y[pairs] = out * weights[pairs, None]
        if bank is not None:
            self.stage.release(self, bank)
        return y

    def _dequantized_terms(self, lora, lat: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """_gguf_pairs_dequantized with the step's adapter terms on the experts (moe.loop_terms): the same products of
        each local expert on cuBLAS, the w1 terms before the clamped squared ReLU and the w2 terms after it; y FP32
        [pairs, latent] (row = pair)."""
        s = self.spec
        bank = self._prompt_bank(ids)
        arrays = self.stage.banks[bank] if bank is not None else None
        rows, order, _ = moe.loop_terms(
            self, lora, lat, ids, weights, lambda e, x: mm_fp16(x, self._expert_fp16("w1", e, arrays)),
            lambda h: latent_moe.relu2_clamp(h, s.clamp),
            lambda e, a: torch.mm(a, self._expert_fp16("w2", e, arrays).T, out_dtype=torch.float32))
        y = self._pair_tensor("sums", (ids.numel(), s.latent), torch.float32, lat.device).zero_()
        y[order] = rows
        if bank is not None:
            self.stage.release(self, bank)
        return y

    def routed_sums(self, r: torch.Tensor) -> torch.Tensor:
        """This rank's FP32 part [T, latent] of y (the sum over the token's picks of its local experts), for an
        all-reduce over the ranks (reduce_sums) before normalize. On the GPU, for up to SMALL_TOKENS tokens, the sums
        are a view of the device's sums buffer, which reduce_sums sends without a copy."""
        out = _sums_view(r.shape[0], self.spec.latent, r.device) if r.is_cuda else None
        if r.is_cuda and r.shape[0] <= SMALL_TOKENS and self.pool is not None:
            y, ids = self._pool_rows(r)
            return latent_moe.moe_latent_sum(y, ids, self.top_k, self.e0, self.e1, out=out)
        if r.is_cuda and r.shape[0] <= SMALL_TOKENS and self.cpu is not None:
            return self._cpu_sums(r)
        y, ids, rows = self._expert_pairs(r)
        return latent_moe.moe_latent_sum(y, ids, self.top_k, self.e0, self.e1, rows=rows, out=out)

    def reduce_sums(self, sums: torch.Tensor, par: Parallel | None = None) -> torch.Tensor:
        """The all-reduce of the FP32 latent sums [T, latent] over the ranks of par (default: the layer's). With the
        peer-to-peer all-reduce (par.custom), the sums travel as whole rows of its width: the flat sums cut into rows,
        the tail of the last row unused (the sums buffer holds them so, see _sums_view; other sums are copied
        there). Else parallel.all_reduce_sum (NCCL; in the row-invariant mode in rank order)."""
        par = par or self.par
        t, width = sums.shape
        custom = par.custom
        if custom is None or not sums.is_cuda:
            return all_reduce_sum(sums)
        rows = -(-t * width // custom.dim)
        buf = _SUMS_BUFFERS.get(sums.device.index)
        if rows > custom.max_rows or buf is None or rows * custom.dim > buf.numel():
            return all_reduce_sum(sums)
        if sums.data_ptr() != buf.data_ptr() or not sums.is_contiguous():
            buf[: t * width].view(t, width).copy_(sums)
        out = custom.reduce(buf[: rows * custom.dim].view(rows, custom.dim))
        return out.view(-1)[: t * width].view(t, width)

    def normalize(self, sums: torch.Tensor) -> torch.Tensor:
        """rms_norm(y) * routed_expert_norm FP16 [T, latent] of the all-reduced sums."""
        return self._norm_copies(lambda w: latent_moe.moe_latent_norm(None, None, self.top_k, 0, 0, w, self.spec.eps,
                                                                      sums=sums))

    def _norm_copies(self, norm_with) -> torch.Tensor:
        """norm_with(self.norm) (the normed latent of the step's rows from a norm weight), and in a LoRA step whose
        adapters hold copies of routed_expert_norm (ops.NORM_HOOK.norm_groups) the rows of each such mix from
        norm_with(the mix's weight)."""
        z = norm_with(self.norm)
        for rows, (w,) in (ops.NORM_HOOK.norm_groups((self.norm,)) if ops.NORM_HOOK is not None else ()):
            z[rows] = norm_with(w).index_select(0, rows)
        return z

    def routed_normed(self, r: torch.Tensor) -> torch.Tensor:
        """rms_norm(y) * routed_expert_norm FP16 [T, latent] on one GPU (sum and norm in one launch); on several
        GPUs, routed_sums, par.all_reduce and normalize."""
        if self.par.size > 1:
            return self.normalize(self.reduce_sums(self.routed_sums(r)))
        if self.pool is not None and r.is_cuda and r.shape[0] <= SMALL_TOKENS:
            return self._pool_normed(r)
        if self.cpu is not None and r.is_cuda and r.shape[0] <= SMALL_TOKENS:
            return self.normalize(self._cpu_sums(r))
        y, ids, rows = self._expert_pairs(r)
        return self._norm_copies(lambda w: latent_moe.moe_latent_norm(y, ids, self.top_k, self.e0, self.e1, w,
                                                                      self.spec.eps, rows=rows))

    def begin(self, r: torch.Tensor) -> torch.Tensor:
        """Start the routed part on side stream 4 of the device, so that it runs beside the mixer (it reads only the
        block input r): on one GPU the normed latent z (routed_normed), on several this rank's FP32 sums
        (routed_sums; the caller all-reduces them, for example with the mixer's all-reduce, then calls normalize).
        The returned tensor is ready after end(). Works in CUDA graph capture. The CPU runs it at once, and so does
        a step whose adapters have terms on the latent input when the step has no side LoRA workspaces
        (LoraRuntime.side_ready: eager steps of more than 64 rows). A prompt step takes the device's pair buffers
        (_pair_buffers)."""
        runtime = LORA_HOOK.runtime
        if not r.is_cuda or (self.lora_down.takes_terms() and not runtime.side_ready()):
            self._pending = self._pairs = None
            return self.routed_normed(r) if self.par.size == 1 else self.routed_sums(r)
        cur = torch.cuda.current_stream(r.device)
        side = side_stream(r.device, 4)
        eager = r.shape[0] > SMALL_TOKENS and not torch.cuda.is_current_stream_capturing()
        self._pairs = self._pair_buffers(r) if eager else None
        side.wait_stream(cur)
        with torch.cuda.stream(side), runtime.side() if runtime is not None else contextlib.nullcontext():
            out = self.routed_normed(r) if self.par.size == 1 else self.routed_sums(r)
        self._pending = out
        return out

    def _pair_widths(self) -> tuple[int, int]:
        """(values per pair of the activated w1 rows, 0 for GGUF experts without the exact kernel, which take no such
        buffer; values per pair of the weighted w2 rows)."""
        if self.gguf is not None:
            return (self.gguf["w1"][0].shape[1] if self.gguf_exact else 0), self.spec.latent
        return self.gate_up.n, self.spec.latent

    def make_pair_buffers(self, rows: int) -> None:
        """The device's pair buffers for prompt steps of up to rows tokens (prompt_rows: the engine's prefill budget),
        made when the model loads, before the start's profile run: the profile then counts them once, with the
        loaded memory, and no prompt step makes or frees them (_pair_buffers)."""
        if self.device.type != "cuda" or rows <= SMALL_TOKENS:
            return
        act, sums = self._pair_widths()
        if act:
            _pair_buffer("act", rows * self.top_k * act, torch.float16, self.device)
        _pair_buffer("sums", rows * self.top_k * sums, torch.float32, self.device)

    def _pair_buffers(self, r: torch.Tensor) -> dict:
        """The pair buffers of a prompt step of r's tokens (the activated w1 rows and the weighted w2 rows: 880 MiB
        at the prefill budget of Mistral 5 Nano on 4 GPUs): the device's buffers that every layer's prompt steps
        take in turn (_pair_buffer; the current stream waited for the side stream at the end of the layer before).
        A new tensor in each prompt step (880 MiB made and let go 50 times a step) left the allocator's pools in
        pieces: on the side stream they stayed cached where the main stream could not take them (1.2 GiB mapped, 8
        MiB in use), made on the main stream other allocations split the freed blocks, and a later step found no
        piece of 640 MiB. At the pool's limit the allocator then gave every cached block back with a device
        synchronization and tried again (about 1,400 times in a 512K-token prompt on a full prefix cache, 15 % of
        its prefill speed; 128 times in the first 512K-token prompt of a fresh engine with the buffers made on the
        main stream in each step)."""
        pairs = r.shape[0] * self.top_k
        act, sums = self._pair_widths()
        out = {"sums": _pair_buffer("sums", pairs * sums, torch.float32, r.device)}
        if act:
            out["act"] = _pair_buffer("act", pairs * act, torch.float16, r.device)
        return out

    def _pair_tensor(self, slot: str, shape: tuple, dtype: torch.dtype, device) -> torch.Tensor:
        """A tensor of shape for a pair buffer (slot "act" or "sums"): the start of the buffer that begin made for
        this step when it holds shape (_pair_buffers; the side stream uses it in order, so the token ranges of
        _prompt_ranges reuse it), else a new tensor."""
        buf = (self._pairs or {}).get(slot)
        n = math.prod(shape)
        if buf is not None and buf.dtype == dtype and buf.numel() >= n:
            return buf[:n].view(shape)
        return torch.empty(shape, dtype=dtype, device=device)

    def end(self, out: torch.Tensor) -> torch.Tensor:
        """Make the current stream wait for the routed part that begin started on the side stream; returns its
        tensor (a routed part that ran on the current stream needs no wait: in a CUDA graph capture a wait on the idle
        side stream is an error)."""
        if out.is_cuda and self._pending is out:
            cur = torch.cuda.current_stream(out.device)
            cur.wait_stream(side_stream(out.device, 4))
            if not torch.cuda.is_current_stream_capturing():
                out.record_stream(cur)
        self._pending = None
        self._pairs = None
        return out

    def shared(self, f: torch.Tensor) -> torch.Tensor:
        """This rank's part of the shared expert, FP16 [T, H]: w2 act(w1 f), with the LoRA terms of the step's
        adapters on w1 (before the activation) and on w2."""
        if self.shared_w1 is None:
            return f.new_zeros(f.shape[0], self.spec.hidden)
        h = self.shared_first(f)
        return self.lora_w2.add_terms(h, self.shared_w2(h))

    def shared_first(self, f: torch.Tensor) -> torch.Tensor:
        """act(w1 f) of the shared expert, FP16 [T, shared columns], with the LoRA terms of the step's adapters on w1
        (act_with_terms)."""
        clamp = self.spec.clamp
        runtime = LORA_HOOK.runtime
        site = runtime.begin(self.lora_w1, f) if runtime is not None and self.lora_w1.row_map else None
        if site is None:
            return self.shared_w1(f, act=1, clamp=clamp)
        fused = (self.shared_w1(f, act=1, clamp=clamp) if isinstance(self.shared_w1.weight, latent_moe.Fp8BlockWeight)
                 else None)
        return act_with_terms(runtime, site, self.shared_w1(f, out_fp32=True), fused, clamp)

    def up(self, z: torch.Tensor) -> torch.Tensor:
        """This rank's part of routed_expert_up_proj z, FP16 [T, H] (the latent columns [c0, c1)), plus the LoRA terms
        of the step's adapters (lora_up)."""
        if self.up_proj is None:
            return z.new_zeros(z.shape[0], self.spec.hidden)
        part = z if (self.c0, self.c1) == (0, self.spec.latent) else z[:, self.c0 : self.c1]
        return self.lora_up.add_terms(part, self.up_proj(part))

    def finish(self, z: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """This rank's partial output FP16 [T, H] from the normed latent z and the shared input f: up(z) + shared(f),
        with the shared expert on a side stream in steps of up to 64 tokens. Only its first
        projection runs there; its second one adds up(z) in its own launch (fp8_block_gemm addend, the same bits as
        the FP16 sum). With LoRA terms the shared expert runs on the side stream in the side workspaces
        (LoraRuntime.side), and terms on its second projection end the addend form: routed + (w2 h + terms), the bits
        of the one-stream form up(z) + shared(f) that a step without side workspaces runs."""
        runtime = LORA_HOOK.runtime
        terms = any(site.takes_terms() for site in (self.lora_up, self.lora_w1, self.lora_w2))
        if not (f.is_cuda and f.shape[0] <= SMALL_TOKENS) or (terms and not runtime.side_ready()):
            return self.up(z) + self.shared(f)
        cur = torch.cuda.current_stream(f.device)
        side = side_stream(f.device, 3)
        side.wait_stream(cur)
        fused = self.shared_w1 is not None and self.up_proj is not None
        with torch.cuda.stream(side), runtime.side() if terms else contextlib.nullcontext():
            shared = self.shared_first(f) if fused else self.shared(f)
        routed = self.up(z)
        cur.wait_stream(side)
        if not torch.cuda.is_current_stream_capturing():
            shared.record_stream(cur)
        if fused and not self.lora_w2.takes_terms():
            return self.shared_w2(shared, addend=routed)
        if fused:
            return routed + self.lora_w2.add_terms(shared, self.shared_w2(shared))
        return routed + shared

    def __call__(self, r: torch.Tensor, f: torch.Tensor):
        """This rank's partial sum FP16 [T, H] of the layer output (complete on one GPU) for the routed input r and
        the shared input f (FP16 [T, H] each). The CPU runs the FP32 reference."""
        if not r.shape[0]:
            return r.new_zeros(0, self.spec.hidden)
        if not r.is_cuda:
            return self._reference(r, f).to(r.dtype)
        return self.finish(self.routed_normed(r), f)

    def _dense_expert(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 (W1, W2) of local expert e (CPU reference)."""
        if self.gguf is None:
            return self.gate_up.dense(e, torch.float32), self.down.dense(e, torch.float32)
        from ..gguf import dequantize

        return tuple(torch.from_numpy(dequantize(w[e].numpy(), kind).reshape(w.shape[1], k)).float()
                     for w, kind, k in (self.gguf["w1"], self.gguf["w2"]))

    def _reference(self, r: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        s = self.spec
        lat = r.float() @ self.down_proj_w.T
        ids, w = self.route(r)
        y = torch.zeros(r.shape[0], s.latent)
        for t in range(r.shape[0]):
            for j in range(s.top_k):
                e = int(ids[t, j])
                if not self.e0 <= e < self.e1:
                    continue
                w1, w2 = self._dense_expert(e - self.e0)
                y[t] += w[t, j] * (latent_moe.relu2_clamp_reference(lat[t] @ w1.T, s.clamp) @ w2.T)
        z = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + s.eps) * self.norm
        routed = z[:, self.c0 : self.c1] @ self.up_proj_w.T
        h = latent_moe.relu2_clamp_reference(f.float() @ self.shared_w1_w.T, s.clamp)
        return routed + h @ self.shared_w2_w.T


def reference(spec: LatentMoESpec, tensors, r: torch.Tensor, f: torch.Tensor,
              shared_fp8: bool | None = None, expert_weight=None) -> torch.Tensor:
    """The FP32 reference of the whole layer (one rank holding everything): tensors(name) gives a checkpoint tensor
    of the layer by its name after the prefix ("gate.weight", "experts.7.w1.weight", ...). The experts are the
    exact MXFP4 values, or expert_weight(e, "w1" or "w2") (FP32, for example dequantized GGUF blocks); the shared
    expert the FP8 block-32 values (shared_fp8 true: Mistral's serving) or the BF16 master weights (false); None
    follows the layer's default (FP8_SHARED). r, f: [T, H] (any float dtype)."""
    shared_fp8 = FP8_SHARED if shared_fp8 is None else shared_fp8
    rf, ff = r.float(), f.float()
    logits = rf @ tensors("gate.weight").float().T
    bias = tensors("router_biases").float() if spec.router_bias else None
    ids, w = latent_moe.moe_route_sigmoid_reference(logits, spec.top_k, bias, spec.routed_scale,
                                                    bias_on_logits=spec.bias_on_logits)
    lat = rf @ tensors("routed_expert_down_proj.weight").float().T
    y = torch.zeros(r.shape[0], spec.latent)
    for e in sorted(set(ids.reshape(-1).tolist())):
        if expert_weight is not None:
            w1, w2 = expert_weight(e, "w1").float(), expert_weight(e, "w2").float()
        else:
            w1, w2 = (mxfp4.dequantize(mxfp4.Mxfp4Weight(tensors(f"experts.{e}.{p}.weight"),
                                                         tensors(f"experts.{e}.{p}.weight_scale")))
                      for p in ("w1", "w2"))
        for t, j in (ids == e).nonzero().tolist():
            h = latent_moe.relu2_clamp_reference(lat[t] @ w1.T, spec.clamp)
            y[t] += w[t, j] * (h @ w2.T)
    z = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + spec.eps) * tensors("routed_expert_norm.weight").float()
    routed = z @ tensors("routed_expert_up_proj.weight").float().T

    def shared_weight(name: str) -> torch.Tensor:
        w = tensors(f"shared_experts.{name}.weight").float()
        if not shared_fp8:
            return w
        s = tensors(f"shared_experts.{name}.qscale_weight").float()
        q = (w.view(w.shape[0], -1, 32) / s[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        return (q * s[..., None]).view_as(w)

    h = latent_moe.relu2_clamp_reference(ff @ shared_weight("w1").T, spec.clamp)
    return routed + h @ shared_weight("w2").T

