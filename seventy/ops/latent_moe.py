"""Operations of the latent mixture-of-experts layer of Mistral 5 Nano (and the sigmoid router of the other
sigmoid-routed MoE models), with their PyTorch references.

- moe_route_sigmoid: sigmoid scores, a load-balancing bias for the choice, the top k, renormalized and scaled weights
  (csrc/latent_moe.cu).
- relu2_clamp: relu(c tanh(x / c))^2, the activation of Nano's experts and MLPs.
- moe_mma_act: the grouped expert product of seventy_moe_mma with that activation in its epilogue.
- moe_latent_norm and moe_latent_sum: the sum of each token's routed outputs, then the RMS norm of the latent space.
- Fp8BlockWeight, fp8_block_gemm and fp8_block_linear: FP8 E4M3 weights with a power-of-two scale per block of 32
  input columns (MXFP8; the FP8 linears of Nano) on the tensor cores (csrc/fp8_block.cu).

The math follows Mistral's vLLM implementation of Mistral Large 5 and Nano (github.com/mistralai, Apache-2.0,
vllm/models/mistral/mistral_large5/nvidia/moe.py and mlp.py).
"""

from __future__ import annotations

import ctypes

import torch

from ._lib import check, lib
from .kernels import _LANES, _expect, _stream

E4M3_MAX = 448.0
FP8_BLOCK = 32
FP8_BLOCK_TOP = 7
FP8_BLOCK_BIAS = 15
FP8_BLOCK_GEMM_ROWS = 64


def moe_route_sigmoid(logits: torch.Tensor, k: int, bias: torch.Tensor | None, scale: float, renorm: bool = True,
                      eps: float = 0.0, bias_on_logits: bool = False, experts: int | None = None,
                      ids: torch.Tensor | None = None,
                      weights: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The picks of sigmoid-routed experts: (ids int32 [tokens, k], weights FP32 [tokens, k]).

    logits: FP32 [tokens, >= experts] (rows may be strided); experts: the first columns to read (default all).
    s = sigmoid(logits). The choice is the top k of s + bias (bias_on_logits: logits + bias), in descending order,
    ties to the lower expert id; bias FP32 [experts] or None. Pick j weighs s_j / (sum of the k s + eps) * scale
    (renorm), else s_j * scale. ids and weights: outputs to write into (CUDA graphs)."""
    if not logits.is_cuda or logits.dtype != torch.float32:
        raise ValueError("logits must be a CUDA FP32 tensor")
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    t = logits.shape[0]
    e = logits.shape[1] if experts is None else experts
    if bias is not None:
        _expect(bias, "bias", torch.float32)
    ids = ids if ids is not None else torch.empty(t, k, dtype=torch.int32, device=logits.device)
    weights = weights if weights is not None else torch.empty(t, k, dtype=torch.float32, device=logits.device)
    check("moe_route_sigmoid", lib().seventy_moe_route_sigmoid(
        logits.data_ptr(), logits.stride(0), t, e, k, bias.data_ptr() if bias is not None else None,
        int(bias_on_logits), int(renorm), eps, scale, ids.data_ptr(), weights.data_ptr(), _stream(logits)))
    return ids, weights


def moe_route_sigmoid_plan(logits: torch.Tensor, k: int, bias: torch.Tensor | None, scale: float, e0: int, e1: int,
                           per: int, counter: torch.Tensor, renorm: bool = True, eps: float = 0.0,
                           bias_on_logits: bool = False, experts: int | None = None, cache=None) -> tuple:
    """moe_route_sigmoid and kernels.moe_plan in one launch (seventy_moe_route_sigmoid_plan, the same ids, weights
    and plan): (ids int32 [tokens * k], weights FP32 [tokens, k], plan). Up to 4096 pairs, per up to 8 (decode and
    verify). counter: a zeroed int32 tensor of this call site (the kernel leaves it at zero; calls that share it must
    not run at the same time). cache: the layer's ExpertCache, as kernels.moe_plan."""
    if not logits.is_cuda or logits.dtype != torch.float32:
        raise ValueError("logits must be a CUDA FP32 tensor")
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    t = logits.shape[0]
    e = logits.shape[1] if experts is None else experts
    if bias is not None:
        _expect(bias, "bias", torch.float32)
    pairs = t * k
    dev = logits.device
    ids = torch.empty(pairs, dtype=torch.int32, device=dev)
    weights = torch.empty(t, k, dtype=torch.float32, device=dev)
    max_slots = max(1, -(-pairs // per) + min(e1 - e0, pairs))
    order = torch.empty(max(pairs, 1), dtype=torch.int32, device=dev)
    slots = torch.empty(3, max_slots, dtype=torch.int32, device=dev)
    num = torch.empty(1, dtype=torch.int32, device=dev)
    check("moe_route_sigmoid_plan", lib().seventy_moe_route_sigmoid_plan(
        logits.data_ptr(), logits.stride(0), t, e, k, bias.data_ptr() if bias is not None else None,
        int(bias_on_logits), int(renorm), eps, scale, ids.data_ptr(), weights.data_ptr(), counter.data_ptr(), e0, e1,
        per, max_slots, order.data_ptr(), slots[0].data_ptr(), slots[1].data_ptr(), slots[2].data_ptr(),
        num.data_ptr(), cache.dev.data_ptr() if cache is not None else None, cache.pool if cache is not None else 0,
        _stream(logits)))
    return ids, weights, (order, slots[0], slots[1], slots[2], num, max_slots)


def moe_route_sigmoid_reference(logits: torch.Tensor, k: int, bias: torch.Tensor | None, scale: float,
                                renorm: bool = True, eps: float = 0.0,
                                bias_on_logits: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """moe_route_sigmoid in PyTorch (FP32): (ids int64 [tokens, k], weights FP32 [tokens, k])."""
    x = logits.float()
    s = torch.sigmoid(x)
    key = (x if bias_on_logits else s) + (bias.float() if bias is not None else 0.0)
    ids = torch.topk(key, k, dim=-1).indices
    w = s.gather(1, ids)
    if renorm:
        w = w / (w.sum(dim=-1, keepdim=True) + eps)
    return ids, w * scale


def relu2_clamp(x: torch.Tensor, clamp: float, out: torch.Tensor | None = None) -> torch.Tensor:
    """relu(clamp * tanh(x / clamp))^2 of FP16 x (clamp <= 0: relu(x)^2), FP32 math, one rounding to FP16."""
    if not (x.is_cuda and x.dtype == torch.float16 and x.is_contiguous() and x.numel() % 8 == 0):
        return relu2_clamp_reference(x, clamp).to(x.dtype)
    out = out if out is not None else torch.empty_like(x)
    check("relu2_clamp", lib().seventy_relu2_clamp(out.data_ptr(), x.data_ptr(), x.numel(), clamp, _stream(x)))
    return out


def scale_act_f16(y: torch.Tensor, col_scale: torch.Tensor | None, act: int = 0, clamp: float = 0.0) -> torch.Tensor:
    """FP16 [rows, n] of act(y * col_scale) for FP32 y [rows, n] (row stride a multiple of 4) and FP32 col_scale [n]
    (None: 1); act 1: relu2_clamp. FP32 math and one rounding, in one launch (csrc/scale_act.cu)."""
    if col_scale is not None:
        _expect(col_scale, "col_scale", torch.float32)
    if y.dtype != torch.float32 or y.dim() != 2 or y.stride(1) != 1:
        raise ValueError("scale_act_f16 takes FP32 y [rows, n] with unit column stride")
    rows, n = y.shape
    out = torch.empty(rows, n, dtype=torch.float16, device=y.device)
    if rows:
        check("scale_act_f16", lib().seventy_scale_act_f16(
            out.data_ptr(), y.data_ptr(), rows, n, y.stride(0), col_scale.data_ptr() if col_scale is not None else None,
            act, clamp, _stream(y)))
    return out


def relu2_clamp_reference(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """relu2_clamp in FP32."""
    v = x.float()
    if clamp > 0:
        v = clamp * torch.tanh(v / clamp)
    return torch.relu(v).square()


MOE_WK_STEPS = 16
"""Slots of up to 16 rows take the warp-split expert kernel from this many 64-k steps (8 warps share k), else the
kernel whose warps take whole tiles: at 8 steps (k = 512) and 12 (k = 768) the second is faster (Nano's up
projection 41 -> 32 us, Qwen4's down projection 13.7 -> 10.4 us at one token; same at k >= 1024)."""


def moe_mma_act(x: torch.Tensor, row_div: int, stack, plan: tuple, out: torch.Tensor, rows: int, clamp: float,
                warps: int = 4, pair_weight: torch.Tensor | None = None, compact: int = 0, ptrs=None,
                act: int = 1, wk_steps: int = MOE_WK_STEPS, addend: torch.Tensor | None = None) -> torch.Tensor:
    """kernels.moe_mma (the grouped NVFP4 expert product of the plan's slots) with relu2_clamp(., clamp) applied to
    each output before the pair weight and the rounding (act 1; act 0 is kernels.moe_mma); wk_steps: see
    MOE_WK_STEPS (kernels.moe_mma uses 8). The stack's scale_group (16, or 32 for repacked MXFP4) selects the scale
    layout. addend (act 1, FP16 out without pair weights): the LoRA terms of each output (FP32 [rows of out, n];
    LoraRuntime.expert_addend), added to the FP32 product before the activation in the same launch (act 3 of
    seventy_moe_mma_act); rows with no term keep the bits of the plain launch."""
    _expect(x, "x", torch.float16)
    if addend is not None:
        if act != 1 or pair_weight is not None or out.dtype != torch.float16:
            raise ValueError("moe_mma_act: an addend goes with act 1, FP16 out and no pair weights")
        if addend.dtype != torch.float32 or not addend.is_cuda or not addend.is_contiguous() or \
                tuple(addend.shape) != (out.shape[0], stack.gemm.n):
            raise ValueError(f"moe_mma_act: addend must be a contiguous FP32 CUDA tensor "
                             f"{[out.shape[0], stack.gemm.n]}")
        act, pair_weight = 3, addend
    x = x.contiguous()
    g = stack.gemm
    n_padded = g.alpha.numel() // stack.gemm_experts
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    ptrs = ptrs if ptrs is not None else stack.gemm_ptrs
    check("moe_mma_act", lib().seventy_moe_mma_act(
        out.data_ptr(), x.data_ptr(), row_div, g.wpk.data_ptr() if g.wpk.numel() else None,
        g.wsc.data_ptr() if g.wsc.numel() else None, g.alpha.data_ptr(),
        ptrs[0].data_ptr() if ptrs is not None else None, ptrs[1].data_ptr() if ptrs is not None else None,
        stack.gemm_strides[0], stack.gemm_strides[1], g.n, n_padded, g.k, order.data_ptr(), slot_expert.data_ptr(),
        slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots, rows, warps,
        pair_weight.data_ptr() if pair_weight is not None else None, compact, act, clamp, wk_steps,
        getattr(stack, "scale_group", 16), _stream(x)))
    return out


def moe_latent_norm(y: torch.Tensor | None, ids: torch.Tensor | None, k: int, e0: int, e1: int,
                    weight: torch.Tensor, eps: float, rows: torch.Tensor | None = None,
                    sums: torch.Tensor | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
    """The RMS-normed latent routed output FP16 [tokens, dim]: v = the FP32 sum, in pick order, of the rows of y
    (FP32 [pairs or plan rows, dim], already times the pair weights) of each token's picks of the local experts
    [e0, e1) (ids int32 [tokens * k]; y row rows[pair] when rows is given), or v = sums (FP32 [tokens, dim], the
    all-reduced moe_latent_sum) when y is None; out = v / sqrt(mean(v^2) + eps) * weight (FP32 [dim])."""
    _expect(weight, "weight", torch.float32)
    if y is not None:
        _expect(y, "y", torch.float32)
        _expect(ids, "ids", torch.int32)
        dim, t = y.shape[1], ids.numel() // k
    else:
        _expect(sums, "sums", torch.float32)
        t, dim = sums.shape
    out = out if out is not None else torch.empty(t, dim, dtype=torch.float16, device=weight.device)
    check("moe_latent_norm", lib().seventy_moe_latent_norm(
        out.data_ptr(), sums.data_ptr() if sums is not None else None, y.data_ptr() if y is not None else None,
        ids.data_ptr() if ids is not None else None, rows.data_ptr() if rows is not None else None, t, k, e0, e1,
        dim, weight.data_ptr(), eps, _stream(weight)))
    return out


def moe_latent_sum(y: torch.Tensor, ids: torch.Tensor, k: int, e0: int, e1: int, rows: torch.Tensor | None = None,
                   out: torch.Tensor | None = None) -> torch.Tensor:
    """The FP32 sums [tokens, dim] of moe_latent_norm before the norm: this rank's part, for an all-reduce over the
    expert-parallel ranks."""
    _expect(y, "y", torch.float32)
    _expect(ids, "ids", torch.int32)
    dim, t = y.shape[1], ids.numel() // k
    out = out if out is not None else torch.empty(t, dim, dtype=torch.float32, device=y.device)
    check("moe_latent_sum", lib().seventy_moe_latent_norm(
        None, out.data_ptr(), y.data_ptr(), ids.data_ptr(), rows.data_ptr() if rows is not None else None, t, k, e0,
        e1, dim, None, 0.0, _stream(y)))
    return out


def moe_latent_norm_reference(y: torch.Tensor, ids: torch.Tensor, k: int, e0: int, e1: int, weight: torch.Tensor,
                              eps: float, rows: torch.Tensor | None = None) -> torch.Tensor:
    """moe_latent_norm in FP32 (returns FP32)."""
    t = ids.numel() // k
    flat = ids.reshape(-1).long()
    v = torch.zeros(t, y.shape[1], dtype=torch.float32, device=y.device)
    for p in range(flat.numel()):
        if e0 <= int(flat[p]) < e1:
            v[p // k] += y[int(rows[p]) if rows is not None else p].float()
    return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * weight.float()


class Fp8BlockWeight:
    """A weight [n, k] of FP8 E4M3 values with one power-of-two scale per block of 32 input columns, packed for
    seventy_fp8_block_gemm (csrc/fp8_block.cu). W[i, j] = e4m3[i, j] * 2^e[i, j // 32].

    wpk: uint8 [n_padded / 32, k / 64, 32 lanes, 64 bytes] (the layout of kernels.DenseWeightFP8). wex: uint8
    [n_padded / 32, k / 64, 32 lanes, 2] with the byte e - e_max(row) + 7 + 15 of each block. col_scale: FP32
    [n_padded], 2^(e_max(row) - 7 + 8). Blocks whose values are all zero do not count for e_max. The kernel product
    is exact when the nonzero blocks of each row span at most 14 exponents; the constructors refuse other weights.
    counters: the zeroed per-tile counters of this weight's split-k launches (one launch at a time per weight)."""

    fmt = 0

    def __init__(self, wpk: torch.Tensor, wex: torch.Tensor, col_scale: torch.Tensor, n: int, k: int, fmt: int = 0):
        self.wpk, self.wex, self.col_scale, self.n, self.k, self.fmt = wpk, wex, col_scale, n, k, fmt
        self.n_padded = col_scale.numel()
        self.counters = torch.zeros(self.n_padded // 32, dtype=torch.int32, device=wpk.device)

    @classmethod
    def from_fp8(cls, values: torch.Tensor, exponents: torch.Tensor) -> "Fp8BlockWeight":
        """Pack E4M3 values (uint8 or float8_e4m3fn [n, k], k a multiple of 64) with block exponents (int [n, k / 32],
        the unbiased e of 2^e) on their device. Raises ValueError when a row's nonzero blocks span more than 14."""
        q = values.view(torch.uint8)
        n, k = q.shape
        if k % 64 or tuple(exponents.shape) != (n, k // FP8_BLOCK):
            raise ValueError(f"FP8 block weight [{n}, {k}] with exponents {tuple(exponents.shape)}")
        dev = q.device
        e = exponents.to(device=dev, dtype=torch.int32)
        nonzero = ((q & 0x7F) != 0).view(n, -1, FP8_BLOCK).any(-1)
        floor = torch.full_like(e, -(1 << 20))
        top = torch.where(nonzero, e, floor).amax(-1)
        top = torch.where(nonzero.any(-1), top, torch.zeros_like(top))
        d = e - (top - FP8_BLOCK_TOP)[:, None]
        if bool((nonzero & (d < -FP8_BLOCK_TOP)).any()):
            raise ValueError("FP8 block exponents of a row span more than 14: the block GEMM would round")
        code = torch.where(nonzero, d + FP8_BLOCK_BIAS, torch.full_like(d, FP8_BLOCK_BIAS)).to(torch.uint8)
        n_padded = -(-n // 32) * 32
        qp = torch.zeros(n_padded, k, dtype=torch.uint8, device=dev)
        qp[:n] = q
        cp = torch.full((n_padded, k // FP8_BLOCK), FP8_BLOCK_BIAS, dtype=torch.uint8, device=dev)
        cp[:n] = code
        scale = torch.zeros(n_padded, dtype=torch.float32, device=dev)
        scale[:n] = torch.exp2((top - FP8_BLOCK_TOP + 8).double()).float()
        lanes = torch.tensor(_LANES, device=dev)
        wpk = qp.view(n_padded // 32, 32, k // 64, 64)[:, lanes].permute(0, 2, 1, 3).contiguous()
        wex = cp.view(n_padded // 32, 32, k // 64, 2)[:, lanes].permute(0, 2, 1, 3).contiguous()
        return cls(wpk, wex, scale, n, k)

    @classmethod
    def from_scaled(cls, weight: torch.Tensor, scale: torch.Tensor, device=None,
                    chunk: int = 4096) -> "Fp8BlockWeight":
        """Quantize a weight [n, k] (BF16, FP16 or FP32) with its power-of-two block scales (FP32 [n, k / 32], or
        UE8M0 bytes uint8) as Mistral's vLLM does at load (MXFP8): e4m3(clamp(weight / scale, -448, 448)), round to
        nearest even. Runs on device (default the weight's), chunk rows at a time."""
        dev = torch.device(device) if device is not None else weight.device
        n, k = weight.shape
        if scale.dtype == torch.uint8:
            e = scale.to(torch.int32) - 127
        else:
            bits = scale.float().contiguous().view(torch.int32)
            if bool(((bits & 0x807FFFFF) != 0).any()):
                raise ValueError("FP8 block scales must be positive powers of two")
            e = ((bits >> 23) & 0xFF) - 127
        values = torch.empty(n, k, dtype=torch.uint8, device=dev)
        for r in range(0, n, chunk):
            w = weight[r : r + chunk].to(dev).float()
            s = torch.exp2(e[r : r + chunk].to(dev).float())
            scaled = (w.view(w.shape[0], -1, FP8_BLOCK) / s[..., None]).view_as(w)
            values[r : r + chunk] = scaled.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
        return cls.from_fp8(values, e.to(dev))

    @classmethod
    def from_q8(cls, weight: torch.Tensor, chunk: int = 4096) -> "Fp8BlockWeight":
        """An int8 weight with an FP16 scale per block of 32 (fmt 1) from a dense weight [n, k] (k a multiple of 64)
        on its device, with the blocks of Q8_0 as layers.Linear._q8 makes them (the option --dense-q8: lossy):
        d = max |w| / 127, q = round(w / d), then from_q8_blocks."""
        n, k = weight.shape
        if k % 64:
            raise ValueError(f"Q8 block weight [{n}, {k}]: k must be a multiple of 64")
        q = torch.empty(n, k, dtype=torch.int8, device=weight.device)
        d16 = torch.empty(n, k // FP8_BLOCK, dtype=torch.float16, device=weight.device)
        for r in range(0, n, chunk):
            blocks = weight[r : r + chunk].float().view(-1, k // FP8_BLOCK, FP8_BLOCK)
            d = blocks.abs().amax(-1, keepdim=True) / 127.0
            q[r : r + chunk] = torch.where(d > 0, blocks / d, torch.zeros_like(blocks)).round().clamp(-127, 127).to(
                torch.int8).view(-1, k)
            d16[r : r + chunk] = d.squeeze(-1).half()
        return cls.from_q8_blocks(q, d16, chunk)

    @classmethod
    def from_q8_blocks(cls, q: torch.Tensor, d: torch.Tensor, chunk: int = 4096) -> "Fp8BlockWeight":
        """The fmt 1 weight of Q8_0 blocks: int8 values q [n, k] (k a multiple of 64) and FP16 block scales d
        [n, k / 32], W = q * d, on their device (GGUF Q8_0 weights without a loss). The block scale is kept relative
        to col_scale, the power of two at or above the row's largest |d| (exact unless 2^10 below it)."""
        n, k = q.shape
        if k % 64 or tuple(d.shape) != (n, k // FP8_BLOCK):
            raise ValueError(f"Q8 blocks [{n}, {k}] with scales {tuple(d.shape)}: k must be a multiple of 64")
        dev = q.device
        n_padded = -(-n // 32) * 32
        qp = torch.zeros(n_padded, k, dtype=torch.uint8, device=dev)
        rel = torch.zeros(n_padded, k // FP8_BLOCK, dtype=torch.float16, device=dev)
        scale = torch.zeros(n_padded, dtype=torch.float32, device=dev)
        for r in range(0, n, chunk):
            d16 = d[r : r + chunk].float()
            top = d16.abs().amax(-1)
            col = torch.where(top > 0, torch.exp2(torch.ceil(torch.log2(top.clamp(min=2.0**-126)))),
                              torch.ones_like(top))
            rows = slice(r, r + d16.shape[0])
            qp[rows] = q[rows].view(torch.uint8)
            rel[rows] = (d16 / col[:, None]).half()
            scale[rows] = col
        lanes = torch.tensor(_LANES, device=dev)
        wpk = qp.view(n_padded // 32, 32, k // 64, 64)[:, lanes].permute(0, 2, 1, 3).contiguous()
        wex = rel.view(torch.uint8).view(n_padded // 32, 32, k // 64, 4)[:, lanes].permute(0, 2, 1, 3).contiguous()
        return cls(wpk, wex, scale, n, k, fmt=1)

    def dequantize(self) -> torch.Tensor:
        """The weight FP32 [n, k] as the kernels compute it (exact for fmt 0; fmt 1: the FP16 product of the int8
        value and its block scale, times col_scale)."""
        inv = torch.empty(32, dtype=torch.long)
        inv[torch.tensor(_LANES)] = torch.arange(32)
        inv = inv.to(self.wpk.device)
        q = self.wpk.permute(0, 2, 1, 3)[:, inv].reshape(self.n_padded, self.k)
        if self.fmt == 1:
            c = self.wex.permute(0, 2, 1, 3)[:, inv].reshape(self.n_padded, -1).view(torch.float16)
            v = (q.view(torch.int8).float().view(self.n_padded, -1, FP8_BLOCK) * c.float()[..., None]).half().float()
            return (v.view(self.n_padded, self.k) * self.col_scale[:, None])[: self.n]
        c = self.wex.permute(0, 2, 1, 3)[:, inv].reshape(self.n_padded, self.k // FP8_BLOCK)
        v = q.view(torch.float8_e4m3fn).float().view(self.n_padded, -1, FP8_BLOCK)
        v = v * torch.exp2(c.float() - FP8_BLOCK_BIAS)[..., None]
        v = v.view(self.n_padded, self.k) * (self.col_scale / 256.0)[:, None]
        return v[: self.n]

    def scaled_fp16(self) -> torch.Tensor:
        """FP16 [n, k] of e4m3 * 2^-8 * 2^(block byte - 15), or for fmt 1 int8 * block scale
        (seventy_fp8_block_dequantize): times col_scale per row it is the weight."""
        out = torch.empty(self.n, self.k, dtype=torch.float16, device=self.wpk.device)
        check("fp8_block_dequantize", lib().seventy_fp8_block_dequantize(
            out.data_ptr(), self.wpk.data_ptr(), self.wex.data_ptr(), self.n, self.n_padded, self.k, self.fmt,
            _stream(self.wpk)))
        return out


def fp8_block_config(m: int, tiles: int, ksteps: int) -> tuple[int, int, int]:
    """(warps per block, k splits, staged) of seventy_fp8_block_gemm for m rows, tiles 32-column tiles and ksteps
    64-k steps, from a sweep on Nano's shapes (3072 or 12288 by 3072 to 12288): up to 32 rows the warp-split kernel
    (8, 4 or 2 warps by width; k split once per 64 steps from 9 rows), more rows the staged kernel (blocks of 4
    warps share the activations) with k split for about 160 blocks, at most 6 ways. The warps and k splits set the
    order of a row's sums: in the row-invariant mode (kernels.ROW_INVARIANT) every step of up to 64 rows takes the
    configuration of 1 to 8 rows."""
    from . import kernels

    if m <= 32 or (kernels.ROW_INVARIANT and m <= 64):
        if m <= 8 or kernels.ROW_INVARIANT:
            return (8 if tiles <= 100 else 4 if tiles <= 200 else 2), 1, 0
        return (4 if tiles <= 200 else 2), max(1, ksteps // 64), 0
    groups = -(-tiles // 4)
    return 4, max(1, min(6, round(160 / groups), ksteps // 4)), 1


def fp8_block_gemm(x: torch.Tensor, w: Fp8BlockWeight, out_fp32: bool = False, act: int = 0, clamp: float = 0.0,
                   row_scale: torch.Tensor | None = None, out: torch.Tensor | None = None,
                   config: tuple[int, int, int] | None = None, addend: torch.Tensor | None = None) -> torch.Tensor:
    """x [m <= 64, k] FP16 times w^T on the tensor cores: FP32 or FP16 [m, n], optionally times row_scale (FP32
    [m]), then relu2_clamp(., clamp) for act 1. config: (warps, splits, staged), default fp8_block_config. addend:
    FP16 [m, n] (FP16 output only), added to the FP16 result as the FP16 sum of two tensors, in the same launch
    (seventy_fp8_block_gemm_add) on the warp-split kernel (staged 0), else by a second launch."""
    _expect(x, "x", torch.float16)
    m, k = x.shape
    if k != w.k or not 0 < m <= FP8_BLOCK_GEMM_ROWS:
        raise ValueError(f"fp8_block_gemm: x [{m}, {k}] for a weight with k = {w.k} (1 to 64 rows)")
    if addend is not None:
        _expect(addend, "addend", torch.float16)
        if out_fp32 or tuple(addend.shape) != (m, w.n) or not addend.is_contiguous():
            raise ValueError("fp8_block_gemm: addend must be a contiguous FP16 [m, n] with an FP16 output")
    tiles = w.n_padded // 32
    warps, splits, staged = config or fp8_block_config(m, tiles, k // 64)
    if addend is not None and staged:
        return fp8_block_gemm(x, w, act=act, clamp=clamp, row_scale=row_scale, config=config) + addend
    out = out if out is not None else torch.empty(m, w.n, dtype=torch.float32 if out_fp32 else torch.float16,
                                                  device=x.device)
    need = lib().seventy_fp8_block_gemm_workspace(m, w.n_padded, splits)
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=x.device) if need else None
    tail = (x.data_ptr(), w.wpk.data_ptr(), w.wex.data_ptr(), w.col_scale.data_ptr(), m, w.n, w.n_padded, k, splits,
            warps, staged, ws.data_ptr() if ws is not None else None, need, w.counters.data_ptr(),
            row_scale.data_ptr() if row_scale is not None else None, act, clamp, w.fmt, _stream(x))
    if addend is not None:
        check("fp8_block_gemm_add", lib().seventy_fp8_block_gemm_add(out.data_ptr(), addend.data_ptr(), *tail))
    else:
        check("fp8_block_gemm", lib().seventy_fp8_block_gemm(out.data_ptr(), int(out_fp32), *tail))
    return out


def fp8_block_group_warps(m: int, weights: list) -> int | None:
    """The warps per block for fp8_block_gemm_group of these Fp8BlockWeights at m rows, or None when they cannot share
    a launch: more than 32 rows, different block formats, or fp8_block_config choosing different warps or the staged
    kernel for one of them."""
    if not 0 < m <= 32 or not weights or len({w.fmt for w in weights}) != 1:
        return None
    configs = {fp8_block_config(m, w.n_padded // 32, w.k // 64) for w in weights}
    warps = {c[0] for c in configs}
    if len(warps) != 1 or any(c[2] for c in configs):
        return None
    return warps.pop()


def fp8_block_gemm_group(parts: list[tuple]) -> list[torch.Tensor]:
    """Up to four fp8_block_gemm products in one launch (seventy_fp8_block_gemm_group). parts: (x FP16 [m, k],
    Fp8BlockWeight, out_fp32, act, clamp) with the same m and weights that fp8_block_group_warps accepts. Returns
    the outputs, each with the same bits as fp8_block_gemm(x, w, out_fp32, act, clamp)."""
    m = parts[0][0].shape[0]
    warps = fp8_block_group_warps(m, [p[1] for p in parts]) if 0 < len(parts) <= 4 else None
    if warps is None:
        raise ValueError("fp8_block_gemm_group: 1 to 4 products that share the warp-split kernel's warps")
    device = parts[0][0].device
    plans = []
    for x, w, _, _, _ in parts:
        _expect(x, "x", torch.float16)
        if tuple(x.shape) != (m, w.k) or not x.is_contiguous():
            raise ValueError("fp8_block_gemm_group: each x must be a contiguous FP16 [m, k]")
        splits = fp8_block_config(m, w.n_padded // 32, w.k // 64)[1]
        need = lib().seventy_fp8_block_gemm_workspace(m, w.n_padded, splits)
        plans.append((splits, -(-need // 16) * 4))
    total = sum(words for _, words in plans)
    ws = torch.empty(total + 1, dtype=torch.float32, device=device) if total else None
    values, acts, clamps, outs, offset = [], [], [], [], 0
    for (x, w, out_fp32, act, clamp), (splits, words) in zip(parts, plans):
        out = torch.empty(m, w.n, dtype=torch.float32 if out_fp32 else torch.float16, device=device)
        outs.append(out)
        part_ws = ws[offset:].data_ptr() if words else 0
        offset += words
        values += [out.data_ptr(), x.data_ptr(), w.wpk.data_ptr(), w.wex.data_ptr(), w.col_scale.data_ptr(), 0,
                   part_ws, w.counters.data_ptr(), 1 if out_fp32 else 0, w.n, w.n_padded, w.k, splits]
        acts.append(int(act))
        clamps.append(float(clamp))
    table = (ctypes.c_int64 * len(values))(*values)
    act_table = (ctypes.c_int32 * len(acts))(*acts)
    clamp_table = (ctypes.c_float * len(clamps))(*clamps)
    check("fp8_block_gemm_group", lib().seventy_fp8_block_gemm_group(
        len(parts), ctypes.addressof(table), ctypes.addressof(act_table), ctypes.addressof(clamp_table), m, warps,
        parts[0][1].fmt, _stream(parts[0][0])))
    return outs


def fp8_block_linear(x: torch.Tensor, w: Fp8BlockWeight, out_fp32: bool = False, act: int = 0,
                     clamp: float = 0.0) -> torch.Tensor:
    """x [m, k] FP16 times w^T for any m: fp8_block_gemm up to 64 rows; more rows (prefill) through cuBLAS on the
    exact FP16 values of scaled_fp16 with FP32 sums, then col_scale and the activation in FP32 (in one pass to the
    FP16 output on the GPU, scale_act_f16)."""
    x = x.contiguous()
    if x.shape[0] <= FP8_BLOCK_GEMM_ROWS:
        return fp8_block_gemm(x, w, out_fp32=out_fp32, act=act, clamp=clamp) if x.shape[0] else x.new_zeros(
            0, w.n, dtype=torch.float32 if out_fp32 else torch.float16)
    y = torch.mm(x, w.scaled_fp16().T, out_dtype=torch.float32)
    if not out_fp32 and y.is_cuda and w.n % 4 == 0:
        return scale_act_f16(y, w.col_scale[: w.n], act, clamp)
    y = y * w.col_scale[: w.n]
    if act == 1:
        y = relu2_clamp_reference(y, clamp)
    return y if out_fp32 else y.to(torch.float16)
