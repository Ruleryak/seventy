"""Thin wrappers that run our CUDA kernels on PyTorch tensors. Inputs must be CUDA tensors on the current device."""

from __future__ import annotations

import contextlib
import ctypes
import math
import os

import numpy as np
import torch

from .. import fallbacks
from ..nvfp4 import GemmWeight, Nvfp4Weight
from ._lib import check, lib


def _stream(t: torch.Tensor) -> int:
    return torch.cuda.current_stream(t.device).cuda_stream


def _expect(t: torch.Tensor, name: str, dtype: torch.dtype) -> None:
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if t.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}, not {t.dtype}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _expect(x, "x", torch.float16)
    _expect(weight, "weight", torch.float32)
    dim = x.shape[-1]
    if weight.numel() != dim:
        raise ValueError(f"weight has {weight.numel()} values for rows of {dim}")
    out = torch.empty_like(x) if out is None else out
    _expect(out, "out", torch.float16)
    if residual is not None:
        _expect(residual, "residual", torch.float16)
        residual_out = torch.empty_like(residual) if residual_out is None else residual_out
        _expect(residual_out, "residual_out", torch.float16)
    rows = x.numel() // dim if dim else 0
    code = lib().seventy_rms_norm(
        out.data_ptr(),
        residual_out.data_ptr() if residual is not None else None,
        x.data_ptr(),
        residual.data_ptr() if residual is not None else None,
        weight.data_ptr(),
        rows,
        dim,
        eps,
        _stream(x),
    )
    check("rms_norm", code)
    return out, (residual_out if residual is not None else None)


def nvfp4_dequantize(w: Nvfp4Weight, out: torch.Tensor | None = None) -> torch.Tensor:
    _expect(w.packed, "packed", torch.uint8)
    _expect(w.scales, "scales", torch.uint8)
    n, k = w.shape
    out = torch.empty((n, k), dtype=torch.float16, device=w.packed.device) if out is None else out
    _expect(out, "out", torch.float16)
    code = lib().seventy_nvfp4_dequantize(
        out.data_ptr(), w.packed.data_ptr(), w.scales.data_ptr(), w.global_scale, n, k, _stream(out)
    )
    check("nvfp4_dequantize", code)
    return out


_SMS: dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SMS:
        _SMS[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _SMS[index]


def nvfp4_gemm_config(w: GemmWeight, m: int, device: torch.device) -> tuple[int, int]:
    """(k splits, warps per block) for a weight and batch size (bench/bench_gemm.py --sweep compares the choices):
    about 1100 warps in flight up to 16 rows, about 900 above, and at least 4 (up to 16 rows) or 8 k steps per split."""
    tiles = w.n_padded // 32
    ksteps = w.k // 64
    small = m <= 16
    warps = 8 if small else 4
    splits = round((1088 if small else 900) / tiles)
    return max(1, min(splits, max(1, ksteps // (4 if small else 8)))), warps


NVFP4_ROWS_SHARE = 2
"""Column tiles per block of the row-invariant NVFP4 GEMM (nvfp4_gemm_rows) where nvfp4_rows_share takes more than one
(1, 2 or 4; the same bits for each)."""


def nvfp4_rows_share(m: int, tiles: int) -> int:
    """Column tiles per block of nvfp4_gemm_rows for m rows and a weight of tiles 32-column tiles: NVFP4_ROWS_SHARE for
    17 to 32 rows, and above 32 rows for weights of at least 200 tiles, else 1. One V100, every share against the
    others at 9 to 64 rows on Qwen3.8-27B (4, 2 and 1 GPUs) and Qwen4-35B-A3B shapes: 1 is 0 to 10 % faster up to 16
    rows, 2 is 0 to 19 % faster at 24 and 32 rows, above 32 rows the shares are within 0.4 %."""
    return NVFP4_ROWS_SHARE if 16 < m <= 32 or (m > 32 and tiles >= 200) else 1


NVFP4_ROWS_SPLIT = 40
"""Above this many rows (where the launch of nvfp4_gemm_rows takes 6 or more row tiles) nvfp4_gemm_rows runs as two
launches at once on side streams (side_streams): halves up to 48 rows, else 32 rows and the rest. Each row keeps its
bits. One V100, Qwen3.8-27B shapes (4, 2 and 1 GPUs) and Qwen4-35B-A3B shapes, 41 to 64 rows: 0.82 to 0.998 of the
time of one launch."""
_SIDES: dict = {}


def side_streams(device: torch.device, count: int) -> list:
    """count side streams of the kernels of this module on device (made on first use)."""
    key = torch.device(device).index if torch.device(device).index is not None else torch.cuda.current_device()
    have = _SIDES.setdefault(key, [])
    while len(have) < count:
        have.append(torch.cuda.Stream(device=device))
    return have[:count]


def nvfp4_gemm_rows(x: torch.Tensor, w: GemmWeight, out: torch.Tensor | None = None, share: int | None = None
                    ) -> torch.Tensor:
    """nvfp4_gemm in the row-invariant mode (seventy_nvfp4_gemm_rows): FP16 x [m <= 64, k] times the weight, each row
    with the bits it gets alone. share: column tiles per block (default nvfp4_rows_share; with the default, more than
    NVFP4_ROWS_SPLIT rows run as two launches at once). out: a contiguous FP16 [m, n] tensor to write into."""
    _expect(x, "x", torch.float16)
    m, k = x.shape
    out = torch.empty(m, w.n, dtype=torch.float16, device=x.device) if out is None else out
    if share is None and m > NVFP4_ROWS_SPLIT and x.is_cuda:
        first = -(-m // 2) if m <= 48 else 32
        cur = torch.cuda.current_stream(x.device)
        sides = side_streams(x.device, 2)
        x = x.contiguous()
        for side, (a, b) in zip(sides, ((0, first), (first, m))):
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                nvfp4_gemm_rows(x[a:b], w, out=out[a:b], share=nvfp4_rows_share(b - a, w.n_padded // 32))
        for side in sides:
            cur.wait_stream(side)
        return out
    if share is None:
        share = nvfp4_rows_share(m, w.n_padded // 32)
    check("nvfp4_gemm_rows", lib().seventy_nvfp4_gemm_rows(
        out.data_ptr(), x.data_ptr(), w.wpk.data_ptr(), w.wsc.data_ptr(), w.alpha.data_ptr(), m, w.n, w.n_padded, k,
        share, _stream(x)))
    return out


def nvfp4_lora_fits(w: GemmWeight, m: int) -> bool:
    """Whether a product of m rows with the weight w can run the LoRA shrink in its own launch (nvfp4_gemm_lora): up
    to 64 rows and k of at least 512 (the kernels of nvfp4_gemm for those rows), in the row-invariant mode without
    PROMPT_DEFAULT any k (nvfp4_gemm_rows)."""
    return 0 < m <= 64 and (w.k // 64 >= 8 or (ROW_INVARIANT and not PROMPT_DEFAULT))


def nvfp4_gemm_lora(x: torch.Tensor, w: GemmWeight, lora: "LoraGemm", out: torch.Tensor | None = None
                    ) -> torch.Tensor:
    """x W^T with the shrink of lora (lora_gemm) in front blocks of the same launch (seventy_nvfp4_gemm_lora): FP16 x
    [m, k] (nvfp4_lora_fits); the product has the kernels and bits of nvfp4_gemm (nvfp4_gemm_rows in the row-invariant
    mode) for those rows, and u those of lora_shrink. lora_expand adds the terms after it."""
    _expect(x, "x", torch.float16)
    m, k = x.shape
    if k != w.k:
        raise ValueError(f"x has k = {k}, the weight has k = {w.k}")
    if not nvfp4_lora_fits(w, m):
        raise ValueError(f"nvfp4_gemm_lora: {m} rows and k = {k} take the GEMM and the LoRA kernels apart")
    share = nvfp4_rows_share(m, w.n_padded // 32) if ROW_INVARIANT else 0
    out = torch.empty(m, w.n, dtype=torch.float16, device=x.device) if out is None else out
    check("nvfp4_gemm_lora", lib().seventy_nvfp4_gemm_lora(
        out.data_ptr(), x.data_ptr(), w.wpk.data_ptr(), w.wsc.data_ptr(), w.alpha.data_ptr(), m, w.n, w.n_padded, k,
        share, ctypes.byref(lora), _stream(x)))
    return out


def nvfp4_gemm(x: torch.Tensor, w: GemmWeight, splits: int | None = None, warps: int | None = None,
               out: torch.Tensor | None = None, workspace: torch.Tensor | None = None) -> torch.Tensor:
    """FP16 x [m, k] times the NVFP4 weight w: FP16 [m, n]. splits, warps: the launch (default nvfp4_gemm_config). In
    the row-invariant mode (ROW_INVARIANT) a row of up to 64 gets one set of bits in a step of any rows:
    nvfp4_gemm_rows (for k of at least 512 the 8 k ranges of the default kernel of 1 to 8 rows, so the bits of a
    1-row product); with PROMPT_DEFAULT (--exact-drafts) k below 512 runs in launches of up to 8 rows, whose
    configuration is that of 1 row (nvfp4_gemm_rows is 1.1 to 5.3 times faster there, with other bits)."""
    _expect(x, "x", torch.float16)
    m, k = x.shape
    if k != w.k:
        raise ValueError(f"x has k = {k}, the weight has k = {w.k}")
    if ROW_INVARIANT and 0 < m <= 64 and splits is None and warps is None:
        if w.k // 64 >= 8 or not PROMPT_DEFAULT:
            return nvfp4_gemm_rows(x, w, out)
        if m > 8:
            out = torch.empty(m, w.n, dtype=torch.float16, device=x.device) if out is None else out
            for r in range(0, m, 8):
                nvfp4_gemm(x[r : r + 8], w, out=out[r : r + 8], workspace=workspace)
            return out
    auto_splits, auto_warps = nvfp4_gemm_config(w, m, x.device)
    splits = auto_splits if splits is None else splits
    warps = auto_warps if warps is None else warps
    need = lib().seventy_nvfp4_gemm_workspace(m, w.n_padded, splits)
    if need and (workspace is None or workspace.numel() * workspace.element_size() < need):
        workspace = torch.empty(need // 4 + 1, dtype=torch.float32, device=x.device)
    out = torch.empty(m, w.n, dtype=torch.float16, device=x.device) if out is None else out
    code = lib().seventy_nvfp4_gemm(
        out.data_ptr(), x.data_ptr(), w.wpk.data_ptr(), w.wsc.data_ptr(), w.alpha.data_ptr(), m, w.n, w.n_padded,
        k, splits, warps, workspace.data_ptr() if need else None,
        workspace.numel() * workspace.element_size() if need else 0, _stream(x),
    )
    check("nvfp4_gemm", code)
    return out


def nvfp4_gemm_dequantize(w: GemmWeight, out: torch.Tensor | None = None) -> torch.Tensor:
    """The dense FP16 weight [n, k] of a repacked weight."""
    out = torch.empty(w.n, w.k, dtype=torch.float16, device=w.wpk.device) if out is None else out
    _expect(out, "out", torch.float16)
    code = lib().seventy_nvfp4_gemm_dequantize(out.data_ptr(), w.wpk.data_ptr(), w.wsc.data_ptr(), w.alpha.data_ptr(),
                                               w.n, w.n_padded, w.k, _stream(out))
    check("nvfp4_gemm_dequantize", code)
    return out


def gdn_conv(y: torch.Tensor, channels: int, conv_w: torch.Tensor, conv_state: torch.Tensor,
             query_start_t: torch.Tensor, context_lens_t: torch.Tensor, state_slots_t: torch.Tensor) -> torch.Tensor:
    """silu(causal depthwise convolution) of the first `channels` columns of y FP16 [T, ld], FP16 [T, channels],
    continuing each sequence from its history in conv_state (updated in place)."""
    _expect(y, "y", torch.float16)
    t = y.shape[0]
    out = torch.empty(t, channels, dtype=torch.float16, device=y.device)
    code = lib().seventy_gdn_conv(out.data_ptr(), conv_state.data_ptr(), y.data_ptr(), y.stride(0), conv_w.data_ptr(),
                                  query_start_t.data_ptr(), context_lens_t.data_ptr(), state_slots_t.data_ptr(),
                                  context_lens_t.numel(), t, channels, conv_w.shape[1], _stream(y))
    check("gdn_conv", code)
    return out


def gdn_gates(y: torch.Tensor, a_off: int, b_off: int, hv: int, a_log: torch.Tensor,
              dt_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """g = -exp(a_log) * softplus(a + dt_bias) and beta = sigmoid(b), FP32 [T, hv], from columns of y FP16."""
    _expect(y, "y", torch.float16)
    t = y.shape[0]
    g = torch.empty(t, hv, dtype=torch.float32, device=y.device)
    beta = torch.empty_like(g)
    code = lib().seventy_gdn_gates(g.data_ptr(), beta.data_ptr(), y.data_ptr(), y.stride(0), a_off, b_off,
                                   a_log.data_ptr(), dt_bias.data_ptr(), t, hv, _stream(y))
    check("gdn_gates", code)
    return g, beta


def gated_rms_norm(x: torch.Tensor, y: torch.Tensor, z_off: int, weight: torch.Tensor, eps: float,
                   sigmoid_gate: bool = False) -> torch.Tensor:
    """rms_norm(x) * weight * silu(z) (sigmoid(z) with sigmoid_gate) for x FP16 [T, hv, 128], z = columns
    z_off + h * 128 of y FP16 [T, ld]."""
    _expect(x, "x", torch.float16)
    t, hv, dv = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    code = lib().seventy_gated_rms_norm(out.data_ptr(), x.data_ptr(), y.data_ptr(), y.stride(0), z_off,
                                        weight.data_ptr(), t, hv, dv, eps, int(sigmoid_gate), _stream(x))
    check("gated_rms_norm", code)
    return out


def gdn_recurrent(
    y: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start: torch.Tensor,
    context_lens: torch.Tensor,
    state_slots: torch.Tensor,
    hk: int,
    hv: int,
    eps: float,
    out: torch.Tensor | None = None,
    commit: bool = True,
    commit_lens: torch.Tensor | None = None,
    sigmoid_gate: bool = False,
    tiled: int = 0,
    split: int = 0,
) -> torch.Tensor | None:
    """Fused Gated DeltaNet decode/verify step; see seventy_gdn_recurrent in csrc/seventy.h. With commit_lens, the
    commit pass of speculative decoding: no outputs, the state takes the first commit_lens[b] rows. tiled > 0: value
    head h goes out at (h % tiled) * (hv / tiled) + h / tiled (a GGUF output projection kept in its blocks). split:
    value columns of a head in 1, 2 or 4 blocks (the same bits; 0: the kernel library chooses)."""
    _expect(y, "y", torch.float16)
    _expect(conv_state, "conv_state", torch.float16)
    _expect(state, "state", torch.float32)
    for name, t in (("conv_weight", conv_weight), ("a_log", a_log), ("dt_bias", dt_bias), ("norm_weight", norm_weight)):
        _expect(t, name, torch.float32)
    for name, t in (("query_start", query_start), ("context_lens", context_lens), ("state_slots", state_slots)):
        _expect(t, name, torch.int32)
    dk, dv = state.shape[2], state.shape[3]
    if commit_lens is None:
        out = torch.empty(y.shape[0], hv * dv, dtype=torch.float16, device=y.device) if out is None else out
    else:
        _expect(commit_lens, "commit_lens", torch.int32)
    code = lib().seventy_gdn_recurrent(
        out.data_ptr() if out is not None else None, conv_state.data_ptr(), state.data_ptr(), y.data_ptr(),
        y.shape[1], conv_weight.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), norm_weight.data_ptr(),
        query_start.data_ptr(), context_lens.data_ptr(), state_slots.data_ptr(),
        commit_lens.data_ptr() if commit_lens is not None else None, 1 if (commit or commit_lens is not None) else 0,
        context_lens.numel(), hk, hv, dk, dv, conv_weight.shape[1], eps, int(sigmoid_gate), tiled, y.shape[0],
        split, _stream(y),
    )
    check("gdn_recurrent", code)
    return out


def gdn_commit_layers(
    y_all: torch.Tensor,
    conv_all: torch.Tensor,
    state_all: torch.Tensor,
    conv_weight_all: torch.Tensor,
    a_log_all: torch.Tensor,
    dt_bias_all: torch.Tensor,
    norm_all: torch.Tensor,
    query_start: torch.Tensor,
    context_lens: torch.Tensor,
    state_slots: torch.Tensor,
    commit_lens: torch.Tensor,
    hk: int,
    hv: int,
    eps: float,
    split: int = 0,
) -> None:
    """The commit pass of gdn_recurrent for the first y_all.shape[0] Gated DeltaNet layers in one launch; see
    seventy_gdn_commit_layers in csrc/seventy.h. y_all: [layers, T, ld]; conv_all, state_all: the caches of all
    layers; the parameters stacked per layer: conv weights [layers, conv_dim, taps], a_log and dt_bias
    [layers, hv], norm [layers, dv]. split as in gdn_recurrent."""
    _expect(y_all, "y_all", torch.float16)
    _expect(conv_all, "conv_all", torch.float16)
    _expect(state_all, "state_all", torch.float32)
    for name, x in (("conv_weight_all", conv_weight_all), ("a_log_all", a_log_all), ("dt_bias_all", dt_bias_all),
                    ("norm_all", norm_all)):
        _expect(x, name, torch.float32)
    for name, x in (("query_start", query_start), ("context_lens", context_lens), ("state_slots", state_slots),
                    ("commit_lens", commit_lens)):
        _expect(x, name, torch.int32)
    layers, tokens, ld = y_all.shape
    dk, dv = state_all.shape[3], state_all.shape[4]
    if (conv_all.shape[0] < layers or state_all.shape[0] < layers or conv_weight_all.shape[0] < layers
            or a_log_all.shape != (layers, hv) or dt_bias_all.shape != (layers, hv) or norm_all.shape != (layers, dv)):
        raise ValueError("gdn_commit_layers: per-layer arrays do not match the layer count")
    code = lib().seventy_gdn_commit_layers(
        conv_all.data_ptr(), state_all.data_ptr(), y_all.data_ptr(), ld, tokens * ld, conv_all.stride(0),
        state_all.stride(0), conv_weight_all.data_ptr(), a_log_all.data_ptr(), dt_bias_all.data_ptr(),
        norm_all.data_ptr(), query_start.data_ptr(), context_lens.data_ptr(), state_slots.data_ptr(),
        commit_lens.data_ptr(), context_lens.numel(), layers, hk, hv, dk, dv, conv_weight_all.shape[2], eps, split,
        _stream(y_all),
    )
    check("gdn_commit_layers", code)


KV_GROUP = 32
"""Values per scale of the grouped INT8 KV cache (KV format int8g32; kKvGroup of csrc/common.cuh)."""


def grouped_kv(k_cache: torch.Tensor, k_scale: torch.Tensor | None, v_scale: torch.Tensor | None) -> bool:
    """Whether the caches are INT8 with one BF16 scale per KV_GROUP values of each head (scales [..., hkv, D /
    KV_GROUP]); raises for scales of no known layout."""
    if k_cache.dtype != torch.int8 or k_scale is None or k_scale.dtype != torch.bfloat16:
        return False
    want = tuple(k_cache.shape[:-1]) + (k_cache.shape[-1] // KV_GROUP,)
    for name, sc in (("k_scale", k_scale), ("v_scale", v_scale)):
        if sc is None or sc.dtype != torch.bfloat16 or tuple(sc.shape) != want or not sc.is_contiguous():
            raise ValueError(f"grouped INT8 KV caches need contiguous BF16 {name} {list(want)}")
    return True


def _kv_args(k_cache, v_cache, k_scale, v_scale):
    if k_cache.dtype == torch.int8:
        if k_scale is None or v_scale is None:
            raise ValueError("int8 KV caches need their scales")
        if grouped_kv(k_cache, k_scale, v_scale):
            raise ValueError("this attention kernel reads INT8 KV caches with one scale per token and head, not the "
                             "grouped format (int8g32)")
        return k_scale.data_ptr(), v_scale.data_ptr(), 1
    if k_cache.dtype != torch.float16:
        raise ValueError(f"KV caches must be float16 or int8, not {k_cache.dtype}")
    return None, None, 0


def attn_prep(qkv: torch.Tensor, q_norm: torch.Tensor, k_norm: torch.Tensor, positions: torch.Tensor,
              inv_freq: torch.Tensor, section: tuple[int, int, int], slots: torch.Tensor, k_cache: torch.Tensor,
              v_cache: torch.Tensor, hq: int, hkv: int, eps: float, k_scale: torch.Tensor | None = None,
              v_scale: torch.Tensor | None = None, rope_scale: float = 1.0, kv_split: int = 1,
              kv_part: int = 0) -> torch.Tensor:
    """Normed, rotated queries [T, hq, 256]; keys and values written to the caches at `slots` (int32 [T]): FP16, INT8
    with FP32 scales per token and KV head, or INT8 with BF16 scales per KV_GROUP values (grouped_kv;
    seventy_attn_prep_grouped). rope_scale multiplies cos and sin (YaRN's attention factor). With kv_split > 1, only
    the slots s with s % kv_split == kv_part, at row s // kv_split (seventy_attn_prep_split)."""
    _expect(qkv, "qkv", torch.float16)
    _expect(positions, "positions", torch.int64)
    _expect(slots, "slots", torch.int32)
    t = qkv.shape[0]
    q = torch.empty(t, hq, 256, dtype=torch.float16, device=qkv.device)
    if grouped_kv(k_cache, k_scale, v_scale):
        fn, ks, vs, kind = lib().seventy_attn_prep_grouped, k_scale.data_ptr(), v_scale.data_ptr(), KV_GROUP
    else:
        fn = lib().seventy_attn_prep_split
        ks, vs, kind = _kv_args(k_cache, v_cache, k_scale, v_scale)
    code = fn(
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(), qkv.shape[1],
        q_norm.data_ptr(), k_norm.data_ptr(), positions.data_ptr(), positions.shape[1], inv_freq.data_ptr(), rope_scale,
        section[1], section[2], 2 * inv_freq.numel(), slots.data_ptr(), t, hq, hkv, 256, eps, kv_split, kv_part,
        _stream(qkv),
    )
    check("attn_prep", code)
    return q


def decode_attention_splits(num_seqs: int, hkv: int, device: torch.device) -> int:
    """Context splits per sequence for the decode kernel: about two blocks per SM in total. (The verify kernel runs
    one block per SM, so it takes one split per SM.)"""
    return max(1, min(256, round(2 * _sm_count(device) / max(1, num_seqs * hkv))))


VERIFY_MIN_SPLIT_KEYS = 128


def decode_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                     block_tables: torch.Tensor, query_start: torch.Tensor, context_lens: torch.Tensor,
                     max_query_len: int, max_blocks: int, scale: float, k_scale: torch.Tensor | None = None,
                     v_scale: torch.Tensor | None = None, min_split_keys: int | None = None, *,
                     splits: int | None = None) -> torch.Tensor:
    """Gated attention output [T, hq * 256] for steps with few new tokens per sequence. splits: this split count
    instead of the one from the step's sequences (max_blocks then does not change it)."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    if splits is not None:
        max_blocks = 0
    elif max_query_len > 1:
        splits = max(1, min(256, round(_sm_count(q.device) / max(1, context_lens.numel() * hkv))))
    else:
        splits = decode_attention_splits(context_lens.numel(), hkv, q.device)
    if max_blocks:
        splits = max(1, min(splits, max_blocks // 2))
    need = lib().seventy_decode_attention_workspace(t, hq, splits)
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    ks, vs, kind = _kv_args(k_cache, v_cache, k_scale, v_scale)
    common = (out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(),
              qkv.shape[1], block_tables.data_ptr(), block_tables.shape[1], query_start.data_ptr(),
              context_lens.data_ptr(), context_lens.numel(), t, max_query_len, block_size, hq, hkv, 256, splits)
    if max_query_len > 1:
        code = lib().seventy_verify_attention(*common, min_split_keys or VERIFY_MIN_SPLIT_KEYS, scale, ws.data_ptr(),
                                              ws.numel() * 4, _stream(q))
    else:
        code = lib().seventy_decode_attention(*common, scale, ws.data_ptr(), ws.numel() * 4, _stream(q))
    check("decode_attention", code)
    return out


def topk(x: torch.Tensor, k: int, id_offset: int = 0, ids: torch.Tensor | None = None
         ) -> tuple[torch.Tensor, torch.Tensor]:
    """(values FP32 [rows, k], ids int32 [rows, k]) of the k <= 64 largest values of each row of FP32 x [rows, n],
    by value descending and then id ascending (the first is the argmax with the smallest id). The id of element e is
    ids[row, e] (int32, negative ids skipped) or id_offset + e."""
    rows, n = x.shape
    if x.dtype != torch.float32 or x.stride(1) != 1 or (ids is not None and (ids.dtype != torch.int32
                                                                              or ids.stride(1) != 1)):
        raise ValueError("topk takes FP32 rows (and int32 ids) with unit column stride")
    values = torch.empty(rows, k, dtype=torch.float32, device=x.device)
    out_ids = torch.empty(rows, k, dtype=torch.int32, device=x.device)
    need = lib().seventy_topk_workspace(rows, n, k)
    ws = torch.empty(max(1, need // 4), dtype=torch.float32, device=x.device) if need else None
    code = lib().seventy_topk(values.data_ptr(), out_ids.data_ptr(), x.data_ptr(), x.stride(0),
                              ids.data_ptr() if ids is not None else None, ids.stride(0) if ids is not None else 0,
                              rows, n, k, id_offset, ws.data_ptr() if ws is not None else None, need, _stream(x))
    check("topk", code)
    return values, out_ids


def vocab_chunk_sums(x: torch.Tensor, top: torch.Tensor, temp: torch.Tensor, min_p: torch.Tensor,
                     chunk: int) -> torch.Tensor:
    """FP32 [rows, ceil(n / chunk)]: for each chunk of each row of FP32 logits x [rows, n], the sum of
    exp((x - top) / temp) over its elements where that value is at least min_p (top, temp, min_p FP32 [rows]; rows
    with temp <= 0 give zeros). reference.vocab_chunk_sums is the reference."""
    rows, n = x.shape
    if x.dtype != torch.float32 or x.stride(1) != 1:
        raise ValueError("vocab_chunk_sums takes FP32 rows with unit column stride")
    sums = torch.empty(rows, -(-n // chunk), dtype=torch.float32, device=x.device)
    top, temp, min_p = (v.float().contiguous() for v in (top, temp, min_p))
    code = lib().seventy_vocab_chunk_sums(sums.data_ptr(), x.data_ptr(), x.stride(0), rows, n, chunk,
                                          top.data_ptr(), temp.data_ptr(), min_p.data_ptr(), _stream(x))
    check("vocab_chunk_sums", code)
    return sums


def vocab_radix_hist(x: torch.Tensor, top: torch.Tensor, inv: torch.Tensor, prefix: torch.Tensor, shift: int,
                     active: torch.Tensor) -> torch.Tensor:
    """FP32 [rows, 256]: one radix pass of the top-p nucleus (seventy_vocab_radix_hist): for each row of FP32 logits
    x [rows, n], the sums of exp((x - top) * inv) by bits shift .. shift + 7 of the order-preserving key of x, over
    the logits whose key bits above shift + 8 equal prefix (int64 [rows]); zeros where active (bool [rows]) is
    False. seventy.engine.spec._radix_hist is the reference."""
    rows, n = x.shape
    if x.dtype != torch.float32 or x.stride(1) != 1:
        raise ValueError("vocab_radix_hist takes FP32 rows with unit column stride")
    hist = torch.empty(rows, 256, dtype=torch.float32, device=x.device)
    top, inv = top.float().contiguous(), inv.float().contiguous()
    prefix, active = prefix.long().contiguous(), active.to(torch.uint8).contiguous()
    check("vocab_radix_hist", lib().seventy_vocab_radix_hist(
        hist.data_ptr(), x.data_ptr(), x.stride(0), rows, n, top.data_ptr(), inv.data_ptr(), prefix.data_ptr(), shift,
        active.data_ptr(), _stream(x)))
    return hist


def nucleus_floor(x: torch.Tensor, top: torch.Tensor, temp: torch.Tensor, top_p: torch.Tensor,
                  vals: torch.Tensor | None, margin: float) -> torch.Tensor:
    """FP32 [rows]: seventy.engine.spec.nucleus_floor on one rank in one launch (seventy_nucleus_floor): for FP32
    logits x [rows, n] and, optionally, each row's top logits vals [rows, k] (descending), the weight
    exp((tau - top) / temp) * (1 - margin) of the last logit tau of the nucleus; 0 for rows with temp <= 0 or
    top_p >= 1."""
    rows, n = x.shape
    if x.dtype != torch.float32 or x.stride(1) != 1:
        raise ValueError("nucleus_floor takes FP32 rows with unit column stride")
    out = torch.empty(rows, dtype=torch.float32, device=x.device)
    top, temp, top_p = (v.float().contiguous() for v in (top, temp, top_p))
    if vals is not None:
        vals = vals.float()
        if vals.stride(1) != 1:
            vals = vals.contiguous()
    check("nucleus_floor", lib().seventy_nucleus_floor(
        out.data_ptr(), x.data_ptr(), x.stride(0), rows, n, top.data_ptr(), temp.data_ptr(), top_p.data_ptr(),
        vals.data_ptr() if vals is not None else None, vals.stride(0) if vals is not None else 0,
        vals.shape[1] if vals is not None else 0, margin, _stream(x)))
    return out


def nucleus_held(total: torch.Tensor, top: torch.Tensor, temp: torch.Tensor, top_p: torch.Tensor,
                 vals: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(target FP32 [rows], tau FP32 [rows], active bool [rows]) of seventy_nucleus_held: target = top_p * total,
    tau = the last nucleus logit when the top values vals [rows, k] (descending) hold the nucleus, active = the rows
    of temp > 0 and top_p < 1 that need the radix passes."""
    rows = total.shape[0]
    target = torch.empty(rows, dtype=torch.float32, device=total.device)
    tau = torch.empty_like(target)
    active = torch.empty(rows, dtype=torch.uint8, device=total.device)
    total, top, temp, top_p = (v.float().contiguous() for v in (total, top, temp, top_p))
    if vals is not None:
        vals = vals.float()
        if vals.stride(1) != 1:
            vals = vals.contiguous()
    check("nucleus_held", lib().seventy_nucleus_held(
        target.data_ptr(), tau.data_ptr(), active.data_ptr(), total.data_ptr(), top.data_ptr(), temp.data_ptr(),
        top_p.data_ptr(), vals.data_ptr() if vals is not None else None, vals.stride(0) if vals is not None else 0,
        vals.shape[1] if vals is not None else 0, rows, _stream(total)))
    return target, tau, active.bool()


def nucleus_select(prefix: torch.Tensor, above: torch.Tensor, floor: torch.Tensor, hist: torch.Tensor,
                   target: torch.Tensor, active: torch.Tensor, tau: torch.Tensor, top: torch.Tensor,
                   temp: torch.Tensor, top_p: torch.Tensor, shift: int, margin: float) -> None:
    """One radix pass's choice of seventy_nucleus_select from every rank's bins hist FP32 [size, rows, 256]: prefix
    (int64 [rows]) and above (FP32 [rows]) of the active rows move on in place; the pass of shift 0 writes floor."""
    size, rows, _ = hist.shape
    hist = hist.float().contiguous()
    act = active.to(torch.uint8).contiguous()
    top, temp, top_p = (v.float().contiguous() for v in (top, temp, top_p))
    check("nucleus_select", lib().seventy_nucleus_select(
        prefix.data_ptr(), above.data_ptr(), floor.data_ptr(), hist.data_ptr(), size, rows, target.data_ptr(),
        act.data_ptr(), tau.data_ptr(), top.data_ptr(), temp.data_ptr(), top_p.data_ptr(), shift, margin,
        _stream(hist)))


def draft_noise(ids: torch.Tensor, keys: torch.Tensor, accepted: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """FP32 [B, N, C]: the Gumbel noise of a drafter's candidates ids [B, N, C] (csrc/spec.cu). noise.draft_noise is
    the reference."""
    b, n, c = ids.shape
    ids, keys, accepted = ids.contiguous(), keys.contiguous(), accepted.contiguous()
    u = u.float()
    if u.stride(-1) != 1 or u.stride(-2) != c:
        u = u.contiguous()
    out = torch.empty(b, n, c, dtype=torch.float32, device=ids.device)
    code = lib().seventy_draft_noise(out.data_ptr(), ids.data_ptr(), keys.data_ptr(), accepted.data_ptr(),
                                     u.data_ptr(), u.stride(0), b, n, c, _stream(ids))
    check("draft_noise", code)
    return out


def keyed_vocab_best(x: torch.Tensor, lo: int, top: torch.Tensor, temp: torch.Tensor, min_p: torch.Tensor,
                     keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(best FP32 [rows], token int64 [rows]): keyed sampling over this rank's vocabulary span from lo for logits x
    [rows, n] (csrc/vocab_sample.cu). spec.keyed_vocab_best is the reference."""
    rows, n = x.shape
    best = torch.empty(rows, dtype=torch.float32, device=x.device)
    best_id = torch.empty(rows, dtype=torch.int64, device=x.device)
    keys = keys.contiguous()
    code = lib().seventy_keyed_vocab_best(best.data_ptr(), best_id.data_ptr(), x.data_ptr(), x.stride(0), rows, n, lo,
                                          top.data_ptr(), temp.data_ptr(), min_p.data_ptr(), keys.data_ptr(),
                                          _stream(x))
    check("keyed_vocab_best", code)
    return best, best_id


def vocab_row_stats(sums: torch.Tensor, x: torch.Tensor, lo: int, probe: torch.Tensor, top: torch.Tensor,
                    temp: torch.Tensor, min_p: torch.Tensor) -> torch.Tensor:
    """FP32 [rows, 2]: (sum of each row's chunk sums, the kept weight of its probe token in this rank's vocabulary
    span from lo, else 0), for logits x [rows, n] (csrc/vocab_sample.cu). spec.FullVocab.measure is the reference."""
    rows, n = x.shape
    stats = torch.empty(rows, 2, dtype=torch.float32, device=x.device)
    code = lib().seventy_vocab_row_stats(stats.data_ptr(), sums.data_ptr(), sums.shape[1], x.data_ptr(), x.stride(0),
                                         rows, n, lo, probe.data_ptr(), top.data_ptr(), temp.data_ptr(),
                                         min_p.data_ptr(), _stream(x))
    check("vocab_row_stats", code)
    return stats


def full_vocab_accept(stats: torch.Tensor, sums: torch.Tensor, x: torch.Tensor, lo: int, drafts: torch.Tensor,
                      q: torch.Tensor, cand: torch.Tensor, u_accept: torch.Tensor, top: torch.Tensor,
                      temp: torch.Tensor, min_p: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(n int64 [B], totals FP32 [B, 2], corr FP32 [B, C], corr_col int64 [B, C]): the first part of
    spec.full_vocab_accept for B sequences of k drafts (csrc/vocab_sample.cu)."""
    b, k = drafts.shape
    c = q.shape[-1]
    n = torch.empty(b, dtype=torch.long, device=x.device)
    totals = torch.empty(b, 2, dtype=torch.float32, device=x.device)
    corr = torch.empty(b, c, dtype=torch.float32, device=x.device)
    corr_col = torch.empty(b, c, dtype=torch.long, device=x.device)
    code = lib().seventy_full_vocab_accept(n.data_ptr(), totals.data_ptr(), corr.data_ptr(), corr_col.data_ptr(),
                                           stats.data_ptr(), sums.data_ptr(), sums.shape[1], x.data_ptr(),
                                           x.stride(0), x.shape[1], lo, drafts.data_ptr(), drafts.stride(0),
                                           q.data_ptr(), cand.data_ptr(), u_accept.data_ptr(), top.data_ptr(),
                                           temp.data_ptr(), min_p.data_ptr(), b, k, c, _stream(x))
    check("full_vocab_accept", code)
    return n, totals, corr, corr_col


def full_vocab_pick(every: torch.Tensor, rank: int, n: torch.Tensor, corr: torch.Tensor, corr_col: torch.Tensor,
                    sums: torch.Tensor, x: torch.Tensor, lo: int, u_residual: torch.Tensor, top: torch.Tensor,
                    temp: torch.Tensor, min_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(pick int64 [B], owner int64 [B]): the second part of spec.full_vocab_accept, from every rank's totals
    every FP32 [size, B, 2] (csrc/vocab_sample.cu)."""
    size, b, _ = every.shape
    k = u_residual.shape[1] - 1
    pick = torch.empty(b, dtype=torch.long, device=x.device)
    owner = torch.empty(b, dtype=torch.long, device=x.device)
    code = lib().seventy_full_vocab_pick(pick.data_ptr(), owner.data_ptr(), every.data_ptr(), size, rank, n.data_ptr(),
                                         corr.data_ptr(), corr_col.data_ptr(), sums.data_ptr(), sums.shape[1],
                                         x.data_ptr(), x.stride(0), x.shape[1], lo, u_residual.data_ptr(),
                                         top.data_ptr(), temp.data_ptr(), min_p.data_ptr(), b, k, corr.shape[1],
                                         _stream(x))
    check("full_vocab_pick", code)
    return pick, owner


def full_vocab_finish(n_io: torch.Tensor, new_io: torch.Tensor, picks: torch.Tensor, owner: torch.Tensor,
                      n_full: torch.Tensor, drafts: torch.Tensor, stop: torch.Tensor, limit: torch.Tensor,
                      wide_temp: torch.Tensor) -> None:
    """For the sequences with wide_temp > 0: new_io [B, k + 1] = the drafts up to n_full, then the token of the rank in
    owner from picks int64 [size, B]; n_io [B] = n_full cut at stop tokens and at limit (cut_at_stops). In place."""
    b, k = drafts.shape
    code = lib().seventy_full_vocab_finish(n_io.data_ptr(), new_io.data_ptr(), picks.data_ptr(), owner.data_ptr(),
                                           n_full.data_ptr(), drafts.data_ptr(), drafts.stride(0), stop.data_ptr(),
                                           stop.shape[1], limit.data_ptr(), wide_temp.data_ptr(), b, k, _stream(n_io))
    check("full_vocab_finish", code)


def apply_penalties(logits: torch.Tensor, counts: torch.Tensor, prompt: torch.Tensor, slots: torch.Tensor,
                    tokens: torch.Tensor | None, rows_per_seq: int, vocab_lo: int, presence: torch.Tensor,
                    frequency: torch.Tensor, repetition: torch.Tensor, leaving: torch.Tensor | None = None,
                    force: tuple[torch.Tensor, ...] | None = None,
                    mask: tuple[torch.Tensor, torch.Tensor] | None = None,
                    bias: tuple[torch.Tensor, torch.Tensor] | None = None,
                    ban: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
    """Repetition, frequency and presence penalties on FP32 logits [rows, width] of the vocabulary shard from
    vocab_lo, in place (seventy.engine.penalties.reference_penalties is the reference). counts int32 and prompt uint8
    [slots, >= width]: per state slot, the times each token is in the output and whether it is in the prompt. slots
    int32 [rows / rows_per_seq]; tokens int64 [rows / rows_per_seq, rows_per_seq] (the newest token and the drafts of
    each verify block) or None; presence, frequency, repetition FP32 [rows / rows_per_seq]. leaving int64
    [rows / rows_per_seq, rows_per_seq] or None: the tokens that leave each sequence's penalty window. force:
    (force_off int32 [B], close int64 [B, C], close_len int32 [B], think_end int64 [B]) or None: forced tokens. mask:
    (mask_bits int32 [M, words], mask_row int32 [rows]) or None: grammar masks of the whole vocabulary, row mask_row[r]
    for logits row r (-1: none; seventy.engine.constrain). mask_bits may be a CPU tensor in mapped host memory (the
    mask board of the speculative graphs, constrain.MaskBoard). bias: (tokens int64, values FP32 [rows / rows_per_seq,
    S <= 32]) or None: logit bias slots (-1: empty), added before the penalties. ban: (tokens int64 [rows /
    rows_per_seq, L], rows int32 [rows / rows_per_seq]) or None: min_tokens, -inf for the tokens on the first rows of
    each sequence."""
    rows, width = logits.shape
    if (logits.dtype != torch.float32 or logits.stride(1) != 1 or counts.dtype != torch.int32
            or prompt.dtype != torch.uint8 or counts.stride() != prompt.stride() or counts.stride(1) != 1
            or slots.dtype != torch.int32 or (tokens is not None and (tokens.dtype != torch.long
                                                                       or not tokens.is_contiguous()))):
        raise ValueError("apply_penalties takes FP32 logits, int32 counts, uint8 prompt flags and int32 slots")
    if leaving is not None and (leaving.dtype != torch.long or not leaving.is_contiguous()):
        raise ValueError("apply_penalties takes int64 leaving tokens")
    off = close = close_len = think_end = None
    if force is not None:
        off, close, close_len, think_end = force
        if (off.dtype != torch.int32 or close.dtype != torch.long or close.stride(1) != 1
                or close_len.dtype != torch.int32 or think_end.dtype != torch.long):
            raise ValueError("apply_penalties takes int32 force offsets and lengths, int64 close and think_end")
    bits = row = None
    if mask is not None:
        bits, row = mask
        if (bits.dtype != torch.int32 or bits.stride(1) != 1 or row.dtype != torch.int32 or not row.is_contiguous()
                or row.numel() != rows):
            raise ValueError("apply_penalties takes int32 mask words and one int32 mask row per logits row")
    bias_tok = bias_val = ban_tok = ban_rows = None
    if bias is not None:
        bias_tok, bias_val = bias
        if (bias_tok.dtype != torch.long or bias_val.dtype != torch.float32 or not bias_tok.is_contiguous()
                or not bias_val.is_contiguous() or bias_tok.shape != bias_val.shape
                or not 1 <= bias_tok.shape[1] <= 32):
            raise ValueError("apply_penalties takes int64 bias tokens and FP32 values, 1 to 32 slots")
    if ban is not None:
        ban_tok, ban_rows = ban
        if (ban_tok.dtype != torch.long or ban_rows.dtype != torch.int32 or not ban_tok.is_contiguous()
                or ban_tok.shape[1] < 1):
            raise ValueError("apply_penalties takes int64 ban tokens and int32 ban rows")
    ptr = lambda t: t.data_ptr() if t is not None else None
    code = lib().seventy_apply_penalties(logits.data_ptr(), logits.stride(0), rows, width, counts.data_ptr(),
                                         prompt.data_ptr(), counts.stride(0), slots.data_ptr(), ptr(tokens),
                                         rows_per_seq, vocab_lo, presence.data_ptr(), frequency.data_ptr(),
                                         repetition.data_ptr(), ptr(leaving), ptr(off), ptr(close),
                                         close.stride(0) if close is not None else 1, ptr(close_len),
                                         ptr(think_end), ptr(bits), bits.stride(0) if bits is not None else 0,
                                         ptr(row), ptr(bias_tok), ptr(bias_val),
                                         bias_tok.shape[1] if bias_tok is not None else 0, ptr(ban_tok),
                                         ban_tok.shape[1] if ban_tok is not None else 0, ptr(ban_rows),
                                         _stream(logits))
    check("apply_penalties", code)


def apply_token_mask_host(logits: torch.Tensor, host: torch.Tensor, mask_rows: int, words: int) -> None:
    """Grammar masks on FP32 logits [rows, width] of the whole vocabulary, in place (seventy_apply_token_mask): row r
    takes the mask words of its mask row (int32; bit t % 32 of word t // 32 allows token t), its refused tokens get
    -inf; mask row -1 leaves the row. The inputs stay in one pinned host buffer and the kernel reads them there: host
    (int32, CPU, pinned) holds mask_rows rows of `words` mask words and after them the mask row of each logits row
    (constrain.MaskStage). One library call with the buffer's addresses: no tensor views of the buffer (each costs
    microseconds of host time)."""
    rows, width = logits.shape
    if (logits.dtype != torch.float32 or logits.stride(1) != 1 or not logits.is_cuda or host.dtype != torch.int32
            or host.is_cuda or host.numel() < mask_rows * words + rows or words < (width + 31) // 32):
        raise ValueError("apply_token_mask_host takes FP32 GPU logits and an int32 host buffer with room for the masks "
                         "and one mask row per logits row")
    at = host.data_ptr()
    code = lib().seventy_apply_token_mask(logits.data_ptr(), logits.stride(0), rows, width, at, words,
                                          at + 4 * mask_rows * words, _stream(logits))
    check("apply_token_mask", code)


def wait_host_value(value: torch.Tensor, abort: torch.Tensor, want: torch.Tensor, timeout_ns: int) -> None:
    """Wait on want's current stream until value[0] is at least want[0]; want[0] <= 0 does not wait. value int64 and
    abort int32: CPU tensors in mapped host memory (registered page-locked memory, seventy.engine.constrain.MaskBoard);
    want int64 on the GPU (a graph input). After timeout_ns, 1 goes to abort[0] and the stream goes on."""
    if (value.dtype != torch.long or abort.dtype != torch.int32 or want.dtype != torch.long or not want.is_cuda
            or value.is_cuda or abort.is_cuda or timeout_ns <= 0):
        raise ValueError("wait_host_value takes an int64 host value, an int32 host abort word, an int64 GPU target "
                         "and a positive time limit")
    code = lib().seventy_wait_host_value(value.data_ptr(), abort.data_ptr(), want.data_ptr(), int(timeout_ns),
                                         _stream(want))
    check("wait_host_value", code)


def spec_accept(pred: torch.Tensor, vals: torch.Tensor, idx: torch.Tensor, drafts: torch.Tensor, q: torch.Tensor,
                cand: torch.Tensor, temp: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor, min_p: torch.Tensor,
                u_accept: torch.Tensor, u_residual: torch.Tensor, stop: torch.Tensor, limit: torch.Tensor,
                keys: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """device_accept_top followed by cut_at_stops (seventy/engine/spec.py) in one kernel: (accepted drafts after the
    cut int64 [B], new tokens int64 [B, k + 1]). keys: int64 [B, 3] of keyed rows (device_accept_top) or None."""
    b, k1, top = vals.shape
    k = k1 - 1
    c = q.shape[-1]
    if drafts.stride(1) != 1:
        drafts = drafts.contiguous()
    n = torch.empty(b, dtype=torch.int64, device=vals.device)
    new = torch.empty(b, k1, dtype=torch.int64, device=vals.device)
    t = [pred.contiguous(), vals.contiguous(), idx.contiguous()]
    rest = [q.float().contiguous(), cand.contiguous(), temp.float().contiguous(), top_k.contiguous(),
            top_p.float().contiguous(), min_p.float().contiguous(), u_accept.float().contiguous(),
            u_residual.float().contiguous()]
    st, lim = stop.contiguous(), limit.contiguous()
    keys = keys.contiguous() if keys is not None else None
    code = lib().seventy_spec_accept(n.data_ptr(), new.data_ptr(), *(x.data_ptr() for x in t), drafts.data_ptr(),
                                     drafts.stride(0), *(x.data_ptr() for x in rest),
                                     keys.data_ptr() if keys is not None else None, st.data_ptr(), st.shape[1],
                                     lim.data_ptr(), b, k, top, c, _stream(vals))
    check("spec_accept", code)
    return n, new


def drafter_walk(anchors: torch.Tensor, values: torch.Tensor, ids: torch.Tensor, hid: torch.Tensor,
                 pred: torch.Tensor, succ: torch.Tensor, temps: torch.Tensor, gumbel: torch.Tensor | None
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """The DFlash2 selector walk (Drafter.walk) in one kernel: (tokens int64 [b, n], probs FP32 [b, n, k])."""
    b, n, k = ids.shape
    rank = pred.shape[1]
    tokens = torch.empty(b, n, dtype=torch.int64, device=ids.device)
    probs = torch.empty(b, n, k, dtype=torch.float32, device=ids.device)
    args = [anchors.contiguous(), values.float().contiguous(), ids.contiguous(), hid.float().contiguous(),
            pred.contiguous(), succ.contiguous(), temps.float().contiguous()]
    g = gumbel.float().contiguous() if gumbel is not None else None
    code = lib().seventy_drafter_walk(tokens.data_ptr(), probs.data_ptr(), *(a.data_ptr() for a in args),
                                      g.data_ptr() if g is not None else None, b, n, k, rank, _stream(ids))
    check("drafter_walk", code)
    return tokens, probs


def dspark_walk(anchors: torch.Tensor, values: torch.Tensor, ids: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                temps: torch.Tensor, gumbel: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The DSpark Markov walk (DSparkDrafter.walk) on the device: (tokens int64 [b, n], probs FP32 [b, n, k])."""
    b, n, k = ids.shape
    _expect(w1, "w1", torch.float16)
    _expect(w2, "w2", torch.float16)
    tokens = torch.empty(b, n, dtype=torch.int64, device=ids.device)
    probs = torch.empty(b, n, k, dtype=torch.float32, device=ids.device)
    need = lib().seventy_dspark_walk_workspace(b, n)
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=ids.device)
    args = [anchors.reshape(b).long().contiguous(), values.float().contiguous(), ids.long().contiguous()]
    t = temps.float().contiguous()
    g = gumbel.float().contiguous() if gumbel is not None else None
    g_ptr = g.data_ptr() if g is not None else None
    code = lib().seventy_dspark_walk(tokens.data_ptr(), probs.data_ptr(), *(a.data_ptr() for a in args),
                                     w1.data_ptr(), w2.data_ptr(), t.data_ptr(), g_ptr, ws.data_ptr(), need, b, n, k,
                                     w1.shape[1], _stream(ids))
    check("dspark_walk", code)
    return tokens, probs


_last_tiles: tuple = (None, None)


def prefill_tiles(query_start: list[int], device, size: int = 64) -> torch.Tensor:
    """(sequence, first new token) of every query tile of `size` tokens, int32 [tiles, 2]. The last result is kept, so
    the layers of one step copy it to the device once."""
    global _last_tiles
    key = (tuple(query_start), str(device), size)
    if _last_tiles[0] == key:
        return _last_tiles[1]
    tiles = [(b, q0) for b in range(len(query_start) - 1)
             for q0 in range(0, query_start[b + 1] - query_start[b], size)]
    out = torch.tensor(tiles, dtype=torch.int32, device=device).view(-1, 2)
    _last_tiles = (key, out)
    return out


GROUPED_ROWS = 48
GROUPED_MIN_BLOCKS = 1024


_last_groups: tuple = (None, None)


def prefill_groups(query_start: list[int], context_lens: list[int], size: int, device) -> tuple[torch.Tensor, int]:
    """Groups of at most `size` new tokens per sequence for seventy_grouped_attention, int32 [3, groups + 1] on the
    device: block-table rows, first token rows (and the end), cached keys before the first token. The last result
    is kept, so the layers of one step copy it to the device once."""
    global _last_groups
    key = (tuple(query_start), tuple(context_lens), size, str(device))
    if _last_groups[0] == key:
        return _last_groups[1]
    rows, start, ctx = [], [0], []
    for b in range(len(query_start) - 1):
        q0, q1 = query_start[b], query_start[b + 1]
        for t in range(q0, q1, size):
            rows.append(b)
            ctx.append(context_lens[b] + t - q0)
            start.append(min(t + size, q1))
    rows.append(0)
    ctx.append(0)
    result = torch.tensor([rows, start, ctx], dtype=torch.int32).to(device), len(rows) - 1
    _last_groups = (key, result)
    return result


def grouped_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                      block_tables: torch.Tensor, query_start: list[int], context_lens: list[int], scale: float,
                      k_scale: torch.Tensor, v_scale: torch.Tensor, splits: int | None = None) -> torch.Tensor:
    """Gated causal attention output [T, hq * 256] for prefill steps over INT8 caches, on the verify kernel."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    size = GROUPED_ROWS // (hq // hkv)
    groups, n = prefill_groups(query_start, context_lens, size, q.device)
    if splits is None:
        splits = max(1, min(64, -(-GROUPED_MIN_BLOCKS // (n * hkv))))
    ws = torch.empty(t * hq * splits * 258 + 1, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    code = lib().seventy_grouped_attention(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        *_kv_args(k_cache, v_cache, k_scale, v_scale)[:2],
        qkv.data_ptr(), qkv.shape[1], block_tables.data_ptr(), block_tables.shape[1], groups[0].data_ptr(),
        groups[1].data_ptr(), groups[2].data_ptr(), n, t, size, block_size, hq, hkv, 256, splits,
        VERIFY_MIN_SPLIT_KEYS, scale, ws.data_ptr(), ws.numel() * 4, _stream(q),
    )
    check("grouped_attention", code)
    return out


PREFILL_MIN_SPLIT_TILES = 8
PREFILL_GROUPED_MAX_TOKENS = 4
PREFILL_SPLIT_OVERHEAD = 8.0


def prefill_splits(tiles: int, keys: int, device) -> int:
    """Key splits for seventy_prefill_attention: the count s that minimizes waves(tiles * s blocks) * (overhead +
    key tiles per split), with at least PREFILL_MIN_SPLIT_TILES key tiles of 32 per split. The overhead (Q staging,
    the epilogue and the merge, in key tiles) is PREFILL_SPLIT_OVERHEAD."""
    sms = _sm_count(device)
    key_tiles = -(-keys // 32)
    best, best_cost = 1, None
    for s in range(1, max(1, min(256, key_tiles // PREFILL_MIN_SPLIT_TILES)) + 1):
        cost = -(-tiles * s // sms) * (PREFILL_SPLIT_OVERHEAD + key_tiles / s)
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best


_last_prefill_tiles: tuple = (None, None)

_host_work: list = []


def defer_host_work(work) -> None:
    """Keep host work (callables without arguments) for run_host_work, in order. The engine gives it the host work
    of a prefill step (scheduler.Plan.host_work) before the step's forward pass."""
    _host_work.extend(work)


def run_host_work() -> None:
    """Do the kept host work now. The prefill attention (flash_attention, and qsa_attention after the selection of
    Qwen4-35B-A3B) calls this right after its launch: the attention of a long context (or its selection) keeps the
    GPU busy while the host works, so work that would else come between two steps (where the host waits for the GPU
    when a model synchronizes inside its forward pass, as the MoE prefill does once per layer) leaves the GPU no
    idle time. The engine calls it after the forward pass too, for models without attention layers."""
    while _host_work:
        _host_work.pop(0)()


def prefill_attention_tiles(query_start: list[int], hq: int, hkv: int, device) -> torch.Tensor:
    """The tiles of seventy_prefill_attention, int32 [tiles, 4] {sequence, first token, first head, heads << 8 |
    tokens}: 64 tokens of one head, and for the last tokens of a sequence (fewer than 64) the packed tiles of
    64 // (hq / hkv) tokens times the hq / hkv heads of a KV head, if they need fewer blocks. The last result is
    kept, so the layers of one step copy it to the device once."""
    global _last_prefill_tiles
    key = (tuple(query_start), hq, hkv, str(device))
    if _last_prefill_tiles[0] == key:
        return _last_prefill_tiles[1]
    g = hq // hkv
    per = 64 // g
    tiles = []
    for b in range(len(query_start) - 1):
        n = query_start[b + 1] - query_start[b]
        full = n // 64
        tiles += [(b, 64 * i, h, 1 << 8 | 64) for i in range(full) for h in range(hq)]
        rest, q0 = n - 64 * full, 64 * full
        if rest == 0:
            continue
        packed = -(-rest // per)
        if packed * hkv < hq:
            tiles += [(b, q0 + per * i, kh * g, g << 8 | min(per, rest - per * i)) for i in range(packed)
                      for kh in range(hkv)]
        else:
            tiles += [(b, q0, h, 1 << 8 | rest) for h in range(hq)]
    out = torch.tensor(tiles, dtype=torch.int32, device=device).view(-1, 4)
    _last_prefill_tiles = (key, out)
    return out


def prefill_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                      block_tables: torch.Tensor, query_start: list[int], query_start_t: torch.Tensor,
                      context_lens_t: torch.Tensor, context_lens: list[int], scale: float, k_scale: torch.Tensor,
                      v_scale: torch.Tensor, splits: int | None = None) -> torch.Tensor:
    """Gated causal attention output [T, hq * 256] for prefill steps over INT8 caches, on the split-D kernel, with
    the keys split as prefill_splits chooses."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    tiles = prefill_attention_tiles(query_start, hq, hkv, q.device)
    n = tiles.shape[0]
    if splits is None:
        keys = max(c + query_start[b + 1] - query_start[b] for b, c in enumerate(context_lens))
        splits = prefill_splits(n, keys, q.device)
    ws = torch.empty(t * hq * splits * 258 if splits > 1 else 1, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    code = lib().seventy_prefill_attention(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        *_kv_args(k_cache, v_cache, k_scale, v_scale)[:2],
        qkv.data_ptr(), qkv.shape[1], tiles.data_ptr(), n, block_tables.data_ptr(), block_tables.shape[1],
        query_start_t.data_ptr(), context_lens_t.data_ptr(), t, block_size, hq, hkv, 256, splits, 1, 0, 64, scale,
        ws.data_ptr() if splits > 1 else None, ws.numel() * 4 if splits > 1 else 0, _stream(q),
    )
    check("prefill_attention", code)
    return out


VERIFY_MIN_SPLIT_TILES = 4
VERIFY_SPLITD_ROWS = 32
_split_context = os.environ.get("SEVENTY_VERIFY_SPLITD_CONTEXT")
VERIFY_SPLITD_CONTEXT = int(_split_context) if _split_context else None
_verify_tiles: dict = {}


def verify_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                     block_tables: torch.Tensor, query_start_t: torch.Tensor, context_lens_t: torch.Tensor,
                     tokens: int, scale: float, k_scale: torch.Tensor, v_scale: torch.Tensor) -> torch.Tensor:
    """Gated causal attention [T, hq * 256] over INT8 caches for steps with the same number of new tokens per
    sequence, at most 48 rows per KV head (speculative verify, and decode steps of one token per sequence, where it
    is faster than the decode kernel): seventy_verify_attention_hybrid. All sequences run on the split-D kernel when
    a KV head has more than VERIFY_SPLITD_ROWS query rows (hq / hkv times the tokens per sequence), else on the
    verify kernel, which is faster with fewer rows at every context length; SEVENTY_VERIFY_SPLITD_CONTEXT instead
    puts the sequences with at least that many cached keys on the split-D kernel. The number of key splits is fixed
    (about one block per SM), so the launch suits CUDA graphs. The tiles of a shape are made once and kept (graphs
    hold their addresses)."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    seqs = context_lens_t.numel()
    key = (seqs, tokens, hq, hkv, str(q.device))
    tiles = _verify_tiles.get(key)
    if tiles is None:
        tiles = _verify_tiles[key] = prefill_attention_tiles([i * tokens for i in range(seqs + 1)], hq, hkv,
                                                             q.device).clone()
    n = tiles.shape[0]
    splits = max(2, min(128, round(_sm_count(q.device) / max(1, n))))
    split_context = VERIFY_SPLITD_CONTEXT
    if split_context is None:
        split_context = 0 if hq // hkv * tokens > VERIFY_SPLITD_ROWS else 1 << 30
    ws = torch.empty(t * hq * splits * 258, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    code = lib().seventy_verify_attention_hybrid(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        *_kv_args(k_cache, v_cache, k_scale, v_scale)[:2],
        qkv.data_ptr(), qkv.shape[1], tiles.data_ptr(), n, block_tables.data_ptr(), block_tables.shape[1],
        query_start_t.data_ptr(), context_lens_t.data_ptr(), seqs, t, tokens, block_size, hq, hkv, splits,
        VERIFY_MIN_SPLIT_TILES, 2 if splits >= 40 else 0, VERIFY_MIN_SPLIT_KEYS, split_context, scale,
        ws.data_ptr(), ws.numel() * 4, _stream(q),
    )
    check("verify_attention", code)
    return out


CANON_MIN_RANGES = 16
"""Fewest key ranges per row of the row-invariant attention (canon_ranges)."""


def canon_ranges(hkv: int, device: torch.device) -> int:
    """Most key ranges per row of the row-invariant attention (canon_attention, attention_hd.decode_canon) on device
    for hkv KV heads per GPU: the SMs per KV head (at least CANON_MIN_RANGES), so that one sequence takes about one
    block per SM at long contexts (the kernels take a block per range up to that many blocks; a long row has this
    many ranges or one less, csrc/verify_int8.cuh verify_canon_level). The value depends on the GPU and the model's KV
    heads per GPU only, so it is the same in every step of an engine. On one V100, one sequence, canon_attention
    against verify_attention (plain / 8-token steps): 27B layout on 4 GPUs (6 query heads, 1 KV head, 80 ranges)
    0.76 / 0.92 at 2K, 0.95 / 1.07 at 32K, 0.99 / 1.07 at 128K (40 ranges as powers of 2 of tiles: 2.11 / 2.28 at
    128K); 2 GPUs (2 KV heads, 40 ranges) 0.90..1.00 / 1.04..1.09; 1 GPU (4 KV heads, 20 ranges) 0.97..1.00 /
    1.02..1.14."""
    return max(CANON_MIN_RANGES, _sm_count(device) // max(1, hkv))
_canon_groups: dict = {}


def canon_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                    block_tables: torch.Tensor, query_start_t: torch.Tensor, context_lens_t: torch.Tensor, tokens: int,
                    scale: float, k_scale: torch.Tensor, v_scale: torch.Tensor) -> torch.Tensor:
    """Gated causal attention [T, hq * 256] over INT8 caches for steps with `tokens` new tokens per sequence (decode
    and verify steps, at most 64 rows per KV head) in the row-invariant mode (seventy_verify_attention_canon): a row
    gets the same bits in a step of any number of rows and sequences, with at most canon_ranges key ranges per row. A
    sequence with more than 48 rows per KV head runs its tokens in groups (rows of their own that share the sequence's
    block-table row)."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    seqs = context_lens_t.numel()
    per = max(1, 48 // (hq // hkv))
    query_start, context, table_rows, num, longest = query_start_t, context_lens_t, None, seqs, tokens
    if tokens > per:
        groups = -(-tokens // per)
        key = (seqs, tokens, per, str(q.device))
        fixed = _canon_groups.get(key)
        if fixed is None:
            starts = [b * tokens + j * per for b in range(seqs) for j in range(groups)] + [seqs * tokens]
            fixed = _canon_groups[key] = (
                torch.tensor(starts, dtype=torch.int32, device=q.device),
                torch.tensor([j * per for j in range(groups)], dtype=torch.int32, device=q.device),
                torch.tensor([b for b in range(seqs) for _ in range(groups)], dtype=torch.int32, device=q.device))
        query_start, offsets, table_rows = fixed
        context = (context_lens_t.view(seqs, 1) + offsets.view(1, groups)).reshape(-1).contiguous()
        num, longest = seqs * groups, per
    canon = canon_ranges(hkv, q.device)
    ws = torch.empty(t * hq * canon * 258, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    code = lib().seventy_verify_attention_canon(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        *_kv_args(k_cache, v_cache, k_scale, v_scale)[:2],
        qkv.data_ptr(), qkv.shape[1], block_tables.data_ptr(), block_tables.shape[1],
        table_rows.data_ptr() if table_rows is not None else None, query_start.data_ptr(), context.data_ptr(), num,
        t, longest, block_size, hq, hkv, canon, scale, ws.data_ptr(), ws.numel() * 4, _stream(q),
    )
    check("verify_attention_canon", code)
    return out


def flash_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                    block_tables: torch.Tensor, query_start: list[int], query_start_t: torch.Tensor,
                    context_lens_t: torch.Tensor, scale: float, k_scale: torch.Tensor | None = None,
                    v_scale: torch.Tensor | None = None, context_lens: list[int] | None = None) -> torch.Tensor:
    """Gated causal attention output [T, hq * 256] for prefill steps. With INT8 caches and the host context lengths,
    it runs on the split-D kernel (prefill_attention), or on the verify kernel (grouped_attention) when no sequence
    has more than PREFILL_GROUPED_MAX_TOKENS new tokens."""
    t, hq, _ = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    fast = (k_cache.dtype == torch.int8 and context_lens is not None and hq % hkv == 0
            and block_size & (block_size - 1) == 0)
    tiny = max(b - a for a, b in zip(query_start, query_start[1:])) <= PREFILL_GROUPED_MAX_TOKENS
    if fast and not (tiny and hq // hkv <= GROUPED_ROWS):
        out = prefill_attention(q, qkv, k_cache, v_cache, block_tables, query_start, query_start_t, context_lens_t,
                                context_lens, scale, k_scale, v_scale)
        run_host_work()
        return out
    if fast and hq // hkv <= GROUPED_ROWS:
        out = grouped_attention(q, qkv, k_cache, v_cache, block_tables, query_start, context_lens, scale, k_scale,
                                v_scale)
        run_host_work()
        return out
    tiles = prefill_tiles(query_start, q.device)
    out = torch.empty(t, hq * 256, dtype=torch.float16, device=q.device)
    ks, vs, kind = _kv_args(k_cache, v_cache, k_scale, v_scale)
    code = lib().seventy_flash_attention(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(),
        qkv.shape[1], tiles.data_ptr(), tiles.shape[0], block_tables.data_ptr(), block_tables.shape[1],
        query_start_t.data_ptr(), context_lens_t.data_ptr(), block_size, hq, hkv, 256, scale, _stream(q),
    )
    check("flash_attention", code)
    run_host_work()
    return out


class DenseWeight:
    """An FP16 weight [n, k] repacked for seventy_dense_gemm: [n_padded / 32, k / 64, 32 lanes, 64 halves], with its
    own zeroed counters per 32-column tile for the k-split kernel (seventy_dense_gemm_wk: one call at a time per
    weight, on any stream)."""

    def __init__(self, w: torch.Tensor):
        if w.dtype != torch.float16 or w.dim() != 2 or w.shape[1] % 64:
            raise ValueError("dense GEMM weights must be FP16 [n, k] with k a multiple of 64")
        n, k = w.shape
        n_padded = -(-n // 32) * 32
        padded = torch.zeros(n_padded, k, dtype=w.dtype, device=w.device)
        padded[:n] = w
        lanes = torch.tensor([8 * ((l >> 2) & 3) + (l & 3) + 4 * (l >= 16) for l in range(32)], device=w.device)
        tiles = padded.view(n_padded // 32, 32, k // 64, 64)[:, lanes].permute(0, 2, 1, 3).contiguous()
        self.wpk, self.n, self.k, self.n_padded = tiles, n, k, n_padded
        self.counters = torch.zeros(n_padded // 32, dtype=torch.int32, device=w.device)

    def tiles(self, start: int, stop: int, n: int) -> "DenseWeight":
        """The first n rows of the 32-row tiles [start, stop) as a DenseWeight that shares this weight's memory and
        counters (a part of a fused weight)."""
        part = object.__new__(DenseWeight)
        part.wpk, part.n, part.k, part.n_padded = self.wpk[start:stop], n, self.k, (stop - start) * 32
        part.counters = self.counters[start:stop]
        return part


_LANES = [8 * ((l >> 2) & 3) + (l & 3) + 4 * (l >= 16) for l in range(32)]


_UNPACK_INDEX: dict = {}


def dense_unpack(w: DenseWeight) -> torch.Tensor:
    """The FP16 weight [n, k] of a packed DenseWeight. The lane index stays on the device (safe in graph capture
    once made). The gather moves 8-byte groups of 4 values (2.5x faster than single values)."""
    inv = _UNPACK_INDEX.get(w.wpk.device)
    if inv is None:
        cpu = torch.empty(32, dtype=torch.long)
        cpu[torch.tensor(_LANES)] = torch.arange(32)
        inv = _UNPACK_INDEX[w.wpk.device] = cpu.to(w.wpk.device)
    groups = w.wpk.contiguous().view(torch.int64)
    rows = groups.permute(0, 2, 1, 3)[:, inv].reshape(w.n_padded, w.k // 4)
    return rows[: w.n].view(torch.float16)


class DenseWeightFP8:
    """An FP16 weight [n, k] quantized to FP8 E4M3 with one scale per output row (the speculative drafter only:
    lossy), packed for seventy_dense_gemm_fp8 as [n_padded / 32, k / 64, 32 lanes, 64 bytes] (the DenseWeight
    layout, one byte per value). col_scale: FP32 [n_padded], the row scale times 2^8 (the kernel's E4M3 decoding
    gives value * 2^-8). Rows are quantized in chunks, so a large weight needs little extra memory."""

    def __init__(self, w: torch.Tensor, chunk: int = 8192):
        if w.dtype != torch.float16 or w.dim() != 2 or w.shape[1] % 64:
            raise ValueError("dense GEMM weights must be FP16 [n, k] with k a multiple of 64")
        n, k = w.shape
        n_padded = -(-n // 32) * 32
        q = torch.zeros(n_padded, k, dtype=torch.uint8, device=w.device)
        scale = torch.zeros(n_padded, dtype=torch.float32, device=w.device)
        for r in range(0, n, chunk):
            part = w[r : r + chunk].float()
            s = part.abs().amax(-1) / 448.0
            q[r : r + part.shape[0]] = (part / s.clamp(min=1e-30)[:, None]).to(torch.float8_e4m3fn).view(torch.uint8)
            scale[r : r + part.shape[0]] = s
        lanes = torch.tensor(_LANES, device=w.device)
        self.wpk = q.view(n_padded // 32, 32, k // 64, 64)[:, lanes].permute(0, 2, 1, 3).contiguous()
        self.col_scale = scale * 256.0
        self.n, self.k, self.n_padded = n, k, n_padded

    @classmethod
    def from_fp8(cls, values: torch.Tensor, row_scale: torch.Tensor) -> "DenseWeightFP8":
        """Pack FP8 E4M3 weights as stored ([n, k] bytes, uint8 or float8_e4m3fn) with one FP32 scale per row
        (W = value * row_scale): no rounding, so FP8 checkpoints keep their exact weights."""
        values = values.view(torch.uint8)
        n, k = values.shape
        if k % 64:
            raise ValueError("dense GEMM weights must have k a multiple of 64")
        n_padded = -(-n // 32) * 32
        q = torch.zeros(n_padded, k, dtype=torch.uint8, device=values.device)
        q[:n] = values
        scale = torch.zeros(n_padded, dtype=torch.float32, device=values.device)
        scale[:n] = row_scale.float().to(values.device)
        lanes = torch.tensor(_LANES, device=values.device)
        out = cls.__new__(cls)
        out.wpk = q.view(n_padded // 32, 32, k // 64, 64)[:, lanes].permute(0, 2, 1, 3).contiguous()
        out.col_scale = scale * 256.0
        out.n, out.k, out.n_padded = n, k, n_padded
        return out

    @classmethod
    def from_dense(cls, w: "DenseWeight", chunk_tiles: int = 256) -> "DenseWeightFP8":
        """The FP8 version of a packed FP16 weight (unpacked one group of tiles at a time)."""
        inv = torch.empty(32, dtype=torch.long)
        inv[torch.tensor(_LANES)] = torch.arange(32)
        inv = inv.to(w.wpk.device)
        tiles = w.n_padded // 32
        parts = []
        for t in range(0, tiles, chunk_tiles):
            blk = w.wpk[t : t + chunk_tiles].permute(0, 2, 1, 3)[:, inv]
            parts.append(cls(blk.reshape(-1, w.k)))
        out = cls.__new__(cls)
        out.wpk = torch.cat([p.wpk for p in parts])
        out.col_scale = torch.cat([p.col_scale for p in parts])
        out.n, out.k, out.n_padded = w.n, w.k, w.n_padded
        return out

    def dequantize(self) -> torch.Tensor:
        """FP32 [n, k] of the quantized values (for tests)."""
        inv = torch.empty(32, dtype=torch.long)
        inv[torch.tensor(_LANES)] = torch.arange(32)
        q = self.wpk.permute(0, 2, 1, 3)[:, inv.to(self.wpk.device)].reshape(self.n_padded, self.k)
        vals = q.view(torch.float8_e4m3fn).float() * (self.col_scale / 256.0)[:, None]
        return vals[: self.n]

    def scaled_fp16(self) -> torch.Tensor:
        """FP16 [n, k] of the E4M3 values times 2^-8, as the GEMM decodes them (exact): times col_scale per row it is
        the weight. Prefill multiplies with it in FP32 and applies col_scale after (no rounding of the weight)."""
        inv = torch.empty(32, dtype=torch.long)
        inv[torch.tensor(_LANES)] = torch.arange(32)
        q = self.wpk.permute(0, 2, 1, 3)[:, inv.to(self.wpk.device)].reshape(self.n_padded, self.k)[: self.n]
        return q.view(torch.float8_e4m3fn).to(torch.float16) * (2.0 ** -8)


_COUNTERS: dict = {}


def _tile_counters(device: torch.device, tiles: int) -> torch.Tensor:
    """The per-tile counters of seventy_dense_gemm_fp8_wk on a device: zero between calls, shared by all calls on
    the device (they run one after another on one stream)."""
    if tiles > 1 << 16:
        raise ValueError(f"dense_gemm_fp8_wk: {tiles} column tiles, at most {1 << 16}")
    c = _COUNTERS.get(device)
    if c is None:
        c = _COUNTERS[device] = torch.zeros(1 << 16, dtype=torch.int32, device=device)
    return c


ROW_INVARIANT = os.environ.get("SEVENTY_ROW_INVARIANT", "0") == "1"
"""Row-invariant mode (SEVENTY_ROW_INVARIANT=1, --repeatable; also --exact-drafts, see EXACT_ATTENTION): each row of
a decode or verify step gets the same bits in a step of any number of rows and sequences, so that plain steps and
verify steps (and batches of other sizes) give the same tokens. The kernels give this for steps of 1 to
ROW_INVARIANT_ROWS rows; the engine runs a decode step of more rows in parts of at most that many
(seventy.engine.engine.step_parts). dense_gemm and dense_gemm_seg take the launch shape of 16 rows up to 64 rows, the
FP8 block GEMM the configuration of 8 rows (latent_moe.fp8_block_config), the attention of the Qwen3.5 family
canon_attention and heads of 128 attention_hd.decode_tokens (each token as a plain step;
SEVENTY_HD_ROW_INVARIANT=ranges: decode_canon), the Inkling 2 message gates the fused kernels up to 64 tokens; a
prefill step holds the prompt of one request (Scheduler single_prefill). The drafters run the default shapes
(row_variant): their bits change only which drafts they propose. Two sets of launches, by PROMPT_DEFAULT:
- --repeatable (PROMPT_DEFAULT off): the launches with the least time at 1 to 64 rows that give each row one set of
  bits: nvfp4_gemm_rows for every k, row-major 16-bit weights and FP32 routers on cuBLAS with ROW_INVARIANT_ROWS rows
  (pad_rows), the Q8_0 hyper-connections on hc_down_q8_mma / hc_up_q8_mma, the GDP decode kernel ROW_INVARIANT_SPLITS,
  Inkling 2 attention the canon form (inkling.CANON_RANGES). These bits can differ from those of the default settings.
- --exact-drafts (PROMPT_DEFAULT on): each row gets the bits of a decode step of one sequence at the default
  settings: row-major 16-bit weights and FP32 routers on dense_rows in launches of DENSE_ROWS_LAUNCH rows
  (dense_rows_parts), NVFP4 with k below 512 in launches of 8 rows, the Q8_0 hyper-connections on the fused kernels,
  the GDP decode kernel the split count of one sequence, Inkling 2 attention the token form (inkling.token_attention).
Off by default: it costs speed at some shapes."""


ROW_INVARIANT_ROWS = 64
"""Most rows of a step that the row-invariant mode covers (ROW_INVARIANT)."""
EXACT_ATTENTION = False
"""--exact-drafts (EngineConfig.exact_drafts), set in every rank. Decode and verify steps of one sequence take the
attention of the row-invariant mode (invariant_attention): canon_attention for the full attention of the Qwen3.5
family, attention_hd's ROW_INVARIANT_ATTENTION for heads of 128, inkling.CANON_RANGES for Inkling 2. Their default
attention splits the keys by the step, so a verify row can get other bits than its plain row; with this setting a
drafter keeps the tokens of one stream on those models too. For a model that the row-invariant mode covers, the engine
also sets ROW_INVARIANT with PROMPT_DEFAULT (several streams). Off by default: slower at some contexts
(canon_ranges) and with several streams."""
PROMPT_DEFAULT = False
"""Prompt steps take the default launches (prompt_launches) also in the row-invariant mode: set with --exact-drafts.
The decode and verify steps then give each row the bits of a decode step of one sequence at the default settings
(ROW_INVARIANT), and a prompt step (the chunk of one request, Scheduler single_prefill) the bits of the same chunk at
the default settings, so a request gets the tokens that it gets alone at the default settings."""


@contextlib.contextmanager
def prompt_launches():
    """The launches of a prompt step: those of the default settings inside with PROMPT_DEFAULT (row_variant), else
    unchanged."""
    if not PROMPT_DEFAULT:
        yield
        return
    with row_variant():
        yield


def invariant_attention(seqs: int = 1) -> bool:
    """Whether a decode or verify step of seqs sequences takes the row-invariant attention: in the row-invariant mode
    (ROW_INVARIANT) always, with EXACT_ATTENTION for one sequence (with several streams --exact-drafts sets
    ROW_INVARIANT where the mode covers the model). Both off inside row_variant."""
    return ROW_INVARIANT or (EXACT_ATTENTION and seqs <= 1)


def pad_rows(x: torch.Tensor) -> torch.Tensor:
    """x [m, k] for a cuBLAS product: in the row-invariant mode (ROW_INVARIANT), on the GPU, with 0 < m <=
    ROW_INVARIANT_ROWS, the same rows and zeros up to ROW_INVARIANT_ROWS rows, so that every step takes the product of
    one shape (cuBLAS chooses its kernel, and with it the order of a row's sums, from the shape); else x. The caller
    keeps the first m rows of the product."""
    m = x.shape[0]
    if not (ROW_INVARIANT and x.is_cuda and 0 < m <= ROW_INVARIANT_ROWS) or m == ROW_INVARIANT_ROWS:
        return x
    out = torch.zeros(ROW_INVARIANT_ROWS, *x.shape[1:], dtype=x.dtype, device=x.device)
    out[:m] = x
    return out


DENSE_ROWS = 8
"""Most rows of the products that take dense_rows at the default settings: the rows of a speculative verify step of
one sequence (DFlash2 and DSpark blocks of 8, MTP drafts plus the anchor). cuBLAS is faster above."""
DENSE_ROWS_LAUNCH = 16
"""Most rows of one dense_rows launch (the row-invariant mode runs more rows in launches of this many,
dense_rows_parts: one V100, Qwen4 and Qwen3.8-27B shapes, 0.62 to 0.95 of the time of launches of 8 rows)."""


def dense_rows_fits(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether dense_rows takes x [m, k] times the row-major weight w [n, k]: x FP16 and w FP16 or FP32 on the same
    GPU, 1 <= m <= DENSE_ROWS_LAUNCH, k a multiple of 8, w contiguous, x with unit column stride and a row stride
    that is a multiple of 8, both 16-byte aligned (dense_rows_parts: more rows in launches of DENSE_ROWS_LAUNCH)."""
    if not (x.is_cuda and w.is_cuda and x.dtype == torch.float16 and w.dtype in (torch.float16, torch.float32)):
        return False
    if x.dim() != 2 or w.dim() != 2 or x.device != w.device:
        return False
    m, k = x.shape
    ldx = x.stride(0) if m > 1 else k
    return (0 < m <= DENSE_ROWS_LAUNCH and w.shape[1] == k and k % 8 == 0 and w.is_contiguous() and x.stride(1) == 1
            and ldx % 8 == 0 and x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0)


def dense_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """x [m, k] times w^T for a row-major weight w [n, k] and 1 <= m <= DENSE_ROWS_LAUNCH rows (dense_rows_fits), FP32
    sums (seventy_dense_rows): an FP16 weight gives FP16 out [m, n], an FP32 weight (an FP32 MoE router) FP32 out with
    the sums of x.float() @ w.T. out: a tensor of that dtype with unit column stride to write into. The order of each
    output's sums follows k alone, so each row gets the same bits in a launch of any number of rows: a plain decode
    step and a speculative verify step of one sequence give a row the same product (cuBLAS takes another kernel for 1
    and for 8 rows, so its rows differ in the last bits)."""
    if not dense_rows_fits(x, w):
        raise ValueError("dense_rows takes FP16 x [1..16, k] and a contiguous FP16 or FP32 weight [n, k] on one GPU, "
                         "k % 8 == 0")
    m, k = x.shape
    n = w.shape[0]
    if out is None:
        out = torch.empty(m, n, dtype=w.dtype, device=x.device)
    elif out.shape != (m, n) or out.dtype != w.dtype or out.stride(1) != 1:
        raise ValueError(f"dense_rows: out must be {w.dtype} [m, n] with unit column stride")
    ldx = x.stride(0) if m > 1 else k
    ldo = out.stride(0) if m > 1 else n
    check("dense_rows", lib().seventy_dense_rows(out.data_ptr(), ldo, x.data_ptr(), ldx, w.data_ptr(),
                                                 int(w.dtype == torch.float32), m, n, k, _stream(x)))
    return out


def dense_rows_parts(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor | None:
    """dense_rows of x [m, k] for 1 to DENSE_ROWS rows, and in the row-invariant mode with PROMPT_DEFAULT
    (--exact-drafts) for up to ROW_INVARIANT_ROWS rows in launches of DENSE_ROWS_LAUNCH rows: each row gets the bits
    of a 1-row product at the default settings (a decode step of one sequence). None in the row-invariant mode
    without PROMPT_DEFAULT (--repeatable: the caller's cuBLAS product of ROW_INVARIANT_ROWS rows, pad_rows, which is up
    to 3.8 times faster from 24 rows on) and when dense_rows does not take x and w (a contiguous copy of x is tried
    first). out: as dense_rows."""
    m = x.shape[0]
    if ROW_INVARIANT and not PROMPT_DEFAULT:
        return None
    if not 0 < m <= (ROW_INVARIANT_ROWS if ROW_INVARIANT else DENSE_ROWS):
        return None
    head = x[:DENSE_ROWS_LAUNCH]
    if not dense_rows_fits(head, w):
        x = x.contiguous()
        head = x[:DENSE_ROWS_LAUNCH]
        if not dense_rows_fits(head, w):
            return None
    if m <= DENSE_ROWS_LAUNCH:
        return dense_rows(x, w, out=out)
    if out is None:
        out = torch.empty(m, w.shape[0], dtype=w.dtype, device=x.device)
    for r in range(0, m, DENSE_ROWS_LAUNCH):
        dense_rows(x[r : r + DENSE_ROWS_LAUNCH], w, out=out[r : r + DENSE_ROWS_LAUNCH])
    return out


def router_rows(x: torch.Tensor, router: torch.Tensor) -> torch.Tensor | None:
    """Router logits FP32 [m, E] of FP16 x [m, H] and an FP32 router [E, H] on dense_rows (dense_rows_parts: 1 to
    DENSE_ROWS rows, with PROMPT_DEFAULT up to ROW_INVARIANT_ROWS; a decode or verify step: each row with the bits it
    gets alone); in the row-invariant mode without PROMPT_DEFAULT (--repeatable) cuBLAS FP32 on x padded to
    ROW_INVARIANT_ROWS rows (pad_rows; up to 1.9 times faster than dense_rows from 48 rows on); else None (the
    caller's product)."""
    if router.dtype != torch.float32 or not x.is_cuda:
        return None
    if ROW_INVARIANT and not PROMPT_DEFAULT and 0 < x.shape[0] <= ROW_INVARIANT_ROWS:
        return (pad_rows(x).float() @ router.T)[: x.shape[0]]
    return dense_rows_parts(x, router)


def by_token_count(fn, q: torch.Tensor, qkv: torch.Tensor, block_tables: torch.Tensor, query_start: list[int],
                   context_lens_t: torch.Tensor, width: int) -> torch.Tensor:
    """The attention [T, width] of a step whose sequences have other numbers of new tokens (a host verify step), for
    attention kernels of the row-invariant mode that take the same number n for every sequence: for each n, its
    sequences' rows gathered, fn(q, qkv, block_tables, query_start_t, context_lens_t, n), the rows put back. The
    kernels give a row the same bits in a step of any sequences, so the result is that of one step."""
    out = torch.empty(q.shape[0], width, dtype=torch.float16, device=q.device)
    groups: dict[int, list[int]] = {}
    for b in range(len(query_start) - 1):
        groups.setdefault(query_start[b + 1] - query_start[b], []).append(b)
    for n, seqs in groups.items():
        if n == 0:
            continue
        rows = torch.tensor([query_start[b] + j for b in seqs for j in range(n)], device=q.device)
        idx = torch.tensor(seqs, device=q.device)
        starts = torch.arange(len(seqs) + 1, dtype=torch.int32, device=q.device) * n
        out[rows] = fn(q[rows], qkv[rows], block_tables[idx].contiguous(), starts,
                       context_lens_t[idx].contiguous(), n)
    return out


@contextlib.contextmanager
def row_variant():
    """The default launch shapes inside, also in the row-invariant mode (ROW_INVARIANT and EXACT_ATTENTION off for the
    block). For the drafters: their bits change which drafts they propose, never the tokens of greedy and seeded rows
    (acceptance takes the target's token: seventy.engine.noise)."""
    global ROW_INVARIANT, EXACT_ATTENTION
    saved, ROW_INVARIANT = ROW_INVARIANT, False
    exact, EXACT_ATTENTION = EXACT_ATTENTION, False
    try:
        yield
    finally:
        ROW_INVARIANT, EXACT_ATTENTION = saved, exact


def fp8_wk_config(m: int, tiles: int, ksteps: int) -> tuple[int, int] | None:
    """(warps per block, k splits) for seventy_dense_gemm_fp8_wk, or None where the block-staged kernel
    (seventy_dense_gemm_fp8) is faster: from 32 rows up on wide weights, where the warp-split kernel reads the
    activations once per 32-column tile."""
    if m > 16 and (ksteps >= 200 or tiles >= 1000 or (m > 32 and tiles >= 200)):
        return None
    if tiles <= 64 and m > 16 and ksteps >= 12:
        return 4, 3
    return (8 if tiles <= 100 else 4 if tiles <= 200 else 2), 1


def dense_wk_splits(m: int, w: "DenseWeight | DenseWeightFP8") -> int | None:
    """The k splits of dense_gemm's warp-split path (seventy_dense_gemm_wk with 4 warps) for m rows and the weight w,
    or None when dense_gemm takes another kernel. FP16 weights of fewer than 100 column tiles (3200 columns) with at
    most 64 rows take it: 4 warps per 32-column tile and k split over about 80 / tiles blocks (at most k / 256), the
    last block of a tile adding the partials, no reduce kernel; the split follows the weight only, so each row's sums
    are the same for any number of rows."""
    tiles = w.n_padded // 32
    if not (not isinstance(w, DenseWeightFP8) and 0 < m <= 64 and tiles < 100 and w.k // 64 >= 4
            and getattr(w, "counters", None) is not None):
        return None
    return max(1, min(round(80 / tiles), (w.k // 64) // 4))


def dense_gemm_group(parts: list[tuple]) -> list[torch.Tensor]:
    """Up to four dense_gemm products in one launch (seventy_dense_gemm_wk_group). parts: (x FP16 [m, k], DenseWeight,
    out_fp32, row_scale FP32 [m] or None) with the same m, each on dense_gemm's warp-split path (dense_wk_splits).
    Returns the outputs, each with the same bits as dense_gemm(x, w, out_fp32, row_scale)."""
    if not 0 < len(parts) <= 4:
        raise ValueError("dense_gemm_group: 1 to 4 products")
    m = parts[0][0].shape[0]
    plans = []
    for x, w, out_fp32, row_scale in parts:
        _expect(x, "x", torch.float16)
        splits = dense_wk_splits(m, w)
        if x.shape != (m, w.k) or not x.is_contiguous() or splits is None or w.counters.device != x.device:
            raise ValueError("dense_gemm_group: each product needs a contiguous x [m, k] on the warp-split path")
        if row_scale is not None:
            _expect(row_scale, "row_scale", torch.float32)
        need = lib().seventy_dense_gemm_wk_workspace(m, w.n_padded, splits)
        plans.append((splits, -(-need // 16) * 4))
    device = parts[0][0].device
    total = sum(words for _, words in plans)
    ws = torch.empty(total + 1, dtype=torch.float32, device=device) if total else None
    values, outs, offset = [], [], 0
    for (x, w, out_fp32, row_scale), (splits, words) in zip(parts, plans):
        out = torch.empty(m, w.n, dtype=torch.float32 if out_fp32 else torch.float16, device=device)
        outs.append(out)
        part_ws = ws[offset:].data_ptr() if words else 0
        offset += words
        values += [out.data_ptr(), x.data_ptr(), w.wpk.data_ptr(),
                   row_scale.data_ptr() if row_scale is not None else 0, part_ws, w.counters.data_ptr(),
                   1 if out_fp32 else 0, w.n, w.n_padded, w.k, splits, w.n]
    table = (ctypes.c_int64 * len(values))(*values)
    check("dense_gemm_wk_group", lib().seventy_dense_gemm_wk_group(len(parts), ctypes.addressof(table), m, 4,
                                                                   _stream(parts[0][0])))
    return outs


def dense_gemm(x: torch.Tensor, w: "DenseWeight | DenseWeightFP8", out_fp32: bool = True,
               row_scale: torch.Tensor | None = None, fp8_config: tuple[int, int] | None = None,
               out: torch.Tensor | None = None) -> torch.Tensor:
    """x [m <= 64, k] (FP16) @ w^T, FP32 accumulation, times row_scale[m] (FP32) when given. FP8 weights
    (DenseWeightFP8) use seventy_dense_gemm_fp8_wk with (warps, splits) from fp8_wk_config or fp8_config. out: FP16
    weights only, a [m, n] tensor (rows may be strided, as the columns of a wider output) in the dtype of out_fp32.
    x may have strided rows (a column slice of a wider tensor): the single-pass FP16 kernel reads them in place
    (seventy_dense_gemm_x), other paths read a contiguous copy."""
    if not x.is_cuda or x.dtype != torch.float16 or x.dim() != 2:
        raise ValueError("dense_gemm: x must be a 2-D FP16 CUDA tensor")
    m, k = x.shape
    x_ld = x.stride(0) if m > 1 else k
    strided = not x.is_contiguous() and x.stride(1) == 1 and x_ld >= k and x_ld % 8 == 0 and x.data_ptr() % 16 == 0
    if not x.is_contiguous() and not strided:
        x = x.contiguous()
    if k != w.k:
        raise ValueError(f"x has k = {k}, the weight has k = {w.k}")
    if row_scale is not None:
        _expect(row_scale, "row_scale", torch.float32)
    tiles = w.n_padded // 32
    counters = getattr(w, "counters", None)
    splits = dense_wk_splits(m, w)
    mc = 16 if ROW_INVARIANT and m <= 64 else m
    if strided and (splits is not None or isinstance(w, DenseWeightFP8)):
        x, strided = x.contiguous(), False
    if splits is not None and counters.device == x.device:
        if out is not None and (out.stride(1) != 1 or tuple(out.shape) != (m, w.n)
                                or out.dtype != (torch.float32 if out_fp32 else torch.float16)):
            raise ValueError("dense_gemm: out must be [m, n] with unit column stride, in the output dtype")
        out = out if out is not None else torch.empty(m, w.n, dtype=torch.float32 if out_fp32 else torch.float16,
                                                      device=x.device)
        need = lib().seventy_dense_gemm_wk_workspace(m, w.n_padded, splits)
        ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=x.device) if need else None
        check("dense_gemm_wk", lib().seventy_dense_gemm_wk(
            out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(), w.wpk.data_ptr(), m, w.n, w.n_padded, k, splits, 4,
            ws.data_ptr() if ws is not None else None, need, counters.data_ptr(),
            row_scale.data_ptr() if row_scale is not None else None, out.stride(0), _stream(x)))
        return out
    small = mc <= 16
    warps = 8 if small else 4
    splits = max(1, min(round((1088 if small else 900) / tiles), max(1, (k // 64) // (4 if small else 8))))
    if not isinstance(w, DenseWeightFP8) and tiles >= 100 and k // 64 >= 8:
        splits = 1
        if tiles >= 1000:
            warps = 8 if small else 2
        elif mc > 32 and tiles >= 200:
            splits = max(1, min(round(900 / tiles), max(1, (k // 64) // 8)))
        else:
            warps = 2 if small or tiles >= 200 else 4
    if out is not None and (isinstance(w, DenseWeightFP8) or out.stride(1) != 1 or tuple(out.shape) != (m, w.n)
                            or out.dtype != (torch.float32 if out_fp32 else torch.float16)):
        raise ValueError("dense_gemm: out must be [m, n] with unit column stride, in the output dtype, FP16 weights")
    out = out if out is not None else torch.empty(m, w.n, dtype=torch.float32 if out_fp32 else torch.float16,
                                                  device=x.device)
    rs = row_scale.data_ptr() if row_scale is not None else None
    wk = fp8_config or (fp8_wk_config(mc, tiles, k // 64) if isinstance(w, DenseWeightFP8) else None)
    if isinstance(w, DenseWeightFP8) and wk is not None:
        warps, splits = wk
        need = lib().seventy_dense_gemm_fp8_wk_workspace(m, w.n_padded, splits)
        ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=x.device) if need else None
        code = lib().seventy_dense_gemm_fp8_wk(out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(), w.wpk.data_ptr(),
                                               w.col_scale.data_ptr(), m, w.n, w.n_padded, k, splits, warps,
                                               ws.data_ptr() if ws is not None else None, need,
                                               _tile_counters(x.device, tiles).data_ptr(), rs, _stream(x))
        check("dense_gemm_fp8_wk", code)
        return out
    need = lib().seventy_dense_gemm_workspace(m, w.n_padded, splits)
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=x.device) if need else None
    wsp = ws.data_ptr() if ws is not None else None
    if isinstance(w, DenseWeightFP8):
        code = lib().seventy_dense_gemm_fp8(out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(), w.wpk.data_ptr(),
                                            w.col_scale.data_ptr(), m, w.n, w.n_padded, k, splits, warps, wsp, need,
                                            rs, _stream(x))
        check("dense_gemm_fp8", code)
        return out
    if strided:
        code = lib().seventy_dense_gemm_x(out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(), x_ld, w.wpk.data_ptr(), m,
                                          w.n, w.n_padded, k, splits, warps, wsp, need, rs, out.stride(0), _stream(x))
        check("dense_gemm_x", code)
        return out
    code = lib().seventy_dense_gemm(out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(), w.wpk.data_ptr(), m, w.n,
                                    w.n_padded, k, splits, warps, wsp, need, rs, out.stride(0), _stream(x))
    check("dense_gemm", code)
    return out


def top_merge(parts: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(argmax int64 [rows], values FP32 [rows, k], ids int64 [rows, k]) of the shards' top-k candidates after their
    all-gather, in one launch (seventy_top_merge): parts FP32 [size, rows, 2 k], each rank's k values and then its k
    ids (int32 bits). The same order and values as topk over the concatenated candidates (size * k <= 256)."""
    _expect(parts, "parts", torch.float32)
    size, rows, width = parts.shape
    if width != 2 * k or size * k > 256:
        raise ValueError("top_merge: parts must be [size, rows, 2 k] with size * k <= 256")
    argmax = torch.empty(rows, dtype=torch.int64, device=parts.device)
    values = torch.empty(rows, k, dtype=torch.float32, device=parts.device)
    ids = torch.empty(rows, k, dtype=torch.int64, device=parts.device)
    check("top_merge", lib().seventy_top_merge(argmax.data_ptr(), values.data_ptr(), ids.data_ptr(), parts.data_ptr(),
                                               size, rows, k, _stream(parts)))
    return argmax, values, ids


def argmax_rows(x: torch.Tensor, id_offset: int = 0) -> torch.Tensor:
    """FP32 [rows, 2] of FP16 rows x [rows, n] (n % 8 == 0, unit column stride) in one launch (seventy_argmax_rows):
    each row's largest value in FP32 and its id id_offset + column as int32 bits. The same value and id as topk with
    k = 1 on x.float() (value descending, then id ascending)."""
    rows, n = x.shape
    if not x.is_cuda or x.dtype != torch.float16 or x.stride(1) != 1 or n % 8 or x.stride(0) % 8:
        raise ValueError("argmax_rows takes CUDA FP16 rows of a multiple of 8 values with unit column stride")
    out = torch.empty(rows, 2, dtype=torch.float32, device=x.device)
    check("argmax_rows", lib().seventy_argmax_rows(out.data_ptr(), x.data_ptr(), x.stride(0), rows, n, id_offset,
                                                   _stream(x)))
    return out


def embed_rows(ids: torch.Tensor, table: torch.Tensor, v0: int = 0, v1: int | None = None) -> torch.Tensor:
    """FP16 rows [T, dim] of an embedding table [rows, dim] (FP16, contiguous) for int64 token ids [T] in one launch
    (seventy_embed_rows): table[id - v0] for ids in [v0, v1) (v1 default v0 + rows), else that clamped row times 0,
    as the vocabulary-parallel gather of Qwen35TextModel.embed_tokens before its all-reduce."""
    _expect(table, "table", torch.float16)
    if ids.dtype != torch.int64 or ids.dim() != 1 or table.dim() != 2:
        raise ValueError("embed_rows: int64 ids [T] and a table [rows, dim]")
    v1 = v0 + table.shape[0] if v1 is None else v1
    ids = ids.contiguous()
    out = torch.empty(ids.shape[0], table.shape[1], dtype=torch.float16, device=table.device)
    if not ids.shape[0]:
        return out
    check("embed_rows", lib().seventy_embed_rows(out.data_ptr(), ids.data_ptr(), table.data_ptr(), v0, v1,
                                                 ids.shape[0], table.shape[1], _stream(table)))
    return out


HADAMARD_BLOCKS = (256, 8192)
"""The block sizes (powers of two) that seventy_hadamard_rows takes; hadamard_rows computes other sizes, rows on the
CPU and other dtypes in PyTorch."""


def hadamard_rows(x: torch.Tensor, block: int, signs: torch.Tensor | None = None, after: bool = False,
                  out: torch.Tensor | None = None) -> torch.Tensor:
    """The block Walsh-Hadamard transform of the rows of x [..., width] (width a multiple of block, a power of two):
    on each run of block values v, H (s v), or with after s (H v); H the normalized Sylvester-Walsh-Hadamard matrix
    (entry (r, c) = (-1)^popcount(r & c) / sqrt(block)), s the signs [width] (+1 or -1; None: all +1). The input of a
    weight with a Hadamard rotation (gguf.Rotation, prism.hadamard) and, with after, the rows of its latent embedding
    table. FP16 rows on the GPU: seventy_hadamard_rows (FP32 sums), into out when given (out may be x); else PyTorch in
    FP32, the result in x's dtype."""
    width = x.shape[-1]
    if block < 2 or block & (block - 1) or width % block:
        raise ValueError(f"hadamard_rows: block {block} must be a power of two that divides the width {width}")
    lo, hi = HADAMARD_BLOCKS
    rows = x.reshape(-1, width) if x.dim() != 2 else x
    fast = (rows.is_cuda and rows.dtype == torch.float16 and lo <= block <= hi and rows.stride(-1) == 1
            and rows.stride(0) % 8 == 0 and rows.data_ptr() % 16 == 0
            and (signs is None or (signs.dtype == torch.float16 and signs.is_contiguous()
                                   and signs.data_ptr() % 16 == 0)))
    if fast:
        dst = (out.reshape(-1, width) if out is not None
               else torch.empty_like(rows, memory_format=torch.contiguous_format))
        if dst.stride(-1) != 1 or dst.stride(0) % 8 or dst.data_ptr() % 16:
            fast = False
    if not fast:
        y = rows.float()
        if signs is not None and not after:
            y = y * signs.float()
        n = y.shape[0]
        h = 1
        while h < block:
            v = y.reshape(n, width // (2 * h), 2, h)
            y = torch.stack((v[:, :, 0] + v[:, :, 1], v[:, :, 0] - v[:, :, 1]), dim=2).reshape(n, width)
            h *= 2
        y = y * (1.0 / math.sqrt(block))
        if signs is not None and after:
            y = y * signs.float()
        y = y.to(x.dtype).reshape(x.shape)
        return out.copy_(y) if out is not None else y
    check("hadamard_rows", lib().seventy_hadamard_rows(
        dst.data_ptr(), dst.stride(0), rows.data_ptr(), rows.stride(0),
        signs.data_ptr() if signs is not None else None, rows.shape[0], width, block, int(after), _stream(rows)))
    return out if out is not None else dst.reshape(x.shape)


def step_rows(starts: torch.Tensor, delta: torch.Tensor, tables: torch.Tensor, block_size: int, rows: int,
              slots: torch.Tensor, scratch_block: int) -> tuple[torch.Tensor, ...]:
    """The device inputs of a step of `rows` consecutive rows per sequence from int64 starts [b] in one launch
    (seventy_step_rows): (kv slots int32 [b * rows], positions int64 [3, b * rows] (plus int64 delta [b]),
    context lengths int32 [b] (= starts), state slots int32 [b] (int64 slots [b]), logit rows int64 [b * rows],
    query starts int32 [b + 1]). tables: int32 [b, width]; a row past a table's width writes to scratch_block."""
    for t, name in ((starts, "starts"), (delta, "delta"), (slots, "slots")):
        if t.dtype != torch.int64 or t.dim() != 1 or not t.is_contiguous():
            raise ValueError(f"step_rows: {name} must be a contiguous int64 [b]")
    if tables.dtype != torch.int32 or tables.dim() != 2 or not tables.is_contiguous():
        raise ValueError("step_rows: tables must be a contiguous int32 [b, width]")
    b, dev = starts.shape[0], starts.device
    n = b * rows
    kv = torch.empty(n, dtype=torch.int32, device=dev)
    positions = torch.empty(3, n, dtype=torch.int64, device=dev)
    context = torch.empty(b, dtype=torch.int32, device=dev)
    slots_out = torch.empty(b, dtype=torch.int32, device=dev)
    logit_rows = torch.empty(n, dtype=torch.int64, device=dev)
    query_start = torch.empty(b + 1, dtype=torch.int32, device=dev)
    check("step_rows", lib().seventy_step_rows(
        starts.data_ptr(), delta.data_ptr(), tables.data_ptr(), tables.shape[1], block_size, scratch_block,
        slots.data_ptr(), b, rows, kv.data_ptr(), positions.data_ptr(), context.data_ptr(), slots_out.data_ptr(),
        logit_rows.data_ptr(), query_start.data_ptr(), _stream(starts)))
    return kv, positions, context, slots_out, logit_rows, query_start


def drafter_norm(x: torch.Tensor, weight: torch.Tensor, eps: float,
                 residual: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """RMS norm of x (+ residual, FP32) with an FP32 weight: (FP16 output, the new FP32 residual or None)."""
    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError("drafter_norm takes FP16 or FP32 input")
    x = x.contiguous()
    rows, dim = x.shape
    out = torch.empty(rows, dim, dtype=torch.float16, device=x.device)
    res_out = torch.empty(rows, dim, dtype=torch.float32, device=x.device) if residual is not None else None
    if residual is not None:
        _expect(residual, "residual", torch.float32)
    code = lib().seventy_drafter_norm(out.data_ptr(), res_out.data_ptr() if res_out is not None else None,
                                      x.data_ptr(), 1 if x.dtype == torch.float32 else 0,
                                      residual.data_ptr() if residual is not None else None, weight.data_ptr(),
                                      rows, dim, eps, _stream(x))
    check("drafter_norm", code)
    return out, res_out


def drafter_conv(x: torch.Tensor, base: torch.Tensor, delta: torch.Tensor, group_size: int, block: int,
                 out_fp32: bool) -> torch.Tensor:
    """The two-tap grouped convolution (csrc/drafter.cu). base: FP32 [2, channels]; delta: FP32 [rows, 2, groups]
    (a row-strided view is fine)."""
    x = x.contiguous()
    rows, channels = x.shape
    groups = delta.shape[-1]
    if delta.stride(-1) != 1 or delta.stride(-2) != groups or delta.dtype != torch.float32:
        raise ValueError("delta must be FP32 [rows, 2, groups] with contiguous groups")
    base = base.contiguous()
    out = torch.empty(rows, channels, dtype=torch.float32 if out_fp32 else torch.float16, device=x.device)
    code = lib().seventy_drafter_conv(out.data_ptr(), 1 if out_fp32 else 0, x.data_ptr(),
                                      1 if x.dtype == torch.float32 else 0, base.data_ptr(), delta.data_ptr(),
                                      delta.stride(0), rows, groups, group_size, block, _stream(x))
    check("drafter_conv", code)
    return out


def drafter_qk(q: torch.Tensor | None, kv: torch.Tensor, q_norm: torch.Tensor | None, k_norm: torch.Tensor,
               positions: torch.Tensor, slots: torch.Tensor, inv_freq: torch.Tensor, k_ring: torch.Tensor,
               v_ring: torch.Tensor, heads: int, kv_heads: int, eps: float) -> torch.Tensor | None:
    """Norm and rotary for the query heads (returned, FP16 [rows, heads, 128]) and the key heads, and K and V into
    the layer's rings [slots, ring, kv_heads, 128] at position % ring. q: FP32 [rows, heads * 128]; kv: FP32
    [rows, 2 * kv_heads * 128]; both may be row-strided views."""
    rows = kv.shape[0]
    d = 128
    ring = k_ring.shape[1]
    if kv.stride(-1) != 1 or (q is not None and q.stride(-1) != 1):
        raise ValueError("q and kv rows must be contiguous")
    positions = positions.to(torch.int64).contiguous()
    slots = slots.to(torch.int64).contiguous()
    q_out = torch.empty(rows, heads, d, dtype=torch.float16, device=kv.device) if q is not None else None
    code = lib().seventy_drafter_qk(q_out.data_ptr() if q_out is not None else None, k_ring.data_ptr(),
                                    v_ring.data_ptr(), q.data_ptr() if q is not None else None,
                                    q.stride(0) if q is not None else 0, kv.data_ptr(), kv.stride(0),
                                    q_norm.data_ptr() if q_norm is not None else None, k_norm.data_ptr(),
                                    positions.data_ptr(), slots.data_ptr(), inv_freq.data_ptr(), rows,
                                    heads if q is not None else 0, kv_heads, d, ring, eps, _stream(kv))
    check("drafter_qk", code)
    return q_out


def drafter_attention(q: torch.Tensor, k_ring: torch.Tensor, v_ring: torch.Tensor, slots: torch.Tensor,
                      starts: torch.Tensor, block: int, window: int, scale: float,
                      per_block: bool = False) -> torch.Tensor:
    """Block attention of the drafter over its rings: q FP16 [seqs * block, heads, 128] -> FP16
    [seqs * block, heads * 128]. Row t of a block at start sees the block and the context from start + t - window + 1
    on (each row its own window), or with per_block the window positions before the block (every row the same:
    seventy_drafter_attention_step with row_step 0)."""
    _expect(q, "q", torch.float16)
    rows, heads, d = q.shape
    seqs = rows // block
    kv_heads, ring = k_ring.shape[2], k_ring.shape[1]
    slots = slots.to(torch.int64).contiguous()
    starts = starts.to(torch.int64).contiguous()
    span = window + 1 if per_block else window
    groups = lib().seventy_drafter_attention_groups(heads, kv_heads, block)
    splits = lib().seventy_drafter_attention_splits(seqs, groups, block, span)
    need = lib().seventy_drafter_attention_workspace(seqs, groups, splits)
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=q.device)
    out = torch.empty(rows, heads * d, dtype=torch.float16, device=q.device)
    code = lib().seventy_drafter_attention_step(out.data_ptr(), q.data_ptr(), k_ring.data_ptr(), v_ring.data_ptr(),
                                                slots.data_ptr(), starts.data_ptr(), seqs, heads, kv_heads, d, block,
                                                span, ring, scale, 0 if per_block else 1, ws.data_ptr(), need,
                                                _stream(q))
    check("drafter_attention", code)
    return out


def silu_mul_scale(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """silu(gate) * up of FP32 [rows, 2 * inter], scaled per row into the FP16 range: (FP16 [rows, inter], FP32
    scale [rows])."""
    _expect(gate_up, "gate_up", torch.float32)
    gate_up = gate_up.contiguous()
    rows, two = gate_up.shape
    out = torch.empty(rows, two // 2, dtype=torch.float16, device=gate_up.device)
    scale = torch.empty(rows, dtype=torch.float32, device=gate_up.device)
    check("silu_mul_scale", lib().seventy_silu_mul_scale(out.data_ptr(), scale.data_ptr(), gate_up.data_ptr(), rows,
                                                         two // 2, _stream(gate_up)))
    return out, scale


def loop_mix_norm(x: torch.Tensor, scale: torch.Tensor, gain: torch.Tensor, delta: torch.Tensor,
                  weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The mixer of a loop adapter in one launch: s = x * scale + gain * delta (FP32 math, rounded to FP16) and its RMS
    norm with weight. FP16 x [rows, dim]; FP32 scale, gain and weight [dim]; FP32 delta [rows, dim] (rows may be
    strided). Returns (norm, s) (seventy_loop_mix_norm)."""
    _expect(x, "x", torch.float16)
    for t, name in ((scale, "scale"), (gain, "gain"), (weight, "weight")):
        _expect(t, name, torch.float32)
    rows, dim = x.shape
    if any(t.numel() != dim for t in (scale, gain, weight)):
        raise ValueError("loop_mix_norm: scale, gain and weight need one value per column")
    if not delta.is_cuda or delta.dtype != torch.float32 or tuple(delta.shape) != (rows, dim) or delta.stride(1) != 1:
        raise ValueError("loop_mix_norm: delta must be FP32 [rows, dim] with contiguous rows on the GPU")
    out, s = torch.empty_like(x), torch.empty_like(x)
    check("loop_mix_norm", lib().seventy_loop_mix_norm(out.data_ptr(), s.data_ptr(), x.data_ptr(), scale.data_ptr(),
                                                       gain.data_ptr(), delta.data_ptr(), delta.stride(0),
                                                       weight.data_ptr(), rows, dim, eps, _stream(x)))
    return out, s


LORA_ROWS = 64
"""Most rows of lora_add (seventy_lora_add)."""

LORA_PARTS = 8
"""Most parts of one lora_add launch."""

LORA_RANK = 256
"""Most rank of one part of lora_add."""


class LoraParts:
    """The parts of one lora_add launch, up to LORA_PARTS: (first output column, first column of u, b) each, b FP16
    [r, n] contiguous on the GPU with r a multiple of 16 up to LORA_RANK and n and the column even. Keeps b in lane
    order (lora_pack, for seventy_lora_add_lanes; the caller may drop its own b) and the host arrays of the launch
    (made once)."""

    def __init__(self, parts: list[tuple[int, int, torch.Tensor]]):
        if not 1 <= len(parts) <= LORA_PARTS:
            raise ValueError(f"lora_add takes 1 to {LORA_PARTS} parts")
        for col, r0, b in parts:
            if not b.is_cuda or b.dtype != torch.float16 or not b.is_contiguous() or b.dim() != 2:
                raise ValueError("lora_add: each b must be a contiguous FP16 CUDA matrix")
            if b.shape[0] % 16 or b.shape[0] > LORA_RANK or b.shape[1] % 2 or col % 2 or col < 0 or r0 < 0:
                raise ValueError(f"lora_add: ranks must be multiples of 16 up to {LORA_RANK}, columns and widths "
                                 "even")
        n = len(parts)
        rs = (ctypes.c_int * n)(*[b.shape[0] for _, _, b in parts])
        self.slices = lora_slices([b.shape[0] for _, _, b in parts])
        self.shapes = [tuple(b.shape) for _, _, b in parts]
        self.b = [lora_pack(b, self.slices) for _, _, b in parts]
        self.ptrs = (ctypes.c_void_p * n)(*[b.data_ptr() for b in self.b])
        self.cols = (ctypes.c_int * n)(*[col for col, _, _ in parts])
        self.ns = (ctypes.c_int * n)(*[b.shape[1] for _, _, b in parts])
        self.r0s = (ctypes.c_int * n)(*[r0 for _, r0, _ in parts])
        self.rs = rs
        self.count = n
        self.width = max(col + b.shape[1] for col, _, b in parts)
        self.rank = max(r0 + b.shape[0] for _, r0, b in parts)

    def dense(self, i: int) -> torch.Tensor:
        """b of part i as FP16 [r, n] (a new tensor, lora_unpack)."""
        return lora_unpack(self.b[i], self.slices, *self.shapes[i])

    def addmm(self, y: torch.Tensor, u: torch.Tensor) -> None:
        """y[:, col : col + n] += u[:, r0 : r0 + r] b with cuBLAS for each part in order (any number of rows)."""
        for i in range(self.count):
            col, r0, r = self.cols[i], self.r0s[i], self.rs[i]
            y[:, col : col + self.ns[i]].addmm_(u[:, r0 : r0 + r], self.dense(i))


def lora_slices(ranks: list[int]) -> int:
    """KS of a lora_add launch with these ranks (seventy_lora_slices): 16 when all are multiples of 256, 4 when all
    are multiples of 64, else 1."""
    n = len(ranks)
    return lib().seventy_lora_slices((ctypes.c_int * n)(*ranks), n)


def lora_pack(b: torch.Tensor, slices: int) -> torch.Tensor:
    """b FP16 [r, n] in the lane order of seventy_lora_add_lanes for KS = slices: FP16 [groups, r / (4 KS), 32 / KS,
    KS, 4, 2] (rank s L + 4 q + i of column pair (32 / KS) g + c at [g, q, c, s, i]), the last group padded with
    zeros."""
    r, n = b.shape
    per = 32 // slices
    groups = -(-(n // 2) // per)
    v = b.view(r, n // 2, 2)
    if groups * per != n // 2:
        v = torch.cat((v, v.new_zeros(r, groups * per - n // 2, 2)), dim=1)
    v = v.view(slices, r // (4 * slices), 4, groups, per, 2)
    return v.permute(3, 1, 4, 0, 2, 5).contiguous()


def lora_unpack(packed: torch.Tensor, slices: int, r: int, n: int) -> torch.Tensor:
    """FP16 [r, n] from lora_pack's lane order."""
    v = packed.permute(3, 1, 4, 0, 2, 5)
    return v.reshape(r, -1)[:, :n].contiguous()


def lora_add(y: torch.Tensor, u: torch.Tensor, parts: LoraParts) -> None:
    """y[:, col : col + n] += u[:, r0 : r0 + r] b in place for each part (col, r0, b) in one launch: FP16 y [rows, >=
    parts.width] and u [rows, >= parts.rank] (rows may be strided, as the columns of a wider tensor), up to LORA_ROWS
    rows (seventy_lora_add_lanes; seventy_lora_add with b in rank order when u is not 16-byte aligned or the rows or
    first ranks are not multiples of 8 values). Bit for bit the same sums either way."""
    for t, name in ((y, "y"), (u, "u")):
        if not t.is_cuda or t.dtype != torch.float16 or t.dim() != 2 or t.stride(1) != 1:
            raise ValueError(f"lora_add: {name} must be an FP16 CUDA matrix with contiguous rows")
    if y.shape[0] != u.shape[0] or y.shape[1] < parts.width or u.shape[1] < parts.rank:
        raise ValueError("lora_add: y or u is smaller than the parts")
    lanes = u.data_ptr() % 16 == 0 and u.stride(0) % 8 == 0 and all(r0 % 8 == 0 for r0 in parts.r0s)
    if lanes:
        check("lora_add", lib().seventy_lora_add_lanes(y.data_ptr(), y.stride(0), u.data_ptr(), u.stride(0),
                                                       ctypes.addressof(parts.ptrs), ctypes.addressof(parts.cols),
                                                       ctypes.addressof(parts.ns), ctypes.addressof(parts.r0s),
                                                       ctypes.addressof(parts.rs), parts.count, y.shape[0],
                                                       _stream(y)))
        return
    dense = [parts.dense(i) for i in range(parts.count)]
    ptrs = (ctypes.c_void_p * parts.count)(*[b.data_ptr() for b in dense])
    check("lora_add", lib().seventy_lora_add(y.data_ptr(), y.stride(0), u.data_ptr(), u.stride(0),
                                             ctypes.addressof(ptrs), ctypes.addressof(parts.cols),
                                             ctypes.addressof(parts.ns), ctypes.addressof(parts.r0s),
                                             ctypes.addressof(parts.rs), parts.count, y.shape[0], _stream(y)))


LORA_CHUNK = 1024
"""The values of k per chunk of seventy_lora_shrink (4 sub-chunks of 256): the sums of a row over k add per chunk,
then in chunk order."""


LORA_PART_DTYPE = np.dtype([("a", "<u8"), ("b", "<u8"), ("scale", "<f4"), ("rank", "<i4"), ("u_col", "<i4"),
                            ("y_col", "<i4"), ("n", "<i4"), ("reserved", "<i4")])
"""A part of the LoRA products as a numpy record (SeventyLoraPart of csrc/seventy.h, 40 bytes): a, the address of
FP16 A [rank, k]; b, the address of FP16 B [n, ld] with ld = rank rounded up to a multiple of 4 (lora_b_rows);
scale; the shrink writes u columns u_col .., the expand adds scale times the sums into y columns y_col ..
y_col + n - 1 (y_col and n even for FP16 y)."""

LORA_STEPS = 64
"""Most entries of a step table (mixes of one launch)."""

LORA_TILE_ROWS = 64
"""Most rows of one step entry in the split form of lora_shrink (8 tiles of 8 rows)."""

LORA_GROUPS = 256
"""Most rank groups (the sum of ceil(rank / 8) over the parts) of one mix on one projection."""


def lora_b_rows(b: torch.Tensor) -> torch.Tensor:
    """B [n, rank] as the FP16 [n, ld] rows that seventy_lora_expand reads: ld = rank rounded up to a multiple of 4, the
    extra ranks zero, on b's device."""
    n, rank = b.shape
    out = torch.zeros(n, (rank + 3) // 4 * 4, dtype=torch.float16, device=b.device)
    out[:, :rank] = b
    return out


def lora_tickets(device) -> torch.Tensor:
    """The zero ticket counters of the split form of lora_shrink (int32 [64][8][256]; the kernel sets them back to
    0)."""
    return torch.zeros(LORA_STEPS, LORA_TILE_ROWS // 8, LORA_GROUPS, dtype=torch.int32, device=device)


def _int32(t: torch.Tensor, name: str) -> None:
    if not t.is_cuda or t.dtype != torch.int32 or not t.is_contiguous():
        raise ValueError(f"lora: {name} must be a contiguous int32 CUDA tensor")


def _tables(parts: torch.Tensor, heads: torch.Tensor, steps: torch.Tensor, n_steps: int) -> None:
    if not parts.is_cuda or parts.dtype != torch.uint8:
        raise ValueError("lora: parts must be a uint8 CUDA tensor of LoraPart entries")
    _int32(heads, "heads")
    _int32(steps, "steps")
    if not 0 <= n_steps <= LORA_STEPS or steps.numel() < 4 * n_steps:
        raise ValueError(f"lora: n_steps must be 0 to {LORA_STEPS} entries of steps (int32 x 4 each)")
    if steps.data_ptr() % 16 or parts.data_ptr() % 8:
        raise ValueError("lora: steps must be 16-byte aligned (int4 entries) and parts 8-byte aligned")


def _u(u: torch.Tensor, name: str) -> None:
    if not u.is_cuda or u.dtype != torch.float32 or u.dim() != 2 or u.stride(1) != 1:
        raise ValueError(f"{name}: u must be an FP32 CUDA matrix with contiguous rows")


def _u_at(u: torch.Tensor, row0: int) -> int:
    """The address that a kernel takes as row 0 of u when u holds the rows from row0 on (row r at u[r - row0]; the
    kernel reads and writes no row outside u)."""
    if row0 < 0:
        raise ValueError("row0 must be 0 or more")
    return u.data_ptr() - row0 * u.stride(0) * u.element_size()


def lora_shrink(parts: torch.Tensor, part0: int, parts_stride: int, heads: torch.Tensor, head0: int,
                heads_stride: int, steps: torch.Tensor, n_steps: int, src: torch.Tensor, dst: torch.Tensor,
                x: torch.Tensor, u: torch.Tensor, blocks: int = 0, ws: torch.Tensor | None = None,
                tickets: torch.Tensor | None = None) -> None:
    """u[dst[t], u_col + j] = sum_k x[src[t], k] A[j, k] in FP32 for the parts of each step entry (seventy_lora_shrink):
    the parts of table index i are entries part0 + i * parts_stride + p of parts (p < heads[head0 + i *
    heads_stride].x), steps int32 [.., 4] (index, first, end, 0) per entry, x FP16 rows. ws: None (a block per unit),
    or FP32 [chunks, rows, u.stride(0)] (chunks = ceil(k / LORA_CHUNK)) with tickets (lora_tickets) for the split form
    (a block per unit and chunk; at most LORA_TILE_ROWS rows per entry); both forms give the same bits. blocks: at
    most this many blocks (0: the blocks that fit on the GPU at once); every grid gives the same bits."""
    _tables(parts, heads, steps, n_steps)
    for t, name in ((src, "src"), (dst, "dst")):
        _int32(t, name)
    _u(u, "lora_shrink")
    if x.dtype != torch.float16 or not x.is_cuda or x.dim() != 2 or x.stride(1) != 1 or x.shape[1] % 4 or \
            x.stride(0) % 4:
        raise ValueError("lora_shrink: x must be FP16 CUDA rows with a width and row stride divisible by 4")
    ws_ptr, ws_rows = None, 0
    if ws is not None:
        chunks = -(-x.shape[1] // LORA_CHUNK)
        if ws.dtype != torch.float32 or ws.dim() != 3 or ws.shape[0] < chunks or ws.shape[2] != u.stride(0) or \
                not ws.is_contiguous():
            raise ValueError("lora_shrink: ws must be a contiguous FP32 [chunks, rows, u row stride] tensor")
        if tickets is None or tickets.dtype != torch.int32 or tickets.numel() < LORA_STEPS * LORA_TILE_ROWS // 8 * \
                LORA_GROUPS:
            raise ValueError("lora_shrink: the split form needs int32 tickets (lora_tickets)")
        ws_ptr, ws_rows = ws.data_ptr(), ws.shape[1]
    check("lora_shrink", lib().seventy_lora_shrink(
        parts.data_ptr() + 40 * part0, parts_stride, heads.data_ptr() + 8 * head0, heads_stride, steps.data_ptr(),
        n_steps, src.data_ptr(), dst.data_ptr(), x.data_ptr(), x.stride(0), x.shape[1], u.data_ptr(), u.stride(0),
        ws_ptr, ws_rows, None if tickets is None else tickets.data_ptr(), blocks, _stream(u)))


class LoraGemm(ctypes.Structure):
    """The shrink of a GEMM launch (SeventyLoraGemm, seventy.h): the tables and the split shrink of lora_shrink and
    the launch's front blocks."""

    _fields_ = [("parts", ctypes.c_void_p), ("parts_stride", ctypes.c_int64), ("heads", ctypes.c_void_p),
                ("heads_stride", ctypes.c_int64), ("steps", ctypes.c_void_p), ("src", ctypes.c_void_p),
                ("dst", ctypes.c_void_p), ("x", ctypes.c_void_p), ("x_ld", ctypes.c_int64), ("u", ctypes.c_void_p),
                ("u_ld", ctypes.c_int64), ("ws", ctypes.c_void_p), ("ws_rows", ctypes.c_int64),
                ("tickets", ctypes.c_void_p), ("n_steps", ctypes.c_int32), ("k", ctypes.c_int32),
                ("shrink_blocks", ctypes.c_int32), ("reserved", ctypes.c_int32)]


def lora_gemm(parts: torch.Tensor, part0: int, parts_stride: int, heads: torch.Tensor, head0: int, heads_stride: int,
              steps: torch.Tensor, n_steps: int, rows: torch.Tensor, x: torch.Tensor, u: torch.Tensor,
              ws: torch.Tensor, tickets: torch.Tensor, shrink_blocks: int) -> LoraGemm:
    """The LoraGemm of one projection (tables as lora_shrink with src = dst = rows, the split form): x FP16 [m, k] the
    LoRA input, shrink_blocks (front blocks) 1 to 4096 (every count gives the same bits)."""
    _tables(parts, heads, steps, n_steps)
    _int32(rows, "rows")
    _u(u, "lora_gemm")
    if x.dtype != torch.float16 or not x.is_cuda or x.dim() != 2 or x.stride(1) != 1 or x.shape[1] % 4 or \
            x.stride(0) % 4:
        raise ValueError("lora_gemm: x must be FP16 CUDA rows with a width and row stride divisible by 4")
    chunks = -(-x.shape[1] // LORA_CHUNK)
    if ws.dtype != torch.float32 or ws.dim() != 3 or ws.shape[0] < chunks or ws.shape[1] < x.shape[0] or \
            ws.shape[2] != u.stride(0) or not ws.is_contiguous():
        raise ValueError("lora_gemm: ws must be a contiguous FP32 [chunks, rows, u row stride] tensor")
    if tickets.dtype != torch.int32 or tickets.numel() < LORA_STEPS * LORA_TILE_ROWS // 8 * LORA_GROUPS:
        raise ValueError("lora_gemm: tickets must be lora_tickets")
    if not 1 <= shrink_blocks <= 4096:
        raise ValueError("lora_gemm: shrink_blocks must be 1 to 4096")
    return LoraGemm(parts.data_ptr() + 40 * part0, parts_stride, heads.data_ptr() + 8 * head0, heads_stride,
                    steps.data_ptr(), rows.data_ptr(), rows.data_ptr(), x.data_ptr(), x.stride(0), u.data_ptr(),
                    u.stride(0), ws.data_ptr(), ws.shape[1], tickets.data_ptr(), n_steps, x.shape[1], shrink_blocks, 0)


def lora_expand(parts: torch.Tensor, part0: int, parts_stride: int, heads: torch.Tensor, head0: int,
                heads_stride: int, steps: torch.Tensor, n_steps: int, dst: torch.Tensor, u: torch.Tensor,
                y: torch.Tensor, blocks: int = 0, row_weight: torch.Tensor | None = None, unit_rows: int = 32
                ) -> None:
    """y[dst[t], y_col + c] += w * sum_p scale_p (u[dst[t], u_col_p ..] B_p^T) for the parts of each step entry
    (seventy_lora_expand; tables as lora_shrink), y FP16 rows with an even row stride (column pairs) or FP32 rows of
    any row stride (each column on its own: odd widths and views such as one column of a wider matrix), w =
    row_weight[dst[t]] (FP32) or 1; blocks: at most this many blocks (0: the blocks that fit on the GPU at once);
    unit_rows: rows per unit, 8 (more blocks at once, for steps of few rows) or 32 (B read once per 32 rows). Every
    grid and both unit sizes give the same bits."""
    _tables(parts, heads, steps, n_steps)
    _int32(dst, "dst")
    _u(u, "lora_expand")
    if y.dtype not in (torch.float16, torch.float32) or not y.is_cuda or y.dim() != 2 or y.stride(1) != 1 or \
            (y.dtype == torch.float16 and y.stride(0) % 2):
        raise ValueError("lora_expand: y must be FP16 CUDA rows with an even row stride or FP32 CUDA rows")
    if row_weight is not None and (row_weight.dtype != torch.float32 or not row_weight.is_cuda):
        raise ValueError("lora_expand: row_weight must be an FP32 CUDA vector")
    check("lora_expand", lib().seventy_lora_expand(
        parts.data_ptr() + 40 * part0, parts_stride, heads.data_ptr() + 8 * head0, heads_stride, steps.data_ptr(),
        n_steps, dst.data_ptr(), u.data_ptr(), u.stride(0), y.data_ptr(), y.stride(0), int(y.dtype == torch.float32),
        None if row_weight is None else row_weight.data_ptr(), y.shape[1], unit_rows, blocks, _stream(u)))


def lora_gather(parts: torch.Tensor, part0: int, parts_stride: int, heads: torch.Tensor, head0: int,
                heads_stride: int, steps: torch.Tensor, n_steps: int, tokens: torch.Tensor, src: torch.Tensor,
                dst: torch.Tensor, vocab: int, u: torch.Tensor, blocks: int = 0) -> None:
    """u[dst[t], u_col + j] = A[j, tokens[src[t]]] for the parts of each step entry of an embedding adapter (A FP16
    [rank, vocab]; seventy_lora_gather; tables as lora_shrink); then lora_expand adds B."""
    _tables(parts, heads, steps, n_steps)
    for t, name in ((tokens, "tokens"), (src, "src"), (dst, "dst")):
        _int32(t, name)
    _u(u, "lora_gather")
    check("lora_gather", lib().seventy_lora_gather(
        parts.data_ptr() + 40 * part0, parts_stride, heads.data_ptr() + 8 * head0, heads_stride, steps.data_ptr(),
        n_steps, tokens.data_ptr(), src.data_ptr(), dst.data_ptr(), vocab, u.data_ptr(), u.stride(0), blocks,
        _stream(u)))


def lora_moe_shrink(parts: torch.Tensor, part0: int, parts_stride: int, heads: torch.Tensor, head0: int,
                    heads_stride: int, steps: torch.Tensor, n_steps: int, rows: torch.Tensor, ids: torch.Tensor,
                    top_k: int, e0: int, e1: int, prow: torch.Tensor | None, x: torch.Tensor, x_pairs: bool,
                    u: torch.Tensor, blocks: int = 0, row0: int = 0) -> None:
    """u[out row, u_col + j] = x[row] A_e[j]^T for the pairs of each step entry's token rows on an expert site
    (seventy_lora_moe_shrink; tables as lora_shrink, rows the token row list of the step table): pair p = t top_k + j
    of token t, expert ids[p] (int32, global; experts outside [e0, e1) skipped), out row prow[p] (int32, -1: none) or
    p; x rows are tokens, or the out rows when x_pairs (FP16, width and row stride divisible by 4). blocks: at most
    this many blocks (0: the blocks that fit at once). row0: u holds the out rows from row0 on (u row = out row -
    row0), for a call whose ids name only pairs with out rows of u."""
    _tables(parts, heads, steps, n_steps)
    for t, name in ((rows, "rows"), (ids, "ids")) + (((prow, "prow"),) if prow is not None else ()):
        _int32(t, name)
    _u(u, "lora_moe_shrink")
    if x.dtype != torch.float16 or not x.is_cuda or x.dim() != 2 or x.stride(1) != 1 or x.shape[1] % 4 or \
            x.stride(0) % 4:
        raise ValueError("lora_moe_shrink: x must be FP16 CUDA rows with a width and row stride divisible by 4")
    check("lora_moe_shrink", lib().seventy_lora_moe_shrink(
        parts.data_ptr() + 40 * part0, parts_stride, heads.data_ptr() + 8 * head0, heads_stride, steps.data_ptr(),
        n_steps, rows.data_ptr(), ids.data_ptr(), top_k, e0, e1, None if prow is None else prow.data_ptr(),
        x.data_ptr(), x.stride(0), int(x_pairs), x.shape[1], _u_at(u, row0), u.stride(0), blocks, _stream(u)))


def lora_pool_shrink(parts: torch.Tensor, part0: int, parts_stride: int, heads: torch.Tensor, head0: int,
                     heads_stride: int, steps: torch.Tensor, n_steps: int, rows: torch.Tensor, ids: torch.Tensor,
                     top_k: int, e0: int, e1: int, x: torch.Tensor, x_pairs: bool, u: torch.Tensor,
                     blocks: int, row0: int = 0) -> None:
    """u[p, u_col + j] = x A_e[j]^T for the GPU expert pool's picks (seventy_lora_pool_shrink: ids holds the pool picks,
    global ids, -1 elsewhere; pair p = t top_k + i of token t of the step table's rows) in the order of the CPU expert
    kernels; tables as lora_moe_shrink; x FP16 token rows, or pair rows when x_pairs. blocks: the grid (1 to
    65535). row0: u holds the pairs from row0 on (as lora_moe_shrink)."""
    _tables(parts, heads, steps, n_steps)
    for t, name in ((rows, "rows"), (ids, "ids")):
        _int32(t, name)
    _u(u, "lora_pool_shrink")
    if x.dtype != torch.float16 or not x.is_cuda or x.dim() != 2 or x.stride(1) != 1:
        raise ValueError("lora_pool_shrink: x must be FP16 CUDA rows")
    check("lora_pool_shrink", lib().seventy_lora_pool_shrink(
        parts.data_ptr() + 40 * part0, parts_stride, heads.data_ptr() + 8 * head0, heads_stride, steps.data_ptr(),
        n_steps, rows.data_ptr(), ids.data_ptr(), top_k, e0, e1, x.data_ptr(), x.stride(0), int(x_pairs), x.shape[1],
        _u_at(u, row0), u.stride(0), blocks, _stream(u)))


def lora_pool_expand(parts: torch.Tensor, part0: int, parts_stride: int, heads: torch.Tensor, head0: int,
                     heads_stride: int, steps: torch.Tensor, n_steps: int, rows: torch.Tensor, ids: torch.Tensor,
                     top_k: int, e0: int, e1: int, u: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None,
                     blocks: int, row0: int = 0) -> None:
    """The terms of lora_pool_shrink's u for the pool's picks in the order of the CPU expert kernels
    (seventy_lora_pool_expand): weight None, y FP32 [pairs, cols] gets each W1 term (outputs that no part holds keep
    their value); else y FP32 [pairs, cols] = fma(weight[p], d, y) (weight FP32 [pairs], the routing weights). blocks
    and row0 as lora_pool_shrink."""
    _tables(parts, heads, steps, n_steps)
    for t, name in ((rows, "rows"), (ids, "ids")):
        _int32(t, name)
    _u(u, "lora_pool_expand")
    if y.dtype != torch.float32 or not y.is_cuda or y.dim() != 2 or y.stride(1) != 1:
        raise ValueError("lora_pool_expand: y must be FP32 CUDA rows")
    if weight is not None and (weight.dtype != torch.float32 or not weight.is_cuda or not weight.is_contiguous()):
        raise ValueError("lora_pool_expand: weight must be a contiguous FP32 CUDA vector")
    check("lora_pool_expand", lib().seventy_lora_pool_expand(
        parts.data_ptr() + 40 * part0, parts_stride, heads.data_ptr() + 8 * head0, heads_stride, steps.data_ptr(),
        n_steps, rows.data_ptr(), ids.data_ptr(), top_k, e0, e1, _u_at(u, row0), u.stride(0), y.data_ptr(),
        y.stride(0), y.shape[1], int(weight is not None), None if weight is None else weight.data_ptr(), blocks,
        _stream(u)))



def lora_pool_dense(ids: torch.Tensor, top_k: int, e0: int, e1: int, row_slot: torch.Tensor, tabs: torch.Tensor,
                    scales: torch.Tensor, x: torch.Tensor, x_pairs: bool, d: torch.Tensor,
                    y: torch.Tensor | None = None, weight: torch.Tensor | None = None) -> None:
    """The whole copies of routed experts on the GPU expert pool's picks in the order of the CPU expert kernels
    (seventy_lora_pool_dense): ids int32 [pairs] (the pool picks' global expert ids, -1 elsewhere), row_slot int32
    [rows] (each token row's mix slot, -1: none), tabs int64 and scales FP32 [slots, maxd] (each slot's copies: the
    address of a table of D addresses per local expert, 0: none; the adapters' weights), x FP16 rows of k inputs (the
    token rows, or the pair rows when x_pairs), d FP32 [pairs, outputs] (the LoRA terms, -0.0 where none). y None: d
    gets the terms with the copies; else y FP32 [pairs, outputs] = fma(weight, d, y) where a term exists."""
    for t, name in ((ids, "ids"), (row_slot, "row_slot")):
        _int32(t, name)
    if tabs.dtype != torch.int64 or scales.dtype != torch.float32 or tabs.shape != scales.shape or tabs.dim() != 2 \
            or not tabs.is_contiguous() or not scales.is_contiguous():
        raise ValueError("lora_pool_dense: tabs int64 and scales FP32 [slots, maxd]")
    if x.dtype != torch.float16 or not x.is_cuda or x.stride(-1) != 1:
        raise ValueError("lora_pool_dense: x must be FP16 CUDA rows")
    for t, name in ((d, "d"), (y, "y")):
        if t is not None and (t.dtype != torch.float32 or not t.is_cuda or t.dim() != 2 or t.stride(1) != 1):
            raise ValueError(f"lora_pool_dense: {name} must be FP32 CUDA rows")
    if y is not None and (weight is None or weight.dtype != torch.float32 or not weight.is_contiguous()):
        raise ValueError("lora_pool_dense: y needs the FP32 routing weights")
    pairs, cols = ids.numel(), d.shape[1]
    blocks = max(1, min(-(-pairs * -(-cols // 2) // 4), 65535))
    check("lora_pool_dense", lib().seventy_lora_pool_dense(
        ids.data_ptr(), pairs, top_k, e0, e1, row_slot.data_ptr(), row_slot.numel(), tabs.data_ptr(),
        scales.data_ptr(), tabs.shape[1], x.data_ptr(), x.stride(0), int(x_pairs), x.shape[1], d.data_ptr(),
        d.stride(0), cols, None if y is None else y.data_ptr(), 0 if y is None else y.stride(0),
        None if weight is None else weight.data_ptr(), blocks, _stream(d)))

def lora_moe_expand(parts: torch.Tensor, part0: int, parts_stride: int, heads: torch.Tensor, head0: int,
                    heads_stride: int, steps: torch.Tensor, n_steps: int, rows: torch.Tensor, ids: torch.Tensor,
                    top_k: int, e0: int, e1: int, prow: torch.Tensor | None, u: torch.Tensor, y: torch.Tensor,
                    pair_weight: torch.Tensor | None = None, blocks: int = 0, row0: int = 0) -> None:
    """The routed-expert terms of lora_moe_shrink's pairs into y (seventy_lora_moe_expand): FP16 y [out rows, n]:
    y = round(y + d); FP32 y: y + pair_weight[p] d (FP32 [pairs], or 1). blocks and row0 (of u) as
    lora_moe_shrink."""
    _tables(parts, heads, steps, n_steps)
    for t, name in ((rows, "rows"), (ids, "ids")) + (((prow, "prow"),) if prow is not None else ()):
        _int32(t, name)
    _u(u, "lora_moe_expand")
    if y.dtype not in (torch.float16, torch.float32) or not y.is_cuda or y.dim() != 2 or y.stride(1) != 1:
        raise ValueError("lora_moe_expand: y must be FP16 or FP32 CUDA rows")
    if pair_weight is not None and (pair_weight.dtype != torch.float32 or not pair_weight.is_cuda):
        raise ValueError("lora_moe_expand: pair_weight must be an FP32 CUDA vector")
    check("lora_moe_expand", lib().seventy_lora_moe_expand(
        parts.data_ptr() + 40 * part0, parts_stride, heads.data_ptr() + 8 * head0, heads_stride, steps.data_ptr(),
        n_steps, rows.data_ptr(), ids.data_ptr(), top_k, e0, e1, None if prow is None else prow.data_ptr(),
        _u_at(u, row0), u.stride(0), y.data_ptr(), y.stride(0), int(y.dtype == torch.float32),
        None if pair_weight is None else pair_weight.data_ptr(), y.shape[1], blocks, _stream(u)))


def silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """silu(gate) * up of FP16 [rows, 2 * inter] = [gate | up] -> FP16 [rows, inter]."""
    _expect(gate_up, "gate_up", torch.float16)
    rows, two = gate_up.shape
    out = torch.empty(rows, two // 2, dtype=torch.float16, device=gate_up.device)
    check("silu_mul", lib().seventy_silu_mul(out.data_ptr(), gate_up.data_ptr(), rows, two // 2, _stream(gate_up)))
    return out


MOE_ROWS_PER_SLOT = int(os.environ.get("SEVENTY_MOE_ROWS", "2"))


def moe_route(logits: torch.Tensor, k: int, renorm: bool,
              experts: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(expert ids int32 [tokens, k], weights FP32 [tokens, k]) of router logits FP32 [tokens, >= experts] (the first
    experts columns, default all; rows may be strided): the top k (ties: the lower id), weighted by the softmax over
    the k picked logits (renorm) or over all logits."""
    _expect(logits, "logits", torch.float32)
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    t = logits.shape[0]
    e = logits.shape[1] if experts is None else experts
    ids = torch.empty(t, k, dtype=torch.int32, device=logits.device)
    weights = torch.empty(t, k, dtype=torch.float32, device=logits.device)
    check("moe_route", lib().seventy_moe_route(logits.data_ptr(), logits.stride(0), t, e, k, int(renorm),
                                               ids.data_ptr(), weights.data_ptr(), _stream(logits)))
    return ids, weights


def moe_finish(y: torch.Tensor, ids: torch.Tensor, k: int, e0: int, e1: int, shared: torch.Tensor | None,
               gate: torch.Tensor | None, rows: torch.Tensor | None = None, norm: tuple | None = None):
    """The MoE output FP16 [tokens, dim] (seventy_moe_finish): sigmoid(gate[t]) * shared[t] (FP16 [tokens, dim];
    gate FP32 [tokens], may be strided) plus the rows of y (FP32 [tokens * k, dim], or with rows int32 [tokens * k]
    the row rows[pair]) of each token's picks of the local experts [e0, e1) (ids int32 [tokens * k]). norm (weight
    FP32 [dim], eps, residual FP16 [tokens, dim]): in the same launch, rms_norm of the output with the residual
    (seventy_moe_finish_norm, as ops.rms_norm): (the normed rows, the new residual)."""
    _expect(y, "y", torch.float32)
    _expect(ids, "ids", torch.int32)
    dim = y.shape[1]
    t = ids.numel() // k
    out = torch.empty(t, dim, dtype=torch.float16, device=y.device)
    if shared is not None:
        _expect(shared, "shared", torch.float16)
        shared = shared.contiguous()
    if norm is not None:
        weight, eps, residual = norm
        _expect(residual, "residual", torch.float16)
        _expect(weight, "weight", torch.float32)
        if not residual.is_contiguous() or tuple(residual.shape) != (t, dim):
            raise ValueError("moe_finish: the residual must be a contiguous [tokens, dim] tensor")
        residual_out = torch.empty_like(residual)
        check("moe_finish_norm", lib().seventy_moe_finish_norm(
            out.data_ptr(), residual_out.data_ptr(), residual.data_ptr(), y.data_ptr(), ids.contiguous().data_ptr(),
            rows.data_ptr() if rows is not None else None, t, k, e0, e1,
            shared.data_ptr() if shared is not None else None, gate.data_ptr() if gate is not None else None,
            gate.stride(0) if gate is not None else 0, dim, weight.contiguous().data_ptr(), eps, _stream(y)))
        return out, residual_out
    check("moe_finish", lib().seventy_moe_finish(
        out.data_ptr(), y.data_ptr(), ids.contiguous().data_ptr(), rows.data_ptr() if rows is not None else None, t,
        k, e0, e1,
        shared.data_ptr() if shared is not None else None, gate.data_ptr() if gate is not None else None,
        gate.stride(0) if gate is not None else 0, dim, _stream(y)))
    return out


class _ExpertCacheDev(ctypes.Structure):
    _fields_ = [("slot_of", ctypes.c_void_p), ("owner", ctypes.c_void_p), ("stamp", ctypes.c_void_p),
                ("clock", ctypes.c_void_p), ("host_index", ctypes.c_void_p), ("uses", ctypes.c_void_p),
                ("ptrs", ctypes.c_int64 * 4),
                ("host", ctypes.c_int64 * 4), ("pool", ctypes.c_int64 * 4), ("bytes", ctypes.c_int64 * 4),
                ("pool_size", ctypes.c_int32), ("stage_count", ctypes.c_int32), ("stage_slot", ctypes.c_void_p),
                ("mailbox", ctypes.c_void_p)]


def expert_cache_struct(slot_of, owner, stamp, clock, host_index, uses, ptrs, hosts, pools, pool: int,
                        stage_slot: torch.Tensor | None = None, mailbox: torch.Tensor | None = None) -> torch.Tensor:
    """The device struct of an expert cache (ExpertCacheDev in csrc/moe.cu) as a uint8 GPU tensor: the state tensors
    (int32; uses may be None), and with pool > 0 the 4 pointer tables (int64 [experts]), the 4 host banks (pinned,
    [hosted, ...]) and the 4 slot banks ([pool, ...]) of gate_up wpk, gate_up wsc, down wpk, down wsc. stage_slot
    (int32 [S], S <= 8) and mailbox (int32 [5 + S]): the prefetch's stage slots among the pool and its mailbox."""
    c = _ExpertCacheDev()
    if ctypes.sizeof(c) != lib().seventy_expert_cache_bytes():
        raise RuntimeError("the expert cache struct does not match the kernel library")
    c.slot_of, c.owner, c.stamp, c.clock, c.host_index = (t.data_ptr() for t in (slot_of, owner, stamp, clock,
                                                                                    host_index))
    c.uses = uses.data_ptr() if uses is not None else None
    if stage_slot is not None and stage_slot.numel():
        if stage_slot.numel() > 8 or mailbox is None or mailbox.numel() < 5 + stage_slot.numel():
            raise ValueError("expert cache: at most 8 stage slots and a mailbox of 5 + stage slots")
        c.stage_count, c.stage_slot, c.mailbox = stage_slot.numel(), stage_slot.data_ptr(), mailbox.data_ptr()
    for a in range(4 if pool else 0):
        per_expert = hosts[a][0].numel() * hosts[a].element_size()
        if per_expert % 16 or pools[a][0].numel() * pools[a].element_size() != per_expert:
            raise ValueError("expert arrays must have the same size in host memory and in the slots, a multiple of 16")
        c.ptrs[a], c.host[a], c.pool[a], c.bytes[a] = ptrs[a].data_ptr(), hosts[a].data_ptr(), pools[a].data_ptr(), \
            per_expert
    c.pool_size = pool
    raw = bytes(c)
    return torch.tensor(list(raw), dtype=torch.uint8).to(slot_of.device)


def expert_prefetch_request(cache) -> None:
    """The request of the next cache step of cache (an ExpertCache with stage slots) in its mailbox, on the current
    stream before a side stream starts expert_prefetch (csrc/moe.cu, ExpertCacheDev)."""
    check("expert_prefetch_request", lib().seventy_expert_prefetch_request(cache.dev.data_ptr(),
                                                                           _stream(cache.dev)))


def expert_prefetch(logits: torch.Tensor, experts: int, e0: int, e1: int, top: int, count: int, cache) -> None:
    """Copy up to count of the local experts [e0, e1) that are only in host memory into the stage slots of cache
    (csrc/moe.cu, expert_prefetch_kernel) and publish them for the requested step: the experts in the top `top` of a
    row of logits (FP32 [rows <= 16, >= experts], rows may be strided: the layer's router on the input of an earlier
    layer), best rank first."""
    _expect(logits, "logits", torch.float32)
    if logits.stride(1) != 1:
        raise ValueError("expert_prefetch: logits need contiguous columns")
    check("expert_prefetch", lib().seventy_expert_prefetch(logits.data_ptr(), logits.stride(0), logits.shape[0],
                                                           experts, e0, e1, top, count, cache.dev.data_ptr(),
                                                           _stream(logits)))


def moe_route_plan(logits: torch.Tensor, k: int, renorm: bool, experts: int, e0: int, e1: int, per: int | None = None,
                   cache=None) -> tuple:
    """moe_route and moe_plan in one launch (seventy_moe_route_plan, the same results): (ids int32 [tokens * k],
    weights FP32 [tokens, k], the plan of moe_plan)."""
    _expect(logits, "logits", torch.float32)
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    t = logits.shape[0]
    pairs = t * k
    per = per or MOE_ROWS_PER_SLOT
    dev = logits.device
    ids = torch.empty(pairs, dtype=torch.int32, device=dev)
    weights = torch.empty(t, k, dtype=torch.float32, device=dev)
    max_slots = max(1, -(-pairs // per) + min(e1 - e0, pairs))
    order = torch.empty(max(pairs, 1), dtype=torch.int32, device=dev)
    slots = torch.empty(3, max_slots, dtype=torch.int32, device=dev)
    num = torch.empty(1, dtype=torch.int32, device=dev)
    check("moe_route_plan", lib().seventy_moe_route_plan(
        logits.data_ptr(), logits.stride(0), t, experts, k, int(renorm), ids.data_ptr(), weights.data_ptr(), e0, e1,
        per, max_slots, order.data_ptr(), slots[0].data_ptr(), slots[1].data_ptr(), slots[2].data_ptr(),
        num.data_ptr(), cache.dev.data_ptr() if cache is not None else None, cache.pool if cache is not None else 0,
        _stream(logits)))
    return ids, weights, (order, slots[0], slots[1], slots[2], num, max_slots)


def moe_plan(ids: torch.Tensor, e0: int, e1: int, per: int | None = None, cache=None) -> tuple:
    """The pairs of the local experts [e0, e1) in ids (int32 [pairs] expert ids), sorted by expert, and their slots:
    (order, slot_expert, slot_start, slot_count, num_slots, max_slots), all on the GPU (csrc/moe.cu). cache: the
    layer's ExpertCache (seventy/model/moe.py), which the same kernel then updates and fills."""
    _expect(ids, "ids", torch.int32)
    pairs = ids.numel()
    per = per or MOE_ROWS_PER_SLOT
    max_slots = max(1, -(-pairs // per) + min(e1 - e0, pairs))
    dev = ids.device
    order = torch.empty(max(pairs, 1), dtype=torch.int32, device=dev)
    slots = torch.empty(3, max_slots, dtype=torch.int32, device=dev)
    num = torch.empty(1, dtype=torch.int32, device=dev)
    if cache is not None:
        check("moe_plan_cached", lib().seventy_moe_plan_cached(
            ids.contiguous().data_ptr(), pairs, e0, e1, per, max_slots, order.data_ptr(), slots[0].data_ptr(),
            slots[1].data_ptr(), slots[2].data_ptr(), num.data_ptr(), cache.dev.data_ptr(), cache.pool, _stream(ids)))
    else:
        check("moe_plan", lib().seventy_moe_plan(ids.contiguous().data_ptr(), pairs, e0, e1, per, max_slots,
                                                 order.data_ptr(), slots[0].data_ptr(), slots[1].data_ptr(),
                                                 slots[2].data_ptr(), num.data_ptr(), _stream(ids)))
    return order, slots[0], slots[1], slots[2], num, max_slots


def moe_gemm(x: torch.Tensor, row_div: int, weight: torch.Tensor, scales: torch.Tensor | None,
             alpha: torch.Tensor | None, plan: tuple, pairs: int, pair_weight: torch.Tensor | None = None,
             out: torch.Tensor | None = None, rows: int | None = None, compact: int = 0,
             ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """For every pair of the plan: x[pair / row_div] times its expert's weight (NVFP4 packed [E, n, k / 2] with
    scales [E, n, k / 16] and alpha [E, n], or FP16 [E, n, k]). FP16 [pairs, n], or FP32 [pairs, n] scaled by
    pair_weight. Rows of pairs outside the plan are left as they are in out (zeros when out is new). rows: pairs
    per slot of the plan (default MOE_ROWS_PER_SLOT). compact: bit 0, x rows in plan order; bit 1, out rows in plan
    order (then out needs only the plan's pairs, [plan pairs, n]). ptrs (FP16 weights only): the pointer table
    (int64 [E], each expert's [n, k] weight in GPU or mapped host memory) to read the experts through; weight then
    gives only n and k (seventy_moe_gemm_ptrs)."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    nvfp4 = weight.dtype == torch.uint8
    n = weight.shape[1]
    k = weight.shape[2] * (2 if nvfp4 else 1)
    if out is None:
        out = torch.zeros(pairs, n, dtype=torch.float32 if pair_weight is not None else torch.float16, device=x.device)
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    if ptrs is not None:
        if nvfp4 or ptrs.dtype != torch.int64:
            raise ValueError("moe_gemm reads FP16 experts through an int64 pointer table only")
        code = lib().seventy_moe_gemm_ptrs(out.data_ptr(), x.data_ptr(), row_div,
                                           weight.data_ptr() if weight.numel() else None, None, None, 0, n, k,
                                           order.data_ptr(), slot_expert.data_ptr(), slot_start.data_ptr(),
                                           slot_count.data_ptr(), num.data_ptr(), max_slots,
                                           rows or MOE_ROWS_PER_SLOT,
                                           pair_weight.data_ptr() if pair_weight is not None else None, compact,
                                           ptrs.data_ptr(), _stream(x))
        check("moe_gemm_ptrs", code)
        return out
    code = lib().seventy_moe_gemm(out.data_ptr(), x.data_ptr(), row_div, weight.data_ptr(),
                                  scales.data_ptr() if nvfp4 else None, alpha.data_ptr() if nvfp4 else None,
                                  int(nvfp4), n, k, order.data_ptr(), slot_expert.data_ptr(), slot_start.data_ptr(),
                                  slot_count.data_ptr(), num.data_ptr(), max_slots, rows or MOE_ROWS_PER_SLOT,
                                  pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x))
    check("moe_gemm", code)
    return out


def moe_mma(x: torch.Tensor, row_div: int, stack, plan: tuple, out: torch.Tensor, rows: int, warps: int = 4,
            pair_weight: torch.Tensor | None = None, compact: int = 0, ptrs=None) -> torch.Tensor:
    """moe_gemm on the tensor cores (seventy_moe_mma): the experts of stack (ExpertStack after to_gemm) for the
    plan's slots of up to rows pairs (8, 16, 32 or 64), into out (FP16 [rows of out, n], or FP32 times pair_weight);
    compact as in moe_gemm. ptrs: the (wpk, wsc) pointer tables to read the experts through (default the stack's
    gemm_ptrs)."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    g = stack.gemm
    e = stack.gemm_experts
    n_padded = g.alpha.numel() // e
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    ptrs = ptrs if ptrs is not None else stack.gemm_ptrs
    check("moe_mma", lib().seventy_moe_mma(
        out.data_ptr(), x.data_ptr(), row_div, g.wpk.data_ptr() if g.wpk.numel() else None,
        g.wsc.data_ptr() if g.wsc.numel() else None, g.alpha.data_ptr(),
        ptrs[0].data_ptr() if ptrs is not None else None, ptrs[1].data_ptr() if ptrs is not None else None,
        stack.gemm_strides[0], stack.gemm_strides[1], g.n, n_padded, g.k, order.data_ptr(), slot_expert.data_ptr(),
        slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots, rows, warps,
        pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x)))
    return out


def fp8_expert_pack(values: torch.Tensor) -> torch.Tensor:
    """E4M3 bytes of experts (uint8 or float8_e4m3fn [experts, n, k], k a multiple of 64) in the layout of
    seventy_moe_fp8: per expert [n_padded / 32, k / 64, 32 lanes, 64 bytes] as seventy_dense_gemm_fp8 packs a weight
    (DenseWeightFP8; rows past n are zero), flattened: uint8 [experts, n_padded * k]."""
    values = values.view(torch.uint8)
    experts, n, k = values.shape
    if k % 64:
        raise ValueError("FP8 expert weights need k a multiple of 64")
    n_padded = -(-n // 32) * 32
    if n_padded != n:
        values = torch.cat((values, values.new_zeros(experts, n_padded - n, k)), dim=1)
    lanes = torch.tensor(_LANES, device=values.device)
    tiles = values.view(experts, n_padded // 32, 32, k // 64, 64)[:, :, lanes]
    return tiles.permute(0, 1, 3, 2, 4).reshape(experts, n_padded * k).contiguous()


def moe_fp8(x: torch.Tensor, row_div: int, experts, plan: tuple, out: torch.Tensor, rows: int,
            pair_weight: torch.Tensor | None = None, compact: int = 0, ptrs=None) -> torch.Tensor:
    """The grouped product of FP8 experts (seventy_moe_fp8; experts: moe.Fp8Experts) for the plan's slots of up to
    rows pairs (8 or 16), into out (FP16 [rows of out, n], or FP32 times pair_weight); compact as in moe_gemm. ptrs:
    the (values, scales) pointer tables to read the experts through (default: the stacked arrays of experts, or its
    own tables when its experts are offloaded)."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    ptrs = ptrs if ptrs is not None else experts.ptrs
    w_all, s_all = experts.values, experts.scales
    check("moe_fp8", lib().seventy_moe_fp8(
        out.data_ptr(), x.data_ptr(), row_div,
        w_all.data_ptr() if ptrs is None else None, s_all.data_ptr() if ptrs is None else None,
        ptrs[0].data_ptr() if ptrs is not None else None, ptrs[1].data_ptr() if ptrs is not None else None,
        w_all.shape[1], s_all.shape[1] if s_all.dtype == torch.float32 else s_all.shape[1] // 4, experts.n,
        experts.n_padded, experts.k, experts.scale_kind, order.data_ptr(), slot_expert.data_ptr(),
        slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots, rows,
        pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x)))
    return out


def moe_fp8_dequant(values: torch.Tensor, scales: torch.Tensor, n: int, n_padded: int, k: int,
                    scale_kind: int) -> torch.Tensor:
    """One FP8 expert's FP16 weight [n, k] (seventy_moe_fp8_dequant) from its packed values (uint8, fp8_expert_pack)
    and its scales (FP32, or their bytes): FP16(FP32(e4m3) * scale), the values of the FP16 copy of the weight."""
    scales = scales.view(torch.float32) if scales.dtype == torch.uint8 else scales
    out = torch.empty(n, k, dtype=torch.float16, device=values.device)
    check("moe_fp8_dequant", lib().seventy_moe_fp8_dequant(out.data_ptr(), values.data_ptr(), scales.data_ptr(), n,
                                                           n_padded, k, scale_kind, _stream(values)))
    return out


def dense_gemm_seg(xs: tuple, w: DenseWeight, seg_ends: tuple[int, int], out_fp32: bool = False) -> torch.Tensor:
    """dense_gemm of up to three inputs in one launch (seventy_dense_gemm_wk_seg): xs = (x0, x1, x2), each FP16
    [m <= 64, k] (one tensor may repeat); the 32-row tiles of w before seg_ends[0] read x0, those before seg_ends[1]
    x1, the others x2. FP16 (or FP32) [m, n]. The splits and warps follow dense_gemm."""
    xs = [x.contiguous() for x in xs]
    for x in xs:
        _expect(x, "x", torch.float16)
    m, k = xs[0].shape
    if m > 64 or k != w.k or any(tuple(x.shape) != (m, k) for x in xs):
        raise ValueError("dense_gemm_seg: inputs of the same shape [m <= 64, k of the weight] are needed")
    tiles, ksteps = w.n_padded // 32, k // 64
    mc = 16 if ROW_INVARIANT else m
    if tiles < 100 and ksteps >= 4:
        splits, warps = max(1, min(round(80 / tiles), ksteps // 4)), 4
    else:
        splits = 1
        warps = (8 if mc <= 16 else 2) if tiles >= 1000 else 2 if mc <= 16 or tiles >= 200 else 4
    while warps > 2 and splits * warps > ksteps:
        warps //= 2
    out = torch.empty(m, w.n, dtype=torch.float32 if out_fp32 else torch.float16, device=xs[0].device)
    need = lib().seventy_dense_gemm_wk_workspace(m, w.n_padded, splits) if splits > 1 else 0
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=out.device) if need else None
    check("dense_gemm_wk_seg", lib().seventy_dense_gemm_wk_seg(
        out.data_ptr(), 1 if out_fp32 else 0, xs[0].data_ptr(), xs[1].data_ptr(), xs[2].data_ptr(), seg_ends[0],
        seg_ends[1], w.wpk.data_ptr(), m, w.n, w.n_padded, k, splits, warps, ws.data_ptr() if ws is not None else None,
        need, w.counters.data_ptr(), None, w.n, _stream(xs[0])))
    return out


def moe_mma_situ(x: torch.Tensor, row_div: int, stack, plan: tuple, out: torch.Tensor, rows: int, gate_cap: float,
                 up_cap: float, compact: int = 0, ptrs=None, wk_steps: int = 8,
                 addend: torch.Tensor | None = None) -> torch.Tensor:
    """moe_mma of experts whose gate and up rows alternate, with the SiTU-GLU activation in the epilogue
    (seventy_moe_mma_situ): out FP16 [rows of out, n / 2]; slots of 8 or 16 pairs (rows). wk_steps: at most the k
    steps of 64 values that the rows hold (the kernel refuses more). addend: the LoRA terms of the gate and up
    products (FP32 [rows of out, n], [gate | up] order; LoraRuntime.expert_addend), added to the FP32 products before
    the activation in the same launch (seventy_moe_mma_situ_lora); rows with no term keep the bits of the plain
    launch."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    g = stack.gemm
    wk_steps = max(1, min(wk_steps, g.k // 64))
    e = stack.gemm_experts
    n_padded = g.alpha.numel() // e
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    ptrs = ptrs if ptrs is not None else stack.gemm_ptrs
    args = (out.data_ptr(), x.data_ptr(), row_div, g.wpk.data_ptr() if g.wpk.numel() else None,
            g.wsc.data_ptr() if g.wsc.numel() else None, g.alpha.data_ptr(),
            ptrs[0].data_ptr() if ptrs is not None else None, ptrs[1].data_ptr() if ptrs is not None else None,
            stack.gemm_strides[0], stack.gemm_strides[1], g.n, n_padded, g.k, order.data_ptr(),
            slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots, rows,
            compact, gate_cap, up_cap, wk_steps, getattr(stack, "scale_group", 16))
    if addend is None:
        check("moe_mma_situ", lib().seventy_moe_mma_situ(*args, _stream(x)))
        return out
    if addend.dtype != torch.float32 or not addend.is_cuda or not addend.is_contiguous() or \
            tuple(addend.shape) != (out.shape[0], g.n):
        raise ValueError(f"moe_mma_situ: addend must be a contiguous FP32 CUDA tensor {[out.shape[0], g.n]}")
    check("moe_mma_situ_lora", lib().seventy_moe_mma_situ_lora(*args, addend.data_ptr(), _stream(x)))
    return out


GGUF_TYPE_IDS = {"Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8, "Q2_K": 10, "Q3_K": 11, "Q4_K": 12,
                 "Q5_K": 13, "Q6_K": 14, "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19, "IQ4_NL": 20,
                 "IQ3_S": 21, "IQ2_S": 22, "IQ4_XS": 23, "IQ1_M": 29, "MXFP4": 39, "Q2_0": 42, "Q6_KP": 114,
                 "Q8_0P": 108, "IQ4_NLP": 120, "Q2_0P": 142, "Q8_0T": 208, "Q4_KT": 212, "Q5_KT": 213,
                 "Q6_KT": 214, "IQ2_XXST": 216, "IQ2_XST": 217, "IQ3_XXST": 218, "IQ1_ST": 219, "IQ3_ST": 221,
                 "IQ2_ST": 222, "IQ4_XST": 223, "IQ1_MT": 229, "ROW_BF16": 30, "ROW_E4M3": 200}
GGUF_DEQUANT_TYPE_IDS = {**GGUF_TYPE_IDS, "NVFP4": 40}
"""The type ids of gguf_dequant and gguf_gather (csrc/gguf.cu): the types of GGUF_TYPE_IDS and NVFP4, which the
product kernels do not take (dense NVFP4 weights take the NVFP4 GEMM: layers.Linear, nvfp4.from_gguf_blocks)."""


def gguf_planar(rows: torch.Tensor, kind: str) -> torch.Tensor:
    """GGUF rows (uint8 [..., rows, bytes per row]) of a type in GGUF_PLANAR repacked for the exact kernel (type
    GGUF_PLANAR[kind]): the planes of GGUF_PLANES one after the other, the row padded to a multiple of 16 bytes.
    Lossless (gguf_unplanar)."""
    lead = rows.shape[:-1]
    flat = rows.reshape(-1, rows.shape[-1])
    size, planes = GGUF_PLANES[kind]
    n, width = flat.shape
    b = flat.view(n, width // size, size)
    out = torch.cat([b[:, :, a:z].reshape(n, -1) for a, z in planes], dim=1)
    pad = -out.shape[1] % 16
    out = torch.nn.functional.pad(out, (0, pad)) if pad else out.contiguous()
    return out.reshape(*lead, out.shape[-1])


Q8_0T_STEP = 2176
"""Bytes of one Q8_0T step (gguf_tile): 32 rows of 64 values and their 64 d."""


def _q8_0t_axes(n: int, k: int):
    """gguf_tile as axis orders: the values and the d of Q8_0 rows seen as [tile, qp, h, j, step, v, 16] and
    [tile, qp, h, j, step, block, 2] (row 32 tile + 8 qp + 4 h + j is lane 16 h + 4 qp + j of its tile: the row of A
    that the lane holds in mma.m8n8k4), and the orders that put them as [tile, step, v, lane, 16] and
    [tile, step, lane, block, 2]."""
    tiles, steps = n // 32, k // 64
    return ((tiles, 4, 2, 4, steps, 4, 16), (0, 4, 5, 2, 1, 3, 6), (tiles, 4, 2, 4, steps, 2, 2), (0, 4, 2, 1, 3, 5, 6))


def _inverse(order: tuple) -> tuple:
    return tuple(order.index(a) for a in range(len(order)))


def gguf_tile(rows: torch.Tensor, k: int) -> torch.Tensor:
    """Q8_0 rows (uint8 [n, k / 32 * 34], n a multiple of 32, k of 64) as the tiles of type Q8_0T (csrc/gguf_gemv.cu,
    gguf_q8t_kernel): per tile of 32 rows and step of 64 values, the 2048 bytes of values in the lanes' order, then
    the d of the two blocks of each lane. Same shape; lossless (gguf_untile)."""
    n = rows.shape[0]
    qv, qo, dv, do = _q8_0t_axes(n, k)
    b = rows.reshape(n, k // 32, 34)
    q = b[:, :, 2:].reshape(qv).permute(qo).reshape(n // 32, k // 64, 2048)
    d = b[:, :, :2].reshape(dv).permute(do).reshape(n // 32, k // 64, 128)
    return torch.cat((q, d), dim=2).reshape(n, k // 32 * 34)


def gguf_untile(rows: torch.Tensor, k: int, index: torch.Tensor | None = None) -> torch.Tensor:
    """The Q8_0 rows of Q8_0T tiles rows (gguf_tile); with index, only those rows, in that order."""
    n = rows.shape[0]
    qv, qo, dv, do = _q8_0t_axes(n, k)
    t = rows.reshape(n // 32, k // 64, Q8_0T_STEP)
    q = t[:, :, :2048].reshape(tuple(qv[a] for a in qo)).permute(_inverse(qo))
    d = t[:, :, 2048:].reshape(tuple(dv[a] for a in do)).permute(_inverse(do))
    if index is None:
        q, d = q.reshape(n, k // 32, 32), d.reshape(n, k // 32, 2)
    else:
        tile, r = index // 32, index % 32
        q = q[tile, r // 8, (r // 4) % 2, r % 4].reshape(-1, k // 32, 32)
        d = d[tile, r // 8, (r // 4) % 2, r % 4].reshape(-1, k // 32, 2)
    return torch.cat((d, q), dim=2).reshape(q.shape[0], k // 32 * 34)


GGUF_TILED = {"Q4_K": "Q4_KT", "Q5_K": "Q5_KT", "Q6_K": "Q6_KT"}
"""K-quant types of routed experts and dense weights that load as 32-row tiles (gguf_tile_k), and the tiled type
names."""
GGUF_TILED_CHUNKS = {"Q4_K": 9, "Q5_K": 11, "Q6_K": 13}
"""16-byte chunks per block of each type of GGUF_TILED (the first: d, dmin and the scales; Q5_K: then qh; Q6_K: the
scales, then 3 per unit, and the 2 bytes of d of each row after the chunks of the 32 rows)."""


GGUF_IQ_TILED = {"IQ2_XXS": "IQ2_XXST", "IQ2_XS": "IQ2_XST", "IQ2_S": "IQ2_ST", "IQ3_XXS": "IQ3_XXST",
                 "IQ3_S": "IQ3_ST", "IQ1_S": "IQ1_ST", "IQ1_M": "IQ1_MT", "IQ4_XS": "IQ4_XST"}
"""i-quant types of routed experts that load as 8-row tiles (gguf_tile_k) for the decode kernel (csrc/gguf_gemv.cu,
gguf_iq_kernel), and the tiled type names. The layers whose experts the CPU computes keep the GGUF rows (the CPU
kernels read them as stored)."""
GGUF_IQ_PLANES = {
    "IQ2_XXS": (66, (("lane", ((2, 16, 16),)), ("row", ((0, 2),)))),
    "IQ2_XS": (74, (("lane", ((2, 16, 16),)), ("lane", ((66, 2, 2),)), ("row", ((0, 2),)))),
    "IQ2_S": (82, (("lane", ((2, 8, 8), (34, 8, 8))), ("lane", ((66, 2, 2), (74, 2, 2))), ("row", ((0, 2),)))),
    "IQ3_XXS": (98, (("lane", ((2, 16, 16),)), ("lane", ((66, 8, 8),)), ("row", ((0, 2),)))),
    "IQ3_S": (110, (("lane", ((2, 16, 16),)), ("lane", ((74, 8, 8),)), ("lane", ((66, 2, 2),)),
                    ("lane", ((106, 1, 1),)), ("row", ((0, 2),)))),
    "IQ1_S": (50, (("lane", ((2, 8, 8),)), ("lane", ((34, 4, 4),)), ("row", ((0, 2),)))),
    "IQ1_M": (56, (("lane", ((0, 8, 8),)), ("lane", ((32, 4, 4),)), ("row", ((48, 8),)))),
    "IQ4_XS": (136, (("lane", ((8, 16, 32),)), ("lane", ((24, 16, 32),)), ("row", ((0, 8),)))),
}
"""Per type of GGUF_IQ_TILED: (bytes per block, the planes of a record). A tile of 8 rows holds per block of 256 values
one record of the 8 rows' blocks, plane after plane. A lane plane holds, for lane l = 0 .. 31 of the decode kernel's
warp in order, unit p = (l >> 2) & 3 of row i = (l & 3) + 4 (l >> 4): the bytes start + u p .. start + u p + z - 1 of
the block for each range (start, z, u). A row plane holds the bytes start .. start + z - 1 of each of the 8 rows'
blocks in order. The traits GIQ2_XXST .. GIQ4_XST of csrc/gguf_gemv.cu read the planes at the same offsets."""


GGUF_EXPERT_TILED = {**GGUF_TILED, **GGUF_IQ_TILED}
"""GGUF types of routed experts that load as tiles (gguf_tile_k), and the tiled type names."""


def _iq_perm(kind: str, nb: int, device) -> torch.Tensor:
    """The byte order of an 8-row tile of kind with nb blocks per row (GGUF_IQ_PLANES): tile byte t is byte perm[t] of
    the 8 rows (row-major [8, nb * block bytes])."""
    key = (kind, nb, str(device))
    perm = _IQ_PERMS.get(key)
    if perm is None:
        size, planes = GGUF_IQ_PLANES[kind]
        b = torch.arange(nb).view(nb, 1, 1)
        parts = []
        for plane, ranges in planes:
            if plane == "lane":
                lane = torch.arange(32)
                p, i = (lane >> 2) & 3, (lane & 3) + 4 * (lane >> 4)
                rows = torch.cat([(i * nb * size + start + u * p).view(32, 1) + torch.arange(z).view(1, z)
                                  for start, z, u in ranges], dim=1)
            else:
                i = torch.arange(8)
                rows = torch.cat([(i * nb * size + start).view(8, 1) + torch.arange(z).view(1, z)
                                  for start, z in ranges], dim=1)
            parts.append((rows.unsqueeze(0) + b * size).reshape(nb, -1))
        perm = torch.cat(parts, dim=1).reshape(-1).to(device)
        _IQ_PERMS[key] = perm
    return perm


_IQ_PERMS: dict = {}


def _kt_words(b: torch.Tensor) -> torch.Tensor:
    """b [..., chunks, 4, 4] (16-byte chunks as 4-byte words) with the bytes of each word of chunks 1 .. in the order
    0, 2, 1, 3 (the order is its own inverse)."""
    return torch.cat((b[..., :1, :, :], b[..., 1:, :, :][..., [0, 2, 1, 3]]), dim=-3)


def _q6_chunks(b: torch.Tensor) -> torch.Tensor:
    """Q6_K blocks b (uint8 [..., 210]) as the 13 chunks of a Q6_KT row block [..., 13, 16] (csrc/gguf_gemv.cu,
    GQ6_KT): the scales; per unit u = 2 n + j its ql bytes 64 n + 32 j .. + 31 (words in the byte order 0, 2, 1, 3)
    and the high bit pairs of its values (value l of run h in bits 2 (2 g + h) of byte 2 o + G of word w,
    l = 8 w + 4 G + 2 g + o)."""
    lead = b.shape[:-1]
    ql = b[..., :128].reshape(*lead, 2, 2, 2, 4, 4)[..., [0, 2, 1, 3]].reshape(*lead, 2, 2, 2, 16)
    qh = b[..., 128:192].reshape(*lead, 2, 1, 32)
    j = torch.tensor([0, 1], dtype=torch.uint8, device=b.device).view(2, 1)
    p0 = ((qh >> (2 * j)) & 3).reshape(*lead, 2, 2, 4, 2, 2, 2)
    p1 = ((qh >> (2 * j + 4)) & 3).reshape(*lead, 2, 2, 4, 2, 2, 2)
    packed = (p0[..., 0, :] | (p1[..., 0, :] << 2) | (p0[..., 1, :] << 4) | (p1[..., 1, :] << 6))
    packed = packed.transpose(-1, -2).reshape(*lead, 2, 2, 1, 16)
    units = torch.cat((ql, packed), dim=-2).reshape(*lead, 12, 16)
    return torch.cat((b[..., 192:208].reshape(*lead, 1, 16), units), dim=-2)


def _q6_blocks(c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """The Q6_K blocks [..., 210] of the chunks c [..., 13, 16] of _q6_chunks and the d bytes d [..., 2]."""
    lead = c.shape[:-2]
    units = c[..., 1:, :].reshape(*lead, 2, 2, 3, 16)
    ql = units[..., :2, :].reshape(*lead, 2, 2, 2, 4, 4)[..., [0, 2, 1, 3]].reshape(*lead, 128)
    packed = units[..., 2, :].reshape(*lead, 2, 2, 4, 2, 2).transpose(-1, -2)
    p0 = torch.stack((packed & 3, (packed >> 4) & 3), dim=-2).reshape(*lead, 2, 2, 32)
    p1 = torch.stack(((packed >> 2) & 3, packed >> 6), dim=-2).reshape(*lead, 2, 2, 32)
    qh = p0[..., 0, :] | (p0[..., 1, :] << 2) | (p1[..., 0, :] << 4) | (p1[..., 1, :] << 6)
    return torch.cat((ql, qh.reshape(*lead, 64), c[..., 0, :], d), dim=-1)


def gguf_tile_k(rows: torch.Tensor, kind: str) -> torch.Tensor:
    """Q4_K, Q5_K or Q6_K rows (uint8 [..., n, k / 256 * block bytes], n a multiple of 32) as the tiles of type
    GGUF_TILED[kind] (csrc/gguf_gemv.cu, GQ4_KT, GQ5_KT and GQ6_KT): per tile of 32 rows and block of 256 values, the
    16-byte chunks of the block one after the other, each as the chunks of the 32 rows in the order of the lanes that
    hold them (row 32 t + 8 qp + 4 h + j at lane 16 h + 4 qp + j), the bytes of each 4-byte word of qh and qs in the
    order 0, 2, 1, 3 (Q6_K: the chunks of _q6_chunks, then the d of the 32 rows in the same order). Same shape;
    lossless (gguf_untile_k). The types of GGUF_IQ_TILED (n a multiple of 8) go to the 8-row tiles of
    GGUF_IQ_PLANES."""
    if kind in GGUF_IQ_TILED:
        n, width = rows.shape[-2:]
        perm = _iq_perm(kind, width // GGUF_IQ_PLANES[kind][0], rows.device)
        return rows.reshape(-1, n // 8, 8 * width)[..., perm].reshape(rows.shape)
    c = GGUF_TILED_CHUNKS[kind]
    n, width = rows.shape[-2:]
    if kind == "Q6_K":
        nb = width // 210
        blocks = rows.reshape(-1, n, nb, 210)
        b = _q6_chunks(blocks).reshape(-1, n // 32, 4, 2, 4, nb, c, 16).permute(0, 1, 5, 6, 3, 2, 4, 7)
        d = blocks[..., 208:].reshape(-1, n // 32, 4, 2, 4, nb, 2).permute(0, 1, 5, 3, 2, 4, 6)
        b = torch.cat((b.reshape(-1, n // 32, nb, c * 512), d.reshape(-1, n // 32, nb, 64)), dim=-1)
        return b.reshape(rows.shape)
    nb = width // (16 * c)
    b = _kt_words(rows.reshape(-1, n, nb, c, 4, 4))
    b = b.reshape(-1, n // 32, 4, 2, 4, nb, c, 16).permute(0, 1, 5, 6, 3, 2, 4, 7)
    return b.reshape(rows.shape)


def gguf_untile_k(rows: torch.Tensor, kind: str) -> tuple[torch.Tensor, str]:
    """The GGUF rows of rows tiled by gguf_tile_k (kind: the tiled type), and their GGUF type."""
    iq = next((b for b, t in GGUF_IQ_TILED.items() if t == kind), None)
    if iq is not None:
        n, width = rows.shape[-2:]
        inv = torch.argsort(_iq_perm(iq, width // GGUF_IQ_PLANES[iq][0], rows.device))
        return rows.reshape(-1, n // 8, 8 * width)[..., inv].reshape(rows.shape), iq
    base = next(b for b, t in GGUF_TILED.items() if t == kind)
    c = GGUF_TILED_CHUNKS[base]
    n, width = rows.shape[-2:]
    if base == "Q6_K":
        nb = width // 210
        t = rows.reshape(-1, n // 32, nb, 6720)
        ch = t[..., : c * 512].reshape(-1, n // 32, nb, c, 2, 4, 4, 16).permute(0, 1, 5, 4, 6, 2, 3, 7)
        d = t[..., c * 512 :].reshape(-1, n // 32, nb, 2, 4, 4, 2).permute(0, 1, 4, 3, 5, 2, 6)
        out = _q6_blocks(ch.reshape(-1, n, nb, c, 16), d.reshape(-1, n, nb, 2))
        return out.reshape(rows.shape), base
    nb = width // (16 * c)
    b = rows.reshape(-1, n // 32, nb, c, 2, 4, 4, 16).permute(0, 1, 5, 4, 6, 2, 3, 7)
    return _kt_words(b.reshape(-1, n, nb, c, 4, 4)).reshape(rows.shape), base


def gguf_untile_k_gpu(rows: torch.Tensor, kind: str, k: int) -> tuple[torch.Tensor, str]:
    """gguf_untile_k of tiles [n, bytes] on the GPU in one launch (seventy_gguf_untile_k; the 8-row tiles of
    GGUF_IQ_TILED: one gather)."""
    if kind in GGUF_IQ_TILED.values():
        return gguf_untile_k(rows, kind)
    out = torch.empty_like(rows)
    check("gguf_untile_k", lib().seventy_gguf_untile_k(out.data_ptr(), rows.data_ptr(), rows.shape[0], k,
                                                        GGUF_TYPE_IDS[kind], _stream(rows)))
    return out, next(b for b, t in GGUF_TILED.items() if t == kind)


def gguf_unplanar(rows: torch.Tensor, kind: str, k: int) -> torch.Tensor:
    """The GGUF rows of rows (uint8 [..., rows, bytes]) repacked by gguf_planar (kind: the repacked type), and the
    original type."""
    base = next(b for b, p in GGUF_PLANAR.items() if p == kind)
    from .. import gguf

    size, planes = GGUF_PLANES[base]
    nb = k // gguf.BLOCKS[base][0]
    lead = rows.shape[:-1]
    flat = rows.reshape(-1, rows.shape[-1])
    n = flat.shape[0]
    parts, off = [None] * len(planes), 0
    for i, (a, z) in enumerate(planes):
        parts[i] = flat[:, off : off + nb * (z - a)].reshape(n, nb, z - a)
        off += nb * (z - a)
    order = sorted(range(len(planes)), key=lambda i: planes[i][0])
    out = torch.cat([parts[i] for i in order], dim=2).reshape(n, nb * size)
    return out.reshape(*lead, out.shape[-1]), base


def gguf_dequant(rows: torch.Tensor, kind: str, k: int) -> torch.Tensor:
    """FP16 [rows, k] of GGUF blocks rows (uint8 [rows, bytes per row] on the GPU, type kind) (seventy_gguf_dequant,
    which also reads Q8_0T tiles; the planar types (Q6_KP, ...) and the K-quant tiles (Q4_KT, ...) go back to their
    GGUF type first)."""
    if kind in GGUF_PLANAR.values():
        rows, kind = gguf_unplanar(rows, kind, k)
    elif kind in GGUF_TILED.values() or kind in GGUF_IQ_TILED.values():
        rows, kind = gguf_untile_k_gpu(rows, kind, k) if rows.is_cuda else gguf_untile_k(rows, kind)
    out = torch.empty(rows.shape[0], k, dtype=torch.float16, device=rows.device)
    check("gguf_dequant", lib().seventy_gguf_dequant(out.data_ptr(), rows.data_ptr(), rows.shape[0], k,
                                                     GGUF_DEQUANT_TYPE_IDS[kind], _stream(rows)))
    return out


GGUF_PLANAR = {"Q6_K": "Q6_KP", "Q8_0": "Q8_0P", "IQ4_NL": "IQ4_NLP", "Q2_0": "Q2_0P"}
"""GGUF types that the exact kernel reads faster repacked into planes (gguf_planar), and the repacked type names."""
GGUF_PLANES = {"Q6_K": (210, ((0, 128), (128, 192), (192, 208), (208, 210))),
               "Q8_0": (34, ((2, 34), (0, 2))), "IQ4_NL": (18, ((2, 18), (0, 2))), "Q2_0": (18, ((2, 18), (0, 2)))}
"""Per type of GGUF_PLANAR: (bytes per block, the byte ranges of a block in plane order). A repacked row holds plane
by plane the ranges of all its blocks, padded to a multiple of 16 bytes (the kernel's GQ6_KP and GPlanarHeadD traits
read them)."""
GGUF_MMVQ_TYPE_IDS = {k: v for k, v in GGUF_TYPE_IDS.items()
                      if k not in GGUF_PLANAR.values() and k not in GGUF_TILED.values()
                      and k not in GGUF_IQ_TILED.values() and k != "Q8_0T"
                      and not k.startswith("ROW_")}


def gguf_q8_1(x: torch.Tensor) -> torch.Tensor:
    """The Q8_1 blocks (uint8 [rows, k / 32 * 36]) of FP16 x [rows, k] (k a multiple of 32), for gguf_mmvq
    (seventy_gguf_q8_1)."""
    _expect(x, "x", torch.float16)
    rows, k = x.shape
    out = torch.empty(rows, k // 32 * 36, dtype=torch.uint8, device=x.device)
    check("gguf_q8_1", lib().seventy_gguf_q8_1(out.data_ptr(), x.data_ptr(), rows, x.stride(0), k, _stream(x)))
    return out


def gguf_mmvq(xq: torch.Tensor, weight: torch.Tensor, kind: str, k: int, out: torch.Tensor, plan: tuple | None = None,
              row_div: int = 1, pair_weight: torch.Tensor | None = None, compact: int = 0,
              ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """GGUF weights times Q8_1 activation rows xq (gguf_q8_1) on the int8 dot product (seventy_gguf_mmvq). Without a
    plan: weight uint8 [n, bytes per row], xq of 1 to 8 rows, out FP16 [rows, >= n]. With the plan of moe_plan
    (slots of up to 8 pairs): as gguf_moe, weight [experts, n, bytes per row] or the pointer table ptrs."""
    n = weight.shape[-2] if plan is not None else weight.shape[0]
    stride = weight.stride(0) if plan is not None else 0
    if plan is None:
        cols = xq.shape[0]
        code = lib().seventy_gguf_mmvq(out.data_ptr(), out.stride(0), xq.data_ptr(), 1, k, n, cols,
                                       GGUF_MMVQ_TYPE_IDS[kind], None, weight.data_ptr(), 0, None, None, None, None,
                                       None, 1, None, 0, _stream(xq))
    else:
        order, slot_expert, slot_start, slot_count, num, max_slots = plan
        code = lib().seventy_gguf_mmvq(
            out.data_ptr(), out.stride(0), xq.data_ptr(), row_div, k, n, 0, GGUF_MMVQ_TYPE_IDS[kind],
            ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), stride, order.data_ptr(),
            slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
            pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(xq))
    check("gguf_mmvq", code)
    return out


def gguf_mmvq_rows(xq: torch.Tensor, weight: torch.Tensor, kind: str, k: int, out: torch.Tensor,
                   plan: tuple | None = None, row_div: int = 1, pair_weight: torch.Tensor | None = None,
                   compact: int = 0, ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """gguf_mmvq with whole warps per weight row (seventy_gguf_mmvq_rows): the same arguments and output."""
    n = weight.shape[-2] if plan is not None else weight.shape[0]
    if plan is None:
        code = lib().seventy_gguf_mmvq_rows(out.data_ptr(), out.stride(0), xq.data_ptr(), 1, k, n, xq.shape[0],
                                            GGUF_MMVQ_TYPE_IDS[kind], None, weight.data_ptr(), 0, None, None, None,
                                            None, None, 1, None, 0, _stream(xq))
    else:
        order, slot_expert, slot_start, slot_count, num, max_slots = plan
        code = lib().seventy_gguf_mmvq_rows(
            out.data_ptr(), out.stride(0), xq.data_ptr(), row_div, k, n, 0, GGUF_MMVQ_TYPE_IDS[kind],
            ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), weight.stride(0), order.data_ptr(),
            slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
            pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(xq))
    check("gguf_mmvq_rows", code)
    return out


def gguf_gate_up(xq: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, kind: str, k: int, plan: tuple, pairs: int,
                 row_div: int, gate_ptrs: torch.Tensor | None = None, up_ptrs: torch.Tensor | None = None,
                 addend: torch.Tensor | None = None, act: torch.Tensor | None = None):
    """The Q8_1 blocks [pairs, inter / 32 * 36] of silu(gate) * up of a plan's experts (seventy_gguf_gate_up): gate
    and up uint8 [experts, inter, bytes per row] of one GGUF type, xq the Q8_1 rows of the tokens. addend: the LoRA
    terms of the gate and up products (FP32 [pairs, 2 inter], gate then up; LoraRuntime.expert_addend), added to the
    FP16 products before SwiGLU (seventy_gguf_gate_up_lora); act: FP16 [pairs, inter] for the SwiGLU rows before their
    Q8_1 rounding (the input of the down product's terms)."""
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    inter = gate.shape[-2]
    hq = torch.empty(pairs, inter // 32 * 36, dtype=torch.uint8, device=xq.device)
    args = (hq.data_ptr(), xq.data_ptr(), row_div, k, inter, GGUF_MMVQ_TYPE_IDS[kind],
            gate_ptrs.data_ptr() if gate_ptrs is not None else None, gate.data_ptr(),
            up_ptrs.data_ptr() if up_ptrs is not None else None, up.data_ptr(), gate.stride(0), order.data_ptr(),
            slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots)
    if addend is None and act is None:
        check("gguf_gate_up", lib().seventy_gguf_gate_up(*args, _stream(xq)))
        return hq
    for t, shape, dtype in ((addend, (pairs, 2 * inter), torch.float32), (act, (pairs, inter), torch.float16)):
        if t is not None and (tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous() or not t.is_cuda):
            raise ValueError(f"gguf_gate_up: addend must be FP32 {[pairs, 2 * inter]} and act FP16 {[pairs, inter]} "
                             "contiguous CUDA tensors")
    check("gguf_gate_up_lora", lib().seventy_gguf_gate_up_lora(
        *args, addend.data_ptr() if addend is not None else None, act.data_ptr() if act is not None else None,
        _stream(xq)))
    return hq


def gguf_moe_gemm(x: torch.Tensor, weight: torch.Tensor, kind: str, k: int, out: torch.Tensor, plan: tuple,
                  row_div: int = 1, pair_weight: torch.Tensor | None = None, compact: int = 0,
                  ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """The prefill form of gguf_gemv with a plan (moe_plan_large, slots of up to 64 pairs): the same arguments and
    output, on the tiled tensor-core kernel (seventy_gguf_moe_gemm)."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    check("gguf_moe_gemm", lib().seventy_gguf_moe_gemm(
        out.data_ptr(), out.stride(0), x.data_ptr(), row_div, k, weight.shape[-2], GGUF_TYPE_IDS[kind],
        ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), weight.stride(0), order.data_ptr(),
        slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
        pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x)))
    return out


def gguf_gemv_swiglu(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, kind: str, k: int, out: torch.Tensor,
                     plan: tuple, row_div: int = 1, compact: int = 0, gate_ptrs: torch.Tensor | None = None,
                     up_ptrs: torch.Tensor | None = None, variant: int = 0,
                     addend: torch.Tensor | None = None) -> torch.Tensor:
    """silu(x gate^T) * (x up^T) of a plan's experts in one launch of the exact kernel (seventy_gguf_gemv_swiglu):
    gate and up uint8 [experts, n, bytes per row] of one GGUF type, out FP16 [pairs, n] (as gguf_gemv into the two
    halves of one row, then silu_mul, bit for bit). variant: the kernel of the i-quant tiles (gguf_swiglu_variant;
    every variant gives the same bits). addend: the LoRA terms of the gate and up products (FP32 [rows of out, 2 n],
    gate then up; LoraRuntime.expert_addend), added to the FP16 products before SwiGLU in the same launch
    (seventy_gguf_gemv_swiglu_lora), as moe_terms adds them to the halves of the separate products."""
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    n = gate.shape[-2]
    compact |= variant << 16
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    args = (out.data_ptr(), out.stride(0), x.data_ptr(), row_div, k, n, 0, GGUF_TYPE_IDS[kind],
            gate_ptrs.data_ptr() if gate_ptrs is not None else None, gate.data_ptr(),
            up_ptrs.data_ptr() if up_ptrs is not None else None, up.data_ptr(), gate.stride(0), order.data_ptr(),
            slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots, compact)
    if addend is None:
        check("gguf_gemv_swiglu", lib().seventy_gguf_gemv_swiglu(*args, _stream(x)))
        return out
    if addend.dtype != torch.float32 or not addend.is_cuda or not addend.is_contiguous() or \
            tuple(addend.shape) != (out.shape[0], 2 * n):
        raise ValueError(f"gguf_gemv_swiglu: addend must be a contiguous FP32 CUDA tensor {[out.shape[0], 2 * n]}")
    check("gguf_gemv_swiglu_lora", lib().seventy_gguf_gemv_swiglu_lora(*args, addend.data_ptr(), _stream(x)))
    return out


def gguf_gemv_fits(kind: str, k: int) -> bool:
    """Whether the exact GGUF kernel (gguf_gemv) takes weights of kind with rows of k values."""
    return kind in GGUF_TYPE_IDS and bool(lib().seventy_gguf_gemv_type(GGUF_TYPE_IDS[kind], k))


def gguf_exact(kind: str, k: int, what: str, instead: str) -> bool:
    """gguf_gemv_fits(kind, k) for the weights `what` of a model on a GPU. When the exact kernel does not take them,
    reports the reason and the path that they take instead (seventy.fallbacks). The kernel has every GGUF block type
    and takes rows of a multiple of 64 values."""
    if gguf_gemv_fits(kind, k):
        return True
    reason = (f"rows of {k} values (the exact kernel takes multiples of 64)" if gguf_gemv_fits(kind, 1 << 14)
              else "the exact kernel does not have this type")
    fallbacks.report(f"{what} in GGUF {kind}: {reason}; {instead}")
    return False


GGUF_SPLIT_ROWS = {"Q2_K": 16, "Q3_K": 16}
"""Dense products of these types with more activation rows than the value run in launches of that many rows: the
kernel variants for 17 to 32 rows of these types spill registers (Q2_K at 32 rows: 196 us in one launch, 127 us in
two). Each row keeps its bits."""


def gguf_dense_rows(kind: str, k: int) -> int:
    """The most rows of x of one unplanned gguf_gemv call on layout kind with rows of k values: 64 for Q2_0P with k a
    multiple of 1024 from 2048 (csrc q2p_dense), 32 for the other layouts (Q8_0T: layers.GGUF_Q8_ROWS)."""
    return 64 if kind == "Q2_0P" and k % 1024 == 0 and k >= 2048 else 32


GGUF_PAIR_STEPS = (2, 4, 8, 16, 32, 64, 128, 256, 512)
"""Local pairs of a decode step (local_pairs: tokens x experts per token x the rank's share of the experts) of the
entries of GGUF_INT8_TABLE, GGUF_INT8_SWIGLU_TABLE and GGUF_SWIGLU_TABLE: a step takes the entry of the least of these
that holds its local pairs (0, the exact or default kernel, past the last). The speed of the planned kernels follows
the pairs of a launch, not the tokens: the same best config and gain at 8 local pairs from 1 token over all 256 experts
of a rank and from 2 tokens over 128 of 256 (one V100, Qwen4 35B-A3B down, Q4_K, Q5_K and Q6_K)."""


def local_pairs(tokens: int, top_k: int, local: int, experts: int) -> int:
    """The expected token-expert pairs of a decode step of tokens tokens on this rank's local of experts experts (top_k
    experts per token), at least 1; 0 without tokens."""
    return max(1, math.ceil(tokens * top_k * local / experts)) if tokens > 0 else 0


def _pair_entry(table: dict, kind: str, n: int, k: int, pairs: int) -> int:
    """The entry of table for layout kind (n rows of k values) and a step of pairs local pairs (GGUF_PAIR_STEPS); 0 for
    a shape outside the table, no pairs or more than the last step."""
    entries = table.get((kind, n, k))
    if entries is None or not 0 < pairs <= GGUF_PAIR_STEPS[-1]:
        return 0
    return entries[next(i for i, p in enumerate(GGUF_PAIR_STEPS) if p >= pairs)]


GGUF_INT8_TABLE: dict[tuple[str, int, int], tuple[int, ...]] = {
    ('IQ1_MT', 768, 4096): (0, 0, 0, 3, 3, 3, 7, 11, 11),
    ('IQ1_MT', 2048, 512): (25, 21, 21, 17, 17, 17, 17, 17, 1),
    ('IQ1_MT', 2304, 2304): (29, 25, 21, 17, 21, 17, 17, 17, 1),
    ('IQ1_MT', 4096, 768): (0, 25, 21, 17, 17, 17, 17, 17, 17),
    ('IQ1_ST', 768, 4096): (0, 0, 0, 0, 0, 3, 7, 11, 11),
    ('IQ1_ST', 2048, 512): (9, 21, 21, 17, 17, 17, 17, 17, 17),
    ('IQ1_ST', 2304, 2304): (29, 25, 5, 17, 17, 17, 17, 17, 1),
    ('IQ1_ST', 4096, 768): (0, 25, 17, 17, 17, 17, 17, 17, 17),
    ('IQ2_ST', 768, 4096): (0, 0, 0, 3, 3, 3, 7, 11, 11),
    ('IQ2_ST', 2048, 512): (9, 9, 5, 1, 1, 1, 1, 1, 1),
    ('IQ2_ST', 2304, 2304): (13, 9, 5, 1, 1, 1, 1, 1, 1),
    ('IQ2_ST', 4096, 768): (0, 9, 7, 1, 1, 1, 1, 1, 1),
    ('IQ2_XST', 768, 4096): (0, 0, 0, 3, 5, 3, 5, 17, 5),
    ('IQ2_XST', 2048, 512): (9, 9, 5, 17, 17, 17, 17, 17, 17),
    ('IQ2_XST', 2304, 2304): (29, 9, 5, 17, 17, 17, 17, 17, 17),
    ('IQ2_XST', 4096, 768): (0, 0, 17, 17, 17, 17, 17, 17, 17),
    ('IQ2_XXST', 768, 4096): (0, 0, 9, 9, 5, 9, 5, 5, 5),
    ('IQ2_XXST', 2048, 512): (9, 5, 5, 1, 1, 1, 1, 1, 1),
    ('IQ2_XXST', 2304, 2304): (9, 9, 5, 5, 5, 5, 5, 1, 1),
    ('IQ2_XXST', 4096, 768): (0, 5, 1, 1, 1, 1, 17, 17, 17),
    ('IQ3_ST', 768, 4096): (0, 0, 0, 0, 0, 0, 7, 11, 11),
    ('IQ3_ST', 2048, 512): (25, 0, 7, 1, 0, 1, 1, 1, 0),
    ('IQ3_ST', 2304, 2304): (0, 0, 0, 1, 11, 11, 11, 11, 1),
    ('IQ3_ST', 4096, 768): (0, 0, 0, 0, 0, 0, 0, 11, 1),
    ('IQ3_XXST', 768, 4096): (0, 0, 0, 0, 0, 0, 7, 11, 11),
    ('IQ3_XXST', 2048, 512): (0, 0, 5, 17, 17, 17, 17, 17, 17),
    ('IQ3_XXST', 2304, 2304): (0, 0, 0, 17, 17, 17, 1, 1, 1),
    ('IQ3_XXST', 4096, 768): (0, 0, 0, 0, 17, 17, 17, 17, 17),
    ('IQ4_XST', 768, 4096): (0, 0, 0, 0, 0, 0, 7, 11, 11),
    ('IQ4_XST', 2048, 512): (0, 0, 7, 0, 0, 0, 0, 0, 11),
    ('IQ4_XST', 2304, 2304): (0, 0, 0, 11, 11, 11, 11, 11, 11),
    ('Q4_KT', 768, 4096): (0, 13, 0, 9, 5, 1, 1, 1, 1),
    ('Q4_KT', 2048, 512): (9, 5, 1, 1, 0, 0, 0, 0, 0),
    ('Q4_KT', 2304, 2304): (13, 9, 1, 1, 1, 1, 1, 1, 1),
    ('Q4_KT', 4096, 768): (0, 5, 0, 0, 0, 0, 0, 0, 0),
    ('Q5_0', 2304, 1152): (3, 3, 7, 11, 11, 11, 11, 11, 11),
    ('Q5_0', 2560, 640): (0, 0, 0, 0, 0, 0, 0, 11, 11),
    ('Q5_KT', 768, 4096): (0, 0, 0, 9, 5, 0, 0, 0, 0),
    ('Q5_KT', 2048, 512): (9, 9, 0, 0, 0, 0, 0, 0, 0),
    ('Q5_KT', 2304, 2304): (9, 0, 5, 1, 0, 0, 0, 0, 0),
    ('Q5_KT', 4096, 768): (0, 5, 0, 0, 0, 0, 0, 0, 0),
    ('Q6_KT', 768, 4096): (0, 0, 0, 9, 0, 0, 0, 0, 0),
    ('Q6_KT', 2048, 512): (9, 9, 5, 0, 0, 0, 0, 0, 0),
    ('Q6_KT', 2304, 2304): (13, 9, 9, 5, 0, 0, 0, 5, 5),
    ('Q6_KT', 4096, 768): (0, 5, 0, 0, 0, 0, 0, 0, 0),
    ('Q8_0P', 2048, 512): (0, 0, 7, 11, 0, 0, 0, 0, 0),
    ('Q8_0P', 2304, 1152): (3, 3, 11, 13, 13, 13, 13, 7, 7),
    ('Q8_0P', 2560, 640): (0, 0, 3, 9, 9, 0, 0, 0, 0),
}
"""The int8 configs of gguf_gemv (its int8 argument) per expert layout, rows n and values per row k, one per entry of
GGUF_PAIR_STEPS: the fastest of the 11 configs of the int8 kernels where it measured at least 2 % faster than the
exact kernel (5 % for a step that one run alone measured: single runs vary up to 5 %), else 0 (the exact products).
Kernel benchmarks on one V100 (CUDA graphs of 16 routings, median of 3 rounds), synthetic weights of each layout,
with all experts local (1 to 64 tokens) and with a quarter, a third or half of them (1 to 8 tokens): the routed
experts of Mistral 5 Nano (4096 x 768, 768 x 4096), Inkling 2 Mini (2304 x 2304; 2304 x 1152 down in Q5_0 and
Q8_0), the down projection of Qwen4 35B-A3B (2048 x 512) and of Qwen3.8 Flash-Next (2560 x 640 in Q8_0 and Q5_0).
The gate and up of the Qwen-family MoE: see GGUF_INT8_SWIGLU_TABLE. A layout and shape that is not in the table keeps
the exact products."""


GGUF_SWIGLU_TABLE: dict[tuple[str, int, int], tuple[int, ...]] = {
    ('IQ1_MT', 512, 2048): (0, 0, 0, 0, 2, 2, 2, 2, 2),
    ('IQ2_ST', 512, 2048): (1, 0, 0, 0, 0, 0, 0, 0, 0),
    ('IQ2_XST', 640, 2560): (0, 0, 0, 0, 3, 3, 3, 3, 3),
    ('IQ3_ST', 512, 2048): (1, 0, 1, 1, 1, 1, 1, 0, 0),
    ('IQ3_XXST', 512, 2048): (1, 0, 0, 0, 0, 0, 0, 0, 0),
}
"""The kernel of gguf_gemv_swiglu (its variant argument) per i-quant tile layout, rows n and values per row k, one per
entry of GGUF_PAIR_STEPS: 0 the default rule of iq_decode in csrc/gguf_gemv.cu; 1 the general kernel; 2
gguf_iq_kernel with all steps staged; 3 gguf_iq_kernel with the steps staged in chunks of 2. Every variant adds the
same sums as the general kernel (the same bits in any step). Entries where a variant measured at least 5 % faster
than the default (the spread of single runs), with all experts local and with a quarter of them, as GGUF_INT8_TABLE:
the gate and up of Qwen4 35B-A3B (512 x 2048: IQ1_M -6 to -11 % from 32 pairs; IQ3_S -5 to -9 % on the general
kernel; IQ2_S and IQ3_XXS -8 to -9 % on it at 2 pairs) and Qwen3.8 Flash-Next (640 x 2560: IQ2_XS -5 to -8 % from 32
pairs)."""


GGUF_INT8_SWIGLU_TABLE: dict[tuple[str, int, int], tuple[int, ...]] = {
    ('IQ1_MT', 512, 2048): (0, 0, 0, 0, 0, 0, 21, 21, 17),
    ('IQ1_MT', 640, 2560): (0, 0, 0, 0, 0, 0, 21, 21, 21),
    ('IQ1_ST', 512, 2048): (0, 0, 0, 0, 0, 0, 0, 17, 17),
    ('IQ1_ST', 640, 2560): (0, 0, 0, 0, 0, 0, 21, 21, 21),
    ('IQ2_ST', 512, 2048): (0, 0, 0, 0, 0, 0, 7, 7, 1),
    ('IQ2_ST', 640, 2560): (0, 0, 0, 0, 0, 0, 7, 7, 7),
    ('IQ2_XST', 512, 2048): (0, 0, 0, 0, 0, 0, 0, 17, 17),
    ('IQ2_XST', 640, 2560): (0, 0, 0, 0, 0, 0, 9, 7, 5),
    ('IQ2_XXST', 512, 2048): (0, 0, 0, 0, 0, 9, 5, 5, 1),
    ('IQ2_XXST', 640, 2560): (0, 0, 0, 0, 0, 0, 5, 5, 5),
    ('IQ3_XXST', 640, 2560): (0, 0, 0, 0, 0, 0, 0, 0, 7),
}
"""The int8 configs of gguf_gemv for gate and up of the Qwen-family MoE (moe.MoE, one GGUF type) per layout, rows n
and values per row k, one per entry of GGUF_PAIR_STEPS: gate and up each on the int8 kernel, then SwiGLU, where that
measured faster than the fastest exact variant (2 %, 5 % for a step of one run), else 0 (the fused exact kernel).
Same benchmarks as GGUF_SWIGLU_TABLE: faster only from 64 local pairs (8 to 27 %), slower below for every layout of
the two shapes."""


def gguf_int8_swiglu_config(kind: str, n: int, k: int, pairs: int) -> int:
    """The int8 config of gate and up (GGUF_INT8_SWIGLU_TABLE) for a decode step of pairs local pairs (local_pairs); 0:
    the fused exact kernel (also in the row-invariant mode without PROMPT_DEFAULT, as gguf_int8_config)."""
    return 0 if ROW_INVARIANT and not PROMPT_DEFAULT else _pair_entry(GGUF_INT8_SWIGLU_TABLE, kind, n, k, pairs)


def gguf_swiglu_variant(kind: str, n: int, k: int, pairs: int) -> int:
    """The variant of gguf_gemv_swiglu (GGUF_SWIGLU_TABLE) for a decode step of pairs local pairs (local_pairs) on gate
    and up of layout kind (n rows of k values); 0: the default rule."""
    return _pair_entry(GGUF_SWIGLU_TABLE, kind, n, k, pairs)


GGUF_DENSE_ROWS = (1, 2, 4, 8)
"""Rows of x of the entries of GGUF_INT8_DENSE_TABLE (a product takes the entry of the least of these that holds its
rows; more than 8 rows stay exact)."""
GGUF_INT8_DENSE_TABLE: dict[tuple[str, int, int], tuple[int, ...]] = {
}
"""The int8 configs of gguf_gemv for dense GGUF products (layers.Linear, the plan of one slot: gguf_row_plan) per
layout, rows n and values per row k, one per entry of GGUF_DENSE_ROWS, where they decode faster than the exact kernel
in the engine; else 0. Empty: on the per-GPU dense products of Mistral 5 Nano UD-IQ2_XXS on 3 GPUs the int8 configs
were 7 to 52 % faster in a kernel benchmark (each product alone), but the engine with them decoded 5.6 % slower at 1
stream and the same within the spread between starts at 4 and 8 streams (two starts of each setting)."""
_ROW_PLANS: dict = {}


def gguf_row_plan(rows: int, device: torch.device) -> tuple:
    """The plan of one slot of rows rows of x in order (1 to 8; compact 3 in gguf_gemv) for the dense int8 products,
    made once per device (the first call: when a layer loads, outside CUDA graph capture)."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    if key not in _ROW_PLANS:
        order = torch.arange(8, dtype=torch.int32, device=device)
        zero = torch.zeros(1, dtype=torch.int32, device=device)
        one = torch.ones(1, dtype=torch.int32, device=device)
        _ROW_PLANS[key] = [(order, zero, zero, torch.full((1,), r, dtype=torch.int32, device=device), one, 1)
                           for r in range(1, 9)]
    return _ROW_PLANS[key][rows - 1]


def int8_tokens(tokens: int) -> int:
    """The tokens of the step whose int8 configs (GGUF_INT8_TABLE, GGUF_INT8_SWIGLU_TABLE, GGUF_INT8_DENSE_TABLE) a
    decode or verify step of tokens tokens takes: 1 in the row-invariant mode with PROMPT_DEFAULT (--exact-drafts with
    --gguf-int8: a config gives each pair and row the same bits in any plan, so every row gets the products of a
    1-token step at the default settings), else tokens."""
    return 1 if ROW_INVARIANT and PROMPT_DEFAULT and tokens > 0 else tokens


def gguf_int8_dense_config(kind: str, n: int, k: int, rows: int) -> int:
    """The int8 config of a dense product of rows rows of x on layout kind (n rows of k values):
    GGUF_INT8_DENSE_TABLE, 0 (exact) for a shape outside it, more than 8 rows or the row-invariant mode without
    PROMPT_DEFAULT (as gguf_int8_config; the caller gives the rows of int8_tokens)."""
    entries = GGUF_INT8_DENSE_TABLE.get((kind, n, k))
    if (ROW_INVARIANT and not PROMPT_DEFAULT) or entries is None or not 0 < rows <= GGUF_DENSE_ROWS[-1]:
        return 0
    return entries[next(i for i, r in enumerate(GGUF_DENSE_ROWS) if r >= rows)]


def gguf_int8_config(kind: str, n: int, k: int, pairs: int) -> int:
    """The int8 config of gguf_gemv (GGUF_INT8_TABLE) for the decode products of a plan of pairs local pairs
    (local_pairs) on experts of layout kind (n rows of k values); 0: the exact products. Always 0 in the row-invariant
    mode without PROMPT_DEFAULT (--repeatable): the tables pick by the step size, so a row would change its products
    with the batch. With PROMPT_DEFAULT (--exact-drafts) the callers give the pairs of a 1-token step (int8_tokens)."""
    return 0 if ROW_INVARIANT and not PROMPT_DEFAULT else _pair_entry(GGUF_INT8_TABLE, kind, n, k, pairs)


def gguf_gemv(x: torch.Tensor, weight: torch.Tensor, kind: str, k: int, out: torch.Tensor, plan: tuple | None = None,
              row_div: int = 1, pair_weight: torch.Tensor | None = None, compact: int = 0,
              ptrs: torch.Tensor | None = None, rows: int = 8, int8: int = 0) -> torch.Tensor:
    """GGUF weights times FP16 activation rows x [*, k], exact (seventy_gguf_gemv): the arguments and the output of
    gguf_mmvq, with x itself instead of its Q8_1 blocks; without a plan, out may also be FP32 (logits). rows: pairs per
    slot of the plan, 8 or 32 (prefill, moe_plan_large). int8: an int8 config (gguf_int8_config) for a plan of slots of
    up to 8 pairs: the products of the layouts of the int8 kernels on int8 dot products, the activations rounded to
    Q8_1 per 32 values (as gguf_q8_1); 0 or another layout: exact."""
    if rows > 8:
        compact |= 8
    elif plan is not None and int8:
        compact |= int8 << 16
    _expect(x, "x", torch.float16)
    x = x.contiguous()
    n = weight.shape[-2] if plan is not None else weight.shape[0]
    if plan is None and kind in GGUF_SPLIT_ROWS and x.shape[0] > GGUF_SPLIT_ROWS[kind]:
        part = GGUF_SPLIT_ROWS[kind]
        for r0 in range(0, x.shape[0], part):
            gguf_gemv(x[r0 : r0 + part], weight, kind, k, out[r0 : r0 + part])
        return out
    if plan is None:
        code = lib().seventy_gguf_gemv(out.data_ptr(), out.stride(0), x.data_ptr(), 1, k, n, x.shape[0],
                                       GGUF_TYPE_IDS[kind], None, weight.data_ptr(), 0, None, None, None, None, None,
                                       1, None, 4 if out.dtype == torch.float32 else 0, _stream(x))
    else:
        order, slot_expert, slot_start, slot_count, num, max_slots = plan
        code = lib().seventy_gguf_gemv(
            out.data_ptr(), out.stride(0), x.data_ptr(), row_div, k, n, 0, GGUF_TYPE_IDS[kind],
            ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), weight.stride(0), order.data_ptr(),
            slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
            pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x))
    check("gguf_gemv", code)
    return out


def gguf_gather(ids: torch.Tensor, h0: int, h1: int, rows: torch.Tensor, row_base: int, dim: int,
                kind: str) -> torch.Tensor:
    """FP16 [tokens, (h1 - h0) * dim] rows ids[:, h0:h1] - row_base of a GGUF table rows (uint8 [rows, bytes], for
    example in pinned host memory) (seventy_gguf_gather)."""
    t = ids.shape[0]
    out = torch.empty(t, (h1 - h0) * dim, dtype=torch.float16, device=ids.device)
    check("gguf_gather", lib().seventy_gguf_gather(out.data_ptr(), ids.data_ptr(), ids.shape[1], h0, h1, t,
                                                   rows.data_ptr(), row_base, dim, GGUF_DEQUANT_TYPE_IDS[kind],
                                                   _stream(ids)))
    return out


def gguf_moe(x: torch.Tensor, row_div: int, weight: torch.Tensor, kind: str, k: int, plan: tuple, out: torch.Tensor,
             pair_weight: torch.Tensor | None = None, compact: int = 0,
             ptrs: torch.Tensor | None = None) -> torch.Tensor:
    """moe_gemm for experts in a GGUF format (seventy_gguf_moe): weight uint8 [experts, n, bytes per row] (or the
    pointer table ptrs of each expert's rows), the plan of moe_plan with slots of up to 8 pairs; out FP16 [rows, >= n]
    (its row stride is kept), or FP32 [pairs, n] times pair_weight."""
    _expect(x, "x", torch.float16)
    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    n = weight.shape[1]
    check("gguf_moe", lib().seventy_gguf_moe(
        out.data_ptr(), out.stride(0), x.contiguous().data_ptr(), row_div, k, n, GGUF_TYPE_IDS[kind],
        ptrs.data_ptr() if ptrs is not None else None, weight.data_ptr(), weight.stride(0), order.data_ptr(),
        slot_expert.data_ptr(), slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots,
        pair_weight.data_ptr() if pair_weight is not None else None, compact, _stream(x)))
    return out


def moe_plan_large(ids: torch.Tensor, e0: int, e1: int, per: int) -> tuple:
    """moe_plan for any number of pairs, with PyTorch on the GPU (no host synchronization): the local pairs in
    order of (local expert, pair), slots of at most per pairs, and rows int32 [pairs] (each local pair's position in
    the order, -1 for other pairs). Returns (plan, rows, local pairs = the GPU count of the local pairs)."""
    pairs = ids.numel()
    dev = ids.device
    experts = e1 - e0
    ids = ids.long()
    local = (ids >= e0) & (ids < e1)
    le = torch.where(local, ids - e0, torch.full_like(ids, experts))
    order = torch.argsort(le * pairs + torch.arange(pairs, device=dev)).int()
    counts = torch.zeros(experts + 1, dtype=torch.long, device=dev).scatter_add_(0, le, torch.ones_like(le))[:experts]
    per_e = (counts + per - 1) // per
    slot_end = torch.cumsum(per_e, 0)
    off = torch.cumsum(counts, 0) - counts
    max_slots = max(1, -(-pairs // per) + min(experts, pairs))
    s = torch.arange(max_slots, device=dev)
    e = torch.searchsorted(slot_end, s, right=True).clamp(max=max(experts - 1, 0))
    j = s - (slot_end[e] - per_e[e])
    start = off[e] + j * per
    count = torch.clamp(counts[e] - j * per, 0, per)
    num = slot_end[-1:].int() if experts else torch.zeros(1, dtype=torch.int32, device=dev)
    rows = torch.full((pairs,), -1, dtype=torch.int32, device=dev)
    rows[order.long()] = torch.arange(pairs, dtype=torch.int32, device=dev)
    rows = torch.where(local, rows, torch.full_like(rows, -1))
    plan = (order, e.int(), start.int(), count.int(), num, max_slots)
    return plan, rows, counts.sum()


def hc_norm(h: torch.Tensor, weight: torch.Tensor, hc: int, eps: float) -> torch.Tensor:
    """RMS norm of each of the hc streams of h FP32 [rows, hc * hidden], times weight FP32 [hc * hidden]: FP16."""
    _expect(h, "h", torch.float32)
    h = h.contiguous()
    rows = h.shape[0]
    out = torch.empty(h.shape, dtype=torch.float16, device=h.device)
    check("hc_norm", lib().seventy_hc_norm(out.data_ptr(), h.data_ptr(), weight.data_ptr(), rows, hc,
                                           h.shape[1] // hc, eps, _stream(h)))
    return out


def hc_act(d: torch.Tensor, rank: int, hc: int, inject: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(silu(d[:, :rank] / hc) FP16, 2 sigmoid(d[:, rank:rank + hc] / hc) FP32 or None) of d FP32 [rows, >= rank]."""
    _expect(d, "d", torch.float32)
    d = d.contiguous()
    rows = d.shape[0]
    s = torch.empty(rows, rank, dtype=torch.float16, device=d.device)
    w = torch.empty(rows, hc, dtype=torch.float32, device=d.device) if inject else None
    check("hc_act", lib().seventy_hc_act(s.data_ptr(), w.data_ptr() if w is not None else None, d.data_ptr(), rows,
                                         rank, hc, d.shape[1], _stream(d)))
    return s, w


def hc_combine(u: torch.Tensor, n: torch.Tensor, hc: int) -> torch.Tensor:
    """mean over streams of sigmoid(u) * n (u FP32, n FP16 [rows, hc * hidden]): FP16 [rows, hidden]."""
    _expect(u, "u", torch.float32)
    _expect(n, "n", torch.float16)
    rows, width = n.shape
    x = torch.empty(rows, width // hc, dtype=torch.float16, device=n.device)
    check("hc_combine", lib().seventy_hc_combine(x.data_ptr(), u.contiguous().data_ptr(), n.contiguous().data_ptr(),
                                                 rows, hc, width // hc, _stream(n)))
    return x


HC_ROWS = 3
"""Most rows the model sends to hc_down and hc_up_combine (they take up to 8): above it cuBLAS is faster (measured
with cold weights on the V100)."""
HC_WIDE_ROWS = 16
"""Most rows of one launch of the sliced hc_down (with work), hc_up_combine and their Q8_0 forms (hc_down_q8,
hc_up_combine_q8): 9 to 16 rows add in groups of 8 rows as the launches of 1 to 8 rows do (the row-invariant mode's
hyper-connections)."""


_HC_WORK: dict = {}


HC_PARTS = 4
"""Most launches of HC_WIDE_ROWS rows of a row-invariant hyper-connection that run at once, each on its own stream and
split workspace (hc_split_work slot): one V100, FP16 and Q8_0 weights at 17 to 64 rows, 0.69 to 0.92 of the time of
the same launches one after another (the same bits)."""


def hc_split_work(device: torch.device, c_used: int, k: int, slot: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """The workspace and zeroed counters of the sliced hc_down (seventy_hc_down_split, seventy_hc_down_split_q8) and of
    hc_down_q8_mma on device, shared by the hyper-connections of the device (one stream at a time per slot: slots 1 to
    HC_PARTS - 1 for the launches that run beside slot 0) and grown to fit c_used rows of k values. Call it when the
    model loads: a CUDA graph capture must not make it."""
    device = torch.device(device)
    need = max(lib().seventy_hc_split_workspace(c_used, k), lib().seventy_hc_q8_mma_workspace(c_used, k))
    groups = (c_used + 7) // 8
    key = device if slot == 0 else (device, slot)
    have = _HC_WORK.get(key)
    if have is None or have[0].numel() * 4 < need or have[1].numel() < groups:
        _HC_WORK[key] = (torch.empty(need // 4 + 4, dtype=torch.float32, device=device),
                         torch.zeros(max(groups, 64), dtype=torch.int32, device=device))
    return _HC_WORK[key]


def hc_down(h: torch.Tensor, norm: torch.Tensor, first: torch.Tensor, c_used: int, rank: int, hc: int,
            eps: float, work: tuple[torch.Tensor, torch.Tensor] | None = None
            ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """The norm, the first product and the act step of a hyper-connection in one launch (seventy_hc_down): of the
    streams h FP32 [rows, hc * hidden] (1 to HC_ROWS rows) with the norm weight FP32 [hc * hidden] (already 1 + w) and
    the first c_used rows of first (FP16 [>= c_used, hc * hidden], row-major), (s = silu(d / hc) FP32 [rows, rank],
    2 sigmoid(d / hc) FP32 [rows, hc] or None, the stream scales rs FP32 [rows, hc]). work (hc_split_work, up to
    HC_WIDE_ROWS rows): the weight rows in slices over more blocks (seventy_hc_down_split), the same values up to the
    order of the FP32 sums."""
    _expect(h, "h", torch.float32)
    _expect(first, "first", torch.float16)
    h = h.contiguous()
    rows, k = h.shape
    rs = torch.empty(rows, hc, dtype=torch.float32, device=h.device)
    s = torch.empty(rows, rank, dtype=torch.float32, device=h.device)
    w = torch.empty(rows, hc, dtype=torch.float32, device=h.device) if c_used > rank else None
    if work is not None:
        ws, counters = work
        check("hc_down_split", lib().seventy_hc_down_split(
            rs.data_ptr(), s.data_ptr(), w.data_ptr() if w is not None else None, h.data_ptr(), norm.data_ptr(),
            first.data_ptr(), rows, k, k // hc, c_used, rank, hc, eps, ws.data_ptr(), ws.numel() * 4,
            counters.data_ptr(), _stream(h)))
        return s, w, rs
    check("hc_down", lib().seventy_hc_down(rs.data_ptr(), s.data_ptr(), w.data_ptr() if w is not None else None,
                                           h.data_ptr(), norm.data_ptr(), first.data_ptr(), rows, k, k // hc, c_used,
                                           rank, hc, eps, _stream(h)))
    return s, w, rs


def hc_up_combine(s: torch.Tensor, up: torch.Tensor, h: torch.Tensor, norm: torch.Tensor, rs: torch.Tensor,
                  hc: int) -> torch.Tensor:
    """The second product and the combine step of a hyper-connection in one launch (seventy_hc_up_combine): the mean
    over streams of sigmoid(up s) times the normalized streams (h rs norm, FP32), FP16 [rows, hidden], for s FP32
    [rows <= HC_WIDE_ROWS, rank], up FP16 [hc * hidden, rank] (row-major) and rs from hc_down."""
    _expect(s, "s", torch.float32)
    _expect(up, "up", torch.float16)
    rows, rank = s.shape
    hidden = up.shape[0] // hc
    x = torch.empty(rows, hidden, dtype=torch.float16, device=s.device)
    check("hc_up_combine", lib().seventy_hc_up_combine(x.data_ptr(), s.contiguous().data_ptr(), up.data_ptr(),
                                                       h.contiguous().data_ptr(), norm.data_ptr(), rs.data_ptr(), rows,
                                                       rank, hc, hidden, _stream(s)))
    return x


HC_MMA_ROWS = 128
"""Most rows of one launch of hc_down_q8_mma (hc_up_q8_mma takes any number of rows)."""


def hc_down_q8(h: torch.Tensor, norm: torch.Tensor, first: torch.Tensor, c_used: int, rank: int, hc: int, eps: float,
               work: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """hc_down with work on GGUF Q8_0 weights (seventy_hc_down_split_q8): first holds the c_used rows in Q8_0P
    (gguf_planar: uint8 [c_used, bytes per row]); each weight is d q in FP32."""
    _expect(h, "h", torch.float32)
    _expect(first, "first", torch.uint8)
    h = h.contiguous()
    rows, k = h.shape
    rs = torch.empty(rows, hc, dtype=torch.float32, device=h.device)
    s = torch.empty(rows, rank, dtype=torch.float32, device=h.device)
    w = torch.empty(rows, hc, dtype=torch.float32, device=h.device) if c_used > rank else None
    ws, counters = work
    check("hc_down_split_q8", lib().seventy_hc_down_split_q8(
        rs.data_ptr(), s.data_ptr(), w.data_ptr() if w is not None else None, h.data_ptr(), norm.data_ptr(),
        first.data_ptr(), first.stride(0), rows, k, k // hc, c_used, rank, hc, eps, ws.data_ptr(), ws.numel() * 4,
        counters.data_ptr(), _stream(h)))
    return s, w, rs


def hc_up_combine_q8(s: torch.Tensor, up: torch.Tensor, h: torch.Tensor, norm: torch.Tensor, rs: torch.Tensor,
                     hc: int) -> torch.Tensor:
    """hc_up_combine on GGUF Q8_0 weights (seventy_hc_up_combine_q8): up holds the hc x hidden rows in Q8_0P."""
    _expect(s, "s", torch.float32)
    _expect(up, "up", torch.uint8)
    rows, rank = s.shape
    hidden = up.shape[0] // hc
    x = torch.empty(rows, hidden, dtype=torch.float16, device=s.device)
    check("hc_up_combine_q8", lib().seventy_hc_up_combine_q8(
        x.data_ptr(), s.contiguous().data_ptr(), up.data_ptr(), up.stride(0), h.contiguous().data_ptr(),
        norm.data_ptr(), rs.data_ptr(), rows, rank, hc, hidden, _stream(s)))
    return x


def hc_down_q8_mma(n: torch.Tensor, first: torch.Tensor, c_used: int, rank: int, hc: int,
                   work: tuple[torch.Tensor, torch.Tensor], s: torch.Tensor, inject: torch.Tensor | None) -> None:
    """The first product and the act step of a hyper-connection for 1 to HC_MMA_ROWS rows of the normed streams n
    (FP16 [rows, hc x hidden], hc_norm) on GGUF Q8_0 weights first (c_used Q8_0P rows) with tensor cores
    (seventy_hc_down_q8_mma): writes s = silu(d / hc) (FP16 [rows, rank]) and, when c_used > rank, inject =
    2 sigmoid(d / hc) (FP32 [rows, hc])."""
    _expect(n, "n", torch.float16)
    rows, k = n.shape
    ws = work[0]
    check("hc_down_q8_mma", lib().seventy_hc_down_q8_mma(
        s.data_ptr(), inject.data_ptr() if inject is not None else None, n.data_ptr(), first.data_ptr(),
        first.stride(0), rows, k, c_used, rank, hc, ws.data_ptr(), ws.numel() * 4, _stream(n)))


def hc_up_q8_mma(s: torch.Tensor, up: torch.Tensor, n: torch.Tensor, hc: int, x: torch.Tensor) -> None:
    """The second product and the combine step of a hyper-connection on GGUF Q8_0 weights up
    (hc x hidden Q8_0P rows) with tensor cores (seventy_hc_up_q8_mma): x (FP16 [rows, hidden]) = the mean over
    streams of sigmoid(up s) n, for s FP16 [rows, rank] and the normed streams n."""
    _expect(s, "s", torch.float16)
    _expect(n, "n", torch.float16)
    rows, rank = s.shape
    hidden = up.shape[0] // hc
    check("hc_up_q8_mma", lib().seventy_hc_up_q8_mma(x.data_ptr(), s.data_ptr(), up.data_ptr(), up.stride(0),
                                                     n.data_ptr(), rows, rank, hc, hidden, _stream(s)))


def hc_down_q8_rows(n: torch.Tensor, first: torch.Tensor, c_used: int, rank: int, hc: int, s: torch.Tensor,
                    inject: torch.Tensor | None, warps: int = 0, slices: int = 0, nt: int = 0,
                    work: torch.Tensor | None = None, kind: int = 0) -> None:
    """hc_down_q8_mma for any number of rows, in the shape of a GEMM (seventy_hc_down_q8_rows): a block takes weight
    tiles of 32 rows and 8 nt rows of n over a slice of the k steps; kind 1: one tile per warp (warps per block), 2:
    two tiles per warp, the next step loaded during the current one (0: chosen by the library, as warps, slices and
    nt). The workspace of the slice sums: work (FP32, large enough) or a new tensor of the caching allocator."""
    _expect(n, "n", torch.float16)
    rows, k = n.shape
    need = lib().seventy_hc_down_q8_rows_workspace(rows, k, c_used, kind, warps, slices, nt)
    ws = work if work is not None else torch.empty(need // 4, dtype=torch.float32, device=n.device)
    if ws.numel() * 4 < need:
        raise ValueError(f"hc_down_q8_rows: the workspace holds {ws.numel() * 4} bytes, the launch needs {need}")
    check("hc_down_q8_rows", lib().seventy_hc_down_q8_rows(
        s.data_ptr(), inject.data_ptr() if inject is not None else None, n.data_ptr(), first.data_ptr(),
        first.stride(0), rows, k, c_used, rank, hc, kind, warps, slices, nt, ws.data_ptr(), ws.numel() * 4,
        _stream(n)))


def hc_up_q8_rows(s: torch.Tensor, up: torch.Tensor, n: torch.Tensor, hc: int, x: torch.Tensor,
                  lanes: int = 0) -> None:
    """hc_up_q8_mma for any number of rows with the weights in registers (seventy_hc_up_q8_rows; hc 4, rank 256 or
    320): each block holds the weight rows of 32 columns of x for its 4 streams and walks row blocks of 16 rows;
    lanes: the blocks per column group (0: chosen by the library)."""
    _expect(s, "s", torch.float16)
    _expect(n, "n", torch.float16)
    rows, rank = s.shape
    hidden = up.shape[0] // hc
    check("hc_up_q8_rows", lib().seventy_hc_up_q8_rows(x.data_ptr(), s.data_ptr(), up.data_ptr(), up.stride(0),
                                                       n.data_ptr(), rows, rank, hc, hidden, lanes, _stream(s)))


def hc_q8_dequant(rows: torch.Tensor, k: int, out_rows: int) -> torch.Tensor:
    """FP16 [out_rows, k] of GGUF Q8_0 weight rows in Q8_0P (uint8 [nrows, bytes per row]): d q rounded to FP16 (the
    FP16 copy of the weight), the rows past nrows zero (seventy_hc_q8_dequant)."""
    _expect(rows, "rows", torch.uint8)
    out = torch.empty(out_rows, k, dtype=torch.float16, device=rows.device)
    check("hc_q8_dequant", lib().seventy_hc_q8_dequant(out.data_ptr(), rows.data_ptr(), rows.stride(0),
                                                       rows.shape[0], out_rows, k, _stream(rows)))
    return out


def hc_inject(h: torch.Tensor, y: torch.Tensor, w: torch.Tensor, hc: int) -> torch.Tensor:
    """h FP32 [rows, hc * hidden] += y FP16 [rows, hidden] times w FP32 [rows, hc] per stream, in place."""
    _expect(h, "h", torch.float32)
    _expect(y, "y", torch.float16)
    rows = h.shape[0]
    check("hc_inject", lib().seventy_hc_inject(h.data_ptr(), y.contiguous().data_ptr(), w.contiguous().data_ptr(), rows,
                                               hc, h.shape[1] // hc, _stream(h)))
    return h


def qsa_pool(pooled: torch.Tensor, raw: torch.Tensor, ring: torch.Tensor, state_slots_t: torch.Tensor,
             positions: torch.Tensor, block_tables: torch.Tensor, query_start_t: torch.Tensor,
             context_lens_t: torch.Tensor, tokens: int, k_norm: torch.Tensor, inv_freq: torch.Tensor,
             section: tuple[int, int, int], rotary_dim: int, compress: int, block_size: int, eps: float,
             rope_scale: float = 1.0, norm_rows: torch.Tensor | None = None) -> None:
    """The pooled keys of the blocks that the step's new tokens complete, from the step's raw keys FP16 [tokens,
    128] and the sequences' rings FP16 [slots, ring_len, 128]; then the rings take the step's raw keys
    (seventy_qsa_pool). norm_rows: k_norm is a table of key norm weights FP32 [rows, 128] and token t takes row
    norm_rows[t] (int32 [tokens]; seventy_qsa_pool_rows: the bits of a launch with that row as the weight)."""
    _expect(raw, "raw", torch.float16)
    bt = block_tables.contiguous()
    raw = raw.contiguous()
    args = (pooled.data_ptr(), raw.data_ptr(), ring.data_ptr(), ring.shape[1], state_slots_t.data_ptr(),
            positions.data_ptr(), bt.data_ptr(), bt.shape[1], query_start_t.data_ptr(), context_lens_t.data_ptr(),
            context_lens_t.numel(), tokens, k_norm.data_ptr())
    tail = (inv_freq.data_ptr(), rope_scale, section[1], section[2], rotary_dim, compress, block_size, eps,
            _stream(raw))
    if norm_rows is None:
        check("qsa_pool", lib().seventy_qsa_pool(*args, *tail))
        return
    _expect(norm_rows, "norm_rows", torch.int32)
    _expect(k_norm, "k_norm", torch.float32)
    if norm_rows.numel() < tokens or k_norm.shape[-1] != 128 or not k_norm.is_contiguous():
        raise ValueError("qsa_pool: norm_rows needs a row per token and k_norm a contiguous [rows, 128] table")
    check("qsa_pool", lib().seventy_qsa_pool_rows(*args, norm_rows.contiguous().data_ptr(), *tail))


def rope_cos_sin(positions: torch.Tensor, axis: torch.Tensor, inv_freq: torch.Tensor, scale: float
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """The indexer's rotary tables (cos, sin FP32 [T, half]) of positions int64 [3, T] (rows of any stride): the angle
    float(positions[axis[j], t]) * inv_freq[j] (axis int64, inv_freq FP32 [half]), cos and sin times scale, in one
    kernel (seventy_rope_cos_sin), as torch.cos / torch.sin of that FP32 angle."""
    if positions.dtype != torch.int64 or positions.stride(1) != 1:
        positions = positions.long().contiguous()
    t, half = positions.shape[1], inv_freq.shape[0]
    cos = torch.empty(t, half, dtype=torch.float32, device=positions.device)
    sin = torch.empty_like(cos)
    check("rope_cos_sin", lib().seventy_rope_cos_sin(
        cos.data_ptr(), sin.data_ptr(), positions.data_ptr(), positions.stride(0), axis.data_ptr(),
        inv_freq.float().contiguous().data_ptr(), scale, t, half, _stream(positions)))
    return cos, sin


def qsa_index_prep(qk: torch.Tensor, q_norm: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, heads: int,
                   eps: float, scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(indexer queries FP16 [tokens, heads, 128] (RMS norm times q_norm, rotated with cos/sin [tokens, half]), raw
    keys FP16 [tokens, 128] (the last 128 values)) from the projection qk FP32 [tokens, (heads + 1) * 128] times scale
    (seventy_qsa_index_prep)."""
    _expect(qk, "qk", torch.float32)
    t = qk.shape[0]
    dim = qk.shape[1] // (heads + 1)
    out = torch.empty(t, heads, dim, dtype=torch.float16, device=qk.device)
    raw = torch.empty(t, dim, dtype=torch.float16, device=qk.device)
    half = cos.shape[-1]
    cos, sin = cos.float().contiguous(), sin.float().contiguous()
    check("qsa_index_prep", lib().seventy_qsa_index_prep(
        out.data_ptr(), raw.data_ptr(), qk.data_ptr(), qk.stride(0), q_norm.data_ptr(), None, cos.data_ptr(),
        sin.data_ptr(), t, heads, dim, half, eps, scale, _stream(qk)))
    return out, raw


def qsa_select_prefill(q: torch.Tensor, keys: torch.Tensor, query_start_t: torch.Tensor, context_lens_t: torch.Tensor,
                       compress: int, top: int, row0: int, scores: torch.Tensor | None = None) -> torch.Tensor:
    """qsa_select for the rows row0 .. row0 + rows - 1 of one sequence (prefill), with the scores of the tensor-core
    score kernel (seventy_qsa_prefill_scores; with more than 4 heads or another dim, cuBLAS per head): keys FP16
    [blocks, dim] are the sequence's pooled block keys (all blocks the rows can see), and each block's score is sum
    over heads of relu(q_h . key) / sqrt(dim) from FP16 tensor-core products with FP32 sums. scores: an FP32
    workspace of at least rows x blocks values for the scores (default: a new tensor)."""
    _expect(q, "q", torch.float16)
    rows, heads, dim = q.shape
    width = top * compress + compress - 1
    sel = torch.empty(rows, width, dtype=torch.int32, device=q.device)
    nb = keys.shape[0]
    ws = scores
    if ws is not None and (ws.dtype != torch.float32 or ws.numel() < rows * nb):
        raise ValueError(f"a score workspace of {ws.numel()} {ws.dtype} values for {rows} x {nb} FP32 scores")
    if nb > top:
        scores = (torch.empty(rows, nb, dtype=torch.float32, device=q.device) if ws is None
                  else ws[: rows * nb].view(rows, nb))
    if nb > top and heads <= 4 and dim == 128:
        check("qsa_prefill_scores", lib().seventy_qsa_prefill_scores(
            scores.data_ptr(), nb, q.contiguous().data_ptr(), heads, keys.contiguous().data_ptr(), nb, rows,
            1.0 / math.sqrt(dim), _stream(q)))
        ld = nb
    elif nb > top:
        scores.zero_()
        for h in range(heads):
            scores.add_(torch.relu(torch.mm(q[:, h], keys.T, out_dtype=torch.float32)))
        scores.mul_(1.0 / math.sqrt(dim))
        ld = nb
    else:
        scores = torch.zeros(1, dtype=torch.float32, device=q.device)
        ld = 1
    check("qsa_select_scores", lib().seventy_qsa_select_scores(
        sel.data_ptr(), width, scores.data_ptr(), ld, query_start_t.data_ptr(), context_lens_t.data_ptr(),
        context_lens_t.numel(), row0, rows, compress, top, _stream(q)))
    return sel


def qsa_select(q: torch.Tensor, pooled: torch.Tensor, block_tables: torch.Tensor, query_start_t: torch.Tensor,
               context_lens_t: torch.Tensor, compress: int, top: int, max_blocks: int,
               block_size: int, row0: int = 0) -> torch.Tensor:
    """Positions int32 [rows, top * compress + compress - 1] (-1: none) that each query row attends to
    (seventy_qsa_select), from the indexer queries q FP16 [rows, heads, dim] of the step's rows row0 ..
    row0 + rows - 1."""
    _expect(q, "q", torch.float16)
    q = q.contiguous()
    rows, heads, _ = q.shape
    width = top * compress + compress - 1
    sel = torch.empty(rows, width, dtype=torch.int32, device=q.device)
    ld = max(1, max_blocks)
    scores = torch.empty(rows, ld, dtype=torch.float32, device=q.device)
    bt = block_tables.contiguous()
    check("qsa_select", lib().seventy_qsa_select(
        sel.data_ptr(), width, scores.data_ptr(), ld, q.data_ptr(), heads, pooled.data_ptr(), bt.data_ptr(),
        bt.shape[1], query_start_t.data_ptr(), context_lens_t.data_ptr(), context_lens_t.numel(), row0, rows, compress,
        top, block_size, _stream(q)))
    return sel


QSA_SPLIT_POSITIONS = 32
QSA_BLOCKS = 160
QSA_STEP_ROWS = 8
QSA_STEP_POSITIONS = 64
"""Steps of up to QSA_STEP_ROWS rows (decode, verify, MTP) split each row's selection into parts of
QSA_STEP_POSITIONS entries whatever the number of rows, so that a row's attention sums are the same in any such step
(a speculative verify then gives the tokens of plain greedy decoding); in the row-invariant mode (ROW_INVARIANT) steps
of up to 64 rows."""


def qsa_attention(q: torch.Tensor, qkv: torch.Tensor, k_cache, v_cache, k_scale, v_scale, sel: torch.Tensor,
                  block_tables: torch.Tensor, query_start_t: torch.Tensor, scale: float,
                  splits: int | None = None, row0: int = 0, kv_split: int = 1, kv_part: int = 0,
                  merge=None) -> torch.Tensor:
    """Attention of each query row of q FP16 [rows, hq, 256] over its selected positions sel, times sigmoid of the
    gate in qkv: FP16 [rows, hq * 256] (seventy_qsa_attention, or seventy_qsa_attention_grouped for grouped INT8
    caches (grouped_kv), then seventy_attention_combine). By default a row's
    selection splits into parts of QSA_STEP_POSITIONS entries in steps of up to QSA_STEP_ROWS rows, else of
    QSA_SPLIT_POSITIONS entries while the launch has fewer than QSA_BLOCKS blocks.
    With a split KV cache (kv_split > 1): attention over the rank's share of the positions only, and the result is
    merge(workspace, qkv, rows, hq, splits), which merges the shares of the group's ranks."""
    _expect(q, "q", torch.float16)
    rows, hq, d = q.shape
    hkv = k_cache.shape[2]
    if splits is None:
        entries = -(-sel.shape[1] // kv_split)
        if rows <= QSA_STEP_ROWS or (ROW_INVARIANT and rows <= 64):
            splits = max(1, -(-entries // QSA_STEP_POSITIONS))
        else:
            splits = max(1, min(-(-entries // QSA_SPLIT_POSITIONS), -(-QSA_BLOCKS // (rows * hkv))))
    ws = torch.empty(rows * hq * splits * (d + 2), dtype=torch.float32, device=q.device)
    po = ws[: rows * hq * splits * d]
    pml = ws[rows * hq * splits * d :]
    bt = block_tables.contiguous()
    int8 = k_cache.dtype == torch.int8
    common = (sel.data_ptr(), sel.shape[1], bt.data_ptr(), bt.shape[1], query_start_t.data_ptr(),
              query_start_t.numel() - 1, row0, rows, k_cache.shape[1] * kv_split, hq, hkv, splits, scale, kv_split,
              kv_part, _stream(q))
    head = (po.data_ptr(), pml.data_ptr(), q.contiguous().data_ptr(), k_cache.data_ptr(), v_cache.data_ptr())
    if grouped_kv(k_cache, k_scale, v_scale):
        code = lib().seventy_qsa_attention_grouped(*head, k_scale.data_ptr(), v_scale.data_ptr(), KV_GROUP, *common)
    else:
        ks, vs, _ = _kv_args(k_cache, v_cache, k_scale, v_scale) if int8 else (None, None, 0)
        code = lib().seventy_qsa_attention(*head, ks, vs, *common)
    check("qsa_attention", code)
    run_host_work()
    if merge is not None:
        return merge(ws, qkv, rows, hq, splits)
    out = torch.empty(rows, hq * d, dtype=torch.float16, device=q.device)
    check("attention_combine", lib().seventy_attention_combine(out.data_ptr(), ws.data_ptr(), qkv.data_ptr(),
                                                               qkv.stride(0), rows, hq, splits, _stream(q)))
    return out


def attention_partial(ws: torch.Tensor, rows: int, hq: int, splits: int) -> torch.Tensor:
    """One part FP32 [rows, hq, 260] per row and head from a split attention workspace (seventy_attention_partial):
    the output sums relative to the part's maximum, the maximum, the sum of the exponentials, 2 unused values."""
    part = torch.empty(rows, hq, 260, dtype=torch.float32, device=ws.device)
    check("attention_partial", lib().seventy_attention_partial(part.data_ptr(), ws.data_ptr(), rows, hq, splits,
                                                               _stream(ws)))
    return part


def attention_merge(parts: torch.Tensor, qkv: torch.Tensor, own0: int, own: int) -> torch.Tensor:
    """The output FP16 [rows, own * 256] of the heads own0 .. own0 + own - 1 from the parts of every rank of a KV
    split group (parts FP32 [group, rows, hq, 260], attention_partial), times sigmoid of the gate in qkv."""
    g, rows, hq, _ = parts.shape
    out = torch.empty(rows, own * 256, dtype=torch.float16, device=parts.device)
    check("attention_merge", lib().seventy_attention_merge(out.data_ptr(), parts.data_ptr(), g, qkv.data_ptr(),
                                                           qkv.stride(0), rows, hq, own0, own, _stream(parts)))
    return out


def ple_ids(tokens: torch.Tensor, state: torch.Tensor, slots_t: torch.Tensor, query_start_t: torch.Tensor,
            context_lens_t: torch.Tensor, n: int, heads_per: int, mult: torch.Tensor, sizes: torch.Tensor,
            offsets: torch.Tensor, eos: int) -> torch.Tensor:
    """Table rows int64 [tokens, (n - 1) * heads_per] of the step's tokens (seventy_ple_ids)."""
    t = tokens.numel()
    ids = torch.empty(t, (n - 1) * heads_per, dtype=torch.int64, device=tokens.device)
    check("ple_ids", lib().seventy_ple_ids(ids.data_ptr(), tokens.contiguous().data_ptr(), state.data_ptr(),
                                           slots_t.data_ptr(), query_start_t.data_ptr(), context_lens_t.data_ptr(),
                                           context_lens_t.numel(), t, n, heads_per, mult.data_ptr(), sizes.data_ptr(),
                                           offsets.data_ptr(), eos, _stream(tokens)))
    return ids


def ple_gather(ids: torch.Tensor, h0: int, h1: int, packed: torch.Tensor, scales: torch.Tensor, row_base: int,
               dim: int, global_scale: float) -> torch.Tensor:
    """FP16 [tokens, (h1 - h0) * dim] rows of heads h0 .. h1 - 1 from NVFP4 tables in pinned host memory."""
    t = ids.shape[0]
    out = torch.empty(t, (h1 - h0) * dim, dtype=torch.float16, device=ids.device)
    check("ple_gather", lib().seventy_ple_gather(out.data_ptr(), ids.data_ptr(), ids.shape[1], h0, h1, t,
                                                 packed.data_ptr(), scales.data_ptr(), row_base, dim, global_scale,
                                                 _stream(ids)))
    return out


class PleStager:
    """A PLE n-gram table that stays in its files (csrc/ple_stage.cu): segments (first row, rows, the numpy array of
    the segment's rows as mapped from its file, the file path and the file offset of its first row), row_bytes bytes
    per row; mode "mapped" reads rows from the mappings (page cache), "stream" with pread (no page cache)."""

    def __init__(self, mode: str, segments: list[tuple[int, int, int, str, int]], row_bytes: int):
        n = len(segments)
        first = torch.tensor([s[0] for s in segments], dtype=torch.int64)
        rows = torch.tensor([s[1] for s in segments], dtype=torch.int64)
        maps = (ctypes.c_uint64 * n)(*[s[2] for s in segments])
        offsets = torch.tensor([s[4] for s in segments], dtype=torch.int64)
        paths = b"".join(s[3].encode() + b"\0" for s in segments)
        self.mode = mode
        self.handle = lib().seventy_ple_stager_new({"mapped": 1, "stream": 2}[mode], n, first.data_ptr(),
                                                   rows.data_ptr(), ctypes.addressof(maps), offsets.data_ptr(),
                                                   paths, row_bytes)
        if not self.handle:
            raise RuntimeError(f"the n-gram table cannot be read from its files ({mode})")
        _PLE_STAGERS.append(self)

    def close(self) -> None:
        """Free the stager and close its files (seventy_ple_stager_free), once; no staged read may be pending."""
        if self.handle:
            lib().seventy_ple_stager_free(self.handle)
            self.handle = None

    def stage(self, ids: torch.Tensor, ids_host: torch.Tensor, h0: int, h1: int, staging: torch.Tensor,
              copy_ids: bool) -> None:
        """Enqueue the copy of ids (int64 [tokens, heads] on the GPU) to ids_host (pinned, when copy_ids) and the read
        of their rows of heads h0 .. h1 - 1 into staging (pinned, row t * (h1 - h0) + h - h0) (seventy_ple_stage)."""
        check("ple_stage", lib().seventy_ple_stage(self.handle, ids.data_ptr(), ids_host.data_ptr(), ids.shape[1], h0,
                                                   h1, ids.shape[0], staging.data_ptr(), int(copy_ids), _stream(ids)))

    def error(self) -> str | None:
        """The reason of the first failure since the last call (a row outside the table, a failed read or the end of
        a truncated file), or None. The staging rows of a failed read hold zeros: discard the step."""
        reason = ctypes.create_string_buffer(512)
        if not lib().seventy_ple_stager_error(self.handle, reason, len(reason)):
            return None
        return reason.value.decode(errors="replace")

    def exit_on_failure(self) -> None:
        """End the process with code 70 and the reason on stderr at a failure, before a kernel reads the zeros
        (tensor-parallel workers: rank 0 then stops for the lost worker)."""
        lib().seventy_ple_stager_exit_on_failure(self.handle, 1)


_PLE_STAGERS: list[PleStager] = []
"""The PLE stagers of this process that are not closed yet (close_ple_stagers)."""


def close_ple_stagers() -> None:
    """Close every PLE stager of this process (engine shutdown, after its streams are synchronized)."""
    while _PLE_STAGERS:
        _PLE_STAGERS.pop().close()


def ple_gate(key: torch.Tensor, value: torch.Tensor, h: torch.Tensor, norm_key: torch.Tensor,
             norm_query: torch.Tensor, norm_conv: torch.Tensor, hc: int, eps: float
             ) -> tuple[torch.Tensor, torch.Tensor]:
    """(gated, normed) FP32 [rows, hc * hidden] of the PLE block (seventy_ple_gate): key FP16 [rows, hc * hidden],
    value FP16 [rows, hidden], streams h FP32 [rows, hc * hidden], the norm weights FP32 [hc * hidden] (1 + w)."""
    _expect(key, "key", torch.float16)
    _expect(value, "value", torch.float16)
    _expect(h, "h", torch.float32)
    rows, width = h.shape
    hidden = width // hc
    if key.shape != (rows, width) or value.shape != (rows, hidden) or any(
            n.numel() != width for n in (norm_key, norm_query, norm_conv)):
        raise ValueError("ple_gate: key [rows, hc * hidden], value [rows, hidden], norms [hc * hidden]")
    gated = torch.empty(rows, width, dtype=torch.float32, device=h.device)
    normed = torch.empty_like(gated)
    check("ple_gate", lib().seventy_ple_gate(gated.data_ptr(), normed.data_ptr(), key.contiguous().data_ptr(),
                                             value.contiguous().data_ptr(), h.contiguous().data_ptr(),
                                             norm_key.contiguous().data_ptr(), norm_query.contiguous().data_ptr(),
                                             norm_conv.contiguous().data_ptr(), rows, hc, hidden, eps, _stream(h)))
    return gated, normed



def ple_gate_scales(key: torch.Tensor, value: torch.Tensor, h: torch.Tensor, norm_key: torch.Tensor,
                    norm_query: torch.Tensor, hc: int, eps: float, out: torch.Tensor | None = None) -> torch.Tensor:
    """The factors of ple_gate for each row, FP32 [rows, 2 * hc]: the sigmoid gate of each stream, then the factor of
    its RMS norm (seventy_ple_gate_parts, the sums of ple_gate). out: a contiguous [rows, 2 * hc] FP32 tensor (may be
    the first rows of a larger one)."""
    _expect(key, "key", torch.float16)
    _expect(value, "value", torch.float16)
    _expect(h, "h", torch.float32)
    rows, width = h.shape
    hidden = width // hc
    if key.shape != (rows, width) or value.shape != (rows, hidden) or any(
            n.numel() != width for n in (norm_key, norm_query)):
        raise ValueError("ple_gate_scales: key [rows, hc * hidden], value [rows, hidden], norms [hc * hidden]")
    if out is None:
        out = torch.empty(rows, 2 * hc, dtype=torch.float32, device=h.device)
    if out.dtype != torch.float32 or tuple(out.shape) != (rows, 2 * hc) or not out.is_contiguous():
        raise ValueError("ple_gate_scales: out must be a contiguous FP32 [rows, 2 * hc] tensor")
    check("ple_gate_parts", lib().seventy_ple_gate_parts(
        None, None, out.data_ptr(), None, key.contiguous().data_ptr(), value.contiguous().data_ptr(),
        h.contiguous().data_ptr(), norm_key.contiguous().data_ptr(), norm_query.contiguous().data_ptr(), None, rows,
        hc, hidden, eps, _stream(h)))
    return out


def ple_gate_apply(value: torch.Tensor, scales: torch.Tensor, norm_conv: torch.Tensor, hc: int
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """(gated, normed) of ple_gate from the factors of ple_gate_scales (FP32 [rows, 2 * hc]) and the values (FP16
    [rows, hidden]): the same bits as ple_gate (seventy_ple_gate_parts)."""
    _expect(value, "value", torch.float16)
    _expect(scales, "scales", torch.float32)
    rows, hidden = value.shape
    if tuple(scales.shape) != (rows, 2 * hc) or norm_conv.numel() != hc * hidden:
        raise ValueError("ple_gate_apply: value [rows, hidden], scales [rows, 2 * hc], norm_conv [hc * hidden]")
    gated = torch.empty(rows, hc * hidden, dtype=torch.float32, device=value.device)
    normed = torch.empty_like(gated)
    check("ple_gate_parts", lib().seventy_ple_gate_parts(
        gated.data_ptr(), normed.data_ptr(), None, scales.contiguous().data_ptr(), None, value.contiguous().data_ptr(),
        None, None, None, norm_conv.contiguous().data_ptr(), rows, hc, hidden, 0.0, _stream(value)))
    return gated, normed

def ple_conv(x: torch.Tensor, xn: torch.Tensor, state: torch.Tensor, w: torch.Tensor, slots_t: torch.Tensor,
             query_start_t: torch.Tensor, context_lens_t: torch.Tensor, taps: int, dil: int) -> torch.Tensor:
    """x + silu(dilated causal convolution of xn) per sequence (seventy_ple_conv), FP32."""
    out = torch.empty_like(x)
    check("ple_conv", lib().seventy_ple_conv(out.data_ptr(), x.contiguous().data_ptr(), xn.contiguous().data_ptr(),
                                             state.data_ptr(), w.data_ptr(), slots_t.data_ptr(),
                                             query_start_t.data_ptr(), context_lens_t.data_ptr(),
                                             context_lens_t.numel(), x.shape[0], x.shape[1], taps, dil, _stream(x)))
    return out


def ple_state(tok_state: torch.Tensor, conv_state: torch.Tensor, tokens: torch.Tensor, xn: torch.Tensor,
              slots_t: torch.Tensor, query_start_t: torch.Tensor, context_lens_t: torch.Tensor, eos: int,
              lens: torch.Tensor | None = None) -> None:
    """The token and convolution states of the sequences after the step (seventy_ple_state); with lens (int32 [b]),
    after only the first lens[b] new tokens of each sequence (a speculative verify's accepted rows)."""
    n1 = tok_state.shape[1]
    hist, channels = conv_state.shape[1], conv_state.shape[2]
    if lens is not None:
        lens = lens.int().contiguous()
    check("ple_state", lib().seventy_ple_state(tok_state.data_ptr(), conv_state.data_ptr(),
                                               tokens.contiguous().data_ptr(), xn.contiguous().data_ptr(),
                                               slots_t.data_ptr(), query_start_t.data_ptr(), context_lens_t.data_ptr(),
                                               lens.data_ptr() if lens is not None else None,
                                               context_lens_t.numel(), n1, channels, hist, eos, _stream(xn)))

