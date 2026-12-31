"""Gated DeltaProduct (GDP) operations: the linear attention of the `M` layers of Mistral 5 Nano.

The definition (FP32, one token at a time) is in gdp_reference.py, with the column layout of the input projection
output y (GdpLayout). The cached state of a sequence is FP32 [H, 64, 128] per layer (S [Dv, Dk] of each head) and
its convolution history is FP16 [conv, taps - 1] (conv = H * (128 + nh * 192) channels, in the column order of y).

- gdp_recurrent: decode, verify and commit steps (any number of rows per sequence; CUDA-graph safe).
- gdp_commit_layers: the commit pass of many layers in one launch.
- gdp_prefill: chunked prefill (chunks of 16 tokens), for steps with many rows per sequence.
- gdp_mixer: picks one of them (or the reference for CPU tensors) for one layer step.

Every op returns the input of the output projection, FP16 [T, H * 64]: rms_norm(o * silu(z)) * w per head.
"""

from __future__ import annotations

import os

import torch

from . import gdp_reference as reference
from ._lib import check, lib
from .gdp_reference import GdpLayout
from .kernels import _expect, _stream

CHUNK = 16
RECURRENT_MAX_TOKENS = 32
SPLITS = int(os.environ.get("SEVENTY_GDP_SPLITS", "0"))
"""Blocks per head of the decode kernel: 0 = by the number of (sequence, head) pairs, 1, 2, 4, or -1 for the
two-kernel path (A/B)."""
ROW_INVARIANT_SPLITS = 2
"""Blocks per head of gdp_recurrent in the row-invariant mode (kernels.ROW_INVARIANT) when SPLITS is 0; with
kernels.PROMPT_DEFAULT (--exact-drafts) for up to SPLIT_PAIRS heads only (the split count of a decode step of one
sequence, csrc/gdp.cu gdp_splits; 1 for more heads). The blocks of a head add their parts of the output norm's sum of
squares, so its bits depend on the split count, and the two-kernel path of many sequences is another sum; a fixed
count gives a row the same bits in every batch and step, the count of one sequence the bits of a decode step of one
sequence at the default settings."""
SPLIT_PAIRS = 24
"""Most (sequence, head) pairs of a gdp_recurrent launch that take 2 blocks per head by default (csrc/gdp.cu)."""
COUNTERS = 1 << 20
RECORD = 720
"""FP32 values per (row, head) of the decode workspace (the record of the two-kernel path for many sequences)."""
_counters: dict = {}


def _counter_buffer(device: torch.device) -> torch.Tensor:
    """A zeroed int32 buffer of the device that the decode kernel's split heads count in (each launch leaves it
    zero). It is made once per device and kept, also when the first use is inside a CUDA graph capture."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    buf = _counters.get(key)
    if buf is None:
        buf = _counters[key] = torch.zeros(COUNTERS, dtype=torch.int32, device=device)
    return buf


def _decay_min(decay_min: float | None) -> float:
    return float("-inf") if decay_min is None else float(decay_min)


def _check_params(layout: GdpLayout, y: torch.Tensor, conv_weight: torch.Tensor, a_log: torch.Tensor,
                  dt_bias: torch.Tensor) -> None:
    _expect(y, "y", torch.float16)
    for name, t in (("conv_weight", conv_weight), ("a_log", a_log), ("dt_bias", dt_bias)):
        _expect(t, name, torch.float32)
    if y.shape[1] != layout.width or conv_weight.shape[0] != layout.conv:
        raise ValueError(f"gdp: y has {y.shape[1]} columns and conv_weight {conv_weight.shape[0]} rows; the layout "
                         f"needs {layout.width} and {layout.conv}")


def gdp_recurrent(
    y: torch.Tensor,
    layout: GdpLayout,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor | None,
    query_start: torch.Tensor,
    context_lens: torch.Tensor,
    state_slots: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
    commit: bool = True,
    commit_lens: torch.Tensor | None = None,
    decay_min: float | None = None,
    splits: int | None = None,
) -> torch.Tensor | None:
    """A fused GDP step for decode and verify (seventy_gdp_recurrent in csrc/seventy.h).

    y: FP16 [T, layout.width], contiguous. conv_weight: FP32 [layout.conv, taps]. conv_state: FP16
    [slots, layout.conv, taps - 1]. state: FP32 [slots, H, 64, 128]. a_log, dt_bias: FP32 [H]. norm_weight: FP32
    [H * 64]. query_start: int32 [B + 1]; context_lens, state_slots: int32 [B] (all on the device). Returns out
    FP16 [T, H * 64]. commit=False keeps the state and the history (the verify pass). With commit_lens (int32 [B]),
    the commit pass: no output; the state and history take the first commit_lens[b] rows of each sequence.
    splits: blocks per head (1, 2 or 4), or -1 for the two-kernel path of many sequences; default SPLITS, where 0
    picks by the number of sequences and heads.
    """
    _check_params(layout, y, conv_weight, a_log, dt_bias)
    _expect(conv_state, "conv_state", torch.float16)
    _expect(state, "state", torch.float32)
    for name, t in (("query_start", query_start), ("context_lens", context_lens), ("state_slots", state_slots)):
        _expect(t, name, torch.int32)
    if commit_lens is None:
        _expect(norm_weight, "norm_weight", torch.float32)
        if out is None:
            out = torch.empty(y.shape[0], layout.heads * layout.dv, dtype=torch.float16, device=y.device)
    else:
        _expect(commit_lens, "commit_lens", torch.int32)
    work = torch.empty(y.shape[0] * layout.heads * RECORD, dtype=torch.float32, device=y.device)
    counters = _counter_buffer(y.device) if context_lens.numel() * layout.heads <= COUNTERS else None
    splits = SPLITS if splits is None else splits
    if splits == 0 and commit_lens is None:
        from . import kernels

        if kernels.ROW_INVARIANT:
            splits = ROW_INVARIANT_SPLITS if layout.heads <= SPLIT_PAIRS or not kernels.PROMPT_DEFAULT else 1
    code = lib().seventy_gdp_recurrent(
        out.data_ptr() if out is not None else None, conv_state.data_ptr(), state.data_ptr(), y.data_ptr(),
        y.stride(0), conv_weight.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(),
        norm_weight.data_ptr() if norm_weight is not None else None, query_start.data_ptr(), context_lens.data_ptr(),
        state_slots.data_ptr(), commit_lens.data_ptr() if commit_lens is not None else None,
        1 if (commit or commit_lens is not None) else 0, context_lens.numel(), layout.heads, layout.dk, layout.dv,
        layout.nh, conv_weight.shape[1], eps, _decay_min(decay_min),
        work.data_ptr(), work.numel(), y.shape[0], counters.data_ptr() if counters is not None else None,
        splits, _stream(y),
    )
    check("gdp_recurrent", code)
    return out


def gdp_commit_layers(
    y_all: torch.Tensor,
    layout: GdpLayout,
    conv_all: torch.Tensor,
    state_all: torch.Tensor,
    conv_weight_all: torch.Tensor,
    a_log_all: torch.Tensor,
    dt_bias_all: torch.Tensor,
    query_start: torch.Tensor,
    context_lens: torch.Tensor,
    state_slots: torch.Tensor,
    commit_lens: torch.Tensor,
    decay_min: float | None = None,
    splits: int | None = None,
) -> None:
    """The commit pass of gdp_recurrent for the first y_all.shape[0] GDP layers in one launch
    (seventy_gdp_commit_layers). y_all: FP16 [layers, T, layout.width]; conv_all, state_all: the caches of all
    layers ([layers, slots, ...]); conv_weight_all: FP32 [layers, layout.conv, taps]; a_log_all, dt_bias_all: FP32
    [layers, H]."""
    _expect(y_all, "y_all", torch.float16)
    _expect(conv_all, "conv_all", torch.float16)
    _expect(state_all, "state_all", torch.float32)
    for name, x in (("conv_weight_all", conv_weight_all), ("a_log_all", a_log_all), ("dt_bias_all", dt_bias_all)):
        _expect(x, name, torch.float32)
    for name, x in (("query_start", query_start), ("context_lens", context_lens), ("state_slots", state_slots),
                    ("commit_lens", commit_lens)):
        _expect(x, name, torch.int32)
    layers, tokens, width = y_all.shape
    h = layout.heads
    counters = _counter_buffer(y_all.device) if layers * context_lens.numel() * h <= COUNTERS else None
    if (width != layout.width or conv_all.shape[0] < layers or state_all.shape[0] < layers
            or conv_weight_all.shape[:2] != (layers, layout.conv) or a_log_all.shape != (layers, h)
            or dt_bias_all.shape != (layers, h)):
        raise ValueError("gdp_commit_layers: per-layer arrays do not match the layer count or the layout")
    code = lib().seventy_gdp_commit_layers(
        conv_all.data_ptr(), state_all.data_ptr(), y_all.data_ptr(), width, tokens * width, conv_all.stride(0),
        state_all.stride(0), conv_weight_all.data_ptr(), a_log_all.data_ptr(), dt_bias_all.data_ptr(),
        query_start.data_ptr(), context_lens.data_ptr(), state_slots.data_ptr(), commit_lens.data_ptr(),
        context_lens.numel(), layers, h, layout.dk, layout.dv, layout.nh, conv_weight_all.shape[2],
        _decay_min(decay_min), counters.data_ptr() if counters is not None else None,
        SPLITS if splits is None else splits, _stream(y_all),
    )
    check("gdp_commit_layers", code)


def chunk_plan(query_start: list[int], device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The chunks of a prefill step: int32 [3 * chunks] (each chunk's first row, its length (1 to 16) and its
    sequence) and int32 [sequences] (each sequence's first chunk) on the device, and the chunk count."""
    rows, lens, seqs, starts = [], [], [], []
    for b in range(len(query_start) - 1):
        s, e = query_start[b], query_start[b + 1]
        starts.append(len(rows))
        for c0 in range(s, e, CHUNK):
            rows.append(c0)
            lens.append(min(CHUNK, e - c0))
            seqs.append(b)
    meta = torch.tensor(rows + lens + seqs, dtype=torch.int32).to(device, non_blocking=True)
    first = torch.tensor(starts, dtype=torch.int32).to(device, non_blocking=True)
    return meta, first, len(rows)


def gdp_prefill(
    y: torch.Tensor,
    layout: GdpLayout,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start: list[int],
    query_start_t: torch.Tensor,
    context_lens_t: torch.Tensor,
    state_slots_t: torch.Tensor,
    eps: float,
    decay_min: float | None = None,
) -> torch.Tensor:
    """Chunked GDP prefill: seventy_gdp_prepare, seventy_gdp_chunk_scan and seventy_gdp_finish.

    The arguments are those of gdp_recurrent, plus query_start as a host list (the chunk plan). The convolution
    history and the state of every sequence are updated. Returns FP16 [T, H * 64].
    """
    _check_params(layout, y, conv_weight, a_log, dt_bias)
    _expect(conv_state, "conv_state", torch.float16)
    _expect(state, "state", torch.float32)
    _expect(norm_weight, "norm_weight", torch.float32)
    if layout.nh != 3:
        raise ValueError("gdp_prefill: the chunked kernels need 3 Householder steps")
    dev, t, h = y.device, y.shape[0], layout.heads
    taps = conv_weight.shape[1]
    meta, first, nc = chunk_plan(query_start, dev)
    m = CHUNK * layout.nh
    a1 = torch.empty(h, nc, (m + CHUNK) * layout.dk, dtype=torch.float16, device=dev)
    u = torch.empty(h, nc, m, layout.dv, dtype=torch.float16, device=dev)
    pt = torch.empty(h, nc, CHUNK * m, dtype=torch.float16, device=dev)
    a2 = torch.empty(h, nc, layout.dk * m, dtype=torch.float16, device=dev)
    eg = torch.empty(h, nc, dtype=torch.float32, device=dev)
    stream = _stream(y)
    code = lib().seventy_gdp_prepare(
        a1.data_ptr(), u.data_ptr(), pt.data_ptr(), a2.data_ptr(), eg.data_ptr(), y.data_ptr(), y.stride(0),
        conv_weight.data_ptr(), conv_state.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), _decay_min(decay_min),
        meta.data_ptr(), query_start_t.data_ptr(), context_lens_t.data_ptr(), state_slots_t.data_ptr(), nc, h,
        layout.dk, layout.dv, layout.nh, taps, stream)
    check("gdp_prepare", code)
    out = torch.empty(t, h * layout.dv, dtype=torch.float16, device=dev)
    num_seqs = len(query_start) - 1
    code = lib().seventy_gdp_chunk_scan(
        out.data_ptr(), state.data_ptr(), a1.data_ptr(), u.data_ptr(), pt.data_ptr(), a2.data_ptr(), eg.data_ptr(),
        first.data_ptr(), query_start_t.data_ptr(), context_lens_t.data_ptr(), state_slots_t.data_ptr(), num_seqs, h,
        nc, stream)
    check("gdp_chunk_scan", code)
    code = lib().seventy_gdp_finish(
        out.data_ptr(), conv_state.data_ptr(), y.data_ptr(), y.stride(0), norm_weight.data_ptr(), eps,
        query_start_t.data_ptr(), context_lens_t.data_ptr(), state_slots_t.data_ptr(), num_seqs, t, h, taps, stream)
    check("gdp_finish", code)
    return out


def gdp_mixer(
    y: torch.Tensor,
    layout: GdpLayout,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start: list[int],
    context_lens: list[int],
    state_slots: list[int],
    query_start_t: torch.Tensor | None,
    context_lens_t: torch.Tensor | None,
    state_slots_t: torch.Tensor | None,
    max_query_len: int,
    eps: float,
    commit: bool = True,
    decay_min: float | None = None,
) -> torch.Tensor:
    """One GDP layer step from y to the input of the output projection, FP16 [T, H * 64].

    CPU tensors run the reference (gdp_reference.gdp_layer, which always commits). CUDA tensors run gdp_recurrent
    when max_query_len <= RECURRENT_MAX_TOKENS (decode, verify with commit=False, short prefill), else gdp_prefill.
    The host lists and the device tensors describe the same sequences.
    """
    if not y.is_cuda:
        return reference.gdp_layer(y, layout, conv_weight, conv_state, state, a_log, dt_bias, norm_weight,
                                   query_start, context_lens, state_slots, eps, decay_min)
    if max_query_len <= RECURRENT_MAX_TOKENS or not commit:
        return gdp_recurrent(y, layout, conv_weight, conv_state, state, a_log, dt_bias, norm_weight, query_start_t,
                             context_lens_t, state_slots_t, eps, commit=commit, decay_min=decay_min)
    return gdp_prefill(y, layout, conv_weight, conv_state, state, a_log, dt_bias, norm_weight, query_start,
                       query_start_t, context_lens_t, state_slots_t, eps, decay_min)
