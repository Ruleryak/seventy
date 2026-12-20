"""Dense attention for vision encoders (csrc/dense_attention.cu): every token of an image attends to every token of
the same image (no causal mask); several images in one call are block-diagonal. Heads of 64 or 128 values, FP16.
The PyTorch reference is seventy.ops.reference.dense_attention; tests/test_dense_attention.py compares."""

from __future__ import annotations

import os

import torch

from . import kernels
from ._lib import available, check, lib

HEAD_DIMS = (64, 128)
"""The head sizes that the kernel takes."""
QUERY_TILE = 128
"""Query rows per block of the kernel."""


def fits(q: torch.Tensor) -> bool:
    """Whether the kernel takes q (and k, v of the same shape): CUDA FP16 with heads of HEAD_DIMS values and the
    kernel library present. SEVENTY_VISION_ATTN=sdpa turns the kernel off (the towers then use PyTorch's SDPA)."""
    if os.environ.get("SEVENTY_VISION_ATTN") == "sdpa":
        return False
    return q.is_cuda and q.dtype == torch.float16 and q.shape[-1] in HEAD_DIMS and available()


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lengths: list[int] | None = None,
              scale: float | None = None) -> torch.Tensor:
    """Attention FP16 of q, k, v [heads, n, D] or [1, heads, n, D] (contiguous), output of the same shape. lengths:
    the token counts of consecutive sequences (images) that attend only to themselves; None is one sequence.
    scale defaults to D ** -0.5."""
    shape = q.shape
    q3, k3, v3 = (t.reshape(t.shape[-3], t.shape[-2], t.shape[-1]) for t in (q, k, v))
    for t, name in ((q3, "q"), (k3, "k"), (v3, "v")):
        kernels._expect(t, name, torch.float16)
        if t.shape != q3.shape or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous with the shape of q")
    heads, n, d = q3.shape
    scale = d ** -0.5 if scale is None else scale
    out = torch.empty_like(q3)
    starts = None
    seqs, tiles = 1, -(-n // QUERY_TILE)
    if lengths is not None and len(lengths) > 1:
        if sum(lengths) != n or min(lengths) < 1:
            raise ValueError("lengths must be positive and add up to the token count")
        bounds = [0]
        for length in lengths:
            bounds.append(bounds[-1] + length)
        starts = torch.tensor(bounds, dtype=torch.int32).to(q.device, non_blocking=True)
        seqs, tiles = len(lengths), sum(-(-length // QUERY_TILE) for length in lengths)
    check("dense_attention", lib().seventy_dense_attention(
        out.data_ptr(), q3.data_ptr(), k3.data_ptr(), v3.data_ptr(), None if starts is None else starts.data_ptr(),
        seqs, tiles, heads, n, d, scale, kernels._stream(q3)))
    return out.view(shape)
