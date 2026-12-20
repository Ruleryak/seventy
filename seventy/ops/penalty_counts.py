"""The penalty token counts of a step in one launch (csrc/penalty_counts.cu), the GPU form of
seventy.engine.penalties.SlotPenalties.add (which keeps the PyTorch form as its reference)."""

from __future__ import annotations

import torch

from ._lib import check, lib
from .kernels import _stream


def penalty_counts(counts: torch.Tensor, slots: torch.Tensor, tokens: torch.Tensor, count: torch.Tensor,
                   leaving: torch.Tensor | None, lo: int, width: int) -> None:
    """In place on counts int32 [slots, width + 1]: for sequence b, add 1 at the column of each of the first count[b]
    tokens of tokens[b] (int64 [batch, k]) and take 1 away at the column of each of the first count[b] tokens of
    leaving[b] (int64 [batch, kl], -1: none) in row slots[b]. The column of a token id is id - lo inside this rank's
    vocabulary shard [lo, lo + width), else width. CUDA-graph safe."""
    if counts.dtype != torch.int32 or not counts.is_contiguous() or counts.shape[1] != width + 1:
        raise ValueError("penalty_counts takes int32 counts [slots, width + 1]")
    batch, k = tokens.shape
    if not batch:
        return
    if tokens.dtype != torch.int64 or tokens.stride(1) != 1:
        raise ValueError("penalty_counts takes int64 tokens [batch, k] with unit column stride")
    slots = slots if slots.dtype == torch.int32 else slots.int()
    count = count if count.dtype in (torch.int32, torch.int64) else count.long()
    kl = 0 if leaving is None else leaving.shape[1]
    if leaving is not None and (leaving.dtype != torch.int64 or leaving.stride(1) != 1):
        raise ValueError("penalty_counts takes int64 leaving tokens [batch, kl] with unit column stride")
    check("penalty_counts", lib().seventy_penalty_counts(
        counts.data_ptr(), counts.stride(0), slots.contiguous().data_ptr(), tokens.data_ptr(), tokens.stride(0), k,
        leaving.data_ptr() if leaving is not None else None, leaving.stride(0) if leaving is not None else 0, kl,
        count.contiguous().data_ptr(), 1 if count.dtype == torch.int64 else 0, lo, width, batch, _stream(counts)))
