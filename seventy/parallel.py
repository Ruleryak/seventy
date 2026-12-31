"""Tensor parallel layout: which shard of each weight this process holds, and the collective operations."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch

from .ops import kernels
from .split import GATHER_SUM_BYTES, MLP_ALIGN, VOCAB_ALIGN, HeadSplit, balanced, head_split


@dataclass(frozen=True)
class Parallel:
    """rank of size ranks; custom: the peer-to-peer all-reduce (engine.allreduce.CustomAllReduce) or None for NCCL;
    kv_group: the NCCL group of the ranks that share this rank's KV head (split.kv_groups), when they exist."""

    rank: int = 0
    size: int = 1
    custom: object = None
    kv_group: object = None

    def span(self, total: int, align: int = 1) -> tuple[int, int]:
        """This rank's [start, stop) of total items: an even split when there is one, else parts of whole
        align-sized units (see balanced)."""
        return balanced(total, self.size, self.rank, align)

    def heads(self, heads: int, kv: int) -> HeadSplit:
        return head_split(heads, kv, self.rank, self.size)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        if self.custom is not None and x.dim() == 2 and self.custom.fits(x):
            return self.custom.reduce(x)
        return all_reduce_sum(x)

    def all_gather(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """x of every rank, in rank order (views of one buffer [size * rows, ...]): one gather_into, which writes into
        that buffer. The list form of all_gather adds a temporary buffer and copies out of it."""
        x = x.contiguous()
        out = torch.empty(self.size * x.shape[0], *x.shape[1:], dtype=x.dtype, device=x.device)
        self.gather_into(out, x)
        return out.view(self.size, *x.shape).unbind(0)

    def gather_into(self, out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """all_gather_into_tensor(out, x): small tensors take the peer-to-peer all-gather of the custom all-reduce
        (one launch, CustomAllReduce.gather), others NCCL. Returns out."""
        if self.custom is not None and self.custom.gathers(x):
            return self.custom.gather(x, out)
        torch.distributed.all_gather_into_tensor(out, x.contiguous())
        return out

    def reduce_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None,
                    full_residual: bool = False):
        """(rms_norm(residual + all_reduce(x)) * weight, new residual): x holds this rank's partial sums. The new
        residual is complete on every rank with the custom all-reduce; other all-reduce paths may keep it correct only
        for this rank's shard of rows unless full_residual is set. The normed output is always complete. Callers pass
        the residual on to the next reduce_norm and set full_residual where they read it. Whole copies of the norm
        in a LoRA step apply to the rows of their adapters (ops.norm_copies)."""
        from . import ops

        if (self.size > 1 and self.custom is not None and residual is not None and x.dtype == torch.float16
                and self.custom.fits(x)):
            out = self.custom.norm(x, residual, weight, eps, full_residual)
            ops.norm_copies(weight, out[0], out[1], eps)
            return out
        return ops.rms_norm(self.all_reduce(x), weight, eps, residual)


SINGLE = Parallel()


PROMPT_SUMS = False
"""True inside the forward pass of a prompt step of the row-invariant mode (prompt_step): its all-reduces and
reduce-scatters outside the peer-to-peer kernels take NCCL's sums."""


@contextlib.contextmanager
def prompt_step(step):
    """The forward pass of step: in the row-invariant mode (kernels.ROW_INVARIANT), a step of one sequence with more
    than kernels.ROW_INVARIANT_ROWS rows is a prompt step (decode and verify steps of the mode hold at most that many
    rows), whose all_reduce_sum and reduce_scatter_sum take NCCL's sums (PROMPT_SUMS). A prompt step holds one
    request's chunk, and the scheduler cuts a prompt into chunks by its length and the prefill budget only
    (Scheduler single_prefill, exact_reuse), so the same request on the same engine settings gets the same sums. NCCL
    adds in an order that depends on the size of the message; the ordered sums are needed only where a step holds
    rows of several sequences (decode and verify steps). The sums of a prompt step then differ from those of the
    replicated path when the step splits by rows (qwen4_exp._forward_sp)."""
    global PROMPT_SUMS
    on = kernels.ROW_INVARIANT and step.num_seqs == 1 and step.num_tokens > kernels.ROW_INVARIANT_ROWS
    saved, PROMPT_SUMS = PROMPT_SUMS, on
    try:
        yield
    finally:
        PROMPT_SUMS = saved


SHARD_ALIGN = 64
"""The exchange form of ordered_all_reduce cuts the message into shards of whole multiples of this many values (128
bytes of FP16), padding the end: on 3 V100s, shards of n / 3 values (not 128-byte aligned) made NCCL and the sum
kernels take slow paths (8192 x 2048 FP16: 2.39 ms, aligned 1.34 ms, the same bits; 2 and 4 GPUs: the same times)."""


def all_reduce_sum(x: torch.Tensor, group=None) -> torch.Tensor:
    """The sum of x over the ranks of group (default: all ranks), in place in x, for the all-reduces that the
    peer-to-peer kernels do not take. In the row-invariant mode (kernels.ROW_INVARIANT, --repeatable), outside its
    prompt steps (prompt_step): ordered_all_reduce, whose sums do not depend on a value's place in the message, so a
    row's sum does not depend on the other rows of the step and equals that of the peer-to-peer kernels. Else NCCL's
    all-reduce: every rank
    gets the same sums, and two runs of the same steps get the same bits, which is all that the default mode gives;
    on prompt steps it takes about half the time (8192 x 2048 FP16 on 2, 3 and 4 V100s: 0.99, 0.68 and 0.51 ms
    against 1.68, 1.34 and 0.95 ms). Returns x."""
    if kernels.ROW_INVARIANT and not PROMPT_SUMS:
        return ordered_all_reduce(x, group)
    if torch.distributed.get_world_size(group) == 1:
        return x
    if x.is_contiguous():
        torch.distributed.all_reduce(x, group=group)
        return x
    flat = x.contiguous()
    torch.distributed.all_reduce(flat, group=group)
    x.copy_(flat)
    return x


def ordered_all_reduce(x: torch.Tensor, group=None) -> torch.Tensor:
    """The sum of x over the ranks of group (default: all ranks), in place in x, with the arithmetic of the
    peer-to-peer all-reduce (csrc/allreduce.cu): each value is the sum of the ranks' values in rank order in FP32
    (FP64 for FP64 tensors), rounded once to the dtype of x. NCCL's all-reduce adds in an order that depends on the
    value's place in the message (its ring chunk) and rounds FP16 sums at each step, so two equal rows of one step
    could get different sums, and a row's sum could change with the other rows of the step. Integer tensors take
    NCCL's all-reduce (their sums are exact in any order). Returns x."""
    world = torch.distributed.get_world_size(group)
    if world == 1:
        return x
    if not x.is_floating_point():
        torch.distributed.all_reduce(x, group=group)
        return x
    flat = x.reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    n = flat.numel()
    wide = torch.float64 if x.dtype == torch.float64 else torch.float32
    if n * x.element_size() <= GATHER_SUM_BYTES:
        parts = torch.empty(world * n, dtype=x.dtype, device=x.device)
        torch.distributed.all_gather_into_tensor(parts, flat, group=group)
        total = rank_order_sum(parts.view(world, n), wide).to(x.dtype)
    else:
        shard = -(-n // (world * SHARD_ALIGN)) * SHARD_ALIGN
        if shard * world != n:
            flat = torch.nn.functional.pad(flat, (0, shard * world - n))
        mine = torch.empty(world * shard, dtype=x.dtype, device=x.device)
        torch.distributed.all_to_all_single(mine, flat, group=group)
        summed = rank_order_sum(mine.view(world, shard), wide).to(x.dtype)
        gathered = torch.empty(world * shard, dtype=x.dtype, device=x.device)
        torch.distributed.all_gather_into_tensor(gathered, summed, group=group)
        total = gathered[:n]
    x.copy_(total.view(x.shape))
    return x


def reduce_scatter_sum(out: torch.Tensor, x: torch.Tensor, group=None) -> torch.Tensor:
    """This rank's part of the sum of x over the ranks of group into out (x [world * n, ...], out [n, ...]). In the
    row-invariant mode (kernels.ROW_INVARIANT) outside its prompt steps (prompt_step): ordered_reduce_scatter, the
    arithmetic of the all-reduce of that mode. Else NCCL's reduce-scatter (the all-reduce there is NCCL's too; their
    sums can differ in the last bits). Returns out."""
    if kernels.ROW_INVARIANT and not PROMPT_SUMS:
        return ordered_reduce_scatter(out, x, group)
    if torch.distributed.get_world_size(group) == 1:
        out.copy_(x)
        return out
    torch.distributed.reduce_scatter_tensor(out, x.contiguous(), group=group)
    return out


def ordered_reduce_scatter(out: torch.Tensor, x: torch.Tensor, group=None) -> torch.Tensor:
    """This rank's part of the sum of x over the ranks of group (default: all ranks) into out: x [world * n, ...]
    holds this rank's partial sums of all rows, out [n, ...] gets the sums of rows rank * n .. (rank + 1) * n - 1.
    The arithmetic is that of ordered_all_reduce (and of the peer-to-peer all-reduce): each value is the sum of the
    ranks' values in rank order in FP32 (FP64 for FP64 tensors), rounded once to the dtype of x. One all_to_all moves
    the same bytes as NCCL's reduce-scatter, whose FP16 sums round at each step of the ring. Integer tensors take
    NCCL's reduce-scatter. Returns out."""
    world = torch.distributed.get_world_size(group)
    x = x.contiguous()
    if world == 1:
        out.copy_(x)
        return out
    if not x.is_floating_point():
        torch.distributed.reduce_scatter_tensor(out, x, group=group)
        return out
    parts = torch.empty_like(x)
    torch.distributed.all_to_all_single(parts, x, group=group)
    wide = torch.float64 if x.dtype == torch.float64 else torch.float32
    out.copy_(rank_order_sum(parts.view(world, *out.shape), wide))
    return out


def rank_order_sum(parts: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """parts[0] + parts[1] + ... in this order, in dtype: one addition per part, so no reduction kernel chooses the
    order."""
    total = parts[0].to(dtype, copy=True)
    for p in range(1, parts.shape[0]):
        total.add_(parts[p])
    return total
