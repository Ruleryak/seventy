"""Attention over the paged KV cache for heads of other sizes than 256 (csrc/attention_hd.cu): the projection row
is [per query head: query | gate] then the keys and the values (gated), or [queries][keys][values]; RoPE on the
first rotary_dim values of queries and keys (rotate-half pairs, the temporal positions); no query or key norm; the
output is the attention, times sigmoid(gate) when gated. Used by families whose heads are not 256 values (MiniCPM5: 128). The PyTorch reference is
seventy.ops.reference (apply_rotary, write_kv, paged_attention, sigmoid_gate); tests/test_attention_hd.py compares."""

from __future__ import annotations

import os

import torch

from . import kernels
from ._lib import available, check, lib

HEAD_DIMS = (128,)
"""The head sizes that the kernels take."""
DECODE_ROWS = 512
"""Most query rows (group x new tokens of a sequence) of a step that takes the decode kernel (in groups of 64 rows);
larger steps take the prefill kernel (64-token query tiles per head), which reads each KV head once per query head."""


def decode_splits(num_seqs: int, hkv: int, rows: int, k_cache: torch.Tensor) -> int:
    """Context splits per (sequence, KV head, row group) of decode. INT8 caches with blocks of a power of 2 tokens,
    8 or more (decode_i8w_hd up to 16 rows, verify_i8_hd above 32 rows in groups of 128; one block of 8 warps per SM)
    take one block per SM over all sequences, KV heads and row groups. The other INT8 steps (decode_i8_hd_kernel): one
    sequence takes about one block per SM in total (its row groups of 64 query rows included), more sequences about
    two blocks per SM over the sequences and KV heads (kernels.decode_attention_splits). Other caches take
    kernels.decode_attention_splits."""
    block_size = k_cache.shape[1]
    new_kernels = os.environ.get("SEVENTY_HD_DECODE") != "block"
    if (new_kernels and k_cache.dtype == torch.int8 and block_size & (block_size - 1) == 0 and block_size >= 8
            and (rows <= 16 or rows > 32)):
        groups = 1 if rows <= 16 else -(-rows // 128)
        return max(1, min(256, round(kernels._sm_count(k_cache.device) / (num_seqs * hkv * groups))))
    if k_cache.dtype == torch.int8 and block_size & (block_size - 1) == 0 and num_seqs == 1:
        groups = 1 if rows <= 32 else -(-rows // 64)
        return max(1, min(256, round(kernels._sm_count(k_cache.device) / (hkv * groups))))
    return kernels.decode_attention_splits(num_seqs, hkv, k_cache.device)


def fits(head_dim: int) -> bool:
    """Whether the kernels of this module run heads of head_dim values (the kernel library is there)."""
    return head_dim in HEAD_DIMS and available()


def prep(qkv: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor, slots: torch.Tensor,
         k_cache: torch.Tensor, v_cache: torch.Tensor, hq: int, hkv: int, k_scale: torch.Tensor | None = None,
         v_scale: torch.Tensor | None = None, rope_scale: float = 1.0, gated: bool = True) -> torch.Tensor:
    """Rotated queries FP16 [T, hq, D]; the rotated keys and the values written to the caches at slots (int32 [T]).
    positions: int64 [3, T] (the first row is used); rope_scale multiplies cos and sin (YaRN's attention factor);
    gated: the query projection has a gate after each head's query."""
    kernels._expect(qkv, "qkv", torch.float16)
    if positions.dtype != torch.int64 or not positions.is_contiguous():
        raise ValueError("positions must be contiguous int64")
    kernels._expect(slots, "slots", torch.int32)
    t, d = qkv.shape[0], k_cache.shape[-1]
    q = torch.empty(t, hq, d, dtype=torch.float16, device=qkv.device)
    ks, vs, kind = kernels._kv_args(k_cache, v_cache, k_scale, v_scale)
    check("attn_prep_hd", lib().seventy_attn_prep_hd(
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(), qkv.shape[1],
        positions.data_ptr(), inv_freq.data_ptr(), rope_scale, 2 * inv_freq.numel(), slots.data_ptr(), t, hq, hkv, d,
        int(gated), kernels._stream(qkv)))
    return q


def decode(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
           block_tables: torch.Tensor, query_start: torch.Tensor, context_lens: torch.Tensor, max_query_len: int,
           max_blocks: int, scale: float, k_scale: torch.Tensor | None = None,
           v_scale: torch.Tensor | None = None, gated: bool = True) -> torch.Tensor:
    """Attention FP16 [T, hq * D] (times sigmoid(gate) when gated) of steps with up to DECODE_ROWS query rows per
    sequence and KV head, over the context splits of decode_splits (a sequence uses one split per 128 keys at most
    on INT8 caches with blocks of a power of 2 tokens, else one split per 64 keys)."""
    t, hq, d = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    splits = decode_splits(context_lens.numel(), hkv, (hq // hkv) * max_query_len, k_cache)
    if max_blocks:
        splits = max(1, min(splits, max_blocks // 2))
    need = lib().seventy_decode_attention_hd_workspace(t, hq, d, splits)
    ws = torch.empty(need // 4 + 1, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * d, dtype=torch.float16, device=q.device)
    ks, vs, kind = kernels._kv_args(k_cache, v_cache, k_scale, v_scale)
    check("decode_attention_hd", lib().seventy_decode_attention_hd(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(),
        qkv.shape[1], block_tables.data_ptr(), block_tables.shape[1], query_start.data_ptr(), context_lens.data_ptr(),
        context_lens.numel(), t, max_query_len, block_size, hq, hkv, d, splits, scale, int(gated), ws.data_ptr(),
        ws.numel() * 4, kernels._stream(q)))
    return out


def prefill(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
            block_tables: torch.Tensor, query_start: list[int], query_start_t: torch.Tensor,
            context_lens_t: torch.Tensor, scale: float, k_scale: torch.Tensor | None = None,
            v_scale: torch.Tensor | None = None, gated: bool = True) -> torch.Tensor:
    """Causal attention FP16 [T, hq * D] (times sigmoid(gate) when gated) of any step (64-token query tiles, one block
    per tile and head)."""
    t, hq, d = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    tiles = kernels.prefill_tiles(query_start, q.device)
    out = torch.empty(t, hq * d, dtype=torch.float16, device=q.device)
    ks, vs, kind = kernels._kv_args(k_cache, v_cache, k_scale, v_scale)
    check("prefill_attention_hd", lib().seventy_prefill_attention_hd(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(),
        qkv.shape[1], tiles.data_ptr(), tiles.shape[0], block_tables.data_ptr(), block_tables.shape[1],
        query_start_t.data_ptr(), context_lens_t.data_ptr(), block_size, hq, hkv, d, scale, int(gated),
        kernels._stream(q)))
    return out


def attend(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, step, scale: float,
           k_scale: torch.Tensor | None = None, v_scale: torch.Tensor | None = None,
           gated: bool = True) -> torch.Tensor:
    """The attention of a step (seventy.engine.step.StepInput): decode when its query rows per sequence and KV head
    fit DECODE_ROWS, else prefill."""
    if (q.shape[1] // k_cache.shape[2]) * step.max_query_len <= DECODE_ROWS:
        return decode(q, qkv, k_cache, v_cache, step.block_tables, step.query_start_t, step.context_lens_t,
                      step.max_query_len, step.max_blocks, scale, k_scale, v_scale, gated)
    return prefill(q, qkv, k_cache, v_cache, step.block_tables, step.query_start, step.query_start_t,
                   step.context_lens_t, scale, k_scale, v_scale, gated)
