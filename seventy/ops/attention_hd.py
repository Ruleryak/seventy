"""Attention over the paged KV cache for heads of other sizes than 256 (csrc/attention_hd.cu): the projection row
is [per query head: query | gate] then the keys and the values (gated), or [queries][keys][values]; RoPE on the
first rotary_dim values of queries and keys (rotate-half pairs, the temporal positions); no query or key norm; the
output is the attention, times sigmoid(gate) when gated. Used by families whose heads are not 256 values (MiniCPM5: 128). The PyTorch reference is
seventy.ops.reference (apply_rotary, write_kv, paged_attention, sigmoid_gate); tests/test_attention_hd.py compares."""

from __future__ import annotations

import math
import os

import torch

from ..memory import HD_DECODE_ROWS
from . import kernels
from ._lib import available, check, lib

HEAD_DIMS = (128,)
"""The head sizes that the kernels take."""
DECODE_ROWS = HD_DECODE_ROWS
"""Most query rows (group x new tokens of a sequence) of a step that takes the decode kernel (in groups of 64 rows);
larger steps take the prefill kernel (64-token query tiles per head), which reads each KV head once per query head."""


def decode_splits(num_seqs: int, hkv: int, rows: int, k_cache: torch.Tensor) -> int:
    """Context splits per (sequence, KV head, row group) of decode. INT8 caches with blocks of a power of 2 tokens,
    8 or more (decode_i8w_hd up to 16 rows, the verify kernel above 32 rows in groups of 128; one block of 8 warps per
    SM) take at most one block per SM over all sequences, KV heads and row groups (rounded down: a second wave of a
    few blocks takes as long as the first; MiniCPM5 plain steps at 6, 7 and 11 sequences 22-28 % faster than rounded
    to the nearest, verify steps never slower). The other INT8 steps (decode_i8_hd_kernel): one
    sequence takes about one block per SM in total (its row groups of 64 query rows included), more sequences about
    two blocks per SM over the sequences and KV heads (kernels.decode_attention_splits). Other caches take
    kernels.decode_attention_splits."""
    block_size = k_cache.shape[1]
    new_kernels = os.environ.get("SEVENTY_HD_DECODE") != "block"
    if (new_kernels and k_cache.dtype == torch.int8 and block_size & (block_size - 1) == 0 and block_size >= 8
            and (rows <= 16 or rows > 32)):
        groups = 1 if rows <= 16 else -(-rows // 128)
        return max(1, min(256, kernels._sm_count(k_cache.device) // (num_seqs * hkv * groups)))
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
           v_scale: torch.Tensor | None = None, gated: bool = True, *, splits: int | None = None,
           verify_from: int | None = None, token_splits: int | None = None,
           workspace: torch.Tensor | None = None) -> torch.Tensor:
    """Attention FP16 [T, hq * D] (times sigmoid(gate) when gated) of steps with up to DECODE_ROWS query rows per
    sequence and KV head, over the context splits of decode_splits (a sequence uses one split per 128 keys at most
    on INT8 caches with blocks of a power of 2 tokens, else one split per 64 keys). splits: this split count
    instead (max_blocks then does not change it). On INT8 caches with blocks of a power of 2 tokens (8 or more), in
    steps of more than 16 rows per KV head the sequences with fewer context keys than verify_from (default:
    VERIFY_FROM for max_query_len tokens) run on per-token decode blocks with token_splits splits each (default: at
    most one block per SM over the step, at least one split). workspace: an FP32 tensor for the split partials
    (default: a new one of the caching allocator). splits, verify_from, token_splits and workspace are keyword-only:
    each caller names them."""
    t, hq, d = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    num_seqs = context_lens.numel()
    rows = (hq // hkv) * max_query_len
    if splits is not None:
        max_blocks = 0
    else:
        splits = decode_splits(num_seqs, hkv, rows, k_cache)
    if max_blocks:
        splits = max(1, min(splits, max_blocks // 2))
    need = lib().seventy_decode_attention_hd_workspace(t, hq, d, splits)
    ws = workspace if workspace is not None else torch.empty(need // 4 + 1, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * d, dtype=torch.float16, device=q.device)
    ks, vs, kind = kernels._kv_args(k_cache, v_cache, k_scale, v_scale)
    split_cap, vfrom = splits, 0
    if rows > 16 and _warp_cache(k_cache):
        vfrom = verify_tokens_from(max_query_len, num_seqs) if verify_from is None else verify_from
        if token_splits is None:
            token_splits = max(1, kernels._sm_count(q.device) // (num_seqs * hkv * -(-rows // 16)))
        split_cap = max(1, min(splits, token_splits))
    check("decode_attention_hd", lib().seventy_decode_attention_hd(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, qkv.data_ptr(),
        qkv.shape[1], block_tables.data_ptr(), block_tables.shape[1], query_start.data_ptr(), context_lens.data_ptr(),
        num_seqs, t, max_query_len, block_size, hq, hkv, d, splits, split_cap, min(vfrom, INT_MAX), scale,
        int(gated), ws.data_ptr(), ws.numel() * 4, kernels._stream(q)))
    return out


ROW_INVARIANT_ATTENTION = os.environ.get("SEVENTY_HD_ROW_INVARIANT", "tokens")
"""The attention of the row-invariant mode (kernels.ROW_INVARIANT): "tokens" (decode_tokens: each token as a plain
step of its own; the default) or "ranges" (decode_canon: key ranges from each row's own position, in plain and verify
steps). Measured on one V100, MiniCPM5-15B Q4_K_M with its DSpark drafter, greedy decode of 384 tokens per stream,
tokens per second of "tokens" against "ranges": 1 stream +8 % (1.5K tokens of context), +1 % (5.7K), +3 % (24K),
+32 % (100K); 4 streams +0 % (1.5K), +5 % (24K). Per attention call "tokens" is faster at every plain step (7 to
51 %, 2K to 128K keys, 1 and 4 sequences) and at verify steps of 2 tokens, and slower at verify steps of 6 tokens
below 128K keys and of 8 tokens (the drafter then takes fewer verify rows). Both forms give each row the same bits in
any step."""


def token_layout(block_tables: torch.Tensor, query_start: torch.Tensor, context_lens: torch.Tensor,
                 n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(block tables, query starts, context lengths) of a step of n new tokens per sequence in which each token is
    a sequence of its own: token j of sequence b becomes sequence b * n + j with the table of b and the context
    context_lens[b] + j (the keys before it). n = 1: the arguments."""
    if n == 1:
        return block_tables, query_start, context_lens
    seqs, width, dev = context_lens.numel(), block_tables.shape[1], context_lens.device
    tables = block_tables.unsqueeze(1).expand(seqs, n, width).reshape(seqs * n, width).contiguous()
    lens = (context_lens.view(seqs, 1) + torch.arange(n, dtype=torch.int32, device=dev)).view(-1)
    return tables, torch.arange(seqs * n + 1, dtype=torch.int32, device=dev), lens


def decode_tokens(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                  block_tables: torch.Tensor, query_start: torch.Tensor, context_lens: torch.Tensor,
                  max_query_len: int, scale: float, k_scale: torch.Tensor | None = None,
                  v_scale: torch.Tensor | None = None, gated: bool = True,
                  layout: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """decode in the row-invariant mode with ROW_INVARIANT_ATTENTION "tokens": each token of a step of
    max_query_len new tokens per sequence (the same number for each sequence) runs as a plain step of one token with
    the split count of one sequence (decode_splits of 1 sequence and 1 token), so a row gets the bits of a plain step
    at its position in a step of any number of rows and sequences. Steps of 3 or more tokens with 16 query heads per
    KV head on the warp decode kernel (_warp_cache) run on decode's per-token blocks (verify_from INT_MAX,
    token_splits = that split count): the blocks of one split of a sequence's tokens run side by side and read the
    split's keys from the L2 cache after the first token (MiniCPM5 shapes, 1 and 4 sequences, 2K to 128K keys: the
    same bits, 0 to 30 % faster at 3 to 8 tokens; at 2 tokens -11 to +3 %). Else each token runs as a sequence of
    its own (token_layout; layout: token_layout of these arguments, computed when None)."""
    hq, hkv = q.shape[1], k_cache.shape[2]
    splits = decode_splits(1, hkv, hq // hkv, k_cache)
    if max_query_len >= 3 and hq // hkv == 16 and _warp_cache(k_cache):
        return decode(q, qkv, k_cache, v_cache, block_tables, query_start, context_lens, max_query_len, 0, scale,
                      k_scale, v_scale, gated, splits=splits, verify_from=INT_MAX, token_splits=splits)
    tables, starts, lens = layout or token_layout(block_tables, query_start, context_lens, max_query_len)
    return decode(q, qkv, k_cache, v_cache, tables, starts, lens, 1, 0, scale, k_scale, v_scale, gated, splits=splits)


def _step_token_layout(step) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """token_layout of a step, made once per step for all its layers (again inside a CUDA graph capture, so the
    graph holds the copies)."""
    capturing = step.context_lens_t.is_cuda and torch.cuda.is_current_stream_capturing()
    key = (step.max_query_len, capturing)
    memo = getattr(step, "_hd_token_layout", None)
    if memo is None or memo[0] != key:
        memo = (key, token_layout(step.block_tables, step.query_start_t, step.context_lens_t, step.max_query_len))
        step._hd_token_layout = memo
    return memo[1]


def canon_fits(k_cache: torch.Tensor, k_scale: torch.Tensor | None) -> bool:
    """True if decode_canon takes this cache: INT8 with blocks of a power of 2 tokens, 8 or more."""
    bs = k_cache.shape[1]
    return k_scale is not None and k_cache.dtype == torch.int8 and bs >= 8 and bs & (bs - 1) == 0


def decode_canon(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                 block_tables: torch.Tensor, query_start: torch.Tensor, context_lens: torch.Tensor, max_query_len: int,
                 scale: float, k_scale: torch.Tensor, v_scale: torch.Tensor, gated: bool = True) -> torch.Tensor:
    """decode in the row-invariant mode (kernels.ROW_INVARIANT; seventy_decode_attention_hd_canon): a row gets the
    same bits in a step of any number of rows and sequences (plain and verify steps), at most kernels.VERIFY_CANON
    key ranges per row. INT8 caches only (canon_fits)."""
    t, hq, d = q.shape
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    canon = kernels.VERIFY_CANON
    ws = torch.empty(t * hq * canon * 130, dtype=torch.float32, device=q.device)
    out = torch.empty(t, hq * d, dtype=torch.float16, device=q.device)
    check("decode_attention_hd_canon", lib().seventy_decode_attention_hd_canon(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr(),
        qkv.data_ptr(), qkv.shape[1], block_tables.data_ptr(), block_tables.shape[1], query_start.data_ptr(),
        context_lens.data_ptr(), context_lens.numel(), t, max_query_len, block_size, hq, hkv, canon, scale,
        int(gated), ws.data_ptr(), ws.numel() * 4, kernels._stream(q)))
    return out


INT_MAX = 2 ** 31 - 1
"""verify_from value for per-token decode blocks at every context length."""


def _parse_verify_from(text: str | None) -> dict[int, int] | None:
    """SEVENTY_HD_VERIFY_FROM="T:keys,..." ("inf": per-token blocks at every context) as {T: keys}."""
    if not text:
        return None
    table = {}
    for item in text.split(","):
        n, _, keys = item.partition(":")
        table[int(n)] = INT_MAX if keys.strip() == "inf" else int(keys)
    return table


VERIFY_FROM: dict[int, int] = _parse_verify_from(os.environ.get("SEVENTY_HD_VERIFY_FROM")) or {}
"""SEVENTY_HD_VERIFY_FROM="T:keys,..." ("inf": every context): per number of new tokens, for any number of
sequences, the context keys from which a sequence takes the verify kernel; it replaces VERIFY_TABLE (empty: the
table)."""

VERIFY_TABLE: dict[tuple[int, int], int] = {
    **{(2, s): INT_MAX for s in range(1, 9)}, **{(3, s): INT_MAX for s in range(1, 7)},
    **{(4, s): INT_MAX for s in (1, 2, 3, 4, 5, 7, 8)},
    (6, 1): 29440, (6, 2): 13312, (6, 3): 7360, (6, 5): 2432, (6, 6): 6080,
    (8, 1): 23680, (8, 2): 5952, (8, 4): 2880, (8, 5): 4224}
"""Per (new tokens, sequences) of a step with more than 16 query rows per KV head (the DSpark verify widths 2, 3, 4,
6 and 8 tokens, 1 to 8 sequences): the context keys from which a sequence takes the verify kernel (decode_i8_hd_kernel
at 32 rows, verify_i8_hd at 33-64 rows, verify_tile_hd above); shorter contexts take per-token decode blocks
(decode_i8w_hd per 16 rows). Not listed: the verify kernel for every sequence. Measured on one V100 at MiniCPM5
shapes (32 query heads, 2 KV heads of 128, INT8 cache), 2K to 128K keys, all variants in one process: INT_MAX where
the per-token blocks were faster at every context; a threshold (the crossover of the two, interpolated between the
measured contexts) where they were faster at short contexts and the step with both launches (1.0-1.8 us per layer
more) stayed at or below the old verify kernel at every context and nearer the faster of the two than either alone;
0 elsewhere."""


def verify_tokens_from(tokens: int, seqs: int = 1) -> int:
    """The context from which a sequence of a verify step of `tokens` new tokens per sequence and `seqs` sequences
    takes the verify kernel (VERIFY_FROM when set, else VERIFY_TABLE)."""
    if VERIFY_FROM:
        return VERIFY_FROM.get(tokens, 0)
    return VERIFY_TABLE.get((tokens, seqs), 0)


def _warp_cache(k_cache: torch.Tensor) -> bool:
    """INT8 caches with blocks of a power of 2 tokens, 8 or more: the warp decode kernel (per-token verify blocks)."""
    block_size = k_cache.shape[1]
    return (k_cache.dtype == torch.int8 and block_size >= 8 and block_size & (block_size - 1) == 0
            and os.environ.get("SEVENTY_HD_DECODE") != "block")


def prefill(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
            block_tables: torch.Tensor, query_start: list[int], query_start_t: torch.Tensor,
            context_lens_t: torch.Tensor, scale: float, k_scale: torch.Tensor | None = None,
            v_scale: torch.Tensor | None = None, gated: bool = True) -> torch.Tensor:
    """Causal attention FP16 [T, hq * D] (times sigmoid(gate) when gated) of any step: prefill_mma for heads of 128
    values (SEVENTY_HD_PREFILL=wmma selects the earlier kernel: 64-token query tiles on WMMA, one block per tile and
    head)."""
    if q.shape[2] == PREFILL_MMA_HEAD_DIM and os.environ.get("SEVENTY_HD_PREFILL") != "wmma":
        gate = (qkv, qkv.shape[1], 2 * q.shape[2], q.shape[2]) if gated else None
        return prefill_mma(q, k_cache, v_cache, block_tables, query_start, query_start_t, context_lens_t, scale,
                           k_scale, v_scale, gate)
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


PREFILL_MMA_HEAD_DIM = 128
"""The head size of prefill_mma (csrc/attention_hd_prefill.cu)."""
PREFILL_MMA_TOKENS = 128
"""New tokens per query tile of prefill_mma (one block of 8 warps per tile, head and key split)."""
PREFILL_MMA_MAX_SPLITS = 16
"""Most key splits per query tile of prefill_mma."""


def prefill_mma_splits(blocks: int, device) -> int:
    """Key splits of prefill_mma for a step of `blocks` (query tile, head) blocks (one block per SM at a time). Fewer
    blocks than two per SM: enough splits for two per SM (at most PREFILL_MMA_MAX_SPLITS). Else the splits of 1 to 4
    whose last wave of blocks is fullest (a split costs one percent): the blocks of a long context take about the
    same time, so a last wave of a few blocks leaves most SMs idle. The kernel uses fewer splits for short contexts
    (at least 4 key tiles of 64 per split)."""
    sms = kernels._sm_count(device)
    if blocks < 2 * sms:
        return max(1, min(PREFILL_MMA_MAX_SPLITS, -(-2 * sms // max(1, blocks))))

    def worth(splits: int) -> float:
        waves = blocks * splits / sms
        return waves / math.ceil(waves) - 0.01 * (splits - 1)

    return max(range(1, 5), key=worth)


def prefill_mma(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_tables: torch.Tensor,
                query_start: list[int], query_start_t: torch.Tensor, context_lens_t: torch.Tensor, scale: float,
                k_scale: torch.Tensor | None = None, v_scale: torch.Tensor | None = None,
                gate: tuple[torch.Tensor, int, int, int] | None = None, sink: torch.Tensor | None = None,
                rel: torch.Tensor | None = None, proj_t: torch.Tensor | None = None,
                splits: int | None = None) -> torch.Tensor:
    """Causal attention FP16 [T, hq * 128] of the new tokens of a step (q FP16 [T, hq, 128]) over the paged caches
    (csrc/attention_hd_prefill.cu): 128-token query tiles on mma.m8n8k4, one block of 8 warps per tile, head and key
    split. gate: (tensor, row stride, head stride, first column) in elements, FP16; the output is the attention
    times sigmoid(gate[t, first column + h * head stride + d]). sink: FP16 [T, hq] (any row stride, unit column
    stride), one more unscaled logit per row with a zero value vector. rel FP32 [T, hq, 16] and proj_t FP32
    [extent, 16]: the relative bias rel[t, h] . proj_t[d] of the distances d = p_t - p_j < extent (Inkling's global
    layers). splits: default prefill_mma_splits."""
    t, hq, d = q.shape
    if d != PREFILL_MMA_HEAD_DIM:
        raise ValueError(f"prefill_mma takes heads of {PREFILL_MMA_HEAD_DIM} values, not {d}")
    hkv, block_size = k_cache.shape[2], k_cache.shape[1]
    tiles = kernels.prefill_tiles(query_start, q.device, PREFILL_MMA_TOKENS)
    if splits is None:
        splits = prefill_mma_splits(tiles.shape[0] * hq, q.device)
    out = torch.empty(t, hq * d, dtype=torch.float16, device=q.device)
    ks, vs, kind = kernels._kv_args(k_cache, v_cache, k_scale, v_scale)
    gate_ptr, gate_ld, gate_hs = None, 0, 0
    if gate is not None:
        g, gate_ld, gate_hs, first = gate
        if not g.is_cuda or g.dtype != torch.float16:
            raise ValueError("gate must be a CUDA float16 tensor")
        gate_ptr = g.data_ptr() + 2 * first
    sink_ptr, sink_ld = None, 0
    if sink is not None:
        if not sink.is_cuda or sink.dtype != torch.float16 or sink.stride(1) != 1:
            raise ValueError("sink must be a CUDA float16 tensor with unit column stride")
        sink_ptr, sink_ld = sink.data_ptr(), sink.stride(0)
    rel_ptr, proj_ptr, extent = None, None, 0
    if rel is not None:
        kernels._expect(rel, "rel", torch.float32)
        kernels._expect(proj_t, "proj_t", torch.float32)
        if rel.shape != (t, hq, 16) or proj_t.shape[1] != 16:
            raise ValueError("rel must be [T, hq, 16] and proj_t [extent, 16]")
        rel_ptr, proj_ptr, extent = rel.data_ptr(), proj_t.data_ptr(), proj_t.shape[0]
    need = lib().seventy_prefill_hd128_workspace(t, hq, splits)
    ws = torch.empty(max(1, need // 4), dtype=torch.float32, device=q.device)
    check("prefill_hd128", lib().seventy_prefill_hd128(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), ks, vs, kind, gate_ptr, gate_ld,
        gate_hs, sink_ptr, sink_ld, tiles.data_ptr(), tiles.shape[0], block_tables.data_ptr(), block_tables.shape[1],
        query_start_t.data_ptr(), context_lens_t.data_ptr(), t, block_size, hq, hkv, scale, rel_ptr, proj_ptr, extent,
        splits, ws.data_ptr(), ws.numel() * 4, kernels._stream(q)))
    return out


def attend(q: torch.Tensor, qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, step, scale: float,
           k_scale: torch.Tensor | None = None, v_scale: torch.Tensor | None = None,
           gated: bool = True) -> torch.Tensor:
    """The attention of a step (seventy.engine.step.StepInput): decode when its query rows per sequence and KV head
    fit DECODE_ROWS, else prefill. In the row-invariant mode: decode_canon or decode_tokens (ROW_INVARIANT_ATTENTION)
    on INT8 caches that decode_canon takes, decode_tokens on the others (FP16 caches)."""
    if (q.shape[1] // k_cache.shape[2]) * step.max_query_len <= DECODE_ROWS:
        canon = canon_fits(k_cache, k_scale)
        tokens = ROW_INVARIANT_ATTENTION == "tokens" or not canon
        if kernels.ROW_INVARIANT and step.query_start and step.num_seqs > 1 and (
                step.query_start[-1] != step.max_query_len * (len(step.query_start) - 1)):
            variant = decode_tokens if tokens else decode_canon
            return kernels.by_token_count(
                lambda q_, qkv_, tables, starts, lens, n: variant(q_, qkv_, k_cache, v_cache, tables, starts, lens, n,
                                                                 scale, k_scale, v_scale, gated),
                q, qkv, step.block_tables, step.query_start, step.context_lens_t, q.shape[1] * q.shape[2])
        if (kernels.ROW_INVARIANT and step.query_start
                and step.query_start[-1] == step.max_query_len * (len(step.query_start) - 1)):
            if tokens:
                return decode_tokens(q, qkv, k_cache, v_cache, step.block_tables, step.query_start_t,
                                     step.context_lens_t, step.max_query_len, scale, k_scale, v_scale, gated,
                                     _step_token_layout(step))
            return decode_canon(q, qkv, k_cache, v_cache, step.block_tables, step.query_start_t, step.context_lens_t,
                                step.max_query_len, scale, k_scale, v_scale, gated)
        return decode(q, qkv, k_cache, v_cache, step.block_tables, step.query_start_t, step.context_lens_t,
                      step.max_query_len, step.max_blocks, scale, k_scale, v_scale, gated)
    out = prefill(q, qkv, k_cache, v_cache, step.block_tables, step.query_start, step.query_start_t,
                  step.context_lens_t, scale, k_scale, v_scale, gated)
    kernels.run_host_work()
    return out
