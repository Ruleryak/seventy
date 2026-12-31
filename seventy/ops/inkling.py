"""The attention ops of Inkling 2 (csrc/inkling.cu): the query, relative-state and key-value prep with the short
convolutions of the keys and values, the attention with the relative bias, the window, the sinks and the output gate,
the hidden-size short convolutions, and the convolution state commit. CUDA tensors run the kernels; CPU tensors run
seventy.ops.inkling_reference.

Batch layout as in seventy.engine.step.StepInput: sequence b owns rows [query_start[b], query_start[b + 1]) and has
context_lens[b] cached tokens before them. The KV caches are INT8 [rows, Hkv, 128] (the paged caches
[blocks, block_size, Hkv, 128], or the windowed ring [slots + 1, ring, Hkv, 128] of seventy.families.KVSpec) with
FP32 scales [rows, Hkv], or FP16 without scales (the scale arguments None). Convolution states are FP16 [slots + 1, channels, 3] (seventy.families.StateSpec with commit
"window"); convolution weights FP32 [channels, 4] with column j for the input j steps back.
"""

from __future__ import annotations

import math

import torch

from . import inkling_reference as reference
from . import kernels
from ._lib import check, lib

HEAD_DIM = 128
REL_DIM = 16
TAPS = 4
QK_CLIP = reference.QK_CLIP
REL_CLIP = reference.REL_CLIP
MAX_ROWS = 64
PER_SEQUENCE_ROWS = 64
"""Steps with at most this many new tokens per sequence run the convolutions with one block per sequence, which also
writes the state (decode and verify steps). Longer steps run one block per token and write the state after."""
CANON_RANGES = 40
"""Most key ranges per row of the canon form of seventy_inkling_attention (canon > 0): at one sequence, about as many
blocks as SMs for decode steps. The row-invariant mode of --repeatable takes it for steps of at most 32 rows per KV
head; --exact-drafts takes the token form (token_attention), whose rows have the bits of the default plain step (8-token
verify steps of one sequence: 1.59 / 1.84 / 1.89 / 3.07 times the default attention at 2K / 8K / 32K / 128K tokens,
the canon form 2.02 / 1.61 / 1.41 / 1.14)."""
MIN_SPLIT_KEYS = 128


def _stream(t: torch.Tensor) -> int:
    return torch.cuda.current_stream(t.device).cuda_stream


def _sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _ptr(t: torch.Tensor | None) -> int | None:
    return None if t is None else t.data_ptr()


def _ld(t: torch.Tensor | None) -> int:
    return 0 if t is None else t.stride(0)


def _check_cache(cache: torch.Tensor, k_scale: torch.Tensor | None, v_scale: torch.Tensor | None) -> None:
    if cache.dtype == torch.int8 and (k_scale is None or v_scale is None):
        raise ValueError("INT8 KV caches need their scales")
    if cache.dtype != torch.int8 and (k_scale is not None or v_scale is not None):
        raise ValueError("FP16 KV caches take no scales")
    if cache.is_cuda and cache.dtype not in (torch.int8, torch.float16):
        raise ValueError(f"KV caches must be INT8 or FP16, not {cache.dtype}")


def _rows(t: torch.Tensor) -> None:
    if t.dim() != 2 or t.stride(1) != 1 or t.dtype != torch.float16:
        raise ValueError("projection outputs must be FP16 rows with unit column stride")


def attn_prep(q_raw: torch.Tensor, r_raw: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor,
              q_scale: torch.Tensor, r_scale: torch.Tensor, k_conv: torch.Tensor, v_conv: torch.Tensor,
              k_state: torch.Tensor, v_state: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
              k_cache_scale: torch.Tensor, v_cache_scale: torch.Tensor, query_start_t: torch.Tensor,
              context_lens_t: torch.Tensor, state_slots_t: torch.Tensor, max_query_len: int,
              kv_rows: torch.Tensor | None = None, ring: int = 0, k_taps: torch.Tensor | None = None,
              v_taps: torch.Tensor | None = None, log_scaling: tuple[float, int] | None = None, commit: bool = True,
              q_clip: float = QK_CLIP, r_clip: float = REL_CLIP, k_clip: float = QK_CLIP, eps: float = 1e-6
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """Queries FP16 [T, Hq, 128] and relative states FP32 [T, Hq, 16]; the keys and values of the new tokens go to
    the caches. q_raw [T, Hq * 128], r_raw [T, Hq * 16], k_in and v_in [T, Hkv * 128], k_taps and v_taps
    [T, Hkv * 4] (global layers) are FP16 views of the projection outputs (any row stride). Cache row of token t:
    kv_rows[t]; else, with ring > 0, state_slots[b] * ring + position % ring; else t (the chunk caches of a prefill
    step). log_scaling = (alpha, n_floor) for the global layers. commit: write the new convolution states (a
    speculative verify step passes False and commits later with conv_commit). FP16 caches take no scales (None)."""
    _check_cache(k_cache, k_cache_scale, v_cache_scale)
    t = q_raw.shape[0]
    hq = q_scale.shape[0]
    hkv = k_in.shape[1] // HEAD_DIM
    if not q_raw.is_cuda:
        qs, cl, ss = query_start_t.tolist(), context_lens_t.tolist(), state_slots_t.tolist()
        positions = torch.cat([torch.arange(c, c + qs[b + 1] - qs[b]) for b, c in enumerate(cl)])
        q, rel = reference.qr_prep(q_raw, r_raw, q_scale, r_scale, positions, log_scaling, q_clip, r_clip)
        if kv_rows is None:
            if ring > 0:
                counts = torch.tensor([qs[b + 1] - qs[b] for b in range(len(cl))])
                seq = torch.repeat_interleave(torch.tensor(ss), counts)
                kv_rows = seq * ring + positions % ring
            else:
                kv_rows = torch.arange(t)
        reference.kv_prep(k_in, v_in, k_conv, v_conv, k_state, v_state, qs, cl, ss, kv_rows, k_cache, v_cache,
                          k_cache_scale, v_cache_scale, k_taps, v_taps, commit, k_clip, eps)
        return q, rel
    for x in (q_raw, r_raw, k_in, v_in) + tuple(x for x in (k_taps, v_taps) if x is not None):
        _rows(x)
    q = torch.empty(t, hq, HEAD_DIM, dtype=torch.float16, device=q_raw.device)
    rel = torch.empty(t, hq, REL_DIM, dtype=torch.float32, device=q_raw.device)
    num_seqs = context_lens_t.numel()
    per_sequence = max_query_len <= PER_SEQUENCE_ROWS
    alpha, floor = log_scaling if log_scaling is not None else (0.0, 0)
    code = lib().seventy_inkling_attn_prep(
        q.data_ptr(), rel.data_ptr(), q_raw.data_ptr(), _ld(q_raw), r_raw.data_ptr(), _ld(r_raw), k_in.data_ptr(),
        _ld(k_in), v_in.data_ptr(), _ld(v_in), _ptr(k_taps), _ld(k_taps), _ptr(v_taps), _ld(v_taps),
        q_scale.data_ptr(), r_scale.data_ptr(), k_conv.data_ptr(), v_conv.data_ptr(), k_state.data_ptr(),
        v_state.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), _ptr(k_cache_scale),
        _ptr(v_cache_scale), _ptr(kv_rows), ring, query_start_t.data_ptr(), context_lens_t.data_ptr(),
        state_slots_t.data_ptr(), num_seqs, t, int(per_sequence), int(commit), hq, hkv, float(alpha), float(floor),
        q_clip, r_clip, k_clip, eps, _stream(q_raw),
    )
    check("inkling_attn_prep", code)
    if commit and not per_sequence:
        conv_commit(conv_entries([(k_state, k_in), (v_state, v_in)]), query_start_t, context_lens_t, state_slots_t)
    return q, rel


_COUNTERS: dict = {}
COUNTERS = 1 << 16


def _counters(device: torch.device, needed: int) -> torch.Tensor | None:
    """The split counters of seventy_inkling_attention on a device: zero between calls, shared by all calls (they run
    one after another on one stream). None when a step needs more than COUNTERS (a merge kernel runs instead)."""
    if needed > COUNTERS:
        return None
    c = _COUNTERS.get(device)
    if c is None:
        c = _COUNTERS[device] = torch.zeros(COUNTERS, dtype=torch.int32, device=device)
    return c


def heads_per_block_for(num_seqs: int, hkv: int, rows: int) -> int:
    """KV heads per block of the attention kernels: 1 for one or two sequences (more blocks per sequence), then half
    the sequences, at most 8 up to 8 rows per KV head, 2 up to 32 rows, else 1. Measured on V100 decode steps
    (bench/bench_inkling_attention.py)."""
    most = 8 if rows <= 8 else 2 if rows <= 32 else 1
    h = 1
    while h * 2 <= min(most, num_seqs // 2) and hkv % (h * 2) == 0:
        h *= 2
    return h


def attention_splits(num_seqs: int, hkv: int, device: torch.device, heads: int = 1) -> int:
    """Key splits per sequence: about one block per SM over the step (heads KV heads per block): rounded down (a
    second wave of a few blocks takes as long as the first: 7 and 11 sequences 20-32 % faster than rounded to the
    nearest), but rounded to the nearest when rounding down leaves more than 40 % of the SMs idle (11 sequences x 8
    tokens on 44 blocks: 2-5 % slower than 88); at least one split. The kernel uses fewer for short contexts (at least
    MIN_SPLIT_KEYS keys per split), so the launch does not depend on the context lengths."""
    units, sms = max(1, num_seqs * hkv // heads), _sm_count(device)
    down = sms // units
    if down * units < 0.6 * sms:
        return max(1, min(128, round(sms / units)))
    return max(1, min(128, down))


def attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, k_scale: torch.Tensor,
              v_scale: torch.Tensor, query_start_t: torch.Tensor, context_lens_t: torch.Tensor, max_query_len: int,
              scale: float, rel: torch.Tensor | None = None, proj_t: torch.Tensor | None = None,
              sink: torch.Tensor | None = None, gate: torch.Tensor | None = None, window: int = 0,
              block_tables: torch.Tensor | None = None, table_rows: torch.Tensor | None = None,
              ring_slots: torch.Tensor | None = None, chunk: tuple | None = None, splits: int | None = None,
              min_split_keys: int = MIN_SPLIT_KEYS, heads_per_block: int = 0, canon: int | None = None, *,
              out: torch.Tensor | None = None, workspace: torch.Tensor | None = None,
              token_rows: tuple | None = None) -> torch.Tensor:
    """Gated attention output FP16 [T, Hq * 128] of q FP16 [T, Hq, 128], at most MAX_ROWS rows (Hq / Hkv times
    max_query_len) per sequence and KV head. Keys: the paged caches with block_tables (row table_rows[b], or b), or
    the ring of ring_slots[b] (k_cache [slots + 1, ring, Hkv, 128]); chunk = (k, v, k_scale, v_scale, start_t,
    row_t): positions from start_t[b] on are rows row_t[b] + p - start_t[b] of the chunk caches. rel FP32
    [T, Hq, 16] and proj_t FP32 [extent, 16]: the relative bias; sink FP16 [T, Hq] and gate FP16 [T, Hq * 128] are
    views with any row stride. window > 0: a row sees its last window positions (decode and verify steps of windowed
    layers with at least 12 rows per KV head or 7 sequences take one KV head per block by default: Inkling 2 Mini,
    window 1024, 4 to 16 tokens x 4 to 8 sequences and 1 token x 7 to 8 sequences: up to 41 % faster than
    heads_per_block_for, never slower). FP16 caches and chunk caches take no
    scales (None). canon: the canon form with at most canon key ranges per row (0: off); None: with
    kernels.invariant_attention, the token form (token_attention) for --exact-drafts (kernels.PROMPT_DEFAULT, or
    outside the row-invariant mode) in steps of several rows or sequences without chunk caches, table rows or given
    splits and block shape, and for --repeatable (the row-invariant mode without PROMPT_DEFAULT) the canon form of
    CANON_RANGES in steps of at most 32 rows per KV head without chunk caches or table rows; else off. out
    (FP16 [T, Hq * 128]) and workspace (FP32, at least seventy_inkling_attention_workspace bytes): buffers for the
    output and the split partials, made by the call when None. token_rows: token_rows of the step for the token form
    (step_token_rows: once per step), made by the call when None."""
    _check_cache(k_cache, k_scale, v_scale)
    if chunk is not None:
        _check_cache(chunk[0], chunk[2], chunk[3])
        if chunk[0].dtype != k_cache.dtype:
            raise ValueError("the chunk caches must have the dtype of the ring")
    t, hq, _ = q.shape
    hkv = k_cache.shape[-2]
    if not q.is_cuda:
        qs, cl = query_start_t.tolist(), context_lens_t.tolist()
        tables = None
        if block_tables is not None:
            tables = block_tables if table_rows is None else block_tables[table_rows.long()]
        ring_rows = k_cache.shape[1] if block_tables is None else 0
        ref_chunk = None
        if chunk is not None:
            ref_chunk = (*chunk[:4], chunk[4].tolist(), chunk[5].tolist())
        return reference.attention(q, k_cache, v_cache, qs, cl, tables, scale, rel,
                                   None if proj_t is None else proj_t.T, sink, gate, window, k_scale, v_scale,
                                   None if ring_slots is None else ring_slots.tolist(), ring_rows, ref_chunk)
    num_seqs = context_lens_t.numel()
    rows = hq // hkv * max_query_len
    if canon is None:
        token = kernels.PROMPT_DEFAULT or not kernels.ROW_INVARIANT
        if (token and kernels.invariant_attention(num_seqs) and chunk is None and table_rows is None
                and (num_seqs > 1 or max_query_len > 1) and splits is None and heads_per_block == 0):
            return token_attention(q, k_cache, v_cache, k_scale, v_scale, query_start_t, context_lens_t, scale, rel,
                                   proj_t, sink, gate, window, block_tables, ring_slots, min_split_keys, out=out,
                                   rows=token_rows)
        canon = (CANON_RANGES if not token and kernels.invariant_attention(num_seqs) and rows <= 32 and chunk is None
                 and table_rows is None else 0)
    if canon:
        heads_per_block = 1
        splits = 2 * (canon + 2)
    if heads_per_block == 0:
        heads_per_block = (1 if window and chunk is None and (rows >= 12 or num_seqs >= 7)
                           else heads_per_block_for(num_seqs, hkv, rows))
    if splits is None:
        splits = attention_splits(num_seqs, hkv, q.device, heads_per_block)
    need = lib().seventy_inkling_attention_workspace(t, hq, splits)
    if workspace is not None and workspace.numel() * 4 < need:
        raise ValueError(f"the workspace has {workspace.numel() * 4} bytes, the call needs {need}")
    ws = None if not need else workspace if workspace is not None else torch.empty(
        max(1, need // 4), dtype=torch.float32, device=q.device)
    if out is None:
        out = torch.empty(t, hq * HEAD_DIM, dtype=torch.float16, device=q.device)
    ck = cv = cks = cvs = cstart = crow = None
    if chunk is not None:
        ck, cv, cks, cvs, cstart, crow = chunk
    if block_tables is not None:
        bs = k_cache.shape[1]
        paged = (block_tables.data_ptr(), block_tables.shape[1], _ptr(table_rows), bs, None, 0)
    else:
        paged = (None, 0, None, 0, ring_slots.data_ptr(), k_cache.shape[1])
    code = lib().seventy_inkling_attention(
        out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), _ptr(k_scale), _ptr(v_scale),
        _ptr(ck), _ptr(cv), _ptr(cks), _ptr(cvs), _ptr(rel), _ptr(proj_t), 0 if proj_t is None else proj_t.shape[0],
        _ptr(sink), _ld(sink), _ptr(gate), _ld(gate), *paged, _ptr(cstart), _ptr(crow), query_start_t.data_ptr(),
        context_lens_t.data_ptr(), num_seqs, t, max_query_len, hq, hkv, window, scale, splits, min_split_keys,
        heads_per_block, canon, _ptr(_counters(q.device, num_seqs * hkv)), _ptr(ws),
        0 if ws is None else ws.numel() * 4,
        _stream(q),
    )
    check("inkling_attention", code)
    kernels.run_host_work()
    return out


def token_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, k_scale: torch.Tensor,
                    v_scale: torch.Tensor, query_start_t: torch.Tensor, context_lens_t: torch.Tensor, scale: float,
                    rel: torch.Tensor | None = None, proj_t: torch.Tensor | None = None,
                    sink: torch.Tensor | None = None, gate: torch.Tensor | None = None, window: int = 0,
                    block_tables: torch.Tensor | None = None, ring_slots: torch.Tensor | None = None,
                    min_split_keys: int = MIN_SPLIT_KEYS, *, out: torch.Tensor | None = None,
                    rows: tuple | None = None) -> torch.Tensor:
    """attention() of a decode or verify step in the row-invariant mode (and with --exact-drafts): each row (new token
    j of sequence b) runs as a sequence of one token of its own in one launch (the table row or ring slot of b, the
    keys before position context_lens[b] + j), with the key splits and block shape of a plain step of one sequence.
    The kernel takes a sequence's ranges from those and its own key count, so every row gets the bits of its plain
    step at the default settings, in a step of any rows and sequences. rows: token_rows of the step (made here when
    None)."""
    t = q.shape[0]
    seq, lens, starts, ring = (rows if rows is not None else
                               token_rows(query_start_t, context_lens_t, t, ring_slots))
    if ring_slots is not None and ring is None:
        ring = ring_slots[seq.long()].contiguous()
    hkv = k_cache.shape[-2]
    plain_rows = q.shape[1] // hkv
    heads = 1 if window and plain_rows >= 12 else heads_per_block_for(1, hkv, plain_rows)
    splits = attention_splits(1, hkv, q.device, heads)
    return attention(q, k_cache, v_cache, k_scale, v_scale, starts, lens, 1, scale, rel, proj_t, sink, gate, window,
                     block_tables=block_tables, table_rows=seq if block_tables is not None else None,
                     ring_slots=ring if ring_slots is not None else None,
                     splits=splits, min_split_keys=min_split_keys, heads_per_block=heads, canon=0, out=out)


def token_rows(query_start_t: torch.Tensor, context_lens_t: torch.Tensor, t: int,
               ring_slots: torch.Tensor | None = None) -> tuple:
    """(sequence of each row, keys before each row, query starts of one row per sequence, ring slot of each row or
    None), int32 on the GPU, of a step of t rows: the layout of token_attention, built on the GPU (CUDA graphs)."""
    dev = context_lens_t.device
    r = torch.arange(t, dtype=torch.int32, device=dev)
    seq = torch.searchsorted(query_start_t[1:].contiguous(), r, right=True).to(torch.int32)
    lens = (context_lens_t[seq.long()] + r - query_start_t[seq.long()]).to(torch.int32)
    ring = ring_slots[seq.long()].contiguous() if ring_slots is not None else None
    return seq, lens, torch.arange(t + 1, dtype=torch.int32, device=dev), ring


def step_token_rows(step, t: int, ring: bool = False) -> tuple | None:
    """token_rows of a decode or verify step of t rows (ring: with the ring slots of the step's state slots), made
    once per step for all its layers (again inside a CUDA graph capture, so that the graph holds them); None when the
    step takes no token form (kernels.invariant_attention off, the row-invariant mode without kernels.PROMPT_DEFAULT,
    or one sequence of one token)."""
    if (not kernels.invariant_attention(step.num_seqs) or (kernels.ROW_INVARIANT and not kernels.PROMPT_DEFAULT)
            or (step.num_seqs <= 1 and step.max_query_len <= 1)):
        return None
    capturing = step.context_lens_t.is_cuda and torch.cuda.is_current_stream_capturing()
    key = (t, capturing, ring)
    memo = getattr(step, "_ink_token_rows", None)
    if memo is None:
        memo = step._ink_token_rows = {}
    if key not in memo:
        memo[key] = token_rows(step.query_start_t, step.context_lens_t, t, step.state_slots_t if ring else None)
    return memo[key]


def prefill_groups(query_start: list[int], context_lens: list[int], group_tokens: int, device,
                   state_slots: list[int] | None = None) -> dict[str, torch.Tensor]:
    """The groups of at most group_tokens new tokens of each sequence, for attention() on a prefill step: each group
    runs as a sequence of its own. Device tensors: query_start (rows, with the end), context_lens (keys before the
    group's first token), table_rows (the group's sequence), ring_slots (its state slot, with state_slots), and
    chunk_start and chunk_row (the sequence's first new position and row, for the chunk caches)."""
    starts, ctx, seq, slots, cstart, crow = [0], [], [], [], [], []
    for b in range(len(query_start) - 1):
        q0, q1 = query_start[b], query_start[b + 1]
        for r in range(q0, q1, group_tokens):
            ctx.append(context_lens[b] + r - q0)
            starts.append(min(r + group_tokens, q1))
            seq.append(b)
            slots.append(state_slots[b] if state_slots is not None else 0)
            cstart.append(context_lens[b])
            crow.append(q0)
    data = torch.tensor(starts + ctx + seq + slots + cstart + crow, dtype=torch.int32).to(device)
    n = len(ctx)
    parts = torch.split(data, [n + 1, n, n, n, n, n])
    return dict(zip(("query_start", "context_lens", "table_rows", "ring_slots", "chunk_start", "chunk_row"), parts))


def ring_store(ring_k: torch.Tensor, ring_v: torch.Tensor, ring_ks: torch.Tensor | None,
               ring_vs: torch.Tensor | None, chunk_k: torch.Tensor, chunk_v: torch.Tensor,
               chunk_ks: torch.Tensor | None, chunk_vs: torch.Tensor | None, query_start: list[int],
               context_lens: list[int], state_slots: list[int]) -> None:
    """After a prefill step of a windowed layer: copy the last rows (at most the ring's rows) of each sequence's
    chunk caches [T, Hkv, 128] to its ring [slots + 1, ring, Hkv, 128] at row position % ring (and the scales of
    INT8 caches)."""
    ring = ring_k.shape[1]
    src, dst = [], []
    for b in range(len(context_lens)):
        q0, q1 = query_start[b], query_start[b + 1]
        first = max(q0, q1 - ring)
        for r in range(first, q1):
            src.append(r)
            dst.append(state_slots[b] * ring + (context_lens[b] + r - q0) % ring)
    if not src:
        return
    s = torch.tensor(src, device=chunk_k.device)
    d = torch.tensor(dst, device=chunk_k.device)
    hkv = ring_k.shape[-2]
    ring_k.view(-1, hkv, HEAD_DIM)[d] = chunk_k.view(-1, hkv, HEAD_DIM)[s]
    ring_v.view(-1, hkv, HEAD_DIM)[d] = chunk_v.view(-1, hkv, HEAD_DIM)[s]
    if ring_ks is not None:
        ring_ks.view(-1, hkv)[d] = chunk_ks.view(-1, hkv)[s]
        ring_vs.view(-1, hkv)[d] = chunk_vs.view(-1, hkv)[s]


def short_conv(x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor, query_start_t: torch.Tensor,
               context_lens_t: torch.Tensor, state_slots_t: torch.Tensor, max_query_len: int,
               add: torch.Tensor | None = None, out: torch.Tensor | None = None,
               out_dtype: torch.dtype = torch.float16, commit: bool = True) -> torch.Tensor:
    """(sum_j weight[c, j] x[t - j] + x[t]) / sqrt(5), plus add if given, [T, C] in out_dtype (FP16 or FP32; out may be
    given, also aliasing add), for x FP16 [T, C] (any row stride): the convolutions after the attention and after the
    MoE. commit as in attn_prep."""
    t, c = x.shape
    divisor = math.sqrt(TAPS + 1)
    if not x.is_cuda:
        qs, cl, ss = query_start_t.tolist(), context_lens_t.tolist(), state_slots_t.tolist()
        y = reference.short_conv(x, weight, state, qs, cl, ss, None, commit)
        if add is not None:
            y = y + add.float()
        y = y.to(out_dtype)
        if out is not None:
            out.copy_(y)
            return out
        return y
    if x.stride(1) != 1 or x.dtype != torch.float16:
        raise ValueError("x must be FP16 rows with unit column stride")
    if out is None:
        out = torch.empty(t, c, dtype=out_dtype, device=x.device)
    if add is not None and add.dtype != out.dtype:
        raise ValueError("add must have the dtype of the output")
    num_seqs = context_lens_t.numel()
    per_sequence = max_query_len <= PER_SEQUENCE_ROWS
    code = lib().seventy_inkling_short_conv(
        out.data_ptr(), out.stride(0), int(out.dtype == torch.float32), _ptr(add), _ld(add), x.data_ptr(),
        x.stride(0), weight.data_ptr(), state.data_ptr(), query_start_t.data_ptr(), context_lens_t.data_ptr(),
        state_slots_t.data_ptr(), num_seqs, t, c, int(per_sequence), int(commit), divisor, _stream(x),
    )
    check("inkling_short_conv", code)
    if commit and not per_sequence:
        conv_commit(conv_entries([(state, x)]), query_start_t, context_lens_t, state_slots_t)
    return out


def conv_entries(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, int]:
    """The entries of conv_commit: int64 [n, 4] on the device, (state FP16 [slots + 1, C, 3], input rows x FP16
    [T, C] with any row stride) per pair, and the most channels of a pair. Build them once per graph: the tensors
    must stay at their addresses."""
    rows = [[s.data_ptr(), x.data_ptr(), x.stride(0), s.shape[1]] for s, x in pairs]
    return torch.tensor(rows, dtype=torch.int64).to(pairs[0][0].device), max(s.shape[1] for s, _ in pairs)


def conv_commit(entries: tuple[torch.Tensor, int], query_start_t: torch.Tensor, context_lens_t: torch.Tensor,
                state_slots_t: torch.Tensor, commit_lens: torch.Tensor | None = None) -> None:
    """Each entry's state (conv_entries) after the first commit_lens[b] rows (int32) of each sequence, all rows when
    None: the commit of the short convolution states after a speculative verify step (StateSpec commit "window"),
    one launch for all."""
    table, channels = entries
    code = lib().seventy_inkling_conv_commit(
        table.data_ptr(), table.shape[0], channels, query_start_t.data_ptr(), context_lens_t.data_ptr(),
        state_slots_t.data_ptr(), _ptr(commit_lens), context_lens_t.numel(), _stream(table),
    )
    check("inkling_conv_commit", code)
