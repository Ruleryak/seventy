"""DSA: the sparse attention layers (`*`) of Mistral 5 Nano, as PyTorch definitions and as kernel calls.

The math follows Mistral's vLLM fork (Apache-2.0: vllm/models/mistral/mistral_large5/nvidia/indexer.py, sparse_mqa.py
and sparse_mqa_fp8_cache.py; the DeepGEMM torch reference of fp8_paged_mqa_logits in
vllm/v1/attention/ops/rocm_aiter_mla_sparse.py) and llama.cpp (MIT: src/models/nemochonk.cpp).

For the layer input x [T, 3072], the model computes the projections; this module takes them from there:

- Indexer queries q_raw [T, 4, 128] = wq_b(LayerNorm(x; q_input_norm)), key k_raw [T, 128] = wk(x), head weights
  w_raw [T, 4] = weights_proj(x). The reference rounds each to BF16 (its GEMMs write BF16).
- Indexer key k = BF16(LayerNorm(k_raw; k_norm, eps 1e-6)). FP8 E4M3 with power-of-two scales rounded up
  (UE8M0): sq = pow2ceil(amax / 448) per token and head for the queries, sk per token for the keys.
- Score of key s for query t: sk[s] * sum_h w[t, h] * sq[t, h] / sqrt(512) * relu(q8[t, h] . k8[s]), s <= pos(t).
- Selection: the TOP (2048) best keys; every visible key while pos(t) + 1 <= TOP (dense causal attention). Ties
  take the lower position. The positions are given in ascending order, -1 after them.
- Attention: 16 query heads, one KV head of 256, softmax scale 1/16 over the selected keys, no sink, no gate.

Kernels (csrc/dsa.cu): index_prep, kv_prep, select (decode, verify and prefill), attention (seventy_qsa_attention
with seventy_dsa_combine). Prefill kernels (csrc/dsa_prefill.cu): the sampled-threshold select and the narrow
attention, both with the same results as the general ones. The indexer key cache is E4M3 bytes uint8 [slots, 128] (any shape with 128 values per
slot) and one FP32 scale per slot; the KV cache is seventy's paged cache [blocks, block_size, 1, 256] (INT8 with FP32
scales [blocks, block_size, 1], or FP16).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from . import kernels
from ._lib import check, lib

TOP = 2048
INDEX_HEADS = 4
INDEX_DIM = 128
HEAD_DIM = 256
E4M3_MAX = 448.0
WEIGHT_SCALE = (INDEX_DIM * INDEX_HEADS) ** -0.5
SOFTMAX_SCALE = HEAD_DIM**-0.5
SELECT_CAP = 65536
"""Candidates per row that select keeps from the histogram bin of the TOP-th score; with more, the row's last kernel
reads all its scores again (exact, slower)."""
SPLIT_POSITIONS = 64
"""Entries of a row's selection per attention block in steps of up to STEP_ROWS rows, whatever the number of rows,
so that a row's attention sums are the same in decode and in a speculative verify."""
STEP_ROWS = 64
SCORE_BLOCKS_PER_SM = int(os.environ.get("SEVENTY_DSA_SCORE_BLOCKS", "0"))
"""Score blocks per SM of select (0: as many as fit; A/B variable SEVENTY_DSA_SCORE_BLOCKS)."""
PREFILL_SCORE_BYTES = 1 << 29
"""The largest work buffers of one select call in prefill; longer prefills select in parts of fewer rows."""
PREFILL_CAP = 65536
MAX_GROUPS = 512
"""The most (sequence, group of 8 rows) pairs of one seventy_dsa_select call (kMaxGroups in csrc/dsa.cu): a prefill
call of several sequences takes at most 8 * MAX_GROUPS / sequences rows per part."""
"""Candidates per row in prefill (with more, the row's last kernel reads all its scores again)."""
SAMPLED = os.environ.get("SEVENTY_DSA_SAMPLED", "1") != "0"
"""Prefill selections (select without a workspace) whose longest row sees more than SAMPLED_MIN keys take the
sampled-threshold selector (seventy_dsa_select_sampled): the same positions without the scores of all keys
(A/B variable SEVENTY_DSA_SAMPLED; 0: the full-score selector)."""
SAMPLED_MIN = int(os.environ.get("SEVENTY_DSA_SAMPLED_MIN", "4096"))
SAMPLED_CAP = 8192
"""Candidates per row of the sampled-threshold selector; a row with more (or fewer than top) is selected again
with the full-score selector."""
SAMPLED_BYTES = 1 << 28
"""The largest work buffers of one sampled-threshold select call; longer prefills select in parts of fewer rows."""
NARROW = os.environ.get("SEVENTY_DSA_NARROW", "1") != "0"
"""Prefill attention steps with one split per row and up to 8 query heads per GPU run seventy_dsa_attention_narrow
(the same output as seventy_dsa_attention; A/B variable SEVENTY_DSA_NARROW, 0: seventy_dsa_attention)."""
SAMPLED_STATS = {"rows": 0, "again": 0}
"""Rows that the sampled-threshold selector took, and rows of those that the full-score selector selected again."""


def _stream(t: torch.Tensor) -> int:
    return torch.cuda.current_stream(t.device).cuda_stream


def _sm_count(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    """x rounded to BF16 (nearest even), as FP32."""
    return x.float().to(torch.bfloat16).float()


def pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """The UE8M0 scale of the reference: max(amax, 1e-10) / 448 rounded up to a power of 2 (FP32)."""
    s = amax.float().clamp(min=1e-10) / E4M3_MAX
    bits = (s.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    return bits.view(torch.float32)


def e4m3(x: torch.Tensor) -> torch.Tensor:
    """x rounded to FP8 E4M3 (nearest even, saturated at 448), as FP32."""
    return x.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


def index_query_reference(q_raw: torch.Tensor, w_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The FP8 indexer queries of T tokens: (q8 FP32 [T, 4, 128] holding E4M3 values, w FP32 [T, 4] = the head
    weights times the query scales and WEIGHT_SCALE)."""
    t = q_raw.shape[0]
    q = bf16_round(q_raw).reshape(t, INDEX_HEADS, INDEX_DIM)
    sq = pow2_scale(q.abs().amax(-1))
    q8 = e4m3(q * (1.0 / sq)[..., None])
    return q8, bf16_round(w_raw).reshape(t, INDEX_HEADS) * sq * WEIGHT_SCALE


def index_key_reference(k_raw: torch.Tensor, k_norm_weight: torch.Tensor, k_norm_bias: torch.Tensor,
                        eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """The FP8 indexer keys of T tokens: (k8 FP32 [T, 128] holding E4M3 values, k_scale FP32 [T])."""
    k = F.layer_norm(bf16_round(k_raw), (INDEX_DIM,), k_norm_weight.float(), k_norm_bias.float(), eps)
    k = bf16_round(k)
    sk = pow2_scale(k.abs().amax(-1))
    return e4m3(k * (1.0 / sk)[:, None]), sk


def index_prep_reference(q_raw: torch.Tensor, k_raw: torch.Tensor, w_raw: torch.Tensor, k_norm_weight: torch.Tensor,
                         k_norm_bias: torch.Tensor, eps: float = 1e-6):
    """index_query_reference and index_key_reference of the same tokens: (q8, w, k8, k_scale)."""
    q8, w = index_query_reference(q_raw, w_raw)
    k8, sk = index_key_reference(k_raw, k_norm_weight, k_norm_bias, eps)
    return q8, w, k8, sk


def index_scores_reference(q8: torch.Tensor, w: torch.Tensor, k8: torch.Tensor, k_scale: torch.Tensor) -> torch.Tensor:
    """Scores FP64 [Tq, Tk] of the queries (q8 [Tq, 4, 128], w [Tq, 4]) for the keys (k8 [Tk, 128], k_scale [Tk])."""
    dots = torch.einsum("qhd,kd->qhk", q8.double(), k8.double())
    return (torch.relu(dots) * w.double()[..., None]).sum(1) * k_scale.double()[None]


def select_reference(scores: torch.Tensor, visible: torch.Tensor, top: int = TOP) -> torch.Tensor:
    """Positions int32 [rows, top] (ascending, -1 after them): row r takes every position below visible[r] while
    visible[r] <= top, else the top best scores among them (ties: the lower position)."""
    rows = scores.shape[0]
    out = torch.full((rows, top), -1, dtype=torch.int32)
    for r in range(rows):
        n = int(visible[r])
        if n <= top:
            out[r, :n] = torch.arange(n, dtype=torch.int32)
            continue
        order = torch.sort(scores[r, :n].cpu(), descending=True, stable=True).indices[:top]
        out[r] = torch.sort(order).values.to(torch.int32)
    return out


def kv_int8_reference(x: torch.Tensor) -> torch.Tensor:
    """x [..., 256] through seventy's INT8 KV cache (one scale per token: amax / 127, nearest), as FP32."""
    x = x.float()
    scale = x.abs().amax(-1, keepdim=True) / 127.0
    q = torch.where(scale > 0, torch.round(x / scale.clamp(min=1e-30)).clamp(-127, 127), torch.zeros_like(x))
    return q * scale


def kv_fp8_reference(x: torch.Tensor) -> torch.Tensor:
    """x [..., 256] through the reference's FP8 KV cache (E4M3, one power-of-two scale per 128 values), as FP32."""
    g = x.float().unflatten(-1, (-1, 128))
    scale = pow2_scale(g.abs().amax(-1, keepdim=True))
    return (e4m3(g * (1.0 / scale)) * scale).flatten(-2)


def sparse_attention_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sel: torch.Tensor,
                               scale: float = SOFTMAX_SCALE) -> torch.Tensor:
    """Output FP32 [rows, hq * 256] of the queries q [rows, hq, 256] over the selected positions sel [rows, width]
    (-1: none) of one sequence's keys and values k, v [n, 256]."""
    rows, hq, d = q.shape
    out = torch.zeros(rows, hq, d, dtype=torch.float32, device=q.device)
    for r in range(rows):
        idx = sel[r][sel[r] >= 0].long().to(k.device)
        s = torch.einsum("hd,nd->hn", q[r].float(), k[idx].float()) * scale
        out[r] = torch.softmax(s, -1) @ v[idx].float()
    return out.reshape(rows, hq * d)


def layer_reference(q_raw, w_raw, k_raw, k_norm_weight, k_norm_bias, q, k, v, first: int = 0, kv: str = "fp32",
                    eps: float = 1e-6, top: int = TOP):
    """(attention output FP32 [T, hq * 256], selection) of the tokens first .. first + T - 1 of one sequence: the
    rows of q_raw [T, 512], w_raw [T, 4] and q [T, hq, 256]; k_raw [n, 128], k and v [n, 256] hold the first n
    positions (n >= first + T). kv: the KV cache format, "fp32", "int8" (seventy) or "fp8" (the reference)."""
    q8, w = index_query_reference(q_raw, w_raw)
    k8, sk = index_key_reference(k_raw, k_norm_weight, k_norm_bias, eps)
    scores = index_scores_reference(q8, w, k8, sk)
    visible = torch.arange(q_raw.shape[0]) + first + 1
    sel = select_reference(scores, visible, top)
    conv = {"fp32": lambda x: x.float(), "int8": kv_int8_reference, "fp8": kv_fp8_reference}[kv]
    return sparse_attention_reference(q, conv(k), conv(v), sel), sel


def _block_size(idx_k: torch.Tensor, block_size: int | None) -> int:
    if block_size is not None:
        return block_size
    if idx_k.dim() != 3 or idx_k.shape[-1] != INDEX_DIM:
        raise ValueError("give block_size, or idx_k as [blocks, block_size, 128]")
    return idx_k.shape[1]


def index_keys(idx_k: torch.Tensor, idx_s: torch.Tensor, slots: torch.Tensor,
               block_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The keys (k8 FP32 [n, 128], E4M3 values) and scales (FP32 [n]) at slots (int [n]) of an indexer cache:
    idx_k uint8 [blocks, block_size, 128] (or flat with block_size given), where piece c (16 bytes) of token j of a
    block is at byte 16 * (block_size * c + j) of the block; idx_s FP32, one per slot."""
    bs = _block_size(idx_k, block_size)
    slots = slots.long().to(idx_k.device)
    blocks = idx_k.reshape(-1, INDEX_DIM // 16, bs, 16)
    k8 = blocks[slots // bs, :, slots % bs].reshape(-1, INDEX_DIM)
    return k8.view(torch.float8_e4m3fn).float(), idx_s.reshape(-1)[slots].float()


def store_index_keys(idx_k: torch.Tensor, idx_s: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor,
                     slots: torch.Tensor, block_size: int | None = None) -> None:
    """Write E4M3 key bytes (codes uint8 [n, 128]) and their scales (FP32 [n]) at slots into an indexer cache in the
    layout of index_keys (the PyTorch counterpart of the key part of index_prep)."""
    bs = _block_size(idx_k, block_size)
    slots = slots.long().to(idx_k.device)
    blocks = idx_k.view(-1, INDEX_DIM // 16, bs, 16)
    blocks[slots // bs, :, slots % bs] = codes.view(torch.uint8).reshape(-1, INDEX_DIM // 16, 16).to(idx_k.device)
    idx_s.view(-1)[slots] = scales.float().reshape(-1).to(idx_s.device)


def index_prep(q_raw: torch.Tensor, k_raw: torch.Tensor, w_raw: torch.Tensor, k_norm_weight: torch.Tensor,
               k_norm_bias: torch.Tensor, slots: torch.Tensor, idx_k: torch.Tensor, idx_s: torch.Tensor,
               eps: float = 1e-6, block_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Kernel of index_prep_reference: returns (q8 FP16 [T, 4, 128], w FP32 [T, 4]) and writes the E4M3 keys and
    their scales into idx_k (uint8 [blocks, block_size, 128], in the layout of index_keys; block_size from its
    shape unless given) and idx_s (FP32, one per slot) at slots (int32 [T], negative: no write). q_raw [T, 512],
    k_raw [T, 128], w_raw [T, 4]: FP32 or FP16 (one dtype), rows contiguous, any row stride (column views of one
    projection output work)."""
    t = q_raw.shape[0]
    dtype = q_raw.dtype
    if dtype not in (torch.float32, torch.float16) or k_raw.dtype != dtype or w_raw.dtype != dtype:
        raise ValueError("q_raw, k_raw and w_raw must all be FP32 or all FP16")
    for name, x in (("q_raw", q_raw), ("k_raw", k_raw), ("w_raw", w_raw)):
        if x.dim() != 2 or x.stride(1) != 1:
            raise ValueError(f"{name} must be 2-D with contiguous rows")
    if idx_k.dtype != torch.uint8 or idx_s.dtype != torch.float32 or slots.dtype != torch.int32:
        raise ValueError("idx_k must be uint8, idx_s FP32 and slots int32")
    q8 = torch.empty(t, INDEX_HEADS, INDEX_DIM, dtype=torch.float16, device=q_raw.device)
    w = torch.empty(t, INDEX_HEADS, dtype=torch.float32, device=q_raw.device)
    check("dsa_index_prep", lib().seventy_dsa_index_prep(
        q8.data_ptr(), w.data_ptr(), idx_k.data_ptr(), idx_s.data_ptr(), q_raw.data_ptr(), q_raw.stride(0),
        k_raw.data_ptr(), k_raw.stride(0), w_raw.data_ptr(), w_raw.stride(0), int(dtype == torch.float16),
        k_norm_weight.float().contiguous().data_ptr(), k_norm_bias.float().contiguous().data_ptr(),
        slots.contiguous().data_ptr(), _block_size(idx_k, block_size), t, eps, WEIGHT_SCALE, _stream(q_raw)))
    return q8, w


def kv_prep(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slots: torch.Tensor, k_cache: torch.Tensor,
            v_cache: torch.Tensor, k_scale: torch.Tensor | None = None,
            v_scale: torch.Tensor | None = None) -> torch.Tensor:
    """The attention queries FP16 [T, hq, 256] (a contiguous copy of q [T, hq * 256]), and k and v FP16 [T, 256]
    into the paged cache at slots (int32 [T], negative: no write): INT8 with one FP32 scale per token (k_scale,
    v_scale) for an int8 cache, else FP16. q, k and v may be column views of one projection output (one row
    stride)."""
    t = q.shape[0]
    hq = q.shape[1] // HEAD_DIM
    ld = q.stride(0)
    for name, x in (("q", q), ("k", k), ("v", v)):
        if x.dtype != torch.float16 or x.stride(1) != 1 or x.stride(0) != ld:
            raise ValueError(f"{name} must be FP16 with contiguous rows and the row stride of q")
    int8 = k_cache.dtype == torch.int8
    out = torch.empty(t, hq, HEAD_DIM, dtype=torch.float16, device=q.device)
    check("dsa_kv_prep", lib().seventy_dsa_kv_prep(
        out.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), k_scale.data_ptr() if int8 else None,
        v_scale.data_ptr() if int8 else None, int(int8), q.data_ptr(), k.data_ptr(), v.data_ptr(), ld,
        slots.contiguous().data_ptr(), t, hq, _stream(q)))
    return out


class SelectWorkspace:
    """The buffers of select for up to `rows` rows that see up to `ld` keys: scores FP32 [rows, ld], the score
    histograms int32 [rows, 2048] and counters int32 [rows, 4] (zero between calls), cap candidates per row int32
    [rows, cap, 2], and two bitmaps of positions int32 [2 * rows, ld / 32] (the second one zero between calls). Make
    it once, outside CUDA graph capture, and pass it to every select call of the graphs (the layers run one after
    another, so they can share it). About 4.1 bytes per row and key plus 520 KiB per row."""

    def __init__(self, rows: int, ld: int, device, cap: int = SELECT_CAP):
        self.rows, self.ld, self.cap = rows, -(-max(ld, TOP) // 32) * 32, cap
        self.scores = torch.empty(rows, self.ld, dtype=torch.float32, device=device)
        self.cap = min(cap, self.ld)
        self.hist = torch.zeros(rows, 2048, dtype=torch.int32, device=device)
        self.counts = torch.zeros(rows, 4, dtype=torch.int32, device=device)
        self.cand = torch.empty(rows, cap, 2, dtype=torch.int32, device=device)
        self.bits = torch.zeros(2 * rows, self.ld // 32, dtype=torch.int32, device=device)

    def nbytes(self) -> int:
        """The GPU bytes of the buffers."""
        return sum(x.numel() * 4 for x in (self.scores, self.hist, self.counts, self.cand, self.bits))


def select(q8: torch.Tensor, w: torch.Tensor, idx_k: torch.Tensor, idx_s: torch.Tensor, block_tables: torch.Tensor,
           query_start_t: torch.Tensor, context_lens_t: torch.Tensor, block_size: int, max_rows_per_seq: int,
           workspace: SelectWorkspace | None = None, row0: int = 0, top: int = TOP) -> torch.Tensor:
    """Positions int32 [rows, top] (ascending, -1 after them) that the rows row0 .. row0 + rows - 1 of the step
    attend to (the rows of q8 FP16 [rows, 4, 128] and w FP32 [rows, 4] from index_prep), as select_reference with
    the scores of index_scores_reference. Row t of sequence b sees context_lens[b] + (t - query_start[b]) + 1 keys.
    max_rows_per_seq: the most rows of one sequence (1 in decode, the draft block in verify). With a workspace
    (needed in CUDA graphs): no host synchronization, the workspace must hold the rows and the longest visible
    length. Without one (prefill): the buffers are made here (at most PREFILL_SCORE_BYTES, the rows in parts), and a
    call whose rows all see at most top keys needs no kernels."""
    rows = q8.shape[0]
    sel = torch.empty(rows, top, dtype=torch.int32, device=q8.device)
    if rows == 0:
        return sel
    if workspace is not None:
        _select(sel, q8, w, idx_k, idx_s, block_tables, query_start_t, context_lens_t, block_size,
                max_rows_per_seq, workspace, row0, top)
        return sel
    qs = query_start_t.tolist()
    ctx = context_lens_t.tolist()
    longest = max(ctx[b] + min(qs[b + 1], row0 + rows) - qs[b] for b in range(len(ctx)) if qs[b + 1] > qs[b])
    if longest <= top:
        visible = torch.tensor([ctx[b] + t - qs[b] + 1 for b in range(len(ctx))
                                for t in range(max(qs[b], row0), min(qs[b + 1], row0 + rows))], device=q8.device)
        idx = torch.arange(top, dtype=torch.int32, device=q8.device)
        sel.copy_(torch.where(idx[None, :] < visible[:, None], idx[None, :], -1))
        return sel
    if SAMPLED and longest > SAMPLED_MIN:
        _select_sampled(sel, q8, w, idx_k, idx_s, block_tables, query_start_t, context_lens_t, block_size,
                        max_rows_per_seq, longest, row0, top)
        return sel
    cap = min(PREFILL_CAP, -(-longest // 32) * 32)
    row_bytes = 4 * longest + 8 * cap + 4 * 2048 + longest // 4 + 64
    per = max(8, min(rows, 4096, PREFILL_SCORE_BYTES // row_bytes // 8 * 8,
                     8 * max(1, MAX_GROUPS // context_lens_t.numel())))
    ws = SelectWorkspace(min(per, rows), longest, q8.device, cap=cap)
    for r0 in range(0, rows, per):
        r1 = min(rows, r0 + per)
        _select(sel[r0:r1], q8[r0:r1], w[r0:r1], idx_k, idx_s, block_tables, query_start_t, context_lens_t,
                block_size, min(max_rows_per_seq, r1 - r0), ws, row0 + r0, top)
    return sel


def _select(sel, q8, w, idx_k, idx_s, block_tables, query_start_t, context_lens_t, block_size, max_rows_per_seq,
            ws: SelectWorkspace, row0: int, top: int) -> None:
    rows = q8.shape[0]
    if rows > ws.rows:
        raise ValueError(f"the workspace holds {ws.rows} rows, not {rows}")
    if q8.dtype != torch.float16 or not q8.is_contiguous() or w.dtype != torch.float32 or not w.is_contiguous():
        raise ValueError("q8 must be contiguous FP16 and w contiguous FP32")
    num_seqs = context_lens_t.numel()
    sms = _sm_count(q8.device)
    collect_blocks = max(1, min(-(-2 * sms // rows), -(-ws.ld // 1024)))
    bt = block_tables.contiguous()
    check("dsa_select", lib().seventy_dsa_select(
        sel.data_ptr(), sel.shape[1], ws.scores.data_ptr(), ws.ld, ws.hist.data_ptr(), ws.counts.data_ptr(),
        ws.cand.data_ptr(), ws.cap, ws.bits.data_ptr(), ws.bits[ws.rows :].data_ptr(), ws.bits.shape[1], q8.data_ptr(),
        w.data_ptr(), idx_k.data_ptr(), idx_s.data_ptr(), bt.data_ptr(), bt.shape[1], query_start_t.data_ptr(),
        context_lens_t.data_ptr(), num_seqs, max_rows_per_seq, row0, rows, top, block_size, SCORE_BLOCKS_PER_SM,
        collect_blocks, _stream(q8)))


def _select_sampled(sel, q8, w, idx_k, idx_s, block_tables, query_start_t, context_lens_t, block_size,
                    max_rows_per_seq, longest, row0, top) -> None:
    """select for prefill rows with seventy_dsa_select_sampled, in parts of rows that fit SAMPLED_BYTES; the rows
    that it flags (too few or too many candidates) go again through the full-score selector, one at a time."""
    rows = q8.shape[0]
    if q8.dtype != torch.float16 or not q8.is_contiguous() or w.dtype != torch.float32 or not w.is_contiguous():
        raise ValueError("q8 must be contiguous FP16 and w contiguous FP32")
    dev = q8.device
    cap = max(top, SAMPLED_CAP)
    sample_ld = -(-(longest // 16 + 2) // 4) * 4
    per = max(1, min(rows, SAMPLED_BYTES // (4 * sample_ld + 8 * cap + 12)))
    parts = list(range(0, rows, per))
    keys = torch.empty(per, sample_ld, dtype=torch.int32, device=dev)
    thr = torch.empty(per, dtype=torch.int32, device=dev)
    counts = torch.empty(per, dtype=torch.int32, device=dev)
    cand = torch.empty(per, cap, 2, dtype=torch.int32, device=dev)
    failed = torch.empty(len(parts), per + 1, dtype=torch.int32, device=dev)
    bt = block_tables.contiguous()
    num_seqs = context_lens_t.numel()
    for i, r0 in enumerate(parts):
        r1 = min(rows, r0 + per)
        check("dsa_select_sampled", lib().seventy_dsa_select_sampled(
            sel[r0:r1].data_ptr(), sel.shape[1], keys.data_ptr(), sample_ld, thr.data_ptr(), counts.data_ptr(),
            cand.data_ptr(), cap, failed[i].data_ptr(), q8[r0:r1].data_ptr(), w[r0:r1].data_ptr(), idx_k.data_ptr(),
            idx_s.data_ptr(), bt.data_ptr(), bt.shape[1], query_start_t.data_ptr(), context_lens_t.data_ptr(),
            num_seqs, min(max_rows_per_seq, r1 - r0), longest, row0 + r0, r1 - r0, top, block_size, _stream(q8)))
    sizes = torch.tensor([min(rows, r0 + per) - r0 for r0 in parts], device=dev)
    again = int(failed.gather(1, sizes[:, None]).sum())
    SAMPLED_STATS["rows"] += rows
    if again == 0:
        return
    SAMPLED_STATS["again"] += again
    ws = SelectWorkspace(1, longest, dev, cap=min(PREFILL_CAP, -(-longest // 32) * 32))
    for i, r0 in enumerate(parts):
        flagged = failed[i, : int(sizes[i])].nonzero().flatten().tolist()
        for r in flagged:
            t = r0 + r
            _select(sel[t : t + 1], q8[t : t + 1], w[t : t + 1], idx_k, idx_s, block_tables, query_start_t,
                    context_lens_t, block_size, 1, ws, row0 + t, top)


def attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, k_scale: torch.Tensor | None,
              v_scale: torch.Tensor | None, sel: torch.Tensor, block_tables: torch.Tensor,
              query_start_t: torch.Tensor, scale: float = SOFTMAX_SCALE, row0: int = 0) -> torch.Tensor:
    """Output FP16 [rows, hq * 256] of the queries q FP16 [rows, hq, 256] (kv_prep) of the step's rows row0 ..
    over their selected positions sel (select). INT8 cache with up to 16 query heads: seventy_dsa_attention; in steps
    of up to STEP_ROWS rows each row splits into parts of SPLIT_POSITIONS entries (the same sums in decode and in a
    speculative verify), in larger ones into parts that give about 3 blocks per SM; with one part per row and up to 8
    heads, seventy_dsa_attention_narrow (the same output, NARROW). FP16 cache:
    seventy_qsa_attention, then seventy_dsa_combine."""
    rows, hq, d = q.shape
    if q.dtype != torch.float16 or not q.is_contiguous() or d != HEAD_DIM:
        raise ValueError("q must be contiguous FP16 [rows, hq, 256]")
    hkv = k_cache.shape[2]
    width = sel.shape[1]
    sel = sel.contiguous()
    bt = block_tables.contiguous()
    out = torch.empty(rows, hq * d, dtype=torch.float16, device=q.device)
    if rows == 0:
        return out
    tiles = -(-width // 64)
    if k_cache.dtype == torch.int8 and hkv == 1 and hq <= 16:
        if rows <= STEP_ROWS:
            per, splits = SPLIT_POSITIONS // 64, -(-width // SPLIT_POSITIONS)
        else:
            splits = max(1, min(tiles, -(-3 * _sm_count(q.device) // rows)))
            per = -(-tiles // splits)
            splits = -(-tiles // per)
            if NARROW and splits == 1 and hq <= 8 and width <= 4096:
                check("dsa_attention_narrow", lib().seventy_dsa_attention_narrow(
                    out.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), k_scale.data_ptr(),
                    v_scale.data_ptr(), sel.data_ptr(), width, bt.data_ptr(), bt.shape[1], query_start_t.data_ptr(),
                    query_start_t.numel() - 1, row0, rows, k_cache.shape[1], hq, scale, _stream(q)))
                return out
        ws = torch.empty(rows * hq * splits * (d + 2) if splits > 1 else 1, dtype=torch.float32, device=q.device)
        check("dsa_attention", lib().seventy_dsa_attention(
            out.data_ptr(), ws.data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), k_scale.data_ptr(),
            v_scale.data_ptr(), sel.data_ptr(), width, bt.data_ptr(), bt.shape[1], query_start_t.data_ptr(),
            query_start_t.numel() - 1, row0, rows, k_cache.shape[1], hq, splits, per, scale, _stream(q)))
        kernels.run_host_work()
        return out
    splits = -(-width // SPLIT_POSITIONS)
    ws = torch.empty(rows * hq * splits * (d + 2), dtype=torch.float32, device=q.device)
    int8 = k_cache.dtype == torch.int8
    check("qsa_attention", lib().seventy_qsa_attention(
        ws.data_ptr(), ws[rows * hq * splits * d :].data_ptr(), q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        k_scale.data_ptr() if int8 else None, v_scale.data_ptr() if int8 else None, sel.data_ptr(), width,
        bt.data_ptr(), bt.shape[1], query_start_t.data_ptr(), query_start_t.numel() - 1, row0, rows,
        k_cache.shape[1], hq, hkv, splits, scale, 1, 0, _stream(q)))
    check("dsa_combine", lib().seventy_dsa_combine(out.data_ptr(), ws.data_ptr(), rows, hq, splits, _stream(q)))
    return out


def dense_causal(context_len: int, new_rows: int, top: int = TOP) -> bool:
    """Whether every row of a sequence with context_len cached tokens and new_rows new ones sees at most top keys,
    so that its sparse attention is dense causal attention."""
    return context_len + new_rows <= top


__all__ = [
    "SelectWorkspace",
    "TOP",
    "attention",
    "dense_causal",
    "index_prep",
    "index_key_reference",
    "index_keys",
    "store_index_keys",
    "index_prep_reference",
    "index_query_reference",
    "index_scores_reference",
    "kv_fp8_reference",
    "kv_int8_reference",
    "kv_prep",
    "layer_reference",
    "select",
    "select_reference",
    "sparse_attention_reference",
]
