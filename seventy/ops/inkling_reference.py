"""PyTorch reference of the attention of Inkling 2 (thinkingmachines/Inkling-2-Mini): the query and relative-state
prep with log scaling, the short convolutions with their state, the key and value prep into the paged KV cache, and
the attention with the relative position bias, the window, the attention sinks and the output gate.

The math follows transformers (Apache-2.0) models/inkling2/modeling_inkling2.py: Inkling2L2Clip,
Inkling2ScaledL2Clip, Inkling2LogScale, Inkling2RelativePositionBias, Inkling2ShortConvolution,
Inkling2DynamicShortConvolution, Inkling2KeyValueProjection, eager_attention_forward and
Inkling2GatedOutputProjection. docs/DESIGN.md (Inkling 2 models) describes the kernels.

Conventions:
- Batch layout of a model step: sequence b owns token rows [query_start[b], query_start[b + 1]), and its cache holds
  context_lens[b] tokens before them. Token t of sequence b has position context_lens[b] + t - query_start[b].
- Convolution weights are FP32 [C, K] with column j for the input j steps back (lag j). An nn.Conv1d weight
  [C, 1, K] becomes weight[:, 0].flip(-1); a dynamic static_w [K, C] becomes static_w.T.
- Convolution state: [slots, C, K - 1], the last K - 1 inputs of each sequence, oldest first. A sequence without
  context starts from zeros.
- KV caches: [blocks, block_size, Hkv, D], INT8 with FP32 scales [blocks, block_size, Hkv] (or FP16 without
  scales).
"""

from __future__ import annotations

import math

import torch

from .reference import quantize_int8

QK_CLIP = 22.627416997969522
REL_CLIP = 8.0
CLIP_EPS = 1e-6


def log_scale(positions: torch.Tensor, alpha: float, n_floor: int) -> torch.Tensor:
    """tau = 1 + alpha * ln(max((position + 1) / n_floor, 1)), FP32 [T]."""
    return 1.0 + alpha * torch.log(((positions.float() + 1.0) / n_floor).clamp(min=1.0))


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """x * min(1, threshold / (|x| + 1e-6)) over the last dimension, FP32."""
    f = x.float()
    norm = torch.linalg.vector_norm(f, dim=-1, keepdim=True)
    return f * (threshold / (norm + CLIP_EPS)).clamp(max=1.0)


def qr_prep(q_raw: torch.Tensor, r_raw: torch.Tensor, q_scale: torch.Tensor, r_scale: torch.Tensor,
            positions: torch.Tensor, log_scaling: tuple[float, int] | None, q_clip: float = QK_CLIP,
            r_clip: float = REL_CLIP) -> tuple[torch.Tensor, torch.Tensor]:
    """Queries FP16 [T, H, D] and relative states FP32 [T, H, R] from the projection outputs q_raw [T, H * D] and
    r_raw [T, H * R]: the learned per-head scale, the L2 clip and, with log_scaling = (alpha, n_floor), the factor
    tau of each token's position (global layers)."""
    h, d = q_scale.shape
    r = r_scale.shape[1]
    t = q_raw.shape[0]
    q = l2_clip(q_raw.float().view(t, h, d) * q_scale.float(), q_clip)
    rel = l2_clip(r_raw.float().view(t, h, r) * r_scale.float(), r_clip)
    if log_scaling is not None:
        tau = log_scale(positions, *log_scaling)[:, None, None]
        q = q * tau
        rel = rel * tau
    return q.to(torch.float16), rel


def short_conv(x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor, query_start: list[int],
               context_lens: list[int], state_slots: list[int], taps: torch.Tensor | None = None,
               commit: bool = True) -> torch.Tensor:
    """Causal depthwise convolution over time with the residual, FP32 [T, C]: (sum_j w_j x_{t-j} + x_t) / sqrt(K + 1)
    with the static weight [C, K]; with taps [T, heads * K] (dynamic), the weight of token t is weight[c, j] +
    taps[t, (c // (C / heads)) * K + j] and the divisor sqrt(2 K + 1). commit: write the last K - 1 inputs of each
    sequence to its state slot."""
    c, k = weight.shape
    out = torch.empty(x.shape[0], c, dtype=torch.float32, device=x.device)
    w = weight.float()
    divisor = math.sqrt(2 * k + 1) if taps is not None else math.sqrt(k + 1)
    for b in range(len(context_lens)):
        s, e = query_start[b], query_start[b + 1]
        if e == s:
            continue
        slot = state_slots[b]
        prev = state[slot].float() if context_lens[b] > 0 else x.new_zeros(c, k - 1, dtype=torch.float32)
        seq = torch.cat((prev, x[s:e].float().T), dim=1)
        windows = seq.unfold(1, k, 1).flip(-1)
        if taps is None:
            y = (windows * w[:, None, :]).sum(-1)
        else:
            heads = taps.shape[1] // k
            dyn = taps[s:e].float().view(e - s, heads, 1, k).expand(e - s, heads, c // heads, k).reshape(e - s, c, k)
            y = (windows * (w[:, None, :] + dyn.transpose(0, 1))).sum(-1)
        out[s:e] = ((y + x[s:e].float().T) / divisor).T
        if commit:
            state[slot] = seq[:, seq.shape[1] - (k - 1) :].to(state.dtype)
    return out


def conv_commit(state: torch.Tensor, x: torch.Tensor, query_start: list[int], context_lens: list[int],
                state_slots: list[int], commit_lens: list[int]) -> None:
    """The state after the first commit_lens[b] inputs of each sequence's rows of x [T, C] (the convolution inputs of
    a speculative verify step, whose convolution left the state unchanged)."""
    k1 = state.shape[-1]
    for b in range(len(context_lens)):
        s = query_start[b]
        n = commit_lens[b]
        if n <= 0:
            continue
        slot = state_slots[b]
        prev = state[slot].float() if context_lens[b] > 0 else x.new_zeros(state.shape[1], k1, dtype=torch.float32)
        seq = torch.cat((prev, x[s : s + n].float().T), dim=1)
        state[slot] = seq[:, seq.shape[1] - k1 :].to(state.dtype)


def kv_prep(k_in: torch.Tensor, v_in: torch.Tensor, k_weight: torch.Tensor, v_weight: torch.Tensor,
            k_state: torch.Tensor, v_state: torch.Tensor, query_start: list[int], context_lens: list[int],
            state_slots: list[int], slots: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
            k_scale: torch.Tensor | None = None, v_scale: torch.Tensor | None = None,
            k_taps: torch.Tensor | None = None, v_taps: torch.Tensor | None = None, commit: bool = True,
            k_clip: float = QK_CLIP, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Keys and values of the new tokens into the paged caches at slots [T]: the short convolutions of k_in and v_in
    [T, Hkv * D], then the L2 clip of each key head and the RMS norm (no weight) of each value head. Returns the
    FP32 keys and values [T, Hkv, D] before the cache rounding."""
    hkv, d = k_cache.shape[-2], k_cache.shape[-1]
    t = k_in.shape[0]
    k = short_conv(k_in, k_weight, k_state, query_start, context_lens, state_slots, k_taps, commit)
    v = short_conv(v_in, v_weight, v_state, query_start, context_lens, state_slots, v_taps, commit)
    k = l2_clip(k.view(t, hkv, d), k_clip)
    v = v.view(t, hkv, d)
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    flat = slots.long()
    if k_cache.dtype == torch.int8:
        for cache, scales, x in ((k_cache, k_scale, k), (v_cache, v_scale, v)):
            q, s = quantize_int8(x)
            cache.view(-1, hkv, d)[flat] = q
            scales.view(-1, hkv)[flat] = s
    else:
        k_cache.view(-1, hkv, d)[flat] = k.to(k_cache.dtype)
        v_cache.view(-1, hkv, d)[flat] = v.to(v_cache.dtype)
    return k, v


def attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, query_start: list[int],
              context_lens: list[int], block_tables: torch.Tensor | None, scale: float, rel: torch.Tensor | None = None,
              proj: torch.Tensor | None = None, sink: torch.Tensor | None = None, gate: torch.Tensor | None = None,
              window: int = 0, k_scale: torch.Tensor | None = None, v_scale: torch.Tensor | None = None,
              ring_slots: list[int] | None = None, ring_rows: int = 0, chunk: tuple | None = None) -> torch.Tensor:
    """Causal attention of q [T, Hq, D] over each sequence's cached keys and values (which include the new tokens),
    FP16 [T, Hq * D].

    Keys: the paged caches [blocks, block_size, Hkv, D] through block_tables, or (block_tables None) a ring of
    ring_rows rows per slot (row ring_slots[b] * ring_rows + p % ring_rows). chunk = (k, v, k_scale, v_scale, start,
    row): the positions from start[b] on are rows row[b] + p - start[b] of the chunk caches [T, Hkv, D].
    rel [T, Hq, R] and proj [R, E]: the relative bias rel[t, h] . proj[:, d] for the distance d = p_t - p_j < E.
    sink [T, Hq]: one more logit per row with a zero value. window > 0: the row of position p sees the keys at
    positions p - window + 1 .. p only. gate [T, Hq * D]: the output is fp16(o) * sigmoid(gate)."""
    hq, hkv, d = q.shape[1], k_cache.shape[-2], k_cache.shape[-1]
    out = torch.zeros(q.shape[0], hq * d, dtype=torch.float16, device=q.device)

    def gather(cache, scales, rows):
        x = cache.reshape(-1, hkv, d)[rows].float()
        if cache.dtype == torch.int8:
            x = x * scales.reshape(-1, hkv)[rows][..., None]
        return x

    for b in range(len(context_lens)):
        s, e = query_start[b], query_start[b + 1]
        n = e - s
        if n == 0:
            continue
        total = context_lens[b] + n
        first = 0 if window <= 0 else max(0, context_lens[b] - window + 1)
        pos = torch.arange(first, total, device=q.device)
        if block_tables is not None:
            block_size = k_cache.shape[1]
            rows = block_tables[b, pos // block_size].long() * block_size + pos % block_size
            k, v = gather(k_cache, k_scale, rows), gather(v_cache, v_scale, rows)
        else:
            rows = ring_slots[b] * ring_rows + pos % ring_rows
            k, v = gather(k_cache, k_scale, rows), gather(v_cache, v_scale, rows)
            if chunk is not None:
                ck, cv, cks, cvs, start, row = chunk
                new = pos >= start[b]
                crows = (row[b] + pos - start[b]).clamp(min=0)
                k = torch.where(new[:, None, None], gather(ck, cks, crows), k)
                v = torch.where(new[:, None, None], gather(cv, cvs, crows), v)
        k = k.repeat_interleave(hq // hkv, dim=1)
        v = v.repeat_interleave(hq // hkv, dim=1)
        scores = torch.einsum("thd,shd->hts", q[s:e].float(), k) * scale
        qpos = torch.arange(context_lens[b], total, device=q.device)
        dist = qpos[:, None] - pos[None, :]
        if rel is not None:
            extent = proj.shape[1]
            table = torch.einsum("thr,re->hte", rel[s:e].float(), proj.float())
            inside = (dist >= 0) & (dist < extent)
            idx = dist.clamp(0, extent - 1)[None].expand(hq, -1, -1)
            scores = scores + torch.where(inside[None], table.gather(-1, idx), torch.zeros((), device=q.device))
        masked = dist < 0
        if window > 0:
            masked = masked | (dist >= window)
        scores.masked_fill_(masked[None], float("-inf"))
        if sink is not None:
            scores = torch.cat((scores, sink[s:e].float().T[:, :, None]), dim=-1)
        probs = torch.softmax(scores, dim=-1)
        if sink is not None:
            probs = probs[..., :-1]
        o = torch.einsum("hts,shd->thd", probs, v).reshape(n, hq * d).to(torch.float16)
        if gate is not None:
            o = (o.float() * torch.sigmoid(gate[s:e].float())).to(torch.float16)
        out[s:e] = o
    return out
