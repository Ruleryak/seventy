"""Acceptance of drafted tokens (speculative decoding).

The target verifies [anchor, d1 .. dk] in one step and produces k + 1 distributions: row i is the target's
distribution for the token after position i. Greedy requests accept the longest prefix of drafts that equals the
target's argmax, then take the target's next argmax. Sampled requests with a seed take keyed sampling
(seventy.engine.noise): they accept the longest prefix of drafts that equals the target's keyed tokens, then take the
next keyed token, so their tokens do not depend on the drafts or on the step. Other sampled requests use standard
rejection sampling, which keeps the target's distribution exactly: draft d_i is accepted with probability
min(1, p_i(d_i) / q_i(d_i)); on the first rejection the next token is drawn from max(0, p_i - q_i), normalized; if all
drafts pass, from p_k. Here q_i is the drafter's distribution over its candidates at position i (zero elsewhere), and
p_i is the target's distribution after the request's penalties, temperature and filters.

Rows of a speculative graph whose filters can keep tokens outside the target's top KMAX (top_k 0, with any top_p
and min_p: plain temperature sampling, min_p sampling, top-p sampling) take the whole vocabulary (FullVocab,
full_vocab_accept): the target's probabilities come from the sum over every kept token, and the next token is drawn
by the CDF over the whole vocabulary, so the step keeps the target's distribution exactly however many tokens the
filter keeps. A top_p below 1 keeps the nucleus: the tokens whose logit is at least that of the last token of the
nucleus over the whole vocabulary (nucleus_floor), which then acts as a larger min_p.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

import torch

from .. import fallbacks
from . import chain, noise
from .noise import pick_vocab, scaled
from .sampling import (KMAX, RowState, _apply_penalties, _filter, ban_early_stops, chain_target, exp_sums, host_only,
                       part_sums)

FULL_VOCAB = os.environ.get("SEVENTY_SPEC_FULL_VOCAB", "1") != "0"
"""Whether the speculative graphs take rows of top_k 0 (FullVocab); else such rows take the host verify path
(SEVENTY_SPEC_FULL_VOCAB=0)."""
NUCLEUS_MARGIN = 2.0 ** -20
"""The relative amount by which nucleus_floor lowers the weight of the nucleus's last token, so that the min_p test
keeps that token whatever the rounding of its weight."""
FULL_CHUNK = 1024
"""Vocabulary entries per chunk of the whole-vocabulary sums (ops.vocab_chunk_sums)."""
FULL_KERNELS = os.environ.get("SEVENTY_SPEC_FULL_VOCAB_KERNELS", "1") != "0"
"""Whether CUDA steps take the kernels of csrc/vocab_sample.cu (else the PyTorch steps of full_vocab_accept)."""
FULL_KERNEL_CANDIDATES = 64
"""Most drafter candidates per draft position that the acceptance kernels take."""
FULL_KERNEL_CHUNKS = 4096
"""Most chunks of FULL_CHUNK tokens of a rank's vocabulary shard that the acceptance kernels take."""


def vocab_kernels(local: torch.Tensor, candidates: int = 0) -> bool:
    """Whether the whole-vocabulary steps on this rank's logits local take the kernels of csrc/vocab_sample.cu: CUDA
    logits in FP32 with stride 1 in the vocabulary (every model head gives them), SEVENTY_SPEC_FULL_VOCAB_KERNELS on,
    at most FULL_KERNEL_CANDIDATES candidates per draft position and FULL_KERNEL_CHUNKS chunks. On a GPU, any other
    case takes the PyTorch steps and is reported with its reason (seventy.fallbacks). Without the kernel library,
    the PyTorch steps."""
    from ..ops import kernels_available

    if not local.is_cuda or not kernels_available():
        return False
    chunks = -(-local.shape[1] // FULL_CHUNK)
    if not FULL_KERNELS:
        why = "SEVENTY_SPEC_FULL_VOCAB_KERNELS=0"
    elif local.dtype != torch.float32 or local.stride(1) != 1:
        why = f"logits in {local.dtype} with stride {local.stride(1)} (the kernels take FP32 with stride 1)"
    elif candidates > FULL_KERNEL_CANDIDATES:
        why = f"{candidates} candidates per draft position (the kernels take up to {FULL_KERNEL_CANDIDATES})"
    elif chunks > FULL_KERNEL_CHUNKS:
        why = (f"a vocabulary shard of {local.shape[1]} tokens (the kernels take up to "
               f"{FULL_KERNEL_CHUNKS * FULL_CHUNK})")
    else:
        return True
    fallbacks.report(f"whole-vocabulary sampling steps with {why} use PyTorch operations, which are slower")
    return False


def _plain(r: RowState) -> bool:
    p = r.params
    return (p.temperature == 0 and p.repetition_penalty == 1.0 and not p.presence_penalty
            and not p.frequency_penalty and not p.logit_bias and not p.thinking_budget
            and len(r.output) >= p.min_tokens and host_only(p) is None)


def _target(logits: torch.Tensor, row: RowState, eos_ids: tuple[int, ...]) -> chain.Target:
    """The target distribution of one verify row and the update of the request's sampler state (llama.cpp's chain
    for its rows, seventy.engine.chain)."""
    if chain.uses_chain(row.params):
        return chain_target(logits, row, eos_ids)
    return chain.Target(_target_probs(logits, row, eos_ids))


def _target_logits(logits: torch.Tensor, row: RowState, eos_ids: tuple[int, ...]) -> torch.Tensor:
    """A row's logits after its penalties and the min_tokens ban of its stop tokens."""
    return ban_early_stops(_apply_penalties(logits.clone(), row), row, eos_ids)


def keyed_token(logits: torch.Tensor, row: RowState, eos_ids: tuple[int, ...]) -> int:
    """The keyed token of a sampled row with a seed (seventy.engine.noise) at row.position, as sample() takes it."""
    p = row.params
    return pick_vocab(_filter(scaled(_target_logits(logits, row, eos_ids), p.temperature), p), row.key, row.position)


def _target_probs(logits: torch.Tensor, row: RowState, eos_ids: tuple[int, ...]) -> torch.Tensor:
    p = row.params
    x = _target_logits(logits, row, eos_ids)
    if p.temperature == 0:
        out = torch.zeros_like(x)
        out[int(x.argmax())] = 1.0
        return out
    return torch.softmax(_filter(x / p.temperature, p), dim=-1)


def _draw(p: torch.Tensor, row: RowState) -> int:
    """A token drawn from the probabilities p (one row, on its device). A request with a seed draws with
    torch.multinomial on the host from its generator (its tokens repeat for its seed); the others draw by the inverse
    of the cumulative distribution at one uniform number of their generator, on p's device: the same distribution,
    without the copy of the vocabulary to the host and the host draw (torch.multinomial over 248,320 tokens took
    6.6 ms on the host CPU, the inverse distribution 0.5 ms there)."""
    if row.params.seed is not None:
        return int(torch.multinomial(p.cpu(), 1, generator=row.generator))
    cdf = torch.cumsum(p.float(), dim=-1)
    u = float(torch.rand((), generator=row.generator))
    target = torch.full((1,), u, dtype=cdf.dtype, device=cdf.device) * cdf[-1:]
    return int(torch.searchsorted(cdf, target, right=True).clamp(max=cdf.numel() - 1))


def accept(logits: torch.Tensor, drafts: list[int], q: torch.Tensor | None, candidates: torch.Tensor | None,
           row: RowState, eos_ids: tuple[int, ...]) -> tuple[int, list[int]]:
    """logits: FP32 [k + 1, vocab] for one sequence; drafts: k tokens; q, candidates: [k, top_k].
    Returns (accepted drafts, new tokens): the accepted drafts plus one token from the target (_draw)."""
    k = len(drafts)
    if _plain(row):
        pred = logits.argmax(-1).tolist()
        n = 0
        while n < k and drafts[n] == pred[n]:
            n += 1
        return n, drafts[:n] + [pred[n]]
    if row.key is not None:
        out = []
        for i in range(k + 1):
            t = keyed_token(logits[i], RowState(row.params, row.prompt, row.output + out, None), eos_ids)
            out.append(t)
            if i == k or drafts[i] != t:
                return i, out
    gen = row.generator
    out: list[int] = []
    for i in range(k + 1):
        state = RowState(row.params, row.prompt, row.output + out, gen, state=row.state)
        t = _target(logits[i], state, eos_ids)
        p = t.probs
        if i == k:
            out.append(_draw(p, row))
            t.take(out[-1])
            return k, out
        d = drafts[i]
        hit = (candidates[i] == d).nonzero()
        qd = float(q[i, hit[0, 0]]) if hit.numel() else 0.0
        u = float(torch.rand((), generator=gen))
        if qd > 0 and u * qd <= float(p[d]):
            out.append(d)
            t.take(d)
            continue
        qfull = torch.zeros_like(p)
        qfull.scatter_add_(0, candidates[i], q[i])
        residual = (p - qfull).clamp(min=0)
        total = float(residual.sum())
        out.append(_draw(residual / total if total > 0 else p, row))
        t.take(out[-1])
        return i, out
    return k, out


def merge_top(vals: list[torch.Tensor], ids: list[torch.Tensor],
              k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(argmax, top values, top ids) of a vocabulary from each shard's top values and ids [..., k] (descending).
    The argmax is the smallest id among the maximal values, as argmax over the full logits."""
    v = torch.cat(vals, dim=-1)
    i = torch.cat(ids, dim=-1)
    top, sel = torch.topk(v, k, dim=-1)
    big = torch.iinfo(i.dtype).max
    pred = torch.where(v == top[..., :1], i, torch.full_like(i, big)).min(-1).values
    return pred.long(), top, i.gather(-1, sel).long()


def top_of(logits: torch.Tensor, kmax: int = KMAX) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(argmax, top values, top token ids) of FP32 logits [..., V], as device_accept_top takes them."""
    vals, idx = torch.topk(logits, min(kmax, logits.shape[-1]), dim=-1)
    return logits.argmax(-1), vals, idx


def device_accept(logits: torch.Tensor, drafts: torch.Tensor, q: torch.Tensor, cand: torch.Tensor,
                  temp: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor, min_p: torch.Tensor,
                  u_accept: torch.Tensor, u_residual: torch.Tensor,
                  keys: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """device_accept_top on full FP32 logits [B, k + 1, V]."""
    return device_accept_top(*top_of(logits), drafts, q, cand, temp, top_k, top_p, min_p, u_accept, u_residual, keys)


def device_accept_top(pred: torch.Tensor, vals: torch.Tensor, idx: torch.Tensor, drafts: torch.Tensor,
                      q: torch.Tensor, cand: torch.Tensor, temp: torch.Tensor, top_k: torch.Tensor,
                      top_p: torch.Tensor, min_p: torch.Tensor, u_accept: torch.Tensor, u_residual: torch.Tensor,
                      keys: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Acceptance for a batch of verify blocks on the device, without host synchronization (CUDA-graph safe).

    pred: [B, k + 1] argmax of each row's target logits; vals, idx: [B, k + 1, KMAX] the top logits (descending) and
    their token ids; drafts: [B, k]; q, cand: [B, k, C] (draft probabilities over candidates); temp, top_p, min_p:
    [B]; top_k: int [B] in 1..KMAX (sampled rows); u_accept: [B, k], u_residual: [B, k + 1], uniform random numbers.
    Rows with temp == 0 are greedy. keys: int64 [B, 3] of (keyed flag, key, position of the token of row 0) or None:
    sampled keyed rows take the keyed token of the kept top logits at each position (seventy.engine.noise), accept the
    drafts that equal them and take the keyed token of the first other position. Returns (accepted drafts [B], new
    tokens [B, k + 1], of which the first accepted + 1 are valid).
    """
    b, k1 = pred.shape
    k = k1 - 1
    greedy_match = (drafts == pred[:, :k]).long().cumprod(-1)
    n_greedy = greedy_match.sum(-1)

    kmax = vals.shape[-1]
    vals = vals.clone()
    ranks = torch.arange(kmax, device=vals.device)
    safe_t = torch.where(temp > 0, temp, torch.ones_like(temp))
    vals = vals / safe_t[:, None, None]
    vals = vals.masked_fill(ranks >= top_k[:, None, None], float("-inf"))
    probs = torch.softmax(vals, dim=-1)
    keep = (torch.cumsum(probs, -1) - probs) < top_p[:, None, None]
    keep &= probs >= min_p[:, None, None] * probs[..., :1]
    keep[..., 0] = True
    probs = probs * keep
    probs = probs / probs.sum(-1, keepdim=True)
    pd = (probs[:, :k] * (idx[:, :k] == drafts[..., None])).sum(-1)
    qd = (q * (cand == drafts[..., None])).sum(-1)
    ok = (u_accept * qd <= pd) & (qd > 0)
    n_sampled = ok.long().cumprod(-1).sum(-1)
    q_on_idx = ((idx[:, :k, :, None] == cand[:, :, None, :]) * q[:, :, None, :]).sum(-1)
    q_on_idx = torch.cat((q_on_idx, q_on_idx.new_zeros(b, 1, q_on_idx.shape[-1])), dim=1)
    rows = torch.arange(b, device=pred.device)
    p_n = probs[rows, n_sampled]
    resid = (p_n - q_on_idx[rows, n_sampled]).clamp(min=0)
    resid = torch.where((n_sampled < k)[:, None] & (resid.sum(-1, keepdim=True) > 0), resid, p_n)
    cdf = torch.cumsum(resid / resid.sum(-1, keepdim=True), -1)
    last = torch.where(resid > 0, ranks, torch.zeros_like(ranks)).amax(-1)
    pick = torch.minimum((cdf < u_residual[rows, n_sampled][:, None]).sum(-1), last)
    sampled_next = idx[rows, n_sampled, pick]

    greedy = temp == 0
    n = torch.where(greedy, n_greedy, n_sampled)
    nxt = torch.where(greedy, pred[rows, n_greedy], sampled_next)
    if keys is not None:
        pos = keys[:, 2:3] + torch.arange(k1, device=pred.device)
        target = noise.pick(vals, idx, keep, keys[:, 1:2].expand(b, k1), pos)
        n_keyed = (drafts == target[:, :k]).long().cumprod(-1).sum(-1)
        keyed = (keys[:, 0] > 0) & ~greedy
        n = torch.where(keyed, n_keyed, n)
        nxt = torch.where(keyed, target[rows, n_keyed], nxt)
    new = torch.cat((drafts, drafts.new_zeros(b, 1)), dim=1)
    new[rows, n] = nxt
    return n, new


STOP_SLOTS = 32
"""Most stop tokens (end of sequence and stop_token_ids) of a request in a speculative graph step (the stop inputs are
this wide); a request with more takes the step outside the graphs (engine.host_steps "stop_tokens"). The kernels
compare each new token with every slot, so a wider input costs a few compares per token."""


def cut_at_stops(n: torch.Tensor, new: torch.Tensor, stop: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    """Accepted drafts of each row after cutting its new tokens at the first stop token or at its token limit.

    n: [B] accepted drafts; new: [B, k + 1] (the first n + 1 valid); stop: [B, S] stop token ids (-1 pads);
    limit: [B] most tokens the row may still emit (at least 1). The tokens after a stop are dropped anyway; the cut
    makes the committed state end at the last emitted token, so a finished request stays usable by the prefix
    cache. CUDA-graph safe.
    """
    k1 = new.shape[1]
    idx = torch.arange(k1, device=new.device)
    hit = (new[..., None] == stop[:, None, :]).any(-1) & (idx <= n[:, None])
    first = torch.where(hit.any(-1), hit.int().argmax(-1), torch.full_like(n, k1))
    return torch.minimum(torch.minimum(n, first), limit - 1)


def cut_host(n: int, new: list[int], stop: set[int], limit: int) -> int:
    """cut_at_stops for one row on the host."""
    for j, t in enumerate(new[: n + 1]):
        if t in stop or j + 1 >= limit:
            return min(n, j)
    return n


def full_vocab_row(temperature: float, top_k: int, top_p: float) -> bool:
    """Whether a sampled row takes the whole vocabulary in a speculative graph (top_k 0, any top_p)."""
    return FULL_VOCAB and temperature > 0 and top_k == 0


def ordered_keys(x: torch.Tensor) -> torch.Tensor:
    """int64 keys in [0, 2^32) of FP32 x that order as x does (csrc/nucleus.cu)."""
    bits = x.float().contiguous().view(torch.int32).long()
    return torch.where(bits >= 0, bits + 2**31, -1 - bits)


def keys_to_float(keys: torch.Tensor) -> torch.Tensor:
    """The FP32 values of int64 keys of ordered_keys."""
    bits = torch.where(keys >= 2**31, keys - 2**31, -1 - keys)
    return bits.to(torch.int32).view(torch.float32)


def _radix_hist(local: torch.Tensor, top: torch.Tensor, inv: torch.Tensor, prefix: torch.Tensor, shift: int,
                active: torch.Tensor) -> torch.Tensor:
    """FP32 [rows, 256]: the weights exp((x - top) * inv) of the logits x of each row whose key (ordered_keys) has
    the bits above shift + 8 equal to prefix, summed by bits shift .. shift + 7; zeros where active is False. On CUDA
    when the kernels take the logits (vocab_kernels), seventy_vocab_radix_hist; else PyTorch."""
    if vocab_kernels(local):
        from ..ops import kernels

        return kernels.vocab_radix_hist(local, top, inv, prefix, shift, active)
    keys = ordered_keys(local)
    w = torch.exp((local.float() - top[:, None]) * inv[:, None])
    w = torch.where(((keys >> (shift + 8)) == prefix[:, None]) & active[:, None], w, torch.zeros_like(w))
    hist = torch.zeros(local.shape[0], 256, dtype=torch.float32, device=local.device)
    return hist.scatter_add_(1, (keys >> shift) & 255, w)


def nucleus_floor(local: torch.Tensor, top: torch.Tensor, temp: torch.Tensor, top_p: torch.Tensor, par=None,
                  vals: torch.Tensor | None = None) -> torch.Tensor:
    """FP32 [rows]: for each row with temp > 0 and top_p < 1, the weight exp((tau - top) / temp) of the last logit
    tau of its nucleus over the whole vocabulary (lowered by NUCLEUS_MARGIN), else 0. The nucleus is the tokens in
    order of logit while the weight of the tokens before them is at most top_p times the weight of all tokens, as the
    host filter (sampling._filter) keeps them; a min_p of at least this floor keeps exactly the nucleus.

    local: this rank's logits [rows, width] (the vocabulary shard), top: each row's largest logit over the whole
    vocabulary, vals: the top logits of each row over the whole vocabulary (descending; the nucleus is read from them
    when they hold it). Else four radix passes over the order-preserving keys of the logits find tau: each pass sums
    the weights of the candidates by the next 8 key bits (all ranks together) and keeps the lowest bin whose higher
    bins weigh at most top_p times the total. CUDA-graph safe; on tensor parallel ranks, one all-gather of [rows]
    and one of [rows, 256] per pass. One rank on CUDA: one launch of seventy_nucleus_floor."""
    from .. import ops

    size = par.size if par is not None else 1
    if size == 1 and vocab_kernels(local):
        from ..ops import kernels

        return kernels.nucleus_floor(local, top, temp, top_p, vals, NUCLEUS_MARGIN)
    on = (temp > 0) & (top_p < 1.0)
    zero = torch.zeros_like(temp)
    inv = 1.0 / torch.where(temp > 0, temp, torch.ones_like(temp))
    total = ops.vocab_chunk_sums(local, top, torch.where(on, temp, zero), zero, FULL_CHUNK).sum(-1)
    if size > 1:
        total = torch.stack(par.all_gather(total)).sum(0)
    if vocab_kernels(local):
        from ..ops import kernels

        target, tau_held, active = kernels.nucleus_held(total, top, temp, top_p, vals)
        prefix = torch.zeros(local.shape[0], dtype=torch.int64, device=local.device)
        above = torch.zeros_like(target)
        floor = torch.empty_like(target)
        for shift in (24, 16, 8, 0):
            hist = kernels.vocab_radix_hist(local, top, inv, prefix, shift, active)
            if size > 1:
                hist = torch.stack(par.all_gather(hist))
            kernels.nucleus_select(prefix, above, floor, hist.view(-1, *hist.shape[-2:]), target, active, tau_held,
                                   top, temp, top_p, shift, NUCLEUS_MARGIN)
        return floor
    target = top_p * total
    active = on
    tau_held = top
    if vals is not None:
        v = vals.float()
        w = torch.exp((v - top[:, None]) * inv[:, None])
        cum = torch.cumsum(w, -1)
        count = ((cum - w) <= target[:, None]).sum(-1).clamp(min=1)
        held = cum[:, -1] > target
        tau_held = v.gather(1, (count - 1)[:, None])[:, 0]
        active = on & ~held
    prefix = torch.zeros(local.shape[0], dtype=torch.int64, device=local.device)
    above = torch.zeros_like(target)
    bins = torch.arange(256, device=local.device)
    for shift in (24, 16, 8, 0):
        hist = _radix_hist(local, top, inv, prefix, shift, active)
        if size > 1:
            hist = torch.stack(par.all_gather(hist)).sum(0)
        higher = torch.cat((hist.flip(-1).cumsum(-1).flip(-1)[:, 1:], hist[:, :1] * 0), dim=1)
        ok = (above[:, None] + higher <= target[:, None]) & (hist > 0)
        pick = torch.where(ok, bins, torch.full_like(bins, 255)).min(-1).values
        above = above + higher.gather(1, pick[:, None])[:, 0]
        prefix = prefix * 256 + pick
    tau = torch.where(active, keys_to_float(prefix), tau_held)
    floor = torch.exp((tau - top) * inv) * (1.0 - NUCLEUS_MARGIN)
    return torch.where(on, floor, zero)


@dataclass
class FullVocab:
    """The verify rows of one speculative step that sample from the whole vocabulary. The graph sets it on the target
    model (model.full_vocab) around the verify forward; the model's head_top calls measure() with each rank's logits.

    temp: FP32 [rows], the temperature of the rows that take the whole vocabulary and 0 for the others; min_p: FP32
    [rows]; probe: int64 [rows], the draft token that each row's distribution tests (-1 for the last row of a block);
    top_p: FP32 [rows] or None (all 1): measure() raises the min_p of the rows with a top_p below 1 to their
    nucleus_floor; keys: int64 [rows, 3] (keyed flag, key, position of the row's token) or None (keyed_vocab_best).
    hidden: the LM head's input of the step (head_top sets it), from which graph_logprobs computes the raw logits
    again."""

    temp: torch.Tensor
    min_p: torch.Tensor
    probe: torch.Tensor
    hidden: torch.Tensor | None = None
    local: torch.Tensor | None = None
    span: tuple[int, int] = (0, 0)
    par: object = None
    top: torch.Tensor | None = None
    sums: torch.Tensor | None = None
    stats: torch.Tensor | None = None
    total: torch.Tensor | None = None
    probe_e: torch.Tensor | None = None
    top_p: torch.Tensor | None = None
    keys: torch.Tensor | None = None

    @property
    def on_kernels(self) -> bool:
        """Whether the steps run the kernels of csrc/vocab_sample.cu (vocab_kernels: CUDA logits that they take)."""
        return self.local is not None and vocab_kernels(self.local) and (self.par is None or self.par.size <= 8)

    def weights(self, logits: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
        """exp((logits - top) / temp) of logits [n, m] (all rows, or the given rows), 0 where it is below min_p."""
        top, temp, min_p = (self.top, self.temp, self.min_p) if rows is None else \
            (self.top[rows], self.temp[rows], self.min_p[rows])
        inv = 1.0 / torch.where(temp > 0, temp, torch.ones_like(temp))
        e = torch.exp((logits - top[:, None]) * inv[:, None])
        return torch.where((e >= min_p[:, None]) & (temp[:, None] > 0), e, torch.zeros_like(e))

    def measure(self, local: torch.Tensor, span: tuple[int, int], top: torch.Tensor, par,
                vals: torch.Tensor | None = None) -> None:
        """Record this rank's penalized logits shard local [rows, span width] of the vocabulary span and the largest
        logit of each row over the whole vocabulary (top). With top_p, first raise min_p to the nucleus floor
        (nucleus_floor; vals: the top logits of each row over the whole vocabulary, which hold the nucleus of most
        rows). Computes the chunk sums of the kept weights, and with one all-gather the sum over the whole vocabulary
        (total) and the weight of each row's probe token (probe_e)."""
        from .. import ops

        self.local, self.span, self.top, self.par = local, span, top.float().contiguous(), par
        if self.top_p is not None:
            self.min_p = torch.maximum(self.min_p, nucleus_floor(local, self.top, self.temp, self.top_p, par, vals))
        self.sums = ops.vocab_chunk_sums(local, self.top, self.temp, self.min_p, FULL_CHUNK)
        lo, width = span[0], local.shape[1]
        if self.on_kernels:
            from ..ops import kernels

            part = kernels.vocab_row_stats(self.sums, local, lo, self.probe, self.top, self.temp, self.min_p)
        else:
            col = self.probe - lo
            own = (col >= 0) & (col < width)
            probe = self.weights(local.gather(1, col.clamp(0, width - 1)[:, None]))[:, 0]
            part = torch.stack((self.sums.sum(-1), torch.where(own, probe, torch.zeros_like(probe))), dim=-1)
        if par is not None and par.size > 1:
            part = torch.stack(par.all_gather(part)).sum(0)
        self.stats = part
        self.total, self.probe_e = part[:, 0], part[:, 1]


LP_TOP = 20
"""Alternatives per row that graph_logprobs gives (the most that SamplingParams.logprobs takes)."""


def graph_logprobs(model, hidden: torch.Tensor, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    """The raw log probabilities (before penalties, temperature and filters, as sampling.logprobs_of) of a speculative
    step's rows, in a CUDA graph: hidden [rows, H] the LM head's input of the step (FullVocab.hidden), tokens int64
    [rows] the token of each row. Computes this rank's logits again from hidden (model.local_logits, the product of
    the step, with the LoRA terms of the step's adapters on the output head: model.head_rows), and the log-softmax
    terms: each value less the row's largest logit, less the log of the sum of the
    exponentials (sampling.exp_sums: a row gets the same bits in a step of any number of rows). On tensor parallel
    ranks, two all-gathers: the largest logit, the sum, the token's logit and the top LP_TOP of each rank's shard (the
    sums of the shards joined by sampling.part_sums, as sampling.exp_sums with the parts of the ranks), then the
    counts of larger values.

    Returns {"lp": FP32 [rows] the log probability of the token, "lp_rank": int64 [rows] 1 + the count of tokens with
    a larger log probability, "lp_top": FP32 [rows, LP_TOP] the largest log probabilities (descending, equal values
    by id ascending), "lp_ids": int64 [rows, LP_TOP] their token ids}."""
    from ..ops import kernels_available

    head = model.head_rows() if hasattr(model, "head_rows") else contextlib.nullcontext()
    with head:
        raw = model.local_logits(hidden)
    lo, width = model.vocab_span[0], raw.shape[1]
    par = model.par
    size = par.size if par is not None else 1
    k = min(LP_TOP, width)
    on_kernels = raw.is_cuda and kernels_available()
    if on_kernels:
        from ..ops import kernels

        top, ids = kernels.topk(raw, k, id_offset=lo)
    else:
        top, ids = torch.topk(raw, k, dim=-1)
        ids = (ids + lo).int()
    big = raw.amax(-1)
    total = exp_sums(raw, big)
    col = tokens - lo
    own = (col >= 0) & (col < width)
    value = torch.where(own, raw.gather(1, col.clamp(0, width - 1)[:, None])[:, 0], torch.zeros_like(big))
    if size > 1:
        mine = torch.cat((big[:, None], total[:, None], value[:, None], top, ids.view(torch.float32)), dim=-1)
        every = torch.stack(par.all_gather(mine))
        big = every[..., 0].amax(0)
        total = part_sums(every[..., 0], every[..., 1], big)
        value = every[..., 2].sum(0)
        vals = every[..., 3 : 3 + k].permute(1, 0, 2).reshape(raw.shape[0], size * k)
        cand = every[..., 3 + k :].contiguous().view(torch.int32).permute(1, 0, 2).reshape(raw.shape[0], size * k)
        if on_kernels:
            top, ids = kernels.topk(vals.contiguous(), k, ids=cand.contiguous())
        else:
            _, top, ids = merge_top([vals], [cand], k)
    log_total = torch.log(total)
    lp = (value - big) - log_total
    larger = (raw - big[:, None]).sub_(log_total[:, None]).gt_(lp[:, None]).sum(-1).long()
    if size > 1:
        larger = torch.stack(par.all_gather(larger)).sum(0)
    return {"lp": lp, "lp_rank": larger + 1, "lp_top": (top - big[:, None]) - log_total[:, None],
            "lp_ids": ids.long()}


def _last_positive(w: torch.Tensor) -> torch.Tensor:
    """The index of the last positive entry of each row of w (0 when none is)."""
    return ((w > 0).long() * torch.arange(w.shape[-1], device=w.device)).max(-1).values


def full_vocab_accept(fv: FullVocab, drafts: torch.Tensor, q: torch.Tensor, cand: torch.Tensor,
                      u_accept: torch.Tensor, u_residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """device_accept_top for rows that take the whole vocabulary, after FullVocab.measure: (accepted drafts [B],
    new tokens [B, k + 1]); only the rows with fv.temp > 0 mean anything. CUDA-graph safe; on tensor parallel ranks,
    two all-gathers of [B] values.

    Draft i is accepted while u_accept * q(draft) <= p(draft), with p(draft) = probe_e / total. At the first rejected
    position n the next token is drawn from max(p - q, 0) (from p when every draft passes, or when that residual is
    empty) by its CDF over the whole vocabulary at u_residual[n]: the ranks' sums of the residual pick the rank whose
    vocabulary span holds the point, the chunk sums pick the chunk, and the weights of that chunk pick the token."""
    b, k = drafts.shape
    dev = drafts.device
    rows = torch.arange(b, device=dev)
    total = fv.total.view(b, k + 1)
    pd = fv.probe_e.view(b, k + 1)[:, :k] / total[:, :k].clamp_min(1e-30)
    qd = (q * (cand == drafts[..., None])).sum(-1)
    n = ((u_accept * qd <= pd) & (qd > 0)).long().cumprod(-1).sum(-1)
    r = rows * (k + 1) + n
    has_q = n < k
    c = q.shape[-1]
    qn = torch.cat((q, q.new_zeros(b, 1, c)), dim=1)[rows, n]
    cn = torch.cat((cand, cand.new_full((b, 1, c), -1)), dim=1)[rows, n]
    lo, width = fv.span[0], fv.local.shape[1]
    sums = fv.sums[r]
    chunks = sums.shape[1]
    col = cn - lo
    own = (col >= 0) & (col < width) & has_q[:, None]
    same = cn[:, :, None] == cn[:, None, :]
    q_token = (same * qn[:, None, :]).sum(-1)
    first = ~(same & torch.ones(c, c, dtype=torch.bool, device=dev).tril(-1)).any(-1)
    e_cand = fv.weights(fv.local[r[:, None], col.clamp(0, width - 1)], r)
    corr = torch.where(own & first, torch.minimum(e_cand, q_token * fv.total[r][:, None]), torch.zeros_like(e_cand))
    chunk_of = (col.clamp(0, width - 1) // FULL_CHUNK).clamp(max=chunks - 1)
    res_sums = sums.scatter_add(1, chunk_of, -corr).clamp_min(0)
    cum_res, cum_plain = res_sums.cumsum(-1), sums.cumsum(-1)
    mine = torch.stack((cum_res[:, -1], cum_plain[:, -1]), dim=-1)
    par = fv.par
    size = par.size if par is not None else 1
    every = torch.stack(par.all_gather(mine)) if size > 1 else mine[None]
    use_res = has_q & (every[..., 0].sum(0) > 0)
    per_rank = torch.where(use_res[None], every[..., 0], every[..., 1])
    ends = per_rank.cumsum(0)
    target = u_residual[rows, n] * ends[-1]
    owner = torch.minimum((ends <= target[None]).sum(0), _last_positive(per_rank.t()))
    rank = par.rank if size > 1 else 0
    t = (target - (ends[rank] - per_rank[rank])).clamp_min(0)
    weights = torch.where(use_res[:, None], res_sums, sums)
    cum = torch.where(use_res[:, None], cum_res, cum_plain)
    ci = torch.minimum((cum <= t[:, None]).sum(-1), _last_positive(weights))
    t_in = t - (cum.gather(1, ci[:, None]) - weights.gather(1, ci[:, None]))[:, 0]
    cols = ci[:, None] * FULL_CHUNK + torch.arange(FULL_CHUNK, device=dev)
    w = fv.weights(fv.local[r[:, None], cols.clamp(max=width - 1)], r)
    w = torch.where(cols < width, w, torch.zeros_like(w))
    inside = own & first & use_res[:, None] & (chunk_of == ci[:, None])
    w = w.scatter_add(1, (col - ci[:, None] * FULL_CHUNK).clamp(0, FULL_CHUNK - 1),
                      -torch.where(inside, corr, torch.zeros_like(corr))).clamp_min(0)
    ei = torch.minimum((w.cumsum(-1) <= t_in[:, None]).sum(-1), _last_positive(w))
    pick = lo + ci * FULL_CHUNK + ei
    if size > 1:
        pick = torch.stack(par.all_gather(pick)).gather(0, owner[None])[0]
    new = torch.cat((drafts, drafts.new_zeros(b, 1)), dim=1)
    new[rows, n] = pick
    return n, new


def keyed_vocab_best(fv: FullVocab) -> tuple[torch.Tensor, torch.Tensor]:
    """(best FP32 [rows], token int64 [rows]) of keyed sampling over this rank's vocabulary span, after
    FullVocab.measure: for the rows with a keyed flag and temp > 0, the largest logit / temp + Gumbel number
    (seventy.engine.noise) of the kept tokens (weights) and its token; (-inf, noise.BIG_ID) for the others. On CUDA
    the kernel of csrc/vocab_sample.cu."""
    if fv.on_kernels:
        from ..ops import kernels

        return kernels.keyed_vocab_best(fv.local, fv.span[0], fv.top, fv.temp, fv.min_p, fv.keys)
    local, temp, keys = fv.local.float(), fv.temp, fv.keys
    on = (temp > 0) & (keys[:, 0] > 0)
    kept = (fv.weights(local) > 0) & on[:, None]
    scores = local / torch.where(temp > 0, temp, torch.ones_like(temp))[:, None]
    ids = fv.span[0] + torch.arange(local.shape[1], device=local.device)
    return noise.best(scores, ids.expand_as(local), kept, keys[:, 1], keys[:, 2])


def keyed_vocab_tokens(fv: FullVocab) -> torch.Tensor:
    """The keyed token of each row over the whole vocabulary (keyed_vocab_best of every rank; one all-gather of
    [rows, 2] FP64 on tensor parallel ranks)."""
    value, token = keyed_vocab_best(fv)
    par = fv.par
    if par is None or par.size == 1:
        return token
    every = torch.stack(par.all_gather(torch.stack((value.double(), token.double()), -1)))
    return noise.combine(every[..., 0], every[..., 1].long())


def full_vocab_step(fv: FullVocab, drafts: torch.Tensor, q: torch.Tensor, cand: torch.Tensor,
                    u_accept: torch.Tensor, u_residual: torch.Tensor, stop: torch.Tensor, limit: torch.Tensor,
                    wide_temp: torch.Tensor, n: torch.Tensor, new: torch.Tensor,
                    keys: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The accepted counts n [B] and new tokens new [B, k + 1] of a step whose top-k acceptance gave n and new, with
    the sequences of wide_temp > 0 (FP32 [B]: the temperature of the sequences that sample from the whole
    vocabulary, else 0) taken over by full_vocab_accept and cut at their stop tokens and token limits. On CUDA the
    kernels of csrc/vocab_sample.cu run the steps (n and new change in place); else the PyTorch reference. keys:
    int64 [B, 3] (keyed flag, key, position of the token of row 0) or None; the keyed sequences that take the whole
    vocabulary then accept the drafts that equal their keyed tokens (keyed_vocab_tokens, fv.keys) instead."""
    n, new = _full_vocab_steps(fv, drafts, q, cand, u_accept, u_residual, stop, limit, wide_temp, n, new)
    if keys is None:
        return n, new
    b, k = drafts.shape
    target = keyed_vocab_tokens(fv).view(b, k + 1)
    n_keyed = cut_at_stops((drafts == target[:, :k]).long().cumprod(-1).sum(-1), target, stop, limit)
    keyed = (wide_temp > 0) & (keys[:, 0] > 0)
    return torch.where(keyed, n_keyed, n), torch.where(keyed[:, None], target, new)


def _full_vocab_steps(fv: FullVocab, drafts: torch.Tensor, q: torch.Tensor, cand: torch.Tensor,
                      u_accept: torch.Tensor, u_residual: torch.Tensor, stop: torch.Tensor, limit: torch.Tensor,
                      wide_temp: torch.Tensor, n: torch.Tensor, new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The rejection-sampling part of full_vocab_step."""
    c = q.shape[-1]
    if fv.on_kernels and vocab_kernels(fv.local, c):
        from ..ops import kernels

        lo = fv.span[0]
        size = fv.par.size if fv.par is not None else 1
        n_full, totals, corr, corr_col = kernels.full_vocab_accept(fv.stats, fv.sums, fv.local, lo, drafts, q, cand,
                                                                   u_accept, fv.top, fv.temp, fv.min_p)
        every = torch.stack(fv.par.all_gather(totals)) if size > 1 else totals[None]
        pick, owner = kernels.full_vocab_pick(every, fv.par.rank if size > 1 else 0, n_full, corr, corr_col, fv.sums,
                                              fv.local, lo, u_residual, fv.top, fv.temp, fv.min_p)
        picks = torch.stack(fv.par.all_gather(pick)) if size > 1 else pick[None]
        kernels.full_vocab_finish(n, new, picks, owner, n_full, drafts, stop, limit, wide_temp)
        return n, new
    wide = wide_temp > 0
    n_full, new_full = full_vocab_accept(fv, drafts, q, cand, u_accept, u_residual)
    n_full = cut_at_stops(n_full, new_full, stop, limit)
    return torch.where(wide, n_full, n), torch.where(wide[:, None], new_full, new)
