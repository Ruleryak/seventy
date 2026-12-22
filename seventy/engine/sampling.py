"""Sampling parameters and the sampler: from FP32 logits to the next token of each sequence."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .noise import NO_KEY, key_of, pick, pick_vocab, scaled
from .penalties import CLOSE_MAX, forced_token, windowed

KMAX = 64
"""Most top_k for which a sampled row takes the sampler on the device (sample_top) and the device acceptance of
speculative steps: the filters then act on the top KMAX logits only, which is exact."""


@dataclass
class SamplingParams:
    """How one request generates tokens. temperature 0 means greedy. top_k 0 and top_p 1 turn those filters off.

    penalty_window: the presence, frequency and repetition penalties count only the last this many output tokens (0:
    all of them; llama.cpp's penalty_last_n). thinking_budget: when the first this many output tokens do not hold
    think_end (the request's thinking is still open), the next tokens are thinking_close, whose last token is
    think_end (0: no budget; the server sets thinking_close and think_end for requests whose thinking is on)."""

    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    logprobs: int | None = None
    prompt_logprobs: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_tokens: int = 0
    logit_bias: tuple[tuple[int, float], ...] = ()
    penalty_window: int = 0
    thinking_budget: int = 0
    thinking_close: tuple[int, ...] = ()
    think_end: int = -1

    def check(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature must not be negative")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must not be negative")
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        for name in ("presence_penalty", "frequency_penalty"):
            if not -2.0 <= getattr(self, name) <= 2.0:
                raise ValueError(f"{name} must be in [-2, 2]")
        if any(not -100.0 <= b <= 100.0 for _, b in self.logit_bias):
            raise ValueError("logit_bias values must be in [-100, 100]")
        if self.penalty_window < 0:
            raise ValueError("penalty_window must not be negative")
        if self.thinking_budget < 0:
            raise ValueError("thinking_budget must not be negative")
        if self.thinking_budget and (not 1 <= len(self.thinking_close) <= CLOSE_MAX or self.think_end < 0
                                     or self.thinking_close[-1] != self.think_end):
            raise ValueError(f"a thinking budget needs 1 to {CLOSE_MAX} closing tokens that end with think_end")
        for n in (self.logprobs, self.prompt_logprobs):
            if n is not None and not 0 <= n <= 20:
                raise ValueError("logprobs and prompt_logprobs must be between 0 and 20")


@dataclass
class TokenLogprobs:
    """Log probability of the chosen token and the top-n alternatives (raw model distribution)."""

    token: int
    logprob: float
    rank: int
    top: list[tuple[int, float]] = field(default_factory=list)


@dataclass
class RowState:
    """What the sampler needs to know about one row: its parameters, earlier tokens, and its random generator.
    penalized: its logits already have its penalties (a decode graph applied them, seventy.engine.penalties)."""

    params: SamplingParams
    prompt: list[int]
    output: list[int]
    generator: torch.Generator | None
    penalized: bool = False

    @property
    def key(self) -> int | None:
        """The key of keyed sampling (seventy.engine.noise): sampled rows with a seed; None for the others."""
        p = self.params
        return key_of(p.seed) if p.seed is not None and p.temperature > 0 else None

    @property
    def position(self) -> int:
        """The position of the row's next token in its sequence (prompt and output)."""
        return len(self.prompt) + len(self.output)


def _apply_penalties(logits: torch.Tensor, row: RowState) -> torch.Tensor:
    """A forced token (thinking budget: only that token stays possible), else the logit bias, then the repetition,
    frequency and presence penalties of a row (vLLM's order) over its penalty window, in place."""
    p = row.params
    forced = forced_token(p, row.output)
    if forced is not None:
        logits.fill_(float("-inf"))
        logits[forced] = 0.0
        return logits
    for t, b in p.logit_bias:
        logits[t] += b
    out = windowed(p, row.output)
    if p.repetition_penalty != 1.0:
        seen = torch.tensor(sorted(set(row.prompt) | set(out)), dtype=torch.long, device=logits.device)
        if seen.numel():
            vals = logits[seen]
            logits[seen] = torch.where(vals > 0, vals / p.repetition_penalty, vals * p.repetition_penalty)
    if (p.presence_penalty or p.frequency_penalty) and out:
        ids, counts = torch.tensor(out, device=logits.device).unique(return_counts=True)
        logits[ids] -= p.presence_penalty + p.frequency_penalty * counts.to(logits.dtype)
    return logits


def _filter(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    if p.top_k and p.top_k < logits.numel():
        kth = torch.topk(logits, p.top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if p.top_p < 1.0 or p.min_p > 0.0:
        probs = torch.softmax(logits, dim=-1)
        if p.min_p > 0.0:
            logits = logits.masked_fill(probs < p.min_p * probs.max(), float("-inf"))
        if p.top_p < 1.0:
            sorted_probs, order = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            drop = (cum - sorted_probs) > p.top_p
            logits = logits.masked_fill(torch.zeros_like(drop).scatter(0, order, drop), float("-inf"))
    return logits


def logprobs_of(logits: torch.Tensor, tokens: torch.Tensor, n: int, rows: int = 64) -> list[TokenLogprobs]:
    """Raw log probabilities of `tokens` (one per row) and the top-n of each row, `rows` rows at a time (the
    temporaries are rows x vocabulary), on the device of tokens (logits may be in host memory)."""
    out = []
    for r0 in range(0, logits.shape[0], rows):
        lp = torch.log_softmax(logits[r0 : r0 + rows].to(tokens.device, non_blocking=True).float(), dim=-1)
        tok = tokens[r0 : r0 + rows]
        chosen = lp.gather(1, tok[:, None])[:, 0]
        rank = (lp > chosen[:, None]).sum(-1) + 1
        top_v, top_i = torch.topk(lp, max(n, 1), dim=-1)
        chosen_l, rank_l, tok_l = chosen.tolist(), rank.tolist(), tok.tolist()
        top_i_l, top_v_l = top_i[:, :n].tolist(), top_v[:, :n].tolist()
        for r in range(lp.shape[0]):
            top = list(zip(top_i_l[r], top_v_l[r])) if n else []
            out.append(TokenLogprobs(tok_l[r], chosen_l[r], rank_l[r], top))
    return out


def min_p_only(p: SamplingParams) -> bool:
    """Whether a sampled row filters by min_p alone (no top_k, top_p 1): when the top KMAX logits hold every token
    that min_p keeps, sample_top gives the row's next token exactly."""
    return p.temperature > 0 and p.top_k == 0 and p.min_p > 0 and p.top_p == 1.0


def top_p_only(p: SamplingParams) -> bool:
    """Whether a sampled row filters by top_p without top_k (top_p below 1, any min_p): when the top KMAX logits hold
    the whole nucleus, sample_top gives the row's next token exactly."""
    return p.temperature > 0 and p.top_k == 0 and p.top_p < 1.0


def on_device(row: RowState) -> bool:
    """Whether sample_top can give a row's next token: no penalties, at least min_tokens out, and greedy, a top_k of
    1 .. KMAX, min_p alone (min_p_only) or top_p without top_k (top_p_only); for the last two, sample_top tells
    whether its top logits hold every kept token."""
    p = row.params
    if len(row.output) < p.min_tokens or p.logit_bias:
        return False
    if not row.penalized and (p.repetition_penalty != 1.0 or p.presence_penalty or p.frequency_penalty
                              or forced_token(p, row.output) is not None):
        return False
    return p.temperature == 0 or 1 <= p.top_k <= KMAX or min_p_only(p) or top_p_only(p)


MIN_P_MARGIN = 1e-4
"""The log-probability margin by which the last of the top KMAX logits must miss min_p for sample_top to hold every
token that min_p keeps."""

TOP_P_MARGIN = 1e-4
"""The probability margin by which the top KMAX tokens must exceed top_p for sample_top to hold the whole nucleus."""


def sample_top(logits: torch.Tensor, settings: torch.Tensor, whole_vocab: bool | None = None,
               keys: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The next token of each row of FP32 logits [B, V], on their device, for all rows at once, and whether the token
    is exact. settings: FP32 [5, B] of temperature, top_k, top_p, min_p and a uniform random number u per row. A
    greedy row (temperature 0) takes the argmax. A sampled row takes the top KMAX logits divided by the temperature,
    keeps the top_k of them (all of them for top_k 0), then the smallest set whose probability reaches top_p and the
    tokens of at least min_p times the top probability (as _filter), and returns the token where the cumulative
    probability passes u; a keyed row (keys: int64 [3, B] of keyed flag, key and position, seventy.engine.noise)
    returns the keyed token of the kept tokens instead. A row of top_k 0 and top_p 1 (min_p_only) is exact only when
    the last of its top KMAX logits misses min_p, so that no other token of the vocabulary passes it. A row of top_k 0
    and top_p below 1 (top_p_only) measures top_p over the whole vocabulary (its log-sum-exp), and is exact only when
    its top KMAX tokens hold more than top_p of the probability. The caller samples the inexact rows again.
    whole_vocab: whether any row is top_p_only (None: read it from settings, which waits for the device)."""
    temp, top_k, top_p, min_p, u = settings
    k = min(KMAX, logits.shape[-1])
    vals, idx = torch.topk(logits, k, dim=-1)
    ranks = torch.arange(k, device=logits.device)
    safe = torch.where(temp > 0, temp, torch.ones_like(temp))
    vals = vals / safe[:, None]
    nucleus = (temp > 0) & (top_k == 0) & (top_p < 1.0)
    if whole_vocab if whole_vocab is not None else bool(nucleus.any()):
        whole = vals - torch.logsumexp(logits / safe[:, None], dim=-1, keepdim=True)
    else:
        whole = vals - torch.logsumexp(vals, dim=-1, keepdim=True)
    held = torch.exp(whole).sum(-1) > top_p + TOP_P_MARGIN
    exact = (temp == 0) | (top_k > 0) | (k == logits.shape[-1]) | (nucleus & held) | \
        (~nucleus & (vals[:, -1] - vals[:, 0] < torch.log(min_p) - MIN_P_MARGIN))
    vals = vals.masked_fill(ranks >= torch.where(top_k > 0, top_k, k)[:, None], float("-inf"))
    probs = torch.softmax(vals, dim=-1)
    mass = torch.where(nucleus[:, None], torch.exp(whole), probs)
    keep = (torch.cumsum(mass, -1) - mass) <= top_p[:, None]
    keep &= probs >= min_p[:, None] * probs[:, :1]
    keep[:, 0] = True
    probs = probs * keep
    cdf = torch.cumsum(probs / probs.sum(-1, keepdim=True), -1)
    at = (cdf < u[:, None]).sum(-1).clamp(max=k - 1)
    token = idx.gather(1, at[:, None])[:, 0]
    if keys is not None:
        token = torch.where(keys[0] > 0, pick(vals, idx, keep, keys[1], keys[2]), token)
    return torch.where(temp > 0, token, logits.argmax(-1)), exact


def draw(logits: torch.Tensor, generator: torch.Generator | None) -> int:
    """A token drawn from softmax(logits) (one row, on its device): the inverse of the cumulative distribution at one
    uniform number of the generator. Tokens of zero probability are never drawn. Over a vocabulary of 200,000 tokens
    this takes about 0.1 ms; torch.multinomial on the CPU took 25 ms."""
    cdf = torch.cumsum(torch.softmax(logits.float(), dim=-1), dim=-1)
    u = float(torch.rand((), generator=generator))
    target = torch.full((1,), u, dtype=cdf.dtype, device=cdf.device) * cdf[-1:]
    return int(torch.searchsorted(cdf, target, right=True).clamp(max=cdf.numel() - 1))


def greedy_ids(logits: torch.Tensor) -> torch.Tensor:
    """The argmax of each row of logits [rows, vocab] (the smallest id of equal maxima). FP32 rows on a GPU use the
    top-k kernel (about 11 us for 130,000 tokens, torch.argmax takes about 39 us); other rows use torch.argmax."""
    if logits.is_cuda and logits.dtype == torch.float32 and logits.stride(-1) == 1:
        from ..ops import kernels, kernels_available

        if kernels_available():
            return kernels.topk(logits, 1)[1][:, 0]
    return logits.argmax(-1)


def sample(logits: torch.Tensor, rows: list[RowState], eos_ids: tuple[int, ...] = ()) -> tuple[list[int], list]:
    """The next token of each row, and its logprobs (None for rows that did not ask for them). The rows that
    on_device accepts take sample_top together (greedy ones only: the argmax), with one random number each from their
    generator (keyed rows: none, seventy.engine.noise); the others, and the min_p_only and top_p_only rows whose top
    logits do not hold every kept token, take the host path (penalties, min_tokens, any top_k) one at a time."""
    tokens = [0] * len(rows)
    fast = [i for i, r in enumerate(rows) if on_device(r)]
    done = set()
    if fast:
        sel = logits if len(fast) == len(rows) else logits[torch.tensor(fast, device=logits.device)]
        params = [rows[i].params for i in fast]
        if all(p.temperature == 0 for p in params):
            got, exact = greedy_ids(sel).tolist(), [True] * len(fast)
        else:
            keyed = [rows[i].key for i in fast]
            settings = torch.tensor([[p.temperature for p in params], [p.top_k for p in params],
                                     [p.top_p for p in params], [p.min_p for p in params],
                                     [float(torch.rand((), generator=rows[i].generator))
                                      if p.temperature > 0 and key is None else 0.0
                                      for i, p, key in zip(fast, params, keyed, strict=True)]], dtype=torch.float32)
            keys = None
            if any(key is not None for key in keyed):
                keys = torch.tensor([[int(key is not None) for key in keyed], [NO_KEY if key is None else key
                                     for key in keyed], [rows[i].position for i in fast]], dtype=torch.long)
                keys = keys.to(logits.device, non_blocking=True)
            got, exact = sample_top(sel, settings.to(logits.device, non_blocking=True),
                                    whole_vocab=any(top_p_only(p) for p in params), keys=keys)
            got, exact = got.tolist(), exact.tolist()
        for i, t, ok in zip(fast, got, exact, strict=True):
            if ok:
                tokens[i] = t
                done.add(i)
    for i, row in enumerate(rows):
        if i in done:
            continue
        p = row.params
        x = logits[i].clone()
        if not row.penalized:
            x = _apply_penalties(x, row)
        if len(row.output) < p.min_tokens:
            for t in (*eos_ids, *p.stop_token_ids):
                x[t] = float("-inf")
        if p.temperature == 0:
            tokens[i] = int(x.argmax())
            continue
        if row.key is not None:
            tokens[i] = pick_vocab(_filter(scaled(x, p.temperature), p), row.key, row.position)
        else:
            tokens[i] = draw(_filter(x / p.temperature, p), row.generator)
    lps = [None] * len(rows)
    want = [i for i, r in enumerate(rows) if r.params.logprobs is not None]
    if want:
        n = max(rows[i].params.logprobs for i in want)
        got = logprobs_of(logits[want], torch.tensor([tokens[i] for i in want], device=logits.device), n)
        for i, lp in zip(want, got):
            lp.top = lp.top[: rows[i].params.logprobs]
            lps[i] = lp
    return tokens, lps
