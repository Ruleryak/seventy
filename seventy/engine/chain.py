"""llama.cpp's sampler chain for one row on the host: the samplers of llama.cpp's server request fields.

A request that gives one of llama.cpp's sampler fields (typical_p, top_n_sigma, xtc_probability, dynatemp_range,
min_keep, dry_multiplier, mirostat, samplers with adaptive_p, samplers) samples with llama.cpp's chain instead of
the sampler of seventy.engine.sampling (vLLM's order). The chain applies, in the order of `samplers` (default
DEFAULT_ORDER): the penalties, DRY, top_n_sigma, top_k, typical_p, top_p, min_p, XTC and the temperature (with
llama.cpp's dynamic range), then draws from what is left (adaptive_p draws from its own transform). mirostat 1 or 2
replaces the chain: temperature, then mirostat. The logit bias, the token masks and the min_tokens rule of the row
come first (seventy.engine.sampling.prepare).

Port of src/llama-sampler.cpp of llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors): the same steps
and the same order, on a whole-vocabulary logits vector. A candidate list is the vocabulary with a mask of the
tokens that are still candidates (a candidate can have the logit -inf, as in llama.cpp). DRY: ported in llama.cpp
from Koboldcpp (original author: pi6am).

State: mirostat (mu) and adaptive_p (the moving average) keep state from step to step in RowState.state (a dict of
the request); Target.take(token) updates it with the token that the row takes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

DEFAULT_ORDER = ("penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature")
"""llama.cpp's default sampler order (common_params_sampling.samplers)."""
NAMES = {"dry": "dry", "top_k": "top_k", "top_p": "top_p", "top_n_sigma": "top_n_sigma", "typ_p": "typ_p",
         "min_p": "min_p", "temperature": "temperature", "xtc": "xtc", "penalties": "penalties",
         "adaptive_p": "adaptive_p", "nucleus": "top_p", "temp": "temperature", "typ": "typ_p"}
"""llama.cpp's sampler names (common_sampler_types_from_names), with its other names."""
for _name in [n for n in NAMES if "_" in n]:
    NAMES[_name.replace("_", "-")] = NAMES[_name]
    NAMES[_name.replace("_", "")] = NAMES[_name]
CHARS = {"d": "dry", "k": "top_k", "y": "typ_p", "p": "top_p", "s": "top_n_sigma", "m": "min_p", "t": "temperature",
         "x": "xtc", "e": "penalties", "a": "adaptive_p"}
"""llama.cpp's sampler characters (common_sampler_types_from_chars)."""
DRY_MAX_BREAKERS = 64
"""Most distinct DRY sequence breakers (llama.cpp's LLAMA_DRY_MAX_SEQ_BREAKERS)."""
DRY_MAX_CHARS = 40
DRY_MAX_TAIL = 20
FLOAT_MAX_LOG = 88.7228391
ADAPTIVE_WIDTH, ADAPTIVE_PEAK, ADAPTIVE_SHARPNESS = 0.3, 5.0, 10.0
MIROSTAT_M = 100


def sampler_order(value) -> tuple[str, ...]:
    """The samplers field (a list of names, or a text of characters) as sampler names; unknown names and llama.cpp's
    infill sampler (fill-in-the-middle) are refused (ValueError)."""
    if isinstance(value, str):
        names = []
        for c in value:
            if c == "i":
                raise ValueError("samplers: the infill sampler (fill-in-the-middle) does not apply")
            if c not in CHARS:
                raise ValueError(f"samplers: {c!r} is not a sampler character ({''.join(CHARS)})")
            names.append(CHARS[c])
        return tuple(names)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("samplers must be a list of sampler names or a text of sampler characters")
    out = []
    for v in value:
        if v == "infill":
            raise ValueError("samplers: the infill sampler (fill-in-the-middle) does not apply")
        if v not in NAMES:
            raise ValueError(f"samplers: {v!r} is not a sampler name ({', '.join(DEFAULT_ORDER + ('adaptive_p',))})")
        out.append(NAMES[v])
    return tuple(out)


def uses_chain(p) -> bool:
    """Whether a request's sampling takes llama.cpp's chain (a llama.cpp sampler field is on)."""
    return bool(p.samplers or p.mirostat or p.typical_p < 1.0 or p.top_n_sigma > 0 or p.xtc_probability > 0
                or p.dynatemp_range > 0 or p.min_keep or p.dry_multiplier > 0)


def dry_breakers(words: list[str], vocab_words: list[str], encode) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """The DRY sequence breakers as (head token, tail tokens) pairs (llama.cpp's get_overlapping_token_sequences):
    each token whose text holds a breaker is a head with no tail; a token whose text ends with the start of a breaker
    is a head with the tokens of the rest of the breaker (at most DRY_MAX_TAIL) as its tail. vocab_words: the text of
    each token; encode: text -> token ids."""
    out: dict[int, list[tuple[int, ...]]] = {}
    seen = set()
    for word in words:
        word = word[:DRY_MAX_CHARS]
        if not word or word in seen:
            continue
        seen.add(word)
        tails: dict[int, tuple[int, ...]] = {}
        for token, text in enumerate(vocab_words):
            if word in text:
                found = out.setdefault(token, [])
                if () not in found:
                    found.append(())
                continue
            pos = text.find(word[0])
            while pos >= 0:
                i = 1
                match = True
                while i < len(word) and pos + i < len(text):
                    if text[pos + i] != word[i]:
                        match = False
                        break
                    i += 1
                if match:
                    if i not in tails:
                        tails[i] = tuple(encode(word[i:])[:DRY_MAX_TAIL])
                    found = out.setdefault(token, [])
                    if tails[i] not in found:
                        found.append(tails[i])
                pos = text.find(word[0], pos + 1)
    return tuple((head, tail) for head, tails in out.items() for tail in tails)


@dataclass
class Target:
    """The distribution that a row's chain leaves (probs: [V], zero outside the candidates) and the state update of
    the token that the row takes (take)."""

    probs: torch.Tensor
    update: object = None

    def take(self, token: int) -> None:
        if self.update is not None:
            self.update(token)


class _Cands:
    """A candidate list: logits x [V] and the mask of the candidates."""

    def __init__(self, x: torch.Tensor):
        self.x = x
        self.alive = torch.ones_like(x, dtype=torch.bool)

    def count(self) -> int:
        return int(self.alive.sum())

    def key(self) -> torch.Tensor:
        """Sort key: candidates by logit (a logit of -inf above every other token), others last."""
        return torch.where(self.alive, self.x.clamp(min=-3.0e38), torch.full_like(self.x, float("-inf")))

    def sorted(self) -> torch.Tensor:
        """The candidate ids, highest logit first (smaller id first among equal logits)."""
        order = torch.sort(self.key(), descending=True, stable=True).indices
        return order[: self.count()]

    def probs(self) -> torch.Tensor:
        """softmax of the candidates' logits (zero for the others)."""
        z = self.x.masked_fill(~self.alive, float("-inf"))
        top = z.max()
        if not torch.isfinite(top):
            return self.alive.to(self.x.dtype) / max(1, self.count())
        e = torch.exp(z - top)
        return e / e.sum()

    def keep(self, ids: torch.Tensor) -> None:
        alive = torch.zeros_like(self.alive)
        alive[ids] = True
        self.alive = alive


def _entropy(p: torch.Tensor) -> float:
    q = p[p > 0]
    return float(-(q * torch.log(q)).sum())


def _top_k(c: _Cands, k: int) -> None:
    if k <= 0:
        return
    c.keep(c.sorted()[: min(k, c.count())])


def _top_p(c: _Cands, p: float, min_keep: int) -> None:
    if p >= 1.0:
        return
    order = c.sorted()
    cum = torch.cumsum(c.probs()[order], 0)
    hit = ((cum >= p) & (torch.arange(len(order), device=order.device) + 1 >= min_keep)).nonzero()
    if len(hit):
        c.keep(order[: int(hit[0]) + 1])


def _min_p(c: _Cands, p: float, min_keep: int) -> None:
    if p <= 0.0 or not c.count():
        return
    order = c.sorted()
    floor = float(c.x[order[0]]) + math.log(p)
    n = int((c.x[order] >= floor).sum())
    c.keep(order[: max(n, min_keep, 1)])


def _typical(c: _Cands, p: float, min_keep: int) -> None:
    if p >= 1.0:
        return
    order = c.sorted()
    probs = c.probs()[order]
    entropy = _entropy(probs)
    shifted = torch.where(probs > 0, (-torch.log(probs) - entropy).abs(), torch.full_like(probs, float("inf")))
    by = torch.sort(shifted, stable=True).indices
    cum = torch.cumsum(probs[by], 0)
    i = torch.arange(len(by), device=by.device)
    hit = ((cum > p) & ((min_keep == 0) | (i >= min_keep - 1))).nonzero()
    last = int(hit[0]) + 1 if len(hit) else len(by)
    c.keep(order[by[:last]])


def _temp(c: _Cands, t: float) -> None:
    if not c.count():
        return
    if t <= 0.0:
        best = int(c.x.masked_fill(~c.alive, float("-inf")).argmax())
        keep = c.x[best].clone()
        c.x = torch.where(c.alive, torch.full_like(c.x, float("-inf")), c.x)
        c.x[best] = keep
        return
    c.x = torch.where(c.alive, c.x / t, c.x)


def _temp_ext(c: _Cands, t: float, delta: float, exponent: float) -> None:
    if delta > 0:
        n = c.count()
        if n <= 1:
            return
        lo, hi = max(0.0, t - delta), t + delta
        norm = _entropy(c.probs()) / -math.log(1.0 / n)
        try:
            scale = norm ** exponent
        except ZeroDivisionError:
            scale = float("inf")
        _temp(c, lo + (hi - lo) * scale)
    else:
        _temp(c, t)


def _xtc(c: _Cands, p: float, threshold: float, min_keep: int, gen) -> None:
    if p <= 0.0 or threshold > 0.5 or c.count() < 2:
        return
    if float(torch.rand((), generator=gen)) > p:
        return
    order = c.sorted()
    probs = c.probs()[order]
    above = (probs >= threshold).to(torch.int8)
    run = int(torch.cumprod(above, 0).sum())
    last = run - 1 if run else 0
    if len(order) - last >= min_keep and last > 0:
        c.keep(order[last:])


def _top_n_sigma(c: _Cands, n: float) -> None:
    if n <= 0.0 or c.count() <= 1:
        return
    vals = c.x[c.alive]
    valid = vals[vals != float("-inf")]
    if not len(valid):
        return
    top, mean = float(valid.max()), float(valid.mean())
    std = float(((valid - mean) ** 2).mean().sqrt())
    c.x = torch.where(c.alive & (c.x < top - n * std), torch.full_like(c.x, float("-inf")), c.x)


def penalties_llama(x: torch.Tensor, p, context: list[int]) -> torch.Tensor:
    """llama.cpp's penalties over the last penalty_last_n tokens of the context (prompt and output; -1: all of it):
    the repetition penalty divides a positive logit and multiplies the others, the frequency penalty takes its value
    once for each time the token is there, the presence penalty once."""
    n = p.penalty_last_n
    window = context if n < 0 else context[-n:]
    if not window or (p.repetition_penalty == 1.0 and not p.frequency_penalty and not p.presence_penalty):
        return x
    ids, counts = torch.tensor(window, device=x.device).unique(return_counts=True)
    vals = x[ids]
    vals = torch.where(vals <= 0, vals * p.repetition_penalty, vals / p.repetition_penalty)
    x[ids] = vals - counts.to(vals.dtype) * p.frequency_penalty - p.presence_penalty
    return x


def dry_penalties(p, context: list[int]) -> dict[int, float]:
    """llama.cpp's DRY: the amount to take from the logit of each token that would extend a repetition of at least
    dry_allowed_length tokens of the last dry_penalty_last_n tokens of the context (-1: all of it): multiplier *
    base ^ (repetition length - allowed length). Sequence breakers limit the repetition length."""
    if p.dry_multiplier == 0.0 or p.dry_base < 1.0 or p.dry_penalty_last_n == 0:
        return {}
    last = context if p.dry_penalty_last_n < 0 else context[-p.dry_penalty_last_n:]
    n = len(last)
    if n <= p.dry_allowed_length:
        return {}

    def rat(i: int) -> int:
        return last[n - 1 - i]

    breakers: dict[int, list[tuple[int, ...]]] = {}
    for head, tail in p.dry_breakers:
        breakers.setdefault(head, []).append(tail)
    rep_limit = n
    for i in range(n):
        tails = breakers.get(rat(i))
        if tails is None:
            continue
        longest = -1
        for tail in tails:
            if longest < len(tail) <= i and all(tail[o] == rat(i - o - 1) for o in range(len(tail))):
                longest = len(tail)
        if longest >= 0:
            rep_limit = i - longest
            break
    if rep_limit < p.dry_allowed_length:
        return {}
    count = [0] * n
    end = n - 1
    lt = rt = 0
    for k in range(1, n):
        if k > rt:
            m = 0
            while m + k < n and rat(m) == rat(m + k):
                m += 1
            count[end - k] = min(m, rep_limit)
            if m > 0:
                lt, rt = k, k + m - 1
        else:
            pair = k - lt
            right = rt - k + 1
            if count[end - pair] < right:
                count[end - k] = min(count[end - pair], rep_limit)
            else:
                i = rt + 1
                while i < n and rat(i) == rat(i - k):
                    i += 1
                count[end - k] = min(i - k, rep_limit)
                lt, rt = k, i - 1
    longest_at: dict[int, int] = {}
    for i in range(n - 1):
        length = count[i]
        if length >= p.dry_allowed_length:
            token = rat(n - 2 - i)
            if longest_at.get(token, -1) < length:
                longest_at[token] = length
    top = int(FLOAT_MAX_LOG / math.log(p.dry_base)) if p.dry_base > 1.000001 else 0
    out = {}
    for token, length in longest_at.items():
        if () in breakers.get(token, []):
            continue
        e = length - p.dry_allowed_length
        if top > 0 and e > top:
            e = top
        out[token] = p.dry_multiplier * p.dry_base ** e
    return out


def _dry(c: _Cands, p, context: list[int]) -> None:
    for token, amount in dry_penalties(p, context).items():
        c.x[token] -= amount


def target(x: torch.Tensor, row, penalize) -> Target:
    """The distribution of one row's next token after llama.cpp's chain. x: the row's FP32 logits after
    sampling.prepare (a copy that the chain may change); penalize(x, row): the row's penalties
    (seventy.engine.sampling.penalize)."""
    p = row.params
    state = row.state if row.state is not None else {}
    context = list(row.prompt) + list(row.output)
    c = _Cands(x)
    gen = row.generator
    if p.mirostat:
        _temp(c, p.temperature)
        mu = state.setdefault("mu", 2.0 * p.mirostat_tau)
        order = c.sorted()
        if p.mirostat == 1:
            probs = c.probs()[order]
            m = min(MIROSTAT_M - 1, len(order) - 1)
            if m > 0:
                steps = torch.arange(1, m + 1, dtype=torch.float64)
                ti = torch.log((steps + 1) / steps)
                bi = torch.log(probs[:m].double().cpu() / probs[1 : m + 1].double().cpu())
                s_hat = float((ti * bi).sum() / (ti * ti).sum())
            else:
                s_hat = float("nan")
            eps = s_hat - 1
            try:
                k = ((eps * 2.0 ** mu) / (1 - x.numel() ** (-eps))) ** (1 / s_hat)
            except (ZeroDivisionError, OverflowError, ValueError):
                k = float("nan")
            k = int(k) if isinstance(k, float) and math.isfinite(k) else 1
            c.keep(order[: max(k, 1)])
        else:
            probs = c.probs()[order]
            over = (-torch.log2(probs) > mu).nonzero()
            size = int(over[0]) if len(over) else len(order)
            c.keep(order[: max(size, 1)])
        final = c.probs()

        def update(token: int) -> None:
            state["mu"] = mu - p.mirostat_eta * (-math.log2(max(float(final[token]), 1e-45)) - p.mirostat_tau)

        return Target(final, update)
    order = p.samplers or DEFAULT_ORDER
    for name in order:
        if name == "penalties":
            c.x = penalize(c.x, row)
        elif name == "dry":
            _dry(c, p, context)
        elif name == "top_n_sigma":
            _top_n_sigma(c, p.top_n_sigma)
        elif name == "top_k":
            _top_k(c, p.top_k)
        elif name == "typ_p":
            _typical(c, p.typical_p, p.min_keep)
        elif name == "top_p":
            _top_p(c, p.top_p, p.min_keep)
        elif name == "min_p":
            _min_p(c, p.min_p, p.min_keep)
        elif name == "xtc":
            _xtc(c, p.xtc_probability, p.xtc_threshold, p.min_keep, gen)
        elif name == "temperature":
            _temp_ext(c, p.temperature, p.dynatemp_range, p.dynatemp_exponent)
    if "adaptive_p" not in order:
        return Target(c.probs())
    original = c.probs()
    if p.adaptive_target < 0:
        return Target(original)
    decay = min(max(p.adaptive_decay, 0.0), 0.99)
    total = state.setdefault("total", 1.0 / (1.0 - decay))
    weighted = state.setdefault("weighted", p.adaptive_target / (1.0 - decay))
    goal = min(max(p.adaptive_target, 0.0), 1.0)
    adapted = min(max(goal if total == 0 else 2.0 * goal - weighted / total, 0.0), 1.0)
    dist = ((original - adapted) / ADAPTIVE_WIDTH).abs()
    c.x = torch.where(c.alive & (c.x != float("-inf")),
                      ADAPTIVE_PEAK - ADAPTIVE_SHARPNESS * dist * dist / (1.0 + dist), c.x)
    final = c.probs()

    def take(token: int) -> None:
        state["weighted"] = float(original[token]) + decay * state["weighted"]
        state["total"] = 1.0 + decay * state["total"]

    return Target(final, take)
