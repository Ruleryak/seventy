"""Sampling parameters and the sampler: from FP32 logits to the next token of each sequence."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from . import chain
from .constrain import Constraint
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
    think_end (0: no budget; the server sets thinking_close and think_end for requests whose thinking is on).

    tier and priority set when the request starts (seventy.engine.scheduler): tier -1 (OpenAI's service_tier
    priority), 0 (normal) or 1 (flex) first, then priority (vLLM's priority field, lower first), then arrival.

    lora: the request's LoRA adapter stack ((adapter name, weight), ...) in stack order (empty: the base model);
    lora_key: its prefix-cache key (lora_mix.stack_key; the engine sets it; empty without adapters)."""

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
    allowed_token_ids: tuple[int, ...] = ()
    bad_words: tuple[tuple[int, ...], ...] = ()
    logprob_token_ids: tuple[int, ...] = ()
    penalty_last_n: int = 0
    typical_p: float = 1.0
    top_n_sigma: float = -1.0
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    dynatemp_range: float = 0.0
    dynatemp_exponent: float = 1.0
    min_keep: int = 0
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = 64
    dry_breakers: tuple[tuple[int, tuple[int, ...]], ...] = ()
    mirostat: int = 0
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1
    adaptive_target: float = -1.0
    adaptive_decay: float = 0.9
    samplers: tuple[str, ...] = ()
    repetition_detection: tuple[int, int, int] = ()
    cache_prompt: bool = True
    cache_salt: str = ""
    lora: tuple[tuple[str, float], ...] = ()
    lora_key: str = ""
    lora_starts: tuple[int, ...] = ()
    """Per entry of lora, the first token of the request that the adapter takes (lora.invocation_start: 0, a later
    token for an activated LoRA, -1: none); the engine sets it. Empty: every adapter from the first token."""
    constraint: Constraint | None = None
    tier: int = 0
    priority: int = 0

    def __post_init__(self):
        self.constraint = Constraint.of(self.constraint)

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
        if any(not (-100.0 <= b <= 100.0 or b == float("-inf")) for _, b in self.logit_bias):
            raise ValueError("logit_bias values must be in [-100, 100] (or -inf: the token never comes)")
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
        if self.tier not in (-1, 0, 1):
            raise ValueError("tier must be -1 (priority), 0 (normal) or 1 (flex)")
        if self.constraint is not None and (self.min_tokens or self.ignore_eos):
            raise ValueError("min_tokens and ignore_eos cannot be used with response_format or tool calls that the "
                             "grammar enforces: a complete reply allows only its end token")
        if self.logprob_token_ids and self.logprobs is None:
            raise ValueError("logprob_token_ids needs logprobs")
        if self.penalty_last_n < -1:
            raise ValueError("repeat_last_n must be -1 or at least 0")
        if not 0.0 <= self.xtc_probability <= 1.0:
            raise ValueError("xtc_probability must be in [0, 1]")
        if self.typical_p <= 0.0:
            raise ValueError("typical_p must be positive")
        if self.dynatemp_range < 0 or self.min_keep < 0:
            raise ValueError("dynatemp_range and min_keep must not be negative")
        if self.dry_multiplier < 0 or self.dry_allowed_length < 0 or self.dry_penalty_last_n < -1:
            raise ValueError("dry_multiplier and dry_allowed_length must not be negative; dry_penalty_last_n must "
                             "be -1 or at least 0")
        if self.mirostat not in (0, 1, 2):
            raise ValueError("mirostat must be 0, 1 or 2")
        if not 0.0 <= self.adaptive_decay <= 0.99:
            raise ValueError("adaptive_decay must be in [0, 0.99]")
        if self.repetition_detection:
            big, small, count = self.repetition_detection
            if big < 0 or small < 0 or small > big or (big > 0 and count < 2):
                raise ValueError("repetition_detection: max_pattern_size and min_pattern_size must be at least 0 "
                                 "with min_pattern_size <= max_pattern_size, and min_count at least 2")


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
    penalized: its logits already have its penalties (a decode graph applied them, seventy.engine.penalties). state:
    the request's sampler state (mirostat, adaptive_p: seventy.engine.chain), kept from step to step."""

    params: SamplingParams
    prompt: list[int]
    output: list[int]
    generator: torch.Generator | None
    penalized: bool = False
    state: dict | None = None

    @property
    def key(self) -> int | None:
        """The key of keyed sampling (seventy.engine.noise): sampled rows with a seed; None for the others and for
        rows of llama.cpp's sampler chain (seventy.engine.chain), which draw from their seeded generator in every
        step, as sample() does."""
        p = self.params
        return key_of(p.seed) if p.seed is not None and p.temperature > 0 and not chain.uses_chain(p) else None

    @property
    def position(self) -> int:
        """The position of the row's next token in its sequence (prompt and output)."""
        return len(self.prompt) + len(self.output)


def host_only(p: SamplingParams) -> str | None:
    """Why a request's sampling takes the host path in every step (None: it does not): llama.cpp's sampler chain
    (seventy.engine.chain), llama.cpp's penalty window over the prompt and the output (penalty_last_n), vLLM's
    allowed_token_ids, bad_words and logprob_token_ids."""
    if chain.uses_chain(p):
        return "llama.cpp samplers"
    if p.penalty_last_n:
        return "repeat_last_n"
    if p.allowed_token_ids:
        return "allowed_token_ids"
    if p.bad_words:
        return "bad_words"
    if p.logprob_token_ids:
        return "logprob_token_ids"
    return None


def repeats(output: list[int], longest: int, shortest: int, count: int) -> bool:
    """vLLM's repetition_detection (check_sequence_repetition): whether the output ends with a pattern of shortest
    (0: 1) to longest tokens that repeats count times in a row."""
    shortest = max(shortest, 1)
    if longest <= 0 or count < 2 or shortest > longest:
        return False
    for size in range(shortest, longest + 1):
        if size * count > len(output):
            return False
        if all(output[-(size * m + n)] == output[-n] for n in range(1, size + 1) for m in range(1, count)):
            return True
    return False


def bad_word_bans(p: SamplingParams, output: list[int]) -> list[int]:
    """The tokens that would complete one of the request's bad words after its output (vLLM: the last token of a
    bad word whose other tokens end the output)."""
    out = []
    for word in p.bad_words:
        k = len(word) - 1
        if k <= len(output) and (k == 0 or list(output[-k:]) == list(word[:-1])):
            out.append(word[-1])
    return out


def prepare(logits: torch.Tensor, row: RowState) -> torch.Tensor:
    """A forced token (thinking budget: only that token stays possible), else the logit bias, vLLM's
    allowed_token_ids and bad_words of a row, in place."""
    p = row.params
    forced = forced_token(p, row.output)
    if forced is not None:
        logits.fill_(float("-inf"))
        logits[forced] = 0.0
        return logits
    for t, b in p.logit_bias:
        logits[t] += b
    if p.allowed_token_ids:
        keep = torch.full_like(logits, float("-inf"))
        ids = torch.tensor(p.allowed_token_ids, device=logits.device)
        keep[ids] = 0.0
        logits += keep
    for t in bad_word_bans(p, row.output):
        logits[t] = float("-inf")
    return logits


def penalize(logits: torch.Tensor, row: RowState) -> torch.Tensor:
    """The repetition, frequency and presence penalties of a row (vLLM's order) over its penalty window, in place;
    with penalty_last_n (llama.cpp's repeat_last_n) over the last tokens of the prompt and the output instead."""
    p = row.params
    if forced_token(p, row.output) is not None:
        return logits
    if p.penalty_last_n:
        return chain.penalties_llama(logits, p, list(row.prompt) + list(row.output))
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


def _apply_penalties(logits: torch.Tensor, row: RowState) -> torch.Tensor:
    """A forced token (thinking budget: only that token stays possible), else the logit bias and token masks
    (prepare), then the repetition, frequency and presence penalties of a row (penalize), in place."""
    if forced_token(row.params, row.output) is not None:
        return prepare(logits, row)
    return penalize(prepare(logits, row), row)


def ban_early_stops(logits: torch.Tensor, row: RowState, eos_ids: tuple[int, ...]) -> torch.Tensor:
    """min_tokens: the end tokens and the stop tokens get -inf while the output is shorter, in place."""
    p = row.params
    if len(row.output) < p.min_tokens:
        for t in (*eos_ids, *p.stop_token_ids):
            logits[t] = float("-inf")
    return logits


def chain_target(logits: torch.Tensor, row: RowState, eos_ids: tuple[int, ...]) -> chain.Target:
    """llama.cpp's chain of a row (seventy.engine.chain) on a copy of its FP32 logits: the bias and token masks and
    min_tokens first; a forced token is the only possible one."""
    x = ban_early_stops(prepare(logits.float().clone(), row), row, eos_ids)
    if forced_token(row.params, row.output) is not None:
        return chain.Target(torch.softmax(x, -1))
    return chain.target(x, row, penalize)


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


def row_kernels(x: torch.Tensor) -> bool:
    """Whether the log probabilities of FP32 logits x take the kernels of exp_sums and ops.topk (a CUDA tensor with
    unit column stride and the kernel library)."""
    if not x.is_cuda or x.dtype != torch.float32 or x.stride(1) != 1:
        return False
    from ..ops import kernels_available

    return kernels_available()


def exp_sums(x: torch.Tensor, big: torch.Tensor, parts: list[tuple[int, int]] | None = None) -> torch.Tensor:
    """FP32 [rows]: the sum of exp(x - big) over each row of FP32 logits x [rows, n], big FP32 [rows] (each row's
    largest value). With row_kernels(x): ops.vocab_chunk_sums and ops.vocab_row_stats, which add each row in an order
    that follows the row alone, so a row gets the same sum in a step of any number of rows and on every path (a
    plain step and a verify step of the same position, a step with or without CUDA graphs). PyTorch's sum takes its
    order from the shape of the whole tensor (a row's sum changed by 1 to 2 units in the last place between steps of
    1 and of 8 rows of 248,320 values). Else PyTorch's sum.

    parts: when x holds the logits of an LM head that tensor parallel ranks split by vocabulary, the [start, stop)
    of each rank's part in rank order. Then each part's sum against its own largest value, joined by part_sums, as
    spec.graph_logprobs computes them on the ranks: the sum of the whole row adds the values in another order, which
    changed it by 1 unit in the last place in 7, 17 and 9 of 48 rows of 131,072 values on 2, 3 and 4 ranks."""
    if parts is not None and len(parts) > 1:
        bigs = torch.stack([x[:, a:b].amax(-1) for a, b in parts])
        sums = torch.stack([exp_sums(x[:, a:b], part_big) for (a, b), part_big in zip(parts, bigs, strict=True)])
        return part_sums(bigs, sums, big)
    if not row_kernels(x):
        return (x - big[:, None]).exp_().sum(-1)
    from ..ops import kernels

    ones, zeros = torch.ones_like(big), torch.zeros_like(big)
    sums = kernels.vocab_chunk_sums(x, big, ones, zeros, LOGPROB_CHUNK)
    probe = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    return kernels.vocab_row_stats(sums, x, 0, probe, big, ones, zeros)[:, 0].contiguous()


def part_sums(bigs: torch.Tensor, sums: torch.Tensor, big: torch.Tensor) -> torch.Tensor:
    """FP32 [rows]: the sum of exp(x - big) over rows whose vocabulary is split in parts (big FP32 [rows]: each whole
    row's largest value), from each part's largest value bigs FP32 [parts, rows] and its exp_sums against that value
    sums FP32 [parts, rows]: each part's sum times exp(its largest value - big), added in part order."""
    scaled = sums * torch.exp(bigs - big[None])
    total = scaled[0]
    for part in scaled[1:]:
        total = total + part
    return total


LOGPROB_CHUNK = 1024
"""Vocabulary entries per chunk of exp_sums (the chunk of the whole-vocabulary sampling, spec.FULL_CHUNK)."""


def logprobs_of(logits: torch.Tensor, tokens: torch.Tensor, n: int, rows: int = 64,
                parts: list[tuple[int, int]] | None = None) -> list[TokenLogprobs]:
    """Raw log probabilities of `tokens` (one per row) and the top-n of each row, `rows` rows at a time (the
    temporaries are rows x vocabulary), on the device of tokens (logits may be in host memory). With row_kernels: the
    arithmetic of spec.graph_logprobs (each value less the row's largest, less the log of exp_sums; the top by
    ops.topk), so that the host path and the graphs give a row the same bits; else torch.log_softmax. parts: the
    vocabulary parts of the tensor parallel ranks (exp_sums), None on one GPU."""
    out = []
    for r0 in range(0, logits.shape[0], rows):
        x = logits[r0 : r0 + rows].to(tokens.device, non_blocking=True).float()
        tok = tokens[r0 : r0 + rows]
        if row_kernels(x):
            from ..ops import kernels

            big = x.amax(-1)
            log_total = torch.log(exp_sums(x, big, parts))
            chosen = (x.gather(1, tok[:, None])[:, 0] - big) - log_total
            rank = (x - big[:, None]).sub_(log_total[:, None]).gt_(chosen[:, None]).sum(-1) + 1
            top_v, top_i = kernels.topk(x, max(n, 1))
            top_v = (top_v - big[:, None]) - log_total[:, None]
        else:
            lp = torch.log_softmax(x, dim=-1)
            chosen = lp.gather(1, tok[:, None])[:, 0]
            rank = (lp > chosen[:, None]).sum(-1) + 1
            top_v, top_i = torch.topk(lp, max(n, 1), dim=-1)
        chosen_l, rank_l, tok_l = chosen.tolist(), rank.tolist(), tok.tolist()
        top_i_l, top_v_l = top_i[:, :n].tolist(), top_v[:, :n].tolist()
        for r in range(x.shape[0]):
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


def plain_row(row: RowState) -> bool:
    """Whether the logits of a row need no host work before its filters: no penalties left to apply, at least
    min_tokens out, no logit bias, no field of host_only and no forced token."""
    p = row.params
    if len(row.output) < p.min_tokens or p.logit_bias or host_only(p):
        return False
    return row.penalized or not (p.repetition_penalty != 1.0 or p.presence_penalty or p.frequency_penalty
                                 or forced_token(p, row.output) is not None)


def on_device(row: RowState) -> bool:
    """Whether sample_top can give a row's next token: plain_row, and greedy, a top_k of 1 .. KMAX, min_p alone
    (min_p_only) or top_p without top_k (top_p_only); for the last two, sample_top tells whether its top logits hold
    every kept token."""
    p = row.params
    return plain_row(row) and (p.temperature == 0 or 1 <= p.top_k <= KMAX or min_p_only(p) or top_p_only(p))


def whole_vocab_keyed(row: RowState) -> bool:
    """Whether a row takes the keyed token of the whole vocabulary with no filter: a seed and a temperature above 0
    (RowState.key), no top_k, top_p 1, min_p 0 and plain_row. For these rows the host path computes
    noise.pick_vocab of the scaled logits; sample_start computes the same token for all of them in one launch of
    kernels.keyed_vocab_best (keyed_whole_vocab)."""
    p = row.params
    return row.key is not None and p.top_k == 0 and p.top_p == 1.0 and p.min_p == 0.0 and plain_row(row)


def keyed_whole_vocab(logits: torch.Tensor, rows: list[RowState]) -> torch.Tensor:
    """The keyed tokens int64 [len(rows)] of whole_vocab_keyed rows from their CUDA FP32 logits [len(rows), vocab]:
    kernels.keyed_vocab_best with min_p 0. A token whose logit is so far below the top logit that its weight in FP32
    is 0 is skipped; the Gumbel number of a token is below 16.7 and above -2.9, so such a token cannot win, and the
    token is that of noise.pick_vocab over every finite logit."""
    from ..ops import kernels

    dev = logits.device
    n = len(rows)
    temp = torch.tensor([r.params.temperature for r in rows], dtype=torch.float32)
    keys = torch.tensor([[1, r.key, r.position] for r in rows], dtype=torch.long)
    x = logits.contiguous()
    _, tokens = kernels.keyed_vocab_best(x, 0, x.max(-1).values, temp.to(dev, non_blocking=True),
                                         torch.zeros(n, dtype=torch.float32, device=dev),
                                         keys.to(dev, non_blocking=True))
    return tokens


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
    last = torch.where(probs > 0, ranks, torch.zeros_like(ranks)).amax(-1)
    at = torch.minimum((cdf < u[:, None]).sum(-1), last)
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
    last = torch.searchsorted(cdf, cdf[-1:])
    return int(torch.minimum(torch.searchsorted(cdf, target, right=True), last))


def greedy_ids(logits: torch.Tensor) -> torch.Tensor:
    """The argmax of each row of logits [rows, vocab] (the smallest id of equal maxima). FP32 rows on a GPU use the
    top-k kernel (about 11 us for 130,000 tokens, torch.argmax takes about 39 us); other rows use torch.argmax."""
    if logits.is_cuda and logits.dtype == torch.float32 and logits.stride(-1) == 1:
        from ..ops import kernels, kernels_available

        if kernels_available():
            return kernels.topk(logits, 1)[1][:, 0]
    return logits.argmax(-1)


def sample(logits: torch.Tensor, rows: list[RowState], eos_ids: tuple[int, ...] = (),
           raw: torch.Tensor | None = None) -> tuple[list[int], list]:
    """The next token of each row, and its logprobs (None for rows that did not ask for them). The rows that
    on_device accepts take sample_top together (greedy ones only: the argmax), with one random number each from their
    generator (keyed rows: none, seventy.engine.noise); the others, and the min_p_only and top_p_only rows whose top
    logits do not hold every kept token, take the host path (penalties, min_tokens, any top_k) one at a time. raw:
    the logits of the logprobs, when logits have grammar masks (the logprobs are those of the model's own
    distribution); None: logits."""
    return sample_start(logits, rows, eos_ids, raw).finish()


def sample_start(logits: torch.Tensor, rows: list[RowState], eos_ids: tuple[int, ...] = (),
                 raw: torch.Tensor | None = None, keep: bool = False,
                 parts: list[tuple[int, int]] | None = None) -> Sampled:
    """sample() in two parts: this one queues the device work of the rows that on_device accepts and the copy of
    their tokens to pinned host memory; Sampled.finish waits for that copy only and gives what sample() gives. Work
    queued on the device after this call (the next part of a decode step) then runs while the host finishes.
    keep: that work can write logits or raw (a CUDA graph's output buffer): the rows that finish reads (the host
    path rows, the min_p_only and top_p_only rows, the logprobs rows) are copied first. The whole_vocab_keyed rows
    of CUDA FP32 logits take keyed_whole_vocab together with the kernel library, else the host path. parts: the
    vocabulary parts of the tensor parallel ranks for the logprobs (exp_sums), None on one GPU."""
    fast = [i for i, r in enumerate(rows) if on_device(r)]
    whole = []
    if logits.is_cuda and logits.dtype == torch.float32:
        from ..ops import kernels_available

        whole = [i for i, r in enumerate(rows) if whole_vocab_keyed(r)] if kernels_available() else []
    got = exact = event = whole_tokens = None
    copied = bool(whole)
    if whole:
        sel = logits if len(whole) == len(rows) else logits[torch.tensor(whole, device=logits.device)]
        whole_tokens = keyed_whole_vocab(sel, [rows[i] for i in whole])
        whole_tokens = torch.empty(whole_tokens.shape, dtype=whole_tokens.dtype,
                                   pin_memory=True).copy_(whole_tokens, non_blocking=True)
    if fast:
        sel = logits if len(fast) == len(rows) else logits[torch.tensor(fast, device=logits.device)]
        params = [rows[i].params for i in fast]
        if all(p.temperature == 0 for p in params):
            got = greedy_ids(sel)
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
        if got.is_cuda:
            copied = True
            got = torch.empty(got.shape, dtype=got.dtype, pin_memory=True).copy_(got, non_blocking=True)
            if exact is not None:
                exact = torch.empty(exact.shape, dtype=exact.dtype, pin_memory=True).copy_(exact, non_blocking=True)
    if copied:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(logits.device))
    want = [i for i, r in enumerate(rows) if r.params.logprobs is not None]
    kept = None
    if keep:
        on = set(fast) | set(whole)
        need = sorted(set(want) | {i for i, r in enumerate(rows)
                                   if i not in on or min_p_only(r.params) or top_p_only(r.params)})
        kept = {i: k for k, i in enumerate(need)}
        if need:
            index = torch.tensor(need, device=logits.device)
            logits = logits[index]
            raw = raw[index] if raw is not None else None
    return Sampled(rows, eos_ids, logits, raw, kept, fast, got, exact, event, want, whole, whole_tokens, parts)


@dataclass
class Sampled:
    """A sample_start call: finish gives its tokens and logprobs. kept: the row of logits (and raw) that holds each
    row that finish reads, when sample_start copied those rows (None: logits holds every row)."""

    rows: list[RowState]
    eos_ids: tuple[int, ...]
    logits: torch.Tensor
    raw: torch.Tensor | None
    kept: dict[int, int] | None
    fast: list[int]
    got: torch.Tensor | None
    exact: torch.Tensor | None
    event: torch.cuda.Event | None
    want: list[int]
    whole: list[int] = field(default_factory=list)
    """The rows of keyed_whole_vocab."""
    whole_tokens: torch.Tensor | None = None
    """Their tokens (int64, pinned host memory, ready after event)."""
    parts: list[tuple[int, int]] | None = None
    """The vocabulary parts of the tensor parallel ranks for the logprobs (exp_sums), None on one GPU."""

    def _row(self, i: int, raw: bool = False) -> torch.Tensor:
        """Row i of the logits (raw: of the logits of the logprobs)."""
        source = self.raw if raw and self.raw is not None else self.logits
        return source[i if self.kept is None else self.kept[i]]

    def finish(self) -> tuple[list[int], list]:
        """The next token of each row and its logprobs (as sample())."""
        rows, eos_ids = self.rows, self.eos_ids
        tokens = [0] * len(rows)
        done = set()
        if self.event is not None:
            self.event.synchronize()
        if self.whole:
            for i, t in zip(self.whole, self.whole_tokens.tolist(), strict=True):
                tokens[i] = t
                done.add(i)
        if self.fast:
            got = self.got.tolist()
            exact = self.exact.tolist() if self.exact is not None else [True] * len(self.fast)
            for i, t, ok in zip(self.fast, got, exact, strict=True):
                if ok:
                    tokens[i] = t
                    done.add(i)
        for i, row in enumerate(rows):
            if i in done:
                continue
            p = row.params
            if chain.uses_chain(p):
                t = chain_target(self._row(i), row, eos_ids)
                tokens[i] = draw_probs(t.probs, row.generator)
                t.take(tokens[i])
                continue
            x = self._row(i).clone()
            if not row.penalized:
                x = _apply_penalties(x, row)
            x = ban_early_stops(x, row, eos_ids)
            if p.temperature == 0:
                tokens[i] = int(x.argmax())
                continue
            if row.key is not None:
                tokens[i] = pick_vocab(_filter(scaled(x, p.temperature), p), row.key, row.position)
            else:
                tokens[i] = draw(_filter(x / p.temperature, p), row.generator)
        lps = [None] * len(rows)
        want = self.want
        if want:
            n = max(rows[i].params.logprobs for i in want)
            source = torch.stack([self._row(i, raw=True) for i in want])
            got = logprobs_of(source, torch.tensor([tokens[i] for i in want], device=source.device), n,
                              parts=self.parts)
            for i, lp in zip(want, got):
                lps[i] = chosen_top(lp, self._row(i, raw=True), rows[i].params, self.parts)
        return tokens, lps


def chosen_top(lp: TokenLogprobs, logits: torch.Tensor, p: SamplingParams,
               parts: list[tuple[int, int]] | None = None) -> TokenLogprobs:
    """A token's logprobs with the top list of the request: its top logprobs, or with vLLM's logprob_token_ids the
    log probabilities of those tokens, in their order (on the GPU with the arithmetic of logprobs_of; parts as
    there)."""
    if p.logprob_token_ids:
        ids = torch.tensor(p.logprob_token_ids, device=logits.device)
        x = logits.float().reshape(1, -1)
        if row_kernels(x):
            big = x.amax(-1)
            vals = (x[0, ids] - big) - torch.log(exp_sums(x, big, parts))
        else:
            vals = torch.log_softmax(x[0], dim=-1)[ids]
        lp.top = list(zip(p.logprob_token_ids, vals.tolist()))
    else:
        lp.top = lp.top[: p.logprobs]
    return lp


def draw_probs(probs: torch.Tensor, generator: torch.Generator | None) -> int:
    """A token drawn from probabilities (one row; zero for tokens that cannot come), by the inverse of the
    cumulative distribution at one uniform number of the generator."""
    cdf = torch.cumsum(probs.float(), dim=-1)
    u = float(torch.rand((), generator=generator))
    target = torch.full((1,), u, dtype=cdf.dtype, device=cdf.device) * cdf[-1:]
    i = int(torch.searchsorted(cdf, target, right=True).clamp(max=cdf.numel() - 1))
    while probs[i] <= 0 and i > 0:
        i -= 1
    return i
