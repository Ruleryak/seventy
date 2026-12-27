"""Sampling penalties inside the CUDA graphs of decode steps and speculative steps.

The penalties are those of vLLM and the OpenAI API: repetition_penalty divides the positive logits (and multiplies the
negative ones) of the tokens of the prompt and the output; frequency_penalty subtracts its value once for each time a
token is in the output; presence_penalty subtracts its value from the tokens in the output. The host path applies
them in seventy.engine.sampling._apply_penalties; this module keeps what the graphs need on every rank.

Each rank keeps, for every state slot, the number of times each token of its vocabulary shard is in the output of the
sequence in the slot (int32 counts) and whether the token is in its prompt (uint8), plus one column that takes the
tokens of the other shards. The engine rebuilds a slot's rows from the request (rebuild) when the slot starts to hold
a sequence with penalties, or when steps outside the graphs added tokens; the graphs add their own tokens (add). The
model applies the penalties to its logits between the LM head and the top k (Qwen35TextModel.penalize).

Penalty window (SamplingParams.penalty_window, as llama.cpp's penalty_last_n): the penalties count only the last
tokens of the output. The slot's counts then hold the window; the host sends the tokens that leave it at each step
(leaving), which add takes out of the counts and the kernel takes out of the rows of a verify block.

Thinking budget (SamplingParams.thinking_budget): when a request's thinking reaches the budget without its end token,
the next tokens are the closing tokens (thinking_close). The rows that must take a closing token get logits that
allow only that token (forced, the same rule on the host and in the kernel).
"""

from __future__ import annotations

import numpy as np
import torch

PEN_FIELDS = ("presence", "frequency", "repetition")
NEUTRAL = (0.0, 0.0, 1.0)


CLOSE_MAX = 32
"""Most closing tokens of a thinking budget (the graphs' close inputs are this wide)."""
NO_FORCE = 1 << 30
"""force_off of a sequence that takes no forced token in a step."""
BIAS_SLOTS = 32
"""Most logit bias entries of a sequence in the graphs (the kernel's bias slots, csrc/penalties.cu)."""
BAN_SLOTS = 32
"""Most tokens that min_tokens bans in the graphs (the end tokens and the request's stop tokens)."""


def has_penalty(params) -> bool:
    """Whether a request's sampling has a penalty that changes the logits."""
    return params.presence_penalty != 0.0 or params.frequency_penalty != 0.0 or params.repetition_penalty != 1.0


def in_graph(params) -> bool:
    """Whether the graphs change a request's logits: a penalty or a thinking budget."""
    return has_penalty(params) or params.thinking_budget > 0


def windowed(params, output):
    """The output tokens that a request's penalties count: the last penalty_window of them, or all."""
    w = params.penalty_window
    return output[-w:] if w and len(output) > w else output


def forced_token(params, output) -> int | None:
    """The token that a request must take after output (the next closing token of its thinking budget), or None:
    the thinking reached thinking_budget tokens without the end token, and not all closing tokens are out yet."""
    n = params.thinking_budget
    if n <= 0:
        return None
    i = len(output) - n
    if not 0 <= i < len(params.thinking_close) or params.think_end in output[:n]:
        return None
    return params.thinking_close[i]


def thinking_closed(request) -> bool:
    """Whether a request's thinking ended by itself before its budget (its end token among the first
    thinking_budget output tokens); scans only the tokens that are new since the last call."""
    n = request.params.thinking_budget
    end = min(len(request.output), n)
    if not request.think_closed and request.think_scan < end:
        request.think_closed = request.params.think_end in request.output[request.think_scan : end]
        request.think_scan = end
    return request.think_closed


def force_inputs(request) -> tuple[int, tuple[int, ...], int]:
    """(force_off, close, think_end) of a request for a step whose first row predicts output token len(output): the
    row that takes close[0] (NO_FORCE: none)."""
    p = request.params
    if p.thinking_budget <= 0 or thinking_closed(request):
        return NO_FORCE, (), -1
    off = p.thinking_budget - len(request.output)
    if off <= -len(p.thinking_close):
        return NO_FORCE, (), -1
    return off, tuple(p.thinking_close), p.think_end


def leaving_tokens(params, tokens, length: int, count: int) -> list[int]:
    """The tokens that leave a request's penalty window while count tokens join after the first length of tokens
    (its output, then its drafts): tokens[length - window + i] for i < count (-1 before the start, or without a
    window)."""
    w = params.penalty_window
    if not w:
        return [-1] * count
    return [tokens[k] if 0 <= (k := length - w + i) < len(tokens) else -1 for i in range(count)]


def values(params) -> tuple[float, float, float]:
    """(presence, frequency, repetition) of a request's sampling."""
    return float(params.presence_penalty), float(params.frequency_penalty), float(params.repetition_penalty)


def prompt_ids(request) -> np.ndarray | None:
    """The prompt tokens that a slot's flags need: all of them with a repetition penalty, else none."""
    return np.asarray(request.prompt, dtype=np.int32) if request.params.repetition_penalty != 1.0 else None


class SlotPenalties:
    """The counts and prompt flags of every state slot (slots rows, scratch slot included) for this rank's vocabulary
    shard [lo, hi)."""

    def __init__(self, slots: int, vocab_span: tuple[int, int], device):
        self.lo, hi = vocab_span
        self.width = hi - self.lo
        self.counts = torch.zeros(slots, self.width + 1, dtype=torch.int32, device=device)
        self.prompt = torch.zeros(slots, self.width + 1, dtype=torch.uint8, device=device)
        self.device = device

    def local(self, ids: torch.Tensor) -> torch.Tensor:
        """Column of each token id: its place in the shard, or the extra column for tokens of other shards."""
        t = ids - self.lo
        return torch.where((t >= 0) & (t < self.width), t, torch.full_like(t, self.width))

    def rebuild(self, slot: int, prompt: np.ndarray | None, output: np.ndarray) -> None:
        """Set a slot's rows from a sequence: the counts of its output tokens and the flags of its prompt tokens
        (prompt None: no flags, for sequences without a repetition penalty)."""
        self.counts[slot].zero_()
        self.prompt[slot].zero_()
        if len(output):
            ids = self.local(torch.from_numpy(np.asarray(output, dtype=np.int64)).to(self.device))
            self.counts[slot].index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        if prompt is not None and len(prompt):
            ids = self.local(torch.from_numpy(np.asarray(prompt, dtype=np.int64)).to(self.device))
            self.prompt[slot][ids] = 1

    def add(self, slots: torch.Tensor, tokens: torch.Tensor, count: torch.Tensor,
            leaving: torch.Tensor | None = None) -> None:
        """Add the first count[b] tokens of tokens[b] to the counts of slots[b], and take the first count[b] tokens
        of leaving[b] (the tokens that leave a penalty window; -1: none) out of them (CUDA-graph safe; on the GPU in
        one launch, seventy.ops.penalty_counts, else in PyTorch)."""
        if (self.counts.is_cuda and tokens.dtype == torch.int64 and tokens.stride(-1) == 1
                and (leaving is None or (leaving.dtype == torch.int64 and leaving.stride(-1) == 1))):
            from ..ops.penalty_counts import penalty_counts

            penalty_counts(self.counts, slots, tokens, count, leaving, self.lo, self.width)
            return
        k = tokens.shape[1]
        valid = torch.arange(k, device=tokens.device)[None, :] < count[:, None]
        cols = torch.where(valid, self.local(tokens), torch.full_like(tokens, self.width))
        flat = slots.long()[:, None] * (self.width + 1) + cols
        self.counts.view(-1).scatter_add_(0, flat.view(-1), valid.view(-1).int())
        if leaving is not None:
            gone = (torch.arange(leaving.shape[1], device=leaving.device)[None, :] < count[:, None]) & (leaving >= 0)
            cols = torch.where(gone, self.local(leaving), torch.full_like(leaving, self.width))
            flat = slots.long()[:, None] * (self.width + 1) + cols
            self.counts.view(-1).scatter_add_(0, flat.view(-1), -gone.view(-1).int())

    def context(self, slots: torch.Tensor, tokens: torch.Tensor | None, rows_per_seq: int, presence: torch.Tensor,
                frequency: torch.Tensor, repetition: torch.Tensor, leaving: torch.Tensor | None = None,
                force: tuple[torch.Tensor, ...] | None = None,
                mask: tuple[torch.Tensor, torch.Tensor] | None = None, wait=None,
                bias: tuple[torch.Tensor, torch.Tensor] | None = None,
                ban: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict:
        """What Qwen35TextModel.penalize takes, for the rows of a step (static tensors of a graph). leaving: the
        tokens that leave each sequence's window before each row; force: (force_off, close, close_len, think_end);
        mask: (mask words, mask row of each logits row) of the grammars (seventy.engine.constrain); wait: (MaskBoard,
        the step's number int64 [1] on the GPU) or None: the penalties first wait until the host has written the
        masks of the step (MaskBoard.wait); bias: (tokens, values) of the logit bias slots of each sequence; ban:
        (tokens, rows) of min_tokens (kernels.apply_penalties)."""
        return {"state": self, "slots": slots, "tokens": tokens, "rows_per_seq": rows_per_seq, "presence": presence,
                "frequency": frequency, "repetition": repetition, "leaving": leaving, "force": force, "mask": mask,
                "wait": wait, "bias": bias, "ban": ban}


def apply(logits: torch.Tensor, ctx: dict) -> None:
    """The penalties of ctx on this rank's logits shard [rows, width], in place."""
    from ..ops import kernels

    s = ctx["state"]
    if ctx.get("wait") is not None:
        board, want = ctx["wait"]
        board.wait(want)
    kernels.apply_penalties(logits, s.counts, s.prompt, ctx["slots"].int(), ctx["tokens"], ctx["rows_per_seq"],
                            s.lo, ctx["presence"], ctx["frequency"], ctx["repetition"], ctx.get("leaving"),
                            ctx.get("force"), ctx.get("mask"), ctx.get("bias"), ctx.get("ban"))


def reference_penalties(logits: torch.Tensor, counts: torch.Tensor, prompt: torch.Tensor, slots: torch.Tensor,
                        tokens: torch.Tensor | None, rows_per_seq: int, lo: int, presence: torch.Tensor,
                        frequency: torch.Tensor, repetition: torch.Tensor, leaving: torch.Tensor | None = None,
                        force: tuple[torch.Tensor, ...] | None = None,
                        mask: tuple[torch.Tensor, torch.Tensor] | None = None,
                        bias: tuple[torch.Tensor, torch.Tensor] | None = None,
                        ban: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """seventy_apply_penalties in torch (a new tensor): row r is position r % rows_per_seq of sequence
    r // rows_per_seq, whose output is its slot's counts plus the drafts before the position, less the tokens that
    leave its window (leaving); force: the rows that take a forced token; mask: (mask words, mask row of each row) of
    the grammars, applied after the penalties to the rows without a forced token; bias: (tokens, values) of each
    sequence's logit bias slots (-1: empty), added in slot order before the penalties to the rows without a forced
    token; ban: (tokens, rows) of min_tokens, -inf for the tokens of ban[0][b] on the first ban[1][b] rows of
    sequence b, after everything else (the host's ban_early_stops)."""
    out = logits.clone()
    rows, width = logits.shape
    if mask is not None:
        from .constrain import unpack

        bits, mask_row = mask
        keep = unpack(bits, lo + width)[:, lo:]
    for r in range(rows):
        refuse = None
        if mask is not None and int(mask_row[r]) >= 0:
            refuse = ~keep[int(mask_row[r])]
        b, j = divmod(r, rows_per_seq)
        if force is not None:
            off, close, close_len, think_end = (int(force[0][b]), force[1][b], int(force[2][b]), int(force[3][b]))
            if 0 <= j - off < close_len:
                own = tokens[b].tolist() if tokens is not None else []
                closed = any(i - 1 < off and own[i] == think_end for i in range(1, j + 1))
                if not closed:
                    t = int(close[j - off]) - lo
                    out[r] = float("-inf")
                    if 0 <= t < width:
                        out[r, t] = 0.0
                    continue
        if bias is not None:
            for t, v in zip(bias[0][b].tolist(), bias[1][b].tolist()):
                if t >= 0 and 0 <= t - lo < width:
                    out[r, t - lo] += v
        p, f, rp = float(presence[b]), float(frequency[b]), float(repetition[b])
        if p == 0.0 and f == 0.0 and rp == 1.0:
            if refuse is not None:
                out[r] = out[r].masked_fill(refuse, float("-inf"))
            continue
        c = counts[int(slots[b]), :width].clone().long()
        if tokens is not None:
            for t in tokens[b, 1 : j + 1].tolist():
                if 0 <= t - lo < width:
                    c[t - lo] += 1
        if leaving is not None:
            for t in leaving[b, :j].tolist():
                if t >= 0 and 0 <= t - lo < width:
                    c[t - lo] -= 1
        x = out[r]
        if rp != 1.0:
            seen = (c > 0) | (prompt[int(slots[b]), :width] > 0)
            x[seen] = torch.where(x[seen] > 0, x[seen] / rp, x[seen] * rp)
        x -= f * c.float()
        x -= p * (c > 0).float()
        if refuse is not None:
            x.masked_fill_(refuse, float("-inf"))
    if ban is not None:
        for r in range(rows):
            b, j = divmod(r, rows_per_seq)
            if j < int(ban[1][b]):
                for t in ban[0][b].tolist():
                    if t >= 0 and 0 <= t - lo < width:
                        out[r, t - lo] = float("-inf")
    return out
