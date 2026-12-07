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
"""

from __future__ import annotations

import numpy as np
import torch

PEN_FIELDS = ("presence", "frequency", "repetition")
NEUTRAL = (0.0, 0.0, 1.0)


def has_penalty(params) -> bool:
    """Whether a request's sampling has a penalty that changes the logits."""
    return params.presence_penalty != 0.0 or params.frequency_penalty != 0.0 or params.repetition_penalty != 1.0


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

    def add(self, slots: torch.Tensor, tokens: torch.Tensor, count: torch.Tensor) -> None:
        """Add the first count[b] tokens of tokens[b] to the counts of slots[b] (CUDA-graph safe)."""
        k = tokens.shape[1]
        valid = torch.arange(k, device=tokens.device)[None, :] < count[:, None]
        cols = torch.where(valid, self.local(tokens), torch.full_like(tokens, self.width))
        flat = slots.long()[:, None] * (self.width + 1) + cols
        self.counts.view(-1).scatter_add_(0, flat.view(-1), valid.view(-1).int())

    def context(self, slots: torch.Tensor, tokens: torch.Tensor | None, rows_per_seq: int, presence: torch.Tensor,
                frequency: torch.Tensor, repetition: torch.Tensor) -> dict:
        """What Qwen35TextModel.penalize takes, for the rows of a step (static tensors of a graph)."""
        return {"state": self, "slots": slots, "tokens": tokens, "rows_per_seq": rows_per_seq, "presence": presence,
                "frequency": frequency, "repetition": repetition}


def apply(logits: torch.Tensor, ctx: dict) -> None:
    """The penalties of ctx on this rank's logits shard [rows, width], in place."""
    from ..ops import kernels

    s = ctx["state"]
    kernels.apply_penalties(logits, s.counts, s.prompt, ctx["slots"].int(), ctx["tokens"], ctx["rows_per_seq"],
                            s.lo, ctx["presence"], ctx["frequency"], ctx["repetition"])


def reference_penalties(logits: torch.Tensor, counts: torch.Tensor, prompt: torch.Tensor, slots: torch.Tensor,
                        tokens: torch.Tensor | None, rows_per_seq: int, lo: int, presence: torch.Tensor,
                        frequency: torch.Tensor, repetition: torch.Tensor) -> torch.Tensor:
    """seventy_apply_penalties in torch (a new tensor): row r is position r % rows_per_seq of sequence
    r // rows_per_seq, whose output is its slot's counts plus the drafts before the position."""
    out = logits.clone()
    rows, width = logits.shape
    for r in range(rows):
        b, j = divmod(r, rows_per_seq)
        p, f, rp = float(presence[b]), float(frequency[b]), float(repetition[b])
        if p == 0.0 and f == 0.0 and rp == 1.0:
            continue
        c = counts[int(slots[b]), :width].clone().long()
        if tokens is not None:
            for t in tokens[b, 1 : j + 1].tolist():
                if 0 <= t - lo < width:
                    c[t - lo] += 1
        x = out[r]
        if rp != 1.0:
            seen = (c > 0) | (prompt[int(slots[b]), :width] > 0)
            x[seen] = torch.where(x[seen] > 0, x[seen] / rp, x[seen] * rp)
        x -= f * c.float()
        x -= p * (c > 0).float()
    return out
