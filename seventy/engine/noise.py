"""Random numbers keyed by a request's seed, the position of a token in its sequence and a token id.

A sampled request with a seed takes each token by the Gumbel-max rule with these numbers ("keyed" sampling): the
token at position P (its index in the sequence of prompt and output) is the kept token x with the largest
x's logit / temperature + g(seed, P, x), where g is a standard Gumbel number from a counter hash of (seed, P, x). That
is an exact draw from the row's distribution after its filters, and it depends on the seed, the position and the
logits only. It does not depend on how many numbers the request drew before, on the step that computes the token
(a step without drafts, a verify step of any number of rows, the host path), on the batch or on the drafter.

A verify step accepts a draft of a keyed row when the draft is the token that this rule gives at its position, and
then takes that token at the first other position. Thus the tokens are those of steps without drafts (drafter-
invariant speculative decoding: M. Daliri, C. Musco, A. T. Suresh, "Coupling without Communication and
Drafter-Invariant Speculative Decoding", 2024). Drafters that sample take their drafts with the same numbers over
their candidates, so that a draft is the target's token as often as possible.

The hash is the 32-bit finalizer of MurmurHash3 (Austin Appleby, public domain) on int64 tensors, with products
split so that no value passes 2^49: the same bits on the CPU and on CUDA. csrc/keyed.cuh has the same hash and Gumbel
numbers for the kernels (the logarithms in FP64, rounded to FP32 once).
"""

from __future__ import annotations

import torch

M32 = 0xFFFFFFFF
TOKEN_SALT = 0x9E3779B9
"""Added to the token id before its first mix, so that token 0 does not hash to 0."""
NO_KEY = 0
"""The key of rows that do not take keyed sampling (their keyed flag is off; the value is not read)."""


def key_of(seed: int) -> int:
    """The int64 key of a request seed: the seed modulo 2^64, as a signed 64-bit value."""
    s = int(seed) % 2**64
    return s - 2**64 if s >= 2**63 else s


def _mul(a: torch.Tensor, c: int) -> torch.Tensor:
    """(a * c) modulo 2^32 for int64 a in [0, 2^32) and a 32-bit constant c, without int64 overflow."""
    return ((a & 0xFFFF) * c + ((((a >> 16) * c) & 0xFFFF) << 16)) & M32


def _mix(h: torch.Tensor) -> torch.Tensor:
    """The MurmurHash3 32-bit finalizer of int64 h in [0, 2^32)."""
    h = h ^ (h >> 16)
    h = _mul(h, 0x85EBCA6B)
    h = h ^ (h >> 13)
    h = _mul(h, 0xC2B2AE35)
    return h ^ (h >> 16)


def uniform(key: torch.Tensor, position: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
    """FP32 uniform numbers in (0, 1) of int64 key, position and token (they broadcast): the odd multiples of
    2^-24, so 1 - u and u are never 0 or 1."""
    h = _mix(((token & M32) + TOKEN_SALT) & M32)
    h = _mix(h ^ (position & M32))
    h = _mix(h ^ (key & M32))
    h = _mix(h ^ ((key >> 32) & M32))
    return ((h >> 8) | 1).float() * 2.0**-24


def gumbel(key: torch.Tensor, position: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
    """FP32 standard Gumbel numbers -log(-log(u)) of uniform(key, position, token), computed in FP64."""
    return (-torch.log(-torch.log(uniform(key, position, token).double()))).float()


GUMBEL_MAX = 16.7
"""More than the largest Gumbel number (u = 1 - 2^-24 gives 16.64): a token whose score plus this does not pass the best
score cannot win (csrc/keyed.cuh skips its Gumbel number)."""


BIG_ID = 2**62
"""An id above every token id (the tie break of pick takes the smallest id)."""


def best(scores: torch.Tensor, ids: torch.Tensor, kept: torch.Tensor, key: torch.Tensor,
         position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(value, id) of the keyed token of each row: among the kept entries of scores [..., C] (logits divided by the
    temperature) with token ids ids [..., C], the largest score + gumbel(key, position, id) and its id (the smallest
    id of equal values). key, position: int64 [...]. A row without a kept finite entry gives (-inf, BIG_ID)."""
    g = gumbel(key[..., None], position[..., None], ids)
    s = torch.where(kept, scores + g, torch.full_like(scores, float("-inf")))
    top = s.max(-1, keepdim=True).values
    win = (s == top) & (s > float("-inf"))
    return top[..., 0], torch.where(win, ids, torch.full_like(ids, BIG_ID)).min(-1).values


def pick(scores: torch.Tensor, ids: torch.Tensor, kept: torch.Tensor, key: torch.Tensor,
         position: torch.Tensor) -> torch.Tensor:
    """The id of the keyed token of each row (best)."""
    return best(scores, ids, kept, key, position)[1]


def combine(values: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The id of the largest of values [parts, ...] (the smallest id of equal values; ids [parts, ...]): the keyed
    token over the vocabulary spans of tensor-parallel ranks."""
    top = values.max(0, keepdim=True).values
    win = (values == top) & (values > float("-inf"))
    return torch.where(win, ids, torch.full_like(ids, BIG_ID)).min(0).values


def pick_vocab(scores: torch.Tensor, key: int, position: int) -> int:
    """The keyed token of one row of scores [vocab] (logits divided by the temperature, -inf for dropped tokens)."""
    ids = torch.arange(scores.shape[-1], device=scores.device)
    k = torch.tensor(key, dtype=torch.long, device=scores.device)
    p = torch.tensor(position, dtype=torch.long, device=scores.device)
    return int(pick(scores, ids, scores > float("-inf"), k, p))


def draft_noise(ids: torch.Tensor, keys: torch.Tensor, accepted: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """FP32 Gumbel noise [B, N, C] of a drafter's candidates ids [B, N, C] after a speculative step: for keyed rows
    (keys int64 [B, 3] = (keyed flag, key, position of the token of the step's row 0)) the keyed numbers of the
    candidates, draft j at position + accepted + 1 + j (accepted int64 [B]: the step's accepted drafts, so the
    anchor sits at position + accepted); for the other rows -log(-log(u)) of their uniform numbers u [B, >= N, C]. On
    CUDA with the kernel library one launch (csrc/spec.cu)."""
    from ..ops import kernels_available

    b, n, c = ids.shape
    u = u[:, :n]
    if ids.is_cuda and kernels_available():
        from ..ops import kernels

        return kernels.draft_noise(ids, keys, accepted, u)
    pos = (keys[:, 2] + accepted + 1)[:, None, None] + torch.arange(n, device=ids.device)[None, :, None]
    keyed = gumbel(keys[:, 1, None, None], pos, ids)
    plain = -torch.log(-torch.log(u.float().clamp(1e-20, 1.0)))
    return torch.where((keys[:, 0] > 0)[:, None, None], keyed, plain)


def scaled(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """logits / temperature by a true FP32 division (a temperature tensor of one entry on the logits' device; a
    scalar divisor makes CUDA multiply by its reciprocal), as the device paths divide by their temperature rows."""
    return logits / torch.tensor([temperature], dtype=logits.dtype, device=logits.device)
