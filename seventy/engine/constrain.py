"""Constrained decoding: the tokens of a reply follow a grammar, applied as a token mask before sampling.

The API process turns response_format and tool_choice into a Constraint (seventy.api.grammars): a grammar of the
reply in the Lark syntax of llguidance (JSON schemas inline, control tokens by id). The engine compiles it into a
matcher for the request (llguidance, MIT, Copyright Microsoft Corporation; the grammar engine of vLLM, SGLang and
llama.cpp's --llguidance option). Before a step, the matcher gives the tokens that may come next as a bit mask of the
vocabulary; the logits of every other token become -inf before the sampler sees them, so greedy, sampled, keyed and
rejection-sampled tokens all follow the grammar. After the step, the matcher takes the tokens that the reply kept.

Speculative steps verify a token and its drafts in one step. Row j predicts the token after the drafts before it, so
it takes the mask of the matcher after those drafts (masks: the matcher takes the drafts and gives them back). A draft
that the grammar refuses gets probability zero in its row: the acceptance stops there, which cuts the draft at the
first token that breaks the grammar. The rows after it take no mask (no token of them is used).

A grammar covers the whole reply, the reasoning included (the grammars let it be any text up to its end tag), or,
with triggers (tool_choice "auto"), only the part from the first trigger token on (the start of a tool call, as the
lazy grammars of llama.cpp): the tokens before it are free. With `after`, the triggers count only after one of those
tokens (the end of the reasoning). Free tokens take no mask and cost nothing.

Requests without a constraint take none of this: the engine asks nothing of them, and the speculative graphs read one
row index (-1) per row (seventy.engine.penalties).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

GRAMMAR, FREE, WAIT = "grammar", "free", "wait"


@dataclass(frozen=True)
class Constraint:
    """The grammar of a request's reply (module docstring). grammar: llguidance Lark text. triggers: token ids that
    start the grammar (the grammar takes the trigger as its first token); empty: the grammar starts with the reply.
    after: token ids after which the triggers count (empty: from the start of the reply)."""

    grammar: str
    triggers: tuple[int, ...] = ()
    after: tuple[int, ...] = ()

    @staticmethod
    def of(value) -> "Constraint | None":
        """A Constraint from itself, its fields as a dict (the engine process gets the sampling parameters as a dict),
        or None."""
        if value is None or isinstance(value, Constraint):
            return value
        if isinstance(value, dict):
            return Constraint(str(value["grammar"]), tuple(value.get("triggers") or ()),
                              tuple(value.get("after") or ()))
        raise ValueError(f"a constraint must be a Constraint or a dict, not {type(value).__name__}")


def _llguidance():
    try:
        import llguidance
    except ImportError as e:
        raise ValueError("constrained decoding needs the llguidance package (pip install llguidance)") from e
    return llguidance


def available() -> bool:
    """Whether the llguidance package can be imported."""
    try:
        _llguidance()
    except ValueError:
        return False
    return True


def check_grammar(grammar: str) -> None:
    """Raise ValueError with llguidance's message when the grammar text is not a valid grammar."""
    llg = _llguidance()
    error, messages = llg.LLMatcher.validate_grammar_with_warnings(grammar)
    if error:
        raise ValueError(f"the reply grammar cannot be used: {messages[0] if messages else 'unknown error'}")


class TekkenTokens:
    """The interface of llguidance.TokenizerWrapper over seventy's Tekken tokenizer (seventy.api.tekken): the bytes
    of every token id (control tokens are special), the end token, and encoding."""

    def __init__(self, tok, width: int, eos: int):
        self.tok = tok
        self.eos_token_id = eos
        self.bos_token_id = tok.bos_id
        self.special_token_ids = list(range(tok.num_special))
        self.tokens = [tok.special_texts[i].encode() for i in range(tok.num_special)]
        self.tokens += [tok.decode_bytes(i) for i in range(tok.num_special, tok.vocab_size)]
        self.tokens += [b""] * max(0, width - len(self.tokens))

    def __call__(self, text) -> list[int]:
        """The token ids of a text (str or UTF-8 bytes)."""
        return self.tok.ids(text.decode("utf-8", errors="replace") if isinstance(text, bytes) else text)


class Vocabulary:
    """The llguidance tokenizer of a model (built once, when the first constrained request comes) and the mask width.
    width: the number of logits of a row (the model's vocabulary with its padding); eos: the end tokens, which the
    grammars allow when they are complete."""

    def __init__(self, model_path: str | Path, tokenizer_file: str | Path, width: int, eos: tuple[int, ...]):
        llg = _llguidance()
        self.width = width
        self.words = (width + 31) // 32
        self.eos = tuple(eos)
        path = Path(tokenizer_file)
        if path.name == "tekken.json":
            from ..api.tekken import Tekken

            wrapper = llg.TokenizerWrapper(TekkenTokens(Tekken(path), width, self.eos[0]))
            self.tok = llg.LLTokenizer(wrapper, n_vocab=width, eos_token=list(self.eos))
        else:
            self.tok = llg.LLTokenizer(path.read_text(encoding="utf-8"), n_vocab=width, eos_token=list(self.eos))
        if self.tok.vocab_size != width:
            raise ValueError(f"the tokenizer has {self.tok.vocab_size} tokens, the model {width} logits")

    def matcher(self, grammar: str):
        """A new llguidance matcher of the grammar (ValueError with llguidance's message when it cannot be used)."""
        llg = _llguidance()
        m = llg.LLMatcher(self.tok, grammar, log_level=0)
        if m.is_error():
            raise ValueError(f"the reply grammar cannot be used: {m.get_error()}")
        return m


def allowed(bits: np.ndarray, token: int) -> bool:
    """Whether a mask row (int32 words, bit t % 32 of word t // 32) allows token."""
    return bool((int(bits[token >> 5]) >> (token & 31)) & 1)


class Grammars:
    """The engine's grammar work: the Vocabulary (built when the first constrained request comes) and the matchers
    of the requests, compiled on worker threads (llguidance drops the GIL), so that the steps go on meanwhile; a
    request waits for its matcher at its first mask. width, eos: as Vocabulary."""

    def __init__(self, model_path: str | Path, tokenizer_file: str | Path, width: int, eos: tuple[int, ...],
                 threads: int = 2):
        from concurrent.futures import ThreadPoolExecutor

        self.width = width
        self.words = (width + 31) // 32
        self.eos = tuple(eos)
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix="seventy-grammar")
        self.vocab = self.pool.submit(Vocabulary, model_path, tokenizer_file, width, eos)

    def compile(self, grammar: str):
        """A future of the matcher of a grammar."""
        return self.pool.submit(lambda: self.vocab.result().matcher(grammar))


class Constrained:
    """The matcher of one request and where its reply is: in the grammar (GRAMMAR), before a trigger (FREE), or
    before the end of the reasoning that the triggers wait for (WAIT). matcher: the llguidance matcher, or a future of
    it (Grammars.compile); eos: the end tokens of the model (those of the Vocabulary)."""

    def __init__(self, constraint: Constraint, matcher, eos: tuple[int, ...]):
        self.constraint = constraint
        self._m = matcher
        self.eos = frozenset(int(t) for t in eos)
        self.state = GRAMMAR if not constraint.triggers else (WAIT if constraint.after else FREE)
        self.failed: str | None = None

    @property
    def m(self):
        """The matcher (waits for its compilation). A grammar that cannot be compiled stops the masks of the request
        (failed); the reply check of the API reports the reply then."""
        if hasattr(self._m, "result"):
            try:
                self._m = self._m.result()
            except Exception as e:
                self._m = None
                self._fail(f"the reply grammar cannot be used: {e}")
        return self._m

    def _fail(self, reason: str) -> None:
        self.failed = reason
        print(f"seventy: constrained decoding stopped for a request: {reason}", file=sys.stderr, flush=True)

    def _next(self, state: str, token: int) -> str:
        """The state after a token in a free state."""
        c = self.constraint
        if state == WAIT and token in c.after:
            return FREE
        if state == FREE and token in c.triggers:
            return GRAMMAR
        return state

    def needs(self, drafts: list[int]) -> bool:
        """Whether a row of a step with these drafts may take a mask: the reply is in the grammar, or a draft can
        start it."""
        if self.failed is not None:
            return False
        state = self.state
        for t in drafts:
            if state == GRAMMAR:
                break
            state = self._next(state, int(t))
        return state == GRAMMAR

    def masks(self, drafts: list[int], out: np.ndarray) -> list[bool]:
        """The masks of the rows of a step: row j (0 .. len(drafts)) predicts the token after drafts[:j]. Fills
        out[j] (int32 [rows, words]) for the rows that take a mask and returns, for each row, whether it takes one.
        At the first draft that the grammar refuses, the rows after it take none. An end token among the drafts also
        ends the masks: the reply ends there, and the matcher does not take it (llguidance keeps no history entry for
        an end token, so a rollback that counts it would take back one more token of the reply). The matcher ends
        where it started."""
        rows = [False] * (len(drafts) + 1)
        if not self.needs(drafts) or self.m is None:
            return rows
        state, taken = self.state, 0
        try:
            for j in range(len(drafts) + 1):
                if state == GRAMMAR:
                    self.m.unsafe_compute_mask_ptr(out[j].ctypes.data, out.shape[1] * 4)
                    rows[j] = True
                if j == len(drafts):
                    break
                t = int(drafts[j])
                if t in self.eos:
                    break
                if state == GRAMMAR:
                    if not allowed(out[j], t) or not self.m.consume_token(t):
                        break
                    taken += 1
                else:
                    state = self._next(state, t)
                    if state == GRAMMAR:
                        if self.m.validate_tokens([t]) != 1 or not self.m.consume_token(t):
                            break
                        taken += 1
        finally:
            if taken and not self.m.rollback(taken):
                self._fail(f"the matcher could not take back {taken} drafts: {self.m.get_error()}")
        return rows

    def advance(self, tokens: list[int]) -> None:
        """Take the tokens that the reply kept. A token that the grammar refuses (it cannot come from a masked row)
        stops the masks of the request; the reply check of the API reports the reply then."""
        if self.failed is not None:
            return
        for t in tokens:
            t = int(t)
            if self.state != GRAMMAR:
                self.state = self._next(self.state, t)
                if self.state != GRAMMAR:
                    continue
            m = self.m
            if m is None or m.is_stopped():
                return
            if m.validate_tokens([t]) != 1 or not m.consume_token(t):
                self._fail(f"token {t} breaks the reply grammar ({m.get_error() or 'not allowed'})")
                return


def unpack(bits: torch.Tensor, width: int) -> torch.Tensor:
    """The bool mask [rows, width] of int32 mask words [rows, words] (bit t % 32 of word t // 32 allows token t)."""
    shifts = torch.arange(32, dtype=torch.int32, device=bits.device)
    return ((bits[:, :, None] >> shifts) & 1).bool().reshape(bits.shape[0], -1)[:, :width]


@torch.inference_mode()
def apply_masks(logits: torch.Tensor, rows: list[int], bits: np.ndarray) -> None:
    """Set the logits of the tokens that the masks refuse to -inf, in place: logits[rows[i]] takes bits[i] (int32
    mask words). For the steps outside the speculative graphs (the sampler on the host side): FP32 rows on the GPU
    take one kernel (seventy.ops.kernels.apply_token_mask), other rows PyTorch. The forward passes give inference
    tensors (torch.inference_mode), and torch refuses in-place writes to them outside that mode: the writes run in
    it."""
    if not rows:
        return
    mask = torch.from_numpy(np.ascontiguousarray(bits[: len(rows)])).to(logits.device, non_blocking=True)
    if logits.is_cuda and logits.dtype == torch.float32 and logits.stride(-1) == 1:
        from ..ops import kernels, kernels_available

        if kernels_available():
            index = np.full(logits.shape[0], -1, dtype=np.int32)
            index[rows] = np.arange(len(rows), dtype=np.int32)
            kernels.apply_token_mask(logits, mask, torch.from_numpy(index).to(logits.device, non_blocking=True))
            return
    keep = unpack(mask, logits.shape[-1])
    index = torch.tensor(rows, dtype=torch.long, device=logits.device)
    logits[index] = logits[index].masked_fill(~keep, float("-inf"))


def grammar_json(value) -> str:
    """A JSON value as grammar text (Lark string literals and %json bodies take JSON)."""
    return json.dumps(value, ensure_ascii=False)
