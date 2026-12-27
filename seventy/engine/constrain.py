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
tokens (the end of the reasoning). With `pause`, a token of it starts reasoning that the reply opens itself, in which
the triggers do not count up to a token of `resume` (with `pause_lead`, only as the first token of the reply that is
not white space). Free tokens take no mask and cost nothing.

Text triggers (patterns: llama.cpp's lazy grammars with trigger words and patterns, common/sampling.cpp and
src/llama-grammar.cpp, MIT, Copyright the ggml authors): the free part keeps the bytes of its tokens (the text of a
control token included); after each token, a pattern that is found in them (a word or a pattern anywhere, a full
pattern over all of them) starts the grammar at its first non-empty group, else at the match. The matcher then takes
the text from there (as the tokens of the tokenizer) and the grammar applies from the next token on: the token that
completes the trigger takes no mask (as in llama.cpp, where the text before the trigger is free too). A drafted token
can complete a trigger: the rows after it take the masks of the grammar.

The speculative graphs take their masks from a MaskBoard: the host computes them while the GPUs run the step's
forward pass, and every rank reads them from mapped host memory.

Requests without a constraint take none of this: the engine asks nothing of them, and the speculative graphs read one
row index (-1) per row and one step number (0: no wait) per step (seventy.engine.penalties).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

GRAMMAR, FREE, WAIT, LEAD = "grammar", "free", "wait", "lead"


@dataclass(frozen=True)
class Constraint:
    """The grammar of a request's reply (module docstring). grammar: llguidance Lark text. triggers: token ids that
    start the grammar (the grammar takes the trigger as its first token); empty: the grammar starts with the reply.
    after: token ids after which the triggers count (empty: from the start of the reply). texts: the free-text
    string parameters of XML calls (Qwen format) for the mask cache of TextValues: (call tag id, call end tag id,
    ((function name, (parameter names, ...)), ...)); empty: none. patterns: text triggers, (regular expression, full)
    each: full patterns must match all the bytes of the free part, the others anywhere in them (Python re over
    bytes); with triggers or patterns, the grammar starts at the first of them. pause: token ids that start reasoning
    in the free part (the reply opens it itself), in which the triggers do not count up to a token of resume;
    pause_lead: a pause token counts only before the first token of the reply that is not white space."""

    grammar: str
    triggers: tuple[int, ...] = ()
    after: tuple[int, ...] = ()
    texts: tuple = ()
    patterns: tuple[tuple[str, bool], ...] = ()
    pause: tuple[int, ...] = ()
    resume: tuple[int, ...] = ()
    pause_lead: bool = False

    @staticmethod
    def of(value) -> "Constraint | None":
        """A Constraint from itself, its fields as a dict (the engine process gets the sampling parameters as a dict),
        or None."""
        if value is None or isinstance(value, Constraint):
            return value
        if isinstance(value, dict):
            texts = value.get("texts") or ()
            if texts:
                call, end, funcs = texts
                texts = (int(call), int(end), tuple((str(f), tuple(str(p) for p in ps)) for f, ps in funcs))
            patterns = tuple((str(p), bool(full)) for p, full in value.get("patterns") or ())
            return Constraint(str(value["grammar"]), tuple(value.get("triggers") or ()),
                              tuple(value.get("after") or ()), texts, patterns, tuple(value.get("pause") or ()),
                              tuple(value.get("resume") or ()), bool(value.get("pause_lead")))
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


VALUE_CLOSE = b"\n</parameter>\n"
"""The end of a parameter value of the Qwen XML calls (seventy.api.grammars.PARAM_CLOSE)."""
VALUE_TAG = b"</parameter>"
"""The end tag that a free-text value may not hold (seventy.api.grammars.Builder.string_value)."""
OUT, CALL, TEXT, PARAM = range(4)


def _kmp(pattern: bytes) -> list[list[int]]:
    """The transitions of the string-matching automaton of pattern: [state][byte] -> the length of the longest
    suffix of the text that is a prefix of pattern (state len(pattern): matched)."""
    fail = [0] * (len(pattern) + 1)
    for i in range(1, len(pattern)):
        k = fail[i]
        while k and pattern[i] != pattern[k]:
            k = fail[k]
        fail[i + 1] = k + 1 if pattern[i] == pattern[k] else 0
    table = []
    for state in range(len(pattern) + 1):
        row = []
        for byte in range(256):
            k = state if state < len(pattern) else fail[state]
            while k and pattern[k] != byte:
                k = fail[k]
            row.append(k + 1 if pattern[k] == byte else 0)
        table.append(row)
    return table


_CLOSE_STEPS, _TAG_STEPS = _kmp(VALUE_CLOSE), _kmp(VALUE_TAG)


def _utf8_length(lead: int) -> int:
    """The bytes of a UTF-8 character with this lead byte (0xC0 and above)."""
    return 2 if lead < 0xE0 else (3 if lead < 0xF0 else 4)


class TextValues:
    """Where a reply is in the free-text string values of its XML calls (Qwen format), from the bytes of its tokens.
    Inside such a value the grammar (seventy.api.grammars.Builder.string_value) is one lexeme, any text without the
    end tag up to the first VALUE_CLOSE; the parser does not move until the lexeme ends. So the llguidance mask of a
    row in the value is a function of the lexeme's automaton state: (c, t, pend), the longest suffix of the value's
    bytes that is a prefix of VALUE_CLOSE and of VALUE_TAG, and the bytes of an incomplete UTF-8 character at its end
    (the text is UTF-8: a lead byte allows only continuation bytes). The key (value number, c, t, pend) names the
    mask; the rows of one value come back to a few keys, and llguidance takes about 3 ms for most rows of a value (a
    walk of the vocabulary trie that it does not keep). The masks of a value then come from Constrained's cache.

    A state is a tuple (mode, function, line, c, t, value, pend): mode OUT (no call), CALL (the structure of a call),
    TEXT (a free-text value: its lexeme starts right after the parameter head "<parameter=NAME>", the line break
    after the head included), PARAM (another parameter value: JSON or enum strings, which hold no VALUE_CLOSE); line:
    the bytes of the call's current line up to the ">" of a head. texts: Constraint.texts; token_bytes(token): its
    bytes (special tokens: None)."""

    def __init__(self, texts: tuple, token_bytes):
        self.call, self.end, funcs = texts
        self.free = {name.encode(): {p.encode() for p in params} for name, params in funcs}
        self.token_bytes = token_bytes
        self.start = (OUT, b"", b"", 0, 0, 0, b"")
        self.steps: dict = {}
        """(c, t, pend, token) -> (c, t, pend) after a token that stays inside a free-text value (the byte loop of
        feed once per key: the tokens of a value repeat)."""

    def feed(self, state: tuple, token: int) -> tuple:
        """The state after one token. The call tag starts a call; any other special token (the call end tag, the
        reasoning's end tag) ends it."""
        mode, func, line, c, t, value, pend = state
        if token == self.call:
            return CALL, b"", b"", 0, 0, value, b""
        if mode == OUT:
            return state
        if mode == TEXT:
            step = self.steps.get((c, t, pend, token))
            if step is not None:
                return TEXT, func, line, step[0], step[1], value, step[2]
        data = self.token_bytes(token)
        if data is None:
            return OUT, b"", b"", 0, 0, value, b""
        key = (c, t, pend, token) if mode == TEXT else None
        for byte in data:
            if mode == TEXT:
                c, t = _CLOSE_STEPS[c][byte], _TAG_STEPS[t][byte]
                if pend:
                    pend = b"" if len(pend) + 1 == _utf8_length(pend[0]) else pend + bytes((byte,))
                elif byte >= 0xC0:
                    pend = bytes((byte,))
                if c == len(VALUE_CLOSE):
                    mode, line, c, t, key = CALL, b"", 0, 0, None
            elif mode == PARAM:
                c = _CLOSE_STEPS[c][byte]
                if c == len(VALUE_CLOSE):
                    mode, line, c = CALL, b"", 0
            elif byte == 10:
                line = b""
            else:
                line = line + bytes((byte,)) if len(line) < 1024 else line
                if byte != 62:
                    continue
                if line.startswith(b"<function="):
                    func = line[10:-1]
                elif line.startswith(b"<parameter="):
                    if line[11:-1] in self.free.get(func, ()):
                        mode, value, c, t, pend = TEXT, value + 1, 0, 0, b""
                    else:
                        mode, c = PARAM, 0
        if key is not None and mode == TEXT:
            self.steps[key] = (c, t, pend)
        return mode, func, line, c, t, value, pend

    @staticmethod
    def key(state: tuple) -> tuple | None:
        """The key of the mask of a row in this state (inside a free-text value), else None."""
        return (state[5], state[3], state[4], state[6]) if state[0] == TEXT else None


class TextTriggers:
    """The text triggers of a Constraint (patterns), compiled. A pattern that is not full and has a bounded width
    is searched only where a match can end in the new bytes; the others over all the bytes (as llama.cpp)."""

    def __init__(self, patterns: tuple[tuple[str, bool], ...]):
        import re

        self.items = []
        for source, full in patterns:
            try:
                rx = re.compile(source.encode("utf-8"))
                width = None if full else _max_width(source)
            except (re.error, ValueError) as e:
                raise ValueError(f"the grammar trigger pattern {source!r} cannot be used: {e}") from None
            self.items.append((rx, full, width))

    def find(self, data: bytearray, before: int) -> int | None:
        """Where the grammar starts in data (the first non-empty group of the first pattern that matches, else the
        match), or None; before: the bytes of data that the patterns had already seen."""
        for rx, full, width in self.items:
            if full:
                m = rx.fullmatch(data)
            else:
                m = rx.search(data, max(0, before - width + 1) if width is not None else 0)
            if m is not None:
                return next((m.start(i) for i in range(1, (m.re.groups or 0) + 1) if m.start(i) < m.end(i)),
                            m.start())
        return None


def _max_width(source: str) -> int | None:
    """The most bytes that a match of a regular expression (bytes) can hold, or None when it has no bound."""
    import re._parser as parser

    _, most = parser.parse(source.encode("utf-8")).getwidth()
    return None if most >= parser.MAXREPEAT else int(most)


def default_mask_threads() -> int:
    """The threads of the masks of a step: half the CPUs, 1 to 16 (the engine's other threads and processes keep
    the rest)."""
    return max(1, min(16, (os.cpu_count() or 2) // 2))


_EXECUTOR = None


def default_executor():
    """The llguidance executor of Constrained.masks (one thread; the engine's steps use Grammars.executor)."""
    global _EXECUTOR
    if _EXECUTOR is None:
        _EXECUTOR = _llguidance().LLExecutor(1)
    return _EXECUTOR


class Grammars:
    """The engine's grammar work: the Vocabulary (built when the first constrained request comes), the matchers of
    the requests, compiled on worker threads (llguidance drops the GIL), so that the steps go on meanwhile (a request
    waits for its matcher at its first mask), the executor that computes the masks of a step's requests at the same
    time (fill), and the host rows of the masks (MaskStage). width, eos: as Vocabulary; threads: compile threads;
    mask_threads: executor threads (default: default_mask_threads())."""

    def __init__(self, model_path: str | Path, tokenizer_file: str | Path, width: int, eos: tuple[int, ...],
                 threads: int = 2, mask_threads: int | None = None):
        from concurrent.futures import ThreadPoolExecutor

        self.width = width
        self.words = (width + 31) // 32
        self.eos = tuple(eos)
        self._bytes: dict[int, bytes | None] = {}
        self.executor_threads = mask_threads or default_mask_threads()
        self.executor = _llguidance().LLExecutor(self.executor_threads)
        self.stage = MaskStage(self.words)
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix="seventy-grammar")
        self.vocab = self.pool.submit(Vocabulary, model_path, tokenizer_file, width, eos)

    def compile(self, grammar: str):
        """A future of the matcher of a grammar."""
        return self.pool.submit(lambda: self.vocab.result().matcher(grammar))

    def fill(self, jobs: list, out: np.ndarray) -> list[list[bool]]:
        """The masks of a step's requests at the same time (seventy.engine.constrain.fill on this executor)."""
        return fill(self.executor, jobs, out)

    def token_bytes(self, token: int) -> bytes | None:
        """The bytes of a token (None: a special token), from the matchers' tokenizer (waits for it)."""
        data = self._bytes.get(token, False)
        if data is False:
            tok = self.vocab.result().tok
            data = self._bytes[token] = None if tok.is_special_token(token) else tok.decode_bytes([token])
        return data

    def token_text(self, token: int) -> bytes:
        """The text of a token as bytes, a control token's text included (the text triggers read it)."""
        return self.vocab.result().tok.decode_bytes([int(token)])

    def tokenize(self, data: bytes) -> list[int]:
        """The tokens of a text (UTF-8 bytes; the text of a control token gives that token)."""
        return list(self.vocab.result().tok.tokenize_bytes(bytes(data)))


class Constrained:
    """The matcher of one request and where its reply is: in the grammar (GRAMMAR), before a trigger (FREE; LEAD
    before the first token that is not white space, with Constraint.pause_lead), or before the end of the reasoning
    that the triggers wait for (WAIT). matcher: the llguidance matcher, or a future of
    it (Grammars.compile); eos: the end tokens of the model (those of the Vocabulary); token_bytes: the bytes of a
    token (Grammars.token_bytes; None: no mask cache of free-text values). With Constraint.texts, `text` follows the
    free-text values of the kept reply (TextValues) and `cache` holds the masks of its current value by key."""

    def __init__(self, constraint: Constraint, matcher, eos: tuple[int, ...], token_bytes=None, token_text=None,
                 tokenize=None):
        self.constraint = constraint
        self._m = matcher
        self.eos = frozenset(int(t) for t in eos)
        lazy = constraint.triggers or constraint.patterns
        self.state = GRAMMAR if not lazy else (WAIT if constraint.after else LEAD if constraint.pause_lead else FREE)
        self.failed: str | None = None
        self.values = TextValues(constraint.texts, token_bytes) if constraint.texts and token_bytes else None
        self.text = self.values.start if self.values is not None else None
        self.cache: dict = {}
        if constraint.patterns and (token_text is None or tokenize is None):
            raise ValueError("text triggers need the token texts and the tokenizer of the matchers")
        self.patterns = TextTriggers(constraint.patterns) if constraint.patterns else None
        self.token_text, self.tokenize = token_text, tokenize
        self.free = bytearray()

    def text_value(self) -> int | None:
        """The number of the free-text value that the kept reply is in (None: outside one). The cache takes only the
        masks of this value: a value that only drafts have reached may differ from the one that the reply opens next
        (another parameter, other parameters before it)."""
        return self.text[5] if self.values is not None and self.text[0] == TEXT else None

    def keys(self, drafts: list[int]) -> list:
        """The mask key of each row of a step with these drafts (TextValues.key; None: outside a free-text value)."""
        if self.values is None:
            return [None] * (len(drafts) + 1)
        state = self.text
        keys = [TextValues.key(state)]
        for t in drafts:
            state = self.values.feed(state, int(t))
            keys.append(TextValues.key(state))
        return keys

    @property
    def compiled(self) -> bool:
        """Whether the matcher is there without a wait (compiled, or failed)."""
        return not hasattr(self._m, "result") or self._m.done()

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

    def _next(self, state: str, token: int, free: bytearray | None = None) -> tuple[str, list[int] | None]:
        """(the state after a token in a free state, the tokens of the text from a text trigger on when the token
        completes one, else None). free: the bytes of the free part before the token, which the token's text joins
        (text triggers)."""
        c = self.constraint
        if state == WAIT:
            if token in c.after or token in c.resume:
                if free is not None:
                    del free[:]
                return FREE, None
            return WAIT, None
        if token in c.pause and (state == LEAD or not c.pause_lead):
            return WAIT, None
        if token in c.triggers:
            return GRAMMAR, None
        if self.patterns is not None:
            before = len(free)
            free += self.token_text(token)
            start = self.patterns.find(free, before)
            if start is not None:
                return GRAMMAR, self.tokenize(bytes(free[start:]))
        if state == LEAD and not self._blank(token):
            return FREE, None
        return state, None

    def _blank(self, token: int) -> bool:
        """Whether a token is white space only (False without the token texts)."""
        return self.token_text is not None and not self.token_text(token).strip()

    def needs(self, drafts: list[int]) -> bool:
        """Whether a row of a step with these drafts may take a mask: the reply is in the grammar, or a draft can
        start it."""
        if self.failed is not None:
            return False
        if self.state == GRAMMAR:
            return True
        return self.plan(drafts) is not None

    def plan(self, drafts: list[int]) -> tuple[int, int, list[int]] | None:
        """Where the matcher works in a step with these drafts: (the row from which it writes masks, the first row
        that takes one, the tokens that the matcher takes first), or None when no row takes a mask. In the grammar:
        (0, 0, []). Before a trigger token: the trigger is draft j; the matcher writes row j (the mask before the
        trigger, which the trigger must pass) and row j + 1 takes the first mask. Draft j completes a text trigger:
        the matcher takes the text from the trigger on and writes the rows from j + 1. An end token among the drafts
        before the grammar starts: None."""
        if self.failed is not None:
            return None
        if self.state == GRAMMAR:
            return 0, 0, []
        state = self.state
        free = bytearray(self.free) if self.patterns is not None and drafts else None
        for j, t in enumerate(drafts):
            t = int(t)
            if t in self.eos:
                return None
            state, prefix = self._next(state, t, free)
            if state == GRAMMAR:
                return (j + 1, j + 1, prefix) if prefix is not None else (j, j + 1, [])
        return None

    def masks(self, drafts: list[int], out: np.ndarray) -> list[bool]:
        """The masks of the rows of a step: row j (0 .. len(drafts)) predicts the token after drafts[:j]. Fills
        out[j] (C-contiguous int32 [rows, words]) for the rows that take a mask and returns, for each row, whether
        it takes one. At the first draft that the grammar refuses, the rows after it take none. An end token among
        the drafts also ends the masks: the reply ends there. The matcher ends where it started (fill)."""
        return fill(default_executor(), [(self, drafts, 0)], out)[0]

    def advance(self, tokens: list[int]) -> None:
        """Take the tokens that the reply kept: the matcher takes those in the grammar in one call (up to an end
        token). A token that the grammar refuses (it cannot come from a masked row) stops the masks of the request;
        the reply check of the API reports the reply then. The cache keeps the masks of the current free-text value
        only."""
        if self.values is not None:
            for t in tokens:
                self.text = self.values.feed(self.text, int(t))
            if self.cache and self.text_value() != next(iter(self.cache))[0]:
                self.cache = {}
        if self.failed is not None:
            return
        take, trigger = list(map(int, tokens)), False
        if self.state != GRAMMAR:
            for i, t in enumerate(take):
                self.state, prefix = self._next(self.state, t, self.free)
                if self.state == GRAMMAR:
                    if prefix is not None:
                        self.free, trigger = bytearray(), True
                    take = (prefix if prefix is not None else [t]) + take[i + 1 :]
                    break
            else:
                return
        m = self.m
        if m is None or m.is_stopped() or not take:
            return
        if not self.eos.isdisjoint(take):
            take = take[: next(j for j, t in enumerate(take) if t in self.eos) + 1]
        if not m.consume_tokens(take):
            where = "the text from the trigger on" if trigger else "a kept token"
            self._fail(f"{where} breaks the reply grammar ({m.get_error() or 'not allowed'})")


def unpack(bits: torch.Tensor, width: int) -> torch.Tensor:
    """The bool mask [rows, width] of int32 mask words [rows, words] (bit t % 32 of word t // 32 allows token t)."""
    shifts = torch.arange(32, dtype=torch.int32, device=bits.device)
    return ((bits[:, :, None] >> shifts) & 1).bool().reshape(bits.shape[0], -1)[:, :width]


def fill(executor, jobs: list, out: np.ndarray) -> list[list[bool]]:
    """The masks of the rows of one step for several requests at once. jobs[i] = (Constrained, drafts, first row):
    request i owns the rows out[first : first + len(drafts) + 1], and its row j predicts the token after drafts[:j]
    (Constrained.masks). The matchers of all requests compute at the same time on the executor's threads (llguidance
    LLExecutor, without the GIL): a step waits for its slowest request, not for the sum. The rows of one request come
    in turn (row j + 1 needs the matcher after draft j): the executor takes the drafts, stops at the first draft that
    the mask before it refuses and at an end token, and gives the drafts back (llguidance keeps no history entry for
    an end token, and the executor does not take it). In a free-text XML value, the leading rows whose masks the
    request keeps (Constrained.cache) come from the cache; the matcher takes their drafts, the executor gives the
    other rows, and the masks of new keys of the kept value go to the cache. out: C-contiguous int32 [rows, words].
    Returns, per job, the rows that take a mask."""
    if out.dtype != np.int32 or out.ndim != 2 or not out.flags["C_CONTIGUOUS"]:
        raise ValueError("the mask rows must be C-contiguous int32 words [rows, words]")
    plain, drafted, work, result = [], [], [], []
    for c, drafts, first in jobs:
        drafts = [int(t) for t in drafts]
        rows = [False] * (len(drafts) + 1)
        result.append(rows)
        if first < 0 or first + len(drafts) + 1 > out.shape[0]:
            raise ValueError(f"rows {first} .. {first + len(drafts)} are outside the {out.shape[0]} mask rows")
        where = c.plan(drafts)
        if where is None or c.m is None:
            continue
        at, keep, prefix = where
        keys = c.keys(drafts)
        taken = 0
        if prefix:
            if c.m.validate_tokens(prefix) != len(prefix) or not c.m.consume_tokens(prefix):
                continue
            taken = len(prefix)
        if at == 0 and c.cache:
            at = _cached_rows(c, drafts, keys, out, first, rows)
            if at is None:
                continue
            if at and not c.m.consume_tokens(drafts[:at]):
                c._fail(f"the matcher refused drafts that its cached masks allow: {c.m.get_error()}")
                rows[:] = [False] * len(rows)
                continue
            keep = taken = at
        if at < len(drafts):
            drafted.append((c.m, first + at, drafts[at:]))
        else:
            plain.append((c.m, first + at))
        work.append((c, drafts, first, at, keep, rows, keys, taken))
    size = out.shape[1] * 4
    if plain:
        executor.unsafe_compute_mask_ptr(plain, out.ctypes.data, size, out.shape[0])
    if drafted:
        executor.unsafe_compute_mask_ptr_with_draft_token(drafted, out.ctypes.data, size, out.shape[0])
    for c, drafts, first, at, keep, rows, keys, taken in work:
        if c.m.is_error() or (taken and not c.m.rollback(taken)):
            c._fail(f"the matcher failed on the drafts: {c.m.get_error()}")
            rows[:] = [False] * len(rows)
            continue
        value = c.text_value()
        for j in range(at, len(drafts) + 1):
            rows[j] = j >= keep
            if rows[j] and keys[j] is not None and keys[j][0] == value and keys[j] not in c.cache:
                c.cache[keys[j]] = out[first + j].copy()
            if j == len(drafts) or drafts[j] in c.eos or not allowed(out[first + j], drafts[j]):
                break
    return result


def _cached_rows(c: "Constrained", drafts: list[int], keys: list, out: np.ndarray, first: int, rows: list[bool]):
    """The leading rows of a step whose masks are in the request's cache (free-text values: TextValues): copies them
    and marks them. Returns the first row that the matcher must give (after the drafts before it), or None when no
    row is left (all rows cached, or a cached row refuses its draft or the draft is an end token)."""
    for j, key in enumerate(keys):
        mask = c.cache.get(key) if key is not None else None
        if mask is None:
            return j
        out[first + j] = mask
        rows[j] = True
        if j == len(drafts) or drafts[j] in c.eos or not allowed(mask, drafts[j]):
            return None
    return None


BOARD_HEADER = 128
"""Bytes before the mask rows of a MaskBoard: the step number (int64 at 0) and the abort word (int32 at 8)."""
BOARD_TIMEOUT_NS = 30 * 10**9
"""How long a speculative graph waits for the masks of its step before it gives up (MaskBoard.failure)."""


def _unregister(rt, address: int, *keep) -> None:
    """Unregister the page-locked memory at address (keep: the objects that hold the mapping until then)."""
    rt.cudaHostUnregister(address)


class MaskBoard:
    """The grammar masks of the speculative graph steps, in page-locked host memory that every rank's GPU reads
    directly (mapped, no copies): rows int32 [rows, words] and a step number. The graph of a step starts before its
    masks exist. Rank 0 computes them while the GPUs run the forward pass, writes them into rows and then the step's
    number (post); in the graph, the penalties of every rank wait for that number (wait, a graph input of the step;
    0: a step without masks, no wait) and then read their vocabulary shard's words of the rows. The masks so cost
    neither a message to the other ranks nor a copy, and the host computes them during the forward pass.

    With tensor-parallel ranks (par.size > 1) the memory is a shared file that every rank maps (allreduce.SharedPage,
    made by all ranks at the same time); else anonymous memory. Rank 0 writes the rows of the next step only after
    the step before has ended on its GPU: every rank's penalties come before the all-gather of the top tokens in each
    graph, so every rank has read its masks by then. Rows that no logits row reads may hold anything.

    A wait that passes BOARD_TIMEOUT_NS writes the abort word and lets the step go on (with the rows as they are):
    the engine reads failure() after each step with masks and stops. register: page-lock and map the memory for the
    GPUs (CUDA); False keeps plain host memory (CPU tests)."""

    def __init__(self, rows: int, words: int, par=None, register: bool = True):
        import ctypes
        import mmap
        import weakref

        size = BOARD_HEADER + rows * words * 4
        if par is not None and par.size > 1:
            from . import distributed
            from .allreduce import SharedPage

            page = SharedPage(distributed.store(), distributed.store_key("seventy/masks"), par.rank, par.size, size,
                              prefix="seventy-masks-")
            self.map = page.map
        else:
            self.map = mmap.mmap(-1, -(-size // mmap.PAGESIZE) * mmap.PAGESIZE)
        self.size = len(self.map)
        self._view = ctypes.c_char.from_buffer(self.map)
        self.address = ctypes.addressof(self._view)
        if register:
            rt = torch.cuda.cudart()
            err = rt.cudaHostRegister(self.address, self.size, 0)
            if int(err) != 0:
                raise RuntimeError(f"cudaHostRegister of the grammar masks' {self.size / 2**20:.1f} MiB of host "
                                   f"memory failed ({err}): a limit on locked memory (ulimit -l)?")
            weakref.finalize(self, _unregister, rt, self.address, self.map, self._view)
        self.value = torch.from_numpy(np.frombuffer(self.map, dtype=np.int64, count=1, offset=0))
        self.abort = torch.from_numpy(np.frombuffer(self.map, dtype=np.int32, count=1, offset=8))
        self.rows = np.frombuffer(self.map, dtype=np.int32, count=rows * words, offset=BOARD_HEADER).reshape(rows,
                                                                                                         words)
        self.bits = torch.from_numpy(self.rows)
        self.count = 0

    def next(self) -> int:
        """The number of the next step with masks (rank 0)."""
        self.count += 1
        return self.count

    def post(self, step: int) -> None:
        """The masks of step are in rows: the graphs that wait for it go on (rank 0, after it wrote the rows; x86
        keeps the order of the stores)."""
        self.value.numpy()[0] = step

    def wait(self, want: torch.Tensor) -> None:
        """In the graph of a step: wait until the step number reaches want (int64 [1] on the GPU; <= 0: no wait)."""
        from ..ops import kernels

        kernels.wait_host_value(self.value, self.abort, want, BOARD_TIMEOUT_NS)

    def failure(self) -> str | None:
        """Why a graph gave up waiting for its masks (the step that did is wrong), or None."""
        if int(self.abort.numpy()[0]) == 0:
            return None
        return (f"a speculative step waited more than {BOARD_TIMEOUT_NS // 10**9} s for the grammar masks of its step "
                f"(the host had written step {int(self.value.numpy()[0])})")


class MaskStage:
    """The host rows of the masks of a step and their way to the GPU (the steps outside the speculative graphs): one
    buffer (pinned memory with CUDA) that the matchers fill (take), with the mask row of each logits row after the
    masks; the token-mask kernel reads it where it is (mapped host memory, each word once: no copy), and an event
    follows the kernel. A step waits for that event before it writes the buffer again."""

    def __init__(self, words: int):
        self.words = words
        self.host: torch.Tensor | None = None
        self.view: np.ndarray | None = None
        self.event = None

    def take(self, rows: int, logits_rows: int = 0) -> np.ndarray:
        """The host rows [rows, words] for the masks of a step, with room after them for the mask row of each of
        logits_rows logits rows (apply)."""
        if self.event is not None:
            self.event.synchronize()
        ints = rows * self.words + logits_rows
        if self.host is None or self.host.numel() < ints:
            n = max(ints, 2 * (0 if self.host is None else self.host.numel()))
            self.host = torch.empty(n, dtype=torch.int32, pin_memory=torch.cuda.is_available())
            self.view = self.host.numpy()
        return self.view[: rows * self.words].reshape(rows, self.words)

    @torch.inference_mode()
    def apply(self, logits: torch.Tensor, rows: int, index: np.ndarray) -> None:
        """Set the logits of the tokens that the masks refuse to -inf, in place: logits row r takes mask row
        index[r] of the rows of take (rows of them), -1 none. FP32 rows on the GPU: the kernel on the host buffer,
        then the event; other rows PyTorch. The forward passes give inference tensors (torch.inference_mode), and torch
        refuses in-place writes to them outside that mode: the writes run in it."""
        if len(index) != logits.shape[0]:
            raise ValueError(f"{len(index)} mask rows for {logits.shape[0]} logits rows")
        n = rows * self.words
        if logits.is_cuda and logits.dtype == torch.float32 and logits.stride(-1) == 1:
            from ..ops import kernels, kernels_available

            if kernels_available():
                total = n + len(index)
                if self.host is None or self.host.numel() < total:
                    raise ValueError("take() gave no room for the mask row of each logits row")
                self.view[n:total] = index
                kernels.apply_token_mask_host(logits, self.host, rows, self.words)
                if self.event is None:
                    self.event = torch.cuda.Event()
                self.event.record(torch.cuda.current_stream(logits.device))
                return
        picked = np.flatnonzero(index >= 0)
        if not len(picked):
            return
        bits = torch.from_numpy(self.view[:n].reshape(rows, self.words)[index[picked]]).to(logits.device)
        keep = unpack(bits, logits.shape[-1])
        at = torch.from_numpy(picked).to(logits.device)
        logits[at] = logits[at].masked_fill(~keep, float("-inf"))


def apply_masks(logits: torch.Tensor, rows: list[int], bits: np.ndarray, stage: MaskStage | None = None) -> None:
    """Set the logits of the tokens that the masks refuse to -inf, in place: logits[rows[i]] takes bits[i] (int32
    mask words), through a MaskStage (a new one by default; the engine fills its stage's rows directly)."""
    if not rows:
        return
    stage = stage or MaskStage(bits.shape[1])
    stage.take(len(rows), logits.shape[0])[:] = bits[: len(rows)]
    index = np.full(logits.shape[0], -1, dtype=np.int32)
    index[rows] = np.arange(len(rows), dtype=np.int32)
    stage.apply(logits, len(rows), index)


def grammar_json(value) -> str:
    """A JSON value as grammar text (Lark string literals and %json bodies take JSON)."""
    return json.dumps(value, ensure_ascii=False)
