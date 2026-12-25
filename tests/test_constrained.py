"""Constrained decoding (seventy.engine.constrain, seventy.api.grammars) in a stand-in engine on the CPU: the engine's
own sampling paths (Engine._sample for steps without drafts, Engine._spec_decode's verify steps outside the graphs)
with a stand-in model whose logits prefer tokens that break the format, on a small byte-level tokenizer with the
Qwen reply tags. The replies must be valid JSON for json_object, match the schema for json_schema, and be the named
tool call with arguments that match the tool's schema, for greedy, sampled (seeded and not) and drafted steps."""

import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("llguidance", reason="constrained decoding needs the llguidance package")

from seventy.api.grammars import ReplyFormat, constraint  # noqa: E402
from seventy.api.parsing import OutputParser  # noqa: E402
from seventy.api.reply_rules import mismatch  # noqa: E402
from seventy.engine import constrain  # noqa: E402
from seventy.engine.engine import Engine  # noqa: E402
from seventy.engine.sampling import SamplingParams  # noqa: E402
from seventy.engine.scheduler import Request, Status, Work  # noqa: E402

TAGS = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
WIDTH = 384
"""Logits per row: the tokenizer's tokens and padding ids (which no grammar allows)."""
SCHEMA = {"type": "object", "properties": {"city": {"type": "string", "maxLength": 12},
                                           "days": {"type": "integer", "minimum": 1, "maximum": 99},
                                           "unit": {"enum": ["c", "f"]}},
          "required": ["city", "days"], "additionalProperties": False}
TOOL_SCHEMA = {"type": "object", "properties": {"city": {"enum": ["Lyon", "Paris"]},
                                                "days": {"type": "integer", "minimum": 1, "maximum": 99},
                                                "unit": {"enum": ["c", "f"]}},
               "required": ["city", "days"]}
"""The tool of the engine runs: its string parameters are enums (free text of the XML calls ends only at the
parameter's end tag, which a random model does not write; the format tests cover free text)."""
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": TOOL_SCHEMA}},
         {"type": "function", "function": {"name": "search", "parameters": {
             "type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]


def tiny_tokenizer(folder):
    """A byte-level BPE tokenizer (tokenizer.json in folder) with some merged JSON pieces, <|im_end|> as its special
    end token and the Qwen tags as added tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    merges = []
    for a, b in [("{", '"'), ('"', ":"), ('"', ","), ("Ġ", '"'), ("c", "i"), ("ci", "t"), ("cit", "y"), ("d", "a"),
                 ("da", "y"), ("day", "s"), ("Ċ", "<"), ("<", "/"), ("p", "a"), ("pa", "r"), ("u", "n"), ("un", "i"),
                 ("uni", "t"), ("}", "Ċ"), ("Ġ", "1"), ("t", "r"), ("tr", "u"), ("tru", "e")]:
        merges.append((a, b))
        vocab[a + b] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<|im_end|>"])
    tok.add_tokens(TAGS)
    tok.save(str(folder / "tokenizer.json"))
    return tok


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny")
    tok = tiny_tokenizer(folder)
    eos = (tok.token_to_id("<|im_end|>"),)
    grammars = constrain.Grammars(folder, folder / "tokenizer.json", WIDTH, eos)
    return SimpleNamespace(folder=folder, tok=tok, eos=eos, grammars=grammars,
                           fmt=ReplyFormat.of("qwen", tok, eos))


class Adversary:
    """A stand-in model: seeded random logits over the whole row width, with extra weight on tokens that break JSON
    and tool calls (letters, "<", line breaks, the end token, padding ids), so that unconstrained replies are not
    valid, and on tokens that close strings, objects and arrays and end the reasoning (so that a constrained reply
    ends); drafts are its unmasked greedy tokens."""

    def __init__(self, tok, eos, seed: int):
        self.g = torch.Generator().manual_seed(seed)
        self.bias = torch.zeros(WIDTH)
        for text, weight in (("a", 2.5), ("x", 2.5), ("<", 2.5), ("\n", 2.5), ("Lyon", 2.5), (" ", 2.5), ('"', 4.5),
                             ("}", 4.5), ("]", 4.5), ("1", 2.0)):
            for t in tok.encode(text).ids:
                self.bias[t] += weight
        self.bias[eos[0]] += 3.0
        self.bias[tok.token_to_id("</think>")] += 6.0
        self.bias[tok.get_vocab_size():] += 4.0

    @torch.inference_mode()
    def logits(self, rows: int) -> torch.Tensor:
        """Inference tensors, as the forward passes of the models give (they run in torch.inference_mode)."""
        return torch.randn(rows, WIDTH, generator=self.g) * 2.0 + self.bias


class Runner:
    """The runner of the stand-in engine: verify steps return the adversary's logits; drafts are its greedy
    tokens."""

    def __init__(self, model: Adversary, k: int):
        self.model, self.k = model, k
        self.mtp = False
        self.spec_graphs = None

    @torch.inference_mode()
    def verify(self, work):
        return torch.cat([self.model.logits(w.count if w.logits == "all" else 1) for w in work])

    def accept(self, *args):
        pass

    def draft(self, anchors, starts, slots, temperatures, generators):
        n = len(anchors)
        tokens = self.model.logits(n * self.k).argmax(-1).view(n, self.k)
        cand = torch.stack([tokens, (tokens + 1) % WIDTH], dim=-1)
        probs = torch.tensor([0.7, 0.3]).expand(n, self.k, 2).clone()
        return SimpleNamespace(tokens=tokens, probs=probs, candidates=cand)


def stand_in(s, model: Adversary, k: int = 3) -> Engine:
    """The engine's sampling paths without a model: Engine._sample and Engine._spec_decode on the CPU."""
    eng = Engine.__new__(Engine)
    eng.device = torch.device("cpu")
    eng.eos = s.eos
    eng.config = SimpleNamespace(model=str(s.folder), max_model_len=8192)
    eng._grammars = s.grammars
    eng.stats = defaultdict(int, accepted_at=[0] * 8)
    eng.runner = Runner(model, k)

    def finish(r, reason):
        r.status, r.finish_reason = Status.FINISHED, reason

    eng.scheduler = SimpleNamespace(finish=finish, capacity=1 << 40)
    return eng


def run(s, cons, params: SamplingParams, seed: int, drafts: bool = False, prompt=(5, 6, 7)) -> tuple[list[int], str]:
    """The reply of one request (tokens, finish reason): steps without drafts (Engine._sample), or verify steps with
    the adversary's drafts (Engine._spec_decode outside the graphs)."""
    model = Adversary(s.tok, s.eos, seed)
    eng = stand_in(s, model)
    params.constraint = cons
    params.check()
    gen = torch.Generator().manual_seed(params.seed if params.seed is not None else seed)
    r = Request("r", list(prompt), params, generator=gen, grammar=eng._grammar(cons) if cons else None)
    r.status = Status.RUNNING
    while r.status is not Status.FINISHED:
        if drafts and r.output:
            if not r.draft:
                eng._draft([r])
            work = [Work(r, r.length - 1, 1 + len(r.draft), "all", [r.last_token] + r.draft)]
            eng._spec_decode(work, {})
        else:
            eng._sample([Work(r, r.length - 1, 1, "last")], model.logits(1), {})
            if drafts and r.status is not Status.FINISHED:
                eng._draft([r])
    assert r.grammar is None or r.grammar.failed is None, r.grammar.failed
    return r.output, r.finish_reason


def text(s, tokens) -> str:
    return s.tok.decode([t for t in tokens if t not in s.eos], skip_special_tokens=False)


def content(s, tokens) -> str:
    """The content of a reply: the text after its reasoning (the Qwen reply parser)."""
    return OutputParser(reasoning=False, tools=None).feed(text(s, tokens), final=True).content


MODES = {"greedy": dict(temperature=0.0), "sampled": dict(temperature=1.0, top_k=40),
         "seeded": dict(temperature=0.8, top_p=0.9, seed=11), "whole": dict(temperature=1.0)}


def test_the_adversary_breaks_json_without_a_grammar(setup):
    """Without the grammar the stand-in model's replies are not JSON (the tests below test the grammar, not luck)."""
    bad = 0
    for seed in range(4):
        out, _ = run(setup, None, SamplingParams(max_tokens=40, temperature=0.0), seed)
        try:
            json.loads(text(setup, out))
        except ValueError:
            bad += 1
    assert bad == 4


@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("mode", list(MODES))
def test_json_object_replies_are_json(setup, mode, drafts):
    cons = constraint(setup.fmt, forced=False, single=False, json_schema={"type": ["object", "array"]}, tools=None,
                      thinking=False)
    for seed in range(3):
        out, reason = run(setup, cons, SamplingParams(max_tokens=400, **MODES[mode]), seed, drafts)
        assert reason == "stop" and out[-1] in setup.eos, (mode, seed, text(setup, out))
        assert isinstance(json.loads(content(setup, out)), (dict, list))


@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("mode", list(MODES))
def test_json_schema_replies_match_the_schema(setup, mode, drafts):
    cons = constraint(setup.fmt, forced=False, single=False, json_schema=SCHEMA, tools=None, thinking=True)
    for seed in range(3):
        out, reason = run(setup, cons, SamplingParams(max_tokens=600, **MODES[mode]), seed, drafts)
        reply = text(setup, out)
        assert reason == "stop", (mode, seed, reply)
        parsed = OutputParser(reasoning=True, tools=None).feed(reply, final=True)
        assert mismatch(json.loads(parsed.content), SCHEMA) is None, reply


@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("mode", list(MODES))
def test_a_named_tool_call_is_made_with_schema_arguments(setup, mode, drafts):
    """tool_choice naming get_weather (the server offers only that tool): the reply is one call of it (parallel tool
    calls off), as the Qwen reply parser reads it, with arguments that match the schema."""
    cons = constraint(setup.fmt, forced=True, single=True, json_schema=None, tools=TOOLS[:1], thinking=True)
    for seed in range(3):
        out, reason = run(setup, cons, SamplingParams(max_tokens=600, **MODES[mode]), seed, drafts)
        reply = text(setup, out)
        assert reason == "stop", (mode, seed, reply)
        parser = OutputParser(reasoning=True, tools=TOOLS[:1])
        d = parser.feed(reply, final=True)
        assert [c.name for c in d.tool_calls] == ["get_weather"] and d.content == "", reply
        assert mismatch(json.loads(d.tool_calls[0].arguments), TOOL_SCHEMA) is None, reply


def test_drafts_are_cut_at_the_first_token_that_breaks_the_grammar(setup):
    """Engine verify rows: row j takes the mask after the drafts before it; a refused draft leaves the rows after it
    without a mask, and the matcher ends where it started."""
    cons = constraint(setup.fmt, forced=False, single=False, json_schema=SCHEMA, tools=None, thinking=False)
    c = constrain.Constrained(cons, setup.grammars.compile(cons.grammar), setup.eos)
    ids = lambda t: setup.tok.encode(t).ids
    good, bad = ids('{"city'), ids("x")
    out = np.zeros((len(good) + len(bad) + 2, setup.grammars.words), dtype=np.int32)
    rows = c.masks(good + bad + ids("y"), out)
    assert rows == [True] * (len(good) + 1) + [False] * 2
    assert constrain.allowed(out[0], good[0]) and not constrain.allowed(out[len(good)], bad[0])
    again = np.zeros_like(out)
    assert c.masks([], again) == [True] and np.array_equal(again[0], out[0])
    assert not constrain.allowed(out[0], WIDTH - 1)


def test_drafts_past_the_end_token_leave_the_matcher_where_it_was(setup):
    """Drafts that complete the reply and go on past its end token (the drafters repeat the end token): the masks
    stop at the end token, the matcher ends where it started, and the kept tokens up to the end token pass."""
    cons = constraint(setup.fmt, forced=False, single=False, json_schema=SCHEMA, tools=None, thinking=False)
    c = constrain.Constrained(cons, setup.grammars.compile(cons.grammar), setup.eos)
    ids = lambda t: setup.tok.encode(t).ids
    c.advance(ids('{"city": "Lyon", "days": 3'))
    close, end = ids("}"), setup.eos[0]
    drafts = close + [end] * 3 + ids("x")
    out = np.zeros((len(drafts) + 1, setup.grammars.words), dtype=np.int32)
    rows = c.masks(drafts, out)
    assert rows == [True] * (len(close) + 1) + [False] * (len(drafts) - len(close))
    assert constrain.allowed(out[0], close[0]) and constrain.allowed(out[len(close)], end)
    again = np.zeros_like(out)
    assert c.masks([], again) == [True] and np.array_equal(again[0], out[0])
    c.advance(close + [end])
    assert c.failed is None and c.m.is_stopped()


def test_a_string_argument_ends_at_its_first_end_tag(setup):
    """The Qwen reply parser ends a parameter value at its first </parameter> (seventy.api.parsing): the grammar of a
    free-text string argument refuses </parameter> inside the value (else the parser would read another call than
    the one the grammar let through), and takes text with other tags, "<" and parts of the end tag."""
    cons = constraint(setup.fmt, forced=True, single=True, json_schema=None, tools=TOOLS[1:], thinking=False)
    ids = lambda t: setup.tok.encode(t).ids
    call, end = setup.fmt.ids["call"], setup.fmt.ids["call_end"]

    def takes(value: str) -> bool:
        c = constrain.Constrained(cons, setup.grammars.compile(cons.grammar), setup.eos)
        c.advance([call] + ids(f"\n<function=search>\n<parameter=q>\n{value}\n</parameter>\n</function>\n") +
                  [end, setup.eos[0]])
        return c.failed is None

    for value in ("a <b> c", "x\n</param", "</parameter", "", "if a < b:\n    c </ d"):
        assert takes(value), value
        parsed = OutputParser(reasoning=False, tools=TOOLS[1:]).feed(
            f"<tool_call>\n<function=search>\n<parameter=q>\n{value}\n</parameter>\n</function>\n</tool_call>",
            final=True)
        assert json.loads(parsed.tool_calls[0].arguments) == {"q": value}, value
    for value in ("a</parameter>b", "</parameter>", "x\n</parameter> y", "a\n</parameter>x"):
        assert not takes(value), value


def test_text_value_steps_from_the_cache_are_those_of_the_byte_loop(setup):
    """TextValues.feed takes the step of a token inside a free-text value from its cache (steps) after the first
    time: random replies of the search call give the states of the byte loop at every token, also with a value
    that closes and opens inside one token."""
    cons = constraint(setup.fmt, forced=True, single=False, json_schema=None, tools=TOOLS, thinking=False)
    cached = constrain.TextValues(cons.texts, setup.grammars.token_bytes)
    ids = lambda t: setup.tok.encode(t).ids
    rng = np.random.default_rng(4)
    pieces = ["a", "<", "/", "param", "eter", ">", "\n", " x", "\u00e9", "</parameter>", "\n</parameter>\n"]
    head = [setup.fmt.ids["call"]] + ids("\n<function=search>\n<parameter=q>\n")
    for _ in range(20):
        tokens = head + [t for _ in range(60) for t in ids(str(rng.choice(pieces)))]
        state = ref = cached.start
        for t in tokens:
            plain = constrain.TextValues(cons.texts, setup.grammars.token_bytes)
            state, ref = cached.feed(state, t), plain.feed(ref, t)
            assert state == ref, tokens
    assert cached.steps


def test_text_values_follow_the_free_text_values_of_xml_calls(setup):
    """TextValues: a free-text string parameter of the called function is a TEXT value (numbered, with its automaton
    state); other parameters (JSON, enum strings) are PARAM values; a special token other than the call tag (the
    call end tag, the end of the reasoning) leaves the call."""
    cons = constraint(setup.fmt, forced=True, single=False, json_schema=None, tools=TOOLS, thinking=False)
    call, end = setup.fmt.ids["call"], setup.fmt.ids["call_end"]
    assert cons.texts == (call, end, (("search", ("q",)),))
    values = constrain.TextValues(cons.texts, setup.grammars.token_bytes)
    ids = lambda t: setup.tok.encode(t).ids
    state = values.start

    def feed(tokens):
        nonlocal state
        for t in tokens:
            state = values.feed(state, t)
        return state

    assert feed(ids("<parameter=q>\nx\n")) == values.start
    feed([call] + ids("\n<function=get_weather>\n<parameter=days>\n"))
    assert state[0] == constrain.PARAM and values.key(state) is None
    feed(ids("3\n</parameter>\n<parameter=city>\nLyon\n</parameter>\n</function>\n") + [end, call])
    assert state[0] == constrain.CALL
    feed(ids("\n<function=search>\n<parameter=q>"))
    assert values.key(state) == (1, 0, 0, b"")
    assert values.key(feed(ids("\n"))) == (1, 1, 0, b"")
    assert values.key(feed(ids("a <b>\n"))) == (1, 1, 0, b"")
    assert values.key(feed(ids("</param"))) == (1, 8, 7, b"")
    assert values.key(feed(ids("x\u00e9"[:1]) + ids("\u00e9")[:1])) == (1, 0, 0, "\u00e9".encode()[:1])
    assert values.key(feed(ids("\u00e9")[1:])) == (1, 0, 0, b"")
    feed(ids("\n</parameter>\n"))
    assert state[0] == constrain.CALL and state[5] == 1
    feed([setup.fmt.ids["think_end"]])
    assert state[0] == constrain.OUT


def test_free_text_values_take_their_masks_from_the_cache(setup, monkeypatch):
    """In a free-text value the masks repeat by TextValues key: the request's cache gives them, llguidance computes
    each key once per value (it took 4 to 10 ms for most of them on a 248,000-token vocabulary). The rows and masks
    stay those of serial_masks (no cache) for drafts in the value, refused drafts, drafts across the end of the value
    and into the next value."""
    counter = CountingExecutor(setup.grammars.executor)
    monkeypatch.setattr(setup.grammars, "executor", counter)
    cons = constraint(setup.fmt, forced=True, single=False, json_schema=None, tools=TOOLS[1:], thinking=False)
    call, end = setup.fmt.ids["call"], setup.fmt.ids["call_end"]
    ids = lambda t: setup.tok.encode(t).ids
    text = "line one\n  x < y </b>\nline one\n\n  x < y </b>\nlast line\n"
    one = [call] + ids(f"\n<function=search>\n<parameter=q>\n{text * 3}\n</parameter>\n</function>\n") + [end]
    path = one + one
    rng = np.random.default_rng(5)
    work = {}
    for cached in (False, True):
        c = constrain.Constrained(cons, setup.grammars.compile(cons.grammar), setup.eos,
                                  setup.grammars.token_bytes if cached else None)
        ref = constrain.Constrained(cons, setup.grammars.compile(cons.grammar), setup.eos)
        counter.calls.clear()
        for p in range(len(path)):
            d = path[p : p + 5]
            bad = list(d)
            if bad:
                bad[int(rng.integers(len(bad)))] = int(rng.integers(WIDTH))
            for drafts in (d, bad, []):
                out = np.full((len(drafts) + 1, setup.grammars.words), 7, dtype=np.int32)
                got = setup.grammars.fill([(c, drafts, 0)], out)[0]
                want = np.zeros_like(out)
                assert got == serial_masks(ref, drafts, want), (cached, p, drafts)
                assert all(np.array_equal(out[j], want[j]) for j in range(len(got)) if got[j]), (cached, p)
            c.advance([path[p]])
            ref.advance([path[p]])
            assert c.failed is None and ref.failed is None
        work[cached] = sum(rows for _, rows in counter.calls)
    assert work[True] * 2 < work[False], work


def test_drafts_into_the_next_value_leave_the_cache_to_the_kept_value(setup):
    """Drafts that end a free-text value and open the next one give rows of the next value, but the cache takes only
    the masks of the value that the kept reply is in (the next value that the reply opens may be another one); the
    rows and masks stay those of serial_masks along the whole call."""
    note = [{"type": "function", "function": {"name": "note", "parameters": {
        "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["a", "b"]}}}]
    cons = constraint(setup.fmt, forced=True, single=True, json_schema=None, tools=note, thinking=False)
    ids = lambda t: setup.tok.encode(t).ids
    path = [setup.fmt.ids["call"]] + ids("\n<function=note>\n<parameter=a>\nx y\nz\n</parameter>\n<parameter=b>\n"
                                         "u\nv w\n</parameter>\n</function>\n") + [setup.fmt.ids["call_end"]]
    c = constrain.Constrained(cons, setup.grammars.compile(cons.grammar), setup.eos, setup.grammars.token_bytes)
    ref = constrain.Constrained(cons, setup.grammars.compile(cons.grammar), setup.eos)
    crossed = False
    for p in range(len(path)):
        drafts = path[p : p + 24]
        keys = c.keys(drafts)
        out = np.zeros((len(drafts) + 1, setup.grammars.words), dtype=np.int32)
        got = setup.grammars.fill([(c, drafts, 0)], out)[0]
        want = np.zeros_like(out)
        assert got == serial_masks(ref, drafts, want), p
        assert all(np.array_equal(out[j], want[j]) for j in range(len(got)) if got[j]), p
        assert all(k[0] == c.text_value() for k in c.cache), (p, list(c.cache))
        crossed |= c.text_value() == 1 and any(k is not None and k[0] == 2 and on for k, on in zip(keys, got))
        c.advance([path[p]])
        ref.advance([path[p]])
    assert crossed and c.failed is None


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("mode", ["greedy", "seeded"])
def test_a_text_trigger_starts_the_grammar(setup, mode, drafts, full):
    """A text trigger (llama.cpp's lazy grammar; the pattern '(")', or the full pattern '(?s)[^"]*(")'): the reply is
    free up to its first quote, and from there on it is the grammar's text (a quote, digits, "."), then the end token
    (without the grammar the stand-in model writes letters and quotes after a quote). Steps without drafts and verify
    steps. The step tests (step_cases) take a trigger of two tokens ("xa") across drafts."""
    pattern = ('(?s)[^"]*(")', True) if full else ('(")', False)
    cons = constrain.Constraint('start: "\\"" /[0-9]{1,6}/ "."', patterns=(pattern,))
    started = 0
    for seed in range(6):
        out, reason = run(setup, cons, SamplingParams(max_tokens=300, **MODES[mode]), seed, drafts)
        reply = text(setup, out)
        at = reply.find('"')
        if at < 0:
            continue
        started += 1
        assert reason == "stop" and out[-1] in setup.eos, (seed, reply)
        tail = reply[at:]
        assert tail[-1] == "." and tail[1:-1].isdigit() and len(tail) <= 8, (seed, reply)
    assert started >= 3


def test_a_text_trigger_that_the_grammar_refuses_stops_the_masks(setup):
    """The text from the trigger on must be the start of the grammar's text: a trigger whose text the grammar refuses
    stops the masks of the request (the reply check of the API reports it)."""
    cons = constrain.Constraint('start: "b" /[0-9]+/', patterns=(("x(a)", False),))
    c = constrained(setup, cons)
    c.advance(setup.tok.encode("so xa").ids)
    assert c.failed is not None and "trigger" in c.failed and not c.needs([])


def test_tool_calls_of_auto_take_a_mask_only_after_the_trigger(setup):
    """tool_choice auto: no mask before the end of the reasoning and the call tag (the matcher is not even asked),
    the call grammar after it."""
    cons = constraint(setup.fmt, forced=False, single=False, json_schema=None, tools=TOOLS, thinking=True)
    assert cons.triggers == (setup.fmt.ids["call"],) and cons.after == (setup.fmt.ids["think_end"],)
    c = constrain.Constrained(cons, None, setup.eos)
    ids = lambda t: setup.tok.encode(t).ids
    free = ids("I may use <tool_call> later") + [setup.fmt.ids["call"]]
    assert not c.needs(free) and c.masks(free, np.zeros((len(free) + 1, setup.grammars.words), np.int32)) == \
        [False] * (len(free) + 1)
    c.advance(free)
    assert c.state == constrain.WAIT
    c._m = setup.grammars.compile(cons.grammar)
    c.advance([setup.fmt.ids["think_end"]] + ids("\n\nSure.\n\n"))
    assert c.state == constrain.FREE and not c.needs(ids("more text"))
    call = [setup.fmt.ids["call"]] + ids("\n<function=get_weather>\n")
    out = np.zeros((len(call) + 1, setup.grammars.words), np.int32)
    assert c.masks(call, out) == [False] + [True] * len(call)
    assert constrain.allowed(out[1], ids("\n")[0]) and not constrain.allowed(out[len(call)], ids("x")[0])
    c.advance(call + ids("<parameter=days>\n3\n</parameter>\n<parameter=city>\nLyon\n</parameter>\n"))
    assert c.failed is None
    c.advance(ids("oops"))
    assert c.failed is not None and "breaks the reply grammar" in c.failed


def serial_masks(c, drafts, out):
    """The masks of one request's rows one after another (the reference of constrain.fill; Constrained.masks before
    the masks of a step's requests were computed together): the matcher takes each draft that the row before allows,
    up to an end token, and gives them back. A draft that completes a text trigger: the matcher takes the text from
    the trigger on, and the rows after it take masks."""
    rows = [False] * (len(drafts) + 1)
    if not c.needs(drafts) or c.m is None:
        return rows
    state, taken, free = c.state, 0, bytearray(c.free)
    try:
        for j in range(len(drafts) + 1):
            if state == constrain.GRAMMAR:
                c.m.unsafe_compute_mask_ptr(out[j].ctypes.data, out.shape[1] * 4)
                rows[j] = True
            if j == len(drafts):
                break
            t = int(drafts[j])
            if t in c.eos:
                break
            if state == constrain.GRAMMAR:
                if not constrain.allowed(out[j], t) or not c.m.consume_token(t):
                    break
                taken += 1
            else:
                state, prefix = c._next(state, t, free)
                if state == constrain.GRAMMAR:
                    took = prefix if prefix is not None else [t]
                    if c.m.validate_tokens(took) != len(took) or not c.m.consume_tokens(took):
                        break
                    taken += len(took)
    finally:
        if taken:
            assert c.m.rollback(taken)
    return rows


class CountingExecutor:
    """An llguidance executor that records each call (and passes it on): ("plain", matchers) or ("drafts", the rows
    that its matchers may give: drafts + 1 each)."""

    def __init__(self, executor):
        self.executor, self.calls = executor, []

    def unsafe_compute_mask_ptr(self, jobs, *args):
        self.calls.append(("plain", len(jobs)))
        return self.executor.unsafe_compute_mask_ptr(jobs, *args)

    def unsafe_compute_mask_ptr_with_draft_token(self, jobs, *args):
        self.calls.append(("drafts", sum(len(d) + 1 for _, _, d in jobs)))
        return self.executor.unsafe_compute_mask_ptr_with_draft_token(jobs, *args)


LAZY = constrain.Constraint('start: "a" /[0-9]{1,6}/ "."', patterns=(("x(a)", False),))
"""A text trigger: the grammar starts at the "a" of the first "xa" of the reply (llama.cpp's lazy grammars)."""


def constrained(s, cons):
    """A Constrained of the setup's grammars, with the token texts and the tokenizer that text triggers read."""
    return constrain.Constrained(cons, s.grammars.compile(cons.grammar), s.eos, None, s.grammars.token_text,
                                 s.grammars.tokenize)


def step_cases(s):
    """Constraints of a step's requests with a reply path of each: JSON without and with reasoning, a named tool call,
    tool_choice auto (free reasoning and text, then the call tag that starts the grammar) and a text trigger (free
    text, then "xa", whose "a" starts the grammar). The paths take random tokens that the grammar allows (seeded)."""
    ids = lambda t: s.tok.encode(t).ids
    rng = np.random.default_rng(7)
    cases = [(constraint(s.fmt, forced=False, single=False, json_schema=SCHEMA, tools=None, thinking=False), []),
             (constraint(s.fmt, forced=False, single=False, json_schema=SCHEMA, tools=None, thinking=True),
              ids("I think.") + [s.fmt.ids["think_end"]]),
             (constraint(s.fmt, forced=True, single=True, json_schema=None, tools=TOOLS[:1], thinking=True),
              ids("Weather.") + [s.fmt.ids["think_end"]]),
             (constraint(s.fmt, forced=False, single=False, json_schema=None, tools=TOOLS, thinking=True),
              ids("I may <tool_call>.") + [s.fmt.ids["think_end"]] + ids("\n\nSure.\n\n") + [s.fmt.ids["call"]]),
             (LAZY, ids("Free <tool_call> text, then xa"))]
    out = []
    for cons, lead in cases:
        c = constrained(s, cons)
        path = []
        bits = np.zeros((1, s.grammars.words), np.int32)
        while len(path) < 40:
            if c.state != constrain.GRAMMAR or (lead and len(path) < len(lead)):
                t = lead[len(path)] if len(path) < len(lead) else ids("x")[0]
            else:
                assert c.masks([], bits) == [True]
                ok = [t for t in range(WIDTH) if constrain.allowed(bits[0], t) and t not in s.eos]
                if not ok:
                    break
                t = int(rng.choice(ok))
            path.append(t)
            c.advance([t])
            assert c.failed is None
        out.append((cons, path, len(lead)))
    return out


def test_the_masks_of_a_step_match_one_request_at_a_time(setup):
    """constrain.fill (the masks of all requests of a step at the same time, on the executor's threads) gives the
    rows and masks of the requests one after another (serial_masks), for drafts that the grammar allows, a refused
    draft, drafts past the end token and drafts before and across the trigger of tool_choice auto; the matchers end
    where they started."""
    cases = step_cases(setup)
    ref = [constrained(setup, cons) for cons, _, _ in cases]
    got = [constrained(setup, cons) for cons, _, _ in cases]
    rng = np.random.default_rng(3)
    k, words, end = 5, setup.grammars.words, setup.eos[0]
    for p in range(40):
        variants = []
        for _, path, _ in cases:
            d = path[p : p + k]
            bad = list(d)
            if bad:
                bad[int(rng.integers(len(bad)))] = int(rng.integers(WIDTH))
            variants.append([d, bad, path[p : p + 2] + [end, end] + path[p + 2 : p + 3], []])
        for v in range(4):
            drafts = [variants[i][v] for i in range(len(cases))]
            out = np.full((len(cases) * (k + 1), words), 7, dtype=np.int32)
            jobs = [(c, d, i * (k + 1)) for i, (c, d) in enumerate(zip(got, drafts))]
            has = setup.grammars.fill(jobs, out)
            for i, (c, d) in enumerate(zip(ref, drafts)):
                want = np.zeros((len(d) + 1, words), np.int32)
                rows = serial_masks(c, d, want)
                assert has[i] == rows, (i, p, v, d)
                for j, on in enumerate(rows):
                    if on:
                        assert np.array_equal(out[i * (k + 1) + j], want[j]), (i, p, v, j)
        for i, (_, path, _) in enumerate(cases):
            if p < len(path):
                ref[i].advance([path[p]])
                got[i].advance([path[p]])
                assert ref[i].failed is None and got[i].failed is None and ref[i].state == got[i].state


def test_a_step_computes_the_masks_of_its_requests_together(setup, monkeypatch):
    """The steps outside the graphs (Engine._sample, the verify steps of Engine._spec_decode) and the speculative
    graph rows (Engine._spec_rows) give the matchers of all constrained requests of a step to the executor in one
    call, and each request's rows take the masks of serial_masks."""
    counter = CountingExecutor(setup.grammars.executor)
    monkeypatch.setattr(setup.grammars, "executor", counter)
    cases = step_cases(setup)
    model = Adversary(setup.tok, setup.eos, 5)
    eng = stand_in(setup, model)

    def requests():
        """One request per case, 3 drafts each (tool_choice auto: drafts across the call tag), and a reference
        matcher at the same place."""
        reqs, refs = [], []
        for i, (cons, path, lead) in enumerate(cases):
            at = lead - 2 if cons.triggers or cons.patterns else min(len(path) - 4, 12)
            params = SamplingParams(temperature=0.0, max_tokens=400, constraint=cons)
            r = Request(f"r{i}", [5, 6, 7], params, generator=torch.Generator(), grammar=eng._grammar(cons))
            r.output = list(path[:at])
            r.grammar.advance(path[:at])
            r.draft = path[at : at + 3]
            r.status, r.slot, r.computed = Status.RUNNING, i, r.length - 1
            ref = constrained(setup, cons)
            ref.advance(path[:at])
            reqs.append(r)
            refs.append(ref)
        return reqs, refs

    reqs, refs = requests()
    assert all(r.grammar.needs(r.draft) for r in reqs) and not any(r.grammar.needs([]) for r in reqs[-2:])
    logits = model.logits(len(reqs) * 4)
    want = logits.clone()
    for i, (r, ref) in enumerate(zip(reqs, refs)):
        bits = np.zeros((4, setup.grammars.words), np.int32)
        rows = serial_masks(ref, r.draft, bits)
        keep = constrain.unpack(torch.from_numpy(bits), WIDTH)
        for j, on in enumerate(rows):
            if on:
                want[i * 4 + j] = want[i * 4 + j].masked_fill(~keep[j], float("-inf"))
    computed = sum(len(r.draft) - r.grammar.plan(r.draft)[0] + 1 for r in reqs)
    eng._masks(logits, [i * 4 for i in range(len(reqs))], reqs, [r.draft for r in reqs])
    assert counter.calls == [("drafts", computed)] and torch.equal(logits, want)
    counter.calls.clear()
    eng._sample([Work(r, r.length - 1, 1, "last") for r in reqs], model.logits(len(reqs)), {})
    assert counter.calls == [("plain", len(reqs) - 2)]
    from seventy.engine.spec_graphs import PLAIN

    eng.runner.spec_graphs = SimpleNamespace(bucket=lambda n: n, choose=lambda n, conf, most: 4, block=4, top=2)
    counter.calls.clear()
    reqs, refs = requests()
    work = [Work(r, r.length - 1, 4, "all", [r.last_token] + r.draft) for r in reqs]
    rows, verify, jobs = eng._spec_rows(work)
    assert verify != PLAIN and counter.calls == [] and [row["mask_base"] for row in rows] == [0, 4, 8, 12, 16]
    board = constrain.MaskBoard(len(reqs) * 4, setup.grammars.words, register=False)
    board.rows[:] = 0
    eng._post_masks(board, jobs, 9)
    assert counter.calls == [("drafts", computed)] and int(board.value[0]) == 9
    for row, r, ref in zip(rows, reqs, refs):
        bits = np.zeros((4, setup.grammars.words), np.int32)
        has = serial_masks(ref, r.draft, bits)
        assert any(has)
        got = board.rows[row["mask_base"] : row["mask_base"] + 4]
        assert all(np.array_equal(got[j], bits[j] if has[j] else np.full_like(bits[j], -1)) for j in range(4))


class GraphStand:
    """The speculative graphs of a stand-in engine step (Engine._spec_decode with spec_graphs): a MaskBoard in plain
    memory; spec_step and to_host (to_host_start) check where the host is with the masks of the step when the step
    starts and when it ends (launches: the board's step number at each start; check: called at the end with the
    board)."""

    def __init__(self, rows: int, words: int, check):
        self.board = constrain.MaskBoard(rows, words, register=False)
        self.block, self.top = 4, 2
        self.launches, self.check, self.out = [], check, None

    def bucket(self, n):
        return n

    def choose(self, n, conf, most):
        return 4

    def observe(self, *args):
        pass

    def spec_step(self, rows, verify, mask_step):
        self.launches.append((int(self.board.value[0]), mask_step, [r.get("mask_base") for r in rows]))
        return "launched"

    def to_host(self, launched):
        assert launched == "launched"
        self.check(self.board)
        return self.out

    def to_host_start(self, launched, part=0):
        return self.to_host(launched), None


def graph_step(setup, monkeypatch, reqs, check):
    """One speculative graph step of reqs (3 drafts each) in a stand-in engine with GraphStand; every request keeps
    its first draft (a token of its path). Returns the GraphStand."""
    eng = stand_in(setup, Adversary(setup.tok, setup.eos, 5))
    g = GraphStand(len(reqs) * 4, setup.grammars.words, check)
    g.out = {"n": torch.zeros(len(reqs), dtype=torch.long),
             "new": torch.tensor([[r.draft[0], 0, 0, 0] for r in reqs]),
             "drafts": torch.tensor([r.draft for r in reqs]), "probs": torch.zeros(len(reqs), 3, 2),
             "cand": torch.zeros(len(reqs), 3, 2, dtype=torch.long)}
    eng.runner.spec_graphs = g
    monkeypatch.setattr(eng.runner, "spec_step", g.spec_step, raising=False)
    work = [Work(r, r.length - 1, 4, "all", [r.last_token] + r.draft) for r in reqs]
    eng._spec_decode(work, {})
    return g


def step_requests(setup, at_most: int = 12):
    """One request per case of step_cases at a point of its path with 3 drafts of the path, and its reference masks
    (serial_masks) [4, words] and rows."""
    reqs, want = [], []
    for i, (cons, path, lead) in enumerate(step_cases(setup)):
        at = lead - 2 if cons.triggers or cons.patterns else min(len(path) - 4, at_most)
        params = SamplingParams(temperature=0.0, max_tokens=400, constraint=cons)
        c = constrained(setup, cons)
        assert c.m is not None
        r = Request(f"r{i}", [5, 6, 7], params, generator=torch.Generator(), grammar=c)
        r.output = list(path[:at])
        c.advance(path[:at])
        r.draft = path[at : at + 3]
        r.status, r.slot, r.computed = Status.RUNNING, i, r.length - 1
        ref = constrained(setup, cons)
        ref.advance(path[:at])
        bits = np.zeros((4, setup.grammars.words), np.int32)
        has = serial_masks(ref, r.draft, bits)
        bits[[j for j in range(4) if not has[j]]] = -1
        reqs.append(r)
        want.append(bits)
    return reqs, want


def test_graph_steps_compute_their_masks_while_the_step_runs(setup, monkeypatch):
    """A speculative graph step starts before its masks exist (board step number below the step's); the host then
    computes them into the board and writes the step's number before it waits for the step's end; every request's
    rows hold its masks (rows without a mask allow every token)."""
    reqs, want = step_requests(setup)
    assert all(r.grammar.compiled for r in reqs)
    kept = [r.draft[0] for r in reqs]
    seen = []

    def check(board):
        seen.append(int(board.value[0]))
        for i, bits in enumerate(want):
            assert np.array_equal(board.rows[i * 4 : i * 4 + 4], bits)

    g = graph_step(setup, monkeypatch, reqs, check)
    assert g.launches == [(0, 1, [0, 4, 8, 12, 16])] and seen == [1]
    assert [r.output[-1] for r in reqs] == kept and all(r.grammar.failed is None for r in reqs)


def test_a_graph_step_of_a_matcher_still_compiling_gets_its_masks_before_it_starts(setup, monkeypatch):
    """When a matcher is still compiling, the host computes the masks before the step starts (the GPUs would wait for
    the compilation in the step)."""
    import threading
    from concurrent.futures import Future

    reqs, want = step_requests(setup)
    late = Future()
    ready = reqs[0].grammar.m
    reqs[0].grammar._m = late
    threading.Timer(0.2, late.set_result, (ready,)).start()
    assert not reqs[0].grammar.compiled

    def check(board):
        for i, bits in enumerate(want):
            assert np.array_equal(board.rows[i * 4 : i * 4 + 4], bits)

    g = graph_step(setup, monkeypatch, reqs, check)
    assert g.launches == [(1, 1, [0, 4, 8, 12, 16])]


def test_a_failed_mask_computation_still_releases_the_step(setup, monkeypatch):
    """When the masks of a started step fail, the host still writes the step's number (rows that allow every token),
    so that no GPU waits; the error goes on to the engine."""
    reqs, _ = step_requests(setup)

    def fail(jobs, out):
        out[:] = 0
        raise RuntimeError("mask failure")

    eng = stand_in(setup, Adversary(setup.tok, setup.eos, 5))
    g = GraphStand(len(reqs) * 4, setup.grammars.words, lambda board: None)
    eng.runner.spec_graphs = g
    monkeypatch.setattr(eng.runner, "spec_step", g.spec_step, raising=False)
    monkeypatch.setattr(eng._grammars, "fill", fail)
    work = [Work(r, r.length - 1, 4, "all", [r.last_token] + r.draft) for r in reqs]
    with pytest.raises(RuntimeError, match="mask failure"):
        eng._spec_decode(work, {})
    assert g.launches == [(0, 1, [0, 4, 8, 12, 16])] and int(g.board.value[0]) == 1
    assert bool((g.board.rows[:16] == -1).all())


def test_a_step_whose_graph_gave_up_on_its_masks_is_dropped(setup, monkeypatch):
    """A graph that waited past the time limit for its masks marks the board's abort word: the engine stops with the
    reason and returns none of the step's tokens."""
    reqs, _ = step_requests(setup)
    before = [list(r.output) for r in reqs]

    def gave_up(board):
        board.abort.numpy()[0] = 1

    with pytest.raises(RuntimeError, match="waited more than"):
        graph_step(setup, monkeypatch, reqs, gave_up)
    assert [r.output for r in reqs] == before


def test_ranks_share_the_mask_board(tmp_path, monkeypatch):
    """With tensor-parallel ranks the board is one shared file that every rank maps (made by all ranks at once over
    the process group's store) and that rank 0 removes once all have mapped it: what rank 0 writes and posts, rank 1
    reads."""
    import itertools
    import multiprocessing as mp

    from torch.distributed import TCPStore

    from seventy.engine import distributed
    from seventy.parallel import Parallel

    store = TCPStore("127.0.0.1", 0, 2, is_master=True, wait_for_workers=False)
    monkeypatch.setattr(distributed, "_store", store)
    monkeypatch.setattr(distributed, "_keys", itertools.count())
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    p = ctx.Process(target=_rank1_board, args=(store.port, child))
    p.start()
    try:
        board = constrain.MaskBoard(3, 40, Parallel(rank=0, size=2), register=False)
        path = store.get("seventy/masks/0/page").decode()
        import os

        assert not os.path.exists(path)
        rows = np.random.default_rng(3).integers(-2**31, 2**31 - 1, (3, 40)).astype(np.int32)
        board.rows[:] = rows
        board.post(1)
        assert parent.poll(60)
        got = parent.recv()
        assert np.array_equal(got, rows)
    finally:
        p.join(60)
    assert p.exitcode == 0


def _rank1_board(port, conn):
    """Rank 1 of test_ranks_share_the_mask_board: maps the board, waits for step 1, sends its rows back."""
    import itertools
    import time

    from torch.distributed import TCPStore

    from seventy.engine import distributed
    from seventy.parallel import Parallel

    distributed._store = TCPStore("127.0.0.1", port, 2, is_master=False)
    distributed._keys = itertools.count()
    board = constrain.MaskBoard(3, 40, Parallel(rank=1, size=2), register=False)
    end = time.time() + 60
    while int(board.value[0]) < 1 and time.time() < end:
        time.sleep(0.01)
    conn.send(board.rows.copy())


def test_requests_without_a_grammar_take_no_grammar_work(setup, monkeypatch):
    """A step of requests without a constraint asks no matcher and changes no logits."""
    model = Adversary(setup.tok, setup.eos, 3)
    eng = stand_in(setup, model)
    called = []
    monkeypatch.setattr(eng, "_masks", lambda *a, **k: called.append(a))
    r = Request("r", [1, 2], SamplingParams(temperature=0.0, max_tokens=4), generator=torch.Generator())
    r.status = Status.RUNNING
    logits = model.logits(1)
    before = logits.clone()
    eng._sample([Work(r, r.length - 1, 1, "last")], logits, {})
    assert not called and torch.equal(logits, before) and r.output == [int(before.argmax())]


def test_logprobs_stay_those_of_the_model(setup):
    """The logprobs of a constrained reply are those of the model's own distribution, not of the masked one."""
    cons = constraint(setup.fmt, forced=False, single=False, json_schema=SCHEMA, tools=None, thinking=False)
    model = Adversary(setup.tok, setup.eos, 5)
    eng = stand_in(setup, model)
    params = SamplingParams(temperature=0.0, max_tokens=8, logprobs=1, constraint=cons)
    r = Request("r", [1, 2], params, generator=torch.Generator(), grammar=eng._grammar(cons))
    r.status = Status.RUNNING
    logits = model.logits(1)
    raw = torch.log_softmax(logits[0].clone(), -1)
    eng._sample([Work(r, r.length - 1, 1, "last")], logits, {})
    lp = r.logprobs[0]
    assert lp.token == r.output[0] and lp.token != int(raw.argmax())
    assert abs(lp.logprob - float(raw[lp.token])) < 1e-5 and lp.top[0][0] == int(raw.argmax())


def test_min_tokens_and_ignore_eos_are_refused_with_a_grammar(setup):
    cons = constraint(setup.fmt, forced=False, single=False, json_schema=SCHEMA, tools=None, thinking=False)
    for bad in (dict(min_tokens=3), dict(ignore_eos=True)):
        with pytest.raises(ValueError, match="min_tokens and ignore_eos"):
            SamplingParams(constraint=cons, **bad).check()


def test_the_constraint_travels_as_a_dict():
    """The API process sends the sampling parameters as a dict (dataclasses.asdict)."""
    from dataclasses import asdict

    p = SamplingParams(constraint=constrain.Constraint("start: \"a\"\n", (3,), (4,), (5, 6, (("f", ("a", "b")),))))
    q = SamplingParams(**asdict(p))
    assert q.constraint == p.constraint and isinstance(q.constraint, constrain.Constraint)
    r = SamplingParams(**json.loads(json.dumps(asdict(p))))
    assert r.constraint == p.constraint


def test_graph_masks_follow_the_kernel_reference():
    """seventy_apply_penalties' grammar masks (reference_penalties): rows with a mask row lose the refused tokens
    after the penalties, rows of -1 keep their values, forced rows take their forced token."""
    from seventy.engine.penalties import reference_penalties

    g = torch.Generator().manual_seed(1)
    rows, width, lo = 6, 70, 30
    logits = torch.randn(rows, width, generator=g)
    counts = torch.randint(0, 2, (2, width + 1), generator=g, dtype=torch.int32)
    prompt = torch.zeros(2, width + 1, dtype=torch.uint8)
    bits = torch.randint(-2**31, 2**31 - 1, (2, (lo + width + 31) // 32), generator=g, dtype=torch.int64).int()
    mask_row = torch.tensor([0, -1, 1, 0, -1, 1], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    pres, freq, rep = torch.tensor([0.0, 0.5]), torch.tensor([0.0, 0.1]), torch.tensor([1.0, 1.2])
    force = (torch.tensor([2, 9], dtype=torch.int32), torch.tensor([[lo + 3], [0]]), torch.tensor([1, 0],
                                                                                                  dtype=torch.int32),
             torch.tensor([-1, -1]))
    tokens = torch.randint(lo, lo + width, (2, 3), generator=g)
    out = reference_penalties(logits, counts, prompt, slots, tokens, 3, lo, pres, freq, rep, None, force,
                              (bits, mask_row))
    plain = reference_penalties(logits, counts, prompt, slots, tokens, 3, lo, pres, freq, rep, None, force)
    keep = constrain.unpack(bits, lo + width)[:, lo:]
    for r in range(rows):
        if r == 2:
            assert torch.equal(out[r], plain[r]) and int(out[r].argmax()) == 3
        elif mask_row[r] < 0:
            assert torch.equal(out[r], plain[r])
        else:
            k = keep[int(mask_row[r])]
            assert torch.equal(out[r][k], plain[r][k]) and bool(torch.isneginf(out[r][~k]).all())


@pytest.mark.gpu
def test_the_kernel_masks_rows_as_the_reference():
    """The CUDA kernel of the penalties with grammar masks against reference_penalties, with drafts, a penalty
    window, forced tokens and a vocabulary shard."""
    from seventy.engine.penalties import reference_penalties
    from seventy.ops import kernels, kernels_available

    if not torch.cuda.is_available() or not kernels_available():
        pytest.skip("needs a CUDA GPU and the kernel library")
    g = torch.Generator().manual_seed(2)
    b, k1, width, lo = 3, 4, 9000, 5000
    rows = b * k1
    logits = torch.randn(rows, width, generator=g)
    counts = torch.randint(0, 3, (4, width + 1), generator=g, dtype=torch.int32)
    prompt = torch.randint(0, 2, (4, width + 1), generator=g, dtype=torch.uint8)
    tokens = torch.randint(lo, lo + width, (b, k1), generator=g)
    leaving = torch.randint(-1, lo + width, (b, k1), generator=g)
    bits = torch.randint(-2**31, 2**31 - 1, (5, (lo + width + 31) // 32), generator=g, dtype=torch.int64).int()
    mask_row = torch.tensor([0, 1, 2, -1, -1, 3, 4, 0, 2, -1, 1, 4], dtype=torch.int32)
    slots = torch.tensor([0, 2, 3], dtype=torch.int32)
    pres, freq, rep = torch.tensor([0.0, 0.4, 0.0]), torch.tensor([0.0, 0.2, 0.0]), torch.tensor([1.0, 1.3, 1.0])
    force = (torch.tensor([1, 99, 2], dtype=torch.int32), torch.tensor([[lo + 7, lo + 8], [0, 0], [lo + 1, 0]]),
             torch.tensor([2, 0, 1], dtype=torch.int32), torch.tensor([-1, -1, -1]))
    ref = reference_penalties(logits, counts, prompt, slots, tokens, k1, lo, pres, freq, rep, leaving, force,
                              (bits, mask_row))
    dev = torch.device("cuda")
    got = logits.to(dev)
    kernels.apply_penalties(got, counts.to(dev), prompt.to(dev), slots.to(dev), tokens.to(dev), k1, lo, pres.to(dev),
                            freq.to(dev), rep.to(dev), leaving.to(dev), tuple(t.to(dev) for t in force),
                            (bits.to(dev), mask_row.to(dev)))
    assert torch.equal(got.cpu(), ref)


@pytest.mark.gpu
def test_the_token_mask_kernel_matches_the_torch_masks():
    """seventy_apply_token_mask (the masks of the steps outside the speculative graphs) gives the logits of the
    PyTorch path of constrain.apply_masks: masked rows lose exactly the refused tokens, other rows keep theirs. One
    MaskStage over two steps (its host rows written again after the copy of the step before) gives the same."""
    from seventy.ops import kernels_available

    if not torch.cuda.is_available() or not kernels_available():
        pytest.skip("needs a CUDA GPU and the kernel library")
    g = torch.Generator().manual_seed(4)
    rows, width = 6, 248320
    words = (width + 31) // 32
    logits = torch.randn(rows, width, generator=g)
    bits = torch.randint(-2**31, 2**31 - 1, (3, words), generator=g, dtype=torch.int64).int().numpy()
    picked = [0, 2, 5]
    ref = logits.clone()
    constrain.apply_masks(ref, picked, bits)
    got = logits.cuda()
    constrain.apply_masks(got, picked, bits)
    assert torch.equal(got.cpu(), ref)
    keep = constrain.unpack(torch.from_numpy(bits), width)
    assert bool(torch.isneginf(ref[2][~keep[1]]).all()) and torch.equal(ref[2][keep[1]], logits[2][keep[1]])
    assert torch.equal(ref[1], logits[1])
    stage = constrain.MaskStage(words)
    steps = [(picked, logits.cuda()) for picked in ([1, 3, 4], [5, 0])]
    refs = []
    for picked, got in steps:
        bits = torch.randint(-2**31, 2**31 - 1, (len(picked), words), generator=g, dtype=torch.int64).int().numpy()
        stage.take(len(picked), rows)[:] = bits
        index = np.full(rows, -1, dtype=np.int32)
        index[picked] = np.arange(len(picked), dtype=np.int32)
        stage.apply(got, len(picked), index)
        refs.append(logits.clone())
        constrain.apply_masks(refs[-1], picked, bits)
    for (_, got), ref in zip(steps, refs):
        assert torch.equal(got.cpu(), ref)


def _board_penalties(board, logits, mask_row, lo, want):
    """The masked penalties of a speculative graph on logits (no penalty values): wait for the board's step want, then
    the masks of board rows mask_row (the graph body of the board tests)."""
    from seventy.ops import kernels

    rows, width = logits.shape
    dev = logits.device
    counts = torch.zeros(1, width + 1, dtype=torch.int32, device=dev)
    prompt = torch.zeros(1, width + 1, dtype=torch.uint8, device=dev)
    zeros = torch.zeros(rows, device=dev)
    slots = torch.zeros(rows, dtype=torch.int32, device=dev)
    graph = torch.cuda.CUDAGraph()

    def body():
        board.wait(want)
        kernels.apply_penalties(logits, counts, prompt, slots, None, 1, lo, zeros, zeros, zeros + 1, None, None,
                                (board.bits, mask_row))

    side = torch.cuda.Stream(dev)
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        body()
    torch.cuda.current_stream(dev).wait_stream(side)
    with torch.cuda.graph(graph):
        body()
    return graph


def _masked_reference(base, bits, mask_row, lo):
    from seventy.engine.penalties import reference_penalties

    rows, width = base.shape
    return reference_penalties(base, torch.zeros(1, width + 1, dtype=torch.int32),
                               torch.zeros(1, width + 1, dtype=torch.uint8), torch.zeros(rows, dtype=torch.int32),
                               None, 1, lo, torch.zeros(rows), torch.zeros(rows), torch.ones(rows), None, None,
                               (torch.from_numpy(bits), mask_row.cpu()))


@pytest.mark.gpu
def test_a_graph_waits_for_the_masks_of_its_step():
    """The penalties of a captured graph wait for the board's step number: a replay that starts before the host has
    written its masks does not end until the host posts the step, and it applies the masks written after its start
    (at the next step too: no stale reads of the board's mapped host memory). Step 0 does not wait."""
    import time

    from seventy.ops import kernels_available

    if not torch.cuda.is_available() or not kernels_available():
        pytest.skip("needs a CUDA GPU and the kernel library")
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(6)
    rows, width, lo = 4, 20000, 4160
    words = (lo + width + 31) // 32
    board = constrain.MaskBoard(3, words)
    base = torch.randn(rows, width, generator=g)
    logits = base.to(dev)
    mask_row = torch.tensor([0, -1, 2, 1], dtype=torch.int32, device=dev)
    want = torch.zeros(1, dtype=torch.long, device=dev)
    graph = _board_penalties(board, logits, mask_row, lo, want)
    for step in range(1, 21):
        logits.copy_(base)
        want.fill_(step)
        graph.replay()
        done = torch.cuda.Event()
        done.record()
        time.sleep(0.3 if step < 3 else 0.01)
        assert not done.query()
        bits = torch.randint(-2**31, 2**31 - 1, (3, words), generator=g, dtype=torch.int64).int().numpy()
        board.rows[:] = bits
        board.post(step)
        done.synchronize()
        assert torch.equal(logits.cpu(), _masked_reference(base, bits, mask_row, lo)), step
    logits.copy_(base)
    want.fill_(0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(logits.cpu(), _masked_reference(base, bits, mask_row, lo)) and board.failure() is None


@pytest.mark.gpu
def test_a_dropped_board_unregisters_its_memory():
    """A board that is dropped unregisters its page-locked memory before the mapping goes: new boards (which may get
    the same addresses) and other page-locked memory register again."""
    import gc

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    for _ in range(6):
        board = constrain.MaskBoard(4, 1000)
        board.rows[:] = -1
        del board
        gc.collect()
    assert torch.empty(1 << 20, dtype=torch.uint8).pin_memory().is_pinned()


@pytest.mark.gpu
def test_a_graph_that_waits_too_long_for_its_masks_marks_the_board():
    """A wait past its time limit writes the abort word and lets the stream go on; failure() gives the reason."""
    from seventy.ops import kernels, kernels_available

    if not torch.cuda.is_available() or not kernels_available():
        pytest.skip("needs a CUDA GPU and the kernel library")
    board = constrain.MaskBoard(1, 8)
    board.post(4)
    kernels.wait_host_value(board.value, board.abort, torch.tensor([5], device="cuda"), 50_000_000)
    torch.cuda.synchronize()
    assert "waited more than" in board.failure()


@pytest.mark.gpu
def test_every_rank_reads_the_masks_that_rank_0_posts(monkeypatch):
    """Two ranks (processes; the second GPU when there is one): rank 1's graph starts and waits; rank 0 then writes
    the masks into the shared board and posts the step; rank 1 applies exactly those masks to its vocabulary shard."""
    import itertools
    import multiprocessing as mp
    import time

    from torch.distributed import TCPStore

    from seventy.engine import distributed
    from seventy.ops import kernels_available
    from seventy.parallel import Parallel

    if not torch.cuda.is_available() or not kernels_available():
        pytest.skip("needs a CUDA GPU and the kernel library")
    rows, width, lo = 4, 20000, 4160
    words = (lo + width + 31) // 32
    g = torch.Generator().manual_seed(8)
    base = torch.randn(rows, width, generator=g)
    mask_row = torch.tensor([1, 0, -1, 2], dtype=torch.int32)
    store = TCPStore("127.0.0.1", 0, 2, is_master=True, wait_for_workers=False)
    monkeypatch.setattr(distributed, "_store", store)
    monkeypatch.setattr(distributed, "_keys", itertools.count())
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    p = ctx.Process(target=_rank1_masks, args=(store.port, torch.cuda.device_count() - 1, child, base, mask_row, lo,
                                               words))
    p.start()
    try:
        board = constrain.MaskBoard(3, words, Parallel(rank=0, size=2))
        assert parent.poll(120) and parent.recv() == "started"
        time.sleep(0.3)
        assert parent.poll(0) is False
        bits = torch.randint(-2**31, 2**31 - 1, (3, words), generator=g, dtype=torch.int64).int().numpy()
        board.rows[:] = bits
        board.post(1)
        assert parent.poll(120)
        got = torch.from_numpy(parent.recv())
        assert torch.equal(got, _masked_reference(base, bits, mask_row, lo))
    finally:
        p.join(120)
    assert p.exitcode == 0


def _rank1_masks(port, device, conn, base, mask_row, lo, words):
    """Rank 1 of test_every_rank_reads_the_masks_that_rank_0_posts. It sends its logits as a NumPy array: a torch
    tensor goes through the pipe as a handle to shared memory, which the other process can open only while this
    process lives."""
    import itertools

    from torch.distributed import TCPStore

    from seventy.engine import distributed
    from seventy.parallel import Parallel

    torch.cuda.set_device(device)
    dev = torch.device("cuda", device)
    distributed._store = TCPStore("127.0.0.1", port, 2, is_master=False)
    distributed._keys = itertools.count()
    board = constrain.MaskBoard(3, words, Parallel(rank=1, size=2))
    logits = base.to(dev)
    want = torch.zeros(1, dtype=torch.long, device=dev)
    graph = _board_penalties(board, logits, mask_row.to(dev), lo, want)
    logits.copy_(base)
    want.fill_(1)
    graph.replay()
    conn.send("started")
    torch.cuda.synchronize(dev)
    conn.send(logits.cpu().numpy())


@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("request_fields", [
    {"grammar": 'root ::= ("yes" | "no") " " [0-9] [0-9]'},
    {"structured_outputs": {"regex": "(yes|no) [0-9]{2}"}},
    {"structured_outputs": {"choice": ["yes 42", "no 07"]}},
])
def test_the_request_grammar_fields_constrain_the_content(setup, request_fields, drafts):
    """llama.cpp's grammar (GBNF) and vLLM's structured_outputs regex and choice become the content's grammar
    (seventy.api.fields._formats, ReplyRules, the sub-grammar @user after the reasoning): every reply's content
    matches it, with and without drafts."""
    import re

    from seventy.api import fields
    from seventy.api.reply_rules import ReplyRules

    body = fields.normalize({"messages": [], **request_fields}, fields.CHAT)
    cons = ReplyRules(body).constraint(setup.fmt, None, thinking=True)
    for seed in range(3):
        out, reason = run(setup, cons, SamplingParams(max_tokens=200, temperature=1.0), seed, drafts)
        reply = text(setup, out)
        assert reason == "stop", (request_fields, seed, reply)
        got = OutputParser(reasoning=True, tools=None).feed(reply, final=True).content
        assert re.fullmatch(r"(yes|no) [0-9]{2}", got), (request_fields, seed, reply)


@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("request_fields", [
    {"grammar": 'root ::= ("yes" | "no") " " [0-9] [0-9]'},
    {"structured_outputs": {"regex": "(yes|no) [0-9]{2}"}},
    {"json_schema": SCHEMA},
    {"response_format": {"type": "json_object"}},
    {"grammar": 'root ::= "\\"" [0-9]+ "."', "grammar_lazy": True, "grammar_triggers": [{"type": 2, "value": '(")'}]},
])
def test_completion_requests_follow_their_format(setup, request_fields, drafts):
    """Completion requests (seventy.api.fields._formats, ReplyRules.text_constraint): the reply text is the grammar's
    text, the JSON value (of the schema), or free text up to the trigger of a lazy grammar and the grammar's text
    from there; with and without drafts."""
    import re

    from seventy.api import fields
    from seventy.api.reply_rules import ReplyRules

    body = fields.normalize({"prompt": "x", **request_fields}, fields.COMPLETIONS)
    cons = ReplyRules(body).text_constraint(setup.tok)
    for seed in range(3):
        out, reason = run(setup, cons, SamplingParams(max_tokens=300, temperature=1.0), seed, drafts)
        reply = text(setup, out)
        assert reason == "stop", (request_fields, seed, reply)
        if "grammar_lazy" in request_fields:
            at = reply.find('"')
            assert at < 0 or re.fullmatch(r'"[0-9]+\.', reply[at:]), (seed, reply)
        elif "json_schema" in request_fields:
            assert mismatch(json.loads(reply), SCHEMA) is None, reply
        elif "response_format" in request_fields:
            assert isinstance(json.loads(reply), (dict, list)), reply
        else:
            assert re.fullmatch(r"(yes|no) [0-9]{2}", reply), (request_fields, seed, reply)
