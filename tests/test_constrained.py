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

    eng.scheduler = SimpleNamespace(finish=finish)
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

    p = SamplingParams(constraint=constrain.Constraint("start: \"a\"\n", (3,), (4,)))
    q = SamplingParams(**asdict(p))
    assert q.constraint == p.constraint and isinstance(q.constraint, constrain.Constraint)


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
    PyTorch path of constrain.apply_masks: masked rows lose exactly the refused tokens, other rows keep theirs."""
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
