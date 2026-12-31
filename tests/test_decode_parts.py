"""Decode steps of more than 64 rows run in parts (engine.step_parts), and the parts are pipelined
(Engine._decode_parts): the graph of every part is queued before the host reads the tokens of the first part, and
the tokens are those of parts that run one after the other."""

from collections import defaultdict
from types import SimpleNamespace

import torch

from seventy.engine.engine import Engine, step_parts
from seventy.engine.sampling import SamplingParams
from seventy.engine.scheduler import Request, Status, Work

VOCAB = 300


def params_of(i: int) -> SamplingParams:
    """Greedy, sampled outside sample_top (no filter), sampled with top_p (sample_top, inexact on flat logits: the
    host path then reads the logits again) and greedy with logprobs, in turn."""
    kind = i % 4
    if kind == 0:
        return SamplingParams(temperature=0.0, max_tokens=100)
    if kind == 1:
        return SamplingParams(temperature=0.8, max_tokens=100)
    if kind == 2:
        return SamplingParams(temperature=0.8, top_p=0.9, max_tokens=100)
    return SamplingParams(temperature=0.0, max_tokens=100, logprobs=2)


class Runner:
    """A decode runner stand-in: the logits of a row depend only on its request (its slot and output length), and with
    shared every part's logits are rows of one buffer that the next part writes, as a CUDA graph's output buffer.
    tokens_seen: the output tokens of all requests when each part was queued."""

    def __init__(self, requests: list[Request], shared: bool):
        self.requests, self.shared = requests, shared
        self.buffer = torch.zeros(64, VOCAB)
        self.penalized: list[bool] = []
        self.tokens_seen: list[int] = []

    def run_decode(self, part: list[Work]) -> torch.Tensor:
        self.tokens_seen.append(sum(len(r.output) for r in self.requests))
        rows = [torch.randn(VOCAB, generator=torch.Generator().manual_seed(1000 * w.request.slot
                                                                          + len(w.request.output))) * 0.05
                for w in part]
        self.penalized = [False] * len(part)
        if not self.shared:
            return torch.stack(rows)
        self.buffer[: len(part)] = torch.stack(rows)
        return self.buffer[: len(part)]


def engine(n: int, shared: bool) -> tuple[Engine, list[Request]]:
    """A stand-in engine (Engine._decode_parts without a model) with n running requests."""
    reqs = []
    for i in range(n):
        r = Request(f"r{i}", [5, 6, 7], params_of(i), generator=torch.Generator().manual_seed(i))
        r.status, r.slot, r.computed = Status.RUNNING, i, 2
        reqs.append(r)
    eng = Engine.__new__(Engine)
    eng.device = torch.device("cpu")
    eng.eos = (0,)
    eng.config = SimpleNamespace(max_model_len=4096)
    eng.drafter = None
    eng.stats = defaultdict(int)
    eng.runner = Runner(reqs, shared)
    eng.scheduler = SimpleNamespace(finish=lambda r, reason: None, capacity=1 << 40)
    return eng, reqs


def decode(eng: Engine, reqs: list[Request], steps: int) -> dict[str, list]:
    """steps decode steps of all requests in parts of 64 rows; the tokens and logprobs of each request."""
    for _ in range(steps):
        work = [Work(r, r.length - 1, 1, "last") for r in reqs]
        eng._decode_parts(step_parts(work, graphs=True), {})
        for r in reqs:
            r.computed = r.length - 1
    return {r.id: (list(r.output), [(lp.token, lp.logprob) for lp in r.logprobs]) for r in reqs}


def test_the_parts_of_a_step_are_queued_before_the_first_part_is_sampled():
    """With 128 streams a step has two parts of 64 rows: the second part is queued before any token of the first part
    is read (Runner.tokens_seen at each queue: no token of the step yet)."""
    eng, reqs = engine(128, shared=True)
    decode(eng, reqs, 1)
    assert eng.runner.tokens_seen == [0, 0]
    assert all(len(r.output) == 1 for r in reqs)


def test_pipelined_parts_give_the_tokens_of_parts_in_sequence():
    """Every row kind (greedy, sampled outside sample_top, inexact top_p rows that sample on the host from the logits,
    logprobs) gets the same tokens and logprobs when every part writes the same logits buffer (the next part is queued
    before the first part's host work reads its logits) as with a buffer of its own per part; 3 parts of 64 rows."""
    eng, reqs = engine(192, shared=True)
    got = decode(eng, reqs, 3)
    ref_eng, ref_reqs = engine(192, shared=False)
    want = decode(ref_eng, ref_reqs, 3)
    assert eng.runner.tokens_seen[:3] == [0, 0, 0]
    assert got == want
    assert len({tuple(v[0]) for v in got.values()}) > 100


class SpecStand:
    """Speculative graphs stand-in of plain steps (no drafts above 64 rows): spec_step writes every part's outputs
    into the same tensors (a graph's output buffers), and to_host_start is SpecGraphs.to_host_start (a host set per
    part). queued: the output tokens of all requests at each spec_step."""

    def __init__(self, requests: list[Request]):
        from seventy.engine.spec_graphs import SpecGraphs

        self.requests, self.device, self.host_out, self.board = requests, torch.device("cpu"), {}, None
        self.out = {"n": torch.zeros(64, dtype=torch.long), "new": torch.zeros(64, 1, dtype=torch.long)}
        self.queued: list[int] = []
        self.to_host_start = SpecGraphs.to_host_start.__get__(self)

    def bucket(self, n):
        return 64 if n <= 64 else None

    def choose(self, n, confs, drafts):
        from seventy.engine.spec_graphs import PLAIN

        return PLAIN

    def observe(self, *args):
        pass

    def spec_step(self, rows, verify, step):
        self.queued.append(sum(len(r.output) for r in self.requests))
        for i, row in enumerate(rows):
            self.out["new"][i, 0] = 1 + row["slot"] * 7 + row["start"]
        return {k: v[: len(rows)] for k, v in self.out.items()}


class VerifyStand(SpecStand):
    """Speculative graphs stand-in of verify steps of 4 rows: sequence i takes the new tokens of NEW[i], cut as the
    graph cuts them (after its first stop token, then at its limit); observed: the arguments of each observe call."""

    NEW = ([10, 20, 30, 40], [11, 0, 31, 41], [12, 22, 32, 42])

    def __init__(self, requests: list[Request]):
        super().__init__(requests)
        self.observed: list[tuple] = []

    def choose(self, n, confs, drafts):
        return 4

    def observe(self, *args):
        self.observed.append(args)

    def spec_step(self, rows, verify, step):
        ns, news = [], []
        for i, row in enumerate(rows):
            new = self.NEW[i]
            n = next((j for j, t in enumerate(new) if t in row["stop"]), 3)
            ns.append(min(n, row["limit"] - 1))
            news.append(new)
        b = len(rows)
        return {"n": torch.tensor(ns), "new": torch.tensor(news), "drafts": torch.ones(b, 3, dtype=torch.long),
                "probs": torch.ones(b, 3, 1), "cand": torch.ones(b, 3, 1, dtype=torch.long)}


def _verify_engine(requests: list[Request]) -> tuple[Engine, VerifyStand]:
    """A stand-in engine with a drafter whose speculative steps are those of VerifyStand."""
    eng, _ = engine(0, shared=True)
    stand = VerifyStand(requests)
    eng.drafter = object()
    eng.stats["accepted_at"] = [0] * 4
    eng.runner = SimpleNamespace(spec_graphs=stand, spec_step=stand.spec_step)
    return eng, stand


def test_a_verify_step_counts_the_tokens_of_sequences_that_no_limit_or_stop_token_cuts():
    """SpecGraphs.observe gets the tokens per sequence that the drafts give: in a verify step of 4 rows, a request that
    may emit 1 more token (the last token of a prompt sent with max_tokens 1) and one whose new tokens end at its stop
    token count for the step's time only; the step's tokens are the 4 of the third sequence (1 counted sequence)."""
    reqs = []
    for i, max_tokens in enumerate((1, 100, 100)):
        r = Request(f"r{i}", [5, 6, 7], SamplingParams(temperature=0.0, max_tokens=max_tokens),
                    generator=torch.Generator().manual_seed(i))
        r.status, r.slot, r.computed, r.draft = Status.RUNNING, i, 2, [1, 2, 3, 4]
        reqs.append(r)
    eng, stand = _verify_engine(reqs)
    eng._decode_parts([[Work(r, r.computed, 4, "all", tokens=[r.last_token] + r.draft) for r in reqs]], {})
    assert [r.output for r in reqs] == [[10], [11, 0], [12, 22, 32, 42]]
    assert len(stand.observed) == 1 and stand.observed[0][:2] == (3, 4) and stand.observed[0][3:] == (4, 1)


def test_a_sequence_whose_limit_is_the_step_rows_counts_when_it_takes_the_whole_block():
    """A request that may emit exactly the step's rows (4) is not cut by its limit: when the step accepts every
    draft it ends at max_tokens and still counts (its 4 tokens are what the drafts give)."""
    r = Request("r0", [5, 6, 7], SamplingParams(temperature=0.0, max_tokens=4), generator=torch.Generator())
    r.status, r.slot, r.computed, r.draft = Status.RUNNING, 0, 2, [1, 2, 3, 4]
    eng, stand = _verify_engine([r])
    eng._decode_parts([[Work(r, r.computed, 4, "all", tokens=[r.last_token] + r.draft)]], {})
    assert r.output == [10, 20, 30, 40] and stand.observed[0][3:] == (4, 1)


def test_the_first_decode_step_after_a_prefill_step_gives_no_time():
    """The first decode step after an engine step with prefill work runs slower whatever its option (and is nearly
    always a verify step), so SpecGraphs.observe gets no time for it (None); the step after it gives its time."""
    r = Request("r0", [5, 6, 7], SamplingParams(temperature=0.0, max_tokens=100), generator=torch.Generator())
    r.status, r.slot, r.computed = Status.RUNNING, 0, 2
    eng, stand = _verify_engine([r])
    for after in (True, False):
        eng._after_prefill = after
        r.draft = [1, 2, 3, 4]
        eng._decode_parts([[Work(r, r.computed, 4, "all", tokens=[r.last_token] + r.draft)]], {})
    assert [o[2] is None for o in stand.observed] == [True, False] and r.output == [10, 20, 30, 40] * 2


def test_speculative_plain_parts_are_queued_before_the_first_part_is_read():
    """With a drafter, 192 streams give three plain parts of 64 rows: all three steps are queued before the host reads
    the first part's outputs, and each request gets the token of its own row (each part's outputs go to host tensors
    of their own before the next part writes the same output buffers)."""
    reqs = []
    for i in range(192):
        r = Request(f"r{i}", [5, 6, 7], SamplingParams(temperature=0.0, max_tokens=100),
                    generator=torch.Generator().manual_seed(i))
        r.status, r.slot, r.computed = Status.RUNNING, i, 2
        reqs.append(r)
    eng, _ = engine(0, shared=True)
    stand = SpecStand(reqs)
    eng.drafter = object()
    eng.runner = SimpleNamespace(spec_graphs=stand, spec_step=stand.spec_step)
    for step in range(2):
        work = [Work(r, r.length - 1, 1, "last") for r in reqs]
        eng._decode_parts(step_parts(work, graphs=True), {})
    assert stand.queued == [0, 0, 0, 192, 192, 192]
    assert all(r.output == [1 + r.slot * 7 + 2, 1 + r.slot * 7 + 3] for r in reqs)
    assert eng.stats["plain_steps"] == 384


def test_the_decode_graph_tables_of_slots_that_take_turns():
    """DecodeGraphs keeps the block table of every slot in one array (each row the scratch block after the slot's
    blocks), so that a step's table is one gather of its rows: tables grow by appended blocks, a slot that gets a new
    sequence of fewer blocks loses the old ones, and the gathered table of any set of slots is each slot's blocks
    then the scratch block, as the table that the step built row by row before."""
    import numpy as np

    from seventy.engine.graphs import DecodeGraphs

    g = DecodeGraphs.__new__(DecodeGraphs)
    g.cache = SimpleNamespace(scratch_block=0)
    g.sent, g.slot_len, g.table_version, g.tables = {}, {}, 0, np.zeros((0, 0), dtype=np.int32)
    seqs = {s: [f"r{s}", 1, list(range(100 * s + 1, 100 * s + 4 + s % 5))] for s in range(100)}
    rng = np.random.default_rng(0)
    for step in range(60):
        if step == 30:
            seqs[7] = ["new", 1, [5]]
        if step == 45:
            seqs[11][1], seqs[11][2] = 2, seqs[11][2][:2]
        part = sorted(rng.choice(100, 64, replace=False).tolist())
        for s in part:
            if step % 4 == s % 4:
                seqs[s][2].append(10_000 + 100 * step + s)
        g._apply_tables(g.table_updates([(s, seqs[s][2], (seqs[s][0], seqs[s][1])) for s in part]))
        width = max(g.slot_len[s] for s in part)
        got = np.take(g.tables[:, :width], np.array(part), axis=0)
        for i, s in enumerate(part):
            blocks = seqs[s][2]
            assert got[i].tolist() == blocks + [0] * (width - len(blocks)), (step, s)
