"""Speculative steps outside the CUDA graphs (engine.Engine._spec_rows): requests with up to spec.STOP_SLOTS (32)
stop tokens stay in the graphs and their new tokens are cut at the first stop as on the host; the steps that a
request takes outside the graphs are counted by reason (engine stats host_steps, /metrics
seventy:spec_host_steps_total)."""

import types

import torch

from seventy.engine.engine import Engine
from seventy.engine.sampling import SamplingParams
from seventy.engine.scheduler import Request, Work
from seventy.engine.spec import STOP_SLOTS, cut_at_stops, cut_host
from seventy.engine.spec_graphs import not_eligible


class Graphs:
    """The part of SpecGraphs that _spec_rows asks: one bucket of 4 sequences, 4 verify rows, drafts of 3 tokens."""

    block, top = 4, 4

    def __init__(self, buckets=(1, 2, 3, 4)):
        self.buckets = buckets

    def bucket(self, n):
        return next((b for b in self.buckets if b >= n), None)

    def choose(self, n, confs, drafts):
        return 4


def _engine(graphs=Graphs()) -> Engine:
    eng = Engine.__new__(Engine)
    eng.stats = {}
    eng.eos = (2,)
    eng.config = types.SimpleNamespace(max_model_len=4096)
    eng.runner = types.SimpleNamespace(spec_graphs=graphs)
    return eng


def _work(params: SamplingParams, output=(), draft=(5, 6, 7)) -> Work:
    r = Request(id="r", prompt=[1, 2, 3], params=params, output=list(output), slot=1, blocks=[0])
    r.draft = list(draft)
    r.generator = torch.Generator().manual_seed(0)
    return Work(r, len(r.prompt) + len(r.output) - 1, 1 + len(r.draft), "all", tokens=[9] + r.draft)


def test_a_request_with_up_to_32_stop_tokens_stays_in_the_graphs():
    many = tuple(range(100, 100 + STOP_SLOTS - 1))
    eng = _engine()
    rows, verify = eng._spec_rows([_work(SamplingParams(temperature=0.0, stop_token_ids=many))])
    assert STOP_SLOTS == 32 and verify == 4 and len(rows[0]["stop"]) == STOP_SLOTS and "host_steps" not in eng.stats
    more = tuple(range(100, 100 + STOP_SLOTS))
    assert eng._spec_rows([_work(SamplingParams(temperature=0.0, stop_token_ids=more))]) is None
    assert eng.stats["host_steps"] == {"stop_tokens": 1}


def test_the_graph_cuts_new_tokens_at_any_of_32_stops_as_the_host_does():
    """cut_at_stops (the graphs' cut) with stop inputs STOP_SLOTS wide gives the host's cut (cut_host) for stops in
    every slot, at every position of the new tokens and with token limits."""
    g = torch.Generator().manual_seed(1)
    for trial in range(200):
        k1 = 5
        new = torch.randint(0, 64, (1, k1), generator=g)
        n = torch.randint(0, k1, (1,), generator=g)
        count = int(torch.randint(1, STOP_SLOTS + 1, (1,), generator=g))
        stops = torch.randperm(64, generator=g)[:count]
        stop = torch.full((1, STOP_SLOTS), -1, dtype=torch.long)
        stop[0, :count] = stops
        limit = torch.randint(1, k1 + 2, (1,), generator=g)
        got = int(cut_at_stops(n, new, stop, limit)[0])
        assert got == cut_host(int(n[0]), new[0].tolist(), set(stops.tolist()), int(limit[0])), trial


def test_host_steps_are_counted_by_reason():
    cases = [(SamplingParams(temperature=0.0, logprobs=2), (), "logprobs"),
             (SamplingParams(temperature=0.0, prompt_logprobs=0), (), "logprobs"),
             (SamplingParams(temperature=0.7, top_k=20, logit_bias=((5, 1.0),)), (), "logit_bias"),
             (SamplingParams(temperature=0.7, top_k=200), (), "sampling"),
             (SamplingParams(temperature=0.0, min_tokens=4), (7,), "min_tokens")]
    eng = _engine()
    for params, output, reason in cases:
        assert not_eligible(params) == (None if reason == "min_tokens" else reason)
        assert eng._spec_rows([_work(params, output)]) is None
    assert eng._spec_rows([_work(SamplingParams(temperature=0.0), draft=(5,))]) is None
    assert _engine(None)._spec_rows([_work(SamplingParams(temperature=0.0))]) is None
    big = _engine(Graphs((1,)))
    assert big._spec_rows([_work(SamplingParams(temperature=0.0))] * 2) is None
    assert eng.stats["host_steps"] == {"logprobs": 2, "logit_bias": 1, "sampling": 1, "min_tokens": 1, "drafts": 1}
    assert big.stats["host_steps"] == {"no_graph": 1}
    assert eng._spec_rows([_work(SamplingParams(temperature=0.0, min_tokens=1), (7,))]) is not None
    assert not_eligible(SamplingParams(temperature=0.7, top_k=0)) is None
