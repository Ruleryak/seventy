"""Speculative steps outside the CUDA graphs (engine.Engine._spec_rows): requests with up to spec.STOP_SLOTS (32)
stop tokens stay in the graphs and their new tokens are cut at the first stop as on the host; the steps that a
request takes outside the graphs are counted by reason (engine stats host_steps, /metrics
seventy:spec_host_steps_total)."""

import types

import pytest
import torch

from seventy.engine import spec_graphs
from seventy.engine.engine import Engine, _graph_logprobs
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


def test_host_steps_are_counted_by_reason(monkeypatch):
    monkeypatch.setattr(spec_graphs, "FULL_VOCAB", False)
    cases = [(SamplingParams(temperature=0.0, logprobs=2), (), "logprobs"),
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
    assert eng.stats["host_steps"] == {"logprobs": 1, "logit_bias": 1, "sampling": 1, "min_tokens": 1, "drafts": 1}
    assert big.stats["host_steps"] == {"no_graph": 1}
    assert eng._spec_rows([_work(SamplingParams(temperature=0.0, min_tokens=1), (7,))]) is not None
    assert not_eligible(SamplingParams(temperature=0.7, top_k=0)) is None


def _old_accept_draws(logits, drafts, q, cand, params, seed):
    """The tokens of spec.accept with every draw through torch.multinomial on the host (2.0.2)."""
    from seventy.engine.sampling import RowState
    from seventy.engine.spec import _target_probs

    gen = torch.Generator().manual_seed(seed)
    k, out = len(drafts), []
    for i in range(k + 1):
        p = _target_probs(logits[i], RowState(params, [1, 2], out, gen), ())
        if i == k:
            return k, out + [int(torch.multinomial(p.cpu(), 1, generator=gen))]
        d = drafts[i]
        hit = (cand[i] == d).nonzero()
        qd = float(q[i, hit[0, 0]]) if hit.numel() else 0.0
        u = float(torch.rand((), generator=gen))
        if qd > 0 and u * qd <= float(p[d]):
            out.append(d)
            continue
        qfull = torch.zeros_like(p).scatter_add_(0, cand[i], q[i])
        residual = (p - qfull).clamp(min=0)
        total = float(residual.sum())
        return i, out + [int(torch.multinomial((residual / total if total > 0 else p).cpu(), 1, generator=gen))]


def test_the_host_verify_path_draws_on_the_device_except_for_seeded_requests(monkeypatch):
    """spec.accept (the steps outside the graphs): a request with a seed keeps the tokens of torch.multinomial on the
    host (the same as 2.0.2 for every seed); a request without one draws by the inverse distribution on the logits'
    device and never calls torch.multinomial (the same distribution: test_full_vocab_spec checks it)."""
    from seventy.engine.sampling import RowState
    from seventy.engine.spec import accept

    g = torch.Generator().manual_seed(4)
    k, v = 3, 500
    for trial in range(40):
        logits = torch.randn(k + 1, v, generator=g) * 2
        cand = torch.randperm(v, generator=g)[: 4 * k].view(k, 4)
        drafts = cand[:, 0].tolist()
        q = torch.softmax(torch.randn(k, 4, generator=g), -1)
        seeded = SamplingParams(temperature=0.9, seed=trial)
        got = accept(logits, drafts, q, cand, RowState(seeded, [1, 2], [], torch.Generator().manual_seed(trial)), ())
        assert got == _old_accept_draws(logits, drafts, q, cand, seeded, trial)

    def refuse(*args, **kwargs):
        raise AssertionError("a request without a seed drew on the host")

    monkeypatch.setattr(torch, "multinomial", refuse)
    free = SamplingParams(temperature=0.9)
    for trial in range(40):
        n, new = accept(logits, drafts, q, cand, RowState(free, [1, 2], [], torch.Generator().manual_seed(trial)), ())
        assert 0 <= n <= k and len(new) == n + 1 and all(0 <= t < v for t in new)


def test_requests_with_logprobs_take_the_graph_steps(monkeypatch):
    """With the whole-vocabulary graphs (the default), a request with logprobs or prompt logprobs takes the graph
    step; the packed row asks for the logprobs only when the request does."""
    monkeypatch.setattr(spec_graphs, "FULL_VOCAB", True)
    eng = _engine()
    for params, want in ((SamplingParams(temperature=0.0, logprobs=2), True),
                         (SamplingParams(temperature=0.7, top_k=0, logprobs=0), True),
                         (SamplingParams(temperature=0.0, prompt_logprobs=1), False)):
        rows, verify = eng._spec_rows([_work(params)])
        assert verify == 4 and rows[0]["logprobs"] is want
    assert "host_steps" not in eng.stats


def test_graph_logprobs_become_the_token_logprobs_of_each_row():
    """_graph_logprobs: the TokenLogprobs of every row of the sequences that asked for logprobs (their new tokens,
    the top n alternatives of each), None for the others."""
    out = {"lp": torch.tensor([[-0.5, -1.0], [-2.0, -3.0]]), "lp_rank": torch.tensor([[1, 2], [3, 4]]),
           "lp_top": torch.tensor([[[-0.5, -1.0, -2.0]] * 2, [[-0.1, -2.0, -3.0]] * 2]),
           "lp_ids": torch.tensor([[[5, 6, 7]] * 2, [[8, 9, 10]] * 2])}
    got = _graph_logprobs(out, [[5, 6], [9, 11]], [2, None])
    assert got[1] is None
    assert [(x.token, x.logprob, x.rank, x.top) for x in got[0]] == [(5, -0.5, 1, [(5, -0.5), (6, -1.0)]),
                                                                    (6, -1.0, 2, [(5, -0.5), (6, -1.0)])]
    assert _graph_logprobs({}, [[1]], [None]) == [None]
    zero = _graph_logprobs(out, [[5, 6], [9, 11]], [None, 0])
    assert zero[0] is None and [x.top for x in zero[1]] == [[], []] and zero[1][1].token == 11
    with pytest.raises(RuntimeError, match="gave no logprobs"):
        _graph_logprobs({}, [[1]], [1])
