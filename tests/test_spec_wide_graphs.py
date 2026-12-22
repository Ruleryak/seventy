"""The two graphs of each speculative bucket and option (seventy.engine.spec_graphs): one without the whole-vocabulary
work (FullVocab) for steps whose rows are greedy or top-k, one with it for steps with a sampled row of top_k 0. Both
give the same tokens for steps without such rows, and a step replays the graph without the work exactly when no row
needs it. The steps run eagerly on the CPU with a small stand-in target (its logits are a fixed table of the input
token) and drafter."""

import types

import pytest
import torch

from seventy.engine import spec, spec_graphs
from seventy.engine.spec_graphs import PLAIN, SpecGraphs
from seventy.model.qwen3_5 import Qwen35TextModel
from seventy.parallel import SINGLE

VOCAB, HIDDEN, BLOCK = 300, 8, 4


class Target:
    """A stand-in target: the logits of a row are a fixed table row of its input token; the head (head_top, with the
    whole-vocabulary measurement) is the real one."""

    head_top = Qwen35TextModel.head_top
    _top_of_shards = Qwen35TextModel._top_of_shards

    def __init__(self, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.table = torch.randn(VOCAB, VOCAB, generator=g) * 2.5
        self.table[:, :5] += 4.0
        self.feats = torch.randn(VOCAB, HIDDEN, generator=g)
        self.vocab_span, self.par, self.full_vocab, self.penalty_ctx = (0, VOCAB), SINGLE, None, None
        self.cfg = types.SimpleNamespace(vocab_size=VOCAB)
        self.measured = 0

    def local_logits(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def penalize(self, local: torch.Tensor) -> torch.Tensor:
        return local

    def forward(self, step, cache, capture=(), stash=None, top=0):
        ids = step.token_ids
        if self.full_vocab is not None:
            self.measured += 1
        return self.head_top(self.table[ids], top), {i: self.feats[ids] for i in capture}

    def commit(self, step, cache, stash, lens) -> None:
        pass


class Drafter:
    """A stand-in drafter: drafts the tokens after the anchor, with fixed candidate probabilities."""

    def __init__(self):
        self.cfg = types.SimpleNamespace(block=BLOCK, top_k=4, target_layers=(1,))

    def write_context(self, feats, positions, slots) -> None:
        pass

    def propose(self, anchors, positions, slots, temp, gumbel):
        k = BLOCK - 1
        tokens = (anchors[:, None] + torch.arange(1, k + 1)) % VOCAB
        cand = torch.stack([(tokens + j) % VOCAB for j in range(4)], dim=-1)
        probs = torch.softmax(torch.arange(4.0, 0.0, -1.0), -1).expand(anchors.shape[0], k, 4).contiguous()
        return types.SimpleNamespace(tokens=tokens, probs=probs, candidates=cand, confidence=None)


class Eager:
    """Stands in for a CUDA graph on the CPU: replay() runs the step and puts its outputs into out."""

    def __init__(self, step, out: dict):
        self.step, self.out, self.replays = step, out, 0

    def replay(self) -> None:
        self.replays += 1
        self.out.clear()
        self.out.update(self.step())


class Penalties:
    def context(self, *args, **kwargs):
        return None

    def add(self, *args) -> None:
        pass

    def rebuild(self, *args) -> None:
        pass


def _graphs(monkeypatch, seed: int) -> SpecGraphs:
    """SpecGraphs of 2 sequences over the stand-ins, each option with an eager graph without and with FullVocab."""
    monkeypatch.setattr(spec_graphs, "STEP_ROWS_KERNEL", False)
    monkeypatch.setattr(spec_graphs, "FULL_VOCAB", True)
    monkeypatch.setattr(spec, "FULL_VOCAB", True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setenv("SEVENTY_SPEC_ACCEPT", "torch")
    monkeypatch.delenv("SEVENTY_SPEC_PLAIN", raising=False)
    cache = types.SimpleNamespace(penalties=lambda span: Penalties(), block_size=16, scratch_block=0, scratch_slot=7)
    g = SpecGraphs(Target(seed), Drafter(), cache, torch.device("cpu"), 4, (2,))
    for key in g.keys():
        x = g._inputs(key)
        for wide, graphs in ((False, g.graphs), (True, g.wide_graphs)):
            out: dict = {}
            graphs[key] = (Eager(lambda key=key, x=x, wide=wide: g._body(key, x, wide), out), x, out)
    return g


def _rows(seed: int, top_k: tuple[int, int], temp: tuple[float, float]) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i in range(2):
        tokens = torch.randint(0, VOCAB, (BLOCK,), generator=g).tolist()
        cand = torch.randint(0, VOCAB, (BLOCK - 1, 4), generator=g)
        cand[:, 0] = torch.tensor(tokens[1:])
        rows.append({"tokens": tokens, "start": 20 + i, "slot": i + 1, "table": [1, 2], "table_key": (i, 0),
                     "temp": temp[i], "top_k": top_k[i], "top_p": 0.9 if i else 1.0, "min_p": 0.02 * i,
                     "q": torch.softmax(torch.randn(BLOCK - 1, 4, generator=g), -1), "cand": cand,
                     "u_accept": torch.rand(BLOCK - 1, generator=g), "u_residual": torch.rand(BLOCK, generator=g),
                     "u_gumbel": torch.rand(BLOCK - 1, 4, generator=g), "stop": [3], "limit": 50})
    return rows


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("option", [PLAIN, 1, BLOCK])
def test_steps_without_whole_vocabulary_rows_skip_the_work_and_keep_the_tokens(monkeypatch, seed, option):
    """A step of greedy and top-k rows replays the graph without FullVocab (the target measures nothing), and the
    graph with it gives the same accepted counts, tokens and drafts on the same inputs."""
    g = _graphs(monkeypatch, seed)
    packed = g.pack(_rows(seed, (20, 1), (0.8, 0.0)), option)
    got = {k: v.clone() for k, v in g.run_packed(*packed).items()}
    key = packed[0]
    assert g.graphs[key][0].replays == 1 and g.wide_graphs[key][0].replays == 0 and g.model.measured == 0
    g.wide_graphs[key][0].replay()
    assert g.model.measured == 1
    wide = g.wide_graphs[key][2]
    assert set(wide) == set(got)
    for name, value in got.items():
        assert torch.equal(value, wide[name][: value.shape[0]]), name


@pytest.mark.parametrize("option", [PLAIN, BLOCK])
def test_a_sampled_row_of_top_k_0_replays_the_whole_vocabulary_graph(monkeypatch, option):
    """One row of top_k 0 (temperature above 0) takes the whole batch to the graph with FullVocab; a row of top_k 0
    that is greedy does not need it."""
    g = _graphs(monkeypatch, 3)
    packed = g.pack(_rows(3, (20, 0), (0.8, 0.7)), option)
    g.run_packed(*packed)
    key = packed[0]
    assert g.wide_graphs[key][0].replays == 1 and g.graphs[key][0].replays == 0 and g.model.measured == 1
    packed = g.pack(_rows(3, (20, 0), (0.8, 0.0)), option)
    g.run_packed(*packed)
    assert g.graphs[key][0].replays == 1 and g.model.measured == 1


def test_without_full_vocab_each_option_has_one_graph(monkeypatch):
    """SEVENTY_SPEC_FULL_VOCAB=0: rows of top_k 0 take the host verify path, so no graph has the whole-vocabulary
    work and every step replays the one graph of its option."""
    g = _graphs(monkeypatch, 0)
    g.wide_graphs.clear()
    monkeypatch.setattr(spec, "FULL_VOCAB", False)
    packed = g.pack(_rows(0, (20, 0), (0.8, 0.7)), BLOCK)
    g.run_packed(*packed)
    assert g.graphs[packed[0]][0].replays == 1 and g.model.measured == 0
