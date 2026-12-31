"""The two graphs of each speculative bucket and option (seventy.engine.spec_graphs): one without the whole-vocabulary
work (FullVocab) for steps whose rows are greedy or top-k, one with it for steps with a sampled row of top_k 0 or a
sequence that asks for logprobs (then the logprob graph runs after it). Both give the same tokens for steps without
such rows, and a step replays the graph without the work exactly when no row needs it. The logprobs of the graphs
are those of sampling.logprobs_of on the raw logits (before the penalties). The steps run eagerly on the CPU with a
small stand-in target (its logits are a fixed table of the input token) and drafter."""

import threading
import types

import pytest
import torch

from seventy.engine import spec, spec_graphs
from seventy.engine.constrain import MaskBoard
from seventy.engine.sampling import SamplingParams, logprobs_of
from seventy.engine.spec import LP_TOP, graph_logprobs
from seventy.engine.spec_graphs import PLAIN, SpecGraphs, not_eligible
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
        return x.clone()

    def penalize(self, local: torch.Tensor) -> torch.Tensor:
        """A stand-in penalty that changes the logits in place as the penalties kernel does: column 7 less 6."""
        local[:, 7] -= 6.0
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
    g.board = MaskBoard(g.mask_rows(), g.words, register=False)
    for key in g.keys():
        x = g._inputs(key)
        for wide, graphs in ((False, g.graphs), (True, g.wide_graphs)):
            out: dict = {}
            graphs[key] = (Eager(lambda key=key, x=x, wide=wide: g._body(key, x, wide), out), x, out)
        lp: dict = {}
        g.lp_graphs[key] = (Eager(lambda out=g.wide_graphs[key][2]: g._lp_body(out), lp), lp)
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
    assert set(wide) == set(got) | {"hidden"}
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


def _raw_logits(g: SpecGraphs, packed) -> torch.Tensor:
    """The stand-in target's logits of the verify rows of a packed step, before the penalties: [sequences, rows, V]."""
    key = packed[0]
    tokens = g.packed[key][2]["tokens"][: packed[1]]
    return g.model.table[torch.as_tensor(tokens)]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("option", [PLAIN, 1, BLOCK])
@pytest.mark.parametrize("sampled", [False, True])
def test_logprobs_in_the_graphs_equal_the_host_logprobs(monkeypatch, seed, option, sampled):
    """A step with a sequence that asks for logprobs replays the whole-vocabulary graph and the logprob graph; the
    log probability, rank and top LP_TOP of each row's new token equal sampling.logprobs_of on the raw logits (the
    stand-in penalty changes column 7 before the top k and must not change the logprobs). The tokens are those of
    the graph without the logprobs."""
    g = _graphs(monkeypatch, seed)
    rows = _rows(seed, (20, 0 if sampled else 1), (0.8, 0.7 if sampled else 0.0))
    plain = g.pack(rows, option)
    want = g.run_packed(*plain)
    want = {k: v.clone() for k, v in want.items()}
    rows[1]["logprobs"] = True
    packed = g.pack(rows, option)
    got = g.run_packed(*packed)
    key = packed[0]
    assert g.lp_graphs[key][0].replays == 1 and g.wide_graphs[key][0].replays == 1 + int(sampled)
    for name in ("n", "new"):
        assert torch.equal(got[name], want[name]), name
    raw = _raw_logits(g, packed)
    v = raw.shape[1]
    assert got["lp"].shape == (2, v) and got["lp_top"].shape == (2, v, LP_TOP)
    for i in range(2):
        host = logprobs_of(raw[i], got["new"][i], LP_TOP)
        for j, h in enumerate(host):
            assert abs(float(got["lp"][i, j]) - h.logprob) <= 1e-5, (i, j)
            assert int(got["lp_rank"][i, j]) == h.rank, (i, j)
            assert got["lp_ids"][i, j].tolist() == [t for t, _ in h.top], (i, j)
            assert torch.allclose(got["lp_top"][i, j], torch.tensor([x for _, x in h.top]), atol=1e-5), (i, j)


def test_steps_without_logprobs_do_not_run_the_logprob_graph(monkeypatch):
    """A step of greedy rows without logprobs replays the graph without the whole-vocabulary work and no logprob
    graph, and gives no logprob outputs; the whole-vocabulary graph of a sampled row of top_k 0 gives none either."""
    g = _graphs(monkeypatch, 1)
    packed = g.pack(_rows(1, (20, 1), (0.8, 0.0)), BLOCK)
    got = g.run_packed(*packed)
    key = packed[0]
    assert g.lp_graphs[key][0].replays == 0 and "lp" not in got and "hidden" not in got
    packed = g.pack(_rows(1, (20, 0), (0.8, 0.7)), BLOCK)
    got = g.run_packed(*packed)
    assert g.wide_graphs[key][0].replays == 1 and g.lp_graphs[key][0].replays == 0 and "lp" not in got


def test_logprob_requests_stay_in_the_graphs(monkeypatch):
    """Requests with logprobs or prompt logprobs fit the speculative graphs; without the whole-vocabulary graphs
    (SEVENTY_SPEC_FULL_VOCAB=0) a request with logprobs takes the host path."""
    assert not_eligible(SamplingParams(temperature=0.0, logprobs=3)) is None
    assert not_eligible(SamplingParams(temperature=0.7, top_k=20, logprobs=0)) is None
    assert not_eligible(SamplingParams(temperature=0.0, prompt_logprobs=1)) is None
    monkeypatch.setattr(spec_graphs, "FULL_VOCAB", False)
    assert not_eligible(SamplingParams(temperature=0.0, logprobs=3)) == "logprobs"
    assert not_eligible(SamplingParams(temperature=0.0, prompt_logprobs=1)) is None


class _Ranks:
    """A stand-in Parallel of size ranks for one rank: all_gather exchanges the tensors of the ranks' threads."""

    def __init__(self, rank: int, size: int, board: dict, barrier: threading.Barrier):
        self.rank, self.size, self.board, self.barrier = rank, size, board, barrier

    def all_gather(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        self.board[self.rank] = x.clone()
        self.barrier.wait()
        out = tuple(self.board[r] for r in range(self.size))
        self.barrier.wait()
        return out


@pytest.mark.parametrize("size", [2, 3])
def test_graph_logprobs_over_vocabulary_shards_equal_the_whole_vocabulary(size):
    """graph_logprobs on size ranks, each with its own vocabulary shard (spans of different widths), gives on every
    rank the logprobs of sampling.logprobs_of over the whole vocabulary."""
    g = torch.Generator().manual_seed(size)
    rows, hidden = 12, 16
    weight = torch.randn(VOCAB, hidden, generator=g)
    x = torch.randn(rows, hidden, generator=g) * 2.0
    tokens = torch.randint(0, VOCAB, (rows,), generator=g)
    tokens[:4] = (x @ weight.T).argmax(-1)[:4]
    cuts = [0, 70, 190, VOCAB] if size == 3 else [0, 140, VOCAB]
    board, barrier, results = {}, threading.Barrier(size), {}

    def rank(r: int) -> None:
        lo, hi = cuts[r], cuts[r + 1]
        model = types.SimpleNamespace(vocab_span=(lo, hi), par=_Ranks(r, size, board, barrier),
                                      local_logits=lambda h: h @ weight[lo:hi].T)
        results[r] = graph_logprobs(model, x, tokens)

    threads = [threading.Thread(target=rank, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    host = logprobs_of(x @ weight.T, tokens, LP_TOP)
    for r in range(size):
        out = results[r]
        for i, h in enumerate(host):
            assert abs(float(out["lp"][i]) - h.logprob) <= 1e-5, (r, i)
            assert int(out["lp_rank"][i]) == h.rank, (r, i)
            assert out["lp_ids"][i].tolist() == [t for t, _ in h.top], (r, i)
            assert torch.allclose(out["lp_top"][i], torch.tensor([v for _, v in h.top]), atol=1e-5), (r, i)


@pytest.mark.parametrize("option", [PLAIN, BLOCK])
def test_bias_and_min_tokens_reach_the_penalties_of_the_step(monkeypatch, option):
    """pack puts each sequence's logit bias pairs (also -inf), the min_tokens ban list and the rows that may not take
    those tokens into the step inputs (padding -1 and 0; the rows at most the step's rows), and the step gives them to
    the penalties (penalties.context: bias, then ban)."""
    g = _graphs(monkeypatch, 0)
    seen = {}

    class Capture(Penalties):
        def context(self, *args, **kwargs):
            seen["args"] = args
            return None

    g.penalties = Capture()
    rows = _rows(0, (20, 1), (0.8, 0.0))
    rows[0]["bias"] = ((5, 2.5), (9, float("-inf")), (5, 0.5))
    rows[1]["ban"], rows[1]["ban_rows"] = [2, 40], 7
    g.run_packed(*g.pack(rows, option))
    (bias_tok, bias_val), (ban, ban_rows) = seen["args"][-2:]
    assert bias_tok[0, :4].tolist() == [5, 9, 5, -1] and bias_val[0, :3].tolist() == [2.5, float("-inf"), 0.5]
    assert (bias_tok[1] == -1).all() and (ban[0] == -1).all() and ban[1, :3].tolist() == [2, 40, -1]
    assert ban_rows.tolist() == [0, 1 if option == PLAIN else BLOCK]


def test_one_gpu_keeps_one_graph_per_key(monkeypatch):
    """capture makes both graphs of each (bucket, option) on tensor parallel ranks, only the whole-vocabulary one on
    one GPU (the graph without the work was not faster there and cost driver memory), and only the one without the
    work when FULL_VOCAB is off."""
    g = _graphs(monkeypatch, 0)
    assert g._sets() == (True,)
    g.model.par = types.SimpleNamespace(size=2)
    assert g._sets() == (False, True)
    monkeypatch.setattr(spec_graphs, "FULL_VOCAB", False)
    assert g._sets() == (False,)


def test_without_narrow_tensor_parallel_ranks_keep_one_graph_per_key(monkeypatch):
    """narrow False (a start whose second set would cost planned capacity, and the profile run) gives tensor
    parallel ranks only the whole-vocabulary graph of each key, as one GPU."""
    g = _graphs(monkeypatch, 0)
    g.model.par = types.SimpleNamespace(size=3)
    g.narrow = False
    assert g._sets() == (True,)
    assert spec_graphs.second_set(g.model)
    monkeypatch.setattr(spec_graphs, "FULL_VOCAB", False)
    assert not spec_graphs.second_set(g.model)


def test_key_count_is_the_number_of_graph_keys(monkeypatch):
    """key_count gives the keys of SpecGraphs for the same buckets, also with plain buckets above them and with
    plain steps off."""
    for plain in ("1", "0"):
        monkeypatch.setenv("SEVENTY_SPEC_PLAIN", plain)
        for buckets, larger in (((1, 2), ()), ((1, 2, 4, 8, 16), (24, 32)), ((1,), (2, 4))):
            cache = types.SimpleNamespace(penalties=lambda span: Penalties(), block_size=16, scratch_block=0,
                                          scratch_slot=7)
            g = SpecGraphs(Target(0), Drafter(), cache, torch.device("cpu"), 4, buckets, larger)
            assert spec_graphs.key_count(Drafter(), buckets, larger) == len(g.keys()), (plain, buckets, larger)


def test_narrow_bytes_counts_the_memory_beyond_the_profile_graphs():
    """The second set's memory beyond the profile's: keys x (2 wide + 1 lp) graphs at the profile's measured bytes
    per graph, less the profile's (CUDA gives freed graph memory to later graphs). A start with fewer keys than the
    profile can fit both sets into the profile's memory."""
    mib = 2**20
    driver = {"wide": (24 * 8 * mib, 24), "lp": (24 * mib, 24)}
    assert spec_graphs.narrow_bytes(driver, 24) == 24 * 8 * mib
    assert spec_graphs.narrow_bytes(driver, 12) == 0
    assert spec_graphs.narrow_bytes(driver, 16) == 16 * 17 * mib - 24 * 9 * mib
    assert spec_graphs.narrow_bytes({}, 24) == 0


GPU_VOCAB = 248_320
"""The vocabulary of the Qwen3.5 family (Qwen3.8 27B): a long sum, whose order the reduction kernels pick by shape."""


def _gpu_logits(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(0)
    logits = torch.randn(rows, GPU_VOCAB, device="cuda", generator=g) * 3.0
    tokens = torch.randint(0, GPU_VOCAB, (rows,), device="cuda", generator=g)
    tokens[: rows // 2] = logits[: rows // 2].argmax(-1)
    return logits, tokens


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_graph_logprobs_give_a_row_the_same_bits_in_a_step_of_any_rows():
    """The log probabilities of a row do not depend on the other rows of its step: a plain step (one row per
    sequence) and a verify step (a block of rows) of the same position report the same values, as the row-invariant
    mode (--repeatable) gives the same logits. Each row of a step of 2 to 64 rows equals the row in a step alone."""
    from seventy.ops import kernels_available

    if not kernels_available():
        pytest.skip("needs the kernel library")
    logits, tokens = _gpu_logits(64)
    model = types.SimpleNamespace(vocab_span=(0, GPU_VOCAB), par=None, local_logits=lambda h: h.clone())
    alone = [graph_logprobs(model, logits[i : i + 1], tokens[i : i + 1]) for i in range(64)]
    for rows in (2, 3, 8, 9, 32, 64):
        got = graph_logprobs(model, logits[:rows], tokens[:rows])
        for key in ("lp", "lp_rank", "lp_top", "lp_ids"):
            want = torch.cat([a[key] for a in alone[:rows]])
            assert torch.equal(got[key], want), (rows, key, (got[key] != want).nonzero()[:4].tolist())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_the_host_logprobs_equal_the_graph_logprobs_bit_for_bit():
    """sampling.logprobs_of (host steps, the sampler of plain decode steps, steps without CUDA graphs) gives the same
    values as graph_logprobs for the same logits, so that a row's log probabilities do not change with the path of
    its step."""
    from seventy.ops import kernels_available

    if not kernels_available():
        pytest.skip("needs the kernel library")
    logits, tokens = _gpu_logits(40)
    model = types.SimpleNamespace(vocab_span=(0, GPU_VOCAB), par=None, local_logits=lambda h: h.clone())
    graph = graph_logprobs(model, logits, tokens)
    host = logprobs_of(logits, tokens, LP_TOP, rows=16)
    for i, h in enumerate(host):
        assert h.logprob == float(graph["lp"][i]), (i, h.logprob, float(graph["lp"][i]))
        assert h.rank == int(graph["lp_rank"][i]), i
        assert [t for t, _ in h.top] == graph["lp_ids"][i].tolist(), i
        assert [v for _, v in h.top] == graph["lp_top"][i].tolist(), i


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("size", [2, 3, 4])
def test_the_host_logprobs_of_a_split_vocabulary_equal_the_graph_logprobs_bit_for_bit(size):
    """On tensor parallel ranks, sampling.logprobs_of and chosen_top of the gathered logits with the vocabulary parts
    of the ranks (plain decode steps, prompt steps, host verify steps) give the bits of graph_logprobs on the ranks'
    shards (speculative graph steps), so that a row's log probabilities do not change with the path of its step.
    The rows have the peaked distributions of greedy text (largest probability 0.99 and above) and flat ones."""
    from seventy.engine.sampling import chosen_top
    from seventy.ops import kernels_available
    from seventy.parallel import Parallel
    from seventy.split import VOCAB_ALIGN

    if not kernels_available():
        pytest.skip("needs the kernel library")
    vocab, rows = 131_072, 48
    logits, _ = _gpu_logits(rows)
    logits = logits[:, :vocab].contiguous()
    half = torch.arange(rows // 2, device="cuda")
    logits[: rows // 2] = logits[: rows // 2] / 3.0 - 12.0
    logits[half, half * 2731] = 6.0 + half / rows
    tokens = logits.argmax(-1)
    parts = [Parallel(r, size).span(vocab, VOCAB_ALIGN) for r in range(size)]
    board, barrier, results = {}, threading.Barrier(size), {}

    def rank(r: int) -> None:
        lo, hi = parts[r]
        model = types.SimpleNamespace(vocab_span=(lo, hi), par=_Ranks(r, size, board, barrier),
                                      local_logits=lambda h: h[:, lo:hi].contiguous())
        results[r] = graph_logprobs(model, logits, tokens)

    threads = [threading.Thread(target=rank, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    host = logprobs_of(logits, tokens, LP_TOP, rows=16, parts=parts)
    graph = results[0]
    for i, h in enumerate(host):
        assert h.logprob == float(graph["lp"][i]), (i, h.logprob, float(graph["lp"][i]))
        assert h.rank == int(graph["lp_rank"][i]), i
        assert [t for t, _ in h.top] == graph["lp_ids"][i].tolist(), i
        assert [v for _, v in h.top] == graph["lp_top"][i].tolist(), i
        asked = chosen_top(h, logits[i], SamplingParams(temperature=0.0, logprobs=1,
                                                        logprob_token_ids=(int(tokens[i]),)), parts=parts)
        assert asked.top == [(int(tokens[i]), h.logprob)], i
