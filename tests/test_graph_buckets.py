"""The shapes of the CUDA graphs: the batch sizes that get a decode graph without a drafter (every size up to 16,
then the powers of two; powers of two only with SEVENTY_DECODE_BUCKETS=pow2) and a speculative graph (every size up
to the limit by default, the powers of two and the limit with SEVENTY_SPEC_BUCKETS=pow2), the rows each graph
verifies for each sequence (the whole drafter block up to a budget of rows per step, then fewer), and the packed
inputs of a graph that verifies fewer rows than the drafter drafts."""

import types

import pytest
import torch

from seventy.engine.graphs import spec_buckets
from seventy.memory import decode_buckets
from seventy.engine.spec_graphs import MIN_ROWS, ROW_BUDGET, SpecGraphs, verify_rows


def test_every_batch_size_gets_a_speculative_graph(monkeypatch):
    monkeypatch.delenv("SEVENTY_SPEC_BUCKETS", raising=False)
    assert spec_buckets(8) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert spec_buckets(1) == (1,)


def test_powers_of_two_on_request(monkeypatch):
    assert spec_buckets(8, "pow2") == (1, 2, 4, 8)
    assert spec_buckets(12, "pow2") == (1, 2, 4, 8, 12)
    monkeypatch.setenv("SEVENTY_SPEC_BUCKETS", "pow2")
    assert spec_buckets(6) == (1, 2, 4, 6)


def test_every_small_batch_size_gets_a_decode_graph(monkeypatch):
    monkeypatch.delenv("SEVENTY_DECODE_BUCKETS", raising=False)
    assert decode_buckets(8) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert decode_buckets(1) == (1,)
    assert decode_buckets(0) == (1,)
    assert decode_buckets(40) == tuple(range(1, 17)) + (32, 40)
    assert decode_buckets(128) == tuple(range(1, 17)) + (32, 64)


def test_decode_graphs_in_powers_of_two_on_request(monkeypatch):
    assert decode_buckets(8, "pow2") == (1, 2, 4, 8)
    assert decode_buckets(12, "pow2") == (1, 2, 4, 8, 12)
    monkeypatch.setenv("SEVENTY_DECODE_BUCKETS", "pow2")
    assert decode_buckets(6) == (1, 2, 4, 6)


def test_verify_rows_keep_about_the_row_budget_per_step(monkeypatch):
    monkeypatch.delenv("SEVENTY_SPEC_ROW_BUDGET", raising=False)
    assert (ROW_BUDGET, MIN_ROWS) == (32, 4)
    assert [verify_rows(b, 8) for b in range(1, 9)] == [8, 8, 8, 8, 6, 5, 4, 4]
    assert verify_rows(16, 8) == MIN_ROWS
    assert verify_rows(8, 3) == 3
    assert [verify_rows(b, 8, 0) for b in (1, 8)] == [8, 8]
    monkeypatch.setenv("SEVENTY_SPEC_ROW_BUDGET", "0")
    assert verify_rows(8, 8) == 8


@pytest.mark.gpu
def test_a_graph_of_fewer_rows_takes_the_first_drafts():
    g = SpecGraphs.__new__(SpecGraphs)
    g.block, g.top, g.width, g.device = 8, 4, 3, torch.device("cuda")
    g.cache = types.SimpleNamespace(scratch_slot=99, scratch_block=7)
    g.buckets, g.rows, g.packed, g.sent, g.host_copied = (2,), {2: 5}, {}, {}, {}
    fields = {name: shape for name, shape, _, _ in g._fields((2, 5))}
    assert fields["tokens"] == (2, 5) and fields["q"] == (2, 4, 4) and fields["u_residual"] == (2, 5)
    assert fields["u_gumbel"] == (2, 7, 4)
    g._inputs((2, 5))
    row = {"tokens": list(range(10, 18)), "start": 40, "slot": 3, "table": [1, 2, 3], "temp": 0.5, "top_k": 4,
           "top_p": 1.0, "min_p": 0.0, "q": torch.arange(28.0).view(7, 4), "cand": torch.arange(28).view(7, 4),
           "u_accept": torch.arange(7.0), "u_residual": torch.arange(8.0), "u_gumbel": torch.ones(7, 4), "limit": 100}
    g.pack([row])
    views = g.packed[(2, 5)][2]
    assert views["tokens"][0].tolist() == [10, 11, 12, 13, 14]
    assert views["q"][0].tolist() == torch.arange(16.0).view(4, 4).tolist()
    assert views["u_accept"][0].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert views["u_residual"][0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert views["u_gumbel"][0].shape == (7, 4) and views["limit"][0] == 5
    assert views["tokens"][1].tolist() == [0] * 5 and views["slots"][1] == 99


def test_adaptive_rows_choose_the_most_tokens_per_second():
    """Graphs of several verify-row counts per bucket; choose() weighs the expected tokens of the drafts'
    confidences against each graph's cost, and keeps the default rows when a draft has no confidence."""
    import numpy as np

    from seventy.engine.spec_graphs import expected_tokens, row_options

    assert row_options(1, 8, False) == (8,)
    assert row_options(1, 8, True) == (2, 3, 4, 6, 8)
    assert row_options(8, 8, True) == (2, 3, 4, 6, 8)
    assert row_options(1, 5, True) == (2, 3, 4, 5)
    conf = np.array([[0.9, 0.5, 0.5], [0.2, 0.9, 0.9]])
    assert expected_tokens(conf, 1) == 2.0
    assert abs(expected_tokens(conf, 2) - 3.1) < 1e-9
    assert abs(expected_tokens(conf, 3) - (3.1 + 0.45 + 0.18)) < 1e-9
    g = SpecGraphs.__new__(SpecGraphs)
    g.buckets, g.rows, g.options = (1, 2), {1: 8, 2: 8}, {1: (2, 4, 8), 2: (2, 4, 8)}
    g.costs = {(1, 2): 1.0, (1, 4): 1.5, (1, 8): 3.0, (2, 2): 1.0, (2, 4): 2.0, (2, 8): 4.0}
    g.steps, g.seen, g.yields, g.pending, g.adaptive, g.plain = {}, {}, {}, {}, True, False
    g.samples, g.mode, g.stale = {}, {}, set()
    g.episode, g.plain_ref = {}, {}
    sure, unsure = [0.95] * 7, [0.3] + [0.9] * 6
    assert g.choose(1, [np.array(sure)]) == 4
    assert g.choose(1, [np.array(unsure)]) == 2
    assert g.choose(2, [np.array(sure), None]) == 8
    g.observe(1, 4, 2.4)
    assert abs(g.costs[(1, 4)] - 1.95) < 1e-9
    assert g.choose(1, [np.array(sure)]) == 8
    g.observe(1, 8, 13.0)
    assert g.costs[(1, 8)] == 8.0 and g.choose(1, [np.array(sure)]) == 2


def test_adaptive_rows_recheck_the_stalest_plausible_option():
    """Every RECHECK_EVERY steps of a bucket choose() takes the plausible option measured longest ago, never one
    far below the best."""
    import numpy as np

    from seventy.engine import spec_graphs

    g = SpecGraphs.__new__(SpecGraphs)
    g.buckets, g.rows, g.options = (1,), {1: 8}, {1: (2, 4, 8)}
    g.costs = {(1, 2): 1.0, (1, 4): 1.5, (1, 8): 30.0}
    g.steps, g.seen, g.yields, g.pending, g.adaptive, g.plain = {}, {}, {}, {}, True, False
    g.samples, g.mode, g.stale = {}, {}, set()
    g.episode, g.plain_ref = {}, {}
    conf = [np.array([0.95] * 7)]
    picks = []
    for _ in range(3 * spec_graphs.RECHECK_EVERY):
        v = g.choose(1, conf)
        g.observe(1, v, g.costs[(1, v)])
        picks.append(v)
    assert 8 not in picks
    assert picks.count(2) == 3 and picks.count(4) == len(picks) - 3


def test_plain_steps_turn_speculation_off_where_it_does_not_pay():
    """With plain steps (every drafter), each bucket has a graph without drafts (PLAIN) and one of a single verify row
    that drafts (1). choose() speculates until a speculative option has measured tokens of MIN_YIELD_SAMPLES
    sequences, then takes plain steps where they give SWITCH_MARGIN more tokens per second than the measured
    speculative steps (the 1-GPU Inkling 2 Mini numbers with DFlash2 at 4 streams), and stays with speculation where
    it pays (1 stream). From plain steps back to speculation, the sequences have no drafts: the step verifies 1 row
    and drafts first. A recheck from plain steps runs the speculative option at the step after that."""
    from seventy.engine import spec_graphs
    from seventy.engine.spec_graphs import PLAIN, row_options, step_rows

    assert row_options(4, 8, False, True) == (PLAIN, 1, 8)
    assert row_options(1, 8, True, True) == (PLAIN, 1, 2, 3, 4, 6, 8)
    assert step_rows(PLAIN) == 1 and step_rows(8) == 8
    g = SpecGraphs.__new__(SpecGraphs)
    g.block, g.top = 8, 4
    g.cache = types.SimpleNamespace(scratch_slot=99, scratch_block=7)
    fields = {name: shape for name, shape, _, _ in g._fields((4, PLAIN))}
    assert fields["tokens"] == (4, 1) and fields["q"] == (4, 0, 4) and fields["u_residual"] == (4, 1)
    g.buckets, g.rows = (1, 4), {1: 8, 4: 8}
    g.options = {b: row_options(b, 8, False, True) for b in g.buckets}
    g.costs = {(1, PLAIN): 0.0153, (1, 1): 0.018, (1, 8): 0.025, (4, PLAIN): 0.0215, (4, 1): 0.026, (4, 8): 0.030}
    g.steps, g.seen, g.yields, g.pending, g.adaptive, g.plain = {}, {}, {}, {}, False, True
    g.samples, g.mode, g.stale = {}, {}, set()
    g.episode, g.plain_ref = {}, {}
    assert g.choose(4, [None] * 4, 7) == 8
    g.observe(4, 8, 0.0492, 4 * 1.0)
    assert g.yields[8] == 1.0 and g.choose(4, [None] * 4, 7) == 8
    for _ in range(3):
        g.observe(4, 8, 0.0492, 4 * 7 / 3)
    assert abs(g.yields[8] - 2.0) < 1e-9 and g.samples[8] == 16
    assert g.choose(4, [None] * 4, 7) == PLAIN
    g.observe(4, PLAIN, 0.0215, 4)
    assert g.choose(4, [None] * 4, 0) == PLAIN
    assert g.choose(1, [None], 0) == 1
    assert g.choose(1, [None], 7) == 8
    g.steps[4] = spec_graphs.RECHECK_EVERY - 1
    assert g.choose(4, [None] * 4, 0) == 1 and g.pending == {4: 8}
    assert g.choose(4, [None] * 4, 7) == 8 and g.pending == {}
    g.observe(4, 8, 0.0492, 4 * 2.0)
    assert g.choose(4, [None] * 4, 7) == PLAIN
    g.yields[8] = 2.3
    assert g.choose(4, [None] * 4, 7) == PLAIN
    g.yields[8] = 2.7
    assert g.choose(4, [None] * 4, 0) == 1


def test_plain_steps_with_adaptive_rows_compare_the_best_measured_option():
    """With confidences, choose() picks the speculative option from them; plain steps take over only when they beat
    every speculative option's measured tokens per second (options that ran in the bucket), so a weak option that the
    confidences chose does not turn speculation off while another option pays (no back and forth between the two
    measures)."""
    import numpy as np

    from seventy.engine.spec_graphs import PLAIN, row_options

    g = SpecGraphs.__new__(SpecGraphs)
    g.buckets, g.rows = (1,), {1: 8}
    g.options = {1: row_options(1, 8, True, True)}
    g.costs = {(1, v): c for v, c in ((PLAIN, 6.0), (1, 7.5), (2, 8.6), (3, 9.5), (4, 10.5), (6, 48.0), (8, 57.0))}
    g.steps, g.seen, g.pending, g.adaptive, g.plain, g.mode = {}, {(1, 2): 0, (1, 4): 0}, {}, True, True, {}
    g.yields, g.samples, g.stale = {2: 1.2, 4: 2.9}, {2: 100, 4: 100}, set()
    g.episode, g.plain_ref = {}, {}
    unsure = [np.array([0.1] + [0.5] * 6)]
    assert g.choose(1, unsure, 7) == 2
    g.yields[4] = 1.5
    assert g.choose(1, unsure, 7) == PLAIN


def test_batches_above_the_speculative_buckets_get_plain_graphs(monkeypatch):
    """Batches larger than the speculative buckets (64 / block sequences) replay a PLAIN graph of the next decode
    bucket instead of verifying their drafts outside the graphs; without plain steps they have no graph."""
    from seventy.engine.spec_graphs import PLAIN

    model = types.SimpleNamespace(vocab_span=(0, 100))
    drafter = types.SimpleNamespace(cfg=types.SimpleNamespace(block=8, top_k=4, target_layers=(1, 2)))
    cache = types.SimpleNamespace(penalties=lambda span: None)
    monkeypatch.delenv("SEVENTY_SPEC_PLAIN", raising=False)
    g = SpecGraphs(model, drafter, cache, torch.device("cpu"), 4, spec_buckets(8), (4, 8, 16, 32, 40))
    assert g.buckets == (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 40)
    assert g.options[16] == g.options[40] == (PLAIN,) and g.rows[32] == PLAIN and PLAIN in g.options[8]
    assert g.bucket(12) == 16 and g.choose(12, [None] * 12, 7) == PLAIN and g.bucket(41) is None
    assert (40, PLAIN) in g.keys() and (40, 1) not in g.keys()
    monkeypatch.setenv("SEVENTY_SPEC_PLAIN", "0")
    g = SpecGraphs(model, drafter, cache, torch.device("cpu"), 4, spec_buckets(8), (16, 32))
    assert g.buckets == spec_buckets(8) and g.bucket(12) is None


def _choices(monkeypatch, plain: str, adaptive: str, seed: int) -> list[int]:
    """The options that choose() gives over 300 steps of 1 and 4 sequences of a drafter with confidences, when the
    step times are random numbers from seed."""
    import numpy as np

    monkeypatch.setenv("SEVENTY_SPEC_PLAIN", plain)
    monkeypatch.setenv("SEVENTY_SPEC_ADAPTIVE", adaptive)
    model = types.SimpleNamespace(vocab_span=(0, 100))
    drafter = types.SimpleNamespace(cfg=types.SimpleNamespace(block=8, top_k=4, target_layers=(1, 2)), conf_w=1.0)
    cache = types.SimpleNamespace(penalties=lambda span: None)
    g = SpecGraphs(model, drafter, cache, torch.device("cpu"), 4, (1, 4))
    times = np.random.default_rng(seed)
    g.costs = {key: float(times.uniform(0.01, 0.03)) for key in g.keys()}
    conf = np.linspace(0.9, 0.3, 7)
    picks = []
    for step in range(300):
        n = 1 if step % 3 else 4
        v = g.choose(n, [conf] * n, 7)
        g.observe(n, v, float(times.uniform(0.01, 0.03)), n * 2 if v > 1 else None)
        picks.append(v)
    return picks


def test_repeatable_step_options_without_plain_steps_and_adaptive_rows(monkeypatch):
    """Plain steps and adaptive rows choose from measured step times, so two runs of the same requests can take
    different steps (the same tokens, other drafter counters). With SEVENTY_SPEC_PLAIN=0 and SEVENTY_SPEC_ADAPTIVE=0,
    the options do not depend on the step times."""
    from seventy.engine.spec_graphs import PLAIN

    timed = [_choices(monkeypatch, "1", "1", seed) for seed in range(4)]
    assert any(t != timed[0] for t in timed[1:]) and any(PLAIN in t for t in timed)
    fixed = [_choices(monkeypatch, "0", "0", seed) for seed in range(4)]
    assert all(f == fixed[0] for f in fixed) and PLAIN not in fixed[0]


def test_a_bucket_in_plain_steps_measures_speculation_again():
    """A bucket in plain steps runs a speculative step at least every STALE_RECHECK_EVERY steps, even when the average
    tokens per sequence of the speculative option fell below PLAUSIBLE times the plain steps' rate, and that step
    weighs at least STALE_WEIGHT in the average. So the bucket turns speculation on again when the
    text starts to draft well (before, it stayed in plain steps for the life of the process). Step costs of one V100:
    Inkling 2 Mini with DFlash2 at 4 streams."""
    from seventy.engine.spec_graphs import PLAIN, row_options, verify_rows

    costs = {(4, PLAIN): 0.0219, (4, 1): 0.0242, (4, 8): 0.0604}
    g = SpecGraphs.__new__(SpecGraphs)
    g.block, g.buckets = 8, (4,)
    g.rows, g.options = {4: verify_rows(4, 8)}, {4: row_options(4, 8, False, True)}
    g.costs = dict(costs)
    g.steps, g.seen, g.yields, g.pending, g.adaptive, g.plain = {}, {}, {}, {}, False, True
    g.samples, g.mode, g.stale = {}, {}, set()
    g.episode, g.plain_ref = {}, {}

    def run(steps: int, tokens_per_verify: int) -> int:
        drafts, plain = 7, 0
        for _ in range(steps):
            v = g.choose(4, [None] * 4, drafts)
            g.observe(4, v, costs[(4, v)], tokens_per_verify if v > 1 else 4)
            plain += v == PLAIN
            drafts = 0 if v == PLAIN else 7
        return plain

    assert run(300, 5) > 270
    assert g.yields[8] < 0.7 * 0.0604 / 0.0219
    assert run(600, 18) < 200


def _one_bucket(n: int, block: int, costs: dict, per_sequence: float, mode: int) -> SpecGraphs:
    """The step-choice state of one bucket of n sequences, a drafter block of block tokens and no adaptive rows:
    real step costs, a long average of per_sequence tokens per sequence for the bucket's verify rows, and mode (the
    bucket's option, PLAIN for plain steps)."""
    from seventy.engine.spec_graphs import PLAIN, row_options

    g = SpecGraphs.__new__(SpecGraphs)
    v = verify_rows(n, block)
    g.block, g.buckets = block, (n,)
    g.rows, g.options = {n: v}, {n: row_options(n, block, False, True)}
    g.costs = dict(costs)
    g.steps, g.seen, g.pending, g.adaptive, g.plain = {}, {(n, PLAIN): 0, (n, v): 0}, {}, False, True
    g.yields, g.samples, g.mode, g.stale = {v: per_sequence}, {v: 1000}, {n: mode}, set()
    g.episode, g.plain_ref = {}, {}
    return g


def _drive(g: SpecGraphs, n: int, costs: dict, steps: int, per_sequence: float) -> list[int]:
    """The options of steps steps of n sequences in bucket n of g, each step with its graph's cost in costs; a
    speculative step gives per_sequence tokens for each sequence, a plain or one-row step one."""
    from seventy.engine.spec_graphs import PLAIN

    picks, drafts = [], 7
    for _ in range(steps):
        v = g.choose(n, [None] * n, drafts)
        g.observe(n, v, costs[(n, v)], n * per_sequence if v > 1 else n)
        picks.append(v)
        drafts = 0 if v == PLAIN else 7
    return picks


def test_the_tokens_per_sequence_count_only_the_counted_sequences():
    """observe() takes a step's cost when it gets a time (not None), and its tokens per sequence only from the
    sequences that the engine counts (no token limit below the step's rows, no stop token in the new tokens): a step
    whose sequences all end leaves the average and its sample count as they were."""
    from seventy.engine.spec_graphs import PLAIN

    g = _one_bucket(4, 4, {(4, PLAIN): 0.02, (4, 1): 0.025, (4, 4): 0.04}, 3.0, 4)
    g.samples = {4: 16}
    g.observe(4, 4, 0.06, 0, 0)
    assert g.costs[(4, 4)] == pytest.approx(0.05) and g.yields == {4: 3.0} and g.samples == {4: 16}
    g.observe(4, 4, None, 2, 1)
    assert g.yields[4] == pytest.approx(3.0 - (3.0 - 2.0) / 17) and g.samples == {4: 17}
    assert g.costs[(4, 4)] == pytest.approx(0.05)


def test_speculative_steps_recheck_plain_steps_only_where_they_can_change_the_choice():
    """In speculative steps, the recheck runs a plain step (and then a one-row step for the next drafts) only when
    plain steps could win: speculation leads by less than PLAIN_LEAD, or the verify cost moved by more than
    PLAIN_DRIFT since the last plain step (new contexts), or no plain step of the bucket was measured yet. Step
    costs of one V100, 27B Ternary Bonsai Q2_0 with its MTP layer (block 5), 4 streams of 2K tokens: plain 23.8 ms,
    one row 26.3 ms, 5 rows 54.5 ms. At 3.0 tokens per sequence speculation gives 1.31 times plain's tokens per
    second: one plain recheck in 128 steps (the first, to measure it), where every recheck ran one before."""
    from seventy.engine import spec_graphs
    from seventy.engine.spec_graphs import PLAIN

    costs = {(4, PLAIN): 0.0238, (4, 1): 0.0263, (4, 5): 0.0545}
    g = _one_bucket(4, 5, costs, 3.0, 5)
    picks = _drive(g, 4, costs, 4 * spec_graphs.RECHECK_EVERY, 3.0)
    assert picks.count(PLAIN) == 1 and picks.count(1) == 1 and g.mode[4] == 5
    g.yields[5] = 2.6
    picks = _drive(g, 4, costs, 2 * spec_graphs.RECHECK_EVERY, 2.6)
    assert picks.count(PLAIN) == 2 and g.mode[4] == 5
    longer = {(4, PLAIN): 0.0257, (4, 1): 0.0284, (4, 5): 0.0589}
    g.yields[5] = 3.0
    picks = _drive(g, 4, longer, 4 * spec_graphs.RECHECK_EVERY, 3.0)
    assert picks.count(PLAIN) == 1 and g.mode[4] == 5


def test_the_rechecks_of_a_plain_episode_follow_the_text_of_now():
    """When a bucket goes into plain steps, the average of tokens per sequence of its speculative option starts a
    plain mean again, in which the average from before counts as one step of the bucket, so the rechecks of the text
    now decide when speculation pays again; the mean goes on after the switch until it holds 1 / YIELD_WEIGHT
    sequences. Step costs of one V100, Inkling 2 Mini with DFlash2 (block 8) at 4 streams: plain 21.9 ms, one row
    24.2 ms, 8 rows 60.4 ms (speculation pays above 2.76 tokens per sequence, and takes over at 2.90). From an average
    of 2.0: rechecks of 3.3 tokens per sequence turn speculation on at the third recheck (before: about 30 rechecks,
    950 steps); rechecks of 2.2 keep plain steps."""
    from seventy.engine import spec_graphs
    from seventy.engine.spec_graphs import PLAIN

    costs = {(4, PLAIN): 0.0219, (4, 1): 0.0242, (4, 8): 0.0604}
    g = _one_bucket(4, 8, costs, 2.0, 8)
    picks = _drive(g, 4, costs, 4 * spec_graphs.RECHECK_EVERY, 3.3)
    checks = [i for i, v in enumerate(picks) if v == 8]
    assert picks[0] == PLAIN and g.mode[4] == 8
    assert PLAIN in picks[checks[1]:checks[2]] and PLAIN not in picks[checks[2]:] and g.episode == {}
    g = _one_bucket(4, 8, costs, 2.0, 8)
    picks = _drive(g, 4, costs, 8 * spec_graphs.RECHECK_EVERY, 2.2)
    k = picks.count(8)
    assert g.mode[4] == PLAIN and k >= 7 and picks.count(1) == k and g.episode == {(4, 8): 4 * (k + 1)}
    assert g.yields[8] == pytest.approx(2.2 - 0.2 / (k + 1))
