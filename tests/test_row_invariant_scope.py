"""SEVENTY_ROW_INVARIANT=1 covers the families whose decode and verify steps were shown to give each row the same bits
(Inkling 2, Mistral 5 Nano, the Qwen3.5 family with Qwen4-Exp, MiniCPM5 and the Llama models on MiniCPM5's text model,
with an INT8 or an FP16 KV cache); the engine refuses to start any other model in that mode
(seventy.families.Family.row_invariant_gap)."""
from types import SimpleNamespace

from seventy import families


def _cfg(exp=None):
    return SimpleNamespace(text=SimpleNamespace(exp=exp))


COVERED = ("inkling2", "qwen", "minicpm5", "nemochonk", "llama")


def test_covered_families_and_caches():
    for name in COVERED:
        for kv in ("int8", "fp16"):
            assert families.named(name).row_invariant_gap(_cfg(), kv) is None, (name, kv)
    for kv in ("int8", "fp16"):
        assert families.named("qwen").row_invariant_gap(_cfg(exp=object()), kv) is None


def test_a_family_without_row_invariant_kernels_names_the_gap():
    """Every family of seventy is covered; a family that does not say so (Family's own rule) is refused."""
    from seventy.families import _FAMILIES

    families.named("qwen")
    assert {f.name for f in _FAMILIES} == set(COVERED)
    other = SimpleNamespace(display_name="Other")
    assert families.Family.row_invariant_gap(other, _cfg(), "int8") == "Other models have no row-invariant kernels"


def test_row_variant_turns_the_mode_off_for_its_block_only(monkeypatch):
    """kernels.row_variant (the drafters' calls): the default launch shapes inside, the mode back after the block, also
    after an error."""
    import pytest

    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    with kernels.row_variant():
        assert kernels.ROW_INVARIANT is False
    assert kernels.ROW_INVARIANT is True
    with pytest.raises(RuntimeError), kernels.row_variant():
        raise RuntimeError("drafter failed")
    assert kernels.ROW_INVARIANT is True


def test_token_layout_makes_each_token_a_sequence_of_its_own():
    """attention_hd.token_layout (the "tokens" row-invariant attention): token j of sequence b becomes sequence
    b * n + j with b's block table and the context of the keys before it; one token per sequence keeps the step."""
    import torch

    from seventy.ops import attention_hd

    tables = torch.tensor([[3, 1, 4], [5, 9, 2]], dtype=torch.int32)
    starts = torch.tensor([0, 3, 6], dtype=torch.int32)
    lens = torch.tensor([20, 7], dtype=torch.int32)
    t, s, c = attention_hd.token_layout(tables, starts, lens, 3)
    assert t.tolist() == [[3, 1, 4]] * 3 + [[5, 9, 2]] * 3
    assert s.tolist() == list(range(7))
    assert c.tolist() == [20, 21, 22, 7, 8, 9]
    single = attention_hd.token_layout(tables[:1], starts[:2], lens[:1], 4)
    assert single[0].is_contiguous() and single[0].tolist() == [[3, 1, 4]] * 4
    plain = starts[:3]
    one = attention_hd.token_layout(tables, plain, lens, 1)
    assert all(a is b for a, b in zip(one, (tables, plain, lens)))


def test_row_invariant_attention_variant_is_chosen_by_the_setting(monkeypatch):
    """attention_hd.attend in the row-invariant mode with an INT8 cache and the same number of new tokens in each
    sequence: decode_canon for "ranges", decode_tokens (once per step for the layout) for "tokens"; a step with other
    numbers of new tokens per sequence: the variant once per number (kernels.by_token_count)."""
    import torch

    from seventy.engine.step import StepInput
    from seventy.ops import attention_hd, kernels

    calls = []
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    def fake(name):
        def fn(*a, **k):
            calls.append((name, id(a[-1]), a[0].shape[0]))
            return torch.zeros(a[0].shape[0], 32 * 128, dtype=torch.float16)
        return fn

    monkeypatch.setattr(attention_hd, "decode_canon", fake("canon"))
    monkeypatch.setattr(attention_hd, "decode", fake("decode"))
    monkeypatch.setattr(attention_hd, "decode_tokens", fake("tokens"))
    made = []
    real = attention_hd.token_layout
    monkeypatch.setattr(attention_hd, "token_layout", lambda *a: made.append(1) or real(*a))
    k_cache = torch.zeros(4, 16, 2, 128, dtype=torch.int8)
    scale = torch.ones(4, 16, 2)
    q = torch.zeros(4, 32, 128)

    def step(starts):
        return StepInput(token_ids=torch.zeros(starts[-1]), positions=torch.zeros(3, starts[-1]),
                         block_tables=torch.zeros(2, 4, dtype=torch.int32), logit_rows=torch.zeros(1),
                         query_start=starts, context_lens=[5, 9], state_slots=[0, 0], block_size=16,
                         query_start_t=torch.tensor(starts, dtype=torch.int32),
                         context_lens_t=torch.tensor([5, 9], dtype=torch.int32))

    monkeypatch.setattr(attention_hd, "ROW_INVARIANT_ATTENTION", "ranges")
    attention_hd.attend(q, q, k_cache, k_cache, step([0, 2, 4]), 0.1, scale, scale)
    monkeypatch.setattr(attention_hd, "ROW_INVARIANT_ATTENTION", "tokens")
    uniform = step([0, 2, 4])
    for _ in range(3):
        attention_hd.attend(q, q, k_cache, k_cache, uniform, 0.1, scale, scale)
    attention_hd.attend(q, q, k_cache, k_cache, step([0, 1, 4]), 0.1, scale, scale)
    assert calls[0][0] == "canon"
    assert [c[0] for c in calls[1:4]] == ["tokens"] * 3 and len({c[1] for c in calls[1:4]}) == 1
    assert sorted((c[0], c[2]) for c in calls[4:]) == [("tokens", 1), ("tokens", 3)]
    assert len(made) == 1


def test_pad_rows_only_pads_steps_of_the_mode_on_the_gpu(monkeypatch):
    """kernels.pad_rows keeps x off the GPU and outside the mode."""
    import torch

    from seventy.ops import kernels

    x = torch.ones(3, 8)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    assert kernels.pad_rows(x) is x
    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    assert kernels.pad_rows(x) is x


def test_by_token_count_runs_each_number_of_new_tokens_as_one_step():
    """kernels.by_token_count: a step with 2, 1, 2 and 3 new tokens runs fn once per count, on the rows, table rows
    and contexts of those sequences, and puts each output row back at its place."""
    import torch

    from seventy.ops import kernels

    starts = [0, 2, 3, 5, 8]
    q = torch.arange(8, dtype=torch.float16).view(8, 1, 1).expand(8, 2, 2).contiguous()
    tables = torch.tensor([[10], [11], [12], [13]], dtype=torch.int32)
    lens = torch.tensor([100, 200, 300, 400], dtype=torch.int32)
    calls = []

    def fn(q_, qkv_, tables_, starts_, lens_, n):
        calls.append((n, tables_[:, 0].tolist(), starts_.tolist(), lens_.tolist()))
        return q_.reshape(q_.shape[0], -1) + 100 * n

    out = kernels.by_token_count(fn, q, q, tables, starts, lens, 4)
    assert sorted(calls) == [(1, [11], [0, 1], [200]), (2, [10, 12], [0, 2, 4], [100, 300]),
                             (3, [13], [0, 3], [400])]
    count = [2, 2, 1, 2, 2, 3, 3, 3]
    assert out[:, 0].tolist() == [r + 100 * c for r, c in enumerate(count)]


def test_settings_beyond_the_mode_are_refused_at_start_with_the_reason():
    """engine.row_invariant_scope: a drafter block beyond the rows that the family's row-invariant attention covers
    is refused; any number of sequences is covered (steps of more than 64 rows run in parts); the families give their
    limits."""
    from seventy.engine.engine import row_invariant_scope

    assert row_invariant_scope(64, 10, 8) is None
    assert row_invariant_scope(8, None, 16) is None
    assert row_invariant_scope(80, 10, 8) is None and row_invariant_scope(256, None, 16) is None
    assert "16 tokens" in row_invariant_scope(8, 10, 16)

    def cfg(heads, kv):
        return SimpleNamespace(text=SimpleNamespace(num_heads=heads, num_kv_heads=kv))

    assert families.named("inkling2").row_invariant_tokens(cfg(24, 8)) == 21
    assert families.named("qwen").row_invariant_tokens(cfg(24, 4)) == 10
    assert families.named("minicpm5").row_invariant_tokens(cfg(32, 2)) == 32


def test_decode_steps_of_more_than_64_rows_run_in_whole_parts_in_turn(monkeypatch):
    """engine.step_parts: a step of more than 64 rows runs as parts of whole 64 rows (on the CUDA graphs; in the
    row-invariant mode also without them), each sequence once and whole (its rows are its new tokens); the
    sequences beyond the last whole part wait, and the ones that ran longest ago go first in the next step, so 100
    streams take turns: each runs in 16 of 25 steps, and a stream that joins runs in the next step. A step of at most
    64 rows runs whole, and so does every step outside the mode without graphs."""
    from seventy.engine import engine
    from seventy.ops import kernels

    def works(counts):
        return [SimpleNamespace(count=c, request=SimpleNamespace(ran=0)) for c in counts]

    for mode, graphs in ((True, False), (True, True), (False, True)):
        monkeypatch.setattr(kernels, "ROW_INVARIANT", mode)
        work = works([1] * 130)
        parts = engine.step_parts(work, graphs)
        assert [len(p) for p in parts] == [64, 64] and [w for p in parts for w in p] == work[:128]
        assert [w.request.ran for w in work[128:]] == [0, 0]
        again = engine.step_parts(work, graphs)
        assert again[0][:2] == work[128:] and all(sum(w.count for w in p) == 64 for p in again)
        hundred, runs = works([1] * 100), {}
        for _ in range(25):
            for p in engine.step_parts(hundred, graphs):
                for w in p:
                    runs[id(w)] = runs.get(id(w), 0) + 1
        assert sorted(runs.values()) == [16] * 100
        late = works([1])
        assert late[0] in engine.step_parts(hundred + late, graphs)[0]
        assert engine.step_parts(work[:64], graphs) == [work[:64]] and engine.step_parts([], graphs) == []
        mixed = works([1] * 60 + [8, 1])
        assert [len(p) for p in engine.step_parts(mixed, graphs)] == [60] and mixed[60].request.ran == 0
    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    work = works([1] * 100)
    assert engine.step_parts(work, False) == [work]


def test_host_verify_steps_keep_to_the_row_limit():
    """Scheduler max_step_rows: a decode step of sequences with drafts holds at most that many rows; the sequences
    beyond it verify no drafts in that step."""
    from seventy.engine.sampling import SamplingParams
    from seventy.engine.scheduler import Request, Scheduler

    s = Scheduler(num_blocks=400, block_size=16, num_slots=12, max_model_len=4096, prefill_budget=4096,
                  max_step_rows=64)
    rs = [Request(f"r{i}", [5 + i] * 40, SamplingParams(max_tokens=50)) for i in range(10)]
    for r in rs:
        s.add(r)
    for _ in range(12):
        plan = s.schedule()
        for w in plan.prefill:
            w.request.computed = w.start + w.count
            if w.request.computed == w.request.length:
                w.request.output.append(9)
        if any(r.computed == r.length - 1 for r in rs):
            break
    for r in rs:
        r.draft = [1] * 7
    plan = s.schedule()
    assert len(plan.decode) == 10 and sum(w.count for w in plan.decode) <= 64
    assert sorted(w.count for w in plan.decode) == [1, 1, 1, 8, 8, 8, 8, 8, 8, 8]


def test_the_mode_is_a_switch_that_is_off_by_default(monkeypatch):
    """seventy engine --repeatable turns the mode on (SEVENTY_ROW_INVARIANT=1, which kernels.ROW_INVARIANT reads when
    the engine's modules load); without the option the mode stays off."""
    import os

    from seventy import __main__ as cli

    monkeypatch.setattr(cli, "_gpu_problems", lambda tp: ["no GPU in this test"])
    for options, want in (([], None), (["--repeatable"], "1")):
        env = {k: v for k, v in os.environ.items() if k != "SEVENTY_ROW_INVARIANT"}
        monkeypatch.setattr(os, "environ", env)
        assert cli.main(["engine", "--model", "/path/to/model", *options]) == 1
        assert env.get("SEVENTY_ROW_INVARIANT") == want


def _fp16_step(starts, lens):
    import torch

    from seventy.engine.step import StepInput

    n = len(lens)
    return StepInput(token_ids=torch.zeros(starts[-1]), positions=torch.zeros(3, starts[-1]),
                     block_tables=torch.arange(n * 4, dtype=torch.int32).view(n, 4), logit_rows=torch.zeros(1),
                     query_start=starts, context_lens=lens, state_slots=[0] * n, block_size=16,
                     query_start_t=torch.tensor(starts, dtype=torch.int32),
                     context_lens_t=torch.tensor(lens, dtype=torch.int32))


def test_fp16_caches_take_the_token_form_in_the_mode(monkeypatch):
    """With an FP16 cache (decode_canon takes INT8 caches only) the mode runs attention_hd.decode_tokens, whatever
    ROW_INVARIANT_ATTENTION says; outside the mode the plain decode."""
    import torch

    from seventy.ops import attention_hd, kernels

    calls = []
    monkeypatch.setattr(attention_hd, "decode_tokens", lambda *a, **k: calls.append("tokens") or a[0].new_zeros(
        a[0].shape[0], 32 * 128))
    monkeypatch.setattr(attention_hd, "decode", lambda *a, **k: calls.append("decode") or a[0].new_zeros(
        a[0].shape[0], 32 * 128))
    monkeypatch.setattr(attention_hd, "ROW_INVARIANT_ATTENTION", "ranges")
    cache = torch.zeros(4, 16, 2, 128, dtype=torch.float16)
    q = torch.zeros(4, 32, 128, dtype=torch.float16)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    attention_hd.attend(q, q, cache, cache, _fp16_step([0, 2, 4], [5, 9]), 0.1)
    attention_hd.attend(q, q, cache, cache, _fp16_step([0, 1, 4], [5, 9]), 0.1)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    attention_hd.attend(q, q, cache, cache, _fp16_step([0, 2, 4], [5, 9]), 0.1)
    assert calls == ["tokens", "tokens", "tokens", "decode"]


def test_qwen_fp16_attention_runs_each_token_as_a_decode_row(monkeypatch):
    """Qwen3.5 attention over an FP16 cache in the mode (AttentionLayer._tokens_attention): the decode kernel on the
    token layout (each new token a sequence of its own with the keys before it) with the split count of one
    sequence, the same for 1 and 3 sequences; other numbers of new tokens per sequence once per number."""
    import torch

    from seventy.model.qwen3_5 import AttentionLayer
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "_sm_count", lambda device: 80)
    seen = []

    def fake(q, qkv, k, v, tables, starts, lens, max_query_len, max_blocks, scale, *a, splits=None, **kw):
        seen.append((tables.tolist(), starts.tolist(), lens.tolist(), max_query_len, splits))
        return q.new_zeros(q.shape[0], q.shape[1] * 256)

    monkeypatch.setattr(kernels, "decode_attention", fake)
    layer = AttentionLayer.__new__(AttentionLayer)
    layer.scale = 0.1
    cache = torch.zeros(4, 16, 2, 256, dtype=torch.float16)
    one = kernels.decode_attention_splits(1, 2, None)
    q = torch.zeros(6, 8, 256, dtype=torch.float16)
    layer._tokens_attention(q, q, cache, cache, _fp16_step([0, 2, 4, 6], [5, 9, 20]), 2)
    assert seen[-1] == ([[0, 1, 2, 3]] * 2 + [[4, 5, 6, 7]] * 2 + [[8, 9, 10, 11]] * 2, list(range(7)),
                        [5, 6, 9, 10, 20, 21], 1, one)
    layer._tokens_attention(q[:1], q[:1], cache, cache, _fp16_step([0, 1], [7]), 1)
    assert seen[-1][2:] == ([7], 1, one)
    seen.clear()
    layer._tokens_attention(q[:4], q[:4], cache, cache, _fp16_step([0, 1, 4], [5, 9]), 3)
    assert sorted((s[2], s[4]) for s in seen) == [([5], one), ([9, 10, 11], one)]


def test_canon_ranges_follow_the_sms_per_kv_head(monkeypatch):
    """kernels.canon_ranges: SMs per KV head of the GPU (80 SMs: 80 ranges for 1 KV head per GPU, 40 for 2, 20 for 4),
    at least CANON_MIN_RANGES; a constant per GPU and model, so every step of an engine takes the same ranges."""
    import torch

    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "_sm_count", lambda device: 80)
    dev = torch.device("cuda", 0)
    assert [kernels.canon_ranges(h, dev) for h in (1, 2, 4, 8)] == [80, 40, 20, kernels.CANON_MIN_RANGES]


def test_exact_attention_takes_the_row_invariant_attention_outside_the_mode(monkeypatch):
    """kernels.EXACT_ATTENTION (--exact-drafts): invariant_attention holds outside the row-invariant mode for one
    sequence, attention_hd.attend takes decode_tokens for a step of one sequence and decode for two, and row_variant
    (the drafters) turns it off for its block only."""
    import torch

    from seventy.engine.step import StepInput
    from seventy.ops import attention_hd, kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    monkeypatch.setattr(kernels, "EXACT_ATTENTION", False)
    assert not kernels.invariant_attention()
    monkeypatch.setattr(kernels, "EXACT_ATTENTION", True)
    assert kernels.invariant_attention()
    with kernels.row_variant():
        assert not kernels.invariant_attention()
    assert kernels.EXACT_ATTENTION and not kernels.ROW_INVARIANT
    calls = []
    monkeypatch.setattr(attention_hd, "decode_tokens", lambda *a, **k: calls.append("tokens") or a[0])
    monkeypatch.setattr(attention_hd, "decode", lambda *a, **k: calls.append("decode") or a[0])
    monkeypatch.setattr(attention_hd, "_step_token_layout", lambda step: None)
    monkeypatch.setattr(attention_hd, "ROW_INVARIANT_ATTENTION", "tokens")
    k_cache = torch.zeros(4, 16, 2, 128, dtype=torch.int8)
    scale = torch.ones(4, 16, 2)
    q = torch.zeros(4, 32, 128)

    def step(seqs):
        starts = [2 * b for b in range(seqs + 1)]
        return StepInput(token_ids=torch.zeros(2 * seqs), positions=torch.zeros(3, 2 * seqs),
                         block_tables=torch.zeros(seqs, 4, dtype=torch.int32), logit_rows=torch.zeros(1),
                         query_start=starts, context_lens=[5, 9][:seqs], state_slots=[0] * seqs, block_size=16,
                         query_start_t=torch.tensor(starts, dtype=torch.int32),
                         context_lens_t=torch.tensor([5, 9][:seqs], dtype=torch.int32))

    attention_hd.attend(q[:2], q[:2], k_cache, k_cache, step(1), 0.1, scale, scale)
    attention_hd.attend(q, q, k_cache, k_cache, step(2), 0.1, scale, scale)
    monkeypatch.setattr(kernels, "EXACT_ATTENTION", False)
    attention_hd.attend(q[:2], q[:2], k_cache, k_cache, step(1), 0.1, scale, scale)
    assert calls == ["tokens", "decode", "decode"]


def test_plain_steps_of_one_sequence_take_the_row_invariant_attention(monkeypatch):
    """Qwen3.5-family full attention on INT8 caches (qwen3_5.canon_step): a plain step of one sequence takes
    canon_attention also at the default (it is faster there); steps of several sequences, verify steps and FP16 caches
    take the other kernels unless the row-invariant attention is on (kernels.invariant_attention); a step with more
    than 64 rows per KV head never takes it."""
    import torch

    from seventy.engine.step import StepInput
    from seventy.model.qwen3_5 import CANON_PLAIN_SEQS, canon_step
    from seventy.ops import kernels

    def step(tokens: int, seqs: int) -> StepInput:
        starts = [b * tokens for b in range(seqs + 1)]
        return StepInput(token_ids=torch.zeros(starts[-1]), positions=torch.zeros(3, starts[-1]),
                         block_tables=torch.zeros(seqs, 4, dtype=torch.int32), logit_rows=torch.zeros(1),
                         query_start=starts, context_lens=[700] * seqs, state_slots=[0] * seqs, block_size=16,
                         query_start_t=torch.tensor(starts, dtype=torch.int32),
                         context_lens_t=torch.tensor([700] * seqs, dtype=torch.int32))

    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    monkeypatch.setattr(kernels, "EXACT_ATTENTION", False)
    assert CANON_PLAIN_SEQS == 1
    assert canon_step(step(1, 1), 1, 6, True)
    assert not canon_step(step(1, 2), 1, 6, True)
    assert not canon_step(step(8, 1), 8, 6, True)
    assert not canon_step(step(1, 1), 1, 6, False)
    monkeypatch.setattr(kernels, "EXACT_ATTENTION", True)
    assert canon_step(step(8, 1), 8, 6, True) and not canon_step(step(1, 4), 1, 6, True)
    assert not canon_step(step(8, 1), 8, 12, True)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    assert canon_step(step(1, 4), 1, 6, True) and canon_step(step(8, 2), 8, 6, True)


def test_nvfp4_rows_share_follows_the_row_count():
    """kernels.nvfp4_rows_share: one column tile per block up to 16 rows, NVFP4_ROWS_SHARE from 17 to 32 rows, and
    above 32 rows for weights of at least 200 column tiles (every share gives the same bits)."""
    from seventy.ops import kernels

    share = kernels.NVFP4_ROWS_SHARE
    assert [kernels.nvfp4_rows_share(m, 386) for m in (1, 8, 9, 16, 17, 32, 33, 64)] == [1] * 4 + [share] * 4
    assert [kernels.nvfp4_rows_share(m, 160) for m in (1, 16, 17, 24, 32, 33, 64)] == [1, 1] + [share] * 3 + [1, 1]
