"""SEVENTY_ROW_INVARIANT=1 covers the families whose decode and verify steps were shown to give each row the same bits
(Inkling 2, the Qwen3.5 family with Qwen4-Exp, MiniCPM5 and Mistral 5 Nano with an INT8 KV cache); the engine refuses
to start any other model in that mode (seventy.families.Family.row_invariant_gap)."""
from types import SimpleNamespace

from seventy import families


def _cfg(exp=None):
    return SimpleNamespace(text=SimpleNamespace(exp=exp))


def test_covered_families_and_caches():
    assert families.named("inkling2").row_invariant_gap(_cfg(), "int8") is None
    assert families.named("inkling2").row_invariant_gap(_cfg(), "fp16") is None
    assert families.named("qwen").row_invariant_gap(_cfg(), "int8") is None
    assert families.named("qwen").row_invariant_gap(_cfg(exp=object()), "int8") is None
    assert families.named("minicpm5").row_invariant_gap(_cfg(), "int8") is None
    assert families.named("nemochonk").row_invariant_gap(_cfg(), "int8") is None


def test_other_models_and_caches_name_the_gap():
    assert "INT8" in families.named("qwen").row_invariant_gap(_cfg(), "fp16")
    assert "INT8" in families.named("minicpm5").row_invariant_gap(_cfg(), "fp16")
    assert "INT8" in families.named("qwen").row_invariant_gap(_cfg(exp=object()), "fp16")
    assert families.named("llama").row_invariant_gap(_cfg(), "int8")
    assert "INT8" in families.named("nemochonk").row_invariant_gap(_cfg(), "fp16")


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
    """engine.row_invariant_scope: more than 64 sequences (plain steps of more rows) and a drafter block beyond the
    rows that the family's row-invariant attention covers are refused; the families give their limits."""
    from seventy.engine.engine import row_invariant_scope

    assert row_invariant_scope(64, 10, 8) is None
    assert row_invariant_scope(8, None, 16) is None
    assert "--max-num-seqs 80" in row_invariant_scope(80, 10, 8)
    assert "16 tokens" in row_invariant_scope(8, 10, 16)

    def cfg(heads, kv):
        return SimpleNamespace(text=SimpleNamespace(num_heads=heads, num_kv_heads=kv))

    assert families.named("inkling2").row_invariant_tokens(cfg(24, 8)) == 10
    assert families.named("qwen").row_invariant_tokens(cfg(24, 4)) == 10
    assert families.named("minicpm5").row_invariant_tokens(cfg(32, 2)) == 32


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
