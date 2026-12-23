"""SEVENTY_ROW_INVARIANT=1 covers the families whose decode and verify steps were shown to give each row the same bits
(Inkling 2, the Qwen3.5 family and MiniCPM5 with an INT8 KV cache); the engine refuses to start any other model in
that mode (seventy.families.Family.row_invariant_gap)."""
from types import SimpleNamespace

from seventy import families


def _cfg(exp=None):
    return SimpleNamespace(text=SimpleNamespace(exp=exp))


def test_covered_families_and_caches():
    assert families.named("inkling2").row_invariant_gap(_cfg(), "int8") is None
    assert families.named("inkling2").row_invariant_gap(_cfg(), "fp16") is None
    assert families.named("qwen").row_invariant_gap(_cfg(), "int8") is None
    assert families.named("minicpm5").row_invariant_gap(_cfg(), "int8") is None


def test_other_models_and_caches_name_the_gap():
    assert "INT8" in families.named("qwen").row_invariant_gap(_cfg(), "fp16")
    assert "INT8" in families.named("minicpm5").row_invariant_gap(_cfg(), "fp16")
    assert "Qwen4" in families.named("qwen").row_invariant_gap(_cfg(exp=object()), "int8")
    assert families.named("llama").row_invariant_gap(_cfg(), "int8")
    assert families.named("nemochonk").row_invariant_gap(_cfg(), "int8")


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
    plain = starts[:3]
    one = attention_hd.token_layout(tables, plain, lens, 1)
    assert all(a is b for a, b in zip(one, (tables, plain, lens)))


def test_row_invariant_attention_variant_is_chosen_by_the_setting(monkeypatch):
    """attention_hd.attend in the row-invariant mode with an INT8 cache and the same number of new tokens in each
    sequence: decode_canon for "ranges", decode_tokens (once per step for the layout) for "tokens"; other steps
    take decode."""
    import torch

    from seventy.engine.step import StepInput
    from seventy.ops import attention_hd, kernels

    calls = []
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    monkeypatch.setattr(attention_hd, "decode_canon", lambda *a, **k: calls.append("canon"))
    monkeypatch.setattr(attention_hd, "decode", lambda *a, **k: calls.append("decode"))
    monkeypatch.setattr(attention_hd, "decode_tokens", lambda *a, **k: calls.append(("tokens", id(a[-1]))))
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
    assert calls[0] == "canon" and calls[-1] == "decode"
    assert [c[0] for c in calls[1:4]] == ["tokens"] * 3 and len({c[1] for c in calls[1:4]}) == 1
    assert len(made) == 1
