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
