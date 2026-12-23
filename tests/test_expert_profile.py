"""Expert profiles (seventy/model/moe.py): the counts of the ranks of a run and of later runs add up in one file,
the ranking puts the most used experts first, a file for another model is not used, and the built-in profiles of
Qwen3.8-Flash-Next and Inkling 2 Mini match their shapes."""

from types import SimpleNamespace

import pytest
import torch

from seventy.model import moe


def _cfg(layers=2, experts=8):
    return SimpleNamespace(exp=object(), num_layers=layers, num_experts=experts, experts_per_token=2, hidden_size=64)


def _layer(prefix, e0, uses):
    m = moe.MoE.__new__(moe.MoE)
    m.prefix, m.e0 = prefix, e0
    m.cache = SimpleNamespace(uses=torch.tensor(uses, dtype=torch.int32))
    return m


def test_counts_of_ranks_and_runs_add_up(tmp_path):
    path = tmp_path / "profile.json"
    cfg = _cfg()
    moe.save_profile(path, cfg, [_layer("l.0.mlp", 0, [5, 0, 1, 9]), _layer("l.1.mlp", 0, [0, 0, 0, 1])])
    moe.save_profile(path, cfg, [_layer("l.0.mlp", 4, [2, 7, 0, 0]), _layer("l.1.mlp", 4, [3, 3, 0, 0])])
    moe.save_profile(path, cfg, [_layer("l.0.mlp", 0, [1, 0, 0, 0])])
    ranking = moe.load_profile(path, cfg)
    assert ranking["l.0.mlp"] == [3, 5, 0, 4, 2, 1, 6, 7]
    assert ranking["l.1.mlp"][:3] == [4, 5, 3]
    assert moe.load_profile(path, _cfg(experts=16)) is None
    moe.save_profile(path, _cfg(experts=16), [_layer("l.0.mlp", 0, [1] * 16)])
    assert moe.load_profile(path, cfg) is None and moe.load_profile(path, _cfg(experts=16)) is not None


def test_builtin_flash_next_profile():
    cfg = SimpleNamespace(exp=object(), num_layers=48, num_experts=512, experts_per_token=10, hidden_size=2560)
    ranking = moe.builtin_profile(cfg)
    assert ranking is not None and len(ranking) == 48
    assert all(sorted(r) == list(range(512)) for r in ranking.values())
    assert moe.builtin_profile(_cfg()) is None


def test_builtin_inkling_profile():
    """Inkling 2 Mini's built-in profile ranks the 128 experts of each layer whose experts can stay in host memory
    (layers 0 to 19; the MXFP8 layers 20 to 23 stay on the GPUs), under the names of Inkling2MoE."""
    cfg = SimpleNamespace(family="inkling2", num_layers=24, num_experts=128, experts_per_token=8, hidden_size=2304)
    ranking = moe.builtin_profile(cfg)
    assert ranking is not None and set(ranking) == {f"model.llm.layers.{i}.mlp" for i in range(20)}
    assert all(sorted(r) == list(range(128)) for r in ranking.values())


def test_a_profile_file_that_does_not_fit_the_model_stops_the_start(tmp_path):
    """--expert-profile with a file of another model or version, or a file that is not a profile, stops the engine
    before it loads (it would not use the file and would replace it); a new file and a profile of the model start.
    Which models have a built-in profile is known without reading the rankings."""
    from seventy import expert_profiles
    from seventy.engine.engine import _check_expert_profile

    cfg = _cfg()
    good = tmp_path / "good.json"
    moe.save_profile(good, cfg, [_layer("l.0.mlp", 0, [5, 0, 1, 9])])
    other = tmp_path / "other.json"
    moe.save_profile(other, _cfg(experts=16), [_layer("l.0.mlp", 0, [1] * 16)])
    (tmp_path / "text.json").write_text("not json")
    model = SimpleNamespace(text=cfg)
    for ok in (good, tmp_path / "new.json"):
        _check_expert_profile(SimpleNamespace(expert_profile=str(ok)), model)
    _check_expert_profile(SimpleNamespace(expert_profile=None), model)
    for bad, why in ((other, "the profile of another model"), (tmp_path / "text.json", "not an expert profile"),
                     (tmp_path, "it is a folder")):
        with pytest.raises(ValueError, match=f"--expert-profile {bad}: .*{why}"):
            _check_expert_profile(SimpleNamespace(expert_profile=str(bad)), model)
    assert moe.load_profile(other, _cfg(experts=16)) is not None
    flash = SimpleNamespace(exp=object(), num_layers=48, num_experts=512, experts_per_token=10, hidden_size=2560)
    assert expert_profiles.has_builtin_profile(flash) and not expert_profiles.has_builtin_profile(_cfg())
    nano = SimpleNamespace(family="nemochonk", num_layers=56, num_experts=512, experts_per_token=22, hidden_size=4096)
    assert not expert_profiles.has_builtin_profile(nano)


def test_a_counting_cache_needs_no_expert_stack(tmp_path):
    """A layer whose experts all stay on the GPU, in any form (GGUF blocks, FP16), counts its picks in a cache
    without slots (ExpertCache.counting): prefill picks of this rank's experts add up, others are not counted, and
    save_profile writes them (the plan kernels add the decode picks: tests/test_expert_counts.py)."""
    from seventy.ops import kernels_available

    if not kernels_available():
        pytest.skip("needs the kernel library")
    cache = moe.ExpertCache.counting(4, "cpu")
    assert cache.pool == 0 and cache.residents() == [] and cache.uses.tolist() == [0, 0, 0, 0]
    cache.count_prefill(torch.tensor([[4, 7], [5, 2], [4, 9]], dtype=torch.int32), 4)
    assert cache.uses.tolist() == [2, 1, 0, 1]
    layer = _layer("l.0.mlp", 4, [0, 0, 0, 0])
    layer.cache = cache
    moe.save_profile(tmp_path / "p.json", _cfg(), [layer])
    assert moe.load_profile(tmp_path / "p.json", _cfg())["l.0.mlp"][:3] == [4, 5, 7]
