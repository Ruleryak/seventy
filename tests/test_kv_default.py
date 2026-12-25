"""The KV cache format of a start that does not choose one (--kv-cache-dtype) is the model's: int8g32 (one scale per
32 values) for the Qwen4 MoE models (families.qwen.QwenFamily.kv_dtype_default: with one scale per token and head
their attention output moves by about 1.4 %), int8 for the others. The command line, EngineConfig, the panel's
settings, its plan, the Models page and Guided all take it."""

import copy

import pytest

from seventy import families
from seventy import __main__ as cli
from seventy.config import parse_config
from seventy.engine.engine import EngineConfig
from seventy.panel import guided, models, planner
from seventy.panel.supervisor import Settings
from test_families import qwen_dense, qwen_exp
from test_panel_families import MINICPM5, V100_CUDA, fake_inventory, skeleton


def qwen4_moe() -> dict:
    """A small Qwen4 MoE text config (model_type qwen4_moe_text, text only)."""
    raw = copy.deepcopy(qwen_exp())
    raw["text_config"]["model_type"] = "qwen4_moe_text"
    raw["architectures"] = ["Qwen4MoeForCausalLM"]
    return raw


def test_qwen4_moe_models_start_with_int8g32_kv_and_the_others_with_int8():
    q4, flash_next, dense = parse_config(qwen4_moe()), parse_config(qwen_exp()), parse_config(qwen_dense())
    assert families.of(q4).kv_dtype_default(q4) == "int8g32"
    assert families.of(flash_next).kv_dtype_default(flash_next) == "int8"
    assert families.of(dense).kv_dtype_default(dense) == "int8"
    assert families.Family.kv_dtype_default(families.of(dense), dense) == "int8"
    for cfg in (q4, flash_next, dense):
        assert families.of(cfg).kv_dtype_default(cfg) in families.of(cfg).kv_formats(cfg)


def test_the_engine_command_leaves_the_format_to_the_model(monkeypatch):
    got = []
    monkeypatch.setattr(cli, "cmd_engine", lambda args: got.append(args) or 0)
    assert cli.main(["engine", "--model", "/path/to/model"]) == 0
    assert got[0].kv_cache_dtype is None and EngineConfig(model="/path/to/model").kv_dtype is None
    assert cli.main(["engine", "--model", "/path/to/model", "--kv-cache-dtype", "int8"]) == 0
    assert got[1].kv_cache_dtype == "int8"
    assert cli.main(["engine", "--model", "/path/to/model", "--kv-cache-dtype", "int8g32"]) == 0
    assert got[2].kv_cache_dtype == "int8g32"


def test_panel_settings_pass_the_format_only_when_chosen():
    plain = Settings(model="/m", gpus=[0])
    assert plain.kv_cache_dtype is None and "--kv-cache-dtype" not in plain.command()
    cmd = Settings(model="/m", gpus=[0], kv_cache_dtype="int8").command()
    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "int8"


def test_the_plan_takes_the_model_default():
    q4, flash_next = parse_config(qwen4_moe()), parse_config(qwen_exp())
    assert planner.with_kv(Settings(model="/m", gpus=[0]), q4).kv_cache_dtype == "int8g32"
    assert planner.with_kv(Settings(model="/m", gpus=[0]), flash_next).kv_cache_dtype == "int8"
    assert planner.with_kv(Settings(model="/m", gpus=[0], kv_cache_dtype="int8"), q4).kv_cache_dtype == "int8"


def test_guided_keeps_the_model_default_unless_the_priority_is_exact():
    both = {"kv_dtypes": ["int8", "fp16"]}
    for priority in ("balanced", "fast", "exact"):
        assert guided.kv_format(priority, {**both, "kv_default": "fp16"}) == "fp16"
    three = {"kv_dtypes": ["int8", "int8g32", "fp16"], "kv_default": "int8g32"}
    assert [guided.kv_format(p, three) for p in ("balanced", "fast", "exact")] == ["int8g32", "int8g32", "fp16"]
    assert [guided.kv_format(p, {**both, "kv_default": "int8"}) for p in ("balanced", "fast", "exact")] == \
        ["int8", "int8", "fp16"]
    assert guided.kv_format("exact", {"kv_dtypes": ["int8"], "kv_default": "int8"}) == "int8"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


def test_models_page_and_guided_take_the_model_default(cache):
    """The model check gives the default (kv_default); Guided keeps it unless the priority is exact (FP16)."""
    cpm = skeleton(MINICPM5, cache)
    d, inv = models.check(cpm, V100_CUDA, 4).details, fake_inventory()
    assert d["kv_default"] == "int8" and d["kv_dtypes"] == ["int8", "fp16"]
    profile = {"model": str(cpm), "gpus": 4, "use": "agents", "think": "normal"}
    assert guided.derive({**profile, "priority": "balanced"}, d, inv)["kv_cache_dtype"] == "int8"
    fp16 = {**d, "kv_default": "fp16"}
    for priority in ("balanced", "fast", "exact"):
        assert guided.derive({**profile, "priority": priority}, fp16, inv)["kv_cache_dtype"] == "fp16"
    g32 = {**d, "kv_dtypes": ["int8", "int8g32", "fp16"], "kv_default": "int8g32"}
    assert [guided.derive({**profile, "priority": p}, g32, inv)["kv_cache_dtype"] for p in ("balanced", "exact")] == \
        ["int8g32", "fp16"]
