"""The KV cache format of a start that does not choose one (--kv-cache-dtype) is the model's: int8g32 (one scale per
32 values) for the Qwen4-Exp models, Qwen4 MoE and Flash-Next (families.qwen.QwenFamily.kv_dtype_default: with one
scale per token and head their attention output moves by about 1.4 % and 1.7 %), int8 for the others. The command
line, EngineConfig, the engine's config of a checkpoint or GGUF folder, the panel's settings, its plan, the Models page
and Guided all take it."""

import copy
import dataclasses
import json

import pytest

from seventy import families
from seventy import __main__ as cli
from seventy.config import LoopSpec, load_config, parse_config
from seventy.engine.engine import EngineConfig
from seventy.panel import guided, models, planner
from seventy.panel.supervisor import Settings
from test_families import qwen_dense, qwen_exp
from test_panel_families import MINICPM5, V100_CUDA, fake_inventory, skeleton, sparse_gguf


def qwen4_moe() -> dict:
    """A small Qwen4 MoE text config (model_type qwen4_moe_text, text only)."""
    raw = copy.deepcopy(qwen_exp())
    raw["text_config"]["model_type"] = "qwen4_moe_text"
    raw["architectures"] = ["Qwen4MoeForCausalLM"]
    return raw


def test_qwen4_exp_models_start_with_int8g32_kv_and_the_others_with_int8():
    q4, flash_next, dense = parse_config(qwen4_moe()), parse_config(qwen_exp()), parse_config(qwen_dense())
    assert families.of(q4).kv_dtype_default(q4) == "int8g32"
    assert families.of(flash_next).kv_dtype_default(flash_next) == "int8g32"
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
    assert planner.with_kv(Settings(model="/m", gpus=[0]), flash_next).kv_cache_dtype == "int8g32"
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


def flash_next_folders(root) -> list:
    """Flash-Next folders as the engine reads them: a checkpoint (config.json), a GGUF build (the base model's
    config.json and a GGUF file of llama.cpp's qwen4exp architecture with half the experts, as ISTA-DASLab's Coder
    build) and the checkpoint with a loop adapter of 3 passes."""
    raw = qwen_exp()
    raw["text_config"].update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
                              shared_expert_intermediate_size=32)
    ckpt, ggml = root / "fn", root / "fn-gguf"
    for folder in (ckpt, ggml):
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(raw))
    sparse_gguf(ggml / "Flash-Next-IQ1_M.gguf", {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 4},
                [("token_embd.weight", (64, 128), "Q8_0")])
    cfg = load_config(ckpt)
    looped = dataclasses.replace(cfg, text=dataclasses.replace(cfg.text, loop=LoopSpec(1, 5, 3, "adapter")))
    return [(ckpt, cfg), (ggml, load_config(ggml)), (ckpt, looped)]


def test_a_flash_next_start_and_the_panel_take_int8g32(tmp_path):
    """Every Flash-Next start that does not choose a format (checkpoint, GGUF build, loop adapter) takes int8g32 in
    the engine (Engine._build: Family.kv_dtype_default of the loaded config), and the panel shows and plans the same
    format: the model check's kv_default (the Start page's default pill), the plan (planner.with_kv) and Guided. int8
    and fp16 stay choices."""
    for folder, cfg in flash_next_folders(tmp_path):
        family = families.of(cfg)
        assert cfg.text.exp is not None and not cfg.text.exp.mtp_full_norm
        assert family.kv_dtype_default(cfg) == "int8g32"
        assert family.kv_formats(cfg) == ("int8", "int8g32", "fp16")
        d = models.classify(json.loads((folder / "config.json").read_text()), "local", str(folder), 1 << 30, True,
                            path=folder).details
        assert d["kv_default"] == "int8g32" and d["kv_dtypes"] == ["int8", "int8g32", "fp16"]
        assert planner.with_kv(Settings(model=str(folder), gpus=[0]), cfg).kv_cache_dtype == "int8g32"
        assert [guided.kv_format(p, d) for p in ("balanced", "fast", "exact")] == ["int8g32", "int8g32", "fp16"]
