"""The GPU expert cache of the CPU experts (--expert-compute cpu) and its switch --expert-cache auto|on|off: the
default of each family and expert form (memory.expert_cache_on), the layers that the memory model gives a cache
(memory.cpu_expert_layers), the engine option, the slots of a layer (moe.MoE._cpu_pool_slots), the panel's setting
and its start command, and the plan's host memory with and without the cache."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from seventy import families, memory

AUTO = {"nemochonk": (True, True), "inkling2": (True, False), "qwen": (False, False), "minicpm5": (False, False)}
"""(GGUF builds, NVFP4 and MXFP4 checkpoints): where --expert-cache auto turns the cache on. On where every prompt
size measured as fast as without the cache (or within the run-to-run spread) and decode faster."""


@pytest.mark.parametrize("family", sorted(AUTO))
def test_auto_takes_the_measured_default_of_each_family_and_form(family):
    """auto: the family's default for each form (Family.cpu_expert_pool_default for GGUF builds,
    Family.cpu_expert_pool_nvfp4_default for NVFP4 and MXFP4 checkpoints); on and off decide for every form."""
    f = families.named(family)
    gguf, nvfp4 = AUTO[family]
    assert memory.expert_cache_on(f, nvfp4=False, setting="auto") is gguf
    assert memory.expert_cache_on(f, nvfp4=True, setting="auto") is nvfp4
    for form in (False, True):
        assert memory.expert_cache_on(f, nvfp4=form, setting="on") is True
        assert memory.expert_cache_on(f, nvfp4=form, setting="off") is False


def test_a_family_without_the_cache_has_none_with_on():
    """A family whose CPU layers have no GPU expert cache (Family.cpu_expert_pool, cpu_expert_pool_nvfp4 False) gets
    none, also with on and with defaults that are on."""
    f = SimpleNamespace(cpu_expert_pool=False, cpu_expert_pool_nvfp4=False, cpu_expert_pool_default=True,
                        cpu_expert_pool_nvfp4_default=True)
    for setting in memory.EXPERT_CACHES:
        assert not memory.expert_cache_on(f, nvfp4=False, setting=setting)
        assert not memory.expert_cache_on(f, nvfp4=True, setting=setting)


def test_the_setting_comes_from_the_engine_option(monkeypatch):
    """memory.EXPERT_CACHE (SEVENTY_EXPERT_CACHE) is the setting when none is given; set_expert_cache sets it for this
    process and for the worker processes that it starts; another value is refused."""
    monkeypatch.setattr(memory, "EXPERT_CACHE", "auto")
    monkeypatch.setenv("SEVENTY_EXPERT_CACHE", "auto")
    f = families.named("qwen")
    assert not memory.expert_cache_on(f, nvfp4=False)
    memory.set_expert_cache("on")
    assert memory.EXPERT_CACHE == "on" and os.environ["SEVENTY_EXPERT_CACHE"] == "on"
    assert memory.expert_cache_on(f, nvfp4=False)
    with pytest.raises(ValueError):
        memory.set_expert_cache("always")


def gguf_folder(path: Path, arch: str) -> Path:
    """A sparse GGUF folder with two MoE blocks of Q4_K experts (gate, up and down) of architecture arch."""
    from test_panel_families import sparse_gguf

    path.mkdir()
    tensors = [(f"blk.{b}.ffn_{w}_exps.weight", (256, 64, 4), "Q4_K") for b in range(2) for w in ("gate", "up", "down")]
    sparse_gguf(path / "model-Q4_K.gguf", {"general.architecture": arch, f"{arch}.block_count": 2}, tensors)
    return path


@pytest.mark.parametrize("family,arch", [("qwen", "qwen35moe"), ("minicpm5", "minicpm5_moe"),
                                         ("inkling2", "inkling2_loop"), ("nemochonk", "nemochonk")])
def test_the_setting_decides_the_cache_layers_of_a_gguf_build(tmp_path, family, arch, monkeypatch):
    """cpu_expert_layers: the CPU layers of a GGUF build have a GPU expert cache (pool) with on, none with off, and
    with auto as the family's default; without a setting it takes memory.EXPERT_CACHE. SEVENTY_CPU_EXPERT_POOL=off
    (the start without the cache's copies) leaves none."""
    monkeypatch.setattr(memory, "EXPERT_CACHE", "auto")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
    folder = gguf_folder(tmp_path / "m", arch)
    cfg = SimpleNamespace(text=SimpleNamespace(family=family))
    every = frozenset({0, 1})
    assert memory.cpu_expert_layers(folder, cfg, cache="on").pool == every
    assert memory.cpu_expert_layers(folder, cfg, cache="off").pool == frozenset()
    auto = every if AUTO[family][0] else frozenset()
    assert memory.cpu_expert_layers(folder, cfg, cache="auto").pool == auto
    assert memory.cpu_expert_layers(folder, cfg).pool == auto
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    assert memory.cpu_expert_layers(folder, cfg).pool == every
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "off")
    assert memory.cpu_expert_layers(folder, cfg, cache="on").pool == frozenset()


@pytest.mark.parametrize("family", sorted(AUTO))
def test_a_layer_takes_cache_slots_by_the_setting(family, monkeypatch):
    """moe.MoE._cpu_pool_slots: a CPU layer gets the slots of its GPU share (memory.cpu_expert_pool) when the cache
    is on for its family and form (memory.expert_cache_on), else 0; the MTP layer gets none."""
    from seventy.model import moe

    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
    f = families.named(family)
    layer = SimpleNamespace(prefix="model.layers.3.mlp")
    for setting in ("auto", "on", "off"):
        monkeypatch.setattr(memory, "EXPERT_CACHE", setting)
        for nvfp4, kinds in ((False, ("Q4_K", "Q4_K", "Q6_K")), (True, ("NVFP4G",))):
            want = 24 if memory.expert_cache_on(f, nvfp4=nvfp4, setting=setting) else 0
            assert moe.MoE._cpu_pool_slots(layer, 64, 40, kinds, f, nvfp4=nvfp4) == want, (setting, nvfp4)
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    mtp = SimpleNamespace(prefix="mtp.layers.0.mlp")
    assert moe.MoE._cpu_pool_slots(mtp, 64, 40, ("Q4_K",), f) == 0


def test_the_engine_option_sets_the_cache_before_the_checks(monkeypatch, capsys):
    """seventy engine --expert-cache: auto by default; on and off reach memory.EXPERT_CACHE and the worker processes'
    environment before the start's checks; other values are refused by the parser."""
    from seventy.__main__ import build_parser, main

    for name in ("PYTORCH_CUDA_ALLOC_CONF", "NCCL_GRAPH_REGISTER", "CUDA_DEVICE_ORDER", "SEVENTY_NGRAM_TABLE",
                 "SEVENTY_EXPERT_CACHE"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setattr(memory, "EXPERT_CACHE", "auto")
    assert build_parser().parse_args(["engine", "--model", "m"]).expert_cache == "auto"
    for value in ("on", "off", "auto"):
        assert main(["engine", "--model", "m", "--expert-cache", value, "--gpu-memory-utilization", "1.5"]) == 1
        assert memory.EXPERT_CACHE == value and os.environ["SEVENTY_EXPERT_CACHE"] == value
    with pytest.raises(SystemExit):
        build_parser().parse_args(["engine", "--model", "m", "--expert-cache", "always"])
    capsys.readouterr()


def test_the_panel_passes_the_setting_only_with_cpu_experts():
    """Settings.expert_cache: auto by default (no option); on or off go to the start command as --expert-cache, with
    experts in host memory that the CPU computes only."""
    from seventy.panel.supervisor import Settings

    assert Settings(model="/m", gpus=[0]).expert_cache == "auto"
    base = {"model": "/m", "gpus": [0], "expert_offload": 0.5, "expert_compute": "cpu"}
    assert "--expert-cache" not in Settings(**base).command()
    for value in ("on", "off"):
        cmd = Settings(**base, expert_cache=value).command()
        assert cmd[cmd.index("--expert-cache") + 1] == value
        for other in ({"expert_offload": 0.5}, {"expert_compute": "cpu"}):
            assert "--expert-cache" not in Settings(model="/m", gpus=[0], expert_cache=value, **other).command()


def test_the_cache_copy_option_reaches_the_engine_before_the_checks(monkeypatch, capsys):
    """seventy engine --expert-cache-copy: both by default; both and single reach memory.EXPERT_CACHE_COPY and the
    worker processes' environment before the start's checks; other values are refused by the parser."""
    from seventy.__main__ import build_parser, main

    for name in ("PYTORCH_CUDA_ALLOC_CONF", "NCCL_GRAPH_REGISTER", "CUDA_DEVICE_ORDER", "SEVENTY_NGRAM_TABLE",
                 "SEVENTY_EXPERT_CACHE", "SEVENTY_EXPERT_CACHE_COPY"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setattr(memory, "EXPERT_CACHE", "auto")
    monkeypatch.setattr(memory, "EXPERT_CACHE_COPY", "both")
    assert build_parser().parse_args(["engine", "--model", "m"]).expert_cache_copy == "both"
    for value in ("single", "both"):
        assert main(["engine", "--model", "m", "--expert-cache-copy", value, "--gpu-memory-utilization", "1.5"]) == 1
        assert memory.EXPERT_CACHE_COPY == value and os.environ["SEVENTY_EXPERT_CACHE_COPY"] == value
    with pytest.raises(SystemExit):
        build_parser().parse_args(["engine", "--model", "m", "--expert-cache-copy", "none"])
    with pytest.raises(ValueError):
        memory.set_expert_cache_copy("none")
    capsys.readouterr()


def test_the_panel_passes_the_cache_copy_only_with_the_cache():
    """Settings.expert_cache_copy: both by default (no option); single goes to the start command as
    --expert-cache-copy with experts in host memory that the CPU computes and the cache not off."""
    from seventy.panel.supervisor import Settings

    assert Settings(model="/m", gpus=[0]).expert_cache_copy == "both"
    base = {"model": "/m", "gpus": [0], "expert_offload": 0.5, "expert_compute": "cpu"}
    assert "--expert-cache-copy" not in Settings(**base).command()
    for cache in ("auto", "on"):
        cmd = Settings(**base, expert_cache=cache, expert_cache_copy="single").command()
        assert cmd[cmd.index("--expert-cache-copy") + 1] == "single"
    assert "--expert-cache-copy" not in Settings(**base, expert_cache="off", expert_cache_copy="single").command()
    for other in ({"expert_offload": 0.5}, {"expert_compute": "cpu"}):
        assert "--expert-cache-copy" not in Settings(model="/m", gpus=[0], expert_cache_copy="single",
                                                     **other).command()
