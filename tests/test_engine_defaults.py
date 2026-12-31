"""EngineConfig's defaults are those of `seventy engine` without options, so that a program or test that builds an
EngineConfig runs the engine as the command line does (the host tier of the prefix cache was off in EngineConfig and
a quarter of the free RAM at the command line)."""

import dataclasses

from seventy import __main__ as cli
from seventy.engine.engine import EngineConfig

FROM_ARGS = {
    "max_num_seqs": lambda a: a.max_num_seqs,
    "gpu_memory_utilization": lambda a: a.gpu_memory_utilization,
    "prefill_budget": lambda a: a.prefill_budget,
    "kv_dtype": lambda a: a.kv_cache_dtype,
    "activation_reserve_gib": lambda a: a.activation_reserve,
    "cuda_graphs": lambda a: not a.no_cuda_graphs,
    "prefix_cache": lambda a: not a.no_prefix_cache,
    "cache_entries": lambda a: a.cache_entries,
    "host_cache_gib": lambda a: a.host_cache_gib,
    "draft_model": lambda a: a.draft_model,
    "mtp_tokens": lambda a: a.mtp_tokens,
    "yarn_factor": lambda a: a.yarn_factor,
    "loop_adapter": lambda a: a.loop_adapter,
    "expert_offload": lambda a: a.expert_offload,
    "expert_profile": lambda a: a.expert_profile,
    "expert_compute": lambda a: a.expert_compute,
    "expert_disk": lambda a: a.expert_disk,
    "gpu_memory_limit": lambda a: int(a.gpu_memory * 2**30) if a.gpu_memory else None,
    "vision": lambda a: not a.no_vision,
    "max_image_pixels": lambda a: a.max_image_pixels,
    "vision_precision": lambda a: a.vision_precision,
    "lora_modules": lambda a: a.lora_modules,
    "lora_memory_gib": lambda a: a.lora_memory,
    "exact_drafts": lambda a: a.exact_drafts,
}
"""EngineConfig fields that cmd_engine takes from one option each, and how."""

FROM_ELSEWHERE = {"model", "device", "max_model_len", "block_size", "tensor_parallel", "loop_passes"}
"""Fields that cmd_engine derives from the model or the GPUs (or that have no option)."""


def test_every_option_default_is_the_engine_config_default(monkeypatch):
    got = []
    monkeypatch.setattr(cli, "cmd_engine", lambda args: got.append(args) or 0)
    assert cli.main(["engine", "--model", "/path/to/model"]) == 0
    args, config = got[0], EngineConfig(model="/path/to/model")
    assert {f.name for f in dataclasses.fields(EngineConfig)} == set(FROM_ARGS) | FROM_ELSEWHERE
    differ = {name: (getattr(config, name), value(args)) for name, value in FROM_ARGS.items()
              if getattr(config, name) != value(args)}
    assert differ == {}


def test_the_image_and_video_limits_of_a_request_default_to_20_and_1(monkeypatch):
    """Without the options, a request takes up to 20 images and 1 video: the engine command, the API server's
    configuration and the panel's settings have the same defaults."""
    from seventy.api.server import ServerConfig
    from seventy.panel.supervisor import Settings

    got = []
    monkeypatch.setattr(cli, "cmd_engine", lambda args: got.append(args) or 0)
    assert cli.main(["engine", "--model", "/path/to/model"]) == 0
    assert (got[0].max_images_per_request, got[0].max_videos_per_request) == (20, 1)
    server = {f.name: f.default for f in dataclasses.fields(ServerConfig)}
    assert (server["max_images_per_request"], server["max_videos_per_request"]) == (20, 1)
    assert (Settings.max_images_per_request, Settings.max_videos_per_request) == (20, 1)


def test_the_default_host_tier_is_a_quarter_of_the_free_host_memory():
    """Without --host-cache-gib, the host tier of the prefix cache takes a quarter of the host memory that is free once
    the engine keeps its tables and page-locked buffers."""
    from seventy import memory

    assert memory.HOST_CACHE_SHARE == 0.25
    assert memory.default_host_cache(8 << 30, 1 << 30) == (7 << 30) // 4
    assert memory.default_host_cache(1 << 30, 2 << 30) == 0
