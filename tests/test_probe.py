import gc
import os
from types import SimpleNamespace

import pytest
import torch

from seventy import memory, probe
from seventy.config import load_config

FLASH_NEXT_TP4 = {"tp": 4, "vision": 237581656, "base": 658495984, "mtp": 570987520, "layer": {"linear_attention":
                 405586696, "linear_attention+ple": 471377363, "full_attention": 418518741}, "experts":
                 {"linear_attention": 355860480, "linear_attention+ple": 355860480, "full_attention": 355860480},
                 "alpha": {"linear_attention": 1966080, "linear_attention+ple": 1966080, "full_attention": 1966080},
                 "experts_per_rank": 128, "count": {"linear_attention": 35, "linear_attention+ple": 1,
                 "full_attention": 12}}
FLASH_NEXT_POOL = 8
"""The expert cache slots of Flash-Next (top 10 of 512 experts) that the engine had when it measured the numbers of
FLASH_NEXT_TP4 (the default is now QwenFamily.expert_pool)."""


def test_probe_weights_match_what_the_engine_measured_for_flash_next():
    """The probe of Flash-Next on 4 GPUs (seventy.probe, rank 0) scaled to the model: the engine measured 19.19 GiB of
    weights without offload and 10.06 GiB with 60 % of the experts in host memory, and the MTP layer 0.53 GiB. Pool:
    the 8 expert slots per layer of those starts (FLASH_NEXT_POOL)."""
    gib = 2**30

    def weights(*args, **kwargs):
        return memory.probe_weights(*args, pool=FLASH_NEXT_POOL, **kwargs)

    full, host0 = weights(FLASH_NEXT_TP4)
    off, host = weights(FLASH_NEXT_TP4, 0.6)
    assert abs(full / gib - 19.19) < 0.03 and host0 == 0
    assert abs(off / gib - 10.06) < 0.05 and 40 * gib < host < 44 * gib
    assert weights(FLASH_NEXT_TP4, mtp=True)[0] - full == FLASH_NEXT_TP4["mtp"]
    small = {**FLASH_NEXT_TP4, "mtp_q2_0": FLASH_NEXT_TP4["mtp"] // 4}
    kinds = [k for k, c in FLASH_NEXT_TP4["count"].items() for _ in range(c)]
    ones = {**FLASH_NEXT_TP4, "kinds": kinds, "other_scale": [1.0] * len(kinds), "expert_scale": [1.0] * len(kinds)}
    assert weights(ones, 0.6) == (off, host)
    half = {**ones, "expert_scale": [0.5] * len(kinds)}
    stacks = sum(c * FLASH_NEXT_TP4["experts"][k] for k, c in FLASH_NEXT_TP4["count"].items())
    assert abs(full - weights(half)[0] - stacks // 2) <= len(kinds)
    assert weights(small, mtp=True, mtp_experts="q2_0")[0] - full == FLASH_NEXT_TP4["mtp"] // 4
    assert weights(FLASH_NEXT_TP4, mtp=True, mtp_experts="q2_0")[0] - full == FLASH_NEXT_TP4["mtp"]
    assert full - weights(FLASH_NEXT_TP4, vision=False)[0] == FLASH_NEXT_TP4["vision"]


def test_the_expert_slots_are_always_the_models():
    """memory.expert_pool, memory.extra_pool_slots and memory.probe_weights have no default of 8 expert slots per
    layer: the families give 16 to Mistral 5 Nano, Inkling 2 Mini, MiniCPM5 and the Qwen mixture-of-experts models
    (Family.model_expert_pool), and a caller that took the default counted 8 slots per MoE layer fewer than the
    engine keeps with --expert-offload."""
    with pytest.raises(TypeError):
        memory.expert_pool()
    with pytest.raises(TypeError):
        memory.extra_pool_slots(128, 0.5, 3)
    with pytest.raises(TypeError):
        memory.probe_weights(FLASH_NEXT_TP4, 0.6)


def test_probe_banks_hold_the_largest_layer_of_each_host_array():
    """moe.PrefillStage sizes each bank array by the largest layer's array: with layers of NVFP4 experts (values and
    scales) and layers of Q8_0 experts (larger blocks, a 16-byte placeholder), as in unsloth's Inkling 2 UD-Q4_K_XL,
    a bank holds the Q8_0 blocks and the NVFP4 scales. With the probe's bank_arrays, probe_weights counts that sum
    (per rank: the host experts' share of each array), not the largest layer's total."""
    nvfp4 = {"down": 9 << 20, "down.scales": 1 << 20}
    q8 = {"down": 17 << 20, "down.placeholder": 16 * 8}
    layers = {"x": 0, "y": 0}
    probe_dict = {"tp": 2, "vision": 0, "base": 0, "mtp": 0, "layer": {"x": 10 << 19, "y": (17 << 19) + 64},
                  "experts": {"x": 10 << 19, "y": (17 << 19) + 64}, "experts_per_rank": 4, "count": layers,
                  "kinds": ["x", "y"], "expert_scale": [1.0, 1.0], "other_scale": [1.0, 1.0]}
    per_layer, _ = memory.probe_weights(probe_dict, 0.5, banks=True, pool=0)
    plain, _ = memory.probe_weights(probe_dict, 0.5, banks=False, pool=0)
    assert per_layer - plain == 2 * (((17 << 19) + 64) * 2 // 4)
    arrays, _ = memory.probe_weights({**probe_dict, "bank_arrays": {"0": nvfp4, "1": q8}}, 0.5, pool=0)
    assert arrays - plain == 2 * int(((17 << 20) + (1 << 20) + 16 * 8) * 2 / 8)


def test_gpu_path_layers_beside_cpu_layers_keep_their_slots_on_the_gpu():
    """--expert-compute cpu at share 1: a layer that stays on the GPU path keeps expert_pool slots
    (memory.gpu_path_slots) in GPU memory of its own, and host memory keeps each of its experts once; the CPU layers
    keep no slots. probe_weights (the plan with a probe) and offload_terms (the engine's memory check and the plan
    without one) count the same slot bytes; offload_terms also counts the pointer tables of each layer
    (memory.OFFLOAD_TABLE_BYTES)."""
    probe_dict = {"tp": 1, "vision": 0, "base": 0, "mtp": 0, "layer": {"x": 64 << 20}, "experts": {"x": 64 << 20},
                  "experts_per_rank": 64, "count": {"x": 2}, "kinds": ["x", "x"]}
    per = 1 << 20
    gpu, host = memory.probe_weights(probe_dict, 1.0, banks=False, pool=16, cpu_layers=frozenset({0}))
    assert (gpu, host) == (16 * per, 128 * per)
    gpu_only, host_only = memory.probe_weights(probe_dict, 1.0, banks=False, pool=16)
    assert (gpu_only, host_only) == (0, 128 * per)
    cfg = SimpleNamespace(text=SimpleNamespace(num_experts=64, is_moe=True, num_layers=2))
    total, routed, tables = 128 * per, 128 * per, 2 * memory.OFFLOAD_TABLE_BYTES
    keep, held = memory.offload_terms(cfg, 1, 1.0, total, routed, 0, 0, 0, 16, on_cpu=64 * per)
    assert (keep, held) == (16 * per + tables, 128 * per)
    assert memory.offload_terms(cfg, 1, 1.0, total, routed, 0, 0, 0, 16) == (tables, 128 * per)
    assert memory.extra_pool_slots(64, 1.0, 3, 16) == 0 and memory.extra_pool_slots(64, 1.0, 3, 16, True) == 32


class _Device:
    """CPU tensors that count as allocated bytes while they are alive (the caching allocator of the probe's GPU), the
    workspace that a kernel module keeps for the device (made by the first layer that asks for it, kept after the
    model is deleted), and a model of Flash-Next's layer pattern built from them (probe.build_rank0)."""

    def __init__(self, kinds: list[str], sizes: dict[str, int], base: int, workspace: int):
        self.kinds, self.sizes, self.base, self.workspace = kinds, sizes, base, workspace
        self.live = 0
        self.kept: dict = {}

    def tensor(self, nbytes: int) -> torch.Tensor:
        """A new tensor of nbytes bytes, counted until it is freed."""
        import weakref

        t = torch.empty(nbytes, dtype=torch.uint8)
        self.live += nbytes
        weakref.finalize(t, self._free, nbytes)
        return t

    def _free(self, nbytes: int) -> None:
        self.live -= nbytes

    def work(self) -> torch.Tensor:
        """The device's workspace, as kernels.hc_split_work gives it to each hyper-connection."""
        if "work" not in self.kept:
            self.kept["work"] = self.tensor(self.workspace)
        return self.kept["work"]

    def build_rank0(self, model_path, tp, layers=None, vision=True, offload=0.0, device="cpu"):
        """(model, bytes it allocated) as probe.build_rank0 gives them."""
        start = self.live
        count = len(self.kinds) if layers is None else layers
        model = SimpleNamespace(embed=self.tensor(self.base), vision=None, layers=[
            SimpleNamespace(weights=self.tensor(self.sizes[k]), attn_hc=SimpleNamespace(work=(self.work(),)),
                            mlp_hc=SimpleNamespace(work=(self.work(),))) for k in self.kinds[:count]])
        model.mixer = SimpleNamespace(work=(self.work(),))
        return model, self.live - start


@pytest.mark.parametrize("kept_before", [False, True])
def test_a_workspace_that_the_layers_share_counts_once(monkeypatch, tmp_path, kept_before):
    """Flash-Next FP4 on 4 GPUs (rank 0, without offload): each hyper-connection refers to the device's workspace of
    kernels.hc_split_work (3,604,752 bytes for 324 rows of 10240 values), which the first build of the probe
    allocates and keeps. The probe counted it in the bytes of the first layer (scaled to 35 layers) and in the bytes
    of the k layers that scale the walked bytes: the estimate was 20,741,108,254 bytes for a shard of 20,583,095,808
    (+0.77 %). Here the layers of the model (48: 35 linear, 1 linear with the n-gram embedding, 12 full attention) at
    1/1024 of their measured bytes: the estimate is the bytes of the whole shard with the workspace once, when the
    probe makes the workspace and when it was there before (the shard then does not allocate it)."""
    from seventy import config

    kinds = ["full_attention" if i % 4 == 3 else "linear_attention+ple" if i == 1 else "linear_attention"
             for i in range(48)]
    sizes = {k: v // 1024 for k, v in FLASH_NEXT_TP4["layer"].items()}
    dev = _Device(kinds, sizes, FLASH_NEXT_TP4["base"] // 1024, 3604752 // 1024)
    cfg = SimpleNamespace(text=SimpleNamespace(layer_types=kinds, is_moe=False))
    monkeypatch.setattr(config, "load_config", lambda path: cfg)
    monkeypatch.setattr(probe, "layer_kind", lambda cfg, i: kinds[i])
    monkeypatch.setattr(probe, "build_rank0", dev.build_rank0)
    monkeypatch.setattr(probe, "_allocated", lambda device: dev.live)
    if kept_before:
        dev.work()
    measured = probe.probe(str(tmp_path), 4, device="cpu")
    est, host = memory.probe_weights(measured, pool=16)
    if not kept_before:
        dev.kept.clear()
    gc.collect()
    model, used = dev.build_rank0(str(tmp_path), 4)
    assert measured["layers_built"] == 4 and host == 0
    assert est == used == sum(sizes[k] for k in kinds) + dev.base + (0 if kept_before else dev.workspace)


def test_the_probe_builds_with_the_engines_allocator_settings(monkeypatch):
    """seventy engine starts PyTorch's CUDA allocator with expandable segments (memory.ENGINE_ALLOC_CONF, when
    PYTORCH_CUDA_ALLOC_CONF is not set). The probe and probe.build_rank0 built with PyTorch's default settings, which
    kept the rest of blocks that the allocator did not split: Flash-Next FP4 on 4 GPUs (rank 0) took 61.6 MB more
    than its tensors and the engine's start, and the probe's layers 1.9 MB more each, so with half of the experts in
    host memory the estimate was 69.7 MB (0.56 %) above the shard. engine_allocator applies the engine's settings
    for a build and gives back those of the environment after it; python -m seventy.probe (the panel's probe) starts
    with the engine's settings."""
    calls = []
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", calls.append)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    with probe.engine_allocator():
        assert calls == [memory.ENGINE_ALLOC_CONF] == ["expandable_segments:True"]
    assert calls[1:] == ["expandable_segments:False"]
    calls.clear()
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False,max_split_size_mb:512")
    with probe.engine_allocator():
        pass
    assert calls == ["expandable_segments:False,max_split_size_mb:512"] * 2
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")
    from seventy import hub

    seen = []
    monkeypatch.setattr(hub, "resolve", lambda model, **kwargs: model)
    monkeypatch.setattr(probe, "probe", lambda *args: seen.append(os.environ.get("PYTORCH_CUDA_ALLOC_CONF")) or {})
    assert probe.main(["/path/to/model", "4"]) == 0 and seen == [memory.ENGINE_ALLOC_CONF]


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_probe_scales_to_the_whole_shard(flash_next_path):
    """The probe (the first layers up to one of each kind) scaled by memory.probe_weights gives what the whole shard
    of rank 0 of 4 takes on the GPU to 0.5 %, without experts in host memory and with half of them there (slots and
    banks)."""
    moe_model_path = flash_next_path
    cfg = load_config(moe_model_path)
    measured = probe.probe(str(moe_model_path), 4)
    gc.collect()
    torch.cuda.empty_cache()
    for offload in (0.0, 0.5):
        model, used = probe.build_rank0(str(moe_model_path), 4, None, True, offload)
        est, _ = memory.probe_weights(measured, offload, pool=memory.expert_pool(cfg))
        assert abs(est - used) < 0.005 * used, (offload, est, used)
        del model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_probe_of_inkling_moves_every_expert_layer():
    """Inkling 2 Mini on 2 GPUs (rank 0): the probe counts the experts of every MoE layer as experts that can leave
    the GPU: the NVFP4 experts and the FP16 stacks of the MXFP8 layers 20 to 23 (ExpertStack.to_bank; on each rank 64
    experts of 3 x 1152 x 2304 FP16 values), so its scaled estimate gives what the whole shard takes to 0.5 %, without
    offload and with half of the experts in host memory (with the extra expert slots of the loop core,
    Family.expert_visits)."""
    from test_inkling2_offload import checkpoint_path

    from seventy.families import of

    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the Inkling 2 Mini checkpoint")
    measured = probe.probe(str(path), 2)
    gc.collect()
    torch.cuda.empty_cache()
    fp16_stack = 64 * 3 * 1152 * 2304 * 2
    assert {k: v for k, v in measured["experts"].items() if "mxfp8" in k} == {
        "local_attention+mxfp8": fp16_stack, "global_attention+mxfp8": fp16_stack}
    for offload in (0.0, 0.5):
        model, used = probe.build_rank0(str(path), 2, None, True, offload)
        cfg = load_config(path)
        est, _ = memory.probe_weights(measured, offload, visits=of(cfg).expert_visits(cfg),
                                      pool=memory.expert_pool(cfg))
        assert abs(est - used) < 0.005 * used, (offload, est, used)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def test_the_probe_runs_collectives_of_rank_0_alone():
    """Without a process group, the probe's collectives give buffers of the real size: all_gather tp copies of the
    tensor (the Inkling 2 DSpark drafter gathers its vocabulary parts when it loads; the probe of Inkling-2-Mini for
    2 and 4 GPUs failed with "Default process group has not been initialized" in 2.0.1), all_reduce the tensor."""
    import torch

    from seventy.parallel import Parallel
    from seventy.probe import alone

    x = torch.arange(6.0).reshape(3, 2)
    kept = Parallel.all_gather
    with alone():
        pieces = Parallel(0, 4).all_gather(x)
        assert len(pieces) == 4 and all(torch.equal(p, x) for p in pieces)
        assert Parallel(0, 2).all_reduce(x) is x
    assert Parallel.all_gather is kept


def test_the_expert_slots_have_no_default_other_than_the_engines():
    """The plan takes the model's expert cache slots (memory.expert_pool(cfg): SEVENTY_EXPERT_POOL or the family's
    count, the number that the engine's workers set) as an argument. A default of 8 gave other numbers than the
    engine for the families with 16 slots (Inkling 2, MiniCPM5, Mistral 5 Nano, the 256-expert Qwen models)."""
    with pytest.raises(TypeError):
        memory.expert_pool()
    with pytest.raises(TypeError):
        memory.extra_pool_slots(128, 0.5, 3)
    with pytest.raises(TypeError):
        memory.probe_weights(FLASH_NEXT_TP4, 0.6)
    assert memory.extra_pool_slots(128, 0.5, 3, 16) == 32 and memory.extra_pool_slots(128, 0.5, 3, 8) == 16


def test_a_gpu_expert_pool_of_nvfp4_experts_keeps_a_second_copy_of_their_row_factors():
    """--expert-compute cpu with the GPU expert cache: the pool of a layer of NVFP4 experts keeps the FP32 row factors
    of all the layer's experts a second time (expert_pool.Gated), beside the stack's own factors. probe_weights (the
    probe's alpha of the layer) and offload_terms (pool_factors: memory.pool_factor_bytes) add them only for a layer
    with pool slots: not at share 1 (no GPU share, no slots), not with SEVENTY_CPU_EXPERT_POOL=off, not for a layer
    without a pool, and not for a probe without alpha (GGUF experts)."""
    alpha = 3 << 20
    probe_dict = {"tp": 1, "vision": 0, "base": 0, "mtp": 0, "layer": {"x": 64 << 20}, "experts": {"x": 64 << 20},
                  "alpha": {"x": alpha}, "experts_per_rank": 64, "count": {"x": 2}, "kinds": ["x", "x"]}
    cpu = frozenset({0, 1})

    def gpu(offload, pool_layers, probe=probe_dict):
        return memory.probe_weights(probe, offload, banks=False, pool=16, cpu_layers=cpu, pool_layers=pool_layers)[0]

    assert gpu(0.5, cpu) - gpu(0.5, frozenset()) == 2 * alpha
    assert gpu(0.5, frozenset({1})) - gpu(0.5, frozenset()) == alpha
    assert gpu(1.0, cpu) == gpu(1.0, frozenset())
    no_alpha = {k: v for k, v in probe_dict.items() if k != "alpha"}
    assert gpu(0.5, cpu, no_alpha) == gpu(0.5, frozenset(), no_alpha)
    cfg = SimpleNamespace(text=SimpleNamespace(num_experts=64, is_moe=True, num_layers=2))
    per = 1 << 20
    total = routed = 128 * per

    def terms(offload, on_pool, factors=2 * alpha):
        return memory.offload_terms(cfg, 1, offload, total, routed, 0, 0, 0, 16, routed, on_pool, factors)[0]

    assert terms(0.5, routed) - terms(0.5, 0) == 2 * alpha
    assert terms(1.0, routed) == terms(1.0, 0)
    assert terms(0.5, routed, 0) == terms(0.5, 0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(memory, "CPU_EXPERT_POOL", "off")
        assert gpu(0.5, cpu) == gpu(0.5, frozenset()) and terms(0.5, routed) == terms(0.5, 0)
