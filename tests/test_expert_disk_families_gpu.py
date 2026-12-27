"""Expert disk tier (--expert-disk) in the MoE layers of more families on the GPU: a layer whose offloaded GGUF
experts stay in their file gives the bits of the same layer with all offloaded experts in pinned host memory, step
after step, in decode steps and prompt steps, while the staging bank holds poison bytes before each step (a step
that reads an expert that it did not stage gives NaN). Nano (latent_moe.LatentMoE, without a prefill stage as the
Nano model runs it) and Inkling 2 (moe.Inkling2MoE, with and without the prefill stage, also a layer that runs three
times per token as the loop core does)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.model import latent_moe as lm
from seventy.model import moe
from seventy.ops import cpu_experts, kernels_available
from seventy.parallel import Parallel

from test_gguf import write_gguf
from test_latent_moe_gguf import SPEC, GGUFExpertCheckpoint, _inputs, _layer

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

STEPS = [1, 3, 8, 150, 2, 5, 1, 300, 4, 1]
"""Tokens per step: decode steps (up to SMALL_TOKENS) and prompt steps."""


class _NanoFileCheckpoint(GGUFExpertCheckpoint):
    """GGUFExpertCheckpoint with the routed experts in a GGUF file, read back memory-mapped (the expert reading
    methods of seventy.gguf_nemochonk.NemoChonkGGUF, gguf_expert_tensor included). wide: the first MXFP4 block of
    expert 0 gets a scale 28 exponents below the others, so that its row has no NVFP4 form."""

    def __init__(self, tensors, kinds: dict[str, str], seed: int, folder, wide: bool = False):
        super().__init__(tensors, kinds, seed)
        if wide:
            self.blocks["w1"][0][0, 0, 0] = 100
        path = folder / "experts.gguf"
        write_gguf(path, {"general.architecture": "test"},
                   [(f"blk.0.ffn_{proj}_exps.weight", (k, raw.shape[1], raw.shape[0]), kind, raw.tobytes())
                    for proj, (raw, kind, k) in self.blocks.items()])
        self.file = gguf.GGUFFile(path)
        self.mapped = {proj: self.file.tensors[f"blk.0.ffn_{proj}_exps.weight"] for proj in self.blocks}
        self.blocks = {proj: (np.asarray(t.data).reshape(SPEC.experts, t.dims[1], -1), t.type, t.dims[0])
                       for proj, t in self.mapped.items()}

    def gguf_expert_tensor(self, prefix, proj):
        return self.mapped[proj]


def _poison(tier) -> None:
    """Fill the staging bank with 0xFF bytes (NaN scales and values) after the GPU used it."""
    torch.cuda.synchronize()
    for s in tier.staging:
        s.fill_(255)


@pytest.mark.parametrize("kinds", [("Q4_K", "Q6_K"), ("IQ2_XXS", "IQ3_S"), ("IQ4_XS", "Q8_0"), ("F16", "Q4_K")])
@pytest.mark.parametrize("disk", [0.5, 1.0])
def test_a_nano_disk_layer_gives_the_host_layer_bits(kinds, disk, tmp_path, monkeypatch):
    t, _ = _layer({"w1": kinds[0], "w2": kinds[1]}, 31)
    ckpt = _NanoFileCheckpoint(t, {"w1": kinds[0], "w2": kinds[1]}, 31, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "EXPERT_POOL", 3)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    host = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    assert layer.disk_layer is not None and layer.disk_pending is not None and layer._gguf_raw is None
    moe.finish_disk_tiers([layer])
    assert layer.disk_pending is None and layer.cache is not None and layer.stage is None
    tier = layer.disk_tier
    for step, n in enumerate(STEPS):
        r, f = _inputs(n, 200 + step)
        r, f = r.cuda(), f.cuda()
        want = host(r, f)
        _poison(tier)
        got = layer(r, f)
        assert torch.isfinite(want).all() and torch.equal(got, want), (step, n)
    tier.check()
    torch.cuda.synchronize()
    assert tier.jobs() == 0
    stats = tier.stats()
    assert stats["misses"] > 0 and stats["bytes"] > 0


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("disk", [0.5, 1.0])
def test_a_nano_mxfp4_gguf_disk_layer_gives_the_host_layer_bits(wide, disk, tmp_path, monkeypatch):
    """ggml MXFP4 experts of a Nano GGUF build: in their NVFP4 form (GEMM tiles) the disk tier makes the tiles from
    the blocks of each offloaded expert, read once for codes and scales; a layer with a row that has no NVFP4 form
    keeps MXFP4 blocks (wide), which the tier reads as stored. Both give the host layer's bits."""
    kinds = {"w1": "MXFP4", "w2": "MXFP4"}
    t, _ = _layer(kinds, 34)
    ckpt = _NanoFileCheckpoint(t, kinds, 34, tmp_path, wide)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "EXPERT_POOL", 3)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    host = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    assert layer.disk_layer is not None and layer.mxfp4_blocks == wide == host.mxfp4_blocks
    assert layer.mxfp4_src is None and layer._gguf_raw is None
    moe.finish_disk_tiers([layer])
    tier = layer.disk_tier
    for step, n in enumerate(STEPS):
        r, f = _inputs(n, 600 + step)
        r, f = r.cuda(), f.cuda()
        want = host(r, f)
        _poison(tier)
        got = layer(r, f)
        assert torch.isfinite(want).all() and torch.equal(got, want), (step, n)
    tier.check()
    torch.cuda.synchronize()
    stats = tier.stats()
    assert tier.jobs() == 0 and stats["misses"] > 0
    per_expert = sum(raw.nbytes for raw, _, _ in ckpt.blocks.values()) // SPEC.experts
    assert stats["bytes"] < 2 * stats["misses"] * per_expert


def test_nano_float_experts_of_a_converted_type_stop_the_disk_tier(tmp_path, monkeypatch):
    """BF16 experts load as FP16 values, which are not the bytes in the file: the disk tier refuses them."""
    t, _ = _layer({"w1": "BF16", "w2": "F16"}, 32)
    ckpt = _NanoFileCheckpoint(t, {"w1": "BF16", "w2": "F16"}, 32, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.5)
    with pytest.raises(ValueError, match="load as FP16 values"):
        lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)


INK_HIDDEN, INK_WIDTH, INK_EXPERTS, INK_TOP_K = 256, 256, 16, 4
INK_NV_HIDDEN = 512
"""The hidden size of the NVFP4 layers: the SiTU-GLU expert kernel (seventy_moe_mma_situ) takes inputs of at least
8 steps of 64 values."""
INK_PREFIX = "model.llm.layers.0.mlp"


class _InklingFileCheckpoint:
    """The router of an Inkling 2 MoE layer and its routed experts as GGUF tensors read back memory-mapped from a
    GGUF file (as gguf_inkling2.Inkling2GGUFCheckpoint.experts gives them), blocks with small finite scales
    (test_gguf.random_blocks: random bytes would give Q6_K, whose scale is at the end of a block, any FP16 value)."""

    def __init__(self, kinds: dict[str, str], seed: int, folder):
        from test_gguf import random_blocks

        rng = np.random.default_rng(seed)
        self.router = torch.from_numpy(rng.standard_normal((INK_EXPERTS, INK_HIDDEN)).astype(np.float32)) * 0.1
        self.bias = torch.from_numpy(rng.standard_normal(INK_EXPERTS).astype(np.float32)) * 0.01
        shapes = {"gate_up": (INK_HIDDEN, 2 * INK_WIDTH), "down": (INK_WIDTH, INK_HIDDEN)}
        path = folder / "experts.gguf"
        write_gguf(path, {"general.architecture": "test"},
                   [(f"blk.0.ffn_{w}_exps.weight", (k, n, INK_EXPERTS), kinds[w],
                     random_blocks(kinds[w], INK_EXPERTS * n * k // gguf.BLOCKS[kinds[w]][0], seed + i).tobytes())
                    for i, (w, (k, n)) in enumerate(shapes.items())])
        self.file = gguf.GGUFFile(path)
        self.mapped = {w: self.file.tensors[f"blk.0.ffn_{w}_exps.weight"] for w in shapes}

    def tensor(self, name: str) -> torch.Tensor:
        return self.router if name.endswith("gate.weight") else self.bias

    def experts(self, module: str) -> dict:
        assert module == f"{INK_PREFIX}.experts"
        return dict(self.mapped)


@pytest.mark.parametrize("kinds", [("Q4_K", "Q5_0"), ("IQ2_XXS", "Q8_0"), ("IQ3_S", "Q6_K")])
@pytest.mark.parametrize("disk", [0.5, 1.0])
@pytest.mark.parametrize("visits, stage", [(1, False), (1, True), (3, True)])
def test_an_inkling_disk_layer_gives_the_host_layer_bits(kinds, disk, visits, stage, tmp_path, monkeypatch):
    """Each run of the layer (visits per step) reads its own input; the prefill stage cycles through the runs as
    the model links it (moe.link_prefill_stage with the visit order)."""
    from seventy.model.moe import Inkling2MoE

    cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=INK_WIDTH)
    ckpt = _InklingFileCheckpoint({"gate_up": kinds[0], "down": kinds[1]}, 41, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(moe, "EXPERT_POOL", 2)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    host = Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False, visits=visits)
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    layer = Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False, visits=visits)
    assert layer.disk_layer is not None and layer.disk_pending is not None
    if stage:
        order = [0] * visits
        assert moe.link_prefill_stage([host], order) is not None and moe.link_prefill_stage([layer], order) is not None
    else:
        moe.finish_disk_tiers([layer])
    assert layer.disk_pending is None and layer.cache is not None
    tier = layer.disk_tier
    for step, n in enumerate(STEPS):
        for v in range(visits):
            x = (torch.randn(n, INK_HIDDEN, generator=torch.Generator().manual_seed(300 + 7 * step + v)) * 0.1)
            x = x.half().cuda()
            want = host(x)
            _poison(tier)
            got = layer(x)
            assert torch.isfinite(want).all() and torch.equal(got, want), (step, v, n)
    tier.check()
    torch.cuda.synchronize()
    assert tier.jobs() == 0
    stats = tier.stats()
    assert stats["misses"] > 0 and stats["bytes"] > 0


class _InklingNvfp4FileCheckpoint(_InklingFileCheckpoint):
    """_InklingFileCheckpoint with NVFP4 experts in both projections (36-byte blocks with moderate E4M3 scales) and
    their F32 .scale factor per expert, as the Inkling 2 GGUF builds store them, read back memory-mapped."""

    def __init__(self, seed: int, folder):
        from test_inkling2_gguf_experts import _nvfp4

        rng = np.random.default_rng(seed)
        self.router = torch.from_numpy(rng.standard_normal((INK_EXPERTS, INK_NV_HIDDEN)).astype(np.float32)) * 0.1
        self.bias = torch.from_numpy(rng.standard_normal(INK_EXPERTS).astype(np.float32)) * 0.01
        shapes = {"gate_up": (INK_NV_HIDDEN, 2 * INK_WIDTH), "down": (INK_WIDTH, INK_NV_HIDDEN)}
        tensors = []
        for w, (k, n) in shapes.items():
            tensors.append((f"blk.0.ffn_{w}_exps.weight", (k, n, INK_EXPERTS), "NVFP4",
                            _nvfp4(rng, INK_EXPERTS * n, k).tobytes()))
            factor = rng.uniform(0.05, 0.1, INK_EXPERTS).astype(np.float32)
            tensors.append((f"blk.0.ffn_{w}_exps.scale", (INK_EXPERTS,), "F32", factor.tobytes()))
        path = folder / "experts.gguf"
        write_gguf(path, {"general.architecture": "test"}, tensors)
        self.file = gguf.GGUFFile(path)
        self.mapped = {w: self.file.tensors[f"blk.0.ffn_{w}_exps.weight"] for w in shapes}
        self.mapped |= {f"{w}_scale": self.file.tensors[f"blk.0.ffn_{w}_exps.scale"] for w in shapes}


@pytest.mark.parametrize("disk", [0.5, 1.0])
@pytest.mark.parametrize("visits, stage", [(1, False), (3, True)])
@pytest.mark.parametrize("compute", ["gpu", "cpu"])
def test_an_inkling_nvfp4_gguf_disk_layer_gives_the_host_layer_bits(disk, visits, stage, compute, tmp_path,
                                                                    monkeypatch):
    """NVFP4 experts of an Inkling 2 GGUF build load as the NVFP4 stack (GEMM tiles, gate and up rows alternating):
    the disk tier makes its tiles from the blocks of each offloaded expert (read once for codes and scales), with
    the bits of the layer with all offloaded experts in host memory (also the CPU store with --expert-compute cpu),
    the staging bank poisoned before each run."""
    from seventy.model.moe import Inkling2MoE

    if compute == "cpu" and not cpu_experts.cpu_supported():
        pytest.skip("needs a CPU with the CPU expert kernels")
    cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=INK_WIDTH)
    ckpt = _InklingNvfp4FileCheckpoint(43, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", compute)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(moe, "EXPERT_POOL", 2)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    host = Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False, visits=visits)
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    layer = Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False, visits=visits)
    assert layer.disk_layer is not None and layer.interleaved and not layer.gguf
    assert (layer.cpu is not None) == (compute == "cpu") == (host.cpu is not None)
    if stage:
        order = [0] * visits
        assert moe.link_prefill_stage([host], order) is not None and moe.link_prefill_stage([layer], order) is not None
    else:
        moe.finish_disk_tiers([layer])
    tier = layer.disk_tier
    for step, n in enumerate(STEPS):
        for v in range(visits):
            x = (torch.randn(n, INK_NV_HIDDEN, generator=torch.Generator().manual_seed(900 + 7 * step + v)) * 0.1)
            x = x.half().cuda()
            want = host(x)
            _poison(tier)
            got = layer(x)
            assert torch.isfinite(want).all() and torch.equal(got, want), (step, v, n)
    tier.check()
    torch.cuda.synchronize()
    stats = tier.stats()
    assert tier.jobs() == 0 and stats["misses"] > 0
    per_expert = sum(ckpt.mapped[w].data.nbytes for w in ("gate_up", "down")) // INK_EXPERTS
    assert stats["bytes"] < 2 * stats["misses"] * per_expert


@pytest.mark.parametrize("kinds", [("Q4_K", "Q6_K"), ("IQ2_XXS", "IQ3_S"), ("MXFP4", "MXFP4")])
@pytest.mark.parametrize("disk", [0.5, 1.0])
def test_a_nano_cpu_disk_layer_gives_the_bits_of_the_cpu_store_without_a_pool(kinds, disk, tmp_path, monkeypatch):
    """--expert-compute cpu with --expert-disk on Nano: the layer has no GPU expert pool (its filler copies experts
    after their step), so it gives the bits of the CPU store in host memory with SEVENTY_CPU_EXPERT_POOL=off; the CPU
    computes from the staging bank (poisoned before each step)."""
    from seventy import memory

    if not cpu_experts.cpu_supported():
        pytest.skip("needs a CPU with the CPU expert kernels")
    t, _ = _layer({"w1": kinds[0], "w2": kinds[1]}, 33)
    ckpt = _NanoFileCheckpoint(t, {"w1": kinds[0], "w2": kinds[1]}, 33, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "off")
    host = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    assert host.cpu is not None and host.pool is None and layer.pool is None and layer.disk_layer is not None
    moe.finish_disk_tiers([layer])
    tier = layer.disk_tier
    for step, n in enumerate(STEPS):
        r, f = _inputs(n, 400 + step)
        r, f = r.cuda(), f.cuda()
        want = host(r, f)
        _poison(tier)
        got = layer(r, f)
        assert torch.isfinite(want).all() and torch.equal(got, want), (step, n)
    tier.check()
    torch.cuda.synchronize()
    assert tier.jobs() == 0 and tier.stats()["misses"] > 0


@pytest.mark.parametrize("kinds", [("Q4_K", "Q5_0"), ("IQ2_XXS", "Q8_0")])
@pytest.mark.parametrize("disk", [0.5, 1.0])
@pytest.mark.parametrize("visits, stage", [(1, False), (3, True)])
def test_an_inkling_cpu_disk_layer_gives_the_bits_of_the_cpu_store(kinds, disk, visits, stage, tmp_path,
                                                                     monkeypatch):
    """--expert-compute cpu with --expert-disk on Inkling 2: the CPU computes the host picks of decode steps from the
    staging bank (poisoned before each run), with the bits of the CPU store in host memory. A layer of the disk tier
    has no GPU expert cache, so the layer in host memory is the one without it (--expert-cache off)."""
    from seventy import memory
    from seventy.model.moe import Inkling2MoE

    if not cpu_experts.cpu_supported():
        pytest.skip("needs a CPU with the CPU expert kernels")
    cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=INK_WIDTH)
    ckpt = _InklingFileCheckpoint({"gate_up": kinds[0], "down": kinds[1]}, 44, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    monkeypatch.setattr(memory, "EXPERT_CACHE", "off")
    host = Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False, visits=visits)
    monkeypatch.setattr(memory, "EXPERT_CACHE", "auto")
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    layer = Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False, visits=visits)
    assert host.cpu is not None and layer.cpu is not None and layer.disk_layer is not None
    assert host.cpu_pool is None and layer.cpu_pool is None
    if stage:
        order = [0] * visits
        assert moe.link_prefill_stage([host], order) is not None and moe.link_prefill_stage([layer], order) is not None
    else:
        moe.finish_disk_tiers([layer])
    tier = layer.disk_tier
    for step, n in enumerate(STEPS):
        for v in range(visits):
            x = (torch.randn(n, INK_HIDDEN, generator=torch.Generator().manual_seed(500 + 7 * step + v)) * 0.1)
            x = x.half().cuda()
            want = host(x)
            _poison(tier)
            got = layer(x)
            assert torch.isfinite(want).all() and torch.equal(got, want), (step, v, n)
    tier.check()
    torch.cuda.synchronize()
    assert tier.jobs() == 0 and tier.stats()["misses"] > 0


def _mxfp4_file_checkpoint(seed: int, folder):
    """The random Nano layer of tests/test_latent_moe_layer.py (Mistral's MXFP4 experts per tensor: .weight codes and
    .weight_scale UE8M0 bytes) with its tensors in a safetensors file: tensor_span gives their place there."""
    import json

    from safetensors.torch import save_file
    from test_latent_moe_layer import SPEC as MX_SPEC
    from test_latent_moe_layer import DictCheckpoint, random_layer

    class FileCheckpoint(DictCheckpoint):
        def __init__(self, tensors, path):
            super().__init__(tensors)
            save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
            with open(path, "rb") as f:
                size = int.from_bytes(f.read(8), "little")
                self.header = (str(path), 8 + size, json.loads(f.read(size)))

        def shape(self, name):
            return tuple(self.t[name].shape)

        def tensor_span(self, name):
            a, z = self.header[2][name]["data_offsets"]
            return self.header[0], self.header[1] + a, z - a

    return MX_SPEC, FileCheckpoint(random_layer(MX_SPEC, seed), folder / "layer.safetensors")


@pytest.mark.parametrize("disk", [0.5, 1.0])
@pytest.mark.parametrize("compute", ["gpu", "cpu"])
def test_a_nano_mxfp4_disk_layer_gives_the_host_layer_bits(disk, compute, tmp_path, monkeypatch):
    """Mistral's MXFP4 experts of Nano with the disk tier (LatentMoE._disk_mxfp4): the tier reads each offloaded
    expert's codes and UE8M0 scales from the safetensors file into the NVFP4 GEMM tiles of the staging bank (poisoned
    before each step); decode and prompt steps, on the GPU or the CPU store, give the host layer's bits. A layer of
    the disk tier has no GPU expert cache, so the host layer is the one without it (--expert-cache off)."""
    from seventy import memory
    from test_latent_moe_layer import _inputs as mx_inputs

    if compute == "cpu" and not cpu_experts.cpu_supported():
        pytest.skip("needs a CPU with the CPU expert kernels")
    spec, ckpt = _mxfp4_file_checkpoint(4, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", compute)
    monkeypatch.setattr(moe, "EXPERT_POOL", 4)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    monkeypatch.setattr(memory, "EXPERT_CACHE", "off")
    host = lm.LatentMoE(spec, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    monkeypatch.setattr(memory, "EXPERT_CACHE", "auto")
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    layer = lm.LatentMoE(spec, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    assert layer.disk_layer is not None and layer.gate_up.gemm is not None and layer.gate_up.host is None
    assert host.pool is None and layer.pool is None
    assert (layer.cpu is not None) == (host.cpu is not None) == (compute == "cpu")
    moe.finish_disk_tiers([layer])
    tier = layer.disk_tier
    for step, n in enumerate(STEPS):
        r, f = mx_inputs(n, 600 + step)
        r, f = r.cuda(), f.cuda()
        want = host(r, f)
        _poison(tier)
        got = layer(r, f)
        assert torch.isfinite(want).all() and torch.equal(got, want), (step, n)
    tier.check()
    torch.cuda.synchronize()
    assert tier.jobs() == 0 and tier.stats()["misses"] > 0


def _inkling_safetensors(fmt: str, seed: int, folder):
    """An Inkling 2 MoE layer in a safetensors file as the checkpoint stores it (seventy.checkpoint.Checkpoint):
    the router, and the routed experts stacked per projection with the gate and up rows of w13 alternating: NVFP4
    (uint8 codes, E4M3 scales per 16 values, _amax and _outer_scale_denominator) or MXFP8 (E4M3 values, UE8M0
    exponents per 32 values). Small scales keep the FP16 products finite. Hidden size INK_NV_HIDDEN."""
    from safetensors.torch import save_file

    from seventy.checkpoint import Checkpoint

    rng = np.random.default_rng(seed)
    ep = f"{INK_PREFIX}.experts"
    t = {f"{INK_PREFIX}.gate.weight": torch.from_numpy(rng.standard_normal((INK_EXPERTS, INK_NV_HIDDEN)).astype(
             np.float32)) * 0.1,
         f"{INK_PREFIX}.gate.bias": torch.from_numpy(rng.standard_normal(INK_EXPERTS).astype(np.float32)) * 0.01}
    for proj, (n, k) in (("w13", (2 * INK_WIDTH, INK_NV_HIDDEN)), ("w2", (INK_NV_HIDDEN, INK_WIDTH))):
        if fmt == "nvfp4":
            t[f"{ep}.{proj}_weight"] = torch.from_numpy(rng.integers(0, 256, (INK_EXPERTS, n, k // 2), dtype=np.uint8))
            t[f"{ep}.{proj}_weight_scale"] = torch.from_numpy(
                rng.integers(0x28, 0x38, (INK_EXPERTS, n, k // 16), dtype=np.uint8)).view(torch.float8_e4m3fn)
            t[f"{ep}.{proj}_weight_amax"] = torch.from_numpy(rng.uniform(0.5, 1.5, INK_EXPERTS).astype(np.float32))
            t[f"{ep}.{proj}_weight_outer_scale_denominator"] = torch.tensor([24.0])
        else:
            codes = rng.integers(0, 256, (INK_EXPERTS, n, k), dtype=np.uint8)
            codes[(codes & 0x7F) == 0x7F] = 0x30
            t[f"{ep}.{proj}_weight"] = torch.from_numpy(codes).view(torch.float8_e4m3fn)
            t[f"{ep}.{proj}_weight_scale"] = torch.from_numpy(
                rng.integers(127 - 12, 127 - 7, (INK_EXPERTS, n, k // 32), dtype=np.uint8))
    folder.mkdir(exist_ok=True)
    save_file(t, str(folder / "model.safetensors"))
    return Checkpoint(folder)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("disk", [0.5, 1.0])
@pytest.mark.parametrize("visits, stage", [(1, False), (3, True)])
@pytest.mark.parametrize("compute", ["gpu", "cpu"])
def test_an_inkling_checkpoint_disk_layer_gives_the_host_layer_bits(fmt, disk, visits, stage, compute, tmp_path,
                                                                    monkeypatch):
    """The Inkling 2 checkpoint with --expert-disk: an NVFP4 layer (stacked codes and scales read into the GEMM tiles,
    gate and up rows alternating as stored; with --expert-compute cpu the CPU store computes from the staging bank)
    and an MXFP8 layer (codes and exponents read into the FP16 rows of the load, gate rows first; the GPU path also
    with --expert-compute cpu) give the bits of the same layer with all offloaded experts in host memory, with the
    staging bank poisoned before each run."""
    from seventy.model.moe import Inkling2MoE

    if compute == "cpu" and not cpu_experts.cpu_supported():
        pytest.skip("needs a CPU with the CPU expert kernels")
    cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=INK_WIDTH)
    ckpt = _inkling_safetensors(fmt, 61, tmp_path / "ckpt")
    monkeypatch.setattr(cpu_experts, "COMPUTE", compute)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(moe, "EXPERT_POOL", 2)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    host = Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False, visits=visits)
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    layer = Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False, visits=visits)
    assert layer.disk_layer is not None and layer.disk_src is None
    assert (layer.cpu is not None) == (compute == "cpu" and fmt == "nvfp4") == (host.cpu is not None)
    if stage:
        order = [0] * visits
        assert moe.link_prefill_stage([host], order) is not None and moe.link_prefill_stage([layer], order) is not None
    else:
        moe.finish_disk_tiers([layer])
    assert layer.disk_pending is None
    tier = layer.disk_tier
    for step, n in enumerate(STEPS):
        for v in range(visits):
            x = (torch.randn(n, INK_NV_HIDDEN, generator=torch.Generator().manual_seed(700 + 7 * step + v)) * 0.1)
            x = x.half().cuda()
            want = host(x)
            _poison(tier)
            got = layer(x)
            assert torch.isfinite(want).all() and torch.equal(got, want), (step, v, n)
    tier.check()
    torch.cuda.synchronize()
    assert tier.jobs() == 0 and tier.stats()["misses"] > 0
