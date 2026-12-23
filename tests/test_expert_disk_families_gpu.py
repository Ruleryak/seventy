"""Expert disk tier (--expert-disk) in the MoE layers of more families on the GPU: a layer whose offloaded GGUF
experts stay in their file gives the bits of the same layer with all offloaded experts in pinned host memory, step
after step, in decode steps and prompt steps, while the staging bank holds poison bytes before each step (a step
that reads an expert that it did not stage gives NaN). Nano (latent_moe.LatentMoE, without a prefill stage as the
Nano model runs it)."""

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
    methods of seventy.gguf_nemochonk.NemoChonkGGUF, gguf_expert_tensor included)."""

    def __init__(self, tensors, kinds: dict[str, str], seed: int, folder):
        super().__init__(tensors, kinds, seed)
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


@pytest.mark.parametrize("kinds", [("Q4_K", "Q6_K"), ("IQ2_XXS", "IQ3_S"), ("IQ4_XS", "Q8_0")])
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


def test_nano_float_experts_of_a_converted_type_stop_the_disk_tier(tmp_path, monkeypatch):
    """BF16 experts load as FP16 values, which are not the bytes in the file: the disk tier refuses them."""
    t, _ = _layer({"w1": "BF16", "w2": "F16"}, 32)
    ckpt = _NanoFileCheckpoint(t, {"w1": "BF16", "w2": "F16"}, 32, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.5)
    with pytest.raises(ValueError, match="load as FP16 values"):
        lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
