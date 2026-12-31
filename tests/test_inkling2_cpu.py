"""The MoE layer of Inkling 2 (Inkling2MoE in seventy/model/moe.py, SiTU-GLU experts in GGUF blocks) with its experts
in host memory computed on the CPU (--expert-compute cpu, seventy/ops/cpu_experts.py) against the same layer on the
GPU path: decode steps with and without GPU-resident experts and with the .scale factors of unsloth's UD files,
prefill steps (the same GPU kernels on the same host copy), decode in a CUDA graph, and NVFP4 experts (the CPU reads
the GPU's GEMM tiles with alternating gate and up rows)."""

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.model import moe
from seventy.ops import cpu_experts
from seventy.parallel import Parallel

from test_gguf import random_blocks

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and cpu_experts.cpu_supported()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and a CPU with the expert kernels' features")]

HIDDEN, EXPERTS, TOP_K = 512, 16, 4
PREFIX = "model.llm.layers.0.mlp"


class _Checkpoint:
    """The router of a random Inkling 2 MoE layer and its experts as GGUF tensors (experts(module), as
    Inkling2GGUFCheckpoint)."""

    def __init__(self, kinds: dict[str, str], width: int, scaled: bool, seed: int):
        rng = np.random.default_rng(seed)
        self.router = torch.from_numpy(rng.standard_normal((EXPERTS, HIDDEN)).astype(np.float32)) * 0.1
        self.bias = torch.from_numpy(rng.standard_normal(EXPERTS).astype(np.float32)) * 0.01
        self.blocks = {}
        for i, (which, (k, n)) in enumerate((("gate_up", (HIDDEN, 2 * width)), ("down", (width, HIDDEN)))):
            kind = kinds[which]
            values, _ = gguf.BLOCKS[kind]
            if kind == "NVFP4":
                raw = rng.integers(0, 256, (EXPERTS * n, k // 64, 36), dtype=np.uint8)
                raw[:, :, :4] = rng.integers(0x20, 0x40, raw[:, :, :4].shape, dtype=np.uint8)
                raw = raw.reshape(EXPERTS * n, -1)
            else:
                raw = random_blocks(kind, EXPERTS * n * (k // values), seed + 5 * i)
            self.blocks[which] = gguf.Tensor(name=which, dims=(k, n, EXPERTS), type=kind, data=raw)
            if scaled or kind == "NVFP4":
                factor = rng.uniform(0.5, 2.0, EXPERTS).astype(np.float32)
                self.blocks[f"{which}_scale"] = gguf.Tensor(name=f"{which}.scale", dims=(EXPERTS,), type="F32",
                                                            data=factor.view(np.uint8).reshape(EXPERTS, 4))

    def tensor(self, name: str) -> torch.Tensor:
        return self.router if name.endswith("gate.weight") else self.bias

    def experts(self, module: str) -> dict:
        assert module == f"{PREFIX}.experts"
        return self.blocks


def _pair(kinds, offload, monkeypatch, scaled=False, share=0.0, seed=6):
    """(GPU-path layer, CPU-path layer) of one random layer with experts of kinds (gate_up, down)."""
    width = 1152 if kinds[1] in ("Q5_0", "Q8_0", "IQ4_NL") else 1024
    width = 1024 if kinds[1] == "NVFP4" else width
    cfg = SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=width)
    ckpt = _Checkpoint({"gate_up": kinds[0], "down": kinds[1]}, width, scaled, seed)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", offload)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = moe.Inkling2MoE(cfg, ckpt, PREFIX, torch.float16, "cuda", False, Parallel())
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    monkeypatch.setattr(cpu_experts, "GPU_SHARE", share)
    cpu = moe.Inkling2MoE(cfg, ckpt, PREFIX, torch.float16, "cuda", False, Parallel())
    return gpu, cpu


def _inputs(tokens: int, seed: int, scale: float) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(tokens, HIDDEN, generator=g) * scale).half().cuda()


def _close(got, want, rel=2e-3):
    err = (got.float() - want.float()).abs().max().item()
    assert err <= rel * want.float().abs().max().item(), (err, want.float().abs().max().item())


@pytest.mark.parametrize("kinds,scaled", [(("Q4_K", "Q5_0"), False), (("Q5_0", "Q8_0"), False),
                                          (("IQ2_XXS", "IQ1_S"), True), (("Q6_K", "Q6_K"), False),
                                          (("NVFP4", "NVFP4"), False)])
@pytest.mark.parametrize("offload,share", [(1.0, 0.0), (0.5, 0.0), (0.5, 0.5)])
def test_cpu_decode_matches_the_gpu_path(kinds, scaled, offload, share, monkeypatch):
    gpu, cpu = _pair(kinds, offload, monkeypatch, scaled, share)
    assert cpu.cpu is not None and gpu.cpu is None
    for tokens in (1, 3, 8):
        x = _inputs(tokens, tokens, 0.002)
        _close(cpu(x), gpu(x))


def test_cpu_prefill_is_the_gpu_path(monkeypatch):
    gpu, cpu = _pair(("Q4_K", "Q5_0"), 0.5, monkeypatch)
    x = _inputs(150, 3, 0.002)
    assert torch.equal(cpu(x), gpu(x))
    stage = moe.link_prefill_stage([cpu], [0, 0, 0])
    assert stage is not None and cpu.stage is stage
    assert torch.equal(cpu(x), gpu(x))


def test_cpu_decode_runs_in_a_cuda_graph(monkeypatch):
    _, cpu = _pair(("IQ2_XXS", "IQ1_S"), 0.5, monkeypatch, scaled=True, share=0.25)
    x = _inputs(6, 8, 0.002)
    eager = cpu(x).clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cpu(x)
    torch.cuda.current_stream().wait_stream(s)
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = cpu(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_nvfp4_cpu_prefill_and_graph(monkeypatch):
    gpu, cpu = _pair(("NVFP4", "NVFP4"), 0.5, monkeypatch)
    assert cpu.cpu is not None and cpu.interleaved
    x = _inputs(150, 3, 0.002)
    assert torch.equal(cpu(x), gpu(x))
    x = _inputs(6, 8, 0.002)
    eager = cpu(x).clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cpu(x)
    torch.cuda.current_stream().wait_stream(s)
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = cpu(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@pytest.mark.parametrize("kinds", [("Q4_K", "Q5_0"), ("NVFP4", "NVFP4")])
def test_one_host_copy_gives_the_bits_of_two_copies(kinds, monkeypatch):
    """Inkling 2 experts (GGUF, NVFP4) with a GPU expert cache that keeps one host copy (memory.EXPERT_CACHE_COPY
    "single"), the prefill stage visiting the layer 3 times per pass as the loop core does: rounds of decode steps
    (fills move experts between the store and the slots) give the bits of the same layer with two copies, the prompt
    steps the GPU path's bits."""
    import time

    from seventy import memory
    from seventy.ops import expert_pool

    gc.collect()
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    gpu, both = _pair(kinds, 0.5, monkeypatch)
    monkeypatch.setattr(memory, "EXPERT_CACHE_COPY", "single")
    _, one = _pair(kinds, 0.5, monkeypatch)
    pool = one.cpu_pool
    assert pool is not None and pool.single and both.cpu_pool is not None and not both.cpu_pool.single
    for layer in (both, one):
        assert moe.link_prefill_stage([layer], [0, 0, 0]) is not None
    x = _inputs(150, 3, 0.002)
    want = gpu(x)
    moves = 0
    for step in range(10):
        for t in range(8):
            owners = pool.owner.tolist()
            xd = _inputs(1 + t % 3, 100 * step + t, 0.002 * (1 + t))
            assert torch.equal(one(xd), both(xd)), f"decode step {step}.{t}"
            moves += sum(a != b for a, b in zip(owners, pool.owner.tolist()))
        with moe.prefill_pass(x.shape[0]):
            assert torch.equal(one(x), want), f"prompt step {step}"
    assert moves >= 4, f"only {moves} slot changes"


@pytest.mark.parametrize("form", ["gguf", "nvfp4"])
def test_one_host_copy_prompt_steps_after_experts_leave_full_banks(form, monkeypatch, tmp_path):
    """Inkling 2 experts (GGUF blocks, and the NVFP4 experts of the checkpoint with gate and up rows alternating) with a
    GPU expert cache that keeps one host copy and holds half of the experts (no resident expert): the first prompt step
    fills the prefill stage's bank with every store expert, so that the filler keeps a bank plan without a free bank
    position. Decode steps then move experts out of their slots, and each prompt step after them gives the GPU path's
    bits: after the first move, and then after 1 to 3 decode steps (prompt steps between the two phases of a move,
    and plans whose tables the filler marks stale). Before, an expert that left its slot without a free bank position
    kept the plan's table entry of the end of the prompt step: 0 for an expert that only its slot held (an illegal
    memory access in the next prompt step)."""
    from seventy import memory

    gc.collect()
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
    monkeypatch.setattr(memory, "EXPERT_CACHE_COPY", "single")
    if form == "gguf":
        gpu, one = _pair(("Q4_K", "Q5_0"), 0.5, monkeypatch)
        hidden, scale = HIDDEN, 0.002
    else:
        from test_expert_disk_families_gpu import (INK_EXPERTS, INK_NV_HIDDEN, INK_PREFIX, INK_TOP_K, INK_WIDTH,
                                                   _inkling_safetensors)

        cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0,
                              gate_softcap=4.0, up_softcap=25.0, moe_intermediate_size=INK_WIDTH)
        ckpt = _inkling_safetensors("nvfp4", 61, tmp_path / "ckpt")
        monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
        monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
        gpu = moe.Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False)
        monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
        one = moe.Inkling2MoE(cfg, ckpt, INK_PREFIX, torch.float16, "cuda", False)
        hidden, scale = INK_NV_HIDDEN, 0.1
    pool = one.cpu_pool
    assert pool is not None and pool.single and not one.gpu_resident
    stage = moe.link_prefill_stage([one])
    assert stage is not None
    g = torch.Generator().manual_seed(11)
    x = (torch.randn(150, hidden, generator=g) * scale).half().cuda()
    want = gpu(x)
    with moe.prefill_pass(x.shape[0]):
        assert torch.equal(one(x), want), "first prompt step"
    capacity = stage.pooled[0][3]
    assert int((stage.planned[0][2] >= 0).sum()) == capacity == len(pool.hosted) - pool.slots
    moves = 0
    for step, decode in enumerate([0, 1, 1, 2, 1, 3, 1, 1, 2, 1, 1, 3]):
        for t in range(48 if not decode else decode):
            owners = pool.owner.tolist()
            one((torch.randn(1 + t % 3, hidden, generator=g) * scale).half().cuda())
            moves += sum(a != b for a, b in zip(owners, pool.owner.tolist()))
            if not decode and moves:
                break
        assert moves, f"no slot changes before prompt step {step + 1}"
        with moe.prefill_pass(x.shape[0]):
            got = one(x)
        torch.cuda.synchronize()
        assert torch.equal(got, want), f"prompt step {step + 1}"
