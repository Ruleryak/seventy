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
