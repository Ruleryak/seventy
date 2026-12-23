"""The latent MoE layer of Mistral 5 Nano with its experts in host memory computed on the CPU (--expert-compute cpu,
seventy/ops/cpu_experts.py) against the same layer on the GPU path (the GPU reads the host experts over PCIe): decode
steps with and without GPU-resident experts and with a share of the host experts read by the GPU, decode rows that
do not depend on the step, prefill steps (the same GPU kernels on the same host copy), MXFP4 layers on the GGUF
kernels, and decode in a CUDA graph."""

import pytest
import torch

from seventy import fallbacks
from seventy.model import latent_moe as lm
from seventy.ops import cpu_experts
from seventy.parallel import Parallel

from test_latent_moe_gguf import SPEC, _close, _inputs, _layer, _reference

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and cpu_experts.cpu_supported()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and an AVX-512 CPU")]


def _pair(kinds, offload, monkeypatch, share=0.0, seed=21):
    """(reference tensors, checkpoint, GPU-path layer, CPU-path layer) of one random layer."""
    t, ckpt = _layer({"w1": kinds[0], "w2": kinds[1]}, seed)
    monkeypatch.setattr(lm, "MXFP4_GGUF", True)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=offload)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    monkeypatch.setattr(cpu_experts, "GPU_SHARE", share)
    cpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=offload)
    assert cpu.cpu is not None and gpu.cpu is None
    return t, ckpt, gpu, cpu


@pytest.mark.parametrize("kinds", [("IQ2_XXS", "IQ1_S"), ("MXFP4", "IQ3_S"), ("MXFP4", "MXFP4"), ("IQ3_XXS", "Q3_K")])
@pytest.mark.parametrize("offload,share", [(1.0, 0.0), (0.5, 0.0), (1.0, 0.25), (0.5, 0.5)])
def test_cpu_decode_matches_the_gpu_path(kinds, offload, share, monkeypatch):
    t, ckpt, gpu, cpu = _pair(kinds, offload, monkeypatch, share)
    for tokens in (1, 4, 9):
        r, f = (x.cuda() for x in _inputs(tokens, tokens))
        want, got = gpu(r, f), cpu(r, f)
        _close(got, _reference(t, ckpt, r.cpu(), f.cpu()))
        _close(got, want.float().cpu(), rel=2e-3)


@pytest.mark.parametrize("offload", [1.0, 0.5])
def test_cpu_decode_rows_do_not_depend_on_the_step(offload, monkeypatch):
    """Each row of a decode step with CPU experts gives the same bits alone and in a step of more rows (a plain step
    against a speculative verify step of the same tokens): the engine's choice of step does not change the tokens."""
    _, _, _, cpu = _pair(("IQ2_XXS", "IQ1_S"), offload, monkeypatch)
    r, f = (x.cuda() for x in _inputs(8, 8))
    full = cpu(r, f).clone()
    for i in range(8):
        assert torch.equal(cpu(r[i : i + 1], f[i : i + 1]), full[i : i + 1]), f"row {i}"
    for rows in (2, 4):
        assert torch.equal(cpu(r[-rows:], f[-rows:]), full[-rows:]), f"{rows} rows"


def test_cpu_prefill_is_the_gpu_path(monkeypatch):
    _, _, gpu, cpu = _pair(("IQ2_XS", "IQ2_S"), 0.5, monkeypatch)
    r, f = (x.cuda() for x in _inputs(150, 3))
    assert torch.equal(cpu(r, f), gpu(r, f))


def test_cpu_decode_runs_in_a_cuda_graph(monkeypatch):
    _, _, _, cpu = _pair(("IQ2_XXS", "IQ2_XS"), 0.5, monkeypatch, share=0.25)
    r, f = (x.cuda() for x in _inputs(6, 8))
    eager = cpu(r, f).clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cpu(r, f)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = cpu(r, f)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_cpu_decode_counts_every_pick(monkeypatch):
    from seventy.model import moe

    monkeypatch.setattr(moe, "EXPERT_COUNT", True)
    _, _, _, cpu = _pair(("IQ2_XXS", "IQ1_S"), 0.5, monkeypatch)
    r, f = (x.cuda() for x in _inputs(5, 4))
    cpu(r, f)
    torch.cuda.synchronize()
    assert int(cpu.cache.uses.sum()) == 5 * SPEC.top_k


@pytest.mark.parametrize("kinds", [("Q4_K", "Q6_K"), ("Q3_K", "Q4_K"), ("IQ4_NL", "Q8_0")])
def test_tiled_types_stay_on_the_gpu_path(kinds, monkeypatch, capsys):
    """Layers with an expert type outside memory.CPU_EXPERT_TYPES (tiles, planes) stay on the GPU path, with its
    expert_pool slots, as the plan counts them."""
    t, ckpt = _layer({"w1": kinds[0], "w2": kinds[1]}, 22)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    fallbacks.taken()
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    assert layer.cpu is None and f"{kinds[0]}/{kinds[1]} experts stay on the GPU path" in capsys.readouterr().out
    assert any(f"{kinds[0]}/{kinds[1]} experts stay on the GPU path" in r for r in fallbacks.taken())
    assert layer.gate_up.pool > 0
    r, f = (x.cuda() for x in _inputs(3, 7))
    _close(layer(r, f), _reference(t, ckpt, r.cpu(), f.cpu()))
