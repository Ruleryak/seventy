"""Routed experts computed on the CPU (seventy/ops/cpu_experts.py) against the FP32 reference of their dequantized
GGUF blocks. Needs SEVENTY_CPU_EXPERTS (a libggml-cpu) and libseventy_cpu.so; SEVENTY_TEST_NANO_GGUF (a Mistral 5
Nano GGUF file) adds a check on real expert blocks."""

import os

import numpy as np
import pytest
import torch

from seventy import gguf, mxfp4
from seventy.ops import cpu_experts

pytestmark = pytest.mark.skipif(not cpu_experts.enabled(), reason="SEVENTY_CPU_EXPERTS is not set")

LATENT, HIDDEN = 768, 4096


def q8_0_rows(rng, rows: int, values: int) -> np.ndarray:
    """Random Q8_0 rows uint8 [rows, values / 32 * 34]."""
    blocks = rows * values // 32
    d = (rng.random(blocks).astype(np.float32) * 0.02 + 0.001).astype(np.float16)
    q = rng.integers(-127, 128, size=(blocks, 32), dtype=np.int8)
    out = np.concatenate((d.view(np.uint8).reshape(blocks, 2), q.view(np.uint8)), axis=1)
    return out.reshape(rows, -1)


def mxfp4_rows(rng, rows: int, values: int) -> np.ndarray:
    """Random MXFP4 rows uint8 [rows, values / 32 * 17] (ggml block_mxfp4)."""
    blocks = rows * values // 32
    e = rng.integers(118, 126, size=(blocks, 1), dtype=np.uint8)
    qs = rng.integers(0, 256, size=(blocks, 16), dtype=np.uint8)
    return np.concatenate((e, qs), axis=1).reshape(rows, -1)


def check(layer, up, down, up_kind, down_kind, clamp, tokens=3, k=4, seed=0):
    gen = torch.Generator().manual_seed(seed)
    experts = len(up)
    lat = (torch.randn(tokens, LATENT, generator=gen) * 0.5).half()
    ids = torch.stack([torch.randperm(experts + 2, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    held = set(layer.held)
    up_f = torch.stack([torch.from_numpy(gguf.dequantize(u, up_kind)) for u in up])
    down_f = torch.stack([torch.from_numpy(gguf.dequantize(d, down_kind)) for d in down])
    got = layer.run(lat, ids, weights)
    want = cpu_experts.reference(up_f, down_f, lat, ids, weights, clamp, held)
    err = (got - want).norm() / want.norm()
    assert err < 2e-2, f"relative error {err:.3e}"
    return float(err)


@pytest.mark.parametrize("up_kind,down_kind", [("Q8_0", "Q8_0"), ("MXFP4", "MXFP4"), ("MXFP4", "Q8_0")])
def test_synthetic_experts_match_the_reference(up_kind, down_kind):
    rng = np.random.default_rng(1)
    make = {"Q8_0": q8_0_rows, "MXFP4": mxfp4_rows}
    experts = 5
    layer = cpu_experts.CpuExpertLayer(up_kind, down_kind, experts + 2, LATENT, HIDDEN, clamp=0.0)
    up = [make[up_kind](rng, HIDDEN, LATENT) for _ in range(experts)]
    down = [make[down_kind](rng, LATENT, HIDDEN) for _ in range(experts)]
    for e in range(experts):
        layer.load(e, up[e], down[e])
    check(layer, up, down, up_kind, down_kind, 0.0)


def test_clamped_activation_matches_the_reference():
    rng = np.random.default_rng(2)
    layer = cpu_experts.CpuExpertLayer("Q8_0", "Q8_0", 4, LATENT, HIDDEN, clamp=10.0)
    up = [q8_0_rows(rng, HIDDEN, LATENT) for _ in range(4)]
    down = [q8_0_rows(rng, LATENT, HIDDEN) for _ in range(4)]
    for e in range(4):
        layer.load(e, up[e], down[e])
    check(layer, up, down, "Q8_0", "Q8_0", 10.0, tokens=2, k=2)


def test_mxfp4_to_ggml_inverts_from_ggml():
    rng = np.random.default_rng(3)
    rows = mxfp4_rows(rng, 8, 128)
    w = mxfp4.from_ggml(torch.from_numpy(rows))
    assert np.array_equal(cpu_experts.mxfp4_to_ggml(w.packed, w.scales), rows)


@pytest.mark.skipif(not os.environ.get("SEVENTY_TEST_NANO_GGUF"), reason="SEVENTY_TEST_NANO_GGUF is not set")
def test_real_nano_experts_match_the_reference():
    path = os.environ["SEVENTY_TEST_NANO_GGUF"]
    g = gguf.GGUFFile(path)
    up_t = next(t for t in g.tensors.values() if t.name.endswith("ffn_up_exps.weight"))
    block = up_t.name.split(".")[1]
    down_t = g.tensors[f"blk.{block}.ffn_down_exps.weight"]
    up_all = np.asarray(up_t.data).reshape(512, HIDDEN, -1)
    down_all = np.asarray(down_t.data).reshape(512, LATENT, -1)
    picks = [3, 77, 400]
    layer = cpu_experts.CpuExpertLayer(up_t.type, down_t.type, 512, LATENT, HIDDEN, clamp=0.0)
    for e in picks:
        layer.load(e, up_all[e], down_all[e])
    up = [up_all[e] if e in picks else up_all[picks[0]] for e in range(max(picks) + 1)]
    down = [down_all[e] if e in picks else down_all[picks[0]] for e in range(max(picks) + 1)]
    gen = torch.Generator().manual_seed(4)
    lat = (torch.randn(2, LATENT, generator=gen) * 0.5).half()
    ids = torch.tensor([[3, 77, 5], [400, 3, 9]], dtype=torch.int32)
    weights = torch.rand(2, 3, generator=gen)
    up_f = {e: torch.from_numpy(gguf.dequantize(up[e], up_t.type)).float() for e in picks}
    down_f = {e: torch.from_numpy(gguf.dequantize(down[e], down_t.type)).float() for e in picks}
    got = layer.run(lat, ids, weights)
    want = torch.zeros(2, LATENT)
    for i in range(2):
        for j in range(3):
            e = int(ids[i, j])
            if e in picks:
                h = torch.relu(up_f[e] @ lat[i].float()) ** 2
                want[i] += float(weights[i, j]) * (down_f[e] @ h)
    err = (got - want).norm() / want.norm()
    assert err < 3e-2, f"{up_t.type}/{down_t.type}: relative error {err:.3e}"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_step_in_a_cuda_graph_matches_run():
    rng = np.random.default_rng(5)
    experts, k = 6, 4
    dev = torch.device("cuda")
    layer = cpu_experts.CpuExpertLayer("Q8_0", "Q8_0", experts, LATENT, HIDDEN, 0.0, device=dev, top_k=k)
    for e in range(experts):
        layer.load(e, q8_0_rows(rng, HIDDEN, LATENT), q8_0_rows(rng, LATENT, HIDDEN))
    gen = torch.Generator().manual_seed(6)
    lat = (torch.randn(2, LATENT, generator=gen) * 0.5).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(2)]).int()
    weights = torch.rand(2, k, generator=gen)
    want = layer.run(lat, ids, weights)
    lat_d, ids_d, w_d = lat.to(dev), ids.to(dev), weights.to(dev)
    eager = layer.step(lat_d, ids_d, w_d).clone()
    torch.cuda.synchronize()
    assert torch.equal(eager.cpu(), want)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer.step(lat_d, ids_d, w_d)
    lat_d.copy_(lat_d.flip(0))
    ids_d.copy_(ids_d.flip(0))
    w_d.copy_(w_d.flip(0))
    graph.replay()
    torch.cuda.synchronize()
    flipped = want.flip(0)
    assert (out.cpu() - flipped).norm() / flipped.norm() < 1e-6
