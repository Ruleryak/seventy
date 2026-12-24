"""Expert use counts for --expert-profile (moe.EXPERT_COUNT) in runs without --expert-offload: every MoE layer on
the GPU counts each (token, expert) pick once, in decode steps (the plan kernels) and in prefill steps, whatever the
form of its experts: GGUF blocks on the exact kernels, on the int8 kernels (--gguf-int8) or on the other GGUF
kernels (rows that the exact kernel does not take: not a multiple of 64 values), float GGUF experts as dense stacks,
and NVFP4 stacks beside GGUF blocks (Inkling 2). The layers of the Qwen and MiniCPM5 families (moe.MoE), of Mistral 5
Nano (latent_moe.LatentMoE) and of Inkling 2 (moe.Inkling2MoE), one rank, so that every pick is local. save_profile
then writes the counts."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.model import latent_moe as lm
from seventy.model import moe
from seventy.ops import cpu_experts, kernels_available
from seventy.parallel import Parallel

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                 reason="needs a CUDA GPU and the kernel library")]

TOKENS = (3, 150)
"""A decode-sized step (up to SMALL_TOKENS) and a prefill step (more)."""


@pytest.fixture(autouse=True)
def counting(monkeypatch):
    """Counts on, no expert in host memory, the experts on the GPU path."""
    monkeypatch.setattr(moe, "EXPERT_COUNT", True)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")


def _uses(layer) -> int:
    """The sum of the layer's counts (an error when the layer does not count)."""
    torch.cuda.synchronize()
    assert layer.cache is not None and layer.cache.uses is not None, "the layer does not count its picks"
    assert layer.cache.uses.numel() == layer.e1 - layer.e0
    return int(layer.cache.uses.sum())


@pytest.mark.parametrize("kinds,int8,width", [(("Q4_K", "Q4_K", "Q6_K"), False, 512),
                                              (("Q4_K", "Q4_K", "Q6_K"), True, 512),
                                              (("Q4_0", "Q4_0", "Q4_0"), False, 480),
                                              (("F16", "F16", "F16"), False, 512)])
def test_qwen_and_minicpm5_layers_count_every_pick(kinds, int8, width, monkeypatch, tmp_path):
    """width 480: down rows of 480 values, which the exact kernel does not take (the other GGUF kernels)."""
    import test_moe_host_tiles
    from test_moe_host_tiles import CFG, HIDDEN, PREFIX, TOP_K, _Checkpoint

    monkeypatch.setattr(moe, "GGUF_INT8", int8)
    monkeypatch.setattr(test_moe_host_tiles, "WIDTH", width)
    cfg = SimpleNamespace(**{**vars(CFG), "moe_intermediate_size": width})
    layer = moe.MoE(cfg, _Checkpoint(dict(zip(("gate", "up", "down"), kinds)), 5), PREFIX, Parallel(),
                    torch.float16, "cuda", False)
    assert (layer.gguf is None) == (kinds[0] == "F16") and getattr(layer, "gguf_int8", False) == int8
    assert layer.gguf is None or layer.gguf_exact == (width % 64 == 0 and not int8)
    g = torch.Generator().manual_seed(3)
    for t in TOKENS:
        layer((torch.randn(t, HIDDEN, generator=g) * 0.02).half().cuda())
    assert _uses(layer) == sum(TOKENS) * TOP_K
    path = tmp_path / "profile.json"
    moe.save_profile(path, CFG, [layer])
    assert sum(json.loads(path.read_text())["counts"][PREFIX]) == sum(TOKENS) * TOP_K


@pytest.mark.parametrize("kind,odd", [("Q4_K", False), ("Q4_0", True), ("F16", False)])
def test_nano_layers_count_every_pick(kind, odd):
    """odd: down rows of 480 values (test_latent_moe_gguf.ODD), which the exact kernel does not take."""
    from test_latent_moe_gguf import ODD, SPEC, _inputs, _layer

    spec = ODD if odd else SPEC
    _, ckpt = _layer({"w1": kind, "w2": kind}, 14, spec)
    layer = lm.LatentMoE(spec, ckpt, "layers.0", Parallel(), "cuda", offload=0.0)
    assert layer.gguf is not None and layer.gguf_float == (kind == "F16")
    assert kind == "F16" or layer.gguf_exact == (not odd)
    for t in TOKENS:
        r, f = _inputs(t, t)
        layer(r.cuda(), f.cuda())
    assert _uses(layer) == sum(TOKENS) * spec.top_k


@pytest.mark.parametrize("gate_up,down,width", [("Q4_K", "Q6_K", 256), ("Q4_0", "Q5_0", 224), ("NVFP4", "Q8_0", 256),
                                               ("F16", "F16", 256)])
def test_inkling_layers_count_every_pick(gate_up, down, width):
    """width 224: down rows of 224 values, which the exact kernel does not take (the other GGUF kernels)."""
    from test_inkling2_gguf_experts import EXPERTS, PREFIX, TOP_K, _blocks, _Checkpoint, _nvfp4

    rng = np.random.default_rng(6)
    hidden = 256
    cfg = SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=width)
    router = torch.from_numpy(rng.standard_normal((EXPERTS, hidden)).astype(np.float32)) * 0.1
    bias = torch.from_numpy(rng.standard_normal(EXPERTS).astype(np.float32)) * 0.01
    experts = {}
    for which, kind, (k, n) in (("gate_up", gate_up, (hidden, 2 * width)), ("down", down, (width, hidden))):
        rows = EXPERTS * n
        if kind in gguf.FLOAT_TYPES:
            data = np.zeros((rows, k * gguf.BLOCKS[kind][1]), dtype=np.uint8)
        elif kind == "NVFP4":
            data = _nvfp4(rng, rows, k)
            experts[f"{which}_scale"] = gguf.Tensor(name=f"{which}.scale", dims=(EXPERTS,), type="F32",
                                                    data=np.ones(EXPERTS, np.float32).view(np.uint8).reshape(-1, 4))
        else:
            data = _blocks(rng, kind, rows, k)
        experts[which] = gguf.Tensor(name=which, dims=(k, n, EXPERTS), type=kind, data=data)
    layer = moe.Inkling2MoE(cfg, _Checkpoint(experts, router, bias), PREFIX, torch.float16, "cuda", False)
    if down not in gguf.FLOAT_TYPES:
        assert layer.exact_kernel["down"] == (width % 64 == 0)
    for t in TOKENS:
        layer(torch.from_numpy(rng.standard_normal((t, hidden)).astype(np.float32)).half().cuda())
    assert _uses(layer) == sum(TOKENS) * TOP_K
