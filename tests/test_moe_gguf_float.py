"""GGUF routed experts of a float type (F32, F16, BF16: gguf.FLOAT_TYPES) in the MoE layer of the Qwen and MiniCPM5
families (moe.MoE._load_gguf_float), as in openbmb's BF16 GGUF of MiniCPM5-15B-A2.5B. They load as the experts of a
BF16 checkpoint do (dense stacks, FP16 on the GPU), so the layer gives the bits of the same layer built from the
checkpoint form of their values: on the CPU, on the GPU in decode and prefill steps, and with --expert-offload, which
moves a share of them to host memory as for a BF16 checkpoint (MoE._place_dense). A block type in a layer with float
experts is dequantized. The GGUF expert kernels do not read float types: before this path, the first decode step
stopped with a KeyError."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.model import moe
from seventy.parallel import Parallel

from test_gguf import random_blocks

HIDDEN, WIDTH, SHARED, EXPERTS, TOP_K = 256, 128, 128, 8, 2
PREFIX = "layers.0.mlp"
CFG = SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, shared_expert_intermediate_size=SHARED,
                      moe_intermediate_size=WIDTH, norm_topk_prob=True, hidden_size=HIDDEN, exp=None, family="qwen",
                      num_layers=1)
SHAPES = {"gate": (WIDTH, HIDDEN), "up": (WIDTH, HIDDEN), "down": (HIDDEN, WIDTH)}
"""(rows, values per row) of each routed expert projection."""


class _Checkpoint:
    """A MoE layer of random weights: the router, the shared expert and its gate as BF16 tensors, and the routed
    experts as a checkpoint gives them (experts.E.gate_proj, ...: the values of GGUF tensors of the given types)."""

    def __init__(self, kinds: dict[str, str], seed: int):
        g = torch.Generator().manual_seed(seed)
        sp = f"{PREFIX}.shared_expert"
        self.t = {f"{PREFIX}.gate.weight": (torch.randn(EXPERTS, HIDDEN, generator=g) * 0.05).bfloat16(),
                  f"{PREFIX}.shared_expert_gate.weight": (torch.randn(1, HIDDEN, generator=g) * 0.05).bfloat16(),
                  f"{sp}.gate_proj.weight": (torch.randn(SHARED, HIDDEN, generator=g) * 0.03).bfloat16(),
                  f"{sp}.up_proj.weight": (torch.randn(SHARED, HIDDEN, generator=g) * 0.03).bfloat16(),
                  f"{sp}.down_proj.weight": (torch.randn(HIDDEN, SHARED, generator=g) * 0.03).bfloat16()}
        self.blocks = {}
        for i, (name, (n, k)) in enumerate(SHAPES.items()):
            kind = kinds[name]
            raw = random_blocks(kind, EXPERTS * n * k // gguf.BLOCKS[kind][0], seed + 7 * i)
            self.blocks[name] = gguf.Tensor(name=name, dims=(k, n, EXPERTS), type=kind, data=raw)

    def __contains__(self, name):
        return name in self.t

    def tensor(self, name):
        return self.t[name]

    def out_rows(self, module):
        return self.linear_part(module).shape[0]

    def kind(self, module):
        return "dense"

    def is_nvfp4(self, module):
        return False

    def linear_part(self, module, rows=None, cols=None):
        if ".experts." in module:
            _, e, proj = module.rsplit(".", 2)
            t = self.blocks[proj.removesuffix("_proj")]
            k, n, _ = t.dims
            w = torch.from_numpy(np.ascontiguousarray(gguf.dequantize(t.data, t.type).reshape(EXPERTS, n, k)[int(e)]))
        else:
            w = self.t[f"{module}.weight"]
        r0, r1 = rows or (0, w.shape[0])
        c0, c1 = cols or (0, w.shape[1])
        return w[r0:r1, c0:c1]


class _GGUFCheckpoint(_Checkpoint):
    """_Checkpoint with its routed experts as GGUF tensors (experts(module), as gguf.GGUFCheckpoint)."""

    def experts(self, module):
        assert module == f"{PREFIX}.experts"
        return self.blocks


def _kinds(*kinds: str) -> dict[str, str]:
    return dict(zip(SHAPES, kinds if len(kinds) == 3 else kinds * 3))


@pytest.mark.parametrize("kinds", [("BF16",), ("F16",), ("F32",), ("F16", "Q8_0", "Q4_0")])
@pytest.mark.parametrize("rank,size", [(0, 1), (1, 3)])
def test_float_experts_load_as_the_experts_of_a_checkpoint(kinds, rank, size):
    par = Parallel(rank=rank, size=size)
    got = moe.MoE(CFG, _GGUFCheckpoint(_kinds(*kinds), 3), PREFIX, par, torch.float32, "cpu", False)
    want = moe.MoE(CFG, _Checkpoint(_kinds(*kinds), 3), PREFIX, par, torch.float32, "cpu", False)
    assert got.gguf is None and not got.offloadable
    assert torch.equal(got.gate_up.weight, want.gate_up.weight) and torch.equal(got.down.weight, want.down.weight)
    x = torch.randn(6, HIDDEN, generator=torch.Generator().manual_seed(1))
    assert torch.equal(got(x), want(x))


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["BF16", "F32"])
def test_float_experts_move_to_host_memory_with_offload(kind, monkeypatch):
    want = moe.MoE(CFG, _Checkpoint(_kinds(kind), 4), PREFIX, Parallel(), torch.float16, "cuda", False)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(moe, "EXPERT_POOL", 2)
    got = moe.MoE(CFG, _GGUFCheckpoint(_kinds(kind), 4), PREFIX, Parallel(), torch.float16, "cuda", False)
    assert got.gate_up.bank.is_cuda and got.gate_up.bank.dtype == torch.float16 and got.gate_up.weight is None
    assert got.cache is not None and got.offloadable and got.gate_up.on_gpu == EXPERTS // 2 - 2
    for tokens in (5, 100, 1, 3):
        x = (torch.randn(tokens, HIDDEN, generator=torch.Generator().manual_seed(tokens)) * 0.05).half().cuda()
        out = got(x)
        assert torch.isfinite(out).all() and torch.equal(out, want(x))
