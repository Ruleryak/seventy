"""The routed experts of an Inkling 2 GGUF model in seventy/model/moe.py (Inkling2MoE._load_gguf), on the CPU: each
projection keeps its own block type. NVFP4 blocks (with the per-expert .scale factor) become the NVFP4 stack, other
types are read in their blocks. The MoE output equals the output of the same MoE from the dequantized FP32 weights,
for NVFP4 on both projections, on the down projection only (as in unsloth's UD-Q4_K_XL files), and on none."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.model.moe import Inkling2MoE

HIDDEN, WIDTH, EXPERTS, TOP_K = 128, 64, 4, 2
PREFIX = "model.llm.layers.0.mlp"


def _cfg():
    return SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, route_scale=8.0, gate_softcap=4.0,
                           up_softcap=25.0, moe_intermediate_size=WIDTH)


def _nvfp4(rng, rows: int, k: int) -> np.ndarray:
    """Random NVFP4 blocks [rows, k / 64 * 36] with moderate block scales."""
    data = rng.integers(0, 256, (rows, k // 64 * 36), dtype=np.uint8)
    b = data.reshape(rows, -1, 36)
    b[:, :, :4] = rng.integers(0x20, 0x40, b[:, :, :4].shape, dtype=np.uint8)
    return data


def _q8_0(rng, rows: int, k: int) -> np.ndarray:
    """Random Q8_0 blocks [rows, k / 32 * 34] with an FP16 scale of 0.01."""
    data = np.empty((rows, k // 32, 34), dtype=np.uint8)
    data[:, :, :2] = np.frombuffer(np.float16(0.01).tobytes(), np.uint8)
    data[:, :, 2:] = rng.integers(0, 256, (rows, k // 32, 32), dtype=np.uint8)
    return data.reshape(rows, -1)


def _tensor(name: str, kind: str, data: np.ndarray, k: int, n: int) -> gguf.Tensor:
    return gguf.Tensor(name=name, dims=(k, n, EXPERTS), type=kind, data=data)


class _Checkpoint:
    """The router of a fake checkpoint and its experts as GGUF tensors (experts(module), as Inkling2GGUFCheckpoint)."""

    def __init__(self, experts: dict, router: torch.Tensor, bias: torch.Tensor):
        self._experts, self._router, self._bias = experts, router, bias

    def tensor(self, name: str) -> torch.Tensor:
        return self._router if name.endswith("gate.weight") else self._bias

    def experts(self, module: str) -> dict:
        assert module == f"{PREFIX}.experts"
        return self._experts


def _experts(rng, kinds: dict) -> dict:
    """GGUF expert tensors of the projection types in kinds ({"gate_up": "NVFP4" or "Q8_0", "down": ...})."""
    out = {}
    for which, (k, n) in (("gate_up", (HIDDEN, 2 * WIDTH)), ("down", (WIDTH, HIDDEN))):
        maker = _nvfp4 if kinds[which] == "NVFP4" else _q8_0
        out[which] = _tensor(which, kinds[which], maker(rng, EXPERTS * n, k), k, n)
        if kinds[which] == "NVFP4":
            factor = rng.uniform(0.5, 2.0, EXPERTS).astype(np.float32)
            out[f"{which}_scale"] = gguf.Tensor(name=f"{which}.scale", dims=(EXPERTS,), type="F32",
                                                data=factor.view(np.uint8).reshape(EXPERTS, 4))
    return out


def _dense(experts: dict) -> dict:
    """The same experts as F32 GGUF tensors (the NVFP4 values times their .scale factor)."""
    out = {}
    for which in ("gate_up", "down"):
        t = experts[which]
        k, n, e = t.dims
        values = gguf.dequantize(t.data, t.type).reshape(e, n, k)
        if f"{which}_scale" in experts:
            values = values * experts[f"{which}_scale"].dequantize().reshape(e, 1, 1)
        out[which] = gguf.Tensor(name=which, dims=t.dims, type="F32",
                                 data=values.astype(np.float32).reshape(e * n, k).view(np.uint8))
    return out


@pytest.mark.parametrize("gate_up,down", [("NVFP4", "NVFP4"), ("Q8_0", "NVFP4"), ("Q8_0", "Q8_0")])
def test_gguf_experts_match_their_dequantized_weights(gate_up, down):
    rng = np.random.default_rng(3)
    router = torch.from_numpy(rng.standard_normal((EXPERTS, HIDDEN)).astype(np.float32)) * 0.1
    bias = torch.from_numpy(rng.standard_normal(EXPERTS).astype(np.float32)) * 0.01
    experts = _experts(rng, {"gate_up": gate_up, "down": down})
    blocks = Inkling2MoE(_cfg(), _Checkpoint(experts, router, bias), PREFIX, torch.float32, "cpu", False)
    dense = Inkling2MoE(_cfg(), _Checkpoint(_dense(experts), router, bias), PREFIX, torch.float32, "cpu", False)
    assert blocks.gate_up.nvfp4 == (gate_up == "NVFP4") and blocks.down.nvfp4 == (down == "NVFP4")
    x = torch.from_numpy(rng.standard_normal((5, HIDDEN)).astype(np.float32))
    got, want = blocks(x), dense(x)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5 * want.abs().max().item())


def _blocks(rng, kind: str, rows: int, k: int, d: float = 0.01) -> np.ndarray:
    """Random GGUF blocks of kind [rows, row bytes] whose FP16 super-block scale (the first two bytes) is d."""
    per, size = gguf.BLOCKS[kind]
    data = rng.integers(0, 256, (rows, k // per, size), dtype=np.uint8)
    data[:, :, :2] = np.frombuffer(np.float16(d).tobytes(), np.uint8)
    return data.reshape(rows, -1)


def test_gguf_experts_of_any_type_take_their_scale_factor():
    """A .scale factor per expert (as unsloth stores with the IQ1_S, IQ2_XXS and Q2_0 experts of its UD files) scales
    the experts of every block type, not only NVFP4 (on the CPU here)."""
    rng = np.random.default_rng(4)
    router = torch.from_numpy(rng.standard_normal((EXPERTS, HIDDEN)).astype(np.float32)) * 0.1
    bias = torch.from_numpy(rng.standard_normal(EXPERTS).astype(np.float32)) * 0.01
    experts = _experts(rng, {"gate_up": "Q8_0", "down": "Q8_0"})
    for which in ("gate_up", "down"):
        factor = rng.uniform(0.5, 2.0, EXPERTS).astype(np.float32)
        experts[f"{which}_scale"] = gguf.Tensor(name=f"{which}.scale", dims=(EXPERTS,), type="F32",
                                                data=factor.view(np.uint8).reshape(EXPERTS, 4))
    blocks = Inkling2MoE(_cfg(), _Checkpoint(experts, router, bias), PREFIX, torch.float32, "cpu", False)
    dense = Inkling2MoE(_cfg(), _Checkpoint(_dense(experts), router, bias), PREFIX, torch.float32, "cpu", False)
    x = torch.from_numpy(rng.standard_normal((5, HIDDEN)).astype(np.float32))
    got, want = blocks(x), dense(x)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5 * want.abs().max().item())


@pytest.mark.gpu
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("gate_up,down", [("Q5_0", "Q8_0"), ("IQ2_XXS", "IQ1_S"), ("Q8_0", "IQ2_XS"), ("Q4_0", "Q5_0")])
def test_gguf_experts_of_any_type_stay_in_their_blocks(gate_up, down, scaled):
    """GGUF experts stay in their blocks on the GPU, not FP16 (which did not fit one GPU for lmstudio-community's
    Q4_K_M with Q5_0, unsloth's UD-IQ2_XXS and ISTA-DASLab's IQ3_S): Q5_0, IQ2_XXS, IQ2_XS and IQ1_S on the exact
    kernels (decode, and prefill in slots of 64 pairs), Q4_0 on kernels.gguf_moe (decode) and one expert at a time
    (prefill). Both steps match the MoE of the dequantized weights. scaled: block values about 2000 times the
    model's with a .scale factor of about 1/2000 per expert, as unsloth's UD files store them (unscaled FP16 products
    overflow)."""
    rng = np.random.default_rng(5)
    hidden, width = 256, 256
    cfg = SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=width)
    router = torch.from_numpy(rng.standard_normal((EXPERTS, hidden)).astype(np.float32)) * 0.1
    bias = torch.from_numpy(rng.standard_normal(EXPERTS).astype(np.float32)) * 0.01
    d = 20.0 if scaled else 0.01
    experts = {which: gguf.Tensor(name=which, dims=(k, n, EXPERTS), type=kind,
                                  data=_blocks(rng, kind, EXPERTS * n, k, d))
               for which, kind, (k, n) in (("gate_up", gate_up, (hidden, 2 * width)), ("down", down, (width, hidden)))}
    if scaled:
        for which in ("gate_up", "down"):
            factor = rng.uniform(2.5e-4, 7.5e-4, EXPERTS).astype(np.float32)
            experts[f"{which}_scale"] = gguf.Tensor(name=f"{which}.scale", dims=(EXPERTS,), type="F32",
                                                    data=factor.view(np.uint8).reshape(EXPERTS, 4))
    moe = Inkling2MoE(cfg, _Checkpoint(experts, router, bias), PREFIX, torch.float16, "cuda", False)
    ref = Inkling2MoE(cfg, _Checkpoint(_dense(experts), router, bias), PREFIX, torch.float32, "cpu", False)
    assert set(moe.gguf) == {"gate_up", "down"}
    assert all(w.dtype == torch.uint8 for w, _, _ in moe.gguf.values())
    for t in (3, 80):
        x = torch.from_numpy(rng.standard_normal((t, hidden)).astype(np.float32))
        got, want = moe(x.cuda().half()).float().cpu(), ref(x)
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2 * want.abs().max().item())
