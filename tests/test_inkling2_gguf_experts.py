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
EXPERT_TYPES = [kind for kind in gguf.BLOCKS if kind not in gguf.TABLE_TYPES]
"""The GGUF types that routed experts can have (gguf.TABLE_TYPES are only tables)."""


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


TWO_SCALES = ("Q4_1", "Q5_1", "Q4_K", "Q5_K")
"""GGUF types whose blocks start with two FP16 scales (d, then the minimum m or dmin)."""


def _blocks(rng, kind: str, rows: int, k: int, d: float = 0.01) -> np.ndarray:
    """Random GGUF blocks of kind [rows, row bytes] whose FP16 super-block scale (the first two bytes) is d; the
    second FP16 scale of the TWO_SCALES types is d too (random bytes there give infinite or NaN scales)."""
    per, size = gguf.BLOCKS[kind]
    data = rng.integers(0, 256, (rows, k // per, size), dtype=np.uint8)
    scales = 4 if kind in TWO_SCALES else 2
    data[:, :, :scales] = np.tile(np.frombuffer(np.float16(d).tobytes(), np.uint8), scales // 2)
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
@pytest.mark.parametrize("gate_up,down,width", [("Q5_0", "Q8_0", 256), ("IQ2_XXS", "IQ1_S", 256),
                                               ("Q8_0", "IQ2_XS", 256), ("Q4_0", "Q5_0", 224)])
def test_gguf_experts_of_any_type_stay_in_their_blocks(gate_up, down, width, scaled):
    """GGUF experts stay in their blocks on the GPU, not FP16 (which did not fit one GPU for lmstudio-community's
    Q4_K_M with Q5_0, unsloth's UD-IQ2_XXS and ISTA-DASLab's IQ3_S): every type on the exact kernels (decode, and
    prefill in slots of 64 pairs); down rows of 224 values (not a multiple of 64, which the exact kernel does not take)
    on kernels.gguf_moe (decode) and one expert at a time (prefill). Both steps match the MoE of the dequantized
    weights. scaled: block values about 2000 times the model's with a .scale factor of about 1/2000 per expert, as
    unsloth's UD files store them (unscaled FP16 products overflow)."""
    rng = np.random.default_rng(5)
    hidden = 256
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
    assert moe.exact_kernel == {"gate_up": True, "down": width % 64 == 0}
    for t in (3, 80):
        x = torch.from_numpy(rng.standard_normal((t, hidden)).astype(np.float32))
        got, want = moe(x.cuda().half()).float().cpu(), ref(x)
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2 * want.abs().max().item())


@pytest.mark.gpu
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("gate_up,down", [("IQ2_XXS", "IQ1_S"), ("Q4_K", "Q5_0"), ("Q4_0", "Q8_0")])
def test_int8_products_take_the_decode_steps(monkeypatch, gate_up, down, scaled):
    """--gguf-int8 (moe.GGUF_INT8) on the Inkling 2 MoE. Types of the exact kernel keep its layouts and the decode
    steps take the int8 configs of kernels.GGUF_INT8_TABLE (here an entry for each projection); rows that the exact
    kernel does not take (here Q4_0 with kernels.gguf_gemv_fits false for it, as for rows of 32 values that are not a
    multiple of 64) stay in their GGUF rows for the int8 products of gguf_mmvq_rows (gguf_int8). Decode
    steps: within 3e-2 of the largest value of the MoE of the dequantized weights (the bound of the int8 kernel tests
    in test_gguf.py) and not the exact output (the Q8_1 rounding shows). Prefill steps keep the exact products.
    scaled: the .scale factor of unsloth's UD files (FP32 products times the factor, as the exact path)."""
    from seventy.model import moe as moe_module
    from seventy.ops import kernels

    rng = np.random.default_rng(6)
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
    fits = kernels.gguf_gemv_fits
    monkeypatch.setattr(kernels, "gguf_gemv_fits", lambda kind, k: kind != "Q4_0" and fits(kind, k))
    exact = Inkling2MoE(cfg, _Checkpoint(experts, router, bias), PREFIX, torch.float16, "cuda", False)
    monkeypatch.setattr(moe_module, "GGUF_INT8", True)
    moe = Inkling2MoE(cfg, _Checkpoint(experts, router, bias), PREFIX, torch.float16, "cuda", False)
    ref = Inkling2MoE(cfg, _Checkpoint(_dense(experts), router, bias), PREFIX, torch.float32, "cpu", False)
    rows = {which: kind == "Q4_0" for which, kind in (("gate_up", gate_up), ("down", down))}
    assert moe.gguf_int8 == rows and not any(exact.gguf_int8.values())
    assert {which: kind for which, (_, kind, _) in moe.gguf.items()} == {
        which: kind for which, (_, kind, _) in exact.gguf.items()}
    monkeypatch.setattr(kernels, "GGUF_INT8_TABLE", {(kind, w.shape[-2], k): (1, 9, 3, 13, 21, 5, 1, 9, 3)
                                                     for w, kind, k in moe.gguf.values()})
    for t in (3, 80):
        x = torch.from_numpy(rng.standard_normal((t, hidden)).astype(np.float32))
        got = moe(x.cuda().half())
        if t <= moe_module.SMALL_TOKENS:
            want = ref(x)
            torch.testing.assert_close(got.float().cpu(), want, rtol=3e-2, atol=3e-2 * want.abs().max().item())
            assert not torch.equal(got, exact(x.cuda().half()))
        else:
            assert torch.equal(got, exact(x.cuda().half()))


def test_the_offload_rule_takes_the_types_of_the_gguf_kernels():
    """Every GGUF type that families.inkling2.gguf_expert_offloads keeps in blocks, other than NVFP4 (an NVFP4 stack),
    is a type of the GGUF kernels (kernels.GGUF_TYPE_IDS): the loader keeps those experts in their blocks. Float types
    load as FP16 stacks. The types of gguf.TABLE_TYPES are not expert types (the reader refuses them as experts)."""
    from seventy.families.inkling2 import gguf_expert_offloads
    from seventy.ops import kernels

    moved = [kind for kind in EXPERT_TYPES if gguf_expert_offloads(kind)]
    assert set(EXPERT_TYPES) - set(moved) == {"F32", "F16", "BF16"}
    assert all(kind in kernels.GGUF_TYPE_IDS for kind in moved if kind != "NVFP4")


@pytest.mark.gpu
@pytest.mark.parametrize("kind", sorted(EXPERT_TYPES))
def test_the_loader_offloads_what_the_estimate_offloads(kind):
    """For each GGUF type that seventy reads, an Inkling 2 MoE layer on the GPU can keep its experts in host memory
    (Inkling2MoE.offloadable), as the memory estimate before a start moves them (no layer stays:
    Family.gpu_expert_layers): blocks for the GGUF kernels (families.inkling2.gguf_expert_offloads) or FP16 stacks
    (float types)."""
    from seventy.families.inkling2 import gguf_expert_offloads

    rng = np.random.default_rng(6)
    hidden = width = 256
    cfg = SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=width)
    router = torch.from_numpy(rng.standard_normal((EXPERTS, hidden)).astype(np.float32)) * 0.1
    bias = torch.zeros(EXPERTS)
    experts = {}
    for which, (k, n) in (("gate_up", (hidden, 2 * width)), ("down", (width, hidden))):
        per, size = gguf.BLOCKS[kind]
        rows = EXPERTS * n
        if kind in ("F32", "F16", "BF16"):
            data = np.zeros((rows, k * size), dtype=np.uint8)
        elif kind == "NVFP4":
            data = _nvfp4(rng, rows, k)
            experts[f"{which}_scale"] = gguf.Tensor(name=f"{which}.scale", dims=(EXPERTS,), type="F32",
                                                    data=np.ones(EXPERTS, np.float32).view(np.uint8).reshape(-1, 4))
        else:
            data = _blocks(rng, kind, rows, k)
        experts[which] = gguf.Tensor(name=which, dims=(k, n, EXPERTS), type=kind, data=data)
    moe = Inkling2MoE(cfg, _Checkpoint(experts, router, bias), PREFIX, torch.float16, "cuda", False)
    assert moe.offloadable
    assert (moe.gate_up.weight is not None) == (not gguf_expert_offloads(kind) and kind != "NVFP4")


def test_the_memory_model_pads_the_rows_that_the_loader_pads():
    """memory.GGUF_PLANES are the types that the GPU keeps in planes (kernels.GGUF_PLANAR), and memory.gguf_stack_bytes
    is the size of kernels.gguf_planar's output for them (rows padded to 16 bytes), of the stored blocks otherwise."""
    from seventy import memory
    from seventy.ops import kernels

    assert set(memory.GGUF_PLANES) == set(kernels.GGUF_PLANAR)
    rng = np.random.default_rng(7)
    for kind in ("Q8_0", "Q2_0", "IQ4_NL", "Q5_0", "Q4_K"):
        k = 1152 if gguf.BLOCKS[kind][0] <= 64 else 1280
        rows = _blocks(rng, kind, 2 * 24, k).reshape(2, 24, -1)
        stored = kernels.gguf_planar(torch.from_numpy(rows), kind) if kind in kernels.GGUF_PLANAR else rows
        assert memory.gguf_stack_bytes(kind, (k, 24, 2)) == stored.nbytes, kind
