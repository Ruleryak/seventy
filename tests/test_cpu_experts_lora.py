"""LoRA terms of routed experts computed on the CPU (csrc/cpu/cpu_experts.cpp, seventy/ops/cpu_experts.py): a gated
layer (SwiGLU with FP16 gate and up products, SiTU-GLU with FP32 products and pick factors) and a latent layer
(clamped squared ReLU, sums per token) with adapter stacks in mix slots, against FP64 products with the same FP16
roundings; rows without an adapter keep the bits of a call without LoRA inputs; a row gives the same bits alone and
in a call of more rows; the down terms take the routing weights when the pick weights hold more than them."""

import numpy as np
import pytest
import torch

from seventy.ops import cpu_experts

pytestmark = pytest.mark.skipif(not cpu_experts.cpu_supported(), reason="needs a CPU with AVX-512")

DIM, WIDTH = 512, 1024
SLOTS = {0: [(16, 1.0)], 3: [(8, 0.5), (5, 2.0)]}
"""Mix slot -> stack of (rank, weight): slot 3's second adapter has only an up part."""


def random_rows(kind: str, rows: int, values: int, seed: int) -> np.ndarray:
    """Random GGUF rows uint8 [rows, bytes] of kind (tests/test_gguf.py)."""
    from test_gguf import random_blocks

    from seventy import gguf

    return random_blocks(kind, rows * (values // gguf.BLOCKS[kind][0]), seed).reshape(rows, -1)


def fp64(rows: np.ndarray, kind: str) -> torch.Tensor:
    from seventy import gguf

    return torch.from_numpy(gguf.dequantize(rows, kind).astype(np.float64))


def adapters(experts: int, gated: bool, seed: int) -> dict:
    """Per slot, the parts in table order: (target, col, n, A FP16 [experts, r, k], B FP16 [experts, n, r], scale
    times weight). Gated layers: gate part on W1 columns 0 .. WIDTH - 1, up part on WIDTH .. 2 WIDTH - 1; the latent
    layer: up part on 0 .. WIDTH - 1. Every adapter has a down part except the up-only one."""
    gen = torch.Generator().manual_seed(seed)

    def half(*shape, scale):
        return (torch.randn(*shape, generator=gen) * scale).half()

    out = {}
    for slot, stack in SLOTS.items():
        parts = []
        for i, (r, weight) in enumerate(stack):
            scale = float(np.float32((1.5 + i) * weight))
            w1 = [(WIDTH, "up")] if (i == 1 or not gated) else [(0, "gate"), (WIDTH, "up")]
            for col, _ in w1:
                parts.append((0, col, WIDTH, half(experts, r, DIM, scale=0.05), half(experts, WIDTH, r, scale=0.05),
                              scale))
            if i == 0:
                parts.append((1, 0, DIM, half(experts, r, WIDTH, scale=0.05), half(experts, DIM, r, scale=0.05),
                              scale))
        if not gated:
            parts = [(t, 0 if t == 0 else c, n, a, b, s) for t, c, n, a, b, s in parts]
        out[slot] = parts
    return out


def set_slots(layer, slots: dict) -> list:
    """Write the parts into the layer's slots; returns the tensors to keep alive."""
    keep = []
    for slot, parts in slots.items():
        cols, structs = [0, 0], []
        for target, col, n, a, b, scale in parts:
            bt = b.transpose(1, 2).contiguous()
            keep += [a, bt]
            structs.append(cpu_experts.LoraPart(a.data_ptr(), bt.data_ptr(), scale, target, col, n, a.shape[1],
                                                cols[target]))
            cols[target] += a.shape[1]
        layer.set_lora_slot(slot, structs)
    return keep


def step_table(row_slots: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """(entries int32 [n, 4], rows int32) of the rows' slots (-1: none), as seventy.lora_mix.step_entries."""
    from seventy.lora_mix import step_entries

    used = sorted({s for s in row_slots if s >= 0})
    entries, rows = step_entries(row_slots, max(1, len(used)))
    return torch.from_numpy(entries), torch.from_numpy(rows)


def terms(parts, e: int, v: torch.Tensor, target: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 terms [cols] of one pick (input v FP64) and their coverage."""
    d = torch.zeros(cols, dtype=torch.float64)
    cover = torch.zeros(cols, dtype=torch.bool)
    for t, col, n, a, b, scale in parts:
        if t == target:
            d[col:col + n] += scale * (b[e].double() @ (a[e].double() @ v))
            cover[col:col + n] = True
    return d, cover


def gated_case(act: int, mode: int, scaled: bool, term_weights: bool, tokens: int = 7, k: int = 4, experts: int = 6,
               seed: int = 5):
    """(got, want, plain, base, row_slots, inputs) of a gated layer of Q8_0 rows (gate rows, then up rows) with the
    slots of SLOTS on rows 0, none, 3, ...: got with LoRA inputs, want FP64 with the CPU's roundings, plain = got of
    the same call without LoRA inputs."""
    layer = cpu_experts.CpuExpertLayer("Q8_0", "Q8_0", experts, DIM, WIDTH, 0.0, act=act, gate_type="Q8_0",
                                       fused=cpu_experts.FUSED_ROWS, caps=(4.0, 6.0), pairs=True, scaled=scaled,
                                       mode=mode)
    gate, up, down = {}, {}, {}
    for e in range(experts):
        g = random_rows("Q8_0", WIDTH, DIM, seed + 3 * e)
        u = random_rows("Q8_0", WIDTH, DIM, seed + 3 * e + 1)
        d = random_rows("Q8_0", DIM, WIDTH, seed + 3 * e + 2)
        layer.load([e], np.concatenate((g, u)), d)
        gate[e], up[e], down[e] = fp64(g, "Q8_0"), fp64(u, "Q8_0"), fp64(d, "Q8_0")
    slots = adapters(experts, True, seed)
    keep = set_slots(layer, slots)
    gen = torch.Generator().manual_seed(seed)
    spread = float(gate[0].std()) * DIM**0.5
    x = (torch.randn(tokens, DIM, generator=gen) * 3.0 / spread).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    scales = torch.rand(tokens, k, generator=gen) * 4.0 if scaled else None
    routing = torch.rand(tokens, k, generator=gen) if term_weights else None
    row_slots = [(0, -1, 3)[t % 3] for t in range(tokens)]
    entries, rows = step_table(row_slots)
    got = layer.run(x, ids, weights, scales, lora=(entries, rows, routing)).double()
    plain = layer.run(x, ids, weights, scales).double()
    want = torch.zeros_like(got)
    xd = x.double()
    for i in range(tokens):
        parts = slots.get(row_slots[i], [])
        for j in range(k):
            e = int(ids[i, j])
            s = 1.0 if scales is None else float(scales[i, j])
            g, u = gate[e] @ xd[i] * s, up[e] @ xd[i] * s
            dw, cover = terms(parts, e, xd[i], 0, 2 * WIDTH)
            if mode == cpu_experts.MODE_GGUF:
                g, u = g.half().double(), u.half().double()
                g = torch.where(cover[:WIDTH], (g + dw[:WIDTH]).half().double(), g)
                u = torch.where(cover[WIDTH:], (u + dw[WIDTH:]).half().double(), u)
            else:
                g, u = g + dw[:WIDTH], u + dw[WIDTH:]
            if act == cpu_experts.ACT_SWIGLU:
                h = g * torch.sigmoid(g) * u
            else:
                h = 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g) * 6.0 * torch.tanh(u / 6.0)
            h = h.half().double()
            dd, _ = terms(parts, e, h, 1, DIM)
            tw = float(weights[i, j]) if routing is None else float(routing[i, j])
            want[i * k + j] = float(weights[i, j]) * (down[e] @ h) + tw * dd
    del keep
    return got, want, plain, row_slots, (layer, x, ids, weights, scales, routing, slots)


@pytest.mark.parametrize("act,mode,scaled", [(cpu_experts.ACT_SWIGLU, cpu_experts.MODE_GGUF, False),
                                             (cpu_experts.ACT_SITU, cpu_experts.MODE_NVFP4, True),
                                             (cpu_experts.ACT_SITU, cpu_experts.MODE_GGUF, True)])
@pytest.mark.parametrize("term_weights", [False, True])
def test_gated_layer_with_adapters_matches_fp64(act, mode, scaled, term_weights):
    """Adapter rows match FP64 with the CPU's FP16 roundings (W1 terms before the activation, the down terms with the
    routing weight); the adapters move the rows far more than the error; rows without an adapter keep the bits of a
    call without LoRA inputs."""
    got, want, plain, row_slots, _ = gated_case(act, mode, scaled, term_weights)
    k = got.shape[0] // len(row_slots)
    lora_rows = torch.tensor([s >= 0 for s in row_slots]).repeat_interleave(k)
    err = float((got[lora_rows] - want[lora_rows]).norm() / want[lora_rows].norm())
    moved = float((plain[lora_rows] - want[lora_rows]).norm() / want[lora_rows].norm())
    assert err < 1e-4, f"relative error {err:.3e}"
    assert moved > 100 * err, f"the adapters move the rows by {moved:.3e} only"
    assert torch.equal(got[~lora_rows], plain[~lora_rows])


def test_gated_rows_with_adapters_do_not_depend_on_the_other_rows():
    """Each row with its own step table gives the bits it gets in the call of all rows."""
    got, _, _, row_slots, (layer, x, ids, weights, scales, _, slots) = gated_case(
        cpu_experts.ACT_SWIGLU, cpu_experts.MODE_GGUF, False, False)
    keep = set_slots(layer, slots)
    k = ids.shape[1]
    for i in range(len(row_slots)):
        entries, rows = step_table([row_slots[i]])
        alone = layer.run(x[i:i + 1], ids[i:i + 1], weights[i:i + 1], lora=(entries, rows, None)).double()
        assert torch.equal(alone, got[i * k:(i + 1) * k]), f"row {i}"
    del keep


@pytest.mark.parametrize("mode", [cpu_experts.MODE_GGUF, cpu_experts.MODE_NVFP4])
def test_latent_layer_with_adapters_matches_fp64(mode):
    """The latent MoE (clamped squared ReLU, sums per token): the up terms before the activation, the down terms in
    each pick's weighted product; tokens without an adapter keep their bits."""
    experts, tokens, k, clamp, seed = 6, 6, 4, 16.0, 9
    layer = cpu_experts.CpuExpertLayer("Q8_0", "Q8_0", experts, DIM, WIDTH, clamp, mode=mode)
    up, down = {}, {}
    for e in range(experts):
        u = random_rows("Q8_0", WIDTH, DIM, seed + 2 * e)
        d = random_rows("Q8_0", DIM, WIDTH, seed + 2 * e + 1)
        layer.load([e], u, d)
        up[e], down[e] = fp64(u, "Q8_0"), fp64(d, "Q8_0")
    slots = adapters(experts, False, seed)
    keep = set_slots(layer, slots)
    gen = torch.Generator().manual_seed(seed)
    x = (torch.randn(tokens, DIM, generator=gen) * 4.0 / (float(up[0].std()) * DIM**0.5)).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    row_slots = [(3, -1, 0)[t % 3] for t in range(tokens)]
    entries, rows = step_table(row_slots)
    got = layer.run(x, ids, weights, lora=(entries, rows, None)).double()
    plain = layer.run(x, ids, weights).double()
    want = torch.zeros_like(got)
    xd = x.double()
    for i in range(tokens):
        parts = slots.get(row_slots[i], [])
        for j in range(k):
            e = int(ids[i, j])
            v = up[e] @ xd[i]
            dw, cover = terms(parts, e, xd[i], 0, WIDTH)
            if mode == cpu_experts.MODE_GGUF:
                v = v.half().double()
                v = torch.where(cover, (v + dw).half().double(), v)
            else:
                v = v + dw
            h = (torch.relu(clamp * torch.tanh(v / clamp)) ** 2).half().double()
            dd, _ = terms(parts, e, h, 1, DIM)
            want[i] += float(weights[i, j]) * (down[e] @ h + dd)
    lora_rows = torch.tensor([s >= 0 for s in row_slots])
    err = float((got[lora_rows] - want[lora_rows]).norm() / want[lora_rows].norm())
    moved = float((plain[lora_rows] - want[lora_rows]).norm() / want[lora_rows].norm())
    assert err < 1e-4, f"relative error {err:.3e}"
    assert moved > 100 * err, f"the adapters move the rows by {moved:.3e} only"
    assert torch.equal(got[~lora_rows], plain[~lora_rows])
    del keep


def test_slot_parts_outside_the_layer_are_refused():
    """A part whose outputs pass the layer's W1 columns or down rows is refused with a message."""
    layer = cpu_experts.CpuExpertLayer("Q8_0", "Q8_0", 2, DIM, WIDTH, 0.0, act=cpu_experts.ACT_SWIGLU,
                                       gate_type="Q8_0", fused=cpu_experts.FUSED_ROWS, pairs=True)
    a = torch.zeros(2, 4, DIM, dtype=torch.float16)
    bt = torch.zeros(2, 4, WIDTH, dtype=torch.float16)
    with pytest.raises(ValueError, match="do not fit"):
        layer.set_lora_slot(0, [cpu_experts.LoraPart(a.data_ptr(), bt.data_ptr(), 1.0, 0, WIDTH + 1, WIDTH, 4, 0)])
    layer.set_lora_slot(0, [cpu_experts.LoraPart(a.data_ptr(), bt.data_ptr(), 1.0, 0, WIDTH, WIDTH, 4, 0)])
    layer.set_lora_slot(0, [])


def test_host_memory_counts_the_copies_of_the_cpu_expert_layers(tmp_path):
    """The host-memory rule (memory.lora_host_bytes) counts the CPU expert layers' copies of an adapter's routed-expert
    terms (A and B in FP16, every expert) only for those layers, besides the pinned copies of --lora-memory."""
    import json

    from safetensors.torch import save_file
    from test_lora import QWEN, rnd

    from seventy import families, lora, memory

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(QWEN))
    adapter = tmp_path / "experts"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4, "peft_type": "LORA"}))
    tensors, r = {}, 2
    for layer in (1, 3):
        for e in range(4):
            for k, (n_in, n_out) in {"gate": (16, 8), "up": (16, 8), "down": (8, 16)}.items():
                key = f"base_model.model.model.language_model.layers.{layer}.mlp.experts.{e}.{k}_proj"
                tensors[f"{key}.lora_A.weight"] = rnd(r, n_in, seed=e)
                tensors[f"{key}.lora_B.weight"] = rnd(n_out, r, seed=e)
    tensors["base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"] = rnd(r, 16)
    tensors["base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"] = rnd(24, r)
    save_file(tensors, str(adapter / "adapter_model.safetensors"))
    raw = json.loads((model / "config.json").read_text())
    family = families.for_raw(raw)
    layer = 2 * 4 * r * ((16 + 8) + (16 + 8) + (8 + 16))
    assert lora.cpu_expert_bytes(str(adapter), family, raw, frozenset({1})) == layer
    assert lora.cpu_expert_bytes(str(adapter), family, raw, frozenset({1, 3})) == 2 * layer
    assert lora.cpu_expert_bytes(str(adapter), family, raw, frozenset({0, 2})) == 0
    assert memory.lora_host_bytes(str(model), [str(adapter)], None, 2, frozenset({1, 3})) == 2 * layer
    pinned = memory.lora_host_bytes(str(model), [str(adapter)], 1 << 20, 2)
    assert pinned > 0 and memory.lora_host_bytes(str(model), [str(adapter)], 1 << 20, 2, frozenset({3})) == \
        pinned + layer
