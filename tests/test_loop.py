"""Recurrent depth (seventy/model/loop.py): the loop spec of an adapter file, the cache indices of the extra passes,
the low-rank terms on the rows and input columns of seventy's fused projections, and the entry, mixer and LoopCD
math against their formulas."""

import ctypes
import json
import types

import pytest
import torch

from seventy.config import (LOOP_INDEX, LoopSpec, loop_adapter_choice, loop_adapter_experts, loop_adapter_file,
                            loop_spec)
from seventy.model import loop
from seventy.model.layers import ACTIVE_LORA, Linear

TYPES = tuple("full_attention" if i % 4 == 3 else "linear_attention" for i in range(8))


def adapter(tmp_path, core=(2, 6), t_max=4, sub="v3.1/ckpt_200"):
    f = tmp_path / f"{sub}.safetensors"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"")
    f.with_suffix(".json").write_text(json.dumps({"loop_config": {"core_start": core[0], "core_end": core[1]},
                                                  "T_max": t_max}))
    return f


def test_loop_spec_reads_the_adapter_and_numbers_the_visits(tmp_path):
    f = adapter(tmp_path)
    assert loop_adapter_file(tmp_path) == f and loop_adapter_file(f) == f
    assert loop_spec(tmp_path, 1, TYPES) is None
    spec = loop_spec(tmp_path, 3, TYPES)
    assert spec == LoopSpec(core_start=2, core_end=6, passes=3, adapter=str(f))
    with pytest.raises(ValueError):
        loop_spec(tmp_path, 5, TYPES)
    with pytest.raises(ValueError):
        loop_spec(adapter(tmp_path / "big", core=(2, 9)), 2, TYPES)
    assert spec.visit_index(0, 4) == 4 and spec.visit_index(2, 4) == 2 * LOOP_INDEX + 4
    from dataclasses import replace

    from seventy.config import TextConfig

    fields = {k: 1 for k in TextConfig.__dataclass_fields__ if k not in ("layer_types", "loop", "exp")}
    fields.update(mrope_section=(1, 1, 1), eos_token_ids=(1,), tie_word_embeddings=False)
    text = replace(TextConfig(**{**fields, "layer_types": TYPES}), loop=spec)
    assert text.loop_attention_visits == (LOOP_INDEX + 3, 2 * LOOP_INDEX + 3)
    assert text.loop_linear_visits == tuple(p * LOOP_INDEX + i for p in (1, 2) for i in (2, 4, 5))


def fake_linear(rows, cols=None):
    """A Linear whose output stacks rows [(module, r0, r1)] of modules of 12 input columns (cols: a shard of them)."""
    lin = Linear.__new__(Linear)
    lin.cols, lin.row_map, off = cols, [], 0
    for module, r0, r1 in rows:
        lin.row_map.append((module, r0, r1, off))
        off += r1 - r0
    lin.out_features = off
    return lin


def test_low_rank_terms_land_on_their_rows_and_input_columns():
    """A term on the up rows of a fused gate/up projection (a shard of the rows) and one on a row-parallel projection
    (a shard of the input columns), as LoopAdapter._terms builds them, against the full products."""
    torch.manual_seed(0)
    a, b = torch.randn(4, 12), torch.randn(10, 4)
    gate = torch.ones(4) + 0.1 * torch.randn(4)
    layer = type("L", (), {})()
    layer.mlp = type("M", (), {})()
    layer.mlp.gate_up = fake_linear([("p.mlp.gate_proj", 2, 6), ("p.mlp.up_proj", 2, 6)])
    layer.mlp.down = fake_linear([("p.mlp.down_proj", 0, 10)], cols=(3, 9))
    t = {"x.mlp.up_proj.lora_a": a, "x.mlp.up_proj.lora_b": b, "x.mlp.up_proj.pass_delta": (gate - 1)[None],
         "x.mlp.up_proj.rem_delta": torch.zeros(1, 4),
         "x.mlp.down_proj.lora_a": a, "x.mlp.down_proj.lora_b": b}
    terms = loop.LoopAdapter._terms(t, "x", layer, 8.0, (0, 0), "cpu", torch.float32)
    x = torch.randn(3, 12)
    y = torch.zeros(3, 8)
    terms[id(layer.mlp.gate_up)].apply(x, y)
    full = (x @ a.T) @ (b * gate * 2.0).T
    assert torch.allclose(y[:, :4], torch.zeros(3, 4)) and torch.allclose(y[:, 4:], full[:, 2:6], atol=1e-5)
    y = torch.zeros(3, 10)
    terms[id(layer.mlp.down)].apply(x[:, 3:9], y)
    torch.testing.assert_close(y, (x[:, 3:9] @ a[:, 3:9].T) @ (b * 2.0).T)


def test_linear_adds_the_active_terms_only():
    lin = fake_linear([("p.q", 0, 3)])
    lin._product = lambda x, out=None: torch.zeros(x.shape[0], 3)
    group = loop.LoraGroup([loop.LoraTerm(torch.ones(2, 1), [(0, torch.ones(1, 3))])])
    x = torch.ones(1, 2)
    assert lin(x).sum() == 0
    ACTIVE_LORA[id(lin)] = group
    try:
        assert lin(x).tolist() == [[2.0, 2.0, 2.0]]
    finally:
        ACTIVE_LORA.clear()


def test_entry_mixer_and_loop_cd_follow_their_formulas():
    torch.manual_seed(1)
    h, r = 16, 4
    rnd = lambda *s: torch.randn(*s) * 0.3
    t = {"workspace_entry.g_state_base": rnd(h), "workspace_entry.g_mix_base": rnd(h),
         "workspace_entry.g_state_pass": rnd(3, h), "workspace_entry.g_state_rem": rnd(3, h),
         "workspace_entry.g_mix_pass": rnd(3, h), "workspace_entry.g_mix_rem": rnd(3, h),
         "workspace_entry.norm_s.weight": rnd(h) + 1, "workspace_entry.norm_a.weight": rnd(h) + 1,
         "workspace_entry.entry_a": rnd(r, 2 * h), "workspace_entry.entry_b": rnd(h, r),
         "core_steps.0.mixer.gamma": rnd(h), "core_steps.0.mixer.delta_kappa": rnd(h),
         "core_steps.0.mixer.gamma_pass": rnd(3, h), "core_steps.0.mixer.gamma_rem": rnd(3, h),
         "core_steps.0.mixer.dkappa_pass": rnd(3, h), "core_steps.0.mixer.dkappa_rem": rnd(3, h),
         "core_steps.0.mixer.norm.weight": rnd(h) + 1, "core_steps.0.mixer.mix_a": rnd(r, h),
         "core_steps.0.mixer.mix_b": rnd(h, r)}
    a, s, x = rnd(2, h) * 3, rnd(2, h) * 3, rnd(2, h) * 3
    norm = lambda v, w: v / torch.sqrt((v * v).mean(-1, keepdim=True) + 1e-5) * w
    rms = lambda v: torch.sqrt((v * v).mean(-1, keepdim=True) + 1e-6)
    e = "workspace_entry."
    gs = torch.tanh(t[e + "g_state_base"] + t[e + "g_state_pass"][1] + t[e + "g_state_rem"][0])
    gm = t[e + "g_mix_base"] + t[e + "g_mix_pass"][1] + t[e + "g_mix_rem"][0]
    ns, na = norm(s, t[e + "norm_s.weight"]), norm(a, t[e + "norm_a.weight"])
    delta = torch.cat((ns, na), -1) @ t[e + "entry_a"].T @ t[e + "entry_b"].T
    want = a + gs * (ns * rms(a) / rms(ns) - a) + gm * delta
    torch.testing.assert_close(loop.Entry(t, 1, 0, "cpu", {})(a, s), want, rtol=1e-5, atol=1e-5)
    m = "core_steps.0.mixer."
    g = t[m + "gamma"] + t[m + "gamma_pass"][2] + t[m + "gamma_rem"][1]
    k = t[m + "delta_kappa"] + t[m + "dkappa_pass"][2] + t[m + "dkappa_rem"][1]
    want = x + k * x + g * (norm(s, t[m + "norm.weight"]) @ t[m + "mix_a"].T @ t[m + "mix_b"].T)
    torch.testing.assert_close(loop.Mixer(t, 0, 2, 1, "cpu", {})(x, s), want, rtol=1e-5, atol=1e-5)
    hcd = x + 0.15 * (x - s)
    torch.testing.assert_close(loop.loop_cd(x, s, 0.15), hcd * rms(x) / rms(hcd))


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 5, 40])
def test_lora_group_on_the_gpu_matches_the_products(rows):
    """LoraGroup on the GPU (k-split product for u, one lora_add launch for all terms) against FP32 products: two
    terms of one projection, one of them on two row ranges."""
    from seventy.ops import kernels_available

    if not (torch.cuda.is_available() and kernels_available()):
        pytest.skip("needs a CUDA GPU and the kernel library")
    torch.manual_seed(rows)
    k = 512
    a1, a2 = (torch.randn(k, 16) * 0.05).half().cuda(), (torch.randn(k, 16) * 0.05).half().cuda()
    b1, b2, b3 = ((torch.randn(16, n) * 0.05).half().cuda() for n in (96, 40, 64))
    group = loop.LoraGroup([loop.LoraTerm(a1, [(0, b1), (200, b2)]), loop.LoraTerm(a2, [(100, b3)])])
    assert group.dense is not None and group.launches is not None
    x = torch.randn(rows, k).half().cuda()
    y = torch.randn(rows, 300).half().cuda()
    want = y.float().clone()
    u1, u2 = x.float() @ a1.float(), x.float() @ a2.float()
    want[:, :96] += u1 @ b1.float()
    want[:, 200:240] += u1 @ b2.float()
    want[:, 100:164] += u2 @ b3.float()
    group.apply(x, y)
    torch.testing.assert_close(y.float(), want, rtol=2e-3, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [3, 17])
def test_lora_group_splits_its_parts_into_launches_of_eight(rows):
    """Ten parts (ranks 16 and 32, or 256 and 64) take two lora_add launches; a rank that is not a multiple of 16
    takes the cuBLAS path. All match FP32 products."""
    from seventy.ops import kernels, kernels_available

    if not (torch.cuda.is_available() and kernels_available()):
        pytest.skip("needs a CUDA GPU and the kernel library")
    torch.manual_seed(rows)
    k, width = 256, 10 * 48
    x = torch.randn(rows, k).half().cuda()
    for ranks in ((16, 32), (16, 8), (256, 64)):
        a = [(torch.randn(k, r) * 0.05).half().cuda() for r in ranks]
        bs = [[(torch.randn(r, 48) * 0.05).half().cuda() for _ in range(5)] for r in ranks]
        terms = [loop.LoraTerm(a[i], [(48 * (5 * i + j), bs[i][j]) for j in range(5)]) for i in range(2)]
        group = loop.LoraGroup(terms)
        assert (group.launches is not None) == (ranks != (16, 8))
        if group.launches is not None:
            assert [p.count for p in group.launches] == [kernels.LORA_PARTS, 2]
        y = torch.randn(rows, width).half().cuda()
        want = y.float().clone()
        for i in range(2):
            u = x.float() @ a[i].float()
            for j in range(5):
                want[:, 48 * (5 * i + j) : 48 * (5 * i + j + 1)] += u @ bs[i][j].float()
        group.apply(x, y)
        torch.testing.assert_close(y.float(), want, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("slices,r,n", [(16, 256, 12), (4, 64, 40), (4, 192, 16), (1, 48, 70), (1, 16, 64)])
def test_lora_lane_order_puts_each_rank_where_the_kernel_reads_it(slices, r, n):
    """kernels.lora_pack: rank s L + 4 q + i of column pair (32 / KS) g + c at [g, q, c, s, i] (L = r / KS), zeros past
    the last column pair, and lora_unpack gives b back."""
    from seventy.ops import kernels

    b = torch.arange(r * n, dtype=torch.float32).view(r, n).half()
    packed = kernels.lora_pack(b, slices)
    per, length = 32 // slices, r // slices
    groups = -(-(n // 2) // per)
    assert packed.shape == (groups, length // 4, per, slices, 4, 2)
    for g in range(groups):
        for q in range(length // 4):
            for c in range(per):
                for s in range(slices):
                    for i in range(4):
                        pair, j = per * g + c, s * length + 4 * q + i
                        want = b[j, 2 * pair : 2 * pair + 2] if pair < n // 2 else torch.zeros(2).half()
                        assert torch.equal(packed[g, q, c, s, i], want), (g, q, c, s, i)
    assert torch.equal(kernels.lora_unpack(packed, slices, r, n), b)


@pytest.mark.gpu
@pytest.mark.parametrize("ranks,widths", [((256, 256, 256, 256), (8192, 4096, 32, 32)), ((64, 64), (512, 2048)),
                                          ((256, 64), (40, 96)), ((128, 192), (64, 1000)), ((16, 48, 32), (40, 6, 70))])
def test_lora_lanes_keep_the_bits_of_the_rank_order_kernel(ranks, widths):
    """seventy_lora_add_lanes (b in lane order) gives the bits of seventy_lora_add (b in rank order) for KS 16, 4 and 1
    at 1 to 64 rows; a u that is not 16-byte aligned takes seventy_lora_add; the cuBLAS path of LoraParts.addmm gives
    the bits of addmm on b."""
    from seventy.ops import kernels, kernels_available

    if not (torch.cuda.is_available() and kernels_available()):
        pytest.skip("needs a CUDA GPU and the kernel library")
    g = torch.Generator(device="cuda").manual_seed(sum(ranks))
    bs = [(torch.randn(r, n, device="cuda", generator=g) * 0.05).half() for r, n in zip(ranks, widths)]
    cols, col = [], 2
    for n in widths:
        cols.append(col)
        col += n + 4
    width, rank = col, sum(ranks)
    r0s = [sum(ranks[:i]) for i in range(len(ranks))]
    parts = kernels.LoraParts([(c, r0, b) for c, r0, b in zip(cols, r0s, bs)])
    assert parts.slices == (16 if all(r % 256 == 0 for r in ranks) else 4 if all(r % 64 == 0 for r in ranks) else 1)
    ptrs = (ctypes.c_void_p * len(bs))(*[b.data_ptr() for b in bs])
    for rows in (1, 2, 5, 8, 9, 17, 32, 40, 64):
        y0 = torch.randn(rows, width, device="cuda", generator=g).half()
        u = torch.randn(rows, rank, device="cuda", generator=g).half()
        want = y0.clone()
        kernels.check("lora_add", kernels.lib().seventy_lora_add(
            want.data_ptr(), want.stride(0), u.data_ptr(), u.stride(0), ctypes.addressof(ptrs),
            ctypes.addressof(parts.cols), ctypes.addressof(parts.ns), ctypes.addressof(parts.r0s),
            ctypes.addressof(parts.rs), parts.count, rows, kernels._stream(u)))
        got = y0.clone()
        kernels.lora_add(got, u, parts)
        assert torch.equal(got, want), rows
        wide = torch.zeros(rows, rank + 1, dtype=torch.float16, device="cuda")
        wide[:, 1:] = u
        odd = y0.clone()
        kernels.lora_add(odd, wide[:, 1:], parts)
        assert torch.equal(odd, want), rows
    u = torch.randn(70, rank, device="cuda", generator=g).half()
    y0 = torch.randn(70, width, device="cuda", generator=g).half()
    want, got = y0.clone(), y0.clone()
    for c, r0, b in zip(cols, r0s, bs):
        want[:, c : c + b.shape[1]].addmm_(u[:, r0 : r0 + b.shape[0]], b)
    parts.addmm(got, u)
    assert torch.equal(got, want)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("rows", [3, 70])
def test_mixer_pass_matches_the_mixers_and_the_norm(rows, device):
    """MixerPass (all deltas of a pass from one product, then mix with the layer's input norm) against each Mixer and
    an RMS norm, on the CPU and on the GPU; 70 rows take the per-mixer product."""
    torch.manual_seed(rows)
    dim, rank, layers = 64, 8, 3
    t = {}
    for i in range(layers):
        p = f"core_steps.{i}.mixer."
        t[p + "gamma"], t[p + "delta_kappa"] = torch.randn(dim) * 0.1, torch.randn(dim) * 0.1
        t[p + "gamma_pass"], t[p + "gamma_rem"] = torch.randn(3, dim) * 0.1, torch.randn(3, dim) * 0.1
        t[p + "dkappa_pass"], t[p + "dkappa_rem"] = torch.randn(3, dim) * 0.1, torch.randn(3, dim) * 0.1
        t[p + "norm.weight"] = 1 + torch.randn(dim) * 0.1
        t[p + "mix_a"], t[p + "mix_b"] = torch.randn(rank, dim) * 0.1, torch.randn(dim, rank) * 0.1
    mixers = [loop.Mixer(t, i, 1, 0, device, {}) for i in range(layers)]
    mp = loop.MixerPass(mixers, {})
    m = torch.randn(rows, dim, device=device).half()
    x = torch.randn(rows, dim, device=device).half()
    state = mp.prepare(m)
    assert state.dim() == (3 if rows <= loop.MIX_ROWS else 2)
    weight = (1 + torch.randn(dim) * 0.1).to(device)
    for j in range(layers):
        normed, s = mp.mix(j, x, state, weight, 1e-6)
        want_s = mixers[j](x, m)
        torch.testing.assert_close(s.float(), want_s.float(), rtol=2e-3, atol=2e-3)
        sf = want_s.float()
        want = sf * torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * weight
        torch.testing.assert_close(normed.float(), want, rtol=4e-3, atol=4e-3)


def test_prompt_steps_run_the_loop_math_in_pieces(monkeypatch):
    """Steps of more than CHUNK_ROWS rows run the entry, the mixers and LoopCD in pieces with the same results."""
    torch.manual_seed(3)
    dim, rank, layers, rows = 64, 8, 2, 23
    t = {"workspace_entry.g_state_base": torch.randn(dim), "workspace_entry.g_mix_base": torch.randn(dim) * 0.1,
         "workspace_entry.norm_s.weight": 1 + torch.randn(dim) * 0.1,
         "workspace_entry.norm_a.weight": 1 + torch.randn(dim) * 0.1,
         "workspace_entry.entry_a": torch.randn(rank, 2 * dim) * 0.1, "workspace_entry.entry_b": torch.randn(dim, rank)}
    for i in range(layers):
        p = f"core_steps.{i}.mixer."
        t[p + "gamma"], t[p + "delta_kappa"] = torch.randn(dim) * 0.1, torch.randn(dim) * 0.1
        t[p + "norm.weight"] = 1 + torch.randn(dim) * 0.1
        t[p + "mix_a"], t[p + "mix_b"] = torch.randn(rank, dim) * 0.1, torch.randn(dim, rank) * 0.1
    entry = loop.Entry(t, 0, 0, "cpu", {})
    mp = loop.MixerPass([loop.Mixer(t, i, 0, 0, "cpu", {}) for i in range(layers)], {})
    a, s, x = (torch.randn(rows, dim).half() for _ in range(3))
    w = 1 + torch.randn(dim) * 0.1

    def run():
        state = mp.prepare(s)
        return [entry(a, s), loop.loop_cd(a, s, 0.15), *mp.mix(1, x, state, w, 1e-6)]

    monkeypatch.setattr(loop, "MIX_ROWS", 4)
    whole = run()
    monkeypatch.setattr(loop, "CHUNK_ROWS", 5)
    for got, want in zip(run(), whole):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def gdn_text(hidden: int, spec, **more) -> types.SimpleNamespace:
    """The text configuration fields that memory's loop rules read, for a model of the 8 layers of TYPES (Gated
    DeltaNet convolution of 96 channels and 4 taps, 2 value heads of 16)."""
    linear = tuple(i for i, t in enumerate(TYPES) if t == "linear_attention")
    return types.SimpleNamespace(hidden_size=hidden, loop=spec, num_layers=len(TYPES), linear_layers=linear,
                                 conv_dim=96, conv_kernel=4, gdn_v_heads=2, gdn_v_dim=16, **more)


def visit_bytes(core: tuple[int, int], passes: int) -> int:
    """The stacked Gated DeltaNet parameters of the layer visits of gdn_text's model (FP32): convolution weights,
    A_log, dt_bias and norm weight of each visit."""
    linear = [i for i, t in enumerate(TYPES) if t == "linear_attention"]
    visits = len(linear) + (passes - 1) * sum(core[0] <= i < core[1] for i in linear)
    return visits * (96 * 4 + 2 + 2 + 16) * 4


def test_memory_counts_the_adapter_and_its_prompt_step(tmp_path):
    """memory.loop_adapter_bytes counts what model/loop.py keeps on the GPU, as starts of Qwen4-35B-A3B and
    Qwen3.8-27B measured (within PyTorch's rounding of each allocation to 512 bytes): the entry's matrices and norm
    weights once and its two gates for each extra pass, the mixers once and their two gate rows for each extra pass
    (FP32); the low-rank terms in FP16 with the core B for each extra pass, the A once with its copy for the dense
    GEMM (ranks padded to 32, a counter for each 32); the coda's terms of the coda_lora_layers that the JSON names;
    and the Gated DeltaNet parameters of the layer visits stacked once more. Tensors that the loader does not read
    (other names, pass deltas) count for nothing. memory.loop_activation_bytes: four FP16 streams, the mixer product,
    one piece of FP32 temporaries."""
    from safetensors.torch import save_file

    from seventy import memory

    hidden, rank, core, passes = 64, 8, (2, 6), 3
    f = tmp_path / "ckpt.safetensors"
    save_file({"workspace_entry.entry_a": torch.zeros(rank, 2 * hidden),
               "workspace_entry.entry_b": torch.zeros(hidden, rank),
               "workspace_entry.norm_s.weight": torch.zeros(hidden),
               "workspace_entry.norm_a.weight": torch.zeros(hidden),
               "workspace_entry.g_state_pass": torch.zeros(7, hidden),
               "core_steps.0.mixer.mix_a": torch.zeros(rank, hidden),
               "core_steps.0.mixer.mix_b": torch.zeros(hidden, rank),
               "core_steps.0.mixer.gamma": torch.zeros(hidden),
               "core_steps.0.layer.mlp.up_proj.lora_a": torch.zeros(4, hidden),
               "core_steps.0.layer.mlp.up_proj.lora_b": torch.zeros(3 * hidden, 4),
               "core_steps.0.layer.mlp.up_proj.pass_delta": torch.zeros(7, 4),
               "coda.0.mlp.up_proj.lora_a": torch.zeros(4, hidden),
               "coda.0.mlp.up_proj.lora_b": torch.zeros(3 * hidden, 4),
               "coda.1.mlp.up_proj.lora_a": torch.zeros(4, hidden),
               "coda.1.mlp.up_proj.lora_b": torch.zeros(3 * hidden, 4),
               "coda_steps.0.layer.mlp.up_proj.lora_a": torch.zeros(4, hidden),
               "coda_steps.0.layer.mlp.up_proj.lora_b": torch.zeros(3 * hidden, 4)}, str(f))
    f.with_suffix(".json").write_text(json.dumps({"T_max": 4, "loop_config": {
        "core_start": core[0], "core_end": core[1], "coda_lora_layers": 1}}))
    cfg = types.SimpleNamespace(text=gdn_text(hidden, LoopSpec(*core, passes, str(f))))
    extra = passes - 1
    entry = (rank * 2 * hidden + hidden * rank + 2 * hidden) * 4 + extra * 2 * hidden * 4
    mixers = (2 * rank * hidden + extra * 2 * hidden) * 4
    a = hidden * 4 * 2 + 32 * hidden * 2 + 4
    b = 3 * hidden * 4 * 2
    assert memory.loop_adapter_bytes(cfg) == (entry + mixers + (a + extra * b) + (a + b)
                                              + visit_bytes(core, passes))
    rows = 3000
    want = rows * (hidden * 8 + rank * 4) + loop.CHUNK_ROWS * hidden * 32
    assert memory.loop_activation_bytes(cfg, rows) == want and memory.loop_gate_bytes(cfg, rows) == 0
    none = types.SimpleNamespace(text=types.SimpleNamespace(hidden_size=hidden, loop=None))
    assert memory.loop_adapter_bytes(none) == 0 and memory.loop_activation_bytes(none, rows) == 0


class _Opens:
    """An object whose unpickling opens (and so makes) a file: a torch file with it must not run it."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return open, (self.path, "w")


def loopus_adapter(folder, hidden=64, hc=4, bottleneck=16, rank=16, core=(2, 5), extra: dict | None = None):
    """A small LoopUS adapter as the reference's training script saves it: adapter_config.json, and loopus_adapter.pt
    with {"config", "state_dict", "meta"} (one gate weight in BF16). Core layers core[0] .. core[1] - 1; low-rank
    terms on the core layers, and on layers 1 and 5 outside it, on a module that the loader does not use, and an A
    without its B."""
    from collections import OrderedDict

    folder.mkdir(parents=True, exist_ok=True)
    w = hidden * hc
    sd = OrderedDict({"step_embed.weight": torch.zeros(4, w)})
    for g in ("in_gate", "out_gate"):
        sd.update({f"{g}.norm_a.weight": torch.ones(w), f"{g}.norm_b.weight": torch.ones(w),
                   f"{g}.fc1.weight": torch.zeros(bottleneck, 2 * w, dtype=torch.bfloat16 if g == "in_gate" else None),
                   f"{g}.fc1.bias": torch.zeros(bottleneck), f"{g}.fc2.weight": torch.zeros(w, bottleneck),
                   f"{g}.fc2.bias": torch.zeros(w)})
    for i in (1, 2, 3, 4, 5):
        p = f"base.model.layers.{i}"
        sd.update({f"{p}.self_attn.q_proj.lora_A": torch.ones(rank, hidden),
                   f"{p}.self_attn.q_proj.lora_B": torch.ones(2 * hidden, rank),
                   f"{p}.self_attn.k_proj.lora_A": torch.ones(rank, hidden),
                   f"{p}.self_attn.k_proj.lora_B": torch.ones(hidden // 2, rank),
                   f"{p}.linear_attn.out_proj.lora_A": torch.ones(rank, 96),
                   f"{p}.linear_attn.out_proj.lora_B": torch.ones(hidden, rank),
                   f"{p}.mlp.gate.lora_A": torch.ones(rank, hidden), f"{p}.mlp.gate.lora_B": torch.ones(8, rank),
                   f"{p}.mlp.experts.gate_up_proj.lora_A": torch.ones(rank, hidden),
                   f"{p}.mlp.experts.gate_up_proj.lora_B": torch.ones(hidden, rank),
                   f"{p}.mlp.shared_expert.up_proj.lora_A": torch.ones(rank, hidden)})
    (folder / "adapter_config.json").write_text(json.dumps({
        "hidden_size": hidden, "hc_count": hc, "hc_hidden_size": w, "loop_start": core[0], "loop_end": core[1] - 1,
        "recommended_k": 3, "max_loops": 4, "gate_bottleneck": bottleneck, "lora_r": rank, "lora_alpha": 32.0,
        "share_lora_k1": True}))
    f = folder / "loopus_adapter.pt"
    torch.save({"config": {"lora_r": rank}, "state_dict": sd, "meta": {"step": 1}, **(extra or {})}, str(f))
    return f


def test_memory_counts_a_loopus_adapter_as_its_loader_holds_it(tmp_path):
    """A LoopUS adapter (loopus_adapter.pt, a torch.save file) is sized from its tensors' shapes as
    LoopAdapter._loopus loads it, whatever the dtype in the file: the step embeddings and both gates in FP32, the
    low-rank terms of the core layers once for all passes (FP16; the A of each projection joined, with its copy for
    the dense GEMM when its input columns are a multiple of 64), a router's terms in FP32; terms outside the core, on
    other modules or without their B count for nothing. Qwen4-35B-A3B NVFP4 on one GPU with
    yhfgyyf/loop-Qwen4-35B-A3B-FP8 (3 passes) held 132,920,320 bytes more than without it: this rule and the stacked
    Gated DeltaNet visits give 132,887,312. Before, the weights check read the file as safetensors and every start
    with a LoopUS adapter stopped. The prompt step: two FP32 copies of the streams beside the layers, and between
    layers a gate's FP32 values (memory.loop_gate_bytes)."""
    from seventy import memory

    hidden, hc, bottleneck, rank, core, passes = 64, 4, 16, 16, (2, 5), 3
    f = loopus_adapter(tmp_path / "loopus", hidden, hc, bottleneck, rank, core)
    assert loop_adapter_file(f.parent) == f
    w = hidden * hc
    cfg = types.SimpleNamespace(text=gdn_text(hidden, LoopSpec(*core, passes, str(f)),
                                              exp=types.SimpleNamespace(hc_count=hc)))
    fp32 = (4 * w + 2 * (2 * w + bottleneck * 2 * w + bottleneck + w * bottleneck + w)) * 4
    qkv = hidden * 2 * rank * 2 + 32 * hidden * 2 + 4 + (2 * hidden + hidden // 2) * rank * 2
    out = 96 * rank * 2 + hidden * rank * 2
    router = (rank * hidden + 8 * rank) * 4
    layers = core[1] - core[0]
    assert memory.loop_adapter_bytes(cfg) == fp32 + layers * (qkv + out + router) + visit_bytes(core, passes)
    rows = 3000
    assert memory.loop_activation_bytes(cfg, rows) == rows * 2 * w * 4
    assert memory.loop_gate_bytes(cfg, rows) == rows * (2 * w * 4 + (4 * w + bottleneck) * 4)


def test_a_loopus_adapter_that_cannot_be_read_names_the_file_and_runs_no_code(tmp_path):
    """A loopus_adapter.pt that holds an object other than tensors and plain values (here one whose unpickling would
    make a file), or that is no torch file, is an UnreadableFile that names the file; nothing in it runs."""
    from seventy import memory

    marker = tmp_path / "ran"
    bad = loopus_adapter(tmp_path / "code", extra={"x": _Opens(marker)})
    cfg = types.SimpleNamespace(text=gdn_text(64, LoopSpec(2, 5, 3, str(bad)), exp=types.SimpleNamespace(hc_count=4)))
    for fn in (memory.loop_adapter_bytes, lambda c: memory.loop_activation_bytes(c, 16),
               lambda c: memory.loop_gate_bytes(c, 16)):
        with pytest.raises(memory.UnreadableFile, match="loopus_adapter.pt cannot be read"):
            fn(cfg)
    assert not marker.exists()
    bad.write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00{not a torch file}")
    with pytest.raises(memory.UnreadableFile, match="loopus_adapter.pt cannot be read"):
        memory.loop_adapter_bytes(cfg)


def test_a_download_takes_one_adapter_file_with_its_json():
    """loop_adapter_choice: the first of LOOP_ADAPTER_FILES that the repository has with its JSON file."""
    both = ["README.md", "ckpt_final.safetensors", "ckpt_final.json", "v3.1/ckpt_200.safetensors", "v3.1/ckpt_200.json"]
    assert loop_adapter_choice(both) == ("v3.1/ckpt_200.safetensors", "v3.1/ckpt_200.json")
    assert loop_adapter_choice(both[:3] + both[3:4]) == ("ckpt_final.safetensors", "ckpt_final.json")
    assert loop_adapter_choice(["ckpt_final.safetensors"]) is None
    peft = ["adapter_model.safetensors", "adapter_config.json", "train_meta.json", "router_weights.safetensors"]
    assert loop_adapter_choice(peft + ["gates.txt"]) == tuple(peft)
    assert loop_adapter_choice(peft[:3]) is None


def test_grouped_entry_and_mixers_follow_the_version_3_formulas():
    """With hc_count 4 and a version 3 adapter (LoopMath.of): the entry and the mixers norm each stream (eps 1e-6,
    the stored weight), s_hat = RMSNorm(s) rms(anchor) per stream, against the formulas of loopedqwen-next's
    PreFoldedFourStreamEntry and PreFoldedGroupedCrossPassMixer."""
    torch.manual_seed(5)
    hc, d, rank, rows = 4, 16, 8, 6
    w = hc * d
    meta = {"version": 3, "loop_config": {"hc_count": hc}}
    math = loop.LoopMath.of(meta)
    assert (math.groups, math.norm_eps, math.s_hat) == (hc, 1e-6, "mul_ref_rms")
    t = {"workspace_entry.g_state_base": torch.randn(w), "workspace_entry.g_mix_base": torch.randn(w) * 0.1,
         "workspace_entry.norm_s.weight": 1 + torch.randn(w) * 0.1,
         "workspace_entry.norm_a.weight": 1 + torch.randn(w) * 0.1,
         "workspace_entry.entry_a": torch.randn(rank, 2 * w) * 0.1, "workspace_entry.entry_b": torch.randn(w, rank),
         "core_steps.0.mixer.gamma": torch.randn(w) * 0.1, "core_steps.0.mixer.delta_kappa": torch.randn(w) * 0.1,
         "core_steps.0.mixer.norm.weight": 1 + torch.randn(w) * 0.1,
         "core_steps.0.mixer.mix_a": torch.randn(rank, w) * 0.1, "core_steps.0.mixer.mix_b": torch.randn(w, rank)}
    a, s, x = (torch.randn(rows, w) for _ in range(3))

    def norm(v, weight):
        v4 = v.reshape(rows, hc, d)
        return (v4 * torch.rsqrt(v4.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * weight.reshape(hc, d)).reshape(rows, w)

    ns, na = norm(s, t["workspace_entry.norm_s.weight"]), norm(a, t["workspace_entry.norm_a.weight"])
    s_hat = (ns.reshape(rows, hc, d) * torch.sqrt(a.reshape(rows, hc, d).pow(2).mean(dim=-1, keepdim=True) + 1e-6))
    delta = (torch.cat((ns, na), dim=-1) @ t["workspace_entry.entry_a"].T) @ t["workspace_entry.entry_b"].T
    want = a + torch.tanh(t["workspace_entry.g_state_base"]) * (s_hat.reshape(rows, w) - a)
    want = want + t["workspace_entry.g_mix_base"] * delta
    got = loop.Entry(t, 0, 0, "cpu", {}, math)(a, s)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    p = "core_steps.0.mixer."
    mdelta = (norm(s, t[p + "norm.weight"]) @ t[p + "mix_a"].T) @ t[p + "mix_b"].T
    want = x + t[p + "delta_kappa"] * x + t[p + "gamma"] * mdelta
    mp = loop.MixerPass([loop.Mixer(t, 0, 0, 0, "cpu", {}, math)], {})
    torch.testing.assert_close(mp.stream(0, x, mp.prepare(s)), want, rtol=1e-5, atol=1e-5)
    assert loop.LoopMath.of({"loop_config": {"core_start": 24}}) == loop.LoopMath()


def test_delta_rms_match_and_mixers_on_some_core_layers():
    """sliderforthewin/Looped-Qwen4-35B-A3B (s_hat_mode rms_match, delta_rms_match, mixers on some core layers only):
    the gates gm, gamma and kappa go through tanh and each delta takes the RMS of its stream per group, against the
    formulas of loopedqwen-next's FourStreamWorkspaceEntry and GroupedCrossPassMixer; a core layer without mixer
    tensors leaves its stream as it is; a low-rank term whose B is all zeros is not built."""
    torch.manual_seed(6)
    hc, d, rank, rows = 4, 16, 8, 5
    w = hc * d
    meta = {"version": 3, "loop_config": {"hc_count": hc, "s_hat_mode": "rms_match", "delta_rms_match": True}}
    math = loop.LoopMath.of(meta)
    assert (math.groups, math.s_hat, math.delta_rms) == (hc, "rms_match", True)
    t = {"workspace_entry.g_state_base": torch.randn(w), "workspace_entry.g_mix_base": torch.randn(w),
         "workspace_entry.norm_s.weight": 1 + torch.randn(w) * 0.1,
         "workspace_entry.norm_a.weight": 1 + torch.randn(w) * 0.1,
         "workspace_entry.entry_a": torch.randn(rank, 2 * w) * 0.1, "workspace_entry.entry_b": torch.randn(w, rank),
         "core_steps.1.mixer.gamma": torch.randn(w), "core_steps.1.mixer.delta_kappa": torch.randn(w),
         "core_steps.1.mixer.norm.weight": 1 + torch.randn(w) * 0.1,
         "core_steps.1.mixer.mix_a": torch.randn(rank, w) * 0.1, "core_steps.1.mixer.mix_b": torch.randn(w, rank)}
    a, s, x = (torch.randn(rows, w) * 3 for _ in range(3))

    def g4(v):
        return v.reshape(rows, hc, d)

    def norm(v, weight):
        return (g4(v) * torch.rsqrt(g4(v).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                * weight.reshape(hc, d)).reshape(rows, w)

    def rms_match(src, ref):
        r = lambda v: torch.sqrt(g4(v).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (g4(src) * (r(ref) / r(src))).reshape(rows, w)

    ns, na = norm(s, t["workspace_entry.norm_s.weight"]), norm(a, t["workspace_entry.norm_a.weight"])
    delta = (torch.cat((ns, na), dim=-1) @ t["workspace_entry.entry_a"].T) @ t["workspace_entry.entry_b"].T
    want = a + torch.tanh(t["workspace_entry.g_state_base"]) * (rms_match(ns, a) - a)
    want = want + torch.tanh(t["workspace_entry.g_mix_base"]) * rms_match(delta, a)
    torch.testing.assert_close(loop.Entry(t, 0, 0, "cpu", {}, math)(a, s), want, rtol=1e-5, atol=1e-5)
    p = "core_steps.1.mixer."
    mdelta = (norm(s, t[p + "norm.weight"]) @ t[p + "mix_a"].T) @ t[p + "mix_b"].T
    want = x + torch.tanh(t[p + "delta_kappa"]) * x + torch.tanh(t[p + "gamma"]) * rms_match(mdelta, x)
    mp = loop.MixerPass([None, loop.Mixer(t, 1, 0, 0, "cpu", {}, math), None], {})
    state = mp.prepare(s)
    torch.testing.assert_close(mp.stream(1, x, state), want, rtol=1e-5, atol=1e-5)
    assert mp.stream(0, x, state) is x and mp.stream(2, x, state) is x
    layer = types.SimpleNamespace(mlp=types.SimpleNamespace(router=torch.zeros(8, w)))
    terms = {"core_steps.0.layer.mlp.gate.lora_a": torch.randn(4, w),
             "core_steps.0.layer.mlp.gate.lora_b": torch.zeros(8, 4)}
    assert loop.LoopAdapter._terms(terms, "core_steps.0.layer", layer, 32.0, None, "cpu", torch.float16) == {}
    terms["core_steps.0.layer.mlp.gate.lora_b"] = torch.randn(8, 4)
    assert loop.LoopAdapter._terms(terms, "core_steps.0.layer", layer, 32.0, None, "cpu", torch.float16)


def test_gguf_output_projection_terms_take_the_tiled_column_order():
    """A low-rank term on a GGUF Gated DeltaNet output projection: its input arrives tile-major
    (GatedDeltaNetLayer._owned: value head r of key group g at r * groups + g), so A's columns follow (tiled_columns)
    and the product is the same."""
    torch.manual_seed(7)
    per, groups, dv, rank = 3, 2, 4, 5
    x = torch.randn(2, per * groups * dv)
    a = torch.randn(rank, per * groups * dv)
    tiled = x.reshape(2, groups, per, dv).transpose(1, 2).reshape(2, -1)
    torch.testing.assert_close(tiled @ a[:, loop.tiled_columns(per, groups, dv)].T, x @ a.T)


def test_the_router_size_of_an_adapter_is_read_from_its_header(tmp_path):
    """loop_adapter_experts: the rows of a router term's B (None without router terms), which load_config checks
    against the model's routed experts."""
    from safetensors.torch import save_file

    f = tmp_path / "ckpt_final.safetensors"
    save_file({"core_steps.0.layer.mlp.gate.lora_b": torch.zeros(8, 4), "workspace_entry.entry_b": torch.zeros(6, 2)},
              str(f))
    assert loop_adapter_experts(f) == 8
    g = tmp_path / "plain.safetensors"
    save_file({"workspace_entry.entry_b": torch.zeros(6, 2)}, str(g))
    assert loop_adapter_experts(g) is None


def test_loopus_gates_entry_and_exit():
    """LoopUS (seventy.model.loop.SelectiveGate, GatedEntry, GatedExit) against the formulas of its reference: per
    stream RMS norms (eps 1e-6) of a and b, side by side, fc1, SiLU, fc2, sigmoid; entry a + g (m - a) + step, exit
    m + g (u - m)."""
    from seventy.model.loop import GatedEntry, GatedExit, SelectiveGate

    g = torch.Generator().manual_seed(3)
    hc, hidden, bott, rows = 4, 32, 16, 5
    w = hc * hidden
    t = {f"x.{k}": v for k, v in {
        "norm_a.weight": torch.rand(w, generator=g) + 0.5, "norm_b.weight": torch.rand(w, generator=g) + 0.5,
        "fc1.weight": torch.randn(bott, 2 * w, generator=g) * 0.1, "fc1.bias": torch.randn(bott, generator=g),
        "fc2.weight": torch.randn(w, bott, generator=g) * 0.1, "fc2.bias": torch.randn(w, generator=g)}.items()}
    gate = SelectiveGate(t, "x", hidden, "cpu")
    a, b = torch.randn(rows, w, generator=g) * 3, torch.randn(rows, w, generator=g)

    def norm(v, wt):
        s = v.view(rows, hc, hidden).double()
        return (s / torch.sqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(rows, w) * wt.double()

    x = torch.cat((norm(a, t["x.norm_a.weight"]), norm(b, t["x.norm_b.weight"])), dim=-1)
    h = torch.nn.functional.silu(x @ t["x.fc1.weight"].double().T + t["x.fc1.bias"].double())
    want = torch.sigmoid(h @ t["x.fc2.weight"].double().T + t["x.fc2.bias"].double())
    torch.testing.assert_close(gate(a, b).double(), want, rtol=1e-5, atol=1e-6)
    step = torch.randn(w, generator=g)
    torch.testing.assert_close(GatedEntry(gate, step)(a, b), a + gate(a, b) * (b - a) + step)
    torch.testing.assert_close(GatedExit(gate)(a, b), a + gate(a, b) * (b - a))
