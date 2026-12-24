"""FP8 E4M3 routed experts without an FP16 copy (moe.Fp8Experts, csrc/moe_fp8.cu): Hugging Face block FP8 (one
scale per 128 x 128 block, weight_scale_inv, as Qwen4-35B-A3B-FP8 stores its experts) and FP8 with one scale per row.

The values pack as seventy_dense_gemm_fp8 packs a weight; decode and verify steps (slots of 8 pairs) and prompt steps
(slots of 16 pairs) multiply the exact E4M3 values on the tensor cores with FP32 sums and the block scales applied in
FP32 per 64-k step. With FP8_PREFILL "dequant" prompt steps dequantize each expert to FP16(FP32(e4m3) * scale), the
values of the FP16 copy, and give the bits of the FP16 copy. Rows do not depend on the other rows of a step, and
experts read through pointer tables (expert offload) give the same bits."""

from types import SimpleNamespace

import pytest
import torch

from seventy.checkpoint import Checkpoint
from seventy.model import moe
from seventy.ops import kernels
from seventy.parallel import Parallel

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

HIDDEN, WIDTH, SHARED, EXPERTS, TOP_K, BLOCK = 512, 256, 128, 16, 4, 128
CFG = SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, shared_expert_intermediate_size=SHARED,
                      moe_intermediate_size=WIDTH, norm_topk_prob=True, hidden_size=HIDDEN, exp=None, family="qwen",
                      num_layers=2)
PREFIXES = ["layers.0.mlp", "layers.1.mlp"]


def _e4m3(shape, g: torch.Generator) -> torch.Tensor:
    """Random E4M3 values (no NaN codes) as float8_e4m3fn."""
    codes = torch.randint(0, 256, shape, generator=g, dtype=torch.int32)
    codes = torch.where((codes & 0x7F) == 0x7F, codes - 1, codes)
    return codes.to(torch.uint8).view(torch.float8_e4m3fn)


class _Fp8Checkpoint:
    """MoE layers of random weights: BF16 router and shared expert, routed experts in FP8 E4M3 with block scales
    (weight_scale_inv per BLOCK x BLOCK) or one scale per row (weight_scale), as a checkpoint gives them."""

    def __init__(self, prefixes: list[str], seed: int, kind: str = "fp8-block"):
        g = torch.Generator().manual_seed(seed)
        self.t = {}
        self.kinds = {}
        for p in prefixes:
            sp = f"{p}.shared_expert"
            self.t.update({
                f"{p}.gate.weight": (torch.randn(EXPERTS, HIDDEN, generator=g) * 0.05).bfloat16(),
                f"{p}.shared_expert_gate.weight": (torch.randn(1, HIDDEN, generator=g) * 0.05).bfloat16(),
                f"{sp}.gate_proj.weight": (torch.randn(SHARED, HIDDEN, generator=g) * 0.03).bfloat16(),
                f"{sp}.up_proj.weight": (torch.randn(SHARED, HIDDEN, generator=g) * 0.03).bfloat16(),
                f"{sp}.down_proj.weight": (torch.randn(HIDDEN, SHARED, generator=g) * 0.03).bfloat16()})
            for e in range(EXPERTS):
                for name, (n, k) in (("gate_proj", (WIDTH, HIDDEN)), ("up_proj", (WIDTH, HIDDEN)),
                                     ("down_proj", (HIDDEN, WIDTH))):
                    m = f"{p}.experts.{e}.{name}"
                    self.t[f"{m}.weight"] = _e4m3((n, k), g)
                    self.kinds[m] = kind
                    if kind == "fp8-block":
                        shape = (-(-n // BLOCK), -(-k // BLOCK))
                        self.t[f"{m}.weight_scale_inv"] = torch.rand(shape, generator=g) * 3e-4 + 1e-5
                    else:
                        self.t[f"{m}.weight_scale"] = torch.rand(n, generator=g) * 3e-4 + 1e-5

    @property
    def _files(self):
        return self.t

    def __contains__(self, name):
        return name in self.t

    def tensor(self, name):
        return self.t[name]

    def shape(self, name):
        return tuple(self.t[name].shape)

    def out_rows(self, module):
        return self.t[f"{module}.weight"].shape[0]

    def kind(self, module):
        return self.kinds.get(module, "dense")

    def is_nvfp4(self, module):
        return False

    def dense_part(self, name, rows=None, cols=None):
        w = self.t[name]
        r0, r1 = rows or (0, w.shape[0])
        c0, c1 = cols or (0, w.shape[1])
        return w[r0:r1, c0:c1]

    linear_part = Checkpoint.linear_part
    fp8_part = Checkpoint.fp8_part


def test_the_expert_pack_is_the_dense_fp8_layout():
    """fp8_expert_pack gives each expert the layout of DenseWeightFP8.from_fp8 (seventy_dense_gemm_fp8)."""
    g = torch.Generator().manual_seed(1)
    for n, k in ((64, 128), (96, 192), (40, 64)):
        v = _e4m3((3, n, k), g)
        packed = kernels.fp8_expert_pack(v)
        for e in range(3):
            want = kernels.DenseWeightFP8.from_fp8(v[e], torch.ones(n)).wpk.reshape(-1)
            assert torch.equal(packed[e], want), (n, k, e)


def test_block_scales_become_tile_step_scales():
    """A 128 x 128 block covers 4 tiles of 32 rows and 2 steps of 64 k: each (tile, step) takes its block's scale
    times 2^8; blocks of 16 rows do not cover whole tiles (None)."""
    s = torch.rand(2, 3, 4) + 0.5
    rows = torch.arange(384) // 128
    steps = torch.arange(8) * 64 // 128
    per_row = s[:, rows][:, :, steps]
    got = moe.fp8_tile_scales(per_row, 384, 512)
    want = s.repeat_interleave(4, dim=1).repeat_interleave(2, dim=2).reshape(2, -1) * 256.0
    assert torch.equal(got, want)
    fine = torch.rand(1, 64, 2)
    assert moe.fp8_tile_scales(fine, 64, 128) is None


def _unpacked(f8: moe.Fp8Experts, e: int) -> torch.Tensor:
    """Expert e's FP64 weight [n, k] as seventy_moe_fp8 reads it: the packed E4M3 values (lane l of a tile holds
    column kernels._LANES[l]) times 2^-8 times the scale of their (tile, step) or of their row."""
    tiles, steps = f8.n_padded // 32, f8.k // 64
    v = f8.values[e].cpu().view(tiles, steps, 32, 64).view(torch.float8_e4m3fn).double() * 2.0**-8
    w = torch.empty(f8.n_padded, f8.k, dtype=torch.float64)
    cols = torch.tensor(kernels._LANES)
    scales = f8.scales[e].cpu().double()
    for t in range(tiles):
        for st in range(steps):
            block = v[t, st] * (scales[t * steps + st] if f8.scale_kind == 1 else 1.0)
            w[t * 32 + cols, st * 64 : (st + 1) * 64] = block
    if f8.scale_kind == 0:
        w = w * scales[:, None]
    return w[: f8.n]


@pytest.mark.parametrize("kind", ["fp8-block", "fp8"])
def test_the_packed_experts_are_the_checkpoint_weights(kind):
    """The packed values and scales that seventy_moe_fp8 reads give each expert's checkpoint weight exactly (E4M3
    value times its block or row scale), for the gate and up rows of one projection."""
    ckpt = _Fp8Checkpoint(PREFIXES[:1], 21, kind)
    p = PREFIXES[0]
    f8 = moe.fp8_experts(ckpt, [[f"{p}.experts.{e}.gate_proj", f"{p}.experts.{e}.up_proj"] for e in range(EXPERTS)],
                         "cpu")
    for e in (0, 5, 15):
        want = torch.cat((ckpt.linear_part(f"{p}.experts.{e}.gate_proj"),
                          ckpt.linear_part(f"{p}.experts.{e}.up_proj"))).double()
        assert torch.allclose(_unpacked(f8, e), want, rtol=1e-7, atol=0), e


@pytest.mark.parametrize("kind", ["fp8-block", "fp8"])
def test_the_cpu_layer_reads_fp8_experts_as_their_fp32_values(kind):
    """On the CPU the experts load as before (linear_part: FP32(e4m3) * scale)."""
    ckpt = _Fp8Checkpoint(PREFIXES[:1], 2, kind)
    layer = moe.MoE(CFG, ckpt, PREFIXES[0], Parallel(), torch.float32, "cpu", False)
    assert layer.gate_up.fp8 is None and layer.gate_up.weight is not None
    m = f"{PREFIXES[0]}.experts.3.down_proj"
    assert torch.equal(layer.down.weight[3], ckpt.linear_part(m))


def _plan_rows(ids: torch.Tensor, e0: int, e1: int, per: int):
    """The plan of the engine's FP8 steps: moe_plan for slots of 8 pairs (decode, MoE._small), moe_plan_large for
    slots of 16 pairs (prompt steps, MoE._large)."""
    if per <= 8:
        return kernels.moe_plan(ids.int().cuda(), e0, e1, per)
    return kernels.moe_plan_large(ids.int().cuda(), e0, e1, per)[0]


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp8-block", "fp8"])
def test_dequantized_experts_are_the_fp16_copy(kind):
    ckpt = _Fp8Checkpoint(PREFIXES[:1], 3, kind)
    p = PREFIXES[0]
    experts = moe.fp8_experts(ckpt, [[f"{p}.experts.{e}.gate_proj", f"{p}.experts.{e}.up_proj"]
                                     for e in range(EXPERTS)], "cuda")
    stack = moe.ExpertStack()
    stack.fp8 = experts
    stack.fp8_bank(None, 0, "cuda")
    for e in (0, 7, 15):
        want = torch.cat((ckpt.linear_part(f"{p}.experts.{e}.gate_proj"),
                          ckpt.linear_part(f"{p}.experts.{e}.up_proj"))).half().cuda()
        assert torch.equal(stack.dense(e, torch.float16), want)


def _reference(x: torch.Tensor, v: torch.Tensor, step_scale: torch.Tensor) -> torch.Tensor:
    """x [m, k] times the FP8 weight v [n, k] with per-row, per-64-k-step scales [n, k / 64], in float64."""
    w = v.float().double().view(v.shape[0], -1, 64) * step_scale.double()[..., None]
    return x.double() @ w.view(v.shape[0], -1).T


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp8-block", "fp8"])
@pytest.mark.parametrize("per", [8, 16])
def test_the_grouped_fp8_product(kind, per):
    """seventy_moe_fp8 against a float64 reference; each row gives the same bits alone and in a full slot; the
    experts read through pointer tables give the same bits; FP32 output times the pair weights."""
    ckpt = _Fp8Checkpoint(PREFIXES[:1], 4, kind)
    p = PREFIXES[0]
    mods = [[f"{p}.experts.{e}.down_proj"] for e in range(EXPERTS)]
    f8 = moe.fp8_experts(ckpt, mods, "cuda")
    stack = moe.ExpertStack()
    stack.fp8 = f8
    stack.fp8_bank(None, 0, "cuda")
    g = torch.Generator().manual_seed(5)
    tokens = 24
    x = (torch.randn(tokens * TOP_K, WIDTH, generator=g) * 0.5).half().cuda()
    ids = torch.randint(0, EXPERTS, (tokens * TOP_K,), generator=g)
    ids[:12] = 3
    plan = _plan_rows(ids, 0, EXPERTS, per)
    out = torch.zeros(tokens * TOP_K, HIDDEN, dtype=torch.float16, device="cuda")
    kernels.moe_fp8(x, 1, f8, plan, out, per)
    for r in range(tokens * TOP_K):
        e = int(ids[r])
        m = f"{p}.experts.{e}.down_proj"
        v = ckpt.t[f"{m}.weight"]
        if kind == "fp8-block":
            s = ckpt.t[f"{m}.weight_scale_inv"]
            step = s[torch.arange(HIDDEN) // BLOCK][:, torch.arange(WIDTH // 64) * 64 // BLOCK]
        else:
            step = ckpt.t[f"{m}.weight_scale"][:, None].expand(-1, WIDTH // 64)
        want = _reference(x[r : r + 1].cpu(), v, step)[0]
        got = out[r].double().cpu()
        assert torch.allclose(got, want, rtol=2e-3, atol=2e-3 * want.abs().max().item()), r
    for r in (0, 5, 40):
        alone = torch.zeros_like(out)
        one = ids.clone()
        one[torch.arange(ids.numel()) != r] = -1
        kernels.moe_fp8(x, 1, f8, _plan_rows(one, 0, EXPERTS, per), alone, per)
        assert torch.equal(alone[r], out[r]), r
    tables = (torch.tensor([f8.values[e].data_ptr() for e in range(EXPERTS)], device="cuda"),
              torch.tensor([f8.scales[e].data_ptr() for e in range(EXPERTS)], device="cuda"))
    via = torch.zeros_like(out)
    kernels.moe_fp8(x, 1, f8, plan, via, per, ptrs=tables)
    assert torch.equal(via, out)
    pw = torch.rand(tokens * TOP_K, generator=g).cuda()
    y = torch.zeros(tokens * TOP_K, HIDDEN, dtype=torch.float32, device="cuda")
    kernels.moe_fp8(x, 1, f8, plan, y, per, pair_weight=pw)
    assert torch.allclose(y, out.float() * pw[:, None], rtol=1e-3, atol=1e-3)


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp8-block", "fp8"])
def test_slots_of_8_and_16_pairs_give_the_same_bits(kind):
    """Each row gets the same bits in a slot of 8 pairs (decode) and of 16 pairs (prompt steps, FP8_PREFILL grouped):
    the m-tiles of a slot run the same products in the same order."""
    ckpt = _Fp8Checkpoint(PREFIXES[:1], 12, kind)
    p = PREFIXES[0]
    f8 = moe.fp8_experts(ckpt, [[f"{p}.experts.{e}.gate_proj", f"{p}.experts.{e}.up_proj"] for e in range(EXPERTS)],
                         "cuda")
    stack = moe.ExpertStack()
    stack.fp8 = f8
    stack.fp8_bank(None, 0, "cuda")
    g = torch.Generator().manual_seed(13)
    tokens = 40
    x = (torch.randn(tokens, HIDDEN, generator=g) * 0.5).half().cuda()
    ids = torch.randint(0, EXPERTS, (tokens * TOP_K,), generator=g).int()
    outs = []
    for per in (8, 16):
        out = torch.zeros(tokens * TOP_K, 2 * WIDTH, dtype=torch.float16, device="cuda")
        kernels.moe_fp8(x, TOP_K, f8, _plan_rows(ids, 0, EXPERTS, per), out, per)
        outs.append(out)
    assert torch.equal(outs[0], outs[1])


def _layers(ckpt, par: Parallel, offload: float, pool: int, monkeypatch, fp8: bool = True,
            prefill: str = "grouped") -> list:
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", offload)
    monkeypatch.setattr(moe, "EXPERT_POOL", pool)
    monkeypatch.setattr(moe, "FP8_EXPERTS", fp8)
    monkeypatch.setattr(moe, "FP8_PREFILL", prefill)
    layers = [moe.MoE(CFG, ckpt, p, par, torch.float16, "cuda", False) for p in PREFIXES]
    if offload:
        moe.link_prefill_stage(layers)
    return layers


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp8-block", "fp8"])
def test_fp8_layers_take_half_the_memory_and_prompt_steps_keep_the_fp16_bits(kind, monkeypatch):
    """The FP8 layer keeps one byte per value (plus the scales) where the FP16 copy keeps two; with FP8_PREFILL
    dequant its prompt steps give the bits of the FP16 copy; its decode steps (and grouped prompt steps) are close to
    it (other sums of the exact values)."""
    ckpt = _Fp8Checkpoint(PREFIXES, 6, kind)
    fp16 = _layers(ckpt, Parallel(), 0.0, 8, monkeypatch, fp8=False)
    fp8 = _layers(ckpt, Parallel(), 0.0, 8, monkeypatch, prefill="dequant")
    assert fp8[0].gate_up.fp8 is not None and fp16[0].gate_up.fp8 is None
    values = 3 * WIDTH * HIDDEN * EXPERTS
    held = sum(t.numel() * t.element_size() for s in (fp8[0].gate_up, fp8[0].down) for t in (s.fp8.values,
                                                                                             s.fp8.scales))
    assert values <= held < values * 1.02
    g = torch.Generator().manual_seed(8)
    for tokens in (200, 65):
        x = (torch.randn(tokens, HIDDEN, generator=g) * 0.05).half().cuda()
        for a, b in zip(fp16, fp8):
            assert torch.equal(a(x), b(x)), tokens
    for tokens in (1, 8, 64):
        x = (torch.randn(tokens, HIDDEN, generator=g) * 0.05).half().cuda()
        for a, b in zip(fp16, fp8):
            want, got = a(x).float(), b(x).float()
            assert torch.allclose(got, want, rtol=1e-2, atol=1e-2 * want.abs().max().item()), tokens
    monkeypatch.setattr(moe, "FP8_PREFILL", "grouped")
    x = (torch.randn(200, HIDDEN, generator=g) * 0.05).half().cuda()
    for a, b in zip(fp16, fp8):
        want, got = a(x).float(), b(x).float()
        assert torch.allclose(got, want, rtol=1e-2, atol=1e-2 * want.abs().max().item())


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["fp8-block", "fp8"])
@pytest.mark.parametrize("offload,pool", [(0.25, 4), (0.5, 2), (0.9, 0), (1.0, 4)])
@pytest.mark.parametrize("rank,size", [(0, 1), (1, 3)])
@pytest.mark.parametrize("prefill", ["grouped", "dequant"])
def test_offloaded_fp8_experts_give_the_bits_of_the_gpu_layer(kind, offload, pool, rank, size, prefill, monkeypatch):
    ckpt = _Fp8Checkpoint(PREFIXES, 9, kind)
    par = Parallel(rank=rank, size=size)
    want = _layers(ckpt, par, 0.0, pool, monkeypatch, prefill=prefill)
    got = _layers(ckpt, par, offload, pool, monkeypatch, prefill=prefill)
    local = got[0].e1 - got[0].e0
    hosted = int(round(local * offload))
    slots = max(0, min(pool, local - hosted - 1))
    assert got[0].gate_up.fp8.ptrs is not None and got[0].gate_up.host[0].shape[0] == hosted + slots
    assert got[0].gate_up.on_gpu == local - hosted - slots and got[0].gate_up.fp8.values.shape[0] == local - hosted
    assert got[0].stage is not None
    g = torch.Generator().manual_seed(7)
    for step, tokens in enumerate((1, 3, 8, 1, 64, 2, 5, 150, 1, 33, 300, 4)):
        x = (torch.randn(tokens, HIDDEN, generator=g) * 0.05).half().cuda()
        for a, b in zip(want, got):
            wa, gb = a(x), b(x)
            assert torch.isfinite(gb).all() and torch.equal(wa, gb), (step, tokens)


def _sparse_safetensors(path, tensors: dict[str, tuple[str, tuple[int, ...]]]) -> int:
    """A safetensors file with the header of tensors (name: (dtype, shape)) and a hole for the data; returns its
    size."""
    import json
    import struct

    width = {"F8_E4M3": 1, "BF16": 2, "F32": 4, "U8": 1}
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = width[dtype]
        for d in shape:
            n *= d
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)) + raw)
        fh.truncate(8 + len(raw) + offset)
    return 8 + len(raw) + offset


def test_the_memory_model_keeps_fp8_experts_in_fp8(tmp_path, monkeypatch):
    """The memory model counts FP8 routed experts as the loader keeps them (moe.fp8_experts): the values as stored
    and the scales per (32-row tile, 64-k step), one FP32 each, instead of FP16 copies; the FP8 weights that are not
    routed experts still grow to FP16. With SEVENTY_FP8_EXPERTS=0 the experts grow to FP16 as before. The scale
    bytes are those of the kernel's arrays."""
    from seventy import memory

    p = "model.language_model.layers.0.mlp"
    tensors = {f"{p}.shared_expert.up_proj.weight": ("F8_E4M3", (512, 2048)),
               f"{p}.shared_expert.up_proj.weight_scale_inv": ("F32", (4, 16))}
    for e in range(4):
        for name, shape, scale in (("gate_proj", (512, 2048), (4, 16)), ("up_proj", (512, 2048), (4, 16)),
                                   ("down_proj", (2048, 512), (16, 4))):
            tensors[f"{p}.experts.{e}.{name}.weight"] = ("F8_E4M3", shape)
            tensors[f"{p}.experts.{e}.{name}.weight_scale_inv"] = ("F32", scale)
    size = _sparse_safetensors(tmp_path / "model.safetensors", tensors)
    gpu_scales = 4 * (2 * 16 * 32 + 64 * 8) * 4
    file_scales = 4 * 3 * 64 * 4
    shared_growth = 512 * 2048 - 4 * 16 * 4
    monkeypatch.delenv("SEVENTY_FP8_EXPERTS", raising=False)
    assert memory.checkpoint_bytes(tmp_path) == size + shared_growth + gpu_scales - file_scales
    growth = memory.routed_growth(tmp_path)
    assert sum(growth.values()) == gpu_scales - file_scales
    assert all(name.endswith("weight_scale_inv") for name in growth)
    assert memory.fp8_expert_scale_bytes((512, 2048), (4, 16), True) == 16 * 32 * 4
    assert memory.fp8_expert_scale_bytes((512, 2048), (32, 16), True) is None
    assert memory.fp8_expert_scale_bytes((512, 2048), (1,), False) == 512 * 4
    monkeypatch.setenv("SEVENTY_FP8_EXPERTS", "0")
    values = 4 * 3 * 512 * 2048
    assert memory.checkpoint_bytes(tmp_path) == size + shared_growth + values - file_scales
    monkeypatch.delenv("SEVENTY_FP8_EXPERTS")
    ckpt = _Fp8Checkpoint(["layers.0.mlp"], 1)
    f8 = moe.fp8_experts(ckpt, [[f"layers.0.mlp.experts.{e}.down_proj"] for e in range(EXPERTS)], "cpu")
    assert f8.scales[0].numel() * 4 == memory.fp8_expert_scale_bytes((HIDDEN, WIDTH), (4, 2), True)
