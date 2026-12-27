"""Weight formats of the checkpoint reader: CSF-coded NVFP4 block scales (seventy.checkpoint.csf_decode), ModelOpt
NVFP4, FP8 and MXFP8 modules in a small safetensors file, against their definitions."""

import torch
from safetensors.torch import save_file

from seventy import nvfp4
from seventy.checkpoint import Checkpoint, csf_decode


def csf_encode(scales: torch.Tensor, blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The CSF code of uint8 scales [rows, cols]: per block of rows, each row's minimum as its base, 4-bit offsets
    (low nibble first), and exceptions (value << 24 | flat index) for offsets above 15."""
    rows, cols = scales.shape
    per = rows // blocks
    s = scales.to(torch.int32).view(blocks, per, cols)
    base = s.amin(dim=-1)
    off = s - base[..., None]
    big = off > 15
    flat = torch.nonzero(big.reshape(-1)).reshape(-1)
    exceptions = ((scales.reshape(-1)[flat].to(torch.int64) << 24) | flat).to(torch.int64)
    off = off.masked_fill(big, 0).to(torch.uint8).view(blocks, per * cols)
    body = off[:, 0::2] | (off[:, 1::2] << 4)
    fixed = torch.cat((base.to(torch.uint8), body), dim=1)
    return fixed, exceptions.to(torch.uint32 if hasattr(torch, "uint32") else torch.int64).view(torch.int32) \
        if exceptions.numel() else torch.zeros(0, dtype=torch.int32)


def test_csf_decode_round_trip():
    g = torch.Generator().manual_seed(0)
    scales = torch.randint(90, 112, (64, 40), generator=g, dtype=torch.int32)
    scales[3, 7] = 140
    scales[60, 0] = 20
    scales = scales.to(torch.uint8)
    fixed, exceptions = csf_encode(scales, 4)
    assert fixed.shape == (4, 16 + 16 * 40 // 2)
    assert torch.equal(csf_decode(fixed, exceptions, 64, 40), scales)


def test_modelopt_fp8_and_mxfp8_modules(tmp_path):
    g = torch.Generator().manual_seed(1)
    w = torch.randn(64, 128, generator=g)
    fp8 = (w / 0.05).to(torch.float8_e4m3fn)
    exps = torch.randint(120, 130, (64, 4), generator=g, dtype=torch.int32).to(torch.uint8)
    mx = (w * 8).to(torch.float8_e4m3fn)
    q = nvfp4.quantize(w)
    save_file({
        "a.weight": fp8, "a.weight_scale": torch.tensor(0.05), "a.input_scale": torch.tensor(1.0),
        "b.weight": mx, "b.weight_scale": exps,
        "c.weight": q.packed, "c.weight_scale": q.scales.view(torch.float8_e4m3fn),
        "c.weight_scale_2": torch.tensor(1.0 / q.global_scale), "c.input_scale": torch.tensor(1.0),
        "d.weight": w.to(torch.bfloat16),
    }, str(tmp_path / "model.safetensors"))
    with Checkpoint(tmp_path) as ckpt:
        assert [ckpt.kind(m) for m in "abcd"] == ["fp8", "mxfp8", "modelopt-nvfp4", "dense"]
        torch.testing.assert_close(ckpt.linear_part("a"), fp8.float() * 0.05)
        expect = (mx.float().view(64, 4, 32) * torch.exp2(exps.float() - 127)[..., None]).view(64, 128)
        torch.testing.assert_close(ckpt.linear_part("b", rows=(8, 24), cols=(32, 96)), expect[8:24, 32:96])
        got = ckpt.nvfp4_part("c", rows=(16, 48), cols=(32, 128))
        torch.testing.assert_close(nvfp4.dequantize(got, torch.float32),
                                   nvfp4.dequantize(q, torch.float32)[16:48, 32:128], rtol=1e-6, atol=1e-6)
        assert ckpt.out_rows("c") == 64 and ckpt.is_nvfp4("c") and not ckpt.is_nvfp4("a")


def test_block_scaled_fp8_module_and_its_gpu_bytes(tmp_path):
    """A fine-grained FP8 weight (Hugging Face FP8, 128 x 128 blocks with weight_scale_inv, as Qwen4-35B-A3B-FP8):
    each block times its scale, also for slices across block edges; memory.checkpoint_bytes counts the weight at two
    bytes a value (the engine keeps it in FP16) and not its scales."""
    from seventy import memory

    g = torch.Generator().manual_seed(2)
    w = torch.randn(256, 384, generator=g) * 0.02
    scale = torch.rand(2, 3, generator=g) * 0.01 + 1e-3
    expand = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    fp8 = (w / expand).to(torch.float8_e4m3fn)
    save_file({"e.weight": fp8, "e.weight_scale_inv": scale, "f.weight": w.to(torch.bfloat16)},
              str(tmp_path / "model.safetensors"))
    with Checkpoint(tmp_path) as ckpt:
        assert [ckpt.kind(m) for m in "ef"] == ["fp8-block", "dense"]
        want = fp8.float() * expand
        torch.testing.assert_close(ckpt.linear_part("e"), want)
        torch.testing.assert_close(ckpt.linear_part("e", rows=(100, 200), cols=(120, 300)), want[100:200, 120:300])
    assert memory.fp8_growth(tmp_path) == 256 * 384 - 2 * 3 * 4


def test_stacked_mxfp8_experts_count_at_two_bytes_a_value(tmp_path):
    """Stacked MXFP8 experts (E4M3 [experts, rows, cols] with U8 exponents per 32 values, as the layers 20 to 23 of
    Inkling 2 Mini): memory.checkpoint_bytes counts them at two bytes a value (the engine keeps them in FP16) and not
    their scales. An NVFP4 stack (U8 values, E4M3 scales, _amax) keeps its file size plus the FP32 row factor of each
    expert's rows (moe.ExpertStack.alpha); a dense MXFP8 linear (kept in FP8) keeps its file size."""
    from seventy import memory

    tensors = {
        "l.0.mlp.experts.w13_weight": torch.zeros(4, 64, 128, dtype=torch.float8_e4m3fn),
        "l.0.mlp.experts.w13_weight_scale": torch.zeros(4, 64, 4, dtype=torch.uint8),
        "l.1.mlp.experts.w13_weight": torch.zeros(4, 64, 64, dtype=torch.uint8),
        "l.1.mlp.experts.w13_weight_scale": torch.zeros(4, 64, 8, dtype=torch.float8_e4m3fn),
        "l.1.mlp.experts.w13_weight_amax": torch.ones(4),
        "l.2.attn.q.weight": torch.zeros(64, 128, dtype=torch.float8_e4m3fn),
        "l.2.attn.q.weight_scale": torch.zeros(64, 4, dtype=torch.uint8),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    factors = 4 * 64 * 4
    assert memory.fp8_growth(tmp_path) == 4 * 64 * 128 - 4 * 64 * 4 + factors
    size = (tmp_path / "model.safetensors").stat().st_size
    assert memory.checkpoint_bytes(tmp_path) == size + 4 * 64 * 128 - 4 * 64 * 4 + factors


def test_compressed_tensors_mixed_precision_modules(tmp_path):
    """A compressed-tensors mixed-precision tensor set as Unsloth's NVFP4 builds of Qwen3.8 have it: FP8 projections
    with one BF16 scale per output channel ([rows, 1]), the Gated DeltaNet gates b and a in BF16 (ignore), NVFP4 MLP
    weights (weight_packed, weight_scale, weight_global_scale, input_global_scale), the KV scales of its FP8 KV scheme
    and an FP8 lm_head. Each module reads as its own format; a fused projection of FP8 modules with a BF16 tail gives
    the dequantized products; memory.fp8_growth counts the lm_head, which the engine keeps in FP16 (two bytes a
    value, without its scale), and no other module."""
    from seventy import memory
    from seventy.model.layers import Linear, Source

    g = torch.Generator().manual_seed(3)

    def fp8_channel(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.randn(rows, cols, generator=g) * 0.05
        scale = (w.abs().amax(dim=1, keepdim=True) / 448.0).to(torch.bfloat16)
        return (w / scale.float()).to(torch.float8_e4m3fn), scale

    p = "model.language_model.layers.0."
    tensors, want = {}, {}
    for name, rows in (("self_attn.q_proj", 64), ("self_attn.k_proj", 32), ("linear_attn.in_proj_qkv", 96),
                       ("linear_attn.in_proj_z", 64)):
        values, scale = fp8_channel(rows, 128)
        tensors[f"{p}{name}.weight"], tensors[f"{p}{name}.weight_scale"] = values, scale
        want[name] = values.float() * scale.float()
    for name in ("linear_attn.in_proj_b", "linear_attn.in_proj_a"):
        tensors[f"{p}{name}.weight"] = (torch.randn(8, 128, generator=g) * 0.05).to(torch.bfloat16)
        want[name] = tensors[f"{p}{name}.weight"].float()
    q = nvfp4.quantize(torch.randn(64, 128, generator=g) * 0.05)
    tensors.update({f"{p}mlp.gate_proj.weight_packed": q.packed,
                    f"{p}mlp.gate_proj.weight_scale": q.scales.view(torch.float8_e4m3fn),
                    f"{p}mlp.gate_proj.weight_global_scale": torch.tensor([q.global_scale]),
                    f"{p}mlp.gate_proj.input_global_scale": torch.tensor([1.0]),
                    f"{p}self_attn.k_scale": torch.tensor(0.1), f"{p}self_attn.v_scale": torch.tensor(0.1)})
    head, head_scale = fp8_channel(256, 128)
    tensors["lm_head.weight"], tensors["lm_head.weight_scale"] = head, head_scale
    save_file(tensors, str(tmp_path / "model.safetensors"))
    x = torch.randn(5, 128, generator=g)
    with Checkpoint(tmp_path) as ckpt:
        kinds = [ckpt.kind(f"{p}{m}") for m in ("self_attn.q_proj", "linear_attn.in_proj_b", "mlp.gate_proj")]
        assert kinds + [ckpt.kind("lm_head")] == ["fp8", "dense", "nvfp4", "fp8"]
        attn = Linear(ckpt, [Source(f"{p}self_attn.q_proj"), Source(f"{p}self_attn.k_proj", ((8, 24),))],
                      torch.float32, "cpu")
        torch.testing.assert_close(attn(x), x @ torch.cat((want["self_attn.q_proj"],
                                                           want["self_attn.k_proj"][8:24])).T)
        gdn = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"]
        proj = Linear(ckpt, [Source(f"{p}{m}") for m in gdn], torch.float32, "cpu")
        torch.testing.assert_close(proj(x), x @ torch.cat([want[m] for m in gdn]).T)
        mlp = Linear(ckpt, [Source(f"{p}mlp.gate_proj")], torch.float32, "cpu")
        torch.testing.assert_close(mlp(x), x @ nvfp4.dequantize(q, torch.float32).T)
        torch.testing.assert_close(ckpt.linear_part("lm_head"), head.float() * head_scale.float())
    assert memory.fp8_growth(tmp_path) == 256 * 128 - 256 * 2


def test_csf_coded_expert_scales_count_as_the_engine_decodes_them(tmp_path):
    """NVFP4 experts whose block scales are in the CSF code of ModelOpt checkpoints (weight_scale.nvfp4_csf_fixed and
    _exceptions, as Qwen3.8 Flash-Next FP4): the loader decodes them to one FP8 E4M3 byte per 16 values
    (checkpoint.csf_decode), so memory.checkpoint_bytes, memory.routed_expert_bytes and the host arrays of the prefill
    banks count the decoded scales, not the code. Flash-Next FP4 on 3 and 4 GPUs: 3,417.8 MiB of decoded scales beyond
    the code of the routed experts, and the weights of the fullest GPU measured 1,351 and 894 MiB above the estimate
    without them."""
    from seventy import memory
    from seventy.panel import models

    g = torch.Generator().manual_seed(3)
    scales = torch.randint(100, 116, (64, 8), generator=g, dtype=torch.int32)
    scales[3, 5] = 140
    fixed, exceptions = csf_encode(scales.to(torch.uint8), 4)
    assert exceptions.numel() == 1
    name = "model.layers.0.mlp.experts.0.down_proj"
    tensors = {f"{name}.weight": torch.zeros(64, 64, dtype=torch.uint8),
               f"{name}.weight_scale.nvfp4_csf_fixed": fixed, f"{name}.weight_scale.nvfp4_csf_exceptions": exceptions,
               "model.layers.0.self_attn.q_proj.weight": torch.zeros(32, 64, dtype=torch.bfloat16)}
    save_file(tensors, str(tmp_path / "model.safetensors"))
    growth = 64 * 8 - fixed.numel() - exceptions.numel() * 4
    factors = 4 * 64
    size = (tmp_path / "model.safetensors").stat().st_size
    assert memory.checkpoint_bytes(tmp_path) == size + growth + factors
    assert memory.routed_expert_bytes(tmp_path) == 64 * 64 + fixed.numel() + exceptions.numel() * 4 + growth
    cfg = models.parse_config(models.catalog_facts()["configs"]["nvidia/Qwen3.8-Flash-Next-FP4-Local"])
    assert memory._bank_arrays(tmp_path, cfg) == {(0, "mlp.experts.down_proj.weight"): 64 * 64,
                                                  (0, "mlp.experts.down_proj.weight_scale"): 64 * 8}


def test_quantized_vision_weights_count_as_the_fp16_tower_keeps_them(tmp_path):
    """The vision towers keep their weights in FP16 (model.vision._weight dequantizes NVFP4, FP8 and MXFP8, as in
    nvidia's ModelOpt checkpoints), so memory.checkpoint_bytes and memory.vision_bytes count a quantized tower weight
    at 2 bytes a value without its scales: an F8_E4M3 weight with a U8 block scale (MXFP8) and a U8 weight of two
    values a byte with an F8_E4M3 block scale (NVFP4). Qwen3.8 Flash-Next FP4: 545 MiB more than the 312 MiB of its
    tower in the files; the weights of the fullest of 3 and 4 GPUs measured above the estimate without them."""
    from seventy import memory

    tensors = {"model.visual.blocks.0.attn.qkv.weight": torch.zeros(96, 64, dtype=torch.float8_e4m3fn),
               "model.visual.blocks.0.attn.qkv.weight_scale": torch.zeros(96, 2, dtype=torch.uint8),
               "model.visual.blocks.0.mlp.linear_fc1.weight": torch.zeros(128, 32, dtype=torch.uint8),
               "model.visual.blocks.0.mlp.linear_fc1.weight_scale": torch.zeros(128, 4, dtype=torch.float8_e4m3fn),
               "model.visual.blocks.0.mlp.linear_fc1.weight_scale_2": torch.zeros((), dtype=torch.float32),
               "model.visual.blocks.0.mlp.linear_fc1.bias": torch.zeros(128, dtype=torch.bfloat16),
               "model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros(32, 64, dtype=torch.float8_e4m3fn)}
    save_file(tensors, str(tmp_path / "model.safetensors"))
    stored = 96 * 64 + 96 * 2 + 128 * 32 + 128 * 4 + 4
    growth = 2 * 96 * 64 + 2 * 128 * 64 - stored
    size = (tmp_path / "model.safetensors").stat().st_size
    assert memory.checkpoint_bytes(tmp_path) == size + growth
    assert memory.vision_bytes(tmp_path) == 2 * 96 * 64 + 2 * 128 * 64 + 2 * 128
