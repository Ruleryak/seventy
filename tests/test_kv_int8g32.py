"""The int8g32 KV cache format: INT8 values with one BF16 scale per group of 32 values of each head (Qwen4-Exp
models). The bytes that the plan counts are the bytes that the cache holds, the reference quantizer keeps every value
within half a step of its group, the reference read gives the values back, and the attention prep kernel writes the
reference quantizer's bits (seventy_attn_prep_grouped) and nothing else. csrc/qsa.cu's reads: test_qsa_kernels.py."""

import math

import pytest
import torch

from seventy import families, memory
from seventy.config import parse_config
from seventy.engine.cache import ModelCache
from seventy.families import KV_FORMATS, KVSpec
from seventy.ops import kernels_available
from seventy.ops import reference as R
from seventy.parallel import Parallel
from test_families import qwen_dense, qwen_exp

GPU = torch.cuda.is_available() and kernels_available()


def test_row_bytes_of_each_format():
    """One row of two heads of 256 values, keys and values: INT8 values plus 2 FP32 scales (int8), 16 BF16 scales
    (int8g32), or FP16 values."""
    spec = KVSpec("attn", 2, 256)
    assert [spec.row_bytes(f) for f in KV_FORMATS] == [2 * (512 + 8), 2 * (512 + 32), 2 * 1024]
    with pytest.raises(ValueError):
        spec.row_bytes("q8_0")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("fmt", KV_FORMATS)
@pytest.mark.parametrize("rank, tp, split", [(0, 1, 1), (1, 2, 1), (1, 4, 2)])
def test_the_cache_holds_the_bytes_that_the_plan_counts(device, fmt, rank, tp, split):
    """The attention KV group of each format holds layers x rows x KVSpec.row_bytes per block; on the GPU the whole
    block (the CPU layout also keeps the raw indexer keys per token) is memory.kv_bytes_per_block."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    cfg = parse_config(qwen_exp())
    kv = {"int8": (torch.int8, 0), "int8g32": (torch.int8, 32), "fp16": (torch.float16, 0)}[fmt]
    c = ModelCache(cfg.text, 5, 16, 3, torch.float16, device, par=Parallel(rank, tp), kv_dtype=kv[0],
                   kv_group=kv[1], extra_attention_layers=(cfg.text.num_layers,), kv_split=split)
    attn = c.kv_groups["attn"]
    held = sum(t.numel() // t.shape[1] * t.element_size() for t in attn.tensors())
    assert held == attn.k.shape[0] * attn.spec.rows(16) * attn.spec.row_bytes(fmt)
    if device == "cuda":
        assert c.bytes_per_block() == memory.kv_bytes_per_block(cfg, 16, fmt, tp, extra_layers=1, split=split)
    if fmt == "int8g32":
        assert attn.k_scale.dtype == torch.bfloat16 and attn.k_scale.shape == attn.k.shape[:-1] + (attn.spec.head_dim // 32,)


def test_only_the_qwen4_exp_models_take_int8g32():
    exp, dense = parse_config(qwen_exp()), parse_config(qwen_dense())
    assert "int8g32" in families.of(exp).kv_formats(exp)
    assert "int8g32" not in families.of(dense).kv_formats(dense)
    with pytest.raises(ValueError):
        ModelCache(dense.text, 4, 16, 2, torch.float16, "cpu", kv_dtype=torch.float16, kv_group=32)


def test_the_quantizer_keeps_each_value_within_half_a_step_of_its_group():
    """Groups with one large value next to small ones (the case that one scale per head coarsens), a zero group and
    groups whose rounded scale lies below max |x| / 127: every value within half a step of its group's BF16 scale,
    the largest of each nonzero group at +-127 (the BF16 scale is within 2^-9 of max |x| / 127), and a large value
    coarsens only its own group."""
    g = torch.Generator().manual_seed(5)
    x = torch.randn(64, 4, 256, generator=g)
    x[:, :, 7] *= 300.0
    x[3, 1, 32:64] = 0.0
    x[5, 2] = torch.linspace(-1.0, 1.0, 256) * 0.9961
    q, s = R.quantize_int8_groups(x, 32)
    assert q.dtype == torch.int8 and s.dtype == torch.bfloat16 and s.shape == (64, 4, 8)
    step = s.float().repeat_interleave(32, dim=-1)
    err = (x - q.float() * step).abs()
    assert bool((err <= 0.5 * step + 1e-12).all())
    assert float(s[3, 1, 1]) == 0.0 and not q[3, 1, 32:64].any()
    top = q.view(64, 4, 8, 32).abs().amax(-1)
    assert bool(((top == 127) | (s.float() == 0)).all())
    calm = x.clone()
    calm[:, :, 7] /= 300.0
    q2, s2 = R.quantize_int8_groups(calm, 32)
    assert torch.equal(q2[..., 32:], q[..., 32:]) and torch.equal(s2[..., 1:], s[..., 1:])


def test_reference_write_and_read_round_trip():
    """write_kv into an int8g32 cache, then dequantize_kv at the slots: the quantizer's values; a per-head int8
    cache reads as before (values times the head's scale)."""
    g = torch.Generator().manual_seed(2)
    k, v = torch.randn(10, 2, 64, generator=g), torch.randn(10, 2, 64, generator=g)
    slots = torch.randperm(4 * 16, generator=g)[:10]
    kc, vc = torch.zeros(4, 16, 2, 64, dtype=torch.int8), torch.zeros(4, 16, 2, 64, dtype=torch.int8)
    ks, vs = torch.zeros(4, 16, 2, 2, dtype=torch.bfloat16), torch.zeros(4, 16, 2, 2, dtype=torch.bfloat16)
    R.write_kv(kc, vc, k, v, slots, ks, vs)
    for cache, scales, x in ((kc, ks, k), (vc, vs, v)):
        got = R.dequantize_kv(cache.view(-1, 2, 64)[slots], scales.view(-1, 2, 2)[slots])
        assert torch.equal(got, R.dequantize_kv(*R.quantize_int8_groups(x, 32)))
    q8, s8 = R.quantize_int8(k)
    assert torch.equal(R.dequantize_kv(q8, s8), q8.float() * s8[..., None])


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("kv_split", [1, 2])
def test_attn_prep_writes_the_reference_quantizer_bits(kv_split):
    """seventy_attn_prep_grouped: the queries of the FP16 prep, and at each written slot the INT8 values and BF16
    scales of quantize_int8_groups of the FP16 prep's keys and values, bit for bit (keys with one value per head 300
    times the others); every other row keeps its poison."""
    from seventy.ops import kernels

    dev = "cuda"
    g = torch.Generator().manual_seed(11 + kv_split)
    hq, hkv, d, t, nblk, bs = 16, 2, 256, 70, 12, 16
    x = torch.randn(t, (2 * hq + 2 * hkv) * d, generator=g)
    x[:, 2 * hq * d + 3] *= 300.0
    x[:, (2 * hq + hkv) * d + 100] *= 300.0
    x = x.half().to(dev)
    pos = torch.arange(500, 500 + t, dtype=torch.int64, device=dev).expand(3, t).contiguous()
    inv = (1.0 / (1e7 ** (torch.arange(0, 64, 2).float() / 64))).to(dev)
    qn, kn = (torch.rand(d, generator=g) + 0.5).to(dev), (torch.rand(d, generator=g) + 0.5).to(dev)
    slots = torch.randperm(nblk * bs, generator=g)[:t].int().to(dev)
    k16, v16 = (torch.zeros(nblk, bs, hkv, d, dtype=torch.float16, device=dev) for _ in range(2))
    q16 = kernels.attn_prep(x, qn, kn, pos, inv, (11, 11, 10), slots, k16, v16, hq, hkv, 1e-6)
    rows = bs // kv_split
    for part in range(kv_split):
        kc, vc = (torch.full((nblk, rows, hkv, d), 99, dtype=torch.int8, device=dev) for _ in range(2))
        ks, vs = (torch.full((nblk, rows, hkv, d // 32), float("nan"), dtype=torch.bfloat16, device=dev)
                  for _ in range(2))
        q = kernels.attn_prep(x, qn, kn, pos, inv, (11, 11, 10), slots, kc, vc, hq, hkv, 1e-6, ks, vs,
                              kv_split=kv_split, kv_part=part)
        assert torch.equal(q, q16)
        mine = slots[slots % kv_split == part].long()
        for cache, scales, ref in ((kc, ks, k16), (vc, vs, v16)):
            want_q, want_s = R.quantize_int8_groups(ref.view(-1, hkv, d)[mine], 32)
            row = mine // kv_split
            assert torch.equal(cache.view(-1, hkv, d)[row], want_q)
            assert torch.equal(scales.view(-1, hkv, d // 32)[row].view(torch.int16), want_s.view(torch.int16))
            untouched = torch.ones(nblk * rows, dtype=torch.bool, device=dev)
            untouched[row] = False
            assert bool((cache.view(-1, hkv, d)[untouched] == 99).all())
            assert bool(scales.view(-1, hkv, d // 32)[untouched].isnan().all())
    assert math.isfinite(float(q16.float().abs().max()))
