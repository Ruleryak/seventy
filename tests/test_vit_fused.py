"""The fused ViT element-wise kernels (csrc/vit_fused.cu, seventy/ops/vit_fused.py) against their PyTorch references:
the rotary embedding with the move to head-major q, k, v bit for bit; the residual adds bit for bit and the LayerNorm
after them within FP16 rounding; the Inkling 2 tower with and without them against its FP32 reference."""

import pytest
import torch

from seventy.ops import vit_fused

pytestmark = pytest.mark.gpu


def needs_gpu():
    if not torch.cuda.is_available() or not vit_fused.available():
        pytest.skip("needs a GPU and the kernel library")


@pytest.mark.parametrize("heads, dim, rows, start, n", [(16, 64, 300, 100, 513), (5, 128, 77, 0, 77),
                                                        (6, 64, 1, 40, 41)])
def test_rope_qkv_equals_reference(heads, dim, rows, start, n):
    needs_gpu()
    torch.manual_seed(heads + dim + rows)
    qkv = (torch.randn(rows, 3, heads, dim, device="cuda") * 4).half()
    angles = torch.randn(rows, dim, device="cuda") * 30
    cos, sin = angles.cos(), angles.sin()
    want = [torch.zeros(1, heads, n, dim, dtype=torch.float16, device="cuda") for _ in range(3)]
    got = [t.clone() for t in want]
    vit_fused.rope_qkv_reference(qkv, cos, sin, *want, start)
    vit_fused.rope_qkv(qkv, cos, sin, *got, start)
    for g, w in zip(got, want):
        assert torch.equal(g, w)


@pytest.mark.parametrize("with_y, with_bias, with_norm", [(True, True, True), (False, True, True),
                                                          (False, False, True), (True, True, False)])
@pytest.mark.parametrize("rows, dim", [(1, 1024), (300, 1024), (5, 1280), (3, 2048)])
def test_residual_ln_matches_reference(with_y, with_bias, with_norm, rows, dim):
    needs_gpu()
    torch.manual_seed(rows + dim)
    x = torch.randn(rows, dim, device="cuda") * 7
    y = torch.randn(rows, dim, device="cuda") * 3 if with_y else None
    bias = torch.randn(dim, device="cuda") if with_bias else None
    norm = (torch.rand(dim, device="cuda") + 0.5, torch.randn(dim, device="cuda") * 0.1) if with_norm else None
    want_x = x.clone()
    want = vit_fused.residual_ln_reference(want_x, y, bias, norm, 1e-5)
    got = vit_fused.residual_ln(x, y, bias, norm, 1e-5)
    assert torch.equal(x, want_x)
    if not with_norm:
        assert got is None and want is None
        return
    err = (got.float() - want.float()).abs()
    assert got.dtype == torch.float16 and err.max().item() <= 2e-3 * max(1.0, want.float().abs().max().item())
    assert (err > 0).float().mean().item() < 0.01


def test_residual_ln_strided_rows():
    """Rows of a larger tensor (the chunks of the residual stream): only the given rows change."""
    needs_gpu()
    torch.manual_seed(3)
    full = torch.randn(10, 1024, device="cuda")
    keep = full.clone()
    y = torch.randn(4, 1024, device="cuda")
    vit_fused.residual_ln(full[3:7], y, None, None, 1e-5)
    assert torch.equal(full[3:7], keep[3:7] + y)
    assert torch.equal(full[:3], keep[:3]) and torch.equal(full[7:], keep[7:])


@pytest.mark.model
def test_inkling_tower_fused_is_as_close_to_the_reference(monkeypatch):
    """All 23 blocks of the Inkling 2 tower with the fused kernels and without them, against the FP32 reference: the
    fused path is within 1 % of it and not further from it than the unfused path (by more than a tenth). The two paths
    differ by FP16 roundings of the LayerNorm outputs (another sum order), which the blocks carry on, so their
    difference is about the size of their error."""
    needs_gpu()
    from test_inkling_vision import IMAGE, _compare, _tower_and_reference, ref, synthetic_image

    from seventy import multimodal as mm

    fused, want, tower = _tower_and_reference(None)
    rgb = ref.load_rgb(IMAGE) if IMAGE else synthetic_image(488, 650)
    monkeypatch.setenv("SEVENTY_VISION_FUSED", "0")
    plain = tower.encode(torch.from_numpy(mm.prepare_inkling_image(rgb, mm.InklingSettings()).pixels)).float().cpu()
    err_fused, cos_fused = _compare(fused, want)
    err_plain, _ = _compare(plain, want)
    assert err_fused < 1e-2 and cos_fused.min().item() > 0.999, err_fused
    assert err_fused <= 1.1 * err_plain, (err_fused, err_plain)
