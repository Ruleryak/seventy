"""Linear layers of FP8 checkpoint modules stay FP8 for the FP8 GEMMs and give the products of the dequantized weights
exactly (FP32 sums, one rounding to the FP16 output): FP8 with one scale per tensor (ModelOpt FP8) with a dense FP16
tail for dense modules after them, and MXFP8 with its scale per 32 values (the block GEMM). The per-row form of MXFP8
(--mxfp8-rows) is the lossy option."""

import pytest
import torch
from safetensors.torch import save_file

from seventy.checkpoint import Checkpoint
from seventy.model.layers import Linear, Source
from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


def assert_exact(got: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> None:
    """got equals x W^T of the FP32 weight w within one rounding of FP16 output and the order of FP32 sums."""
    ref = x.float() @ w.T
    mag = x.float().abs() @ w.abs().T
    err = (got.float() - ref).abs()
    bound = ref.abs() * 2.0**-11 + mag * 2.0**-20 + 2.0**-25
    assert bool((err <= bound).all()), (err - bound).max().item()


def test_fp8_modules_with_a_dense_tail(tmp_path):
    g = torch.Generator().manual_seed(2)
    a = torch.randn(96, 128, generator=g) / 0.07
    b = torch.randn(64, 128, generator=g) / 0.07
    save_file({"a.weight": a.to(torch.float8_e4m3fn), "a.weight_scale": torch.tensor(0.01),
               "b.weight": b.to(torch.float8_e4m3fn), "b.weight_scale": torch.tensor(0.02),
               "c.weight": torch.randn(8, 128, generator=g).to(torch.bfloat16)}, str(tmp_path / "model.safetensors"))
    with Checkpoint(tmp_path) as ckpt:
        lin = Linear(ckpt, [Source("a", ((16, 80),)), Source("b"), Source("c")], torch.float16, "cuda")
        assert lin.fp8 is not None and lin.fp8_tail is not None and lin.out_features == 64 + 64 + 8
        want = torch.cat((ckpt.linear_part("a", rows=(16, 80)), ckpt.linear_part("b"), ckpt.linear_part("c").float()))
    for rows in (1, 7, 64, 100):
        x = torch.randn(rows, 128, generator=g).half().cuda()
        assert_exact(lin(x), x, want.cuda())


def _mxfp8_module(tmp_path, seed: int) -> None:
    """An MXFP8 module m [64, 128]: E4M3 values and block exponents that span 6 per row, so that one scale per row
    rounds the smallest values of the lower blocks."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(64, 128, generator=g)
    exps = torch.randint(122, 128, (64, 4), generator=g, dtype=torch.int32).to(torch.uint8)
    save_file({"m.weight": (w * 8).to(torch.float8_e4m3fn), "m.weight_scale": exps},
              str(tmp_path / "model.safetensors"))


def test_mxfp8_module_keeps_its_block_scales(tmp_path):
    """By default an MXFP8 module runs on the FP8 block GEMM with its own block scales: the products are exact for
    decode batches and prefill."""
    _mxfp8_module(tmp_path, 3)
    g = torch.Generator().manual_seed(4)
    with Checkpoint(tmp_path) as ckpt:
        exact = ckpt.linear_part("m").float()
        lin = Linear(ckpt, [Source("m")], torch.float16, "cuda")
    assert lin.block is not None and lin.fp8 is None
    assert torch.equal(lin.block.dequantize().cpu(), exact)
    for rows in (1, 3, 64, 100):
        x = torch.randn(rows, 128, generator=g).half().cuda()
        assert_exact(lin(x), x, exact.cuda())


def test_mxfp8_rows_option_is_the_lossy_form(tmp_path, monkeypatch):
    """With SEVENTY_MXFP8_ROWS=1 (--mxfp8-rows) the module is FP8 with one scale per row: other weights than the
    checkpoint's (the smallest values of the lower blocks round), the products of those weights."""
    from seventy.model import layers

    monkeypatch.setattr(layers, "MXFP8_ROWS", True)
    _mxfp8_module(tmp_path, 3)
    with Checkpoint(tmp_path) as ckpt:
        exact = ckpt.linear_part("m").float()
        lin = Linear(ckpt, [Source("m")], torch.float16, "cuda")
        rows_v, rows_s = ckpt.mxfp8_rows("m")
    assert lin.fp8 is not None and lin.block is None
    approx = rows_v.view(torch.float8_e4m3fn).float() * rows_s[:, None]
    assert not torch.equal(approx, exact)
    x = torch.randn(3, 128).half().cuda()
    assert_exact(lin(x), x, approx.cuda())
