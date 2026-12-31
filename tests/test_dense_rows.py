"""kernels.dense_rows (row-major FP16 weight, 1 to 8 rows): each row gets the bits that it gets alone in a launch of any
number of rows (the property that makes a speculative verify step give the tokens of plain decode steps), the product
is within FP32 rounding of FP64, and Linear takes it for its row-major FP16 weights in steps of up to DENSE_ROWS rows
(cuBLAS above, and in the row-invariant mode, whose products take one padded cuBLAS shape)."""

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not kernels_available():
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

SHAPES = [(12352, 2048), (2048, 4096), (2304, 2048), (256, 2048), (2048, 128), (5120, 8704), (1000, 520),
          (37, 8), (4120, 5120)]


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _nan(m: int, n: int) -> torch.Tensor:
    return torch.full((m, n), float("nan"), dtype=torch.float16, device="cuda")


@pytest.mark.parametrize("n,k", SHAPES)
def test_each_row_gets_the_bits_it_gets_alone(n, k):
    """For m = 1..8 rows (also x as a column slice of a wider tensor and out as a column slice), every row equals the
    row computed in a launch of its own, bit for bit; outputs are NaN before each launch."""
    from seventy.ops import kernels

    g = _gen(n + k)
    w = (torch.randn(n, k, generator=g) * 0.02).half().cuda()
    wide = torch.randn(8, k + 24, generator=g).half().cuda()
    x = wide[:, 16 : 16 + k]
    alone = torch.cat([kernels.dense_rows(x[r : r + 1], w, out=_nan(1, n)) for r in range(8)])
    assert not alone.isnan().any()
    for m in range(1, 9):
        got = kernels.dense_rows(x[:m], w, out=_nan(m, n))
        assert torch.equal(got.view(torch.int16), alone[:m].view(torch.int16)), m
        contiguous = kernels.dense_rows(x[:m].contiguous(), w)
        assert torch.equal(contiguous.view(torch.int16), alone[:m].view(torch.int16)), m
    out = torch.full((8, n + 40), float("nan"), dtype=torch.float16, device="cuda")
    kernels.dense_rows(x, w, out=out[:, 8 : 8 + n])
    assert torch.equal(out[:, 8 : 8 + n].view(torch.int16), alone.view(torch.int16))
    assert out[:, :8].isnan().all() and out[:, 8 + n :].isnan().all()


@pytest.mark.parametrize("n,k", SHAPES)
def test_product_matches_fp64(n, k):
    """FP32 sums of FP16 products: within 2e-3 of the RMS of the FP64 product per output, as cuBLAS."""
    from seventy.ops import kernels

    g = _gen(3 * n + k)
    w = (torch.randn(n, k, generator=g) * 0.02).half().cuda()
    x = torch.randn(8, k, generator=g).half().cuda()
    ref = x.double() @ w.double().T
    rms = ref.pow(2).mean().sqrt().item()
    for m in (1, 3, 8):
        got = kernels.dense_rows(x[:m], w).double()
        assert (got - ref[:m]).abs().max().item() <= 2e-3 * rms + 1e-6, m


def test_fits_refuses_what_the_kernel_does_not_take(monkeypatch):
    """dense_rows_fits: 1..8 FP16 rows on the weight's GPU, k % 8 == 0, unit column stride, 16-byte aligned rows;
    never in the row-invariant mode; dense_rows raises for a refused case."""
    from seventy.ops import kernels

    w = torch.zeros(64, 256, dtype=torch.float16, device="cuda")
    x = torch.zeros(9, 256, dtype=torch.float16, device="cuda")
    assert kernels.dense_rows_fits(x[:8], w) and kernels.dense_rows_fits(x[:1], w)
    assert not kernels.dense_rows_fits(x, w)
    assert not kernels.dense_rows_fits(x[:0], w)
    assert not kernels.dense_rows_fits(x[:4].float(), w.float())
    assert not kernels.dense_rows_fits(x[:4, :252], w[:, :252].contiguous())
    assert not kernels.dense_rows_fits(x[:4, 1:], w[:, 1:].contiguous())
    assert not kernels.dense_rows_fits(x[:4].t().contiguous().t(), w)
    assert not kernels.dense_rows_fits(x[:4].cpu(), w.cpu())
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    assert not kernels.dense_rows_fits(x[:4], w)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    with pytest.raises(ValueError):
        kernels.dense_rows(x, w)


def test_linear_takes_dense_rows_up_to_eight_rows(monkeypatch):
    """Linear with a row-major FP16 weight: 1..8 rows give the bits of dense_rows (into out too), 9 rows cuBLAS;
    in the row-invariant mode the padded cuBLAS product."""
    from seventy.model import layers
    from seventy.ops import kernels

    g = _gen(5)
    lin = layers.Linear.__new__(layers.Linear)
    lin.dense = (torch.randn(384, 512, generator=g) * 0.02).half().cuda()
    lin.gguf = lin.gemm = lin.packed = lin.block = lin.fp8 = lin.fp8_tail = None
    lin.rot_input = None
    lin.out_features = 384
    x = torch.randn(9, 512, generator=g).half().cuda()
    for m in (1, 5, 8):
        want = kernels.dense_rows(x[:m], lin.dense)
        assert torch.equal(lin._product(x[:m]).view(torch.int16), want.view(torch.int16))
        out = _nan(m, 384)
        assert lin._product(x[:m], out) is out and torch.equal(out.view(torch.int16), want.view(torch.int16))
    calls = []
    real = layers.F.linear
    monkeypatch.setattr(layers.F, "linear", lambda a, b: calls.append(a.shape[0]) or real(a, b))
    lin._product(x)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    lin._product(x[:3])
    assert calls == [9, kernels.ROW_INVARIANT_ROWS]


@pytest.mark.parametrize("n,k", [(12352, 2048), (2048, 4096), (8240, 5120)])
def test_linear_rows_of_a_verify_step_equal_plain_steps(n, k):
    """A Linear with a row-major FP16 weight (the 16-bit layers of Qwen checkpoints): each row of an 8-row product (a
    DFlash2 verify step) has the bits of the same row in a 1-row product (a plain decode step). cuBLAS takes another
    kernel for 1 and for 8 rows at these shapes, so its rows differ."""
    from seventy.model import layers

    g = _gen(n)
    lin = layers.Linear.__new__(layers.Linear)
    lin.dense = (torch.randn(n, k, generator=g) * 0.02).half().cuda()
    lin.gguf = lin.gemm = lin.packed = lin.block = lin.fp8 = lin.fp8_tail = None
    lin.rot_input = None
    lin.out_features = n
    x = torch.randn(8, k, generator=g).half().cuda()
    verify = lin._product(x)
    plain = torch.cat([lin._product(x[r : r + 1]) for r in range(8)])
    assert torch.equal(verify.view(torch.int16), plain.view(torch.int16))


def test_linear_takes_dense_rows_for_a_strided_x_and_any_out():
    """Linear's dense_rows path also takes x with a row stride the kernel does not read (a copy) and an out tensor in
    another dtype (a copy into it): the bits of the contiguous product."""
    from seventy.model import layers
    from seventy.ops import kernels

    g = _gen(9)
    lin = layers.Linear.__new__(layers.Linear)
    lin.dense = (torch.randn(96, 256, generator=g) * 0.02).half().cuda()
    lin.gguf = lin.gemm = lin.packed = lin.block = lin.fp8 = lin.fp8_tail = None
    lin.rot_input = None
    lin.out_features = 96
    wide = torch.randn(4, 256 + 3, generator=g).half().cuda()
    x = wide[:, 3:]
    assert not kernels.dense_rows_fits(x, lin.dense)
    want = kernels.dense_rows(x.contiguous(), lin.dense)
    assert torch.equal(lin._product(x).view(torch.int16), want.view(torch.int16))
    out = torch.full((4, 96), float("nan"), dtype=torch.float32, device="cuda")
    assert lin._product(x, out) is out and torch.equal(out, want.float())
