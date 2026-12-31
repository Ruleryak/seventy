"""kernels.dense_rows (row-major FP16 weight, 1 to 8 rows): each row gets the bits that it gets alone in a launch of any
number of rows (the property that makes a speculative verify step give the tokens of plain decode steps), the product
is within FP32 rounding of FP64, and Linear takes it for its row-major FP16 weights in steps of up to DENSE_ROWS rows
(cuBLAS above; in the row-invariant mode of --exact-drafts up to ROW_INVARIANT_ROWS rows in launches of
DENSE_ROWS_LAUNCH, dense_rows_parts, so that each row gets the bits of a 1-row product at the default settings; in the
row-invariant mode of --repeatable cuBLAS on ROW_INVARIANT_ROWS rows, pad_rows, for 1 to 64 rows)."""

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
    """For m = 1..16 rows (also x as a column slice of a wider tensor and out as a column slice), every row equals the
    row computed in a launch of its own, bit for bit; outputs are NaN before each launch."""
    from seventy.ops import kernels

    g = _gen(n + k)
    w = (torch.randn(n, k, generator=g) * 0.02).half().cuda()
    wide = torch.randn(16, k + 24, generator=g).half().cuda()
    x = wide[:, 16 : 16 + k]
    alone = torch.cat([kernels.dense_rows(x[r : r + 1], w, out=_nan(1, n)) for r in range(16)])
    assert not alone.isnan().any()
    for m in range(1, 17):
        got = kernels.dense_rows(x[:m], w, out=_nan(m, n))
        assert torch.equal(got.view(torch.int16), alone[:m].view(torch.int16)), m
        contiguous = kernels.dense_rows(x[:m].contiguous(), w)
        assert torch.equal(contiguous.view(torch.int16), alone[:m].view(torch.int16)), m
    out = torch.full((16, n + 40), float("nan"), dtype=torch.float16, device="cuda")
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
    """dense_rows_fits: 1..16 FP16 rows on the weight's GPU, k % 8 == 0, unit column stride, 16-byte aligned rows, also
    in the row-invariant mode; dense_rows raises for a refused case."""
    from seventy.ops import kernels

    w = torch.zeros(64, 256, dtype=torch.float16, device="cuda")
    x = torch.zeros(17, 256, dtype=torch.float16, device="cuda")
    assert kernels.dense_rows_fits(x[:16], w) and kernels.dense_rows_fits(x[:1], w)
    assert not kernels.dense_rows_fits(x, w)
    assert not kernels.dense_rows_fits(x[:0], w)
    assert not kernels.dense_rows_fits(x[:4].float(), w.float())
    assert not kernels.dense_rows_fits(x[:4, :252], w[:, :252].contiguous())
    assert not kernels.dense_rows_fits(x[:4, 1:], w[:, 1:].contiguous())
    assert not kernels.dense_rows_fits(x[:4].t().contiguous().t(), w)
    assert not kernels.dense_rows_fits(x[:4].cpu(), w.cpu())
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    assert kernels.dense_rows_fits(x[:4], w) and not kernels.dense_rows_fits(x, w)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    with pytest.raises(ValueError):
        kernels.dense_rows(x, w)


def test_linear_takes_dense_rows_up_to_eight_rows(monkeypatch):
    """Linear with a row-major FP16 weight: 1..8 rows give the bits of dense_rows (into out too), 9 rows cuBLAS; in
    the row-invariant mode with PROMPT_DEFAULT (--exact-drafts) 9 to 64 rows dense_rows in launches of 16 rows
    (dense_rows_parts), 65 rows cuBLAS."""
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
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", True)
    want = torch.cat([kernels.dense_rows(x[r : r + 1], lin.dense) for r in range(9)])
    assert torch.equal(lin._product(x).view(torch.int16), want.view(torch.int16))
    lin._product(torch.randn(65, 512, generator=g).half().cuda())
    assert calls == [9, 65]


@pytest.mark.parametrize("n,k", [(12352, 2048), (2048, 4096), (37, 8)])
def test_row_invariant_rows_get_the_bits_of_a_default_one_row_product(monkeypatch, n, k):
    """In the row-invariant mode with PROMPT_DEFAULT (the decode and verify steps of several streams with
    --exact-drafts), Linear's row-major FP16 weight and an FP32 router give every row of a step of 1 to 64 rows the
    bits of the same row in a 1-row product at the default settings (outputs NaN before each launch)."""
    from seventy.model import layers
    from seventy.ops import kernels

    g = _gen(n + 3 * k)
    lin = layers.Linear.__new__(layers.Linear)
    lin.dense = (torch.randn(n, k, generator=g) * 0.02).half().cuda()
    lin.gguf = lin.gemm = lin.packed = lin.block = lin.fp8 = lin.fp8_tail = None
    lin.rot_input = None
    lin.out_features = n
    router = (torch.randn(n, k, generator=g) * 0.02).cuda()
    x = torch.randn(64, k, generator=g).half().cuda()
    plain = torch.cat([lin._product(x[r : r + 1]) for r in range(64)])
    logits = torch.cat([kernels.router_rows(x[r : r + 1], router) for r in range(64)])
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", True)
    for m in (2, 8, 9, 16, 17, 33, 64):
        got = lin._product(x[:m], _nan(m, n))
        assert torch.equal(got.view(torch.int16), plain[:m].view(torch.int16)), m
        assert torch.equal(kernels.router_rows(x[:m], router), logits[:m]), m
    assert kernels.router_rows(torch.randn(65, k, generator=g).half().cuda(), router) is None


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


@pytest.mark.parametrize("n,k", [(12352, 2048), (2048, 4096), (37, 8)])
def test_repeatable_rows_take_one_cublas_shape(monkeypatch, n, k):
    """In the row-invariant mode without PROMPT_DEFAULT (--repeatable), Linear's row-major FP16 weight and an FP32
    router take cuBLAS on x padded to ROW_INVARIANT_ROWS rows for every step of 1 to 64 rows (up to 3.8 times faster
    than dense_rows launches from 24 rows on): every row gets the bits of the same row in a 1-row step of the mode, and
    those of the padded product (outputs NaN before each launch)."""
    from seventy.model import layers
    from seventy.ops import kernels

    g = _gen(n + 5 * k)
    lin = layers.Linear.__new__(layers.Linear)
    lin.dense = (torch.randn(n, k, generator=g) * 0.02).half().cuda()
    lin.gguf = lin.gemm = lin.packed = lin.block = lin.fp8 = lin.fp8_tail = None
    lin.rot_input = None
    lin.out_features = n
    router = (torch.randn(n, k, generator=g) * 0.02).cuda()
    x = torch.randn(64, k, generator=g).half().cuda()
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", False)
    padded = layers.F.linear(x, lin.dense)
    logits = x.float() @ router.T
    alone = torch.cat([lin._product(x[r : r + 1]) for r in range(64)])
    alone_logits = torch.cat([kernels.router_rows(x[r : r + 1], router) for r in range(64)])
    assert torch.equal(alone.view(torch.int16), padded.view(torch.int16))
    assert torch.equal(alone_logits, logits)
    assert kernels.dense_rows_parts(x[:4], lin.dense) is None
    for m in (2, 8, 9, 16, 17, 24, 33, 48, 64):
        got = lin._product(x[:m], _nan(m, n))
        assert torch.equal(got.view(torch.int16), alone[:m].view(torch.int16)), m
        assert torch.equal(kernels.router_rows(x[:m], router), alone_logits[:m]), m


@pytest.mark.parametrize("n,k", [(256, 2048), (1, 2048), (512, 4096), (128, 3072)])
def test_fp32_router_rows_get_the_bits_they_get_alone(n, k):
    """kernels.router_rows (FP32 routers that FP16 does not hold exactly): FP32 logits of FP16 x, each row with the bits
    of the row alone for 1..8 rows, within FP32 rounding of x.float() @ w.T; None for 9 rows (outside the
    row-invariant mode) and other dtypes."""
    from seventy.ops import kernels

    g = _gen(n + 7 * k)
    w = (torch.randn(n, k, generator=g) * 0.02).cuda()
    x = torch.randn(9, k, generator=g).half().cuda()
    alone = torch.cat([kernels.router_rows(x[r : r + 1], w) for r in range(8)])
    for m in range(1, 9):
        assert torch.equal(kernels.router_rows(x[:m], w), alone[:m]), m
    ref = x[:8].double() @ w.double().T
    assert (alone.double() - ref).abs().max().item() <= 1e-5 * ref.abs().max().item() + 1e-7
    assert kernels.router_rows(x, w) is None
    assert kernels.router_rows(x[:2], w.half()) is None
    assert kernels.router_rows(x[:2, : k - 4], w[:, : k - 4].contiguous()) is None


def test_moe_logits_of_an_fp32_router_take_router_rows(monkeypatch):
    """MoE._logits with an FP32 router and shared-expert gate (no exact FP16 gates): 1..8 rows on router_rows (each row
    as alone), more rows on the cuBLAS product."""
    from seventy.model import moe
    from seventy.ops import kernels

    g = _gen(3)
    m = moe.MoE.__new__(moe.MoE)
    m.gates, m.gate_scale = None, 1.0
    m.router = (torch.randn(64, 512, generator=g) * 0.02).cuda()
    m.shared_gate = (torch.randn(1, 512, generator=g) * 0.02).cuda()
    m._router_term = lambda x, logits: None
    x = torch.randn(12, 512, generator=g).half().cuda()
    logits, gate = m._logits(x[:5])
    assert torch.equal(logits, kernels.router_rows(x[:5], m.router))
    assert torch.equal(gate, kernels.router_rows(x[:5], m.shared_gate)[:, 0])
    big, _ = m._logits(x)
    assert torch.allclose(big[:5], logits, rtol=1e-5, atol=1e-6)
