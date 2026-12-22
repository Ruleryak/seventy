import pytest
import torch

from seventy import nvfp4
from seventy.ops import kernels

pytestmark = pytest.mark.gpu


def make_parts(rows, k, seed):
    torch.manual_seed(seed)
    return [nvfp4.quantize(torch.randn(r, k) * (0.02 * (i + 1))) for i, r in enumerate(rows)]


def reference(x, parts):
    dense = torch.cat([nvfp4.dequantize(p, torch.float32) for p in parts])
    return x.float().cpu() @ dense.T


@pytest.mark.parametrize("m", [1, 5, 8, 13, 32, 64])
@pytest.mark.parametrize("rows, k", [([96], 64), ([40, 30], 1536), ([12, 12], 5120)])
def test_gemm_matches_reference(m, rows, k):
    parts = make_parts(rows, k, seed=m * 7 + k)
    w = nvfp4.pack_for_gemm([p.to("cuda") for p in parts])
    x = (torch.randn(m, k) * 2).half()
    out = kernels.nvfp4_gemm(x.cuda(), w).float().cpu()
    ref = reference(x, parts)
    err = (out - ref).abs().max().item()
    assert err <= 2e-3 * ref.abs().max().item() + 1e-3, err


@pytest.mark.parametrize("splits", [1, 3, 80])
def test_splits_agree(splits):
    parts = make_parts([200], 1024, seed=11)
    w = nvfp4.pack_for_gemm([parts[0].to("cuda")])
    x = torch.randn(9, 1024).half().cuda()
    base = kernels.nvfp4_gemm(x, w, splits=1)
    torch.testing.assert_close(kernels.nvfp4_gemm(x, w, splits=splits), base, rtol=2e-3, atol=2e-3)


@pytest.mark.model
def test_model_shape_from_checkpoint(model_path):
    from seventy.checkpoint import Checkpoint

    with Checkpoint(model_path) as ckpt:
        p = "model.language_model.layers.0.mlp"
        parts = [ckpt.nvfp4_part(f"{p}.gate_proj", rows=(0, 4352)), ckpt.nvfp4_part(f"{p}.up_proj", rows=(0, 4352))]
    w = nvfp4.pack_for_gemm([q.to("cuda") for q in parts])
    torch.manual_seed(0)
    x = torch.randn(16, 5120).half()
    out = kernels.nvfp4_gemm(x.cuda(), w).float().cpu()
    ref = reference(x, parts)
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 1e-3, rel


def test_dequantize_from_gemm_layout():
    parts = make_parts([40, 30], 1536, seed=5)
    w = nvfp4.pack_for_gemm([p.to("cuda") for p in parts], block_rows=32)
    dense = kernels.nvfp4_gemm_dequantize(w).cpu()
    ref = torch.cat([nvfp4.dequantize(p, torch.float32) for p in parts]).half()
    diff = (dense.float() - ref.float()).abs()
    assert (diff <= ref.float().abs() * 1e-3 + 1e-7).all()


def test_pack_blocks_agree():
    parts = make_parts([100, 60], 128, seed=6)
    a = nvfp4.pack_for_gemm([p.to("cuda") for p in parts], block_rows=32)
    b = nvfp4.pack_for_gemm([p.to("cuda") for p in parts], block_rows=4096)
    assert torch.equal(a.wpk, b.wpk) and torch.equal(a.wsc, b.wsc) and torch.equal(a.alpha, b.alpha)


@pytest.mark.parametrize("m", [1, 8, 13, 56])
@pytest.mark.parametrize("n, k", [(100, 64), (1024, 5120), (5120, 1024)])
def test_dense_gemm_matches_reference(m, n, k):
    torch.manual_seed(m + n + k)
    w = (torch.randn(n, k) * 0.05).half()
    x = torch.randn(m, k).half()
    packed = kernels.DenseWeight(w.cuda())
    ref = x.float() @ w.float().T
    out = kernels.dense_gemm(x.cuda(), packed).cpu()
    assert (out - ref).abs().max().item() <= 1e-3 * ref.abs().max().item() + 1e-3
    out16 = kernels.dense_gemm(x.cuda(), packed, out_fp32=False).cpu().float()
    assert (out16 - ref).abs().max().item() <= 2e-3 * ref.abs().max().item() + 1e-3


@pytest.mark.parametrize("m", [1, 5, 40])
def test_dense_gemm_writes_into_a_column_slice(m):
    """dense_gemm with out: the columns of a wider FP16 output (row stride > n), split-k and single-pass paths."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(m)
    w = (torch.randn(96, 2560, generator=g) * 0.02).half()
    x = torch.randn(m, 2560, generator=g).half().cuda()
    dw = kernels.DenseWeight(w.cuda())
    y = torch.full((m, 300), -7.0, dtype=torch.float16, device="cuda")
    kernels.dense_gemm(x, dw, out_fp32=False, out=y[:, 100:196])
    want = kernels.dense_gemm(x, dw, out_fp32=False)
    assert torch.equal(y[:, 100:196], want)
    assert bool((y[:, :100] == -7).all()) and bool((y[:, 196:] == -7).all())


@pytest.mark.parametrize("m", [1, 6, 16, 40])
def test_dense_gemm_k_split_adds_its_partials(m):
    """FP16 weights with up to 64 rows take seventy_dense_gemm_wk with k split over blocks (9 splits for 257 columns
    of 2560): twice in a row against FP64, the counters back to 0 after each call, and each row the same as alone."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(m)
    w = (torch.randn(257, 2560, generator=g) * 0.02).half()
    x = torch.randn(m, 2560, generator=g).half()
    dw = kernels.DenseWeight(w.cuda())
    want = x.double() @ w.double().T
    for _ in range(2):
        got = kernels.dense_gemm(x.cuda(), dw)
        torch.testing.assert_close(got.double().cpu(), want, rtol=1e-5, atol=1e-5 * float(want.abs().max()))
        assert int(dw.counters.abs().sum()) == 0
    assert torch.equal(kernels.dense_gemm(x[-1:].cuda(), dw), got[-1:])


@pytest.mark.parametrize("m,parts", [(1, (1056, 1056, 6560)), (8, (1024, 1024, 6560)), (24, (64, 32, 96)),
                                     (1, (256, 256, 864))])
def test_dense_gemm_seg_reads_one_input_per_segment(m, parts):
    """seventy_dense_gemm_wk_seg: a fused weight of three parts (each from a 32-row tile on) and three inputs; each
    part's columns equal dense_gemm of its input with that part, alone or through DenseWeight.tiles (both the
    single-pass and the k-split path), and the counters are back to 0."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(m + sum(parts))
    k = 2304
    ws = [(torch.randn(n, k, generator=g) * 0.02).half() for n in parts]
    xs = [torch.randn(m, k, generator=g).half().cuda() for _ in parts]
    fused = kernels.DenseWeight(torch.cat(ws).cuda())
    ends = (parts[0] // 32, (parts[0] + parts[1]) // 32)
    got = kernels.dense_gemm_seg(xs, fused, ends)
    start = 0
    for i, (w, x, n) in enumerate(zip(ws, xs, parts)):
        want = x.double().cpu() @ w.double().T
        torch.testing.assert_close(got[:, start : start + n].double().cpu(), want, rtol=2e-3,
                                   atol=2e-3 * float(want.abs().max()))
        alone = kernels.dense_gemm(x, kernels.DenseWeight(w.cuda()), out_fp32=False)
        view = kernels.dense_gemm(x, fused.tiles(start // 32, (start + n) // 32, n), out_fp32=False)
        assert torch.equal(view, alone)
        start += n
    assert int(fused.counters.abs().sum()) == 0
    same = kernels.dense_gemm_seg((xs[0], xs[0], xs[0]), fused, ends)
    torch.testing.assert_close(same, kernels.dense_gemm(xs[0], fused, out_fp32=False), rtol=0, atol=0)


@pytest.mark.parametrize("n,k", [(100, 128), (6176, 192), (33, 64)])
def test_dense_unpack_gives_the_weight_back(n, k):
    """kernels.dense_unpack of a DenseWeight and of its tile parts is the FP16 weight, bit for bit."""
    w = torch.randn(n, k, generator=torch.Generator().manual_seed(n)).half().cuda()
    dw = kernels.DenseWeight(w)
    assert torch.equal(kernels.dense_unpack(dw), w)
    tiles = dw.n_padded // 32
    if tiles > 1:
        part = dw.tiles(1, tiles, min(n - 32, 40))
        assert torch.equal(kernels.dense_unpack(part), w[32 : 32 + part.n])
