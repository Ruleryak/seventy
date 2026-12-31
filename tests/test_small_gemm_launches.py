"""The small-step launches of Mistral 5 Nano's decode: group launches of the warp-split FP16 and FP8 block GEMMs
(dense_gemm_group, fp8_block_gemm_group), the FP8 block GEMM with an FP16 addend, the dense GEMM on a column slice of x
and its unsplit kernel in blocks of 2 warps, DenseFP16 writing into out. Each must give the same bits as the separate
launches, copies and adds it replaces; the warp-split kernels (refactored for the group launches) also match FP64."""

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not kernels_available():
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _fp8_weight(n: int, k: int, seed: int):
    from seventy.ops.latent_moe import Fp8BlockWeight

    g = _gen(seed)
    codes = (torch.randn(n, k, generator=g) * 0.7).to(torch.float8_e4m3fn).view(torch.uint8)
    exps = torch.randint(-6, 2, (n, k // 32), generator=g, dtype=torch.int32)
    return Fp8BlockWeight.from_fp8(codes.cuda(), exps.cuda())


FP8_SHAPES = [(1024, 3072), (3072, 1024), (1536, 3072), (512, 3072), (3072, 3072), (96, 640)]


@pytest.mark.parametrize("m", [1, 4, 8, 13, 16, 32])
@pytest.mark.parametrize("n,k", FP8_SHAPES)
def test_fp8_block_warp_split_matches_fp64(m, n, k):
    """fp8_block_gemm on the warp-split kernel (each warps and splits that fit): FP64 sums within 1e-5 of the
    largest, the counters back to 0."""
    from seventy.ops import latent_moe

    fw = _fp8_weight(n, k, n + k)
    x = torch.randn(m, k, generator=_gen(m)).half().cuda()
    ref = x.double() @ fw.dequantize().double().T
    for config in (None, (8, 1, 0), (4, 1, 0), (2, 1, 0), (4, 3, 0)):
        if config is not None and config[0] * config[1] > k // 64:
            continue
        got = latent_moe.fp8_block_gemm(x, fw, out_fp32=True, config=config)
        assert (got.double() - ref).abs().max().item() <= 1e-5 * ref.abs().max().item(), config
        assert int(fw.counters.abs().sum()) == 0


DENSE_SHAPES = [(4632, 3072), (3072, 384), (768, 3072), (512, 3072), (132, 3072), (3072, 1024), (257, 2560)]


@pytest.mark.parametrize("m", [1, 4, 8, 13, 16, 32])
@pytest.mark.parametrize("n,k", DENSE_SHAPES)
def test_dense_gemm_matches_fp64(m, n, k):
    """dense_gemm on Nano's FP16 shapes (each path: warp split with k split, single pass), FP32 and FP16 outputs and
    a row scale: FP64 sums within 1e-5 of the largest, the counters back to 0."""
    from seventy.ops import kernels

    g = _gen(n * 7 + k + m)
    w = (torch.randn(n, k, generator=g) * 0.02).half()
    x = torch.randn(m, k, generator=g).half().cuda()
    dw = kernels.DenseWeight(w.cuda())
    ref = x.double() @ w.double().T.cuda()
    scale = torch.full((m,), 0.25, device="cuda")
    got = kernels.dense_gemm(x, dw, out_fp32=True, row_scale=scale).double() / 0.25
    assert (got - ref).abs().max().item() <= 1e-5 * ref.abs().max().item() + 1e-6
    half = kernels.dense_gemm(x, dw, out_fp32=False)
    assert torch.equal(half, kernels.dense_gemm(x, dw, out_fp32=True).half())
    assert int(dw.counters.abs().sum()) == 0


@pytest.mark.parametrize("m", [1, 4, 8, 16, 32, 64])
def test_dense_gemm_group_equals_separate_launches(m):
    """kernels.dense_gemm_group: Nano's router (FP32 out, row scale) and latent down projection (FP16 out) in one
    launch, plus two odd shapes, each with the same bits as its own dense_gemm call; counters back to 0."""
    from seventy.ops import kernels

    g = _gen(m + 100)
    shapes = [(512, 3072), (768, 3072), (132, 3072), (257, 2560)]
    weights = [kernels.DenseWeight((torch.randn(n, k, generator=g) * 0.02).half().cuda()) for n, k in shapes]
    x3072 = torch.randn(m, 3072, generator=g).half().cuda()
    x2560 = torch.randn(m, 2560, generator=g).half().cuda()
    scale = (torch.rand(m, generator=g) + 0.5).cuda()
    poison = torch.full((1 << 20,), float("nan"), device="cuda")
    del poison
    parts = [(x3072, weights[0], True, scale), (x3072, weights[1], False, None), (x3072, weights[2], False, None),
             (x2560, weights[3], True, None)]
    for count in (2, 4):
        outs = kernels.dense_gemm_group(parts[:count])
        for (x, w, fp32, rs), got in zip(parts[:count], outs):
            want = kernels.dense_gemm(x, w, out_fp32=fp32, row_scale=rs)
            assert got.dtype == want.dtype and torch.equal(got, want)
            assert int(w.counters.abs().sum()) == 0


def test_dense_gemm_group_refuses_other_paths():
    from seventy.ops import kernels

    wide = kernels.DenseWeight(torch.zeros(4096, 3072, dtype=torch.float16, device="cuda"))
    x = torch.zeros(1, 3072, dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError):
        kernels.dense_gemm_group([(x, wide, False, None)])


@pytest.mark.parametrize("m", [1, 4, 8, 16, 32, 40])
@pytest.mark.parametrize("n,k", [(3072, 1024), (3072, 1408), (256, 3072)])
def test_fp8_block_gemm_addend_equals_fp16_sum(m, n, k):
    """fp8_block_gemm with addend: the FP16 product plus addend in one launch, the same bits as the product followed
    by the FP16 add of the two tensors (and the staged path from 33 rows through a second launch)."""
    from seventy.ops import latent_moe

    fw = _fp8_weight(n, k, n * 3 + k)
    g = _gen(m)
    x = torch.randn(m, k, generator=g).half().cuda()
    addend = (torch.randn(m, n, generator=g) * 4).half().cuda()
    want = latent_moe.fp8_block_gemm(x, fw) + addend
    got = latent_moe.fp8_block_gemm(x, fw, addend=addend)
    assert torch.equal(got, want)
    for config in ((8, 1, 0), (4, 3, 0)):
        if config[0] * config[1] <= k // 64:
            want = latent_moe.fp8_block_gemm(x, fw, config=config) + addend
            assert torch.equal(latent_moe.fp8_block_gemm(x, fw, config=config, addend=addend), want)
    assert int(fw.counters.abs().sum()) == 0


@pytest.mark.parametrize("m", [1, 4, 8, 9, 16, 32])
def test_fp8_block_gemm_group_equals_separate_launches(m):
    """latent_moe.fp8_block_gemm_group: Nano's DSA QKV and indexer query (different inputs) plus a clamped squared
    ReLU product and an FP32 output in one launch, each with the same bits as its own fp8_block_gemm."""
    from seventy.ops import latent_moe

    weights = [_fp8_weight(1536, 3072, 1), _fp8_weight(512, 3072, 2), _fp8_weight(1024, 3072, 3),
               _fp8_weight(256, 3072, 4)]
    g = _gen(m + 7)
    xs = [torch.randn(m, 3072, generator=g).half().cuda() for _ in range(2)]
    parts = [(xs[0], weights[0], False, 0, 0.0), (xs[1], weights[1], False, 0, 0.0),
             (xs[0], weights[2], False, 1, 16.0), (xs[1], weights[3], True, 0, 0.0)]
    assert latent_moe.fp8_block_group_warps(m, weights) is not None
    poison = torch.full((1 << 20,), float("nan"), device="cuda")
    del poison
    for count in (2, 4):
        outs = latent_moe.fp8_block_gemm_group(parts[:count])
        for (x, w, fp32, act, clamp), got in zip(parts[:count], outs):
            want = latent_moe.fp8_block_gemm(x, w, out_fp32=fp32, act=act, clamp=clamp)
            assert got.dtype == want.dtype and torch.equal(got, want)
            assert int(w.counters.abs().sum()) == 0


def test_fp8_block_group_warps_refuses_mixed_shapes():
    from seventy.ops import latent_moe

    narrow, wide = _fp8_weight(512, 3072, 5), _fp8_weight(8192, 3072, 6)
    assert latent_moe.fp8_block_group_warps(1, [narrow, wide]) is None
    assert latent_moe.fp8_block_group_warps(33, [narrow]) is None


@pytest.mark.parametrize("m", [2, 4, 8, 13, 32, 64])
@pytest.mark.parametrize("n,k,width,c0", [(3072, 192, 768, 192), (3072, 192, 768, 576), (4632, 1024, 3072, 1024),
                                          (512, 256, 768, 256)])
def test_dense_gemm_reads_a_column_slice_in_place(m, n, k, width, c0):
    """dense_gemm of x[:, c0:c0 + k] (rows strided, as the latent up projection reads its columns of the normed latent):
    the same bits as on a contiguous copy, on every path of dense_gemm."""
    from seventy.ops import kernels

    g = _gen(m * 31 + k)
    w = kernels.DenseWeight((torch.randn(n, k, generator=g) * 0.03).half().cuda())
    wide = torch.randn(m, width, generator=g).half().cuda()
    part = wide[:, c0 : c0 + k]
    assert not part.is_contiguous()
    for fp32 in (False, True):
        got = kernels.dense_gemm(part, w, out_fp32=fp32)
        want = kernels.dense_gemm(part.contiguous(), w, out_fp32=fp32)
        assert torch.equal(got, want)


@pytest.mark.parametrize("m", [1, 4, 64, 65])
def test_dense_fp16_writes_into_out(m):
    """latent_moe.DenseFP16 with out (the GDP input projection writing into the verify step's stash): the same bits
    as the returned product."""
    from seventy.model.latent_moe import DenseFP16

    g = _gen(m)
    layer = DenseFP16((torch.randn(4632, 3072, generator=g) * 0.02).half().cuda(), q8=False)
    x = torch.randn(m, 3072, generator=g).half().cuda()
    stash = torch.full((2, m, 4632), float("nan"), dtype=torch.float16, device="cuda")
    got = layer(x, out=stash[1])
    assert got.data_ptr() == stash[1].data_ptr()
    assert torch.equal(stash[1], layer(x))


@pytest.mark.parametrize("m", [1, 4, 16, 40])
def test_unsplit_dense_gemm_spread_over_small_blocks(m):
    """dense_gemm with k = 192 (the latent up projection; one k split, warps that own whole tiles): a narrow weight
    runs in blocks of 2 warps, a wide one in blocks of 8; the columns they share have the same bits."""
    from seventy.ops import kernels

    g = _gen(m + 5)
    wide = (torch.randn(10240, 192, generator=g) * 0.05).half().cuda()
    x = torch.randn(m, 192, generator=g).half().cuda()
    narrow = kernels.DenseWeight(wide[:3072].contiguous())
    full = kernels.DenseWeight(wide)
    for fp32 in (False, True):
        assert torch.equal(kernels.dense_gemm(x, narrow, out_fp32=fp32),
                           kernels.dense_gemm(x, full, out_fp32=fp32)[:, :3072])


@pytest.mark.parametrize("m", [2, 17, 24, 40, 64])
@pytest.mark.parametrize("n,k", [(201024, 2304), (8576, 2304), (2304, 3072), (128, 2304)])
def test_dense_gemm_rows_do_not_depend_on_the_step_in_row_invariant_mode(m, n, k, monkeypatch):
    """With kernels.ROW_INVARIANT, each row of dense_gemm and dense_gemm_seg gets the same bits alone and in a call of
    up to 64 rows (the shapes of the Inkling 2 Mini head, fused q/k/v, o_proj and router); without it, 17 or more rows
    take other warps or splits than one row for some weights."""
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    gen = torch.Generator(device="cuda").manual_seed(m * 7 + n)
    w = kernels.DenseWeight((torch.randn(n, k, device="cuda", generator=gen) * 0.02).half())
    x = torch.randn(m, k, device="cuda", generator=gen).half()
    full = kernels.dense_gemm(x, w)
    for j in range(m):
        assert torch.equal(kernels.dense_gemm(x[j : j + 1], w), full[j : j + 1]), f"row {j}"
    if n % 32 == 0 and n // 32 >= 3:
        ends = (n // 96, 2 * (n // 96))
        seg = kernels.dense_gemm_seg((x, x, x), w, ends)
        for j in range(m):
            one = kernels.dense_gemm_seg((x[j : j + 1],) * 3, w, ends)
            assert torch.equal(one, seg[j : j + 1]), f"seg row {j}"


@pytest.mark.parametrize("m", [2, 9, 16, 33, 64])
@pytest.mark.parametrize("n,k", [(3072, 3072), (12288, 3072), (3072, 12288), (96, 640)])
def test_fp8_block_gemm_rows_do_not_depend_on_the_step_in_row_invariant_mode(m, n, k, monkeypatch):
    """With kernels.ROW_INVARIANT, each row of fp8_block_gemm (and of a group launch) gets the same bits alone and in
    a call of up to 64 rows (Mistral 5 Nano's FP8 shapes); without it, 9 or more rows take other warps, k splits or
    the staged kernel."""
    from seventy.ops import kernels, latent_moe

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    fw = _fp8_weight(n, k, n + 3 * k)
    x = torch.randn(m, k, generator=_gen(m + n)).half().cuda()
    full = latent_moe.fp8_block_gemm(x, fw, out_fp32=True)
    half = latent_moe.fp8_block_gemm(x, fw, act=1, clamp=4.0)
    for j in range(m):
        assert torch.equal(latent_moe.fp8_block_gemm(x[j : j + 1], fw, out_fp32=True), full[j : j + 1]), f"row {j}"
        assert torch.equal(latent_moe.fp8_block_gemm(x[j : j + 1], fw, act=1, clamp=4.0), half[j : j + 1]), j
    if latent_moe.fp8_block_group_warps(m, [fw]) is not None:
        assert torch.equal(latent_moe.fp8_block_gemm_group([(x, fw, True, 0, 0.0)])[0], full)
    ref = x.double() @ fw.dequantize().double().T
    assert (full.double() - ref).abs().max().item() <= 1e-5 * ref.abs().max().item()


@pytest.mark.parametrize("m", [2, 17, 24, 40, 44, 52, 64])
@pytest.mark.parametrize("n,k", [(12288, 5120), (5120, 17408), (34816, 5120)])
def test_nvfp4_gemm_rows_do_not_depend_on_the_step_in_row_invariant_mode(m, n, k, monkeypatch):
    """With kernels.ROW_INVARIANT, each row of nvfp4_gemm gets the same bits alone and in a call of up to 64 rows (the
    shapes of the Qwen3.8-27B projections; above kernels.NVFP4_ROWS_SPLIT rows two launches at once), with 1, 2 or 4
    column tiles per block, and the product of the dequantized weight; without it, 9 or more rows take other warps,
    k-groups or kernels."""
    from seventy import nvfp4
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    gen = torch.Generator(device="cuda").manual_seed(m * 13 + n)
    w = nvfp4.pack_for_gemm([nvfp4.quantize(torch.randn(n, k, device="cuda", generator=gen) * 0.02)])
    x = torch.randn(m, k, device="cuda", generator=gen).half()
    full = kernels.nvfp4_gemm(x, w)
    for j in range(m):
        assert torch.equal(kernels.nvfp4_gemm(x[j : j + 1].contiguous(), w), full[j : j + 1]), f"row {j}"
    for share in (1, 2, 4):
        assert torch.equal(kernels.nvfp4_gemm_rows(x, w, share=share), full), f"share {share}"
    want = x.float() @ kernels.nvfp4_gemm_dequantize(w).float()[: w.n].T
    torch.testing.assert_close(full.float(), want, rtol=2e-2, atol=2e-2 * want.abs().max().item())


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("n,k", [(2048, 128), (2048, 256), (3088, 448)])
def test_nvfp4_gemm_below_512_values_per_row_in_row_invariant_mode(n, k, exact, monkeypatch):
    """With kernels.ROW_INVARIANT, NVFP4 products with k below 512 give each row one set of bits in a call of 1 to 64
    rows: with PROMPT_DEFAULT (exact: --exact-drafts) the bits of a 1-row product at the default settings (launches of
    up to 8 rows), without it (--repeatable) those of nvfp4_gemm_rows (1.1 to 5.3 times faster there)."""
    from seventy import nvfp4
    from seventy.ops import kernels

    gen = torch.Generator(device="cuda").manual_seed(n + k)
    w = nvfp4.pack_for_gemm([nvfp4.quantize(torch.randn(n, k, device="cuda", generator=gen) * 0.02)])
    x = torch.randn(64, k, device="cuda", generator=gen).half()
    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    default = torch.cat([kernels.nvfp4_gemm(x[j : j + 1].contiguous(), w) for j in range(64)])
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", exact)
    want = default if exact else kernels.nvfp4_gemm_rows(x, w)
    for m in (1, 2, 8, 9, 17, 40, 64):
        assert torch.equal(kernels.nvfp4_gemm(x[:m].contiguous(), w), want[:m]), m


def poison_memory() -> None:
    """Fill the CUDA caching allocator's free memory with NaN (one large block and many small ones, then freed), so
    that a path that leaves output or workspace values unwritten cannot pass with the values of an earlier run."""
    big = torch.full((64 << 20,), float("nan"), device="cuda")
    small = [torch.full((16 << 10,), float("nan"), device="cuda") for _ in range(64)]
    del big, small


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("n,k", [(12288, 2048), (256, 2048), (2048, 4096)])
def test_cublas_products_of_padded_rows_do_not_depend_on_the_step_in_row_invariant_mode(n, k, dtype, monkeypatch):
    """kernels.pad_rows: with kernels.ROW_INVARIANT, a cuBLAS product of 1 to 64 rows (the dense projections of
    checkpoints whose non-expert weights stay BF16, the router of a mixture of experts without FP16 gates) gives each
    row the same bits alone and in a step of any number of rows."""
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    gen = torch.Generator(device="cuda").manual_seed(n + k)
    w = (torch.randn(n, k, device="cuda", generator=gen) * 0.02).to(dtype)
    x = torch.randn(64, k, device="cuda", generator=gen).to(dtype)
    alone = []
    for j in range(64):
        poison_memory()
        alone.append(torch.nn.functional.linear(kernels.pad_rows(x[j : j + 1]), w)[:1])
    alone = torch.cat(alone)
    for m in (1, 2, 3, 4, 8, 17, 33, 64):
        poison_memory()
        got = torch.nn.functional.linear(kernels.pad_rows(x[:m]), w)[:m]
        assert torch.equal(got, alone[:m]), m


@pytest.mark.parametrize("m,start,rows", [(1500, 375, 375), (8192, 2048, 2048), (300, 225, 75)])
@pytest.mark.parametrize("k,n", [(10240, 328), (320, 10240)])
def test_hyper_connection_rows_do_not_depend_on_the_step(m, start, rows, k, n, monkeypatch):
    """qwen4_exp.mm_rows (the hyper-connection products of prompt steps) in the row-invariant mode: rows start ..
    start + rows - 1 get the same bits in a launch of their own (a GPU's share in the sequence-parallel prefill) and in
    a step of m rows (the replicated path); the shapes of the two products of Flash-Next (hc 4, hidden 2560, rank
    320)."""
    from seventy.model.qwen4_exp import mm_rows
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    gen = torch.Generator(device="cuda").manual_seed(m + k)
    a = torch.randn(m, k, device="cuda", generator=gen).half()
    b_t = (torch.randn(n, k, device="cuda", generator=gen) * 0.02).half().T
    assert torch.equal(mm_rows(a[start : start + rows].contiguous(), b_t), mm_rows(a, b_t)[start : start + rows])
