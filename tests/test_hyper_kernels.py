"""The hyper-connection kernels (csrc/hyper.cu) against their PyTorch definitions, and the fused pair (hc_down,
hc_up_combine) against FP64."""

import pytest
import torch
import torch.nn.functional as F

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

HC, HIDDEN, RANK = 4, 2560, 320


def grouped_norm(h, w, eps=1e-6):
    f = h.view(h.shape[0], -1, HIDDEN)
    return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).view(h.shape[0], -1) * w


@pytest.mark.parametrize("rows", [1, 5, 64])
def test_hyper_connection_kernels(rows):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(rows)
    h = (torch.randn(rows, HC * HIDDEN, generator=g) * 3).cuda()
    w = (1 + torch.randn(HC * HIDDEN, generator=g) * 0.1).cuda()
    n = kernels.hc_norm(h, w, HC, 1e-6)
    torch.testing.assert_close(n.float(), grouped_norm(h, w), rtol=2e-3, atol=2e-3)
    d = (torch.randn(rows, RANK + HC, generator=g) * 4).cuda()
    s, inj = kernels.hc_act(d, RANK, HC, True)
    torch.testing.assert_close(s.float(), F.silu(d[:, :RANK] / HC), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(inj, 2 * torch.sigmoid(d[:, RANK:] / HC), rtol=1e-5, atol=1e-6)
    u = (torch.randn(rows, HC * HIDDEN, generator=g) * 2).cuda()
    x = kernels.hc_combine(u, n, HC)
    want = (torch.sigmoid(u) * n.float()).view(rows, HC, HIDDEN).mean(1)
    torch.testing.assert_close(x.float(), want, rtol=2e-3, atol=2e-3)
    y = torch.randn(rows, HIDDEN, generator=g).half().cuda()
    want_h = h + (y.float()[:, None, :] * inj[:, :, None]).reshape(h.shape)
    torch.testing.assert_close(kernels.hc_inject(h.clone(), y, inj, HC), want_h, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("hidden,rank", [(HIDDEN, RANK), (2048, 256)])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 3, 5, 6, 8])
def test_fused_hyper_connection_matches_fp64(rows, split, hidden, rank):
    """hc_down (unsliced, or sliced with its workspace: twice, the counters back to 0) and hc_up_combine (the norm
    folded into the first product, FP32 activations) against FP64 from the same FP16 weights: the block input, the
    injection weights and the stream scales. 6 rows at a hidden size of 2048: the unsliced kernel's dynamic shared
    memory (48 KB) and its static arrays together pass the 48 KB default."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(rows)
    d = HC * hidden
    first = torch.randn(rank + HC + 4, d, generator=g) * 0.01
    first[rank + HC :] = 0
    up = torch.randn(d, rank, generator=g) * 0.02
    f16, u16 = first.half(), up.half()
    norm = 1 + torch.randn(d, generator=g) * 0.1
    h = torch.randn(rows, d, generator=g) * 3
    if split:
        work = kernels.hc_split_work(torch.device("cuda"), rank + HC, d)
        for _ in range(2):
            s, inj, rs = kernels.hc_down(h.cuda(), norm.cuda(), f16.cuda(), rank + HC, rank, HC, 1e-6, work=work)
        assert int(work[1].abs().sum()) == 0
    else:
        s, inj, rs = kernels.hc_down(h.cuda(), norm.cuda(), f16.cuda(), rank + HC, rank, HC, 1e-6)
    x = kernels.hc_up_combine(s, u16.cuda(), h.cuda(), norm.cuda(), rs, HC)
    h64 = h.double().view(rows, HC, hidden)
    want_rs = torch.rsqrt(h64.pow(2).mean(-1) + 1e-6)
    n = (h64 * want_rs[..., None]).reshape(rows, d) * norm.double()
    dd = n @ f16.double().T / HC
    want_s = dd[:, :rank] * torch.sigmoid(dd[:, :rank])
    want_x = (torch.sigmoid(want_s @ u16.double().T) * n).view(rows, HC, hidden).mean(1)
    torch.testing.assert_close(rs.double().cpu(), want_rs, rtol=1e-5, atol=0)
    torch.testing.assert_close(s.double().cpu(), want_s, rtol=1e-4, atol=1e-4 * float(want_s.abs().max()))
    torch.testing.assert_close(inj.double().cpu(), 2 * torch.sigmoid(dd[:, rank : rank + HC]), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x.double().cpu(), want_x, rtol=2e-3, atol=2e-3 * float(want_x.abs().max()))


@pytest.mark.parametrize("split", [False, True])
def test_fused_hyper_connection_rows_do_not_depend_on_the_launch(split):
    """hc_down and hc_up_combine give each row the same bits alone and in a launch of 2 to 8 rows (the row-invariant
    mode runs steps of 9 to 64 rows on them in groups of 8 rows)."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(17)
    d = HC * HIDDEN
    first = (torch.randn(RANK + HC + 4, d, generator=g) * 0.01).half().cuda()
    up = (torch.randn(d, RANK, generator=g) * 0.02).half().cuda()
    norm = (1 + torch.randn(d, generator=g) * 0.1).cuda()
    h = (torch.randn(8, d, generator=g) * 3).cuda()
    work = kernels.hc_split_work(torch.device("cuda"), RANK + HC, d) if split else None

    def run(rows):
        s, inj, rs = kernels.hc_down(rows, norm, first, RANK + HC, RANK, HC, 1e-6, work=work)
        return kernels.hc_up_combine(s, up, rows, norm, rs, HC), inj

    for n in (2, 5, 8):
        x, inj = run(h[:n])
        for j in range(n):
            xj, ij = run(h[j : j + 1])
            assert torch.equal(xj, x[j : j + 1]) and torch.equal(ij, inj[j : j + 1]), (n, j)
def _q8_rows(n, k, g):
    """Random GGUF Q8_0 rows (uint8 [n, k / 32 * 34]) and their exact values (FP64 [n, k])."""
    q = torch.randint(-127, 128, (n, k // 32, 32), generator=g, dtype=torch.int8)
    d = (torch.rand(n, k // 32, 1, generator=g) * 4e-4 + 1e-4).half()
    raw = torch.cat((d.view(torch.uint8), q.view(torch.uint8)), dim=-1).reshape(n, k // 32 * 34)
    return raw, (q.double() * d.double()).reshape(n, k)


class _Q8Checkpoint:
    """The tensors of one hyper-connection as a GGUF checkpoint gives them: Q8_0 rows (gguf_part) and the norm."""

    def __init__(self, parts, norm):
        self.parts, self.norm = parts, norm

    def gguf_part(self, module, rows=None, cols=None):
        raw = self.parts[module.rsplit(".", 1)[1]]
        return raw.numpy(), "Q8_0", raw.shape[1] // 34 * 32

    def tensor(self, name):
        return self.norm


@pytest.mark.parametrize("hidden,rank", [(HIDDEN, RANK), (2048, 256)])
def test_q8_hyper_connection_is_closer_to_fp64_than_fp16_weights(hidden, rank):
    """model.qwen4_exp.HyperConnection on GGUF Q8_0 weights (HC_Q8: Q8_0P rows, no FP16 copy) at 1 to 8 rows (fused
    kernels, FP32 activations), 9 to HC_Q8_ROWS rows (hc_norm, then the tensor-core kernels) and more rows
    (hc_down_q8_rows on the plans of HC_Q8_DOWN_PLANS / HC_Q8_DOWN_PLANS_K for the width, then cuBLAS on the
    dequantized weights: 700 rows at hidden 2048; hc_up_q8_rows): against FP64 from the exact weights d q, the block
    input x and the injection weights; and against the same streams through the FP16 copy of the weights (the path
    without HC_Q8): the injection weights of the Q8_0 path are closer to FP64 at every row count of its own
    first-product kernels, and those of the dequantized weights equal the FP16 copy's up to the order of cuBLAS's
    sums. The tensor-core rows do not depend on the other rows of the launch (bits of rows 5 to 30 alone = the same
    rows in a launch of 64). The dequantized weights are the FP16 copy bit for bit."""
    from seventy.model import qwen4_exp
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(rank)
    d = HC * hidden
    down_raw, down = _q8_rows(rank, d, g)
    inj_raw, inj = _q8_rows(HC, d, g)
    up_raw, up = _q8_rows(d, rank, g)
    norm_w = torch.randn(d, generator=g) * 0.1
    ckpt = _Q8Checkpoint({"input_mix_weight_down": down_raw, "block_inject_weight": inj_raw,
                          "input_mix_weight_up": up_raw}, norm_w)
    hc = qwen4_exp.HyperConnection.__new__(qwen4_exp.HyperConnection)
    hc.hc, hc.hidden, hc.eps = HC, hidden, 1e-6
    hc.norm = (norm_w + 1.0).cuda()
    assert hc._q8(ckpt, "p", "cuda", True)
    first = torch.cat((down, inj))
    w16 = kernels.hc_q8_dequant(hc.q8[0], d, rank + HC)
    assert torch.equal(w16.cpu(), first.half()) and torch.equal(kernels.hc_q8_dequant(hc.q8[1], rank, d).cpu(),
                                                                 up.half())
    f16 = torch.cat((first.half(), torch.zeros(4, d, dtype=torch.float16))).cuda()
    u16 = up.half().cuda()
    work = kernels.hc_split_work(torch.device("cuda"), rank + HC, d)
    for rows in (1, 3, 8, 9, 16, 33, 64, 65, 100, 200, 700):
        h = (torch.randn(rows, d, generator=g) * 3).cuda()
        x, w = hc(h)
        assert int(hc.work[1].abs().sum()) == 0
        h64 = h.double().cpu().view(rows, HC, hidden)
        n = (h64 * torch.rsqrt(h64.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(rows, d) * (norm_w.double() + 1)
        dd = n @ first.T / HC
        want_w = 2 * torch.sigmoid(dd[:, rank:])
        s = dd[:, :rank] * torch.sigmoid(dd[:, :rank])
        want_x = (torch.sigmoid(s @ up.T) * n).view(rows, HC, hidden).mean(1)
        torch.testing.assert_close(x.double().cpu(), want_x, rtol=4e-3, atol=4e-3 * float(want_x.abs().max()))
        if rows <= 8:
            s16, w16r, rs = kernels.hc_down(h, hc.norm, f16, rank + HC, rank, HC, 1e-6, work=work)
        else:
            nn = kernels.hc_norm(h, hc.norm, HC, 1e-6)
            _, w16r = kernels.hc_act(torch.mm(nn, f16.T, out_dtype=torch.float32), rank, HC, True)
        err_q8 = float((w.double().cpu() - want_w).abs().max())
        err_16 = float((w16r.double().cpu() - want_w).abs().max())
        if rows <= qwen4_exp.HC_Q8_DOWN_PLANS_K.get(hc.k, qwen4_exp.HC_Q8_DOWN_PLANS)[-1][0]:
            assert err_q8 < err_16, (rows, err_q8, err_16)
        else:
            torch.testing.assert_close(w, w16r, rtol=1e-4, atol=1e-6)
    n64 = kernels.hc_norm((torch.randn(64, d, generator=g) * 3).cuda(), hc.norm, HC, 1e-6)
    s_all = torch.full((64, rank), float("nan"), dtype=torch.float16, device="cuda")
    s_one = torch.full((26, rank), float("nan"), dtype=torch.float16, device="cuda")
    w_all = torch.full((64, HC), float("nan"), device="cuda")
    w_one = torch.full((26, HC), float("nan"), device="cuda")
    kernels.hc_down_q8_mma(n64, hc.q8[0], rank + HC, rank, HC, hc.work, s_all, w_all)
    kernels.hc_down_q8_mma(n64[5:31].contiguous(), hc.q8[0], rank + HC, rank, HC, hc.work, s_one, w_one)
    assert torch.equal(s_all[5:31], s_one) and torch.equal(w_all[5:31], w_one)
    x_all = torch.full((64, hidden), float("nan"), dtype=torch.float16, device="cuda")
    x_one = torch.full((26, hidden), float("nan"), dtype=torch.float16, device="cuda")
    kernels.hc_up_q8_mma(s_all, hc.q8[1], n64, HC, x_all)
    kernels.hc_up_q8_mma(s_all[5:31].contiguous(), hc.q8[1], n64[5:31].contiguous(), HC, x_one)
    assert torch.equal(x_all[5:31], x_one)


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("hidden,rank", [(HIDDEN, RANK), (2048, 256)])
def test_q8_hyper_connection_rows_do_not_depend_on_the_step_in_row_invariant_mode(monkeypatch, hidden, rank, exact):
    """model.qwen4_exp.HyperConnection on GGUF Q8_0 weights in the row-invariant mode (kernels.ROW_INVARIANT): each
    row gets the same bits (block input and injection weights) alone and in steps of 2 to 64 rows; with PROMPT_DEFAULT
    (exact: --exact-drafts) the bits of a 1-row step at the default settings (the fused kernels), without it
    (--repeatable) on seventy_hc_down_q8_mma / seventy_hc_up_q8_mma at every row count; the rows of prompt steps of 65
    to 599 rows are the bits of the same rows in a step of 600 rows; and the values match FP64 from the exact weights
    as closely as the default path's."""
    from seventy.model import qwen4_exp
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", exact)
    mma_rows = []
    real_mma = kernels.hc_down_q8_mma
    monkeypatch.setattr(kernels, "hc_down_q8_mma", lambda n, *a: mma_rows.append(n.shape[0]) or real_mma(n, *a))
    g = torch.Generator().manual_seed(rank + 1)
    d = HC * hidden
    down_raw, down = _q8_rows(rank, d, g)
    inj_raw, inj = _q8_rows(HC, d, g)
    up_raw, up = _q8_rows(d, rank, g)
    norm_w = torch.randn(d, generator=g) * 0.1
    ckpt = _Q8Checkpoint({"input_mix_weight_down": down_raw, "block_inject_weight": inj_raw,
                          "input_mix_weight_up": up_raw}, norm_w)
    hc = qwen4_exp.HyperConnection.__new__(qwen4_exp.HyperConnection)
    hc.hc, hc.hidden, hc.eps = HC, hidden, 1e-6
    hc.norm = (norm_w + 1.0).cuda()
    assert hc._q8(ckpt, "p", "cuda", True)
    h = (torch.randn(600, d, generator=g) * 3).cuda()
    alone = [hc(h[j : j + 1]) for j in range(64)]
    if exact:
        monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
        for j in (0, 9, 63):
            x, w = hc(h[j : j + 1])
            assert torch.equal(x, alone[j][0]) and torch.equal(w, alone[j][1]), j
        monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    for rows in (2, 3, 5, 8, 9, 16, 17, 31, 32, 33, 40, 63, 64):
        x, w = hc(h[:rows])
        for j in range(rows):
            assert torch.equal(x[j : j + 1], alone[j][0]) and torch.equal(w[j : j + 1], alone[j][1]), (rows, j)
    want_mma = [] if exact else [1] * 64 + [2, 3, 5, 8, 9, 16, 17, 31, 32, 33, 40, 63, 64]
    assert mma_rows == want_mma
    x_all, w_all = hc(h)
    for rows in (65, 100, 255, 256, 257, 512, 599):
        x, w = hc(h[:rows])
        assert torch.equal(x, x_all[:rows]) and torch.equal(w, w_all[:rows]), rows
    first = torch.cat((down, inj))
    for x, w, part in ((torch.cat([a[0] for a in alone]), torch.cat([a[1] for a in alone]), h[:64]),
                       (x_all, w_all, h)):
        h64 = part.double().cpu().view(part.shape[0], HC, hidden)
        n = (h64 * torch.rsqrt(h64.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(part.shape[0], d)
        n = n * (norm_w.double() + 1)
        dd = n @ first.T / HC
        s = dd[:, :rank] * torch.sigmoid(dd[:, :rank])
        want_x = (torch.sigmoid(s @ up.T) * n).view(part.shape[0], HC, hidden).mean(1)
        torch.testing.assert_close(x.double().cpu(), want_x, rtol=4e-3, atol=4e-3 * float(want_x.abs().max()))
        torch.testing.assert_close(w.double().cpu(), 2 * torch.sigmoid(dd[:, rank:]), rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("hidden,rank", [(HIDDEN, RANK), (2048, 256)])
def test_q8_rows_kernels_match_fp64_with_every_launch_plan(hidden, rank):
    """kernels.hc_down_q8_rows and hc_up_q8_rows (GGUF Q8_0 weights, any number of rows) write every value of their
    outputs (s, inject and x filled with NaN first, the workspace of the slice sums too) at 9 to 700 rows and with
    several launch plans: first product kinds 1 and 2 (the library's plan, one slice: the act step in the product
    kernel, 3 slices, 2 and 3 n-tiles per row block (kind 2 with 2 or 3 n-tiles skips the last warp's tile past the
    used rows), 4 and 11 warps per block of kind 1: a block with no weight rows for some warps); the second product
    (weights in registers) with the library's count of blocks per column group and 1, 3 and 64 (more than the row
    blocks). Against FP64 of the exact weights d q: the injection weights
    closer than the FP16 copy of the weights through cuBLAS, s and the block input x within the FP16 output
    rounding."""
    from seventy.model import qwen4_exp
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(rank + 1)
    d = HC * hidden
    down_raw, down = _q8_rows(rank, d, g)
    inj_raw, inj = _q8_rows(HC, d, g)
    up_raw, up = _q8_rows(d, rank, g)
    norm_w = torch.randn(d, generator=g) * 0.1
    ckpt = _Q8Checkpoint({"input_mix_weight_down": down_raw, "block_inject_weight": inj_raw,
                          "input_mix_weight_up": up_raw}, norm_w)
    hc = qwen4_exp.HyperConnection.__new__(qwen4_exp.HyperConnection)
    hc.hc, hc.hidden, hc.eps = HC, hidden, 1e-6
    hc.norm = (norm_w + 1.0).cuda()
    assert hc._q8(ckpt, "p", "cuda", True)
    first = torch.cat((down, inj))
    f16 = torch.cat((first.half(), torch.zeros(4, d, dtype=torch.float16))).cuda()
    plans = [(1, 0, 0, 0), (1, 0, 1, 0), (1, 0, 3, 0), (1, 0, 0, 2), (1, 4, 0, 0), (1, 11, 2, 0), (2, 0, 0, 0),
             (2, 4, 1, 4), (2, 2, 3, 2), (2, 0, 0, 3), (2, 0, 1, 3)]
    up_lanes = [0, 1, 3, 64]
    for rows in (9, 64, 65, 129, 700):
        h = (torch.randn(rows, d, generator=g) * 3).cuda()
        n = kernels.hc_norm(h, hc.norm, HC, 1e-6)
        n64 = n.double().cpu()
        dd = n64 @ first.T / HC
        want_w = 2 * torch.sigmoid(dd[:, rank:])
        want_s = dd[:, :rank] * torch.sigmoid(dd[:, :rank])
        _, w16 = kernels.hc_act(torch.mm(n, f16.T, out_dtype=torch.float32), rank, HC, True)
        err_16 = float((w16.double().cpu() - want_w).abs().max())
        for kind, warps, slices, nt in plans:
            s = torch.full((rows, rank), float("nan"), dtype=torch.float16, device="cuda")
            w = torch.full((rows, HC), float("nan"), device="cuda")
            need = kernels.lib().seventy_hc_down_q8_rows_workspace(rows, d, rank + HC, kind, warps, slices, nt)
            work = torch.full((need // 4,), float("nan"), device="cuda")
            kernels.hc_down_q8_rows(n, hc.q8[0], rank + HC, rank, HC, s, w, warps, slices, nt, work=work, kind=kind)
            err_q8 = float((w.double().cpu() - want_w).abs().max())
            assert err_q8 < err_16, (rows, kind, warps, slices, nt, err_q8, err_16)
            torch.testing.assert_close(s.double().cpu(), want_s, rtol=2e-3, atol=2e-3 * float(want_s.abs().max()))
        want_x = (torch.sigmoid(s.double().cpu() @ up.T) * n64).view(rows, HC, hidden).mean(1)
        for lanes in up_lanes:
            x = torch.full((rows, hidden), float("nan"), dtype=torch.float16, device="cuda")
            kernels.hc_up_q8_rows(s, hc.q8[1], n, HC, x, lanes)
            torch.testing.assert_close(x.double().cpu(), want_x, rtol=2e-3, atol=2e-3 * float(want_x.abs().max()))


@pytest.mark.parametrize("hidden,rank", [(2048, 256), (HIDDEN, RANK)])
def test_fp16_hyper_connection_rows_in_row_invariant_mode_have_the_default_one_row_bits(monkeypatch, hidden, rank):
    """model.qwen4_exp.HyperConnection on FP16 weights with the split workspace: in the row-invariant mode a step of 2
    to 64 rows (launches of kernels.HC_WIDE_ROWS rows on the fused kernels, up to kernels.HC_PARTS of them at once on
    their own streams and workspaces) gives every row the bits (block input and injection weights) of the row in a
    1-row step at the default settings; outputs and workspaces NaN before."""
    from types import SimpleNamespace

    from seventy.model import qwen4_exp
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(hidden + rank)
    d = HC * hidden
    hc = qwen4_exp.HyperConnection.__new__(qwen4_exp.HyperConnection)
    hc.hc, hc.hidden, hc.eps, hc.rank, hc.q8 = HC, hidden, 1e-6, rank, None
    hc.used = rank + HC
    hc.norm = (torch.randn(d, generator=g) * 0.1 + 1.0).cuda()
    hc.packed = ((torch.randn(hc.used, d, generator=g) * 0.01).half().cuda(),
                 (torch.randn(d, rank, generator=g) * 0.01).half().cuda())
    hc.inject = SimpleNamespace()
    hc.work = kernels.hc_split_work(torch.device("cuda"), hc.used, d)
    hc.works = [kernels.hc_split_work(torch.device("cuda"), hc.used, d, slot) for slot in range(1, kernels.HC_PARTS)]
    for work in [hc.work] + hc.works:
        work[0].fill_(float("nan"))
    h = (torch.randn(64, d, generator=g) * 3).cuda()
    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    alone = [hc(h[j : j + 1]) for j in range(64)]
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    for rows in (2, 8, 9, 13, 16, 17, 31, 32, 33, 64):
        x, w = hc(h[:rows])
        for j in range(rows):
            assert torch.equal(x[j : j + 1], alone[j][0]) and torch.equal(w[j : j + 1], alone[j][1]), (rows, j)
