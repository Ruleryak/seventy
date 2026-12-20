"""Kernels of the latent mixture-of-experts layer (csrc/latent_moe.cu, csrc/fp8_block.cu, seventy_moe_mma_act):
the sigmoid router, the clamped squared ReLU, the latent sum and norm, the MXFP4 experts repacked for the tensor
cores, and the FP8 block-32 GEMM, each against its PyTorch definition."""

import pytest
import torch

from seventy import mxfp4, nvfp4
from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


def _gen(seed):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("tokens,experts,k", [(1, 512, 10), (64, 512, 10), (7, 128, 8), (33, 160, 16)])
@pytest.mark.parametrize("bias_on_logits", [False, True])
def test_sigmoid_route_matches_reference(tokens, experts, k, bias_on_logits):
    from seventy.ops import latent_moe

    g = _gen(tokens + experts)
    logits = (torch.randn(tokens, experts, generator=g) * 3).cuda()
    bias = (torch.randn(experts, generator=g) * 0.1).cuda()
    ids, w = latent_moe.moe_route_sigmoid(logits, k, bias, 3.16, eps=1e-20, bias_on_logits=bias_on_logits)
    rid, rw = latent_moe.moe_route_sigmoid_reference(logits.cpu(), k, bias.cpu(), 3.16, eps=1e-20,
                                                     bias_on_logits=bias_on_logits)
    assert torch.equal(ids.cpu().long(), rid)
    torch.testing.assert_close(w.cpu(), rw, rtol=1e-6, atol=1e-6)


def test_sigmoid_route_strided_no_bias_no_renorm_and_ties():
    from seventy.ops import latent_moe

    wide = torch.zeros(5, 600, device="cuda")
    wide[:, :512] = torch.randn(5, 512, generator=_gen(1)).cuda()
    wide[0, :512] = 0.25
    ids, w = latent_moe.moe_route_sigmoid(wide, 10, None, 1.0, renorm=False, experts=512)
    assert ids[0].tolist() == list(range(10))
    rid, rw = latent_moe.moe_route_sigmoid_reference(wide[1:, :512].cpu(), 10, None, 1.0, renorm=False)
    assert torch.equal(ids[1:].cpu().long(), rid)
    torch.testing.assert_close(w[1:].cpu(), rw, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("tokens,experts,k,e0,e1", [(1, 512, 10, 0, 512), (4, 512, 10, 0, 171),
                                                    (8, 512, 10, 341, 512), (32, 128, 8, 32, 64),
                                                    (64, 512, 10, 128, 256), (17, 160, 16, 0, 160)])
@pytest.mark.parametrize("bias_on_logits", [False, True])
def test_fused_route_plan_equals_route_then_plan(tokens, experts, k, e0, e1, bias_on_logits):
    from seventy.ops import kernels, latent_moe

    g = _gen(tokens * experts + k)
    logits = (torch.randn(tokens, experts, generator=g) * 2).cuda()
    logits[0, : experts // 2] = 0.5
    bias = (torch.randn(experts, generator=g) * 0.1).cuda() if tokens % 2 == 0 else None
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    for _ in range(2):
        ids, w, plan = latent_moe.moe_route_sigmoid_plan(logits, k, bias, 3.16, e0, e1, 8, counter,
                                                         bias_on_logits=bias_on_logits)
        rid, rw = latent_moe.moe_route_sigmoid(logits, k, bias, 3.16, bias_on_logits=bias_on_logits)
        assert torch.equal(ids, rid.reshape(-1)) and torch.equal(w, rw)
        ref = kernels.moe_plan(rid.reshape(-1), e0, e1, 8)
        n = int(ref[4])
        assert int(plan[4]) == n and plan[5] == ref[5]
        local = int((plan[3][:n]).sum())
        assert torch.equal(plan[0][:local], ref[0][:local])
        for a, b in zip(plan[1:4], ref[1:4]):
            assert torch.equal(a[:n], b[:n])
        assert int(counter) == 0


def test_relu2_clamp_matches_reference():
    from seventy.ops import latent_moe

    x = (torch.randn(37, 4096, generator=_gen(2)) * 20).half().cuda()
    for clamp in (16.0, 0.0):
        got = latent_moe.relu2_clamp(x, clamp)
        ref = latent_moe.relu2_clamp_reference(x, clamp).half()
        assert (got.float() - ref.float()).abs().max().item() <= 2 ** -10 * ref.float().abs().max().item()


def _mxfp4_stack(experts, n, k, seed, device="cuda", scale_group=16):
    """Random MXFP4 experts with row exponent spans up to 6, as an ExpertStack of their exact NVFP4 repack, plus
    their FP32 weights."""
    from seventy.model.moe import ExpertStack

    g = _gen(seed)
    packed = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, generator=g)
    scales = torch.randint(118, 125, (experts, n, k // 32), dtype=torch.uint8, generator=g)
    ws = [mxfp4.Mxfp4Weight(packed[e], scales[e]) for e in range(experts)]
    reps = [mxfp4.to_nvfp4(w) for w in ws]
    stack = ExpertStack(packed=torch.stack([r[0].packed for r in reps]).to(device),
                        scales=torch.stack([r[0].scales for r in reps]).to(device),
                        alpha=torch.stack([r[1] for r in reps]).to(device))
    stack.to_gemm(scale_group=scale_group)
    return stack, [mxfp4.dequantize(w).to(device) for w in ws]


@pytest.mark.parametrize("tokens", [1, 8, 64])
@pytest.mark.parametrize("scale_group", [16, 32])
def test_mxfp4_experts_clamped_relu2_decode(tokens, scale_group):
    from seventy.ops import kernels, latent_moe

    experts, e0, e1, k_top, hidden, width = 12, 2, 10, 4, 256, 1024
    up, up_w = _mxfp4_stack(e1 - e0, width, hidden, 5, scale_group=scale_group)
    down, down_w = _mxfp4_stack(e1 - e0, hidden, width, 6, scale_group=scale_group)
    assert torch.equal(down.dense(1, torch.float32), down_w[1])
    g = _gen(tokens)
    x = (torch.randn(tokens, hidden, generator=g)).half().cuda()
    ids = torch.stack([torch.randperm(experts, generator=g)[:k_top] for _ in range(tokens)]).int().cuda()
    pw = torch.rand(tokens * k_top, generator=g).cuda()
    plan = kernels.moe_plan(ids.reshape(-1), e0, e1, 8)
    pairs = tokens * k_top
    a = torch.zeros(pairs, width, dtype=torch.float16, device="cuda")
    latent_moe.moe_mma_act(x, k_top, up, plan, a, 8, 16.0)
    y = torch.zeros(pairs, hidden, dtype=torch.float32, device="cuda")
    latent_moe.moe_mma_act(a, 1, down, plan, y, 8, 0.0, pair_weight=pw, act=0)
    flat = ids.reshape(-1).tolist()
    for p, e in enumerate(flat):
        if not e0 <= e < e1:
            continue
        h = x[p // k_top].float() @ up_w[e - e0].T
        ref_a = latent_moe.relu2_clamp_reference(h, 16.0)
        assert (a[p].float() - ref_a).abs().max().item() <= 1e-3 * ref_a.abs().max().item() + 1e-3
        ref_y = (a[p].float() @ down_w[e - e0].T) * pw[p]
        assert (y[p] - ref_y).abs().max().item() <= 1e-4 * ref_y.abs().max().item() + 1e-5


@pytest.mark.parametrize("scale_group", [16, 32])
def test_mxfp4_experts_prefill_plan(scale_group):
    from seventy.ops import kernels, latent_moe

    experts, e0, e1, k_top, hidden, width, tokens = 8, 0, 8, 3, 128, 256, 100
    up, up_w = _mxfp4_stack(experts, width, hidden, 7, scale_group=scale_group)
    g = _gen(9)
    x = torch.randn(tokens, hidden, generator=g).half().cuda()
    ids = torch.stack([torch.randperm(experts, generator=g)[:k_top] for _ in range(tokens)]).int().cuda()
    plan, rows, local = kernels.moe_plan_large(ids.reshape(-1), e0, e1, 64)
    a = torch.zeros(int(local), width, dtype=torch.float16, device="cuda")
    latent_moe.moe_mma_act(x, k_top, up, plan, a, 64, 16.0, compact=2)
    flat = ids.reshape(-1).tolist()
    for p, e in enumerate(flat):
        h = x[p // k_top].float() @ up_w[e].T
        ref = latent_moe.relu2_clamp_reference(h, 16.0)
        assert (a[int(rows[p])].float() - ref).abs().max().item() <= 1e-3 * ref.abs().max().item() + 1e-3


@pytest.mark.parametrize("tokens,k,with_rows", [(1, 10, False), (64, 10, True), (5, 16, False)])
def test_latent_sum_and_norm(tokens, k, with_rows):
    from seventy.ops import latent_moe

    g = _gen(tokens)
    e0, e1, dim, experts = 3, 9, 768, 12
    ids = torch.randint(0, experts, (tokens * k,), generator=g).int().cuda()
    pairs = tokens * k
    rows = torch.randperm(pairs, generator=g).int().cuda() if with_rows else None
    y = torch.randn(pairs, dim, generator=g).cuda()
    weight = (torch.rand(dim, generator=g) + 1.5).cuda()
    got = latent_moe.moe_latent_norm(y, ids, k, e0, e1, weight, 1e-5, rows=rows)
    ref = latent_moe.moe_latent_norm_reference(y, ids, k, e0, e1, weight, 1e-5, rows=rows)
    torch.testing.assert_close(got.float(), ref, rtol=2e-3, atol=2e-3)
    sums = latent_moe.moe_latent_sum(y, ids, k, e0, e1, rows=rows)
    again = latent_moe.moe_latent_norm(None, None, k, 0, 0, weight, 1e-5, sums=sums)
    assert torch.equal(again, got)


def _block_weight(n, k, seed, span=4):
    g = _gen(seed)
    w = (torch.randn(n, k, generator=g) * 0.02).bfloat16()
    e = torch.randint(-14, -14 + span + 1, (n, k // 32), generator=g)
    amax = w.float().view(n, -1, 32).abs().amax(-1)
    e = torch.maximum(e, torch.ceil(torch.log2(amax / 448.0)).long())
    return w, torch.exp2(e.float())


def test_fp8_block_weight_matches_vllm_quantization():
    from seventy.ops import latent_moe

    w, s = _block_weight(96, 256, 1)
    fw = latent_moe.Fp8BlockWeight.from_scaled(w.cuda(), s.cuda())
    q = (w.float().view(96, -1, 32) / s[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    ref = (q * s[..., None]).view(96, 256)
    assert torch.equal(fw.dequantize().cpu(), ref)
    scaled = fw.scaled_fp16().float() * fw.col_scale[:96, None]
    assert torch.equal(scaled.cpu(), ref)


@pytest.mark.parametrize("m", [1, 5, 16, 33, 64])
@pytest.mark.parametrize("n,k", [(256, 3072), (4096, 3072), (3072, 4096), (512, 3072)])
def test_fp8_block_gemm_matches_fp32_products(m, n, k):
    from seventy.ops import latent_moe

    w, s = _block_weight(n, k, n + k)
    fw = latent_moe.Fp8BlockWeight.from_scaled(w.cuda(), s.cuda())
    dense = fw.dequantize().double()
    x = torch.randn(m, k, generator=_gen(m)).half().cuda()
    ref = x.double() @ dense.T
    got = latent_moe.fp8_block_gemm(x, fw, out_fp32=True)
    tol = 1e-5 * ref.abs().max().item()
    assert (got.double() - ref).abs().max().item() <= tol
    for config in ((4, 1, 0), (4, 3, 0), (4, 1, 1), (4, 5, 1), (8, 2, 1), (2, 1, 1)):
        again = latent_moe.fp8_block_gemm(x, fw, out_fp32=True, config=config)
        assert (again.double() - ref).abs().max().item() <= tol, config
    act = latent_moe.fp8_block_gemm(x, fw, act=1, clamp=16.0)
    ref_act = latent_moe.relu2_clamp_reference(ref.float(), 16.0)
    assert (act.float() - ref_act).abs().max().item() <= 1e-3 * ref_act.abs().max().item() + 1e-4


def test_fp8_block_linear_prefill_and_refusal():
    from seventy.ops import latent_moe

    w, s = _block_weight(320, 1024, 3)
    fw = latent_moe.Fp8BlockWeight.from_scaled(w.cuda(), s.cuda())
    x = torch.randn(300, 1024, generator=_gen(4)).half().cuda()
    ref = x.double() @ fw.dequantize().double().T
    got = latent_moe.fp8_block_linear(x, fw, out_fp32=True)
    assert (got.double() - ref).abs().max().item() <= 1e-3 * ref.abs().max().item()
    wide = torch.zeros(32, 64, dtype=torch.uint8)
    wide[0, 0] = wide[0, 32] = 0x38
    exps = torch.zeros(32, 2, dtype=torch.int32)
    exps[0, 1] = -15
    with pytest.raises(ValueError):
        latent_moe.Fp8BlockWeight.from_fp8(wide.cuda(), exps.cuda())
    exps[0, 1] = -14
    latent_moe.Fp8BlockWeight.from_fp8(wide.cuda(), exps.cuda())


@pytest.mark.parametrize("act,clamp", [(0, 0.0), (1, 16.0), (1, 0.0)])
def test_fp8_block_linear_prefill_in_fp16_with_the_activation(act, clamp):
    from seventy.ops import latent_moe

    w, s = _block_weight(320, 1024, 5)
    fw = latent_moe.Fp8BlockWeight.from_scaled(w.cuda(), s.cuda())
    x = torch.randn(300, 1024, generator=_gen(6)).half().cuda()
    y = (x.double() @ fw.dequantize().double().T).float()
    ref = (latent_moe.relu2_clamp_reference(y, clamp) if act else y).half().float()
    got = latent_moe.fp8_block_linear(x, fw, act=act, clamp=clamp)
    assert got.dtype == torch.float16
    assert (got.float() - ref).abs().max().item() <= 2e-3 * ref.abs().max().item()
    raw = torch.randn(70, 36, generator=_gen(7)).cuda()
    cols = torch.rand(36, generator=_gen(8)).cuda() + 0.5
    want = latent_moe.relu2_clamp_reference(raw * cols, 4.0)
    got = latent_moe.scale_act_f16(raw, cols, 1, 4.0).float()
    assert (got - want).abs().max().item() <= 1e-3 * want.abs().max().item()



@pytest.mark.parametrize("m", [1, 8, 24, 48, 64, 130])
def test_q8_block_weight_is_dense_q8_and_its_gemm_is_exact(m):
    from seventy.model.layers import Linear
    from seventy.ops import kernels, latent_moe

    n, k = 320, 1536
    g = _gen(m)
    w = (torch.randn(n, k, generator=g) * 0.03).half().cuda()
    w[3, :32] = 0
    qw = latent_moe.Fp8BlockWeight.from_q8(w)
    q8 = Linear.dense_q8(w)
    ref_blocks = kernels.gguf_dequant(kernels.gguf_untile(q8.gguf[0][0], k), "Q8_0", k).float()
    got = qw.dequantize()
    assert (got - ref_blocks).abs().max().item() <= 2.0**-11 * ref_blocks.abs().max().item()
    x = torch.randn(m, k, generator=g).half().cuda()
    ref = x.double() @ got.double().T
    y = latent_moe.fp8_block_linear(x, qw, out_fp32=True)
    assert (y.double() - ref).abs().max().item() <= 1e-5 * ref.abs().max().item() + (1e-3 if m > 64 else 0)
    if m <= 64:
        for config in ((4, 1, 0), (8, 3, 0), (4, 2, 1)):
            again = latent_moe.fp8_block_gemm(x, qw, out_fp32=True, config=config)
            assert (again.double() - ref).abs().max().item() <= 1e-5 * ref.abs().max().item()
