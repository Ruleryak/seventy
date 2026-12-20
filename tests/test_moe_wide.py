"""The wide expert kernel of prefill plans (csrc/moe_wide.cu, seventy_moe_mma_wide): seventy_moe_mma_act takes it for
slots of 64 rows. Its outputs must be bitwise equal to the kernel of the 32-row slots (moe_mma_kernel with 4
m-tiles), whose products per output run in the same order."""

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


def _stack(experts, n, k, seed, scale_group):
    """Random MXFP4 experts (exact NVFP4 repack) as an ExpertStack for the tensor-core kernels."""
    from seventy import mxfp4
    from seventy.model.moe import ExpertStack

    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, generator=g)
    scales = torch.randint(118, 125, (experts, n, k // 32), dtype=torch.uint8, generator=g)
    reps = [mxfp4.to_nvfp4(mxfp4.Mxfp4Weight(packed[e], scales[e])) for e in range(experts)]
    stack = ExpertStack(packed=torch.stack([r[0].packed for r in reps]).cuda(),
                        scales=torch.stack([r[0].scales for r in reps]).cuda(),
                        alpha=torch.stack([r[1] for r in reps]).cuda())
    stack.to_gemm(scale_group=scale_group)
    return stack


@pytest.mark.parametrize("scale_group", [16, 32])
@pytest.mark.parametrize("n,k", [(320, 256), (96, 512), (4096, 128)])
@pytest.mark.parametrize("act,compact,weighted", [(1, 2, False), (0, 3, True), (0, 0, True), (0, 2, False)])
def test_wide_slots_equal_the_32_row_kernel(scale_group, n, k, act, compact, weighted):
    from seventy.ops import kernels, latent_moe

    experts, e0, e1, k_top, tokens = 9, 1, 8, 3, 300
    stack = _stack(e1 - e0, n, k, 5, scale_group)
    g = torch.Generator().manual_seed(7)
    ids = torch.stack([torch.randperm(experts, generator=g)[:k_top] for _ in range(tokens)]).int().cuda().reshape(-1)
    ids[:120] = 4
    pairs = ids.numel()
    x_tok = (torch.randn(tokens, k, generator=g) * 0.5).half().cuda()
    x_pair = (torch.randn(pairs, k, generator=g) * 0.5).half().cuda()
    pw = torch.rand(pairs, generator=g).cuda() if weighted else None
    dtype = torch.float32 if weighted else torch.float16
    outs = []
    for per in (64, 32):
        plan, rows, _ = kernels.moe_plan_large(ids, e0, e1, per)
        if compact & 1:
            x, row_div = x_pair[plan[0].long()].contiguous(), 1
        else:
            x, row_div = x_tok, k_top
        out = torch.full((pairs, n), float("nan"), dtype=dtype, device="cuda")
        latent_moe.moe_mma_act(x, row_div, stack, plan, out, per, 16.0, pair_weight=pw,
                               compact=compact, act=act)
        local = rows >= 0
        picked = rows.long() if compact & 2 else torch.arange(pairs, device="cuda")
        outs.append((out, picked, local))
    (wide, rows64, local), (narrow, rows32, _) = outs
    assert int(local.sum()) > 0
    a = wide[rows64[local]]
    b = narrow[rows32[local]]
    assert not torch.isnan(a).any()
    assert torch.equal(a.view(torch.int32 if weighted else torch.int16),
                       b.view(torch.int32 if weighted else torch.int16))
