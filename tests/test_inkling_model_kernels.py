"""The Inkling 2 model kernels (csrc/inkling_model.cu, seventy/ops/inkling_model.py) against their PyTorch definitions
in seventy/model/inkling2.py and seventy/model/moe.py, on small random inputs."""

import pytest
import torch

from seventy.model.inkling2 import BlockStates, MessageGate, mix, rms
from seventy.model.moe import sigmoid_route, situ_glu

pytestmark = pytest.mark.gpu

DIM = 2304


def _states(blocks: int, tokens: int, gen) -> tuple[BlockStates, torch.Tensor]:
    bs = BlockStates()
    for _ in range(blocks):
        bs.push(torch.randn(tokens, DIM, generator=gen) * 3)
    return bs, torch.randn(tokens, DIM, generator=gen) * 2


@pytest.mark.parametrize("blocks,queries,tokens", [(0, 1, 3), (1, 3, 5), (4, 1, 64), (5, 3, 2), (1, 48, 4)])
def test_mix(blocks, queries, tokens):
    from seventy.ops import inkling_model

    gen = torch.Generator().manual_seed(blocks * 100 + queries)
    bs, cur = _states(blocks, tokens, gen)
    query = torch.randn(queries, DIM, generator=gen) * 0.5
    weight = torch.rand(queries, DIM, generator=gen) + 0.5
    expected = mix(bs, cur, query)
    expected_normed = rms(expected, 1e-6, weight)
    stacked = torch.stack(bs.normed).cuda() if blocks else None
    cur_normed = torch.empty(tokens, DIM, device="cuda")
    got, normed = inkling_model.mix(stacked, cur.cuda(), query.cuda(), weight.cuda(), cur_normed=cur_normed)
    torch.testing.assert_close(got.cpu(), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(normed.float().cpu(), expected_normed, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(cur_normed.cpu(), rms(cur, 1e-6), atol=2e-5, rtol=2e-5)
    got, normed = inkling_model.mix(stacked, cur.cuda(), query.cuda(), weight.cuda(), query_major=True)
    torch.testing.assert_close(got.cpu(), expected.transpose(0, 1), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(normed.float().cpu(), expected_normed.transpose(0, 1), atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("tokens", [1, 5, 64, 300])
def test_rms(tokens):
    """ops.inkling_model.rms against model.inkling2.rms: FP32 rows without and with a weight, FP16 rows with a weight,
    and both from one launch (the first layer's block state and attention input), into a given output."""
    from seventy.ops import inkling_model

    gen = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, DIM, generator=gen) * 3
    w = torch.rand(DIM, generator=gen) + 0.5
    xc, wc = x.cuda(), w.cuda()
    got, none = inkling_model.rms(xc, f32=(1e-6, None))
    assert none is None
    torch.testing.assert_close(got.cpu(), rms(x, 1e-6), atol=2e-6, rtol=2e-6)
    got = inkling_model.rms(xc, f32=(1e-5, wc))[0]
    torch.testing.assert_close(got.cpu(), rms(x, 1e-5, w), atol=2e-6, rtol=2e-6)
    out = torch.empty(tokens, DIM, device="cuda")
    got32, got16 = inkling_model.rms(xc, (1e-6, None), (1e-5, wc), out=out)
    assert got32.data_ptr() == out.data_ptr()
    torch.testing.assert_close(got32.cpu(), rms(x, 1e-6), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(got16.float().cpu(), rms(x, 1e-5, w).half().float(), atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("tokens", [2, 8, 24, 64])
def test_rms_rows_do_not_depend_on_the_step(tokens):
    """Each row of ops.inkling_model.rms gets the same bits alone (a plain step) and in a call of more rows (a verify
    step). PyTorch's mean (model.inkling2.rms) gave 1 to 4 rows other bits in calls of 4 to 64 rows on a V100."""
    from seventy.ops import inkling_model

    gen = torch.Generator().manual_seed(100 + tokens)
    x = (torch.randn(tokens, DIM, generator=gen) * 3).cuda()
    w = (torch.rand(DIM, generator=gen) + 0.5).cuda()
    full32, full16 = inkling_model.rms(x, (1e-6, None), (1e-5, w))
    for j in range(tokens):
        one32, one16 = inkling_model.rms(x[j : j + 1], (1e-6, None), (1e-5, w))
        assert torch.equal(one32, full32[j : j + 1]), f"row {j}"
        assert torch.equal(one16, full16[j : j + 1]), f"row {j}"


@pytest.mark.parametrize("tokens", [1, 7, 64, 300])
def test_route(tokens):
    from seventy.model.moe import ROUTE_EPS
    from seventy.ops import latent_moe

    gen = torch.Generator().manual_seed(tokens)
    logits = torch.randn(tokens, 130, generator=gen) * 3
    bias = torch.randn(128, generator=gen) * 0.1
    ids, weights = sigmoid_route(logits[:, :128], bias, 8, 8.0)
    got_ids, got_weights = latent_moe.moe_route_sigmoid(logits.cuda()[:, :128], 8, bias.cuda(), 8.0, eps=ROUTE_EPS)
    order = torch.argsort(ids, dim=1)
    got_order = torch.argsort(got_ids.long().cpu(), dim=1)
    assert torch.equal(ids.gather(1, order), got_ids.long().cpu().gather(1, got_order))
    torch.testing.assert_close(got_weights.cpu().gather(1, got_order), weights.gather(1, order))


@pytest.mark.parametrize("rows", [1, 33, 512])
def test_situ(rows):
    from seventy.ops import inkling_model

    gen = torch.Generator().manual_seed(rows)
    gate_up = (torch.randn(rows, 2 * 1152, generator=gen) * 6).half()
    expected = situ_glu(gate_up.float(), 4.0, 25.0)
    got = inkling_model.situ(gate_up.cuda(), 4.0, 25.0)
    torch.testing.assert_close(got.float().cpu(), expected, atol=2e-3, rtol=2e-3)


class _Tensors:
    def __init__(self, gen, rank=64):
        self.t = {"down_weight": torch.randn(rank, 2 * DIM, generator=gen) * 0.02,
                  "forget_weight": torch.randn(DIM, rank, generator=gen) * 0.3,
                  "gain_weight": torch.randn(DIM, rank, generator=gen) * 0.3}

    def tensor(self, name):
        return self.t[name.rsplit(".", 1)[1]]


@pytest.mark.parametrize("gates,tokens", [(1, 1), (3, 5), (4, 64)])
def test_message_gates(gates, tokens):
    from seventy.ops import inkling_model

    gen = torch.Generator().manual_seed(gates * 10 + tokens)
    mods = [MessageGate(_Tensors(gen), "g.x", 1e-6, "cpu") for _ in range(gates)]
    x = torch.randn(gates, tokens, DIM, generator=gen)
    m = torch.randn(tokens, 4, DIM, generator=gen)
    weight = torch.rand(gates, DIM, generator=gen) + 0.5
    expected = torch.stack([rms(mods[g](x[g], m[:, g]), 1e-6, weight[g]) for g in range(gates)])
    down = torch.stack([g.down for g in mods]).cuda()
    fg = torch.stack([torch.cat((g.forget, g.gain)) for g in mods]).cuda()
    got = inkling_model.message_gates(x.cuda(), m.cuda().transpose(0, 1)[:gates], down, fg, weight.cuda(), 1e-6)
    torch.testing.assert_close(got.float().cpu(), expected, atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("gates,tokens", [(1, 1), (3, 5), (4, 16)])
def test_fused_message_gates(gates, tokens):
    from seventy.ops import inkling_model

    gen = torch.Generator().manual_seed(gates * 100 + tokens)
    mods = [MessageGate(_Tensors(gen), "g.x", 1e-6, "cpu") for _ in range(gates)]
    for g in mods:
        g.down, g.forget, g.gain = (w.bfloat16().float() for w in (g.down, g.forget, g.gain))
    x = torch.randn(gates, tokens, DIM, generator=gen)
    m = torch.randn(tokens, 4, DIM, generator=gen)
    weight = torch.rand(gates, DIM, generator=gen) + 0.5
    expected = torch.stack([rms(mods[g](x[g], m[:, g]), 1e-6, weight[g]) for g in range(gates)])
    down = torch.stack([g.down for g in mods]).bfloat16().cuda()
    fg = torch.stack([torch.stack((g.forget, g.gain)) for g in mods]).bfloat16().cuda()
    got = inkling_model.gates_fused(x.cuda(), m.cuda().transpose(0, 1)[:gates], down, fg, weight.cuda(), 1e-6)
    torch.testing.assert_close(got.float().cpu(), expected, atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("gates,tokens", [(3, 1), (1, 2), (3, 16), (4, 16)])
def test_fused_message_gates_are_repeatable(gates, tokens):
    """gates_fused gives the same bits in every run: the last block of a row sums the squares in a fixed order (an
    atomic sum over the blocks gave other bits in about 1 of 20 runs at 16 tokens)."""
    from seventy.ops import inkling_model

    gen = torch.Generator(device="cuda").manual_seed(gates * 1000 + tokens)
    x = torch.randn(gates, tokens, DIM, device="cuda", generator=gen) * 2
    m = torch.randn(gates, tokens, DIM, device="cuda", generator=gen)
    down = (torch.randn(gates, 64, 2 * DIM, device="cuda", generator=gen) * 0.02).bfloat16()
    fg = (torch.randn(gates, 2, DIM, 64, device="cuda", generator=gen) * 0.1).bfloat16()
    weight = torch.rand(gates, DIM, device="cuda", generator=gen) + 0.5
    first = inkling_model.gates_fused(x, m, down, fg, weight, 1e-6)
    for _ in range(100):
        assert torch.equal(inkling_model.gates_fused(x, m, down, fg, weight, 1e-6), first)


@pytest.mark.parametrize("tokens", [1, 2])
def test_moe_mma_situ_is_moe_mma_then_situ(tokens):
    """seventy_moe_mma_situ on experts whose gate and up rows alternate: the SiTU-GLU of each pair from the FP32
    products equals seventy_moe_mma (FP16 products) and the SiTU kernel on the same rows, to FP16 rounding."""
    from seventy import nvfp4
    from seventy.model.moe import ExpertStack
    from seventy.ops import inkling_model, kernels, latent_moe

    experts, k, width, hidden = 16, 8, 128, 512
    g = torch.Generator().manual_seed(tokens)
    parts = [nvfp4.quantize(torch.randn(2 * width, hidden, generator=g)) for _ in range(experts)]
    stack = ExpertStack(packed=torch.stack([p.packed for p in parts]).cuda(),
                        scales=torch.stack([p.scales for p in parts]).cuda(),
                        alpha=torch.stack([torch.full((2 * width,), 1.0 / p.global_scale)
                                           for p in parts]).float().cuda())
    stack.to_gemm()
    x = (torch.randn(tokens, hidden, generator=g) * 0.05).half().cuda()
    logits = torch.randn(tokens, experts, generator=g).cuda()
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    ids, _, plan = latent_moe.moe_route_sigmoid_plan(logits, k, torch.zeros(experts, device="cuda"), 1.0, 0, experts, 8,
                                                     counter, eps=1e-20)
    pairs = ids.numel()
    h = torch.empty(pairs, 2 * width, dtype=torch.float16, device="cuda")
    kernels.moe_mma(x, k, stack, plan, h, 8, warps=4)
    split = h.view(pairs, width, 2).transpose(1, 2).reshape(pairs, -1).contiguous()
    want = inkling_model.situ(split, 4.0, 25.0).float()
    got = torch.empty(pairs, width, dtype=torch.float16, device="cuda")
    kernels.moe_mma_situ(x, k, stack, plan, got, 8, 4.0, 25.0)
    torch.testing.assert_close(got.float(), want, rtol=1e-2, atol=1e-2 * want.abs().max().item())


@pytest.mark.parametrize("gates,tokens", [(3, 24), (3, 64), (1, 40)])
def test_fused_message_gates_take_more_tokens_on_the_row_path(gates, tokens):
    """gates_fused takes up to 256 / gates tokens on the kernel's row path (the row-invariant mode), with the result of
    the PyTorch definition, and each token gets the same bits alone and in the larger step."""
    from seventy.ops import inkling_model

    gen = torch.Generator().manual_seed(gates * 300 + tokens)
    mods = [MessageGate(_Tensors(gen), "g.x", 1e-6, "cpu") for _ in range(gates)]
    for g in mods:
        g.down, g.forget, g.gain = (w.bfloat16().float() for w in (g.down, g.forget, g.gain))
    x = torch.randn(gates, tokens, DIM, generator=gen)
    m = torch.randn(tokens, 4, DIM, generator=gen)
    weight = torch.rand(gates, DIM, generator=gen) + 0.5
    expected = torch.stack([rms(mods[g](x[g], m[:, g]), 1e-6, weight[g]) for g in range(gates)])
    down = torch.stack([g.down for g in mods]).bfloat16().cuda()
    fg = torch.stack([torch.stack((g.forget, g.gain)) for g in mods]).bfloat16().cuda()
    xc, mc, wc = x.cuda(), m.cuda().transpose(0, 1)[:gates], weight.cuda()
    got = inkling_model.gates_fused(xc, mc, down, fg, wc, 1e-6)
    torch.testing.assert_close(got.float().cpu(), expected, atol=3e-3, rtol=3e-3)
    for t in range(tokens):
        one = inkling_model.gates_fused(xc[:, t : t + 1], mc[:, t : t + 1], down, fg, wc, 1e-6)
        assert torch.equal(one, got[:, t : t + 1]), f"token {t}"
