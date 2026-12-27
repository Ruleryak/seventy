"""The mixture-of-experts kernels (csrc/moe.cu): the plan sorts the pairs of the local experts by expert, in a
stable order, into slots; the grouped GEMM gives each pair its expert's product, for NVFP4 and FP16 weights, the
same as a PyTorch product of the dequantized weights."""

import pytest
import torch

from seventy import nvfp4
from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


def routes(tokens, k, experts, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(experts, generator=g)[:k] for _ in range(tokens)]).int().cuda()


@pytest.mark.parametrize("tokens,k,experts,e0,e1", [(1, 8, 256, 0, 256), (40, 8, 256, 64, 128), (64, 10, 512, 0, 171),
                                                    (3, 8, 16, 5, 9)])
def test_plan_sorts_local_pairs_into_slots(tokens, k, experts, e0, e1):
    from seventy.ops import kernels

    ids = routes(tokens, k, experts, tokens).reshape(-1)
    order, slot_expert, slot_start, slot_count, num, max_slots = kernels.moe_plan(ids, e0, e1)
    flat = ids.cpu().tolist()
    local = sorted((e - e0, p) for p, e in enumerate(flat) if e0 <= e < e1)
    n = len(local)
    assert order[:n].cpu().tolist() == [p for _, p in local]
    s = int(num.item())
    seen = []
    for i in range(s):
        e, a, c = int(slot_expert[i]), int(slot_start[i]), int(slot_count[i])
        assert 1 <= c <= kernels.MOE_ROWS_PER_SLOT
        assert all(flat[p] - e0 == e for p in order[a : a + c].cpu().tolist())
        seen += order[a : a + c].cpu().tolist()
    assert sorted(seen) == sorted(p for _, p in local) and s <= max_slots


@pytest.mark.parametrize("fmt", ["nvfp4", "fp16"])
@pytest.mark.parametrize("tokens,k,n,kk", [(1, 8, 1024, 2048), (37, 8, 2048, 512), (64, 10, 1280, 2560)])
def test_grouped_gemm_matches_dense_products(fmt, tokens, k, n, kk):
    from seventy.ops import kernels

    experts, e0, e1 = 16, 4, 12
    g = torch.Generator().manual_seed(3)
    ids = routes(tokens, k, experts, 7)
    x = (torch.randn(tokens, kk, generator=g) * 0.5).half().cuda()
    dense = []
    if fmt == "nvfp4":
        parts = [nvfp4.quantize(torch.randn(n, kk, generator=g)) for _ in range(e1 - e0)]
        packed = torch.stack([p.packed for p in parts]).cuda()
        scales = torch.stack([p.scales for p in parts]).cuda()
        alpha = torch.stack([torch.full((n,), 1.0 / p.global_scale) for p in parts]).float().cuda()
        dense = [nvfp4.dequantize(p, torch.float32).cuda() for p in parts]
        weight = packed
    else:
        weight = (torch.randn(e1 - e0, n, kk, generator=g) * 0.05).half().cuda()
        scales = alpha = None
        dense = [weight[e].float() for e in range(e1 - e0)]
    plan = kernels.moe_plan(ids.reshape(-1), e0, e1)
    pw = torch.rand(tokens * k, generator=g).cuda()
    got16 = kernels.moe_gemm(x, k, weight, scales, alpha, plan, tokens * k)
    got32 = kernels.moe_gemm(x, k, weight, scales, alpha, plan, tokens * k, pair_weight=pw)
    flat = ids.reshape(-1).cpu().tolist()
    for p, e in enumerate(flat):
        if not e0 <= e < e1:
            assert not got16[p].any() and not got32[p].any()
            continue
        ref = x[p // k].float() @ dense[e - e0].T
        tol = 2e-3 * ref.abs().max().item() + 1e-3
        assert (got16[p].float() - ref).abs().max().item() < tol + 2e-3 * ref.abs().max().item()
        assert (got32[p] - ref * pw[p]).abs().max().item() < tol


@pytest.mark.parametrize("tokens,experts,k", [(1, 256, 8), (40, 256, 8), (64, 512, 10), (3, 16, 4)])
@pytest.mark.parametrize("renorm", [True, False])
def test_route_matches_softmax_topk(tokens, experts, k, renorm):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(tokens + experts)
    logits = (torch.randn(tokens, experts, generator=g) * 2).cuda()
    ids, w = kernels.moe_route(logits, k, renorm)
    probs = torch.softmax(logits, dim=-1)
    want_w, want_ids = torch.topk(probs, k, dim=-1)
    if renorm:
        want_w = want_w / want_w.sum(-1, keepdim=True)
    assert torch.equal(ids.long(), want_ids)
    torch.testing.assert_close(w, want_w, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("tokens", [1, 5, 64])
def test_route_reads_strided_logits_and_breaks_ties_low(tokens):
    """Logits that are the first columns of a wider product (row stride > experts), with exact ties."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(tokens)
    wide = (torch.randint(-3, 4, (tokens, 513), generator=g).float()).cuda()
    ids, w = kernels.moe_route(wide, 10, True, experts=512)
    logits = wide[:, :512].cpu()
    for t in range(tokens):
        order = sorted(range(512), key=lambda e: (-logits[t, e].item(), e))[:10]
        assert ids[t].tolist() == order
        picked = logits[t, order]
        torch.testing.assert_close(w[t].cpu(), torch.softmax(picked, -1), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shared", [True, False])
def test_finish_adds_local_picks_and_the_gated_shared_expert(shared):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(int(shared))
    t, k, dim, e0, e1 = 6, 10, 256, 128, 256
    ids = torch.randint(0, 512, (t * k,), generator=g, dtype=torch.int32)
    y = torch.randn(t * k, dim, generator=g)
    y[(ids < e0) | (ids >= e1)] = float("nan")
    sh = torch.randn(t, dim, generator=g).half()
    gate = torch.randn(t, 3, generator=g)
    out = kernels.moe_finish(y.cuda(), ids.cuda(), k, e0, e1, sh.cuda() if shared else None,
                             gate.cuda()[:, 1] if shared else None)
    local = ((ids >= e0) & (ids < e1)).view(t, k, 1)
    want = torch.where(local, y.view(t, k, dim), torch.zeros(())).sum(1)
    if shared:
        want = want + sh.float() * torch.sigmoid(gate[:, 1:2])
    torch.testing.assert_close(out.float().cpu(), want.half().float(), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("tokens,experts,k,e0,e1", [(1, 256, 8, 0, 256), (40, 256, 8, 0, 256), (64, 512, 10, 0, 171),
                                                     (5, 16, 4, 5, 9)])
def test_route_plan_is_route_then_plan(tokens, experts, k, e0, e1):
    """seventy_moe_route_plan gives the ids, weights and plan of moe_route then moe_plan, bit for bit (strided
    logits, ties)."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(tokens + experts)
    wide = torch.randint(-6, 7, (tokens, experts + 3), generator=g).float().cuda() * 0.5
    ids, w = kernels.moe_route(wide, k, True, experts=experts)
    plan = kernels.moe_plan(ids.reshape(-1), e0, e1, 8)
    fids, fw, fplan = kernels.moe_route_plan(wide, k, True, experts, e0, e1, 8)
    assert torch.equal(fids, ids.reshape(-1)) and torch.equal(fw, w)
    n = int(plan[4])
    assert int(fplan[4]) == n and fplan[5] == plan[5]
    assert torch.equal(fplan[0][: (ids >= e0).logical_and(ids < e1).sum()], plan[0][: (ids >= e0).logical_and(
        ids < e1).sum()])
    for a, b in zip(fplan[1:4], plan[1:4]):
        assert torch.equal(a[:n], b[:n])


@pytest.mark.parametrize("t, k, dim", [(5, 8, 2048), (1, 16, 2048), (70, 8, 2048), (3, 10, 4096), (2, 8, 512)])
@pytest.mark.parametrize("shared", [True, False])
def test_finish_norm_is_finish_then_rms_norm(shared, t, k, dim):
    """seventy_moe_finish_norm gives the output and the residual of moe_finish then rms_norm with the residual, bit
    for bit: on several blocks per token (up to 64 tokens) and on one block per token (70 tokens)."""
    from seventy import ops
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(7 + int(shared) + t)
    e0, e1 = 0, 256
    ids = torch.randint(0, 256, (t * k,), generator=g, dtype=torch.int32).cuda()
    y = torch.randn(t * k, dim, generator=g).cuda()
    sh = torch.randn(t, dim, generator=g).half().cuda() if shared else None
    gate = torch.randn(t, 2, generator=g).cuda()[:, 1] if shared else None
    res = torch.randn(t, dim, generator=g).half().cuda()
    weight = (torch.rand(dim, generator=g) + 0.5).cuda()
    want, want_res = ops.rms_norm(kernels.moe_finish(y, ids, k, e0, e1, sh, gate), weight, 1e-6, res.clone())
    got, got_res = kernels.moe_finish(y, ids, k, e0, e1, sh, gate, norm=(weight, 1e-6, res))
    assert torch.equal(got, want) and torch.equal(got_res, want_res)


@pytest.mark.parametrize("fmt", ["fp16", "nvfp4", "nvfp4-offload", "nvfp4-cache"])
def test_gpu_moe_matches_the_per_expert_loop(fmt):
    """MoE._small (one product for the router and the shared gate, warp route, moe_finish) and MoE._large (the
    prefill path: compact rows, the PyTorch plan) against the per-expert loop (MoE._loop) on random experts of a
    small config, FP16 (seventy_moe_gemm) or NVFP4 repacked for the tensor cores (seventy_moe_mma; offload: 6 of
    the 16 experts in pinned host memory, read over PCIe; cache: 8 resident, 3 GPU slots for the other 8, over 40
    more decode steps), with BF16 router weights that need the power-of-two scale."""
    from types import SimpleNamespace

    from seventy.model.moe import ExpertCache, ExpertStack, MoE

    g = torch.Generator().manual_seed(3)
    hidden, width, experts, local = 256, 64, 32, 16
    m = MoE.__new__(MoE)
    m.cache = None
    m.cfg = SimpleNamespace(num_experts=experts, experts_per_token=4, norm_topk_prob=True)
    m.top_k, m.e0, m.e1, m.dtype, m.device = 4, 8, 24, torch.float16, torch.device("cuda")
    router = (torch.randn(experts, hidden, generator=g) * 0.05).bfloat16().float()
    router[0, :8] = torch.tensor([5e-8, -7e-8, 3e-7, 2.375, -1.5, 1e-6, 0.0, 4e-5]).bfloat16().float()
    m.router = router.cuda()
    m.shared_gate = (torch.randn(1, hidden, generator=g) * 0.05).bfloat16().float().cuda()
    m.gates, m.gate_scale = None, 1.0
    want_logits = torch.cat((m.router, m.shared_gate))
    assert m.use_fp16_gates() and m.gate_scale < 1.0
    assert torch.equal(torch.cat((m.router, m.shared_gate)).float() * m.gate_scale, want_logits)
    if fmt == "fp16":
        m.gate_up = ExpertStack(weight=(torch.randn(local, 2 * width, hidden, generator=g) * 0.05).half().cuda())
        m.down = ExpertStack(weight=(torch.randn(local, hidden, width, generator=g) * 0.05).half().cuda())
    else:
        def nv(n, k):
            return ExpertStack(packed=torch.randint(0, 256, (local, n, k // 2), generator=g, dtype=torch.uint8).cuda(),
                               scales=torch.randint(0x30, 0x40, (local, n, k // 16), generator=g,
                                                    dtype=torch.uint8).cuda(),
                               alpha=(torch.rand(local, n, generator=g) * 0.002 + 0.0005).cuda())

        m.gate_up, m.down = nv(2 * width, hidden), nv(hidden, width)
        resident = {"nvfp4-offload": list(range(10)), "nvfp4-cache": [1, 3, 5, 7, 9, 11, 13, 15]}.get(fmt)
        pool = 3 if fmt == "nvfp4-cache" else 0
        m.gate_up.to_gemm(resident, pool)
        m.down.to_gemm(resident, pool)
        if resident:
            assert m.gate_up.host[0].is_pinned() and m.gate_up.gemm_ptrs is not None
        if pool:
            m.cache = ExpertCache(m.gate_up, m.down, [0, 2, 4, 6, 8, 10, 12, 14])
            assert m.cache.residents() == [0, 2, 4]
    wgu = (torch.randn(2 * width, hidden, generator=g) * 0.05).half().cuda()
    wd = (torch.randn(hidden, width, generator=g) * 0.05).half().cuda()
    m.shared_gate_up = lambda x: x @ wgu.T
    m.shared_down = lambda x: x @ wd.T
    steps = (1, 7, 64, 300) + ((1, 2, 5, 1, 3) * 8 if fmt == "nvfp4-cache" else ())
    for tokens in steps:
        x = torch.randn(tokens, hidden, generator=g).half().cuda()
        got = m(x)
        ids, weights = m.route(x)
        want = m._loop(x, ids, weights, m._shared(x)).to(torch.float16)
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-3, atol=2e-3)
    if fmt == "nvfp4-cache":
        owners = m.cache.residents()
        assert sorted(e for e in owners if e >= 0) == sorted(set(e for e in owners if e >= 0))
        assert all(e in m.gate_up.host_index for e in owners if e >= 0)
        for stack in (m.gate_up, m.down):
            ptrs = stack.gemm_ptrs[0].tolist()
            for e in range(local):
                if e in stack.bank_index:
                    assert ptrs[e] == stack.gemm.wpk[stack.bank_index[e]].data_ptr()
                elif e in owners:
                    slot = stack.gemm.wpk[stack.on_gpu + owners.index(e)]
                    assert ptrs[e] == slot.data_ptr() and torch.equal(slot.cpu(), stack.host[0][stack.host_index[e]])
                else:
                    assert ptrs[e] == stack.host[0][stack.host_index[e]].data_ptr()


@pytest.mark.parametrize("pairs,per", [(30, 8), (3000, 8), (40960, 8)])
def test_large_plan_slots_cover_each_local_pair_once(pairs, per):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(pairs)
    ids = torch.randint(0, 512, (pairs,), generator=g, dtype=torch.int32).cuda()
    e0, e1 = 128, 256
    (order, se, ss, sc, num, max_slots), rows, local = kernels.moe_plan_large(ids, e0, e1, per)
    n = int(num.item())
    assert n <= max_slots and int(local) == int(((ids >= e0) & (ids < e1)).sum())
    seen = []
    for s in range(n):
        c = int(sc[s])
        assert 1 <= c <= per
        for r in range(int(ss[s]), int(ss[s]) + c):
            p = int(order[r])
            assert e0 + int(se[s]) == int(ids[p]) and int(rows[p]) == r
            seen.append(p)
    assert sorted(seen) == sorted(((ids >= e0) & (ids < e1)).nonzero().view(-1).tolist())


def _offloaded_moe(g, resident, pool, stage=0):
    """A small MoE (32 experts, ranks' local experts 8 .. 23, NVFP4 repacked) with the local experts outside
    resident in pinned host memory and pool GPU slots (stage of them for the prefetch)."""
    from types import SimpleNamespace

    from seventy.model.moe import ExpertCache, ExpertStack, MoE

    hidden, width, experts, local = 256, 64, 32, 16
    m = MoE.__new__(MoE)
    m.cache = None
    m.cfg = SimpleNamespace(num_experts=experts, experts_per_token=4, norm_topk_prob=True)
    m.top_k, m.e0, m.e1, m.dtype, m.device = 4, 8, 24, torch.float16, torch.device("cuda")
    m.router = (torch.randn(experts, hidden, generator=g) * 0.05).bfloat16().float().cuda()
    m.shared_gate = (torch.randn(1, hidden, generator=g) * 0.05).bfloat16().float().cuda()
    m.gates, m.gate_scale = None, 1.0
    m.use_fp16_gates()

    def nv(n, k):
        return ExpertStack(packed=torch.randint(0, 256, (local, n, k // 2), generator=g, dtype=torch.uint8).cuda(),
                           scales=torch.randint(0x30, 0x40, (local, n, k // 16), generator=g, dtype=torch.uint8).cuda(),
                           alpha=(torch.rand(local, n, generator=g) * 0.002 + 0.0005).cuda())

    m.gate_up, m.down = nv(2 * width, hidden), nv(hidden, width)
    m.gate_up.to_gemm(resident, pool)
    m.down.to_gemm(resident, pool)
    if pool:
        m.cache = ExpertCache(m.gate_up, m.down, [e for e in range(local) if e not in resident], stage=stage)
    wgu = (torch.randn(2 * width, hidden, generator=g) * 0.05).half().cuda()
    wd = (torch.randn(hidden, width, generator=g) * 0.05).half().cuda()
    m.shared_gate_up = lambda x: x @ wgu.T
    m.shared_down = lambda x: x @ wd.T
    return m


def test_prefill_stage_feeds_each_layer_its_experts():
    """Three MoE layers with offloaded experts share a PrefillStage: prefill steps (MoE._large) read each layer's
    host experts from the bank the stage copied them into (one layer ahead, on its copy stream), in layer order over
    several passes and mixed with decode steps that move experts between the slots, and match the per-expert loop."""
    from seventy.model.moe import PrefillStage

    g = torch.Generator().manual_seed(11)
    layers = [_offloaded_moe(g, list(range(0, 16, 3)), pool) for pool in (0, 2, 4)]
    stage = PrefillStage(layers)
    assert [m.stage_index for m in layers] == [0, 1, 2]
    for rnd in range(3):
        for m in layers:
            tokens = (300, 90, 5)[(rnd + m.stage_index) % 3]
            x = torch.randn(tokens, 256, generator=g).half().cuda()
            got = m(x)
            ids, weights = m.route(x)
            want = m._loop(x, ids, weights, m._shared(x)).to(torch.float16)
            torch.testing.assert_close(got.float(), want.float(), rtol=2e-3, atol=2e-3)
    assert stage.held[0] in (0, 2) and stage.held[1] == 1


def test_prefill_stage_follows_the_visit_order():
    """Layers that a forward pass visits more than once (Inkling 2's loop core): with order, the stage copies the
    next visit's layer after each layer, so the visits of layers 1 and 2 that take turns find their experts in their
    banks without a copy (in layer order, each turn from 2 back to 1 would copy both again); the next pass copies
    layer 0 (its bank held layer 2) and then layer 2 once. The outputs match the per-expert loop."""
    from seventy.model.moe import PrefillStage

    g = torch.Generator().manual_seed(12)
    layers = [_offloaded_moe(g, list(range(0, 16, 3)), pool) for pool in (0, 2, 4)]
    order = [0, 1, 2, 1, 2, 1, 2]
    stage = PrefillStage(layers, order)
    copies = []
    copy = stage._copy
    stage._copy = lambda i, b: (copies.append(i), copy(i, b))
    for _ in range(2):
        for i in order:
            m = layers[i]
            x = torch.randn(130, 256, generator=g).half().cuda()
            got = m(x)
            ids, weights = m.route(x)
            want = m._loop(x, ids, weights, m._shared(x)).to(torch.float16)
            torch.testing.assert_close(got.float(), want.float(), rtol=2e-3, atol=2e-3)
    assert copies == [0, 1, 2, 0, 2]


def test_cache_counts_every_local_pair():
    """With counting on, the expert cache adds each local (token, expert) pair of decode steps (in the plan kernel)
    and of prefill steps (count_prefill) to uses."""
    from seventy.model.moe import ExpertCache

    g = torch.Generator().manual_seed(5)
    m = _offloaded_moe(g, list(range(0, 16, 2)), 3)
    m.cache = ExpertCache(m.gate_up, m.down, [e for e in range(16) if e % 2], count=True)
    want = torch.zeros(16, dtype=torch.int64)
    for tokens in (1, 3, 200, 7, 64, 90, 2):
        x = torch.randn(tokens, 256, generator=g).half().cuda()
        ids, _ = m.route(x)
        local = ids.reshape(-1).long().cpu() - m.e0
        want += torch.bincount(local[(local >= 0) & (local < 16)], minlength=16)
        m(x)
    assert torch.equal(m.cache.uses.cpu().long(), want)


def _host_copy_in_slot(m, e, slot):
    """Whether pool slot `slot` of m holds host expert e (all four arrays)."""
    for stack in (m.gate_up, m.down):
        i = stack.host_index[e]
        for a, bank in enumerate((stack.gemm.wpk, stack.gemm.wsc)):
            if not torch.equal(bank[stack.on_gpu + slot].cpu(), stack.host[a][i]):
                return False
    return True


def test_prefetch_stages_ranked_host_experts_and_a_step_adopts_the_used_ones():
    """seventy_expert_prefetch copies the best-ranked local experts that are only in host memory into the stage
    slots and publishes them for the requested step; that step takes the one it uses into the pool (the least
    recently used slot it does not use becomes the stage slot, its expert goes back to host memory), leaves the
    other one staged, and gives the per-expert loop's outputs."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(31)
    m = _offloaded_moe(g, list(range(0, 16, 2)), 5, stage=2)
    c = m.cache
    assert c.stage == 2 and c.stage_slot.tolist() == [3, 4]
    assert c.residents() == [1, 3, 5, -1, -1]
    c.stamp[:3] = torch.tensor([5, 2, 9], dtype=torch.int32)
    c.clock.fill_(9)
    logits = torch.zeros(2, 33, device="cuda")
    for e, v in ((8 + 7, 9), (8 + 3, 8), (8 + 2, 7), (8 + 11, 6)):
        logits[0, e] = v
    for e, v in ((8 + 9, 9), (1, 8), (0, 7), (8 + 13, 5)):
        logits[1, e] = v
    kernels.expert_prefetch_request(c)
    kernels.expert_prefetch(logits, 32, 8, 24, 4, 2, c)
    torch.cuda.synchronize()
    assert c.mailbox.tolist() == [10, 10, 2, 0, 2, 7, 9]
    assert _host_copy_in_slot(m, 7, 3) and _host_copy_in_slot(m, 9, 4)
    assert c.residents() == [1, 3, 5, -1, -1]
    x = torch.randn(1, 256, generator=g).half().cuda()
    m.router.zero_()
    m.router[8 + 9] = 1.0
    m.router[8 + 0] = 0.5
    m.router[8 + 4] = 0.25
    m.router[8 + 6] = 0.125
    m.use_fp16_gates()
    x = x.abs() + 0.1
    ids, weights = m.route(x)
    assert sorted(ids.reshape(-1).tolist()) == [8, 12, 14, 17]
    got = m(x)
    want = m._loop(x, ids, weights, m._shared(x)).to(torch.float16)
    torch.testing.assert_close(got.float(), want.float(), rtol=3e-3, atol=3e-3)
    assert c.residents() == [1, -1, 5, -1, 9]
    assert c.stage_slot.tolist() == [3, 1]
    assert c.prefetch_counts() == (2, 1)
    assert c.slot_of.tolist()[9] == 4 and c.slot_of.tolist()[3] == -1
    assert int(m.gate_up.gemm_ptrs[0][9]) == m.gate_up.gemm.wpk[m.gate_up.on_gpu + 4].data_ptr()
    assert int(m.gate_up.gemm_ptrs[0][3]) == m.gate_up.host[0][m.gate_up.host_index[3]].data_ptr()


def _layers(seed, stage, count=4):
    g = torch.Generator().manual_seed(seed)
    return [_offloaded_moe(g, list(range(0, 16, 4)), 6, stage=stage) for _ in range(count)]


def _steps(seed, count, rows):
    g = torch.Generator().manual_seed(seed)
    return [[torch.randn(rows[i % len(rows)], 256, generator=g).half().cuda() for _ in range(4)] for i in range(count)]


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("ahead", [1, 2])
@pytest.mark.parametrize("delay", ["none", "side", "main"])
def test_prefetch_keeps_the_bits_of_steps_without_it(wait, ahead, delay, monkeypatch):
    """Four MoE layers with offloaded experts, linked for the decode prefetch, give over 40 decode steps of 1 to 16
    rows the same bits as the same layers without prefetch (a cache of more slots): whether the plan waits for the
    copies (wait) or takes only complete ones, and whether the side stream starts late (its copies are never complete
    in time: no expert is adopted; the side stream sleeps about 14 ms per step, longer than the host takes to issue
    the four layers) or the main stream is slow (every copy is complete in time). Each pass ends with join_prefetch,
    as a forward pass does."""
    from seventy.model import moe

    monkeypatch.setattr(moe, "PREFETCH_AHEAD", ahead)
    monkeypatch.setattr(moe, "PREFETCH_WAIT", wait)
    monkeypatch.setattr(moe, "EXPERT_PREFETCH", 2)
    base = _layers(41, 0)
    layers = _layers(41, 2)
    assert moe.link_prefetch(base) == 0
    assert moe.link_prefetch(layers) == 4 - ahead
    side = moe.side_stream(torch.device("cuda"), moe.PREFETCH_STREAM)
    adopted = 0
    for xs in _steps(42, 40, (1, 4, 16, 3, 8)):
        want = [m(x) for m, x in zip(base, xs)]
        before = [m.cache.stage_slot.tolist() for m in layers]
        got = []
        for i, (m, x) in enumerate(zip(layers, xs)):
            if delay == "side" and i == 0:
                with torch.cuda.stream(side):
                    torch.cuda._sleep(20_000_000)
            got.append(m(x))
            if delay == "main":
                torch.cuda._sleep(2_000_000)
        moe.join_prefetch(torch.device("cuda"))
        torch.cuda.synchronize()
        for a, b in zip(got, want):
            assert torch.equal(a, b)
        adopted += sum(m.cache.stage_slot.tolist() != b for m, b in zip(layers, before))
    assert not any(m.pf_pending for m in layers)
    if delay == "side" and not wait:
        assert adopted == 0
    else:
        assert adopted > 0


def test_prefetch_in_a_cuda_graph_keeps_the_bits():
    """The four linked layers captured in one CUDA graph (the prefetch on its side stream, joined at the end) give
    the bits of the layers without prefetch over 30 replays, and the replays adopt staged experts."""
    from seventy.model import moe

    moe_prefetch = (moe.PREFETCH_AHEAD, moe.PREFETCH_WAIT, moe.EXPERT_PREFETCH)
    try:
        moe.PREFETCH_AHEAD, moe.PREFETCH_WAIT, moe.EXPERT_PREFETCH = 1, False, 2
        base = _layers(51, 0)
        layers = _layers(51, 2)
        assert moe.link_prefetch(layers) == 3
        static = [torch.zeros(4, 256, dtype=torch.float16, device="cuda") for _ in layers]
        torch.cuda.synchronize()
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            [m(s) for m, s in zip(layers, static)]
            moe.join_prefetch(torch.device("cuda"))
        torch.cuda.current_stream().wait_stream(warm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = [m(s) for m, s in zip(layers, static)]
            moe.join_prefetch(torch.device("cuda"))
        adopted = 0
        for xs in _steps(52, 30, (4,)):
            before = [m.cache.stage_slot.tolist() for m in layers]
            for s, x in zip(static, xs):
                s.copy_(x)
            graph.replay()
            want = [m(x) for m, x in zip(base, xs)]
            torch.cuda.synchronize()
            for a, b in zip(outs, want):
                assert torch.equal(a, b)
            adopted += sum(m.cache.stage_slot.tolist() != b for m, b in zip(layers, before))
        assert adopted > 0
    finally:
        moe.PREFETCH_AHEAD, moe.PREFETCH_WAIT, moe.EXPERT_PREFETCH = moe_prefetch


@pytest.mark.parametrize("delay", ["none", "side", "main", "both"])
def test_prefetch_in_a_loop_keeps_the_bits(delay, monkeypatch):
    """Four linked MoE layers visited in three passes per forward pass (the core layers of a looped model: each layer
    requests the prefetch of the next one once per pass) give over 30 decode steps the bits of the same visits without
    prefetch, whether the side stream starts late in each pass, the main stream is slow, or both alternate; each
    forward pass ends with join_prefetch."""
    from seventy.model import moe

    monkeypatch.setattr(moe, "PREFETCH_AHEAD", 1)
    monkeypatch.setattr(moe, "PREFETCH_WAIT", False)
    monkeypatch.setattr(moe, "EXPERT_PREFETCH", 2)
    base = _layers(61, 0)
    layers = _layers(61, 2)
    assert moe.link_prefetch(layers) == 3
    side = moe.side_stream(torch.device("cuda"), moe.PREFETCH_STREAM)
    g = torch.Generator().manual_seed(62)
    for step in range(30):
        rows = (1, 4, 16, 3, 8)[step % 5]
        xs = [torch.randn(rows, 256, generator=g).half().cuda() for _ in range(12)]
        want = [base[v % 4](x) for v, x in enumerate(xs)]
        got = []
        for v, x in enumerate(xs):
            if delay in ("side", "both") and v % 4 == 0 and (delay == "side" or step % 2):
                with torch.cuda.stream(side):
                    torch.cuda._sleep(1_000_000)
            got.append(layers[v % 4](x))
            if delay in ("main", "both") and (delay == "main" or not step % 2):
                torch.cuda._sleep(300_000)
        moe.join_prefetch(torch.device("cuda"))
        torch.cuda.synchronize()
        for v, (a, b) in enumerate(zip(got, want)):
            assert torch.equal(a, b), (step, v)
    assert not any(m.pf_pending or m.pf_open for m in layers)
