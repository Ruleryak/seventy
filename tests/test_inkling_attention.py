"""The attention of Inkling 2: the PyTorch reference (seventy.ops.inkling_reference) against the transformers modules
on the CPU, and the kernels (seventy.ops.inkling) against the reference on the GPU."""

import math

import pytest
import torch

from seventy.ops import inkling_reference as IR

HIDDEN, HQ, HKV, D, DREL, WINDOW = 256, 6, 2, 128, 16, 64


def hf_config(window: int = WINDOW):
    """A small Inkling2 text config with the attention shapes of Inkling-2-Mini (head size 128, d_rel 16)."""
    from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig

    cfg = Inkling2TextConfig(hidden_size=HIDDEN, num_hidden_layers=2, num_attention_heads=HQ, num_key_value_heads=HKV,
                             head_dim=D, swa_num_attention_heads=HQ, swa_num_key_value_heads=HKV, swa_head_dim=D,
                             sliding_window_size=window, rel_extent=window, log_scaling_n_floor=40,
                             layer_types=["hybrid_sliding", "hybrid"])
    cfg._attn_implementation = "eager"
    return cfg


def hf_attention(is_global: bool, seed: int = 0):
    """An Inkling2 attention module (sliding or full) with random weights in FP32."""
    from transformers.models.inkling2.modeling_inkling2 import Inkling2FullAttention, Inkling2SlidingAttention

    torch.manual_seed(seed)
    cfg = hf_config()
    mod = (Inkling2FullAttention if is_global else Inkling2SlidingAttention)(cfg, 1 if is_global else 0).float()
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if name.endswith("scale"):
                p.copy_(1.0 + 0.5 * torch.rand_like(p))
            elif name.endswith("proj") and p.dim() == 2 and p.shape[0] == DREL:
                p.copy_(torch.randn_like(p) * 0.5)
            elif "static_weight" in name or "conv1d" in name:
                p.copy_(torch.randn_like(p) * 0.6)
            else:
                p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]))
    return cfg, mod


def module_weights(mod, is_global: bool) -> dict:
    """The weights of an attention module in the layout of seventy.ops.inkling_reference."""
    w = {
        "wq": mod.q_proj.linear.weight, "q_scale": mod.q_proj.norm.scale,
        "wr": mod.relative_position_bias.linear.weight, "r_scale": mod.relative_position_bias.norm.scale,
        "proj": mod.relative_position_bias.proj, "ws": mod.sink_proj.weight, "wg": mod.o_proj.gate_proj.weight,
        "wo": mod.o_proj.linear.weight, "wk": mod.k_proj.linear.weight, "wv": mod.v_proj.linear.weight,
    }
    for name, proj in (("k", mod.k_proj), ("v", mod.v_proj)):
        if is_global:
            w[f"{name}_conv"] = proj.sconv.static_weight.T.contiguous()
            w[f"{name}_taps"] = proj.sconv.weight_proj.weight
        else:
            w[f"{name}_conv"] = proj.sconv.conv1d.weight[:, 0].flip(-1).contiguous()
    return {k: v.detach().float() for k, v in w.items()}


def hf_forward(cfg, mod, xq, xk, xv, is_global: bool) -> torch.Tensor:
    """The module output [T, HIDDEN] for one sequence of T tokens from position 0, without a cache."""
    t = xq.shape[0]
    pos = torch.arange(t)
    dist = pos[:, None] - pos[None, :]
    masked = dist < 0
    if not is_global:
        masked = masked | (dist >= cfg.sliding_window_size)
    mask = torch.zeros(1, 1, t, t).masked_fill(masked, float("-inf"))
    kw = dict(attention_mask=mask, relative_distance=dist, position_ids=pos[None])
    with torch.no_grad():
        if is_global:
            out, _ = mod(xq[None], xk[None], xv[None], **kw)
        else:
            out, _ = mod(xq[None], **kw)
    return out[0]


class Paged:
    """A paged KV cache and convolution states for a few sequences, in the reference layout."""

    def __init__(self, seqs: int, tokens: int, block_size: int, dtype, device="cpu", seed: int = 1):
        g = torch.Generator().manual_seed(seed)
        self.block_size = block_size
        per = -(-tokens // block_size)
        blocks = seqs * per + 1
        perm = torch.randperm(blocks, generator=g)
        self.tables = perm[: seqs * per].view(seqs, per).int().to(device)
        self.k = torch.zeros(blocks, block_size, HKV, D, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.ks = self.vs = None
        if dtype == torch.int8:
            self.ks = torch.zeros(blocks, block_size, HKV, dtype=torch.float32, device=device)
            self.vs = torch.zeros_like(self.ks)
        self.k_state = torch.zeros(seqs + 1, HKV * D, 3, dtype=torch.float16, device=device)
        self.v_state = torch.zeros_like(self.k_state)

    def slots(self, query_start, context_lens) -> torch.Tensor:
        out = []
        for b, c in enumerate(context_lens):
            n = query_start[b + 1] - query_start[b]
            pos = torch.arange(c, c + n, device=self.tables.device)
            out.append(self.tables[b, pos // self.block_size].long() * self.block_size + pos % self.block_size)
        return torch.cat(out).int()


def reference_step(w, xq, xk, xv, cache: Paged, query_start, context_lens, is_global, window, log_floor=40):
    """One model step of the reference attention pipeline; returns the module output [T, HIDDEN]."""
    positions = torch.cat([torch.arange(c, c + query_start[b + 1] - query_start[b])
                           for b, c in enumerate(context_lens)])
    q_raw, r_raw = xq @ w["wq"].T, xq @ w["wr"].T
    sink, gate = xq @ w["ws"].T, xq @ w["wg"].T
    k_in, v_in = (xk @ w["wk"].T).half(), (xv @ w["wv"].T).half()
    k_taps = (xk @ w["k_taps"].T).half() if is_global else None
    v_taps = (xv @ w["v_taps"].T).half() if is_global else None
    q, rel = IR.qr_prep(q_raw.half(), r_raw.half(), w["q_scale"], w["r_scale"], positions,
                        (0.1, log_floor) if is_global else None)
    slots_states = list(range(len(context_lens)))
    IR.kv_prep(k_in, v_in, w["k_conv"], w["v_conv"], cache.k_state, cache.v_state, query_start, context_lens,
               slots_states, cache.slots(query_start, context_lens), cache.k, cache.v, cache.ks, cache.vs,
               k_taps, v_taps)
    o = IR.attention(q, cache.k, cache.v, query_start, context_lens, cache.tables, 1 / math.sqrt(D), rel, w["proj"],
                     sink.half(), gate.half(), 0 if is_global else window, cache.ks, cache.vs)
    return o.float() @ w["wo"].T


@pytest.mark.parametrize("is_global", [False, True])
def test_reference_matches_transformers(is_global):
    cfg, mod = hf_attention(is_global)
    w = module_weights(mod, is_global)
    t = 150
    torch.manual_seed(3)
    xq = torch.randn(t, HIDDEN)
    xk = torch.randn(t, HIDDEN) if is_global else xq
    xv = torch.randn(t, HIDDEN) if is_global else xq
    ref = hf_forward(cfg, mod, xq, xk, xv, is_global)
    cache = Paged(1, t, 16, torch.float32)
    outs, done = [], 0
    for n in (70, 1, 1, 8, 5, 1, 64):
        outs.append(reference_step(w, xq[done : done + n], xk[done : done + n], xv[done : done + n], cache, [0, n],
                                   [done], is_global, WINDOW))
        done += n
    got = torch.cat(outs)
    assert done == t
    err = (got - ref).abs().max().item()
    assert err <= 2e-3 * ref.abs().max().item(), err


def _lists(lengths, ctx):
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    return starts


def _dev(*xs):
    return [None if x is None else x.cuda() for x in xs]


@pytest.mark.gpu
@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("lengths, ctx", [([1, 1, 1], [0, 2, 300]), ([8, 3, 1], [5, 0, 1]), ([100, 70], [0, 40])])
def test_prep_matches_reference(dynamic, lengths, ctx, kv_dtype):
    from seventy.ops import inkling as K

    torch.manual_seed(0)
    hq, hkv, ring, slots_n = 6, 2, 96, 4
    starts = _lists(lengths, ctx)
    t, c = starts[-1], hkv * D
    width = hq * D + hq * DREL + 7
    proj_out = (torch.randn(t, width) * 2).half()
    q_raw, r_raw = proj_out[:, : hq * D], proj_out[:, hq * D : hq * D + hq * DREL]
    kv_out = (torch.randn(t, 2 * c + 2 * hkv * 4 + 3) * 3).half()
    k_in, v_in = kv_out[:, :c], kv_out[:, c : 2 * c]
    k_taps = kv_out[:, 2 * c : 2 * c + hkv * 4] if dynamic else None
    v_taps = kv_out[:, 2 * c + hkv * 4 : 2 * c + 2 * hkv * 4] if dynamic else None
    q_scale, r_scale = 1 + torch.rand(hq, D), 1 + torch.rand(hq, DREL)
    k_conv, v_conv = torch.randn(c, 4) * 0.5, torch.randn(c, 4) * 0.5
    k_state, v_state = (torch.randn(slots_n, c, 3) * 3).half(), (torch.randn(slots_n, c, 3) * 3).half()
    state_slots = [2, 0, 3][: len(lengths)]
    if max(lengths) > ring - 64:
        ring = 0
    k_cache = torch.zeros(*((slots_n, ring) if ring else (t,)), hkv, D, dtype=kv_dtype)
    v_cache = torch.zeros_like(k_cache)
    ks, vs = torch.zeros(k_cache.shape[:-1]), torch.zeros(k_cache.shape[:-1])
    if kv_dtype == torch.float16:
        ks = vs = None
    log = (0.1, 40) if dynamic else None
    qs_t, cl_t, ss_t = (torch.tensor(x, dtype=torch.int32) for x in (starts, ctx, state_slots))
    ref_states = (k_state.clone(), v_state.clone())
    ref_cache = tuple(None if x is None else x.clone() for x in (k_cache, v_cache, ks, vs))
    rq, rrel = K.attn_prep(q_raw, r_raw, k_in, v_in, q_scale, r_scale, k_conv, v_conv, *ref_states, *ref_cache,
                           qs_t, cl_t, ss_t, max(lengths), ring=ring, k_taps=k_taps, v_taps=v_taps, log_scaling=log)
    dev_states = _dev(k_state, v_state)
    dev_cache = _dev(k_cache, v_cache, ks, vs)
    gq, grel = K.attn_prep(*_dev(q_raw, r_raw, k_in, v_in, q_scale, r_scale, k_conv, v_conv), *dev_states, *dev_cache,
                           *_dev(qs_t, cl_t, ss_t), max(lengths), ring=ring, k_taps=_dev(k_taps)[0],
                           v_taps=_dev(v_taps)[0], log_scaling=log)
    torch.testing.assert_close(gq.cpu().float(), rq.float(), rtol=0, atol=2e-2)
    torch.testing.assert_close(grel.cpu(), rrel, rtol=1e-5, atol=1e-5)
    for got, ref in zip(dev_states, ref_states):
        assert torch.equal(got.cpu(), ref)
    if kv_dtype == torch.float16:
        for got, ref in zip(dev_cache[:2], ref_cache[:2]):
            torch.testing.assert_close(got.cpu().float(), ref.float(), rtol=2e-3, atol=2e-3)
        return
    for got, ref in zip(dev_cache[:2], ref_cache[:2]):
        diff = (got.cpu().int() - ref.int()).abs()
        assert diff.max().item() <= 1 and (diff > 0).sum().item() <= max(2, ref.numel() // 2000)
    for got, ref in zip(dev_cache[2:], ref_cache[2:]):
        torch.testing.assert_close(got.cpu(), ref, rtol=1e-5, atol=0)


def _attention_case(mode, lengths, ctx, window, extent, seed=0, kv_dtype=torch.int8):
    """Random inputs of one attention step (CPU), in the given key layout ("paged", "ring" or "chunk"), with INT8
    caches and scales or FP16 caches (scales None)."""
    g = torch.Generator().manual_seed(seed)
    hq, hkv, bs, ring = 6, 2, 16, window + 64
    starts = _lists(lengths, ctx)
    t = starts[-1]
    q = (torch.randn(t, hq, D, generator=g) * 1.5).half()
    rel = torch.randn(t, hq, DREL, generator=g)
    proj_t = torch.randn(extent, DREL, generator=g) * 0.4
    side = (torch.randn(t, hq * D + hq + 5, generator=g) * 2).half()
    gate, sink = side[:, : hq * D], side[:, hq * D : hq * D + hq]
    case = dict(q=q, rel=rel, proj_t=proj_t, gate=gate, sink=sink, starts=starts, ctx=ctx, hq=hq, hkv=hkv)
    if mode == "paged":
        per = [-(-(c + n) // bs) for c, n in zip(ctx, lengths)]
        blocks = sum(per) + 1
        perm = torch.randperm(blocks, generator=g)
        tables = torch.zeros(len(lengths), max(per), dtype=torch.int32)
        used = 0
        for b, n in enumerate(per):
            tables[b, :n] = perm[used : used + n]
            used += n
        shape = (blocks, bs, hkv, D)
        case["tables"] = tables
    else:
        slots = len(lengths) + 1
        shape = (slots, ring, hkv, D)
        case["ring_slots"] = torch.tensor([(b * 3 + 1) % slots for b in range(len(lengths))], dtype=torch.int32)
    case["k"] = torch.randint(-127, 128, shape, generator=g, dtype=torch.int8)
    case["v"] = torch.randint(-127, 128, shape, generator=g, dtype=torch.int8)
    case["ks"] = torch.rand(shape[:-1], generator=g) * 0.2 + 0.02
    case["vs"] = torch.rand(shape[:-1], generator=g) * 0.05 + 0.01
    if mode == "chunk":
        case["chunk"] = (torch.randint(-127, 128, (t, hkv, D), generator=g, dtype=torch.int8),
                         torch.randint(-127, 128, (t, hkv, D), generator=g, dtype=torch.int8),
                         torch.rand(t, hkv, generator=g) * 0.2 + 0.02, torch.rand(t, hkv, generator=g) * 0.05 + 0.01)
    if kv_dtype == torch.float16:
        case["k"] = (case["k"].float() * case["ks"][..., None]).half()
        case["v"] = (case["v"].float() * case["vs"][..., None]).half()
        case["ks"] = case["vs"] = None
        if mode == "chunk":
            ck, cv, cks, cvs = case["chunk"]
            case["chunk"] = ((ck.float() * cks[..., None]).half(), (cv.float() * cvs[..., None]).half(), None, None)
    return case


@pytest.mark.gpu
@pytest.mark.parametrize("mode, lengths, ctx, window, splits", [
    ("paged", [1, 1, 1], [0, 299, 1999], 0, None),
    ("paged", [1, 1, 1], [0, 299, 1999], 0, 1),
    ("paged", [8, 8], [5, 1500], 0, None),
    ("paged", [5, 2], [64, 1], 0, 3),
    ("ring", [1, 1, 8], [0, 1000, 299], 300, None),
    ("ring", [1, 4], [5000, 363], 300, 1),
    ("chunk", [100, 37], [0, 500], 300, None),
    ("paged", [100, 40], [0, 700], 0, None),
    ("ring", [1, 1], [5000, 1500], 300, None),
    ("ring", [2, 2, 1], [0, 333, 2000], 300, None),
    ("paged", [2, 1], [3000, 31], 0, 4),
    ("paged", [10, 4], [700, 90], 0, None),
    ("ring", [10, 1], [2000, 40], 300, None),
    ("paged", [8, 8, 8, 8], [5, 100, 1500, 64], 0, None),
    ("ring", [3, 3, 3, 3, 3], [0, 400, 9, 1000, 77], 300, None),
])
@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
def test_attention_matches_reference(mode, lengths, ctx, window, splits, kv_dtype):
    from seventy.ops import inkling as K

    extent = 300
    c = _attention_case(mode, lengths, ctx, window, extent, kv_dtype=kv_dtype)
    hq, hkv, starts = c["hq"], c["hkv"], c["starts"]
    scale = 1 / math.sqrt(D)
    chunk_ref = None
    if mode == "chunk":
        chunk_ref = (*c["chunk"], ctx, starts[:-1])
    ref = IR.attention(c["q"], c["k"], c["v"], starts, ctx, c.get("tables"), scale, c["rel"], c["proj_t"].T,
                       c["sink"], c["gate"], window, c["ks"], c["vs"],
                       c["ring_slots"].tolist() if "ring_slots" in c else None, window + 64, chunk_ref)
    big = torch.cat([c["gate"], c["sink"]], dim=1).cuda()
    gate_d, sink_d = big[:, : hq * D], big[:, hq * D :]
    prefill = max(lengths) * hq // hkv > K.MAX_ROWS
    if prefill:
        groups = K.prefill_groups(starts, ctx, K.MAX_ROWS // (hq // hkv), "cuda",
                                  c["ring_slots"].tolist() if "ring_slots" in c else None)
        qs_t, cl_t, n = groups["query_start"], groups["context_lens"], K.MAX_ROWS // (hq // hkv)
        table_rows, ring_slots = groups["table_rows"], groups["ring_slots"]
        chunk = None
        if mode == "chunk":
            chunk = (*_dev(*c["chunk"]), groups["chunk_start"], groups["chunk_row"])
    else:
        qs_t = torch.tensor(starts, dtype=torch.int32).cuda()
        cl_t = torch.tensor(ctx, dtype=torch.int32).cuda()
        n, table_rows = max(lengths), None
        ring_slots = c["ring_slots"].cuda() if "ring_slots" in c else None
        chunk = None
    got = K.attention(c["q"].cuda(), *_dev(c["k"], c["v"], c["ks"], c["vs"]), qs_t, cl_t, n, scale,
                      c["rel"].cuda(), c["proj_t"].cuda(), sink_d, gate_d, window,
                      block_tables=_dev(c.get("tables"))[0], table_rows=table_rows, ring_slots=ring_slots,
                      chunk=chunk, splits=splits)
    err = (got.cpu().float() - ref.float()).abs()
    assert err.max().item() <= 4e-3 + 2e-2 * ref.float().abs().max().item(), err.max().item()
    assert err.mean().item() <= 1e-3, err.mean().item()


@pytest.mark.gpu
@pytest.mark.parametrize("mode, lengths, ctx, window", [
    ("paged", [1], [3000], 0),
    ("paged", [1, 1], [700, 2000], 0),
    ("ring", [1, 1], [5000, 1500], 300),
    ("paged", [8, 8], [500, 1500], 0),
    ("ring", [5, 5, 5, 5], [400, 900, 3000, 77], 300),
])
@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
def test_attention_is_repeatable(mode, lengths, ctx, window, kv_dtype):
    """Decode and verify steps give the same bits in every run: the warps of a KV head add their outputs in warp
    order, and the last split merges the splits in split order."""
    from seventy.ops import inkling as K

    c = _attention_case(mode, lengths, ctx, window, 300, seed=3, kv_dtype=kv_dtype)
    hq, starts = c["hq"], c["starts"]
    big = torch.cat([c["gate"], c["sink"]], dim=1).cuda()
    args = (c["q"].cuda(), *_dev(c["k"], c["v"], c["ks"], c["vs"]), torch.tensor(starts, dtype=torch.int32).cuda(),
            torch.tensor(ctx, dtype=torch.int32).cuda(), max(lengths), 1 / math.sqrt(D), c["rel"].cuda(),
            c["proj_t"].cuda(), big[:, hq * D :], big[:, : hq * D], window)
    kw = dict(block_tables=_dev(c.get("tables"))[0], ring_slots=c["ring_slots"].cuda() if "ring_slots" in c else None)
    first = K.attention(*args, **kw)
    for _ in range(30):
        assert torch.equal(K.attention(*args, **kw), first)


@pytest.mark.gpu
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("lengths, ctx", [([1, 1], [0, 9]), ([8, 2], [3, 0]), ([90, 3], [0, 1])])
def test_short_conv_matches_reference(out_dtype, lengths, ctx):
    from seventy.ops import inkling as K

    torch.manual_seed(1)
    c, slots_n = 300, 4
    starts = _lists(lengths, ctx)
    t = starts[-1]
    rows = (torch.randn(t, c + 9) * 4).half()
    x = rows[:, 3 : 3 + c]
    weight = torch.randn(c, 4)
    state = (torch.randn(slots_n, c, 3) * 4).half()
    add = torch.randn(t, c).to(out_dtype)
    qs_t, cl_t, ss_t = (torch.tensor(v, dtype=torch.int32) for v in (starts, ctx, [3, 1][: len(lengths)]))
    ref_state = state.clone()
    ref = K.short_conv(x, weight, ref_state, qs_t, cl_t, ss_t, max(lengths), add=add, out_dtype=out_dtype)
    dev_state = state.cuda()
    rows_d = rows.cuda()
    got = K.short_conv(rows_d[:, 3 : 3 + c], weight.cuda(), dev_state, *_dev(qs_t, cl_t, ss_t), max(lengths),
                       add=add.cuda(), out_dtype=out_dtype)
    tol = 2e-3 if out_dtype == torch.float16 else 1e-5
    torch.testing.assert_close(got.cpu().float(), ref.float(), rtol=tol, atol=tol)
    assert torch.equal(dev_state.cpu(), ref_state)


@pytest.mark.gpu
def test_verify_then_commit_matches_reference():
    """A verify step leaves the states; conv_commit at the accepted lengths gives the states of a step of only the
    accepted rows."""
    from seventy.ops import inkling as K

    torch.manual_seed(2)
    hkv, c, slots_n = 2, 2 * D, 4
    lengths, ctx, slots, accepted = [8, 8, 8], [0, 1, 40], [1, 3, 0], [3, 8, 1]
    starts = _lists(lengths, ctx)
    t = starts[-1]
    kv = (torch.randn(t, 2 * c) * 3).half().cuda()
    k_in, v_in = kv[:, :c], kv[:, c:]
    hidden = (torch.randn(t, 260) * 3).half().cuda()
    states = [(torch.randn(slots_n, n, 3) * 3).half().cuda() for n in (c, c, 260)]
    before = [s.clone() for s in states]
    qs_t, cl_t, ss_t = (torch.tensor(v, dtype=torch.int32).cuda() for v in (starts, ctx, slots))
    q_raw = torch.randn(t, 6 * D).half().cuda()
    r_raw = torch.randn(t, 6 * DREL).half().cuda()
    caches = [torch.zeros(slots_n, 128, hkv, D, dtype=torch.int8).cuda() for _ in range(2)]
    scales = [torch.zeros(slots_n, 128, hkv).cuda() for _ in range(2)]
    ones = lambda *s: torch.ones(*s).cuda()
    K.attn_prep(q_raw, r_raw, k_in, v_in, ones(6, D), ones(6, DREL), ones(c, 4), ones(c, 4), states[0], states[1],
                *caches, *scales, qs_t, cl_t, ss_t, 8, ring=128, commit=False)
    K.short_conv(hidden, ones(260, 4), states[2], qs_t, cl_t, ss_t, 8, commit=False)
    for s, b in zip(states, before):
        assert torch.equal(s, b)
    entries = K.conv_entries([(states[0], k_in), (states[1], v_in), (states[2], hidden)])
    K.conv_commit(entries, qs_t, cl_t, ss_t, torch.tensor(accepted, dtype=torch.int32).cuda())
    for s, b, x in zip(states, before, (k_in, v_in, hidden)):
        ref = b.cpu()
        IR.conv_commit(ref, x.cpu(), starts, ctx, slots, accepted)
        assert torch.equal(s.cpu(), ref)


class KernelLayer:
    """One attention layer on the GPU with the kernels and INT8 (or FP16) caches: a ring for a local layer, paged
    blocks for a global layer; one sequence in state slot 1."""

    def __init__(self, w: dict, is_global: bool, tokens: int, window: int = WINDOW, block_size: int = 16,
                 kv_dtype=torch.int8):
        dev = "cuda"
        self.w = {k: v.to(dev) for k, v in w.items()}
        self.is_global, self.window, self.ring = is_global, window, window + 64
        self.proj_t = self.w["proj"].T.contiguous()
        c = HKV * D
        if is_global:
            blocks = -(-tokens // block_size) + 2
            self.tables = (torch.randperm(blocks - 1)[: blocks - 1] + 1).int()[None].to(dev)
            shape = (blocks, block_size, HKV, D)
        else:
            shape = (3, self.ring, HKV, D)
        self.k = torch.zeros(shape, dtype=kv_dtype, device=dev)
        self.v = torch.zeros_like(self.k)
        self.ks = torch.zeros(shape[:-1], device=dev) if kv_dtype == torch.int8 else None
        self.vs = torch.zeros_like(self.ks) if kv_dtype == torch.int8 else None
        self.k_state = torch.zeros(3, c, 3, dtype=torch.float16, device=dev)
        self.v_state = torch.zeros_like(self.k_state)
        self.block_size = block_size

    def step(self, xq, xk, xv, ctx: int, commit: bool = True) -> torch.Tensor:
        from seventy.ops import inkling as K

        w, n = self.w, xq.shape[0]
        hq = HQ
        qside = torch.cat([w["wq"], w["wg"], w["wr"], w["ws"]]).half()
        qout = xq.half() @ qside.T
        q_raw, gate = qout[:, : hq * D], qout[:, hq * D : 2 * hq * D]
        r_raw, sink = qout[:, 2 * hq * D : 2 * hq * D + hq * DREL], qout[:, 2 * hq * D + hq * DREL :]
        kside = torch.cat([w["wk"]] + ([w["k_taps"]] if self.is_global else [])).half()
        vside = torch.cat([w["wv"]] + ([w["v_taps"]] if self.is_global else [])).half()
        kout, vout = xk.half() @ kside.T, xv.half() @ vside.T
        c = HKV * D
        k_in, v_in = kout[:, :c], vout[:, :c]
        k_taps = kout[:, c:] if self.is_global else None
        v_taps = vout[:, c:] if self.is_global else None
        starts, ctxs, slots = [0, n], [ctx], [1]
        qs_t, cl_t, ss_t = (torch.tensor(v, dtype=torch.int32, device="cuda") for v in (starts, ctxs, slots))
        scale = 1 / math.sqrt(D)
        common = (q_raw, r_raw, k_in, v_in, w["q_scale"], w["r_scale"], w["k_conv"], w["v_conv"], self.k_state,
                  self.v_state)
        groups = K.prefill_groups(starts, ctxs, 16, "cuda", slots) if n > 16 else None
        rows = (groups["query_start"], groups["context_lens"], 16) if groups is not None else (qs_t, cl_t, n)
        if self.is_global:
            pos = torch.arange(ctx, ctx + n, device="cuda")
            kv_rows = (self.tables[0, pos // self.block_size].long() * self.block_size + pos % self.block_size).int()
            q, rel = K.attn_prep(*common, self.k, self.v, self.ks, self.vs, qs_t, cl_t, ss_t, n, kv_rows=kv_rows,
                                 k_taps=k_taps, v_taps=v_taps, log_scaling=(0.1, 40), commit=commit)
            o = K.attention(q, self.k, self.v, self.ks, self.vs, *rows, scale, rel, self.proj_t, sink, gate, 0,
                            block_tables=self.tables,
                            table_rows=groups["table_rows"] if groups is not None else None)
        elif n <= 64:
            q, rel = K.attn_prep(*common, self.k, self.v, self.ks, self.vs, qs_t, cl_t, ss_t, n, ring=self.ring,
                                 commit=commit)
            o = K.attention(q, self.k, self.v, self.ks, self.vs, *rows, scale, rel, self.proj_t, sink, gate,
                            self.window, ring_slots=groups["ring_slots"] if groups is not None else ss_t)
        else:
            ck = torch.zeros(n, HKV, D, dtype=self.k.dtype, device="cuda")
            cv = torch.zeros_like(ck)
            cks = cvs = None
            if self.ks is not None:
                cks, cvs = torch.zeros(n, HKV, device="cuda"), torch.zeros(n, HKV, device="cuda")
            q, rel = K.attn_prep(*common, ck, cv, cks, cvs, qs_t, cl_t, ss_t, n, commit=commit)
            o = K.attention(q, self.k, self.v, self.ks, self.vs, *rows, scale, rel, self.proj_t, sink, gate,
                            self.window, ring_slots=groups["ring_slots"],
                            chunk=(ck, cv, cks, cvs, groups["chunk_start"], groups["chunk_row"]))
            K.ring_store(self.k, self.v, self.ks, self.vs, ck, cv, cks, cvs, starts, ctxs, slots)
        self.last = (k_in, v_in, qs_t, cl_t, ss_t)
        return o.float() @ w["wo"].T

    def commit(self, accepted: int) -> None:
        from seventy.ops import inkling as K

        k_in, v_in, qs_t, cl_t, ss_t = self.last
        entries = K.conv_entries([(self.k_state, k_in), (self.v_state, v_in)])
        K.conv_commit(entries, qs_t, cl_t, ss_t, torch.tensor([accepted], dtype=torch.int32, device="cuda"))


@pytest.mark.gpu
@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
@pytest.mark.parametrize("is_global", [False, True])
def test_kernels_match_transformers(is_global, kv_dtype):
    """Prefill, decode, a verify step with a partial accept, and the steps after it, against the transformers module
    on the whole sequence (FP16 caches: a tighter bound)."""
    cfg, mod = hf_attention(is_global)
    w = module_weights(mod, is_global)
    t = 150
    torch.manual_seed(3)
    xq = torch.randn(t, HIDDEN)
    xk = torch.randn(t, HIDDEN) if is_global else xq
    xv = torch.randn(t, HIDDEN) if is_global else xq
    ref = hf_forward(cfg, mod, xq, xk, xv, is_global)
    layer = KernelLayer(w, is_global, t, kv_dtype=kv_dtype)
    got = torch.zeros(t, HIDDEN)
    pos = 0
    for n, accept in ((70, None), (1, None), (1, None), (8, 3), (5, None), (1, None), (64, None), (5, None)):
        rows = slice(pos, pos + n)
        out = layer.step(xq[rows].cuda(), xk[rows].cuda(), xv[rows].cuda(), pos, commit=accept is None)
        got[rows] = out.cpu()
        if accept is not None:
            layer.commit(accept)
            n = accept
        pos += n
    assert pos == t
    err = (got - ref).abs()
    bound = 0.03 if kv_dtype == torch.int8 else 0.01
    assert err.max().item() <= bound * ref.abs().max().item(), (err.max().item(), ref.abs().max().item())
    assert err.mean().item() <= 0.1 * bound * ref.abs().max().item(), (err.mean().item(), ref.abs().max().item())
    print(f"{kv_dtype} global={is_global}: largest error {err.max().item() / ref.abs().max().item():.5f}, mean "
          f"{err.mean().item() / ref.abs().max().item():.6f} of the largest output")


ROW_INVARIANT_CASES = [
    ("paged", [1, 1, 1], [0, 299, 1999], 0),
    ("paged", [8, 2], [5, 1500], 0),
    ("paged", [8], [2556], 0),
    ("paged", [8, 3], [5116, 2559], 0),
    ("paged", [5, 4, 2], [10236, 64, 300], 0),
    ("ring", [1, 1, 8], [0, 1000, 299], 300),
    ("ring", [8, 6], [5000, 363], 300),
    ("ring", [3, 3, 3, 3, 3], [0, 400, 9, 1000, 77], 300),
]
"""Steps of the row-invariant tests: some sequences cross a step of the range ladder (2560 and 5120 keys: 80 and 160
chunks of 32 keys at 40 ranges) within their rows."""


def _row_invariant_args(c, starts, ctx, n, window):
    """The device arguments of K.attention for case c with the given rows (query_start starts) and contexts."""
    hq = c["hq"]
    big = torch.cat([c["gate"], c["sink"]], dim=1).cuda()
    return (c["q"].cuda(), *_dev(c["k"], c["v"], c["ks"], c["vs"]), torch.tensor(starts, dtype=torch.int32).cuda(),
            torch.tensor(ctx, dtype=torch.int32).cuda(), n, 1 / math.sqrt(D), c["rel"].cuda(), c["proj_t"].cuda(),
            big[:, hq * D :], big[:, : hq * D], window)


@pytest.mark.gpu
@pytest.mark.parametrize("mode, lengths, ctx, window", ROW_INVARIANT_CASES)
@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
def test_row_invariant_attention_matches_reference(mode, lengths, ctx, window, kv_dtype):
    """The row-invariant mode (canon) computes the same attention as the reference, to the tolerance of the other
    mode."""
    from seventy.ops import inkling as K

    c = _attention_case(mode, lengths, ctx, window, 300, seed=5, kv_dtype=kv_dtype)
    starts = c["starts"]
    ref = IR.attention(c["q"], c["k"], c["v"], starts, ctx, c.get("tables"), 1 / math.sqrt(D), c["rel"],
                       c["proj_t"].T, c["sink"], c["gate"], window, c["ks"], c["vs"],
                       c["ring_slots"].tolist() if "ring_slots" in c else None, window + 64, None)
    kw = dict(block_tables=_dev(c.get("tables"))[0], ring_slots=c["ring_slots"].cuda() if "ring_slots" in c else None)
    got = K.attention(*_row_invariant_args(c, starts, ctx, max(lengths), window), canon=K.CANON_RANGES, **kw)
    err = (got.cpu().float() - ref.float()).abs()
    assert err.max().item() <= 4e-3 + 2e-2 * ref.float().abs().max().item(), err.max().item()
    assert err.mean().item() <= 1e-3, err.mean().item()


@pytest.mark.gpu
@pytest.mark.parametrize("mode, lengths, ctx, window", ROW_INVARIANT_CASES)
@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
def test_row_invariant_rows_do_not_depend_on_the_step(mode, lengths, ctx, window, kv_dtype):
    """In the row-invariant mode each row of a verify step (several tokens per sequence, inkling_group_kernel or
    inkling_mma_kernel) gets the bits of a plain step at its position (one token per sequence, inkling_mma_kernel),
    and of a step of its sequence alone; the default mode gives some rows other bits in these steps."""
    from seventy.ops import inkling as K

    c = _attention_case(mode, lengths, ctx, window, 300, seed=7, kv_dtype=kv_dtype)
    starts = c["starts"]
    kw = dict(block_tables=_dev(c.get("tables"))[0], ring_slots=c["ring_slots"].cuda() if "ring_slots" in c else None)
    full = K.attention(*_row_invariant_args(c, starts, ctx, max(lengths), window), canon=K.CANON_RANGES, **kw)
    for j in range(max(lengths)):
        seqs = [b for b, n in enumerate(lengths) if n > j]
        rows = torch.tensor([starts[b] + j for b in seqs])
        sub = {k: c[k][rows] for k in ("q", "rel", "gate", "sink")}
        part = dict(c, **sub)
        pkw = dict(kw)
        if pkw["block_tables"] is not None:
            pkw["block_tables"] = pkw["block_tables"][seqs]
        if pkw["ring_slots"] is not None:
            pkw["ring_slots"] = pkw["ring_slots"][seqs]
        plain = K.attention(*_row_invariant_args(part, list(range(len(seqs) + 1)), [ctx[b] + j for b in seqs], 1,
                                                 window), canon=K.CANON_RANGES, **pkw)
        assert torch.equal(plain, full[rows.cuda()]), f"token {j}"
    for b, n in enumerate(lengths):
        part = dict(c, **{k: c[k][starts[b] : starts[b] + n] for k in ("q", "rel", "gate", "sink")})
        pkw = dict(kw)
        if pkw["block_tables"] is not None:
            pkw["block_tables"] = pkw["block_tables"][b : b + 1]
        if pkw["ring_slots"] is not None:
            pkw["ring_slots"] = pkw["ring_slots"][b : b + 1]
        alone = K.attention(*_row_invariant_args(part, [0, n], [ctx[b]], n, window), canon=K.CANON_RANGES, **pkw)
        assert torch.equal(alone, full[starts[b] : starts[b] + n]), f"sequence {b}"


@pytest.mark.gpu
@pytest.mark.parametrize("lengths, ctx, window, splits", [
    ([1], [5000], 300, None),
    ([1, 1], [5000, 1500], 300, None),
    ([2, 1], [700, 20], 300, None),
    ([1, 1], [30, 0], 300, None),
    ([2, 2], [299, 6000], 300, None),
    ([1, 2], [5000, 4000], 1024, 5),
    ([1], [3000], 1024, 10),
    ([3], [5000], 1024, 10),
    ([3, 3], [5000, 1500], 300, None),
    ([5, 2], [700, 20], 300, None),
    ([4, 3], [3000, 6000], 1024, 5),
    ([3, 1, 5], [5000, 200, 1100], 1024, None),
])
@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
def test_window_kernel_keeps_the_bits_of_the_mma_kernel(monkeypatch, lengths, ctx, window, splits, kv_dtype):
    """Decode and verify steps of up to 16 rows per KV head on the rings (inkling_window_kernel) give the bits of
    inkling_mma_kernel (SEVENTY_INKLING_WINDOW=0): the same split partition, chunk order and arithmetic. The output and
    the workspace are NaN before each call, so a value that one kernel does not write shows."""
    from seventy.ops import inkling as K

    c = _attention_case("ring", lengths, ctx, window, 300, seed=11, kv_dtype=kv_dtype)
    args = _row_invariant_args(c, c["starts"], ctx, max(lengths), window)
    t, hq = c["q"].shape[0], c["hq"]
    got = {}
    for setting in ("0", "1"):
        monkeypatch.setenv("SEVENTY_INKLING_WINDOW", setting)
        out = torch.full((t, hq * D), float("nan"), dtype=torch.float16, device="cuda")
        ws = torch.full((t * hq * 128 * (D + 2),), float("nan"), dtype=torch.float32, device="cuda")
        got[setting] = K.attention(*args, ring_slots=c["ring_slots"].cuda(), splits=splits, out=out, workspace=ws)
    assert not torch.isnan(got["1"].float()).any()
    assert torch.equal(got["1"], got["0"])


@pytest.mark.gpu
@pytest.mark.parametrize("lengths, ctx, splits", [
    ([1], [5000], None),
    ([3], [2300], None),
    ([3, 3], [2300, 700], None),
    ([5, 2], [30, 9000], None),
    ([4, 1, 3], [100, 2500, 20000], None),
    ([2, 5], [0, 1500], 7),
])
def test_window_kernel_paged_keeps_the_bits_of_the_mma_kernel(monkeypatch, lengths, ctx, splits):
    """Decode and verify steps of up to 16 rows per KV head on the INT8 paged caches of a global layer (the paged
    mode of inkling_window_kernel) give the bits of inkling_mma_kernel (SEVENTY_INKLING_WINDOW=0), also with
    sequences of different token counts in one step. The output and the workspace are NaN before each call."""
    from seventy.ops import inkling as K

    c = _attention_case("paged", lengths, ctx, 0, 300, seed=13)
    args = _row_invariant_args(c, c["starts"], ctx, max(lengths), 0)
    t, hq = c["q"].shape[0], c["hq"]
    got = {}
    for setting in ("0", "1"):
        monkeypatch.setenv("SEVENTY_INKLING_WINDOW", setting)
        out = torch.full((t, hq * D), float("nan"), dtype=torch.float16, device="cuda")
        ws = torch.full((t * hq * 128 * (D + 2),), float("nan"), dtype=torch.float32, device="cuda")
        got[setting] = K.attention(*args, block_tables=c["tables"].cuda(), splits=splits, out=out, workspace=ws)
    assert not torch.isnan(got["1"].float()).any()
    assert torch.equal(got["1"], got["0"])


@pytest.mark.gpu
@pytest.mark.parametrize("kv_dtype", ["int8", "fp16"])
@pytest.mark.parametrize("window", [0, WINDOW])
@pytest.mark.parametrize("seqs,n,ctx", [(1, 8, 40), (1, 8, 3000), (3, 8, 900), (2, 3, 20000), (4, 1, 700)])
@pytest.mark.parametrize("exact", [True, False])
def test_row_invariant_steps_give_each_row_its_default_plain_step(monkeypatch, kv_dtype, window, seqs, n, ctx, exact):
    """In the row-invariant mode with PROMPT_DEFAULT (exact: several streams with --exact-drafts; with EXACT_ATTENTION
    also one stream's verify steps) attention() takes the token form (token_attention): every row of a step of seqs
    sequences x n tokens has the bits of the same row in a plain step of its sequence alone at the default settings
    (canon 0), on paged (global) and ring (windowed) caches, INT8 and FP16. The layout of a step is made once
    (step_token_rows). Without PROMPT_DEFAULT (--repeatable) it takes the canon form of CANON_RANGES (no token
    layout)."""
    from types import SimpleNamespace

    from seventy.ops import inkling as K
    from seventy.ops import kernels

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    g = torch.Generator().manual_seed(ctx + 7 * seqs + n + window)
    hq, hkv, d, drel, bs = 24, 8, 128, 16, 16
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device="cuda")  # noqa: E731
    t = seqs * n
    lens = [ctx + 13 * b for b in range(seqs)]
    per = -(-(max(lens) + n) // bs)
    shape = (seqs + 1, window + 64, hkv, d) if window else (seqs * per + 1, bs, hkv, d)
    if kv_dtype == "int8":
        k = torch.randint(-127, 128, shape, generator=g, dtype=torch.int8).cuda()
        v = torch.randint(-127, 128, shape, generator=g, dtype=torch.int8).cuda()
        ks = (torch.rand(shape[:-1], generator=g) * 0.2 + 0.02).cuda()
        vs = (torch.rand(shape[:-1], generator=g) * 0.05 + 0.01).cuda()
    else:
        k, v = torch.randn(shape, generator=g).half().cuda(), torch.randn(shape, generator=g).half().cuda()
        ks = vs = None
    tables = None if window else torch.randperm(shape[0], generator=g)[: seqs * per].int().view(seqs, per).cuda()
    ring = i32([1 + b for b in range(seqs)]) if window else None
    q = (torch.randn(t, hq, d, generator=g) * 1.5).half().cuda()
    rel = torch.randn(t, hq, drel, generator=g).cuda()
    proj_t = (torch.randn(max(max(lens) + n, window) + 64, drel, generator=g) * 0.4).cuda()
    side = (torch.randn(t, hq * d + hq + 5, generator=g) * 2).half().cuda()
    gate, sink = side[:, : hq * d], side[:, hq * d : hq * d + hq]
    sc = 1 / math.sqrt(d)
    plain = []
    for b in range(seqs):
        for j in range(n):
            r = b * n + j
            plain.append(K.attention(q[r : r + 1], k, v, ks, vs, i32([0, 1]), i32([lens[b] + j]), 1, sc,
                                     rel[r : r + 1], proj_t, sink[r : r + 1], gate[r : r + 1], window,
                                     block_tables=None if window else tables[b : b + 1],
                                     ring_slots=ring[b : b + 1] if window else None))
    plain = torch.cat(plain)
    qs = i32([n * b for b in range(seqs + 1)])
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", exact)
    if not exact:
        plain = K.attention(q, k, v, ks, vs, qs, i32(lens), n, sc, rel, proj_t, sink, gate, window,
                            block_tables=tables, ring_slots=ring, canon=K.CANON_RANGES)
    step = SimpleNamespace(num_seqs=seqs, max_query_len=n, query_start_t=qs, context_lens_t=i32(lens),
                           state_slots_t=ring)
    rows = K.step_token_rows(step, t, ring=bool(window))
    if (seqs == 1 and n == 1) or not exact:
        assert rows is None
    else:
        assert K.step_token_rows(step, t, ring=bool(window)) is rows
    got = K.attention(q, k, v, ks, vs, qs, i32(lens), n, sc, rel, proj_t, sink, gate, window, block_tables=tables,
                      ring_slots=ring, token_rows=rows)
    assert torch.equal(got, plain)
