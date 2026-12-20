"""The DSA kernels (csrc/dsa.cu, seventy/ops/dsa.py) against the PyTorch definitions in seventy/ops/dsa.py: the FP8
indexer inputs and key cache, the KV cache write, the selection (decode, verify, prefill, ties, the candidate
overflow path, CUDA graphs) and the sparse attention."""

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

BS = 16
HQ = 16


def _paged(total: int, g: torch.Generator, spare: int = 3):
    """A shuffled block table [1, blocks] for `total` positions, the slot of each position, and the block count."""
    blocks = -(-total // BS)
    nblk = blocks + spare + 1
    table = torch.randperm(nblk - 1, generator=g)[:blocks].int() + 1
    pos = torch.arange(total)
    slots = (table[pos // BS].long() * BS + pos % BS).int()
    return table[None].cuda(), slots.cuda(), nblk


def _inputs(n: int, g: torch.Generator, dtype=torch.float32):
    q_raw = (torch.randn(n, 512, generator=g) * 3).to(dtype)
    k_raw = (torch.randn(n, 128, generator=g) * 2 + 0.3).to(dtype)
    w_raw = torch.randn(n, 4, generator=g).to(dtype)
    kn_w = 1 + torch.randn(128, generator=g) * 0.2
    kn_b = torch.randn(128, generator=g) * 0.1
    return q_raw, k_raw, w_raw, kn_w, kn_b


def _fill_index(k_raw, kn_w, kn_b, slots, nblk, chunk: int = 1000):
    """The indexer key cache (E4M3 [nblk, BS, 128], scales [nblk, BS]) of every position, written with index_prep."""
    from seventy.ops import dsa

    idx_k = torch.zeros(nblk, BS, 128, dtype=torch.uint8, device="cuda")
    idx_s = torch.zeros(nblk, BS, dtype=torch.float32, device="cuda")
    n = k_raw.shape[0]
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        dsa.index_prep(torch.zeros(b - a, 512, device="cuda", dtype=k_raw.dtype), k_raw[a:b].cuda(),
                       torch.zeros(b - a, 4, device="cuda", dtype=k_raw.dtype), kn_w.cuda(), kn_b.cuda(),
                       slots[a:b], idx_k, idx_s, block_size=BS)
    return idx_k, idx_s


def _cache_keys(idx_k, idx_s, slots):
    """(k8 FP32 [n, 128], k_scale [n]) read back from the cache at slots."""
    from seventy.ops import dsa

    k8, sk = dsa.index_keys(idx_k, idx_s, slots, BS)
    return k8.cpu(), sk.cpu()


def _check_selection(sel, scores, visible, top, rtol=2e-6):
    """sel [rows, top] against select_reference of the FP64 scores: equal, or different only among keys whose scores
    are within rtol of the row's top-th score (the FP32 sums of the kernel and of the reference differ there)."""
    from seventy.ops import dsa

    want = dsa.select_reference(scores, visible, top)
    got = sel.cpu()
    for r in range(got.shape[0]):
        n = int(visible[r])
        g_row, w_row = got[r], want[r]
        valid = g_row[g_row >= 0]
        assert torch.equal(valid, torch.sort(valid).values), r
        assert valid.unique().numel() == valid.numel() == min(n, top), r
        assert bool((g_row[min(n, top):] == -1).all()), r
        if torch.equal(g_row, w_row):
            continue
        s = scores[r, :n]
        kth = torch.sort(s, descending=True).values[top - 1]
        diff = set(valid.tolist()) ^ set(w_row[w_row >= 0].tolist())
        for p in diff:
            assert abs(float(s[p]) - float(kth)) <= rtol * max(abs(float(kth)), 1e-30), (r, p)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_index_prep_matches_reference(dtype):
    from seventy.ops import dsa

    g = torch.Generator().manual_seed(1)
    n = 300
    q_raw, k_raw, w_raw, kn_w, kn_b = _inputs(n, g, dtype)
    q_raw[0, :128] = torch.tensor([448.0, 1.0625, 1.1875, -1.0625, 0.0078125 * 1.5, 0.0009765625, 3.0, 13.0] * 16)
    q_raw[1] = 0.0
    k_raw[2] = 0.0
    table, slots, nblk = _paged(n, g)
    slots[5] = -1
    fused = torch.cat([q_raw, k_raw, w_raw], 1).cuda()
    idx_k = torch.zeros(nblk, BS, 128, dtype=torch.uint8, device="cuda")
    idx_s = torch.full((nblk, BS), -1.0, dtype=torch.float32, device="cuda")
    q8, w = dsa.index_prep(fused[:, :512], fused[:, 512:640], fused[:, 640:644], kn_w.cuda(), kn_b.cuda(), slots,
                           idx_k, idx_s, block_size=BS)
    rq8, rw, rk8, rsk = dsa.index_prep_reference(q_raw, k_raw, w_raw, kn_w, kn_b)
    assert torch.equal(q8.float().cpu(), rq8)
    assert torch.equal(w.cpu(), rw)
    keep = slots >= 0
    k8, sk = _cache_keys(idx_k, idx_s, slots[keep])
    assert torch.equal(sk, rsk[keep.cpu()])
    exact = (k8 == rk8[keep.cpu()]).float().mean().item()
    assert exact > 0.999, exact
    assert torch.allclose(k8, rk8[keep.cpu()], rtol=0.07, atol=0)
    assert int((idx_s != -1.0).sum()) == n - 1


def test_kv_prep_matches_reference():
    from seventy.ops import dsa

    g = torch.Generator().manual_seed(2)
    n = 70
    qkv = (torch.randn(n, HQ * 256 + 512, generator=g) * 2).half().cuda()
    table, slots, nblk = _paged(n, g)
    for int8 in (True, False):
        dt = torch.int8 if int8 else torch.float16
        kc = torch.zeros(nblk, BS, 1, 256, dtype=dt, device="cuda")
        vc = torch.zeros_like(kc)
        ks = torch.zeros(nblk, BS, 1, dtype=torch.float32, device="cuda") if int8 else None
        vs = torch.zeros_like(ks) if int8 else None
        q = dsa.kv_prep(qkv[:, : HQ * 256], qkv[:, HQ * 256 : HQ * 256 + 256], qkv[:, HQ * 256 + 256 :], slots, kc, vc,
                        ks, vs)
        assert torch.equal(q.view(n, -1), qkv[:, : HQ * 256])
        for cache, scale, col in ((kc, ks, HQ * 256), (vc, vs, HQ * 256 + 256)):
            got = cache.view(-1, 256)[slots.long()].float()
            if int8:
                got = got * scale.view(-1)[slots.long()][:, None]
                want = dsa.kv_int8_reference(qkv[:, col : col + 256])
                torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
            else:
                assert torch.equal(got, qkv[:, col : col + 256].float())


def _select_case(contexts, new_rows, g, ws_rows=None, cap=None, duplicate=False, zero_w=False, parts=0):
    """Run select over sequences with the given contexts and new rows per sequence; check against the reference.
    parts: also select in that many slices of rows (row0, as the prefill split over GPUs does) and require the same
    selection."""
    from seventy.ops import dsa

    num = len(contexts)
    totals = [c + r for c, r in zip(contexts, new_rows)]
    tables, slots_all, idx = [], [], []
    offset = 1
    for total in totals:
        blocks = -(-total // BS)
        perm = torch.randperm(blocks, generator=g).int() + offset
        offset += blocks
        tables.append(perm)
    nblk = offset + 1
    width = max(t.numel() for t in tables)
    table = torch.zeros(num, width, dtype=torch.int32)
    for b, t in enumerate(tables):
        table[b, : t.numel()] = t
    idx_k = torch.zeros(nblk, BS, 128, dtype=torch.uint8, device="cuda")
    idx_s = torch.zeros(nblk, BS, dtype=torch.float32, device="cuda")
    keys = []
    for b, total in enumerate(totals):
        pos = torch.arange(total)
        slots = (table[b][pos // BS].long() * BS + pos % BS).int().cuda()
        _, k_raw, _, kn_w, kn_b = _inputs(total, g)
        if duplicate:
            k_raw = k_raw[torch.randint(0, 40, (total,), generator=g)]
        for a in range(0, total, 4096):
            e = min(total, a + 4096)
            dsa.index_prep(torch.zeros(e - a, 512, device="cuda"), k_raw[a:e].cuda(),
                           torch.zeros(e - a, 4, device="cuda"), kn_w.cuda(), kn_b.cuda(), slots[a:e], idx_k,
                           idx_s, block_size=BS)
        keys.append(_cache_keys(idx_k, idx_s, slots))
    rows = sum(new_rows)
    q_raw, _, w_raw, _, _ = _inputs(rows, g)
    if zero_w:
        w_raw.zero_()
    q8, w = dsa.index_prep(q_raw.cuda(), torch.zeros(rows, 128, device="cuda"), w_raw.cuda(), torch.ones(128).cuda(),
                           torch.zeros(128).cuda(), torch.full((rows,), -1, dtype=torch.int32, device="cuda"),
                           idx_k, idx_s, block_size=BS)
    qs = torch.tensor([0] + list(torch.tensor(new_rows).cumsum(0)), dtype=torch.int32)
    ctx_t = torch.tensor(contexts, dtype=torch.int32)
    ws = None
    if ws_rows is not None:
        ws = dsa.SelectWorkspace(ws_rows, max(totals), "cuda", **({"cap": cap} if cap else {}))
    sel = dsa.select(q8, w, idx_k, idx_s, table.cuda(), qs.cuda(), ctx_t.cuda(), BS, max(new_rows), ws)
    if ws is not None:
        assert int(ws.hist.abs().sum()) == 0 and int(ws.counts[:, 0].abs().sum()) == 0
    if parts:
        per = -(-rows // parts)
        sliced = torch.cat([dsa.select(q8[a : a + per], w[a : a + per], idx_k, idx_s, table.cuda(), qs.cuda(),
                                       ctx_t.cuda(), BS, max(new_rows), row0=a) for a in range(0, rows, per)])
        assert torch.equal(sliced, sel)
    for b in range(num):
        r0, r1 = int(qs[b]), int(qs[b + 1])
        if r1 == r0:
            continue
        k8, sk = keys[b]
        scores = dsa.index_scores_reference(q8[r0:r1].float().cpu(), w[r0:r1].cpu(), k8, sk)
        visible = torch.arange(r1 - r0) + contexts[b] + 1
        _check_selection(sel[r0:r1], scores, visible, dsa.TOP)
    return sel


def test_select_decode():
    g = torch.Generator().manual_seed(3)
    _select_case([100, 2047, 2048, 5000, 40000], [1, 1, 1, 1, 1], g, ws_rows=8)


def test_select_verify():
    g = torch.Generator().manual_seed(4)
    _select_case([2045, 3000, 70000], [4, 4, 4], g, ws_rows=12)


def test_select_prefill():
    g = torch.Generator().manual_seed(5)
    _select_case([1500], [1200], g)


def test_select_prefill_in_slices_of_rows_is_the_same():
    """The prefill split over GPUs: each slice of rows (row0) selects what the whole call selects."""
    g = torch.Generator().manual_seed(8)
    _select_case([5000], [3000], g, parts=3)
    _select_case([2600, 0, 4100], [900, 2500, 700], g, parts=3)


def test_select_prefill_of_several_long_sequences():
    """Several sequences with long new rows in one prefill call: the parts keep under the kernel's group limit."""
    g = torch.Generator().manual_seed(6)
    _select_case([2600, 2300, 2200], [2600, 2300, 2200], g)


def test_select_ties_take_lower_positions():
    g = torch.Generator().manual_seed(6)
    _select_case([9000, 3000], [2, 3], g, ws_rows=8, duplicate=True)


def test_select_candidate_overflow_reads_the_row():
    g = torch.Generator().manual_seed(7)
    _select_case([6000, 2500], [1, 2], g, ws_rows=4, cap=64)
    _select_case([5000], [2], g, ws_rows=4, zero_w=True)
    _select_case([3000], [1], g, ws_rows=2, zero_w=True)
    _select_case([200000], [1], g, ws_rows=2, zero_w=True)


def test_select_in_cuda_graph():
    from seventy.ops import dsa

    g = torch.Generator().manual_seed(8)
    total = 12000
    table, slots, nblk = _paged(total, g)
    _, k_raw, _, kn_w, kn_b = _inputs(total, g)
    idx_k, idx_s = _fill_index(k_raw, kn_w, kn_b, slots, nblk)
    q_raw, _, w_raw, _, _ = _inputs(2, g)
    q8, w = dsa.index_prep(q_raw.cuda(), torch.zeros(2, 128, device="cuda"), w_raw.cuda(), kn_w.cuda(), kn_b.cuda(),
                           torch.full((2,), -1, dtype=torch.int32, device="cuda"), idx_k, idx_s, block_size=BS)
    qs = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    ctx_t = torch.tensor([100], dtype=torch.int32, device="cuda")
    ws = dsa.SelectWorkspace(2, total, "cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        dsa.select(q8, w, idx_k, idx_s, table, qs, ctx_t, BS, 2, ws)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            sel = dsa.select(q8, w, idx_k, idx_s, table, qs, ctx_t, BS, 2, ws)
    k8, sk = _cache_keys(idx_k, idx_s, slots)
    scores = dsa.index_scores_reference(q8.float().cpu(), w.cpu(), k8, sk)
    for ctx in (100, 2047, 5000, total - 2):
        ctx_t.fill_(ctx)
        graph.replay()
        torch.cuda.synchronize()
        _check_selection(sel, scores, torch.arange(2) + ctx + 1, dsa.TOP)
        eager = dsa.select(q8, w, idx_k, idx_s, table, qs, ctx_t, BS, 2, ws)
        assert torch.equal(eager, sel)


@pytest.mark.parametrize("int8,hq", [(True, 16), (True, 8), (True, 4), (False, 16)])
def test_attention_matches_reference(int8, hq):
    from seventy.ops import dsa

    g = torch.Generator().manual_seed(9)
    total = 5000
    table, slots, nblk = _paged(total, g)
    dt = torch.int8 if int8 else torch.float16
    kc = torch.zeros(nblk, BS, 1, 256, dtype=dt, device="cuda")
    vc = torch.zeros_like(kc)
    ks = torch.zeros(nblk, BS, 1, dtype=torch.float32, device="cuda") if int8 else None
    vs = torch.zeros_like(ks) if int8 else None
    kv = (torch.randn(total, 512, generator=g) * 2).half().cuda()
    q_all = torch.zeros(total, 256 + 512, dtype=torch.float16, device="cuda")
    q_all[:, 256:] = kv
    dsa.kv_prep(q_all[:, :256], q_all[:, 256:512], q_all[:, 512:], slots, kc, vc, ks, vs)
    rows = 6
    q = (torch.randn(rows, hq, 256, generator=g) * 0.5).half().cuda()
    sel = torch.full((rows, dsa.TOP), -1, dtype=torch.int32)
    for r in range(rows):
        n = [3, 700, 2048, 2048, 1500, 2048][r]
        sel[r, :n] = torch.sort(torch.randperm(total, generator=g)[:n]).values
    qs = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    out = dsa.attention(q, kc, vc, ks, vs, sel.cuda(), table, qs)
    conv = dsa.kv_int8_reference if int8 else (lambda x: x.float())
    want = dsa.sparse_attention_reference(q.float().cpu(), conv(kv[:, :256]).cpu(), conv(kv[:, 256:]).cpu(), sel)
    torch.testing.assert_close(out.float().cpu(), want, rtol=2e-2, atol=2e-3)
    for r in range(rows):
        one = dsa.attention(q[r : r + 1].contiguous(), kc, vc, ks, vs, sel[r : r + 1].cuda(), table,
                            torch.tensor([0, 1], dtype=torch.int32, device="cuda"))
        assert torch.equal(one, out[r : r + 1]), r


def test_select_same_in_decode_and_verify():
    """A row's selection does not depend on the other rows of its step (decode, verify, more sequences)."""
    from seventy.ops import dsa

    g = torch.Generator().manual_seed(11)
    total = 9000
    table, slots, nblk = _paged(total, g)
    _, k_raw, _, kn_w, kn_b = _inputs(total, g)
    idx_k, idx_s = _fill_index(k_raw, kn_w, kn_b, slots, nblk)
    q_raw, _, w_raw, _, _ = _inputs(4, g)
    q8, w = dsa.index_prep(q_raw.cuda(), torch.zeros(4, 128, device="cuda"), w_raw.cuda(), kn_w.cuda(), kn_b.cuda(),
                           torch.full((4,), -1, dtype=torch.int32, device="cuda"), idx_k, idx_s, block_size=BS)
    ctx = 8000
    ws = dsa.SelectWorkspace(4, total, "cuda")
    four = dsa.select(q8, w, idx_k, idx_s, table, torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
                      torch.tensor([ctx], dtype=torch.int32, device="cuda"), BS, 4, ws)
    for r in range(4):
        one = dsa.select(q8[r : r + 1].contiguous(), w[r : r + 1].contiguous(), idx_k, idx_s, table,
                         torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                         torch.tensor([ctx + r], dtype=torch.int32, device="cuda"), BS, 1, ws)
        assert torch.equal(one, four[r : r + 1]), r


def test_layer_matches_reference():
    """The kernels of one sparse layer over a prefill and decode steps against layer_reference (FP32 KV), with the
    INT8 KV cache."""
    from seventy.ops import dsa

    g = torch.Generator().manual_seed(10)
    total = 2600
    table, slots, nblk = _paged(total, g)
    q_raw, k_raw, w_raw, kn_w, kn_b = _inputs(total, g)
    qkv = (torch.randn(total, HQ * 256 + 512, generator=g)).half()
    idx_k = torch.zeros(nblk, BS, 128, dtype=torch.uint8, device="cuda")
    idx_s = torch.zeros(nblk, BS, dtype=torch.float32, device="cuda")
    kc = torch.zeros(nblk, BS, 1, 256, dtype=torch.int8, device="cuda")
    vc = torch.zeros_like(kc)
    ks = torch.zeros(nblk, BS, 1, dtype=torch.float32, device="cuda")
    vs = torch.zeros_like(ks)
    outs = []
    steps = [(0, 2100), (2100, 2101), (2101, 2105), (2105, total)]
    for a, b in steps:
        n = b - a
        q8, w = dsa.index_prep(q_raw[a:b].cuda(), k_raw[a:b].cuda(), w_raw[a:b].cuda(), kn_w.cuda(), kn_b.cuda(),
                               slots[a:b], idx_k, idx_s, block_size=BS)
        x = qkv[a:b].cuda()
        q = dsa.kv_prep(x[:, : HQ * 256], x[:, HQ * 256 : HQ * 256 + 256], x[:, HQ * 256 + 256 :], slots[a:b], kc, vc,
                        ks, vs)
        qs = torch.tensor([0, n], dtype=torch.int32, device="cuda")
        ctx_t = torch.tensor([a], dtype=torch.int32, device="cuda")
        ws = dsa.SelectWorkspace(n, b, "cuda") if n <= 8 else None
        sel = dsa.select(q8, w, idx_k, idx_s, table, qs, ctx_t, BS, n, ws)
        outs.append(dsa.attention(q, kc, vc, ks, vs, sel, table, qs).float().cpu())
    got = torch.cat(outs)
    dev = qkv.cuda()
    q_attn = dev[:, : HQ * 256].float().view(total, HQ, 256)
    want, _ = dsa.layer_reference(q_raw, w_raw, k_raw, kn_w, kn_b, q_attn, dev[:, HQ * 256 : HQ * 256 + 256],
                                  dev[:, HQ * 256 + 256 :], kv="int8")
    torch.testing.assert_close(got, want.cpu(), rtol=2e-2, atol=3e-3)


def test_store_index_keys_matches_index_prep():
    """store_index_keys writes the layout that index_prep writes and index_keys reads."""
    from seventy.ops import dsa

    g = torch.Generator().manual_seed(12)
    n = 90
    _, k_raw, _, kn_w, kn_b = _inputs(n, g)
    table, slots, nblk = _paged(n, g)
    idx_k, idx_s = _fill_index(k_raw, kn_w, kn_b, slots, nblk)
    k8, sk = dsa.index_keys(idx_k, idx_s, slots)
    other_k = torch.zeros_like(idx_k)
    other_s = torch.zeros_like(idx_s)
    codes = k8.to(torch.float8_e4m3fn).view(torch.uint8)
    dsa.store_index_keys(other_k, other_s, codes, sk, slots)
    assert torch.equal(other_k, idx_k) and torch.equal(other_s, idx_s)


def test_attention_ignores_stale_workspace_of_empty_splits():
    """Splits without selected entries leave their partial outputs unwritten; the combine must not read them (a
    workspace that held NaN from an earlier use must not reach the output)."""
    from seventy.ops import dsa
    from seventy.ops.reference import quantize_int8

    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(3)
    bs, hq = 16, 16
    k_cache = torch.zeros(11, bs, 1, 256, dtype=torch.int8, device=dev)
    v_cache = torch.zeros_like(k_cache)
    k_scale = torch.zeros(11, bs, 1, dtype=torch.float32, device=dev)
    v_scale = torch.zeros_like(k_scale)
    tables = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32, device=dev)
    lengths, keys, values = [13, 18], [], []
    for b, n in enumerate(lengths):
        pos = torch.arange(n, device=dev)
        slots = tables[b, pos // bs].long() * bs + pos % bs
        kv = []
        for cache, scales in ((k_cache, k_scale), (v_cache, v_scale)):
            q8, s = quantize_int8(torch.randn(n, 256, generator=g).to(dev))
            cache.view(-1, 256)[slots] = q8
            scales.view(-1)[slots] = s
            kv.append(q8.float() * s[:, None])
        keys.append(kv[0])
        values.append(kv[1])
    q = torch.randn(2, hq, 256, generator=g).half().to(dev)
    sel = torch.full((2, 2048), -1, dtype=torch.int32, device=dev)
    for b, n in enumerate(lengths):
        sel[b, :n] = torch.arange(n, dtype=torch.int32)
    stale = torch.full((2 * hq * 32 * 258 + 4096,), float("nan"), dtype=torch.float32, device=dev)
    del stale
    got = dsa.attention(q, k_cache, v_cache, k_scale, v_scale, sel, tables, torch.arange(3, dtype=torch.int32,
                                                                                          device=dev)).float()
    want = torch.cat([dsa.sparse_attention_reference(q[b : b + 1], keys[b], values[b], sel[b : b + 1])
                      for b in range(2)])
    assert not got.isnan().any()
    assert (got - want).abs().max().item() < 1e-2
