"""The prefill attention for heads of 128 values (csrc/attention_hd_prefill.cu, attention_hd.prefill_mma) against an
FP32 reference over the dequantized caches: causal edges inside and across 128-token query tiles and 64-key tiles,
several sequences, key splits, the output gate, attention sinks, INT8 and FP16 caches, and long contexts (128K and 512K
keys)."""

import pytest
import torch

from seventy.ops import attention_hd

pytestmark = pytest.mark.gpu

D = 128


def needs_gpu():
    if not torch.cuda.is_available() or not attention_hd.fits(D):
        pytest.skip("needs a GPU and the kernel library")


def make_caches(totals: list[int], hkv: int, kv_dtype, block_size: int, seed: int):
    """Paged caches with random keys and values at every position of every sequence (shuffled blocks), the block
    tables and the scales of INT8 caches."""
    gen = torch.Generator().manual_seed(seed)
    dev = torch.device("cuda")
    per_seq = [-(-n // block_size) for n in totals]
    width = max(per_seq)
    nb = sum(per_seq) + 1
    perm = torch.randperm(nb - 1, generator=gen).int()
    tables = torch.zeros(len(totals), width, dtype=torch.int32)
    at = 0
    for b, n in enumerate(per_seq):
        tables[b, :n] = perm[at : at + n]
        at += n
    shape = (nb, block_size, hkv, D)
    torch.manual_seed(seed)
    if kv_dtype == torch.int8:
        k = torch.randint(-127, 128, shape, dtype=torch.int8, device=dev)
        v = torch.randint(-127, 128, shape, dtype=torch.int8, device=dev)
        ks = torch.rand(shape[:-1], device=dev) * 0.03 + 0.002
        vs = torch.rand(shape[:-1], device=dev) * 0.03 + 0.002
        return k, v, ks, vs, tables.to(dev)
    k = (torch.randn(shape, device=dev) * 1.5).half()
    v = torch.randn(shape, device=dev).half()
    return k, v, None, None, tables.to(dev)


def reference(q, k_cache, v_cache, ks, vs, query_start, context_lens, tables, scale, gate=None, sink=None,
              chunk=65536):
    """FP32 causal attention of q [T, hq, D] over the dequantized caches (online softmax over key chunks), times
    sigmoid(gate [T, hq * D]) when given; sink [T, hq] adds exp(sink) to each row's denominator. FP32 [T, hq * D]."""
    t, hq, _ = q.shape
    block_size, hkv = k_cache.shape[1], k_cache.shape[2]
    out = torch.zeros(t, hq, D, device=q.device)
    for b, ctx in enumerate(context_lens):
        s, e = query_start[b], query_start[b + 1]
        if e == s:
            continue
        qf = q[s:e].float().view(e - s, hkv, hq // hkv, D)
        qpos = torch.arange(ctx, ctx + e - s, device=q.device)
        m = torch.full((e - s, hkv, hq // hkv), float("-inf"), device=q.device)
        l = torch.zeros_like(m)
        acc = torch.zeros(e - s, hkv, hq // hkv, D, device=q.device)
        for k0 in range(0, ctx + e - s, chunk):
            pos = torch.arange(k0, min(ctx + e - s, k0 + chunk), device=q.device)
            slots = tables[b, pos // block_size].long() * block_size + pos % block_size
            k = k_cache.view(-1, hkv, D)[slots].float()
            v = v_cache.view(-1, hkv, D)[slots].float()
            if ks is not None:
                k = k * ks.view(-1, hkv)[slots][..., None]
                v = v * vs.view(-1, hkv)[slots][..., None]
            sc = torch.einsum("tkgd,skd->tkgs", qf, k) * scale
            sc.masked_fill_(pos[None, None, None, :] > qpos[:, None, None, None], float("-inf"))
            nm = torch.maximum(m, sc.amax(-1))
            safe = torch.where(torch.isinf(nm), torch.zeros_like(nm), nm)
            p = torch.exp(sc - safe[..., None])
            corr = torch.exp(m - safe)
            l = l * corr + p.sum(-1)
            acc = acc * corr[..., None] + torch.einsum("tkgs,skd->tkgd", p, v)
            m = nm
        if sink is not None:
            l = l + torch.exp(sink[s:e].float().view(e - s, hkv, hq // hkv) - m)
        out[s:e] = (acc / l[..., None]).view(e - s, hq, D)
    out = out.view(t, hq * D)
    if gate is not None:
        out = out * torch.sigmoid(gate.float())
    return out


def run_case(new, ctx, hq, hkv, kv_dtype, gated, splits=None, sink=False, block_size=16, seed=0):
    dev = torch.device("cuda")
    totals = [c + n for c, n in zip(ctx, new)]
    k_cache, v_cache, ks, vs, tables = make_caches(totals, hkv, kv_dtype, block_size, seed)
    qs = [0]
    for n in new:
        qs.append(qs[-1] + n)
    t = qs[-1]
    torch.manual_seed(seed + 1)
    q = (torch.randn(t, hq, D, device=dev) * 0.8).half()
    qkv = (torch.randn(t, 2 * hq * D + 2 * hkv * D, device=dev) * 2).half()
    gate = (qkv, qkv.shape[1], 2 * D, D) if gated else None
    gate_view = qkv[:, : 2 * hq * D].view(t, hq, 2, D)[:, :, 1].reshape(t, hq * D) if gated else None
    sink_t = (torch.randn(t, hq + 3, device=dev) * 3).half()[:, 1 : hq + 1] if sink else None
    qs_t = torch.tensor(qs, dtype=torch.int32, device=dev)
    ctx_t = torch.tensor(ctx, dtype=torch.int32, device=dev)
    got = attention_hd.prefill_mma(q, k_cache, v_cache, tables, qs, qs_t, ctx_t, D ** -0.5, ks, vs, gate, sink_t,
                                   splits=splits).float()
    want = reference(q, k_cache, v_cache, ks, vs, qs, ctx, tables, D ** -0.5, gate_view, sink_t)
    return got, want


def assert_close(got, want, rel=3e-3):
    assert torch.isfinite(got).all()
    err = (got - want).abs().max().item()
    assert err < rel * max(1.0, want.abs().max().item()), err


@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
@pytest.mark.parametrize("new, ctx", [([1], [0]), ([129], [0]), ([300], [0]), ([128, 64, 1], [0, 63, 64]),
                                      ([65, 200], [1000, 4097]), ([257], [191]), ([600, 3], [5, 70])])
@pytest.mark.parametrize("hq, hkv, gated", [(8, 1, True), (32, 2, True), (6, 2, False), (16, 2, False)])
def test_prefill_mma_matches_reference(kv_dtype, new, ctx, hq, hkv, gated):
    needs_gpu()
    got, want = run_case(new, ctx, hq, hkv, kv_dtype, gated, splits=1)
    assert_close(got, want)


@pytest.mark.parametrize("splits", [2, 3, 7, 16])
@pytest.mark.parametrize("new, ctx", [([130], [3000]), ([1, 129], [999, 40]), ([20], [0])])
def test_prefill_mma_key_splits(splits, new, ctx):
    needs_gpu()
    got, want = run_case(new, ctx, 8, 1, torch.int8, True, splits=splits)
    assert_close(got, want)


@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
def test_prefill_mma_sinks(splits, kv_dtype):
    needs_gpu()
    got, want = run_case([200, 70], [33, 1500], 6, 2, kv_dtype, True, splits=splits, sink=True)
    assert_close(got, want)


@pytest.mark.parametrize("block_size", [32, 48])
def test_prefill_mma_block_sizes(block_size):
    needs_gpu()
    got, want = run_case([150], [700], 8, 1, torch.int8, True, splits=1, block_size=block_size)
    assert_close(got, want)


@pytest.mark.parametrize("new, ctx", [([130], [131072 - 130]), ([256], [131072]), ([130], [524288 - 130]),
                                      ([2, 129], [524288 - 37, 64])])
def test_prefill_mma_long_context(new, ctx):
    needs_gpu()
    got, want = run_case(new, ctx, 8, 1, torch.int8, True)
    assert_close(got, want)
    got1, _ = run_case(new, ctx, 8, 1, torch.int8, True, splits=1)
    assert_close(got1, want)


@pytest.mark.parametrize("splits", [1, 3])
@pytest.mark.parametrize("new, ctx", [([300], [0]), ([150, 40], [2000, 900]), ([129], [5000])])
def test_prefill_mma_relative_bias(new, ctx, splits):
    """Inkling's global layers: relative bias over distances below 1024, sinks and a gate view, against
    seventy.ops.inkling_reference.attention."""
    needs_gpu()
    from seventy.ops import inkling_reference

    dev = torch.device("cuda")
    hq, hkv = 6, 2
    totals = [c + n for c, n in zip(ctx, new)]
    k_cache, v_cache, ks, vs, tables = make_caches(totals, hkv, torch.int8, 16, 5)
    qs = [0]
    for n in new:
        qs.append(qs[-1] + n)
    t = qs[-1]
    torch.manual_seed(6)
    q = (torch.randn(t, hq, D, device=dev) * 0.8).half()
    rel = torch.randn(t, hq, 16, device=dev) * 2
    proj = torch.randn(16, 1024, device=dev) * 0.5
    side = (torch.randn(t, hq * D + hq + 6, device=dev) * 2).half()
    gate_view, sink_view = side[:, :hq * D], side[:, hq * D + 2 : hq * D + 2 + hq]
    qs_t = torch.tensor(qs, dtype=torch.int32, device=dev)
    ctx_t = torch.tensor(ctx, dtype=torch.int32, device=dev)
    got = attention_hd.prefill_mma(q, k_cache, v_cache, tables, qs, qs_t, ctx_t, D ** -0.5, ks, vs,
                                   (gate_view, gate_view.stride(0), D, 0), sink_view, rel, proj.T.contiguous(),
                                   splits=splits).float()
    want = inkling_reference.attention(q, k_cache, v_cache, qs, ctx, tables, D ** -0.5, rel, proj, sink_view,
                                       gate_view, k_scale=ks, v_scale=vs).float()
    assert_close(got, want, rel=6e-3)
