"""The attention kernels for heads of 128 values (csrc/attention_hd.cu, seventy/ops/attention_hd.py) against the
PyTorch reference (seventy.ops.reference): query and key rotation, the KV cache writes (INT8 and FP16), and the gated
attention of decode, verify and prefill steps over paged caches."""

import pytest
import torch

from seventy.ops import attention_hd, reference

pytestmark = pytest.mark.gpu

D = 128


def needs_gpu():
    if not torch.cuda.is_available() or not attention_hd.fits(D):
        pytest.skip("needs a GPU and the kernel library")


def poison_memory() -> None:
    """Fill the CUDA caching allocator's free memory with NaN (one large block and many small ones, then freed), so
    that a path that leaves output or workspace values unwritten cannot pass with the values of an earlier run."""
    big = torch.full((64 << 20,), float("nan"), device="cuda")
    small = [torch.full((16 << 10,), float("nan"), device="cuda") for _ in range(64)]
    del big, small


def make_step(new: list[int], ctx: list[int], block_size: int = 16, blocks_per_seq: int = 40):
    """Query starts, context lengths, block tables (shuffled blocks) and the slot of every new token."""
    gen = torch.Generator().manual_seed(len(new) * 7 + sum(ctx))
    perm = torch.randperm(len(new) * blocks_per_seq, generator=gen).int()
    tables = perm.view(len(new), blocks_per_seq)
    qs = [0]
    for n in new:
        qs.append(qs[-1] + n)
    slots = reference.kv_slots(qs, ctx, tables, block_size)
    return qs, tables, slots


@pytest.mark.parametrize("kv_dtype", [torch.int8, torch.float16])
@pytest.mark.parametrize("new, ctx", [([1, 1, 1], [0, 37, 300]), ([8, 8], [5, 640]), ([3, 1], [17, 2]),
                                      ([6, 2], [70, 3]), ([32, 5], [40, 300]), ([18], [0]),
                                      ([100, 70, 1], [0, 50, 129])])
@pytest.mark.parametrize("hq, hkv, gated", [(32, 2, True), (16, 1, True), (16, 2, False), (8, 2, True)])
def test_attention_matches_reference(kv_dtype, new, ctx, hq, hkv, gated):
    needs_gpu()
    dev = torch.device("cuda")
    torch.manual_seed(1)
    block_size, blocks = 16, 48
    qs, tables, slots = make_step(new, ctx, block_size, blocks)
    t = qs[-1]
    nb = len(new) * blocks
    k_cache = torch.zeros(nb, block_size, hkv, D, dtype=kv_dtype, device=dev)
    v_cache = torch.zeros_like(k_cache)
    ks = vs = None
    if kv_dtype == torch.int8:
        ks = torch.zeros(nb, block_size, hkv, dtype=torch.float32, device=dev)
        vs = torch.zeros_like(ks)
    for b, c in enumerate(ctx):
        if c:
            pos = torch.arange(c)
            old = tables[b, pos // block_size].long() * block_size + pos % block_size
            k_old = torch.randn(c, hkv, D, device=dev).half() * 2
            v_old = torch.randn(c, hkv, D, device=dev).half()
            reference.write_kv(k_cache, v_cache, k_old, v_old, old.to(dev), ks, vs)
    qw = 2 * D if gated else D
    qkv = (torch.randn(t, qw * hq + 2 * hkv * D, device=dev) * 2).half()
    positions = torch.tensor([p for c, n in zip(ctx, new) for p in range(c, c + n)], device=dev).repeat(3, 1)
    inv_freq = (1.0 / (5e6 ** (torch.arange(0, D, 2, dtype=torch.float64) / D))).float().to(dev)

    k_ref, v_ref = k_cache.clone(), v_cache.clone()
    ks_ref = ks.clone() if ks is not None else None
    vs_ref = vs.clone() if vs is not None else None
    q = attention_hd.prep(qkv, positions, inv_freq, slots.int().to(dev), k_cache, v_cache, hq, hkv, ks, vs,
                          gated=gated)

    cos, sin = reference.rotary_cos_sin(positions, inv_freq, (D // 2, 0, 0))
    qg = qkv[:, : qw * hq].view(t, hq, qw // D, D)
    q_ref = reference.apply_rotary(qg[:, :, 0].contiguous(), cos, sin)
    k_new = reference.apply_rotary(qkv[:, qw * hq : qw * hq + D * hkv].reshape(t, hkv, D), cos, sin)
    v_new = qkv[:, qw * hq + D * hkv :].reshape(t, hkv, D)
    reference.write_kv(k_ref, v_ref, k_new, v_new, slots.to(dev), ks_ref, vs_ref)
    assert torch.allclose(q.float(), q_ref.float(), rtol=2e-3, atol=2e-3)
    if kv_dtype == torch.int8:
        assert (k_cache.int() - k_ref.int()).abs().max().item() <= 1
        assert torch.allclose(ks, ks_ref, rtol=2e-3, atol=0)
        assert torch.allclose(vs, vs_ref, rtol=1e-5, atol=0)
        assert (v_cache.int() - v_ref.int()).abs().max().item() <= 1
    else:
        assert torch.allclose(k_cache.float(), k_ref.float(), rtol=2e-3, atol=2e-3)
        assert torch.equal(v_cache, v_ref)

    want = reference.paged_attention(q, k_cache, v_cache, qs, ctx, tables.to(dev), D ** -0.5, ks, vs)
    want = want.reshape(t, hq * D)
    want = (reference.sigmoid_gate(want, qg[:, :, 1].reshape(t, hq * D)) if gated else want).float()
    qs_t = torch.tensor(qs, dtype=torch.int32, device=dev)
    ctx_t = torch.tensor(ctx, dtype=torch.int32, device=dev)
    tables_t = tables.to(dev)
    got = attention_hd.prefill(q, qkv, k_cache, v_cache, tables_t, qs, qs_t, ctx_t, D ** -0.5, ks, vs,
                               gated).float()
    assert (got - want).abs().max().item() < 2e-2 * max(1.0, want.abs().max().item())
    if (hq // hkv) * max(new) <= attention_hd.DECODE_ROWS:
        got = attention_hd.decode(q, qkv, k_cache, v_cache, tables_t, qs_t, ctx_t, max(new), blocks, D ** -0.5, ks,
                                  vs, gated).float()
        assert (got - want).abs().max().item() < 5e-3 * max(1.0, want.abs().max().item())


@pytest.mark.parametrize("kv_dtype, block_size", [(torch.int8, 16), (torch.int8, 64), (torch.int8, 48),
                                                  (torch.float16, 16), (torch.float16, 48)])
@pytest.mark.parametrize("new, ctx", [([1], [9000]), ([1, 1, 1, 1], [4100, 130, 2049, 6000]), ([8, 2], [5000, 300])])
def test_decode_long_context(kv_dtype, block_size, new, ctx):
    needs_gpu()
    dev = torch.device("cuda")
    torch.manual_seed(2)
    hq, hkv = 32, 2
    per = max(c + n for c, n in zip(ctx, new)) // block_size + 2
    gen = torch.Generator().manual_seed(block_size)
    tables = torch.randperm(len(new) * per, generator=gen).int().view(len(new), per).to(dev)
    nb = len(new) * per
    k_cache = torch.randint(-127, 128, (nb, block_size, hkv, D), dtype=torch.int8, device=dev)
    v_cache = torch.randint(-127, 128, (nb, block_size, hkv, D), dtype=torch.int8, device=dev)
    ks = torch.rand(nb, block_size, hkv, device=dev) * 0.02
    vs = torch.rand(nb, block_size, hkv, device=dev) * 0.02
    if kv_dtype == torch.float16:
        k_cache, v_cache = (k_cache.float() * ks[..., None]).half(), (v_cache.float() * vs[..., None]).half()
        ks = vs = None
    qs = [0]
    for n in new:
        qs.append(qs[-1] + n)
    t = qs[-1]
    q = (torch.randn(t, hq, D, device=dev) * 2).half()
    qkv = torch.randn(t, 2 * D * hq + 2 * hkv * D, device=dev).half()
    gate = qkv[:, : 2 * D * hq].view(t, hq, 2, D)[:, :, 1].reshape(t, hq * D)
    want = reference.paged_attention(q, k_cache, v_cache, qs, ctx, tables, D ** -0.5, ks, vs).reshape(t, hq * D)
    want = reference.sigmoid_gate(want, gate).float()
    qs_t = torch.tensor(qs, dtype=torch.int32, device=dev)
    ctx_t = torch.tensor(ctx, dtype=torch.int32, device=dev)
    got = attention_hd.decode(q, qkv, k_cache, v_cache, tables, qs_t, ctx_t, max(new), per, D ** -0.5, ks, vs,
                              True).float()
    assert (got - want).abs().max().item() < 5e-3 * max(1.0, want.abs().max().item())


@pytest.mark.parametrize("block_size", [8, 16, 32])
@pytest.mark.parametrize("hq, hkv, new, ctx", [(32, 2, [8, 3], [5000, 40]), (16, 2, [16], [3000]),
                                               (8, 8, [40], [100]), (32, 2, [17], [2000]), (32, 2, [1], [5000]), (16, 2, [2, 1], [3000, 70]),
                                               (8, 2, [4, 3, 1], [2100, 9, 31]), (16, 1, [1, 1], [40, 33])])
def test_decode_warp_and_verify_kernels(block_size, hq, hkv, new, ctx):
    """Steps of up to 16 query rows per sequence and KV head (decode_i8w_hd) and of more than 32 (verify_i8_hd, in
    groups of 128 rows): several tokens per sequence, contexts shorter than one chunk and longer than one split,
    blocks of 8 to 32 tokens."""
    needs_gpu()
    dev = torch.device("cuda")
    torch.manual_seed(3)
    per = max(c + n for c, n in zip(ctx, new)) // block_size + 2
    gen = torch.Generator().manual_seed(block_size + hq)
    tables = torch.randperm(len(new) * per, generator=gen).int().view(len(new), per).to(dev)
    nb = len(new) * per
    k_cache = torch.randint(-127, 128, (nb, block_size, hkv, D), dtype=torch.int8, device=dev)
    v_cache = torch.randint(-127, 128, (nb, block_size, hkv, D), dtype=torch.int8, device=dev)
    ks = torch.rand(nb, block_size, hkv, device=dev) * 0.02
    vs = torch.rand(nb, block_size, hkv, device=dev) * 0.02
    qs = [0]
    for n in new:
        qs.append(qs[-1] + n)
    t = qs[-1]
    q = (torch.randn(t, hq, D, device=dev) * 2).half()
    qkv = torch.randn(t, 2 * D * hq + 2 * hkv * D, device=dev).half()
    gate = qkv[:, : 2 * D * hq].view(t, hq, 2, D)[:, :, 1].reshape(t, hq * D)
    want = reference.paged_attention(q, k_cache, v_cache, qs, ctx, tables, D ** -0.5, ks, vs).reshape(t, hq * D)
    want = reference.sigmoid_gate(want, gate).float()
    qs_t = torch.tensor(qs, dtype=torch.int32, device=dev)
    ctx_t = torch.tensor(ctx, dtype=torch.int32, device=dev)
    got = attention_hd.decode(q, qkv, k_cache, v_cache, tables, qs_t, ctx_t, max(new), per, D ** -0.5, ks, vs,
                              True).float()
    assert torch.isfinite(got).all()
    assert (got - want).abs().max().item() < 5e-3 * max(1.0, want.abs().max().item())


HD_CANON_CASES = [
    (32, 2, 16, [5000, 40], 8),
    (32, 2, 16, [5116, 1], 8),
    (32, 2, 8, [10230, 300, 2047], 3),
    (8, 2, 16, [2556, 9], 6),
    (8, 2, 16, [5117, 10236], 6),
    (32, 2, 16, [81911], 1),
]
"""Steps of the row-invariant tests: MiniCPM5's 32/2 heads (128 rows per KV head at 8 tokens), a head group that does
not fill 16 rows per token, rows that cross a step of the range ladder (5,120 and 10,240 keys), also inside a step of
16 rows per KV head (the plain-step kernel), a plain step."""
HD_RI_VARIANTS = ["decode_canon", "decode_tokens"]
"""The row-invariant attention variants (attention_hd.ROW_INVARIANT_ATTENTION "ranges" and "tokens")."""


def _hd_canon_case(hq, hkv, block_size, ctx, n, seed):
    """INT8 caches with shuffled block tables, queries and qkv rows for len(ctx) sequences of n new tokens."""
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    per = max(ctx) // block_size + n // block_size + 2
    gen = torch.Generator().manual_seed(seed)
    tables = torch.randperm(len(ctx) * per, generator=gen).int().view(len(ctx), per).to(dev)
    nb = len(ctx) * per
    k_cache = torch.randint(-127, 128, (nb, block_size, hkv, D), dtype=torch.int8, device=dev)
    v_cache = torch.randint(-127, 128, (nb, block_size, hkv, D), dtype=torch.int8, device=dev)
    ks = torch.rand(nb, block_size, hkv, device=dev) * 0.02
    vs = torch.rand(nb, block_size, hkv, device=dev) * 0.02
    t = n * len(ctx)
    q = (torch.randn(t, hq, D, device=dev) * 2).half()
    qkv = torch.randn(t, 2 * D * hq + 2 * hkv * D, device=dev).half()
    return q, qkv, k_cache, v_cache, tables, ks, vs


@pytest.mark.parametrize("variant", HD_RI_VARIANTS)
@pytest.mark.parametrize("hq, hkv, block_size, ctx, n", HD_CANON_CASES)
def test_decode_canon_matches_reference(hq, hkv, block_size, ctx, n, variant):
    """The row-invariant mode (decode_canon and decode_tokens) computes the gated attention of the reference, also
    with NaN in the reused workspace memory."""
    needs_gpu()
    from seventy.ops import kernels

    dev = torch.device("cuda")
    q, qkv, k_cache, v_cache, tables, ks, vs = _hd_canon_case(hq, hkv, block_size, ctx, n, 21)
    t = q.shape[0]
    qs = [b * n for b in range(len(ctx) + 1)]
    gate = qkv[:, : 2 * D * hq].view(t, hq, 2, D)[:, :, 1].reshape(t, hq * D)
    want = reference.paged_attention(q, k_cache, v_cache, qs, ctx, tables, D ** -0.5, ks, vs).reshape(t, hq * D)
    want = reference.sigmoid_gate(want, gate).float()
    poison = torch.full((t * hq * kernels.VERIFY_CANON * 130,), float("nan"), device=dev)
    del poison
    fn = getattr(attention_hd, variant)
    got = fn(q, qkv, k_cache, v_cache, tables, torch.tensor(qs, dtype=torch.int32, device=dev),
             torch.tensor(ctx, dtype=torch.int32, device=dev), n, D ** -0.5, ks, vs).float()
    assert torch.isfinite(got).all()
    assert (got - want).abs().max().item() < 5e-3 * max(1.0, want.abs().max().item())


@pytest.mark.parametrize("variant", HD_RI_VARIANTS)
@pytest.mark.parametrize("hq, hkv, block_size, ctx, n", HD_CANON_CASES)
def test_decode_canon_rows_do_not_depend_on_the_step(hq, hkv, block_size, ctx, n, variant):
    """Each row of a verify step (n tokens per sequence) gets the bits of a plain step at its position, of a step of
    the first tokens only, and of a step of its sequence alone in the row-invariant mode (decode_canon: steps of up
    to 16 rows per KV head take the plain-step kernel, larger steps the verify kernel; decode_tokens: each token as a
    plain step). decode_tokens' plain steps are those of the default mode for one sequence."""
    needs_gpu()
    dev = torch.device("cuda")
    q, qkv, k_cache, v_cache, tables, ks, vs = _hd_canon_case(hq, hkv, block_size, ctx, n, 22)
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=dev)  # noqa: E731
    seqs = len(ctx)
    fn = getattr(attention_hd, variant)
    poison_memory()
    full = fn(q, qkv, k_cache, v_cache, tables, i32([b * n for b in range(seqs + 1)]), i32(ctx), n, D ** -0.5, ks, vs)
    for j in range(n):
        rows = torch.tensor([b * n + j for b in range(seqs)], device=dev)
        poison_memory()
        plain = fn(q[rows], qkv[rows], k_cache, v_cache, tables, i32(list(range(seqs + 1))), i32([c + j for c in ctx]),
                   1, D ** -0.5, ks, vs)
        assert torch.equal(plain, full[rows]), f"token {j}"
        if variant == "decode_tokens":
            for b, c in enumerate(ctx):
                poison_memory()
                one = attention_hd.decode(q[b * n + j : b * n + j + 1], qkv[b * n + j : b * n + j + 1], k_cache,
                                          v_cache, tables[b : b + 1], i32([0, 1]), i32([c + j]), 1, 0, D ** -0.5,
                                          ks, vs)
                assert torch.equal(one, full[b * n + j : b * n + j + 1]), f"default plain step {b} {j}"
    for k in range(2, n):
        rows = torch.tensor([b * n + j for b in range(seqs) for j in range(k)], device=dev)
        starts = i32([b * k for b in range(seqs + 1)])
        poison_memory()
        first = fn(q[rows], qkv[rows], k_cache, v_cache, tables, starts, i32(ctx), k, D ** -0.5, ks, vs)
        assert torch.equal(first, full[rows]), f"first {k} tokens"
    for b, c in enumerate(ctx):
        part = slice(b * n, (b + 1) * n)
        poison_memory()
        alone = fn(q[part], qkv[part], k_cache, v_cache, tables[b : b + 1], i32([0, n]), i32([c]), n, D ** -0.5, ks,
                   vs)
        assert torch.equal(alone, full[part]), f"sequence {b}"


@pytest.mark.parametrize("variant", HD_RI_VARIANTS)
def test_steps_with_other_token_counts_per_sequence_keep_the_rows_of_plain_steps(variant):
    """A host verify step whose sequences have 1, 3 and 8 new tokens (kernels.by_token_count around the variant)
    gives each row the bits of a plain step at its position."""
    needs_gpu()
    from seventy.ops import kernels

    dev = torch.device("cuda")
    ctx, counts = [700, 5000, 2047], [1, 3, 8]
    q, qkv, k_cache, v_cache, tables, ks, vs = _hd_canon_case(32, 2, 16, ctx, 8, 23)
    rows = [b * 8 + j for b, n in enumerate(counts) for j in range(n)]
    q, qkv = q[rows].contiguous(), qkv[rows].contiguous()
    starts = [0]
    for n in counts:
        starts.append(starts[-1] + n)
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=dev)  # noqa: E731
    fn = getattr(attention_hd, variant)
    poison_memory()
    got = kernels.by_token_count(
        lambda q_, qkv_, t_, s_, c_, n: fn(q_, qkv_, k_cache, v_cache, t_, s_, c_, n, D ** -0.5, ks, vs),
        q, qkv, tables, starts, i32(ctx), q.shape[1] * q.shape[2])
    for b, n in enumerate(counts):
        for j in range(n):
            r = starts[b] + j
            poison_memory()
            plain = fn(q[r : r + 1], qkv[r : r + 1], k_cache, v_cache, tables[b : b + 1], i32([0, 1]),
                       i32([ctx[b] + j]), 1, D ** -0.5, ks, vs)
            assert torch.equal(plain, got[r : r + 1]), (b, j)
