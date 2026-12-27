"""The block scores of a Qwen4-Exp attention layer's selection stay small at any cache size and context. The decode
path (kernels.qsa_select, steps of up to PREFILL_ROWS rows) gets a score matrix whose rows are as long as the step's
block tables allow, not as long as the whole KV cache: a cache of millions of tokens made every step of a few rows
allocate hundreds of MiB of scores and launch tens of thousands of empty thread blocks per row. The prefill path
(kernels.qsa_select_prefill) scores at most SELECT_SCORE_BYTES at once: at 1,048,576 tokens of context, 256 rows took
256 MiB that the engine's profile (short prompts) never measured. Every prompt step holds the pooled keys and the
score workspace of a prompt at the cache's longest context, so the profile measures them. The layer runs with
stand-in kernels on the CPU."""

from types import SimpleNamespace

import pytest
import torch

from seventy.engine.step import SequenceChunk, StepInput
from seventy.model import qwen4_exp
from seventy.ops import kernels


def _layer() -> qwen4_exp.ExpAttention:
    layer = object.__new__(qwen4_exp.ExpAttention)
    exp = SimpleNamespace(indexer_budget=2048, indexer_compress=4)
    layer.cfg = SimpleNamespace(exp=exp, rotary_dim=64)
    layer.peer = None
    layer.attn = SimpleNamespace(qkv=lambda x: x, q_norm=None, k_norm=None, inv_freq=None, section=None, heads=2,
                                 kv_heads=1, eps=1e-6, rope_scale=1.0, scale=1.0, own=(0, 2),
                                 o_proj=lambda o: o, _owned=lambda o: o)
    layer.indexer = SimpleNamespace(prep=lambda x, cos, sin: (x, x), k_norm=None, eps=1e-6)
    return layer


@pytest.mark.parametrize("cache_blocks, tables, want", [
    (1_000_000, [40, 3], 40 * 16 // 4),
    (1_000_000, [65_536], 65_536 * 16 // 4),
    (100, [400], 100 * 16 // 4),
])
def test_scores_rows_follow_the_block_tables(monkeypatch, cache_blocks, tables, want):
    seen = []

    def select(q, pooled, block_tables, query_start_t, context_lens_t, compress, top, max_blocks, block_size,
               row0=0):
        seen.append(max_blocks)
        return torch.zeros(q.shape[0], 1, dtype=torch.int32)

    monkeypatch.setattr(qwen4_exp, "INDEXER_SIDE", False)
    monkeypatch.setattr(kernels, "qsa_pool", lambda *a, **kw: None)
    monkeypatch.setattr(kernels, "attn_prep", lambda qkv, *a, **kw: qkv)
    monkeypatch.setattr(kernels, "qsa_select", select)
    monkeypatch.setattr(kernels, "qsa_attention", lambda q, *a, **kw: q)
    chunks = [SequenceChunk(token_ids=[1], context_len=n * 16 - 1, block_table=list(range(n)), state_slot=i)
              for i, n in enumerate(tables)]
    step = StepInput.build(chunks, 16, "cpu")
    cache = SimpleNamespace(num_blocks=cache_blocks, block_size=16, kv_split=1, kv_part=0, pooled={0: None},
                            idx_ring={0: None}, positions=None, k={0: None}, v={0: None}, k_scale={}, v_scale={})
    x = torch.zeros(len(tables), 8)
    _layer()._kernels(x, step, cache, 0, None, None, SimpleNamespace(custom=None))
    assert seen == [want]


def _prefill_cache(blocks: int, max_context: int) -> SimpleNamespace:
    return SimpleNamespace(num_blocks=blocks, block_size=16, kv_split=1, kv_part=0, pooled={0: torch.empty(1, 4, 2)},
                           idx_ring={0: None}, positions=None, k={0: None}, v={0: None}, k_scale={}, v_scale={},
                           max_context=max_context)


@pytest.mark.parametrize("context, want_rows", [(4096, [256, 44]), (262_144 - 300, [256, 44]),
                                                (1_048_576 - 300, [64] * 4 + [44])])
def test_prefill_scores_stay_within_the_bound(monkeypatch, context, want_rows):
    calls = []

    def select_prefill(q, keys, query_start_t, context_lens_t, compress, top, row0, scores=None):
        assert scores.numel() >= q.shape[0] * keys.shape[0]
        calls.append((q.shape[0], keys.shape[0], row0))
        return torch.arange(row0, row0 + q.shape[0], dtype=torch.int32)[:, None]

    def attention(q, qkv, k, v, ks, vs, sel, *a, row0=0, **kw):
        assert sel[:, 0].tolist() == list(range(row0, row0 + q.shape[0]))
        return q

    monkeypatch.setattr(qwen4_exp, "INDEXER_SIDE", False)
    monkeypatch.setattr(kernels, "qsa_pool", lambda *a, **kw: None)
    monkeypatch.setattr(kernels, "attn_prep", lambda qkv, *a, **kw: qkv)
    monkeypatch.setattr(kernels, "qsa_select_prefill", select_prefill)
    monkeypatch.setattr(kernels, "qsa_attention", attention)
    layer = _layer()
    monkeypatch.setattr(layer, "_pooled_keys", lambda cache, i, step, b, blocks, out: out, raising=False)
    n = 300
    blocks = -(-(context + n) // 16)
    step = StepInput.build([SequenceChunk(token_ids=[1] * n, context_len=context, block_table=list(range(blocks)),
                                          state_slot=0)], 16, "cpu")
    cache = _prefill_cache(blocks, 0)
    out = layer._kernels(torch.zeros(n, 8), step, cache, 0, None, None, SimpleNamespace(custom=None))
    assert out.shape[0] == n
    assert [rows for rows, _, _ in calls] == want_rows
    assert [r0 for _, _, r0 in calls] == [sum(want_rows[:i]) for i in range(len(want_rows))]
    assert max(rows * nb * 4 for rows, nb, _ in calls) <= qwen4_exp.SELECT_SCORE_BYTES


@pytest.mark.parametrize("chunks", [
    [(0, 512), (0, 7680)],
    [(1_048_576 - 1024 - 8192, 8192)],
    [(1_048_576 - 1024 - 16, 16), (40_000, 200), (0, 7976)],
])
def test_every_prompt_step_holds_the_buffers_of_the_longest_context(monkeypatch, chunks):
    """A prompt step of short prompts (as the engine's profile: 512 tokens with prompt logprobs, then 7,680) holds the
    same pooled-key buffer and score workspace as a step at 1,047,552 tokens of context, on a cache whose longest
    context is 1,048,576 tokens: one key buffer for all sequences of the step."""
    keys_buffers, workspaces = set(), set()

    def pooled_keys(cache, i, step, b, blocks, out):
        assert out.shape[0] == blocks
        keys_buffers.add(out.untyped_storage().nbytes())
        return out

    def select_prefill(q, keys, query_start_t, context_lens_t, compress, top, row0, scores=None):
        workspaces.add(scores.numel() * scores.element_size())
        return torch.zeros(q.shape[0], 1, dtype=torch.int32)

    monkeypatch.setattr(qwen4_exp, "INDEXER_SIDE", False)
    monkeypatch.setattr(kernels, "qsa_pool", lambda *a, **kw: None)
    monkeypatch.setattr(kernels, "attn_prep", lambda qkv, *a, **kw: qkv)
    monkeypatch.setattr(kernels, "qsa_select_prefill", select_prefill)
    monkeypatch.setattr(kernels, "qsa_attention", lambda q, *a, **kw: q)
    layer = _layer()
    monkeypatch.setattr(layer, "_pooled_keys", pooled_keys, raising=False)
    seqs = [SequenceChunk(token_ids=[1] * n, context_len=ctx, block_table=list(range(-(-(ctx + n) // 16))),
                          state_slot=i) for i, (ctx, n) in enumerate(chunks)]
    step = StepInput.build(seqs, 16, "cpu")
    cache = _prefill_cache(65_536, 1_048_576)
    rows = sum(n for _, n in chunks)
    layer._kernels(torch.zeros(rows, 8), step, cache, 0, None, None, SimpleNamespace(custom=None))
    most = 1_048_576 // 4
    assert keys_buffers == {most * 2 * 4}
    assert workspaces == {qwen4_exp.select_score_values(most) * 4}
    assert qwen4_exp.select_score_values(most) * 4 == qwen4_exp.SELECT_SCORE_BYTES


@pytest.mark.parametrize("blocks", [1, 511, 512, 2048, 65_535, 65_536, 65_537, 100_000, 262_144, 524_287, 524_288,
                                    524_289, 1_048_576])
def test_the_score_workspace_holds_every_call_up_to_its_blocks(blocks):
    """select_score_values(blocks) is the largest rows x blocks of a call on n <= blocks pooled key blocks."""
    edges = {n for n in (65_536, 524_288) if n <= blocks}
    ns = {*range(1, blocks + 1, max(1, blocks // 4096)), blocks} | edges
    assert qwen4_exp.select_score_values(blocks) == max(qwen4_exp.select_prefill_rows(n) * n for n in ns)


@pytest.mark.parametrize("block_size, blocks", [(16, 1), (16, 37), (16, 400), (32, 401), (64, 1023)])
def test_pooled_keys_follow_the_block_table(block_size, blocks):
    """_pooled_keys gives pooled key i from row (4 i mod block_size) / 4 of table block 4 i / block_size."""
    g = torch.Generator().manual_seed(block_size + blocks)
    per = block_size // 4
    table_len = -(-blocks // per) + 2
    cache_blocks = 3 * table_len
    pooled = torch.randn(cache_blocks, per, 8, generator=g).half()
    table = torch.randperm(cache_blocks, generator=g)[:table_len].to(torch.int32)
    step = SimpleNamespace(block_tables=torch.stack((torch.zeros_like(table), table)))
    cache = SimpleNamespace(block_size=block_size, pooled={0: pooled})
    layer = _layer()
    out = torch.full((blocks + 5, 8), float("nan"), dtype=torch.float16)
    got = layer._pooled_keys(cache, 0, step, 1, blocks, out[:blocks])
    pos = torch.arange(blocks) * 4
    want = pooled.view(-1, 8)[table.long()[pos // block_size] * per + (pos % block_size) // 4]
    assert got.data_ptr() == out.data_ptr()
    assert torch.equal(out[:blocks], want)
    assert torch.isnan(out[blocks:]).all()


def _gpu():
    from seventy.ops import kernels_available

    if not (torch.cuda.is_available() and kernels_available()):
        pytest.skip("needs a CUDA GPU and the kernel library")


@pytest.mark.gpu
def test_long_context_parts_select_what_one_call_selects():
    """On the GPU, at 1,048,576 tokens of context: the prefill selection of 256 rows in parts of
    select_prefill_rows rows (64) gives the same positions as one call over the 256 rows, and the decode-path
    selection (kernels.qsa_select) gives the same positions with the row length of the block tables as with the
    row length of a cache four times larger."""
    _gpu()
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(7)
    dev = "cuda"
    heads, dim, c, top, bs = 4, 128, 4, 512, 16
    ctx, new = 1_048_576 - 256, 256
    nb = (ctx + new) // c
    keys = torch.randn(nb, dim, generator=g).half().to(dev)
    q = torch.randn(new, heads, dim, generator=g).half().to(dev)
    qs = torch.tensor([0, new], dtype=torch.int32, device=dev)
    ctx_t = torch.tensor([ctx], dtype=torch.int32, device=dev)
    whole = kernels.qsa_select_prefill(q, keys, qs, ctx_t, c, top, 0)
    rows = qwen4_exp.select_prefill_rows(nb)
    assert rows == 64
    parts = torch.cat([kernels.qsa_select_prefill(q[r:r + rows], keys, qs, ctx_t, c, top, r)
                       for r in range(0, new, rows)])
    assert torch.equal(parts, whole)
    blocks = -(-(ctx + new) // bs)
    table = torch.arange(blocks, dtype=torch.int32, device=dev)[None]
    pooled = keys.view(blocks, bs // c, dim)
    tail = q[-8:]
    qs8 = torch.tensor([0, 8], dtype=torch.int32, device=dev)
    ctx8 = torch.tensor([ctx + new - 8], dtype=torch.int32, device=dev)
    bounded = kernels.qsa_select(tail, pooled, table, qs8, ctx8, c, top, blocks * bs // c, bs)
    wide = kernels.qsa_select(tail, pooled, table, qs8, ctx8, c, top, 4 * blocks * bs // c, bs)
    assert torch.equal(bounded, wide)


@pytest.mark.gpu
@pytest.mark.parametrize("heads, context", [(4, 1_048_576), (8, 16_384)])
def test_long_context_buffers_select_what_new_tensors_select(heads, context):
    """On the GPU: the pooled keys that _pooled_keys gathers into a NaN-filled buffer of a longer context, from a
    shuffled block table, are the keys of the per-position formula, and the selection with its scores in a NaN-filled
    workspace (select_score_values) gives the same positions as with new tensors. Four heads of 128: the tensor-core
    score kernel, at 1,048,576 tokens; eight heads: the cuBLAS scores."""
    _gpu()
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(heads)
    dev = "cuda"
    dim, c, top, bs = 128, 4, 512, 16
    ctx, new = context - 256, 256
    nb = (ctx + new) // c
    per = bs // c
    blocks = -(-(ctx + new) // bs)
    pooled = torch.randn(blocks + 3, per, dim, generator=g).half().to(dev)
    table = torch.randperm(blocks + 3, generator=g)[:blocks].to(torch.int32).to(dev)
    step = SimpleNamespace(block_tables=table[None])
    cache = SimpleNamespace(block_size=bs, pooled={0: pooled})
    most = nb + 1000
    pool = torch.full((most, dim), float("nan"), dtype=torch.float16, device=dev)
    keys = _layer()._pooled_keys(cache, 0, step, 0, nb, pool[:nb])
    pos = torch.arange(nb, device=dev) * c
    plain = pooled.view(-1, dim)[table.long()[pos // bs] * per + (pos % bs) // c]
    assert torch.equal(keys, plain)
    q = torch.randn(new, heads, dim, generator=g).half().to(dev)
    qs = torch.tensor([0, new], dtype=torch.int32, device=dev)
    ctx_t = torch.tensor([ctx], dtype=torch.int32, device=dev)
    ws = torch.full((qwen4_exp.select_score_values(most),), float("nan"), dtype=torch.float32, device=dev)
    rows = qwen4_exp.select_prefill_rows(nb)
    for r in range(0, new, rows):
        got = kernels.qsa_select_prefill(q[r:r + rows], keys, qs, ctx_t, c, top, r, scores=ws)
        want = kernels.qsa_select_prefill(q[r:r + rows], plain.clone(), qs, ctx_t, c, top, r)
        assert torch.equal(got, want)
