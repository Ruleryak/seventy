"""The block scores of a Qwen4-Exp attention layer's selection stay small at any cache size and context. The decode
path (kernels.qsa_select, steps of up to PREFILL_ROWS rows) gets a score matrix whose rows are as long as the step's
block tables allow, not as long as the whole KV cache: a cache of millions of tokens made every step of a few rows
allocate hundreds of MiB of scores and launch tens of thousands of empty thread blocks per row. The prefill path
(kernels.qsa_select_prefill) scores at most SELECT_SCORE_BYTES at once: at 1,048,576 tokens of context, 256 rows took
256 MiB that the engine's profile (short prompts) never measured. The layer runs with stand-in kernels on the CPU."""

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


@pytest.mark.parametrize("context, want_rows", [(4096, [256, 44]), (262_144 - 300, [256, 44]),
                                                (1_048_576 - 300, [64] * 4 + [44])])
def test_prefill_scores_stay_within_the_bound(monkeypatch, context, want_rows):
    calls = []

    def select_prefill(q, keys, query_start_t, context_lens_t, compress, top, row0):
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
    monkeypatch.setattr(layer, "_pooled_keys", lambda cache, i, step, b, blocks: torch.empty(blocks, 1), raising=False)
    n = 300
    blocks = -(-(context + n) // 16)
    step = StepInput.build([SequenceChunk(token_ids=[1] * n, context_len=context, block_table=list(range(blocks)),
                                          state_slot=0)], 16, "cpu")
    cache = SimpleNamespace(num_blocks=blocks, block_size=16, kv_split=1, kv_part=0, pooled={0: None},
                            idx_ring={0: None}, positions=None, k={0: None}, v={0: None}, k_scale={}, v_scale={})
    out = layer._kernels(torch.zeros(n, 8), step, cache, 0, None, None, SimpleNamespace(custom=None))
    assert out.shape[0] == n
    assert [rows for rows, _, _ in calls] == want_rows
    assert [r0 for _, _, r0 in calls] == [sum(want_rows[:i]) for i in range(len(want_rows))]
    assert max(rows * nb * 4 for rows, nb, _ in calls) <= qwen4_exp.SELECT_SCORE_BYTES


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
