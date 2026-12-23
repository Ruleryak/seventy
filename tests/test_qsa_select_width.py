"""The decode-path selection of a Qwen4-Exp attention layer (kernels.qsa_select, steps of up to PREFILL_ROWS rows)
gets a score matrix whose rows are as long as the step's block tables allow, not as long as the whole KV cache: a
cache of millions of tokens made every step of a few rows allocate hundreds of MiB of scores and launch tens of
thousands of empty thread blocks per row. The layer runs with stand-in kernels on the CPU."""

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
