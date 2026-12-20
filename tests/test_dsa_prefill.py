"""The prefill DSA kernels of csrc/dsa_prefill.cu against the kernels of csrc/dsa.cu and the FP64 definitions in
seventy/ops/dsa.py: the sampled-threshold selector (seventy_dsa_select_sampled) must give bitwise the selection of
the full-score selector (seventy_dsa_select), at short and long contexts (up to 1M keys), with several sequences,
slices of rows and exact ties (ties take the lower position)."""

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

BS = 16


def _case(contexts, new_rows, seed, w_mode="random", duplicate=0):
    """Index caches and queries of sequences with the given contexts and new rows (made on the GPU): a dict with the
    select arguments and, per sequence, the slots of its positions. w_mode: random (as in real data, some head weights
    below 0 but not all), zero (every score 0), negative (every head weight below 0, so that every score is 0 or less)
    or mixed (zero for every third row). duplicate:
    the keys repeat that many distinct values (exact ties)."""
    from seventy.ops import dsa

    g = torch.Generator(device="cuda").manual_seed(seed)
    totals = [c + r for c, r in zip(contexts, new_rows)]
    tables, offset = [], 1
    for total in totals:
        blocks = -(-total // BS)
        tables.append(torch.randperm(blocks, generator=g, device="cuda").int() + offset)
        offset += blocks
    table = torch.zeros(len(totals), max(t.numel() for t in tables), dtype=torch.int32, device="cuda")
    for b, t in enumerate(tables):
        table[b, : t.numel()] = t
    idx_k = torch.zeros(offset + 1, BS, 128, dtype=torch.uint8, device="cuda")
    idx_s = torch.zeros(offset + 1, BS, dtype=torch.float32, device="cuda")
    kn_w = 1 + torch.randn(128, generator=g, device="cuda") * 0.2
    kn_b = torch.randn(128, generator=g, device="cuda") * 0.1
    slots_of = []
    for b, total in enumerate(totals):
        pos = torch.arange(total, device="cuda")
        slots = (table[b][pos // BS].long() * BS + pos % BS).int()
        slots_of.append(slots)
        base = torch.randn(max(duplicate, 1), 128, generator=g, device="cuda") * 2 + 0.3
        for a in range(0, total, 65536):
            e = min(total, a + 65536)
            if duplicate:
                k_raw = base[torch.randint(0, duplicate, (e - a,), generator=g, device="cuda")]
            else:
                k_raw = torch.randn(e - a, 128, generator=g, device="cuda") * 2 + 0.3
            dsa.index_prep(torch.zeros(e - a, 512, device="cuda"), k_raw, torch.zeros(e - a, 4, device="cuda"), kn_w,
                           kn_b, slots[a:e], idx_k, idx_s, block_size=BS)
    rows = sum(new_rows)
    q_raw = torch.randn(rows, 512, generator=g, device="cuda") * 3
    w_raw = torch.randn(rows, 4, generator=g, device="cuda").abs() + 0.05
    flip = torch.rand(rows, 4, generator=g, device="cuda") < 0.4
    flip[:, 0] = False
    w_raw = torch.where(flip, -w_raw, w_raw)
    if w_mode == "zero":
        w_raw.zero_()
    elif w_mode == "negative":
        w_raw = -w_raw.abs() - 0.1
    elif w_mode == "mixed":
        w_raw[::3] = 0
    q8, w = dsa.index_prep(q_raw, torch.zeros(rows, 128, device="cuda"), w_raw, torch.ones(128, device="cuda"),
                           torch.zeros(128, device="cuda"), torch.full((rows,), -1, dtype=torch.int32, device="cuda"),
                           idx_k, idx_s, block_size=BS)
    qs = torch.tensor([0] + list(torch.tensor(new_rows).cumsum(0)), dtype=torch.int32, device="cuda")
    ctx = torch.tensor(contexts, dtype=torch.int32, device="cuda")
    return {"q8": q8, "w": w, "idx_k": idx_k, "idx_s": idx_s, "table": table, "qs": qs, "ctx": ctx,
            "most": max(new_rows), "slots": slots_of, "contexts": contexts, "new_rows": new_rows}


def _select(c, sampled: bool, monkeypatch, r0=0, r1=None):
    from seventy.ops import dsa

    monkeypatch.setattr(dsa, "SAMPLED", sampled)
    monkeypatch.setattr(dsa, "SAMPLED_MIN", 0)
    r1 = c["q8"].shape[0] if r1 is None else r1
    return dsa.select(c["q8"][r0:r1], c["w"][r0:r1], c["idx_k"], c["idx_s"], c["table"], c["qs"], c["ctx"], BS,
                      c["most"], row0=r0)


def _reference_check(c, sel, b: int, rows: list[int]):
    """The rows (of sequence b, counted in the step) against select_reference of the FP64 scores: equal, or different
    only among keys whose FP64 scores are within 2e-6 of the row's top-th score (FP32 sums)."""
    from seventy.ops import dsa

    start = int(c["qs"][b])
    k8, sk = dsa.index_keys(c["idx_k"], c["idx_s"], c["slots"][b], BS)
    for t in rows:
        visible = c["contexts"][b] + (t - start) + 1
        scores = dsa.index_scores_reference(c["q8"][t : t + 1].double(), c["w"][t : t + 1].double(),
                                            k8[:visible].double(), sk[:visible].double())[0]
        got = sel[t].cpu()
        valid = got[got >= 0]
        assert torch.equal(valid, torch.sort(valid).values), t
        assert valid.numel() == min(visible, dsa.TOP) and valid.unique().numel() == valid.numel(), t
        if visible <= dsa.TOP:
            assert torch.equal(valid, torch.arange(visible, dtype=valid.dtype)), t
            continue
        order = torch.sort(scores, descending=True, stable=True).indices[: dsa.TOP]
        want = torch.sort(order).values.cpu().to(torch.int32)
        if torch.equal(valid, want):
            continue
        kth = float(torch.sort(scores, descending=True).values[dsa.TOP - 1])
        diff = set(valid.tolist()) ^ set(want.tolist())
        for p in diff:
            assert abs(float(scores[p]) - kth) <= 2e-6 * max(abs(kth), 1e-30), (t, p)


@pytest.mark.parametrize("context,rows", [(2100, 300), (6000, 200), (40000, 160), (131072, 96), (524288, 64),
                                          (1048576, 40)])
def test_sampled_select_equals_full_score_select(context, rows, monkeypatch):
    from seventy.ops import dsa

    c = _case([context], [rows], seed=context % 1000 + rows)
    full = _select(c, False, monkeypatch)
    before = dict(dsa.SAMPLED_STATS)
    fast = _select(c, True, monkeypatch)
    assert torch.equal(fast, full)
    assert dsa.SAMPLED_STATS["rows"] - before["rows"] == rows
    assert dsa.SAMPLED_STATS["again"] == before["again"]
    _reference_check(c, fast, 0, [0, rows // 2, rows - 1])


def test_sampled_select_of_several_sequences_and_slices(monkeypatch):
    """Several sequences of different lengths in one call (some rows dense), and the rows in slices (row0, as the
    prefill split over GPUs does): the same selection as the full-score selector."""
    c = _case([0, 70000, 3000, 9000], [2500, 300, 1500, 700], seed=11)
    full = _select(c, False, monkeypatch)
    fast = _select(c, True, monkeypatch)
    assert torch.equal(fast, full)
    rows = c["q8"].shape[0]
    per = -(-rows // 3)
    sliced = torch.cat([_select(c, True, monkeypatch, a, min(rows, a + per)) for a in range(0, rows, per)])
    assert torch.equal(sliced, full)
    _reference_check(c, fast, 1, [2500, 2799])
    _reference_check(c, fast, 3, [4300, 4999])


@pytest.mark.parametrize("w_mode,duplicate,context", [("zero", 0, 20000), ("negative", 0, 30000),
                                                      ("mixed", 0, 140000), ("random", 40, 50000),
                                                      ("random", 3, 300000)])
def test_sampled_select_ties_take_lower_positions(w_mode, duplicate, context, monkeypatch):
    """Exact ties: rows whose scores are all 0 (zero weights) or all at most 0 (negative weights; many keys tie at
    0), and keys that repeat a few values. The lower position wins every tie, as in the full-score selector."""
    c = _case([context], [64], seed=17, w_mode=w_mode, duplicate=duplicate)
    full = _select(c, False, monkeypatch)
    fast = _select(c, True, monkeypatch)
    assert torch.equal(fast, full)
    if w_mode == "zero":
        assert torch.equal(fast.cpu(), torch.arange(2048, dtype=torch.int32).expand(64, -1))
    _reference_check(c, fast, 0, [0, 33, 63])


def _attention_case(total: int, rows: int, hq: int, seed: int, shared: bool = True):
    """An INT8 KV cache of `total` positions (shuffled blocks), queries of `rows` rows with hq heads, and selections:
    the first rows see fewer than 2048 keys (dense, -1 after them), the others 2048 positions that neighbouring rows
    mostly share (shared) or independent ones."""
    from seventy.ops import dsa

    g = torch.Generator(device="cuda").manual_seed(seed)
    blocks = -(-total // BS)
    table = (torch.randperm(blocks, generator=g, device="cuda").int() + 1)[None]
    pos = torch.arange(total, device="cuda")
    slots = (table[0][pos // BS].long() * BS + pos % BS).int()
    kc = torch.zeros(blocks + 2, BS, 1, 256, dtype=torch.int8, device="cuda")
    vc = torch.zeros_like(kc)
    ks = torch.zeros(blocks + 2, BS, 1, dtype=torch.float32, device="cuda")
    vs = torch.zeros_like(ks)
    kv = torch.randn(total, 512, generator=g, device="cuda") * 2
    q_all = torch.zeros(total, 768, dtype=torch.float16, device="cuda")
    q_all[:, 256:] = kv.half()
    dsa.kv_prep(q_all[:, :256], q_all[:, 256:512], q_all[:, 512:], slots, kc, vc, ks, vs)
    q = (torch.randn(rows, hq, 256, generator=g, device="cuda") * 0.5).half()
    sel = torch.full((rows, dsa.TOP), -1, dtype=torch.int32, device="cuda")
    base = torch.randperm(total, generator=g, device="cuda")[: 3 * dsa.TOP]
    for r in range(rows):
        n = [1, 63, 64, 65, 700, 2047][r] if r < 6 else dsa.TOP
        if shared:
            pick = base[torch.randperm(base.numel(), generator=g, device="cuda")[:n]]
        else:
            pick = torch.randperm(total, generator=g, device="cuda")[:n]
        sel[r, :n] = torch.sort(pick).values.int()
    qs = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    return q, kc, vc, ks, vs, sel, table, qs, kv


@pytest.mark.parametrize("hq,rows,shared", [(8, 300, True), (6, 512, True), (5, 260, False), (4, 400, True),
                                            (1, 250, False)])
def test_narrow_attention_equals_attention(hq, rows, shared, monkeypatch):
    """The prefill attention for up to 8 heads per GPU (seventy_dsa_attention_narrow) gives bitwise the output of
    seventy_dsa_attention, also for rows with fewer than 2048 selected keys; both match the FP32 reference."""
    from seventy.ops import dsa

    q, kc, vc, ks, vs, sel, table, qs, kv = _attention_case(60000, rows, hq, seed=rows + hq, shared=shared)
    monkeypatch.setattr(dsa, "NARROW", False)
    want = dsa.attention(q, kc, vc, ks, vs, sel, table, qs)
    monkeypatch.setattr(dsa, "NARROW", True)
    got = dsa.attention(q, kc, vc, ks, vs, sel, table, qs)
    assert torch.equal(got, want)
    check = [0, 1, 3, 5, rows // 2, rows - 1]
    kv16 = kv.half()
    ref = dsa.sparse_attention_reference(q[check].float(), dsa.kv_int8_reference(kv16[:, :256]),
                                         dsa.kv_int8_reference(kv16[:, 256:]), sel[check])
    torch.testing.assert_close(got[check].float(), ref, rtol=2e-2, atol=2e-3)
