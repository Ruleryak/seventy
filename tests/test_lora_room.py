"""Adapters that load while the engine runs (lora_runtime.load, then LoraRuntime.plan_room as Engine.load_lora sets it
on every rank) whose LoRA work needs more than the activation reserve's room for it (memory.lora_later_bytes): the
work runs in row ranges that fit the room (LoraRuntime.spans), and each row gets the bits of the same adapters loaded
at the start (no room: every launch group on all rows), in eager steps and in the CUDA graphs: whole copies of a
projection, its added values, its terms (the shrink and expand of each range), norm copies (norm_groups), and the
terms and whole copies of routed experts (row-invariant mode: the per-pick copy products)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from seventy import lora
from seventy.ops import kernels, kernels_available
from test_lora_kernels import _NormGraphStub

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


class _RoomStub(_NormGraphStub):
    """_NormGraphStub (a model for DecodeGraphs: token rows of a fixed FP16 table through the norm "layers.0.norm",
    in a LoRA step the rows of each mix with copies of it from norm_groups) whose logits y W^T (FP32) also take the
    adapters' terms and copies of the site model.layers.0.self_attn.q_proj."""

    __module__ = "seventy.model.test"

    def forward(self, step, cache):
        from seventy import ops

        x = self.emb[step.token_ids]
        y = (x.float() * self.norm).half()
        for rows, (w,) in (ops.NORM_HOOK.norm_groups((self.norm,)) if ops.NORM_HOOK is not None else ()):
            y[rows] = (x.index_select(0, rows).float() * w).half()
        logits = torch.mm(y, self.w.T, out_dtype=torch.float32)
        self.q.add_terms(y, logits)
        return logits, {}


def _adapters() -> dict:
    """t: terms of rank 16 on the projection; c: a whole copy of the projection with a bias and a whole copy of the
    norm (modules_to_save)."""
    g = torch.Generator().manual_seed(95)
    return {
        "t": lora.Adapter("t", Path("t"), "peft", "", [lora.Term("layers.0.self_attn.q_proj", "linear", "",
                                                                  torch.randn(16, 64, generator=g) * 0.1,
                                                                  torch.randn(50, 16, generator=g) * 0.1, 1.0)], "0"),
        "c": lora.Adapter("c", Path("c"), "peft", "", [], "1", [
            lora.SavedWeight("layers.0.self_attn.q_proj", "linear", torch.randn(50, 64, generator=g) * 0.2,
                             torch.randn(50, generator=g), "q"),
            lora.SavedWeight("layers.0.norm", "norm", torch.rand(64, generator=g) + 0.5, None, "n")])}


def _runtime(stub, monkeypatch):
    """A runtime of stub with the adapters t and c loaded as the engine loads them while it runs."""
    from seventy import families, lora_runtime

    adapters = _adapters()
    monkeypatch.setattr(lora, "read", lambda path, family, raw, name=None: adapters[name])
    monkeypatch.setattr(families, "folder_config", lambda path: {})
    monkeypatch.setattr(families, "for_raw", lambda raw: None)
    rt = lora_runtime.LoraRuntime(stub, "model.", 64, "cuda")
    rt.budget = 1 << 20
    for name in ("t", "c"):
        lora_runtime.load(rt, "/path/to/model", name, f"/path/to/{name}")
    return rt


def _poison(rt) -> None:
    """NaN in the runtime's workspaces, so that a path that reads values it did not write fails."""
    for t in (rt.u, rt.ws):
        t.fill_(float("nan"))


def _recorded(rt) -> list:
    """Wrap rt.spans: each call appends (rows, row_bytes, fixed, tables, room of the step, ranges)."""
    calls = []
    spans = rt.spans

    def record(rows, row_bytes, fixed=0, tables=False):
        st = rt.step
        room = rt.eager_room if st is None or st.slots is not None else rt.graph_room
        out = spans(rows, row_bytes, fixed, tables)
        calls.append((rows, row_bytes, fixed, tables, room, out))
        return out

    rt.spans = record
    return calls


def _check_ranges(calls: list) -> int:
    """Every range fits the room (one row at least) and has the most rows that fit it (as a power of two for the
    terms, whose ranges have step tables); returns the count of launch groups that ran in more than one range."""
    split = 0
    for rows, row_bytes, fixed, tables, room, out in calls:
        assert out[0][0] == 0 and out[-1][1] == rows and all(a[1] == b[0] for a, b in zip(out, out[1:]))
        if room is None or rows * row_bytes + fixed <= room:
            assert out == [(0, rows)]
            continue
        n = max(1, (room - fixed) // row_bytes)
        n = min(1 << (n.bit_length() - 1) if tables else n, rows)
        assert all(b - a == n for a, b in out[:-1]) and 0 < out[-1][1] - out[-1][0] <= n
        assert n == 1 or n * row_bytes + fixed <= room
        split += len(out) > 1
    return split


MIXES = [(("t", 1.0),), (("c", 1.0),), (("t", 0.5), ("c", 0.5)), (), (("c", 0.25),)]


@pytest.mark.parametrize("room", [3_000, 20_000])
def test_adapters_loaded_later_run_their_work_in_ranges_with_the_bits_of_a_start(room, monkeypatch):
    """An eager step of 200 rows (the terms without the split shrink: ranges of their own tables) and decode graph
    replays of 1 to 4 rows: with the adapters t and c loaded while the engine runs and a room below their work, the
    copies, added values, terms and norm copies run in ranges that fit the room, and every row has the bits of the
    same adapters without a room (loaded at the start); rows without adapters the bits of the plain step. room
    3,000 runs most groups one row at a time (split shrinks in the ranges), 20,000 the terms in ranges of 128 rows
    (non-split)."""
    from seventy.engine.graphs import DecodeGraphs
    from test_penalties import _StubCache

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    stub = _RoomStub()
    start = _runtime(stub, monkeypatch)
    later = _runtime(stub, monkeypatch)
    graphs = DecodeGraphs(stub, _StubCache(), torch.device("cuda"), 4, buckets=(1, 2, 4), lora=later)
    graphs.capture()
    later.plan_room(("c", "t"), room, 200, 4)
    assert later.eager_room == room - room // 2 and later.graph_room == room // 2
    calls = _recorded(later)
    graphs.capture_lora()
    assert _check_ranges(calls) >= 2 and all(c[4] == room // 2 for c in calls), calls
    calls.clear()
    tokens = torch.tensor([(7 * i) % 50 for i in range(200)], device="cuda")
    mixes = [MIXES[i % len(MIXES)] for i in range(200)]
    outs = []
    for rt in (start, later):
        slots, ops_ = rt.slots_for(mixes)
        rt.apply_ops(ops_)
        _poison(rt)
        with rt.run(rt.eager_step(slots)):
            outs.append(stub.forward(SimpleNamespace(token_ids=tokens), None)[0])
    plain = stub.forward(SimpleNamespace(token_ids=tokens), None)[0]
    torch.cuda.synchronize()
    assert torch.equal(outs[1], outs[0])
    for i, m in enumerate(mixes[:10]):
        assert torch.equal(outs[1][i], plain[i]) != bool(m), (i, m)
    eager = _check_ranges(calls)
    assert eager >= 3, calls
    calls.clear()
    updates = [graphs.table_updates([(s, [0], (f"r{s}", 0)) for s in range(4)])]
    for case in ([MIXES[0], MIXES[1], MIXES[2], MIXES[4]], [MIXES[2], ()], [MIXES[1]], [(), MIXES[4], MIXES[0]]):
        slots, ops_ = later.slots_for(list(case))
        later.apply_ops(ops_)
        n = len(case)
        got = graphs.run([(int(tokens[i]), i, i, 0, 1.0, 0.0, 1.0) for i in range(n)],
                         updates.pop() if updates else [], lora_slots=slots).clone()
        slots, ops_ = start.slots_for(list(case))
        start.apply_ops(ops_)
        with start.run(start.eager_step(slots)):
            want = stub.forward(SimpleNamespace(token_ids=tokens[:n]), None)[0]
        torch.cuda.synchronize()
        assert torch.equal(got, want), case


def test_routed_expert_work_of_adapters_loaded_later_runs_in_ranges(monkeypatch):
    """A Qwen MoE layer (FP16 experts) in eager steps of 5 and 90 tokens: the terms (the shrink and expand of each
    range of out rows, with the picks of its rows) and the whole copies of routed experts (per pick, ranges of token
    rows) of adapters loaded while the engine runs with a room below their work give the bits of the same adapters
    without a room; the u of a range holds its rows only (the decode step's u is LORA_U_COLS wide, so its 20 picks
    run in ranges too)."""
    from seventy import lora_runtime
    from seventy.model import moe
    from seventy.parallel import Parallel
    from test_lora_experts import _adapter, _copy_adapter
    from test_moe_offload_float import CFG, _Checkpoint

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    layer = moe.MoE(CFG, _Checkpoint(["layers.0.mlp"], 21, fused=True), "layers.0.mlp", Parallel(), torch.float16,
                    "cuda", False)
    w = CFG.moe_intermediate_size

    def weight(e, p):
        if p == "down":
            return layer._expert_weight(1, e, torch.float32)
        full = layer._expert_weight(0, e, torch.float32)
        return full[:w] if p == "gate" else full[w:]

    hidden = CFG.hidden_size
    terms, deltas = _adapter(layer, "", CFG.num_experts, 41, weight)
    copies, _ = _copy_adapter(layer, "", CFG.num_experts, deltas, weight)
    widths = []
    real = kernels.lora_moe_shrink

    def shrink(*args, row0=0, **kw):
        widths.append((args[-2].shape[0], row0))
        return real(*args, row0=row0, **kw)

    for tokens in (5, 90):
        x = (torch.randn(tokens, hidden, generator=torch.Generator().manual_seed(tokens)) * 0.05).half().cuda()
        mixes = [((("t", 1.0),), (("c", 1.0),), (("t", 0.5), ("c", 0.5)), ())[i % 4] for i in range(tokens)]
        outs = []
        for ranged in (False, True):
            rt = lora_runtime.LoraRuntime(layer, "", hidden, "cuda")
            rt.add(terms)
            rt.add(copies)
            if ranged:
                fixed = max(rt.fixed_bytes(n, 8) for n in ("c", "t"))
                assert fixed == 256 * 256 * 4
                rt.plan_room(("c", "t"), fixed + 8192, 8, 0)
                assert rt.eager_room == rt.graph_room == 8192
            slots, ops_ = rt.slots_for(mixes)
            rt.apply_ops(ops_)
            _poison(rt)
            widths.clear()
            monkeypatch.setattr(kernels, "lora_moe_shrink", shrink)
            with rt.run(rt.eager_step(slots)):
                outs.append(layer(x))
            monkeypatch.setattr(kernels, "lora_moe_shrink", real)
            torch.cuda.synchronize()
            pairs = tokens * CFG.experts_per_token
            assert widths
            if not ranged:
                assert all(r == pairs and r0 == 0 for r, r0 in widths), widths
            else:
                assert all(r < pairs for r, _ in widths) and {r0 for _, r0 in widths} > {0}, widths
        assert torch.equal(outs[1], outs[0]), tokens


def test_ranges_follow_the_room():
    """LoraRuntime.spans: the whole rows without a room or when they fit, else ranges of the most rows that fit (one
    row at least; a power of two for the terms), graph_room in graph steps and eager_room in eager steps; a room four
    times as large gives a quarter of the ranges."""
    from seventy.lora_runtime import LoraRuntime

    rt = object.__new__(LoraRuntime)
    rt.step, rt.graph_room, rt.eager_room = None, None, None
    assert rt.spans(1000, 100) == [(0, 1000)]
    rt.eager_room, rt.graph_room = 100_000, 3_000
    assert rt.spans(1000, 100) == [(0, 1000)]
    assert len(rt.spans(1000, 1000)) == math.ceil(1000 / 100)
    assert len(rt.spans(1000, 1000, tables=True)) == math.ceil(1000 / 64)
    rt.eager_room = 400_000
    assert len(rt.spans(1000, 1000)) == math.ceil(1000 / 400)
    assert len(rt.spans(1000, 1000, tables=True)) == math.ceil(1000 / 256)
    assert rt.spans(5, 10**9) == [(i, i + 1) for i in range(5)]
    assert rt.spans(1000, 1000, fixed=399_000) == [(i, i + 1) for i in range(1000)]
    rt.step = SimpleNamespace(slots=None)
    assert rt.spans(8, 1000) == [(0, 3), (3, 6), (6, 8)]


def test_rooms_leave_out_the_work_that_runs_whole():
    """LoraRuntime.plan_room: no adapter loaded later, no rooms; else the graphs half of the room (all of it to eager
    steps without graphs), each less fixed_bytes at its rows: the fused expert addend at the rows of a decode-size
    launch (moe.SMALL_TOKENS), at all rows of a graph step on a layer whose prompt launch takes it
    (lora_prompt_addend; eager steps run it in ranges), and one expert copy in FP32."""
    from seventy.lora_runtime import LoraRuntime

    rt = object.__new__(LoraRuntime)

    def site(index, proj, prompt):
        moe = SimpleNamespace(top_k=4, lora_prompt_addend=prompt)
        return SimpleNamespace(index=index, linear=SimpleNamespace(proj=proj, moe=moe, geometry=[("w1", 8, 0, 32)]))

    rt.expert_sites = {("a", "gate_up"): site(0, "gate_up", False), ("a", "down"): site(1, "down", False),
                       ("b", "gate_up"): site(2, "gate_up", True)}
    rt.adapters = {"t": SimpleNamespace(parts={0: [], 1: []}, experts={}),
                   "p": SimpleNamespace(parts={2: []}, experts={}),
                   "c": SimpleNamespace(parts={}, experts={1: {3: torch.zeros(32, 300)}})}
    assert rt.fixed_bytes("t", 1000) == 64 * 4 * 32 * 4 and rt.fixed_bytes("t", 10) == 10 * 4 * 32 * 4
    assert rt.fixed_bytes("p", 1000) == 64 * 4 * 32 * 4 and rt.fixed_bytes("p", 1000, True) == 1000 * 4 * 32 * 4
    assert rt.fixed_bytes("c", 1000) == 32 * 300 * 4
    rt.plan_room((), 10**6, 1000, 64)
    assert rt.eager_room is None and rt.graph_room is None
    rt.plan_room(("t", "c", "gone"), 10**6, 1000, 64)
    assert rt.graph_room == 500_000 - 38_400 and rt.eager_room == 500_000 - 38_400
    rt.plan_room(("t", "p"), 10**6, 1000, 0)
    assert rt.eager_room == rt.graph_room == 10**6 - 32_768
    rt.plan_room(("p",), 10**5, 1000, 128)
    assert rt.eager_room == 50_000 - 32_768 and rt.graph_room == 0
    rt.plan_room(("p",), 2 * 10**5, 1000, 128)
    assert rt.graph_room == 100_000 - 128 * 4 * 32 * 4


def test_vision_terms_of_adapters_loaded_later_run_in_row_ranges():
    """LoraRuntime.vision_terms gives the eager room with the terms of adapters loaded while the engine runs
    (vision.ROOM), and vision.lora_terms then adds them in row ranges whose temporaries fit it: each range gets the
    products of its rows (within FP32 rounding of the whole product), and no room keeps one product of all rows."""
    from seventy.lora_runtime import LoraRuntime
    from seventy.model import vision

    g = torch.Generator().manual_seed(97)
    x = (torch.randn(1000, 64, generator=g) * 0.5).half().cuda()
    a = (torch.randn(8, 64, generator=g) * 0.1).half().cuda()
    b = (torch.randn(32, 8, generator=g) * 0.1).half().cuda()
    rt = object.__new__(LoraRuntime)
    rt.adapters = {"v": SimpleNamespace(vision={"p": [(a, b, 2.0, 4)]})}
    rt.eager_room = None
    whole_terms = rt.vision_terms((("v", 0.5),))
    assert whole_terms == {"p": [(a, b, 1.0, 4)]}
    rt.eager_room = 4 * (a.numel() + b.numel()) + 100 * 4 * (64 + 8 + 96)
    ranged_terms = rt.vision_terms((("v", 0.5),))
    assert ranged_terms[vision.ROOM] == rt.eager_room
    y0 = (torch.randn(1000, 40, generator=g) * 0.1).half().cuda()
    whole = vision.lora_terms(whole_terms, "p", x, y0.clone())
    ranged = vision.lora_terms(ranged_terms, "p", x, y0.clone())
    want = y0.clone()
    for r0 in range(0, 1000, 100):
        want[r0:r0 + 100, 4:36] += (1.0 * ((x[r0:r0 + 100].float() @ a.float().T) @ b.float().T)).half()
    assert torch.equal(ranged, want)
    torch.testing.assert_close(ranged, whole, rtol=1e-3, atol=1e-3)
    assert not torch.equal(whole, y0)


@pytest.mark.parametrize("copies", [False, True])
def test_latent_moe_prompt_of_adapters_loaded_later_runs_in_token_ranges(copies, monkeypatch):
    """Mistral's latent MoE (MXFP4 experts on the NVFP4 GEMM tiles) in a prompt step of 300 tokens: with an adapter
    on the routed experts loaded while the engine runs and a room below the FP32 addend of all picks, the prompt
    launches run in token ranges (LoraRuntime.prompt_spans: each range plans its picks and takes its terms) and every
    row has the bits of the same adapter without a room (whole copies of experts: in the row-invariant mode, whose
    per-pick products a range of 64 rows takes too); rows without the adapter the bits of the plain step."""
    from seventy import lora_runtime, mxfp4
    from seventy.model import latent_moe as lm
    from seventy.parallel import Parallel
    from test_latent_moe_layer import SPEC, DictCheckpoint, random_layer
    from test_lora_experts import _adapter, _copy_adapter

    if copies:
        monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    t = random_layer(SPEC, 7)
    layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(), "cuda")

    def weight(e, p):
        return mxfp4.dequantize(mxfp4.Mxfp4Weight(t[f"layers.0.experts.{e}.{p}.weight"],
                                                  t[f"layers.0.experts.{e}.{p}.weight_scale"]))

    adapter, deltas = _adapter(layer, "", SPEC.experts, 17, weight)
    if copies:
        adapter, _ = _copy_adapter(layer, "", SPEC.experts, deltas, weight)
    g = torch.Generator().manual_seed(17)
    r, f = (torch.randn(300, SPEC.hidden, generator=g).half().cuda() for _ in range(2))
    marks = [i % 3 != 1 for i in range(300)]
    pair = SPEC.top_k * layer.gate_up.n * 4
    outs, spans = [], []
    for ranged in (False, True):
        rt = lora_runtime.LoraRuntime(layer, "", SPEC.hidden, "cuda")
        rt.add(adapter)
        if ranged:
            rt.plan_room((adapter.name,), rt.fixed_bytes(adapter.name, 300) + 2 * 64 * pair, 300, 0)
        mix = ((adapter.name, 1.0),)
        slots, ops_ = rt.slots_for([mix if m else () for m in marks])
        rt.apply_ops(ops_)
        _poison(rt)
        step = rt.eager_step(slots)
        with rt.run(step):
            spans.append(rt.prompt_spans(300, pair))
            outs.append(layer(r, f))
        torch.cuda.synchronize()
    plain = layer(r, f)
    assert spans[0] == [(0, 300)] and spans[1] == [(a, min(a + 64, 300)) for a in range(0, 300, 64)]
    assert torch.equal(outs[1], outs[0])
    mask = torch.tensor(marks, device="cuda")
    assert torch.equal(outs[1][~mask], plain[~mask]) and not torch.equal(outs[1][mask], plain[mask])
