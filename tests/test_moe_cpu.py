"""The MoE layer of the Qwen and MiniCPM5 families (seventy/model/moe.py, SwiGLU experts in GGUF blocks) with its
experts in host memory computed on the CPU (--expert-compute cpu, seventy/ops/cpu_experts.py) against the same layer
on the GPU path (the GPU reads the host experts over PCIe): decode steps with and without GPU-resident experts, with a
share of the host experts read by the GPU and with gate and up of different types, prefill steps (the same GPU
kernels on the same host copy, also through the prefill stage), decode in a CUDA graph, the use counts, and NVFP4
experts (ModelOpt checkpoints: the CPU reads the GPU's GEMM tiles)."""

import gc
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.model import moe
from seventy.ops import cpu_experts
from seventy.parallel import Parallel

from test_gguf import random_blocks

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and cpu_experts.cpu_supported()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and a CPU with the expert kernels' features")]

HIDDEN, WIDTH, SHARED, EXPERTS, TOP_K = 512, 512, 256, 16, 4
PREFIX = "layers.0.mlp"
CFG = SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, shared_expert_intermediate_size=SHARED,
                      moe_intermediate_size=WIDTH, norm_topk_prob=True, hidden_size=HIDDEN, exp=None, family="qwen",
                      num_layers=1)


class _Checkpoint:
    """A Qwen MoE layer of random weights: the router, the shared expert and its gate as BF16 tensors, the routed
    experts as GGUF tensors of the given types (experts(module), as gguf.GGUFCheckpoint)."""

    def __init__(self, kinds: dict[str, str], seed: int):
        g = torch.Generator().manual_seed(seed)
        sp = f"{PREFIX}.shared_expert"
        self.t = {f"{PREFIX}.gate.weight": (torch.randn(EXPERTS, HIDDEN, generator=g) * 0.05).bfloat16(),
                  f"{PREFIX}.shared_expert_gate.weight": (torch.randn(1, HIDDEN, generator=g) * 0.05).bfloat16(),
                  f"{sp}.gate_proj.weight": (torch.randn(SHARED, HIDDEN, generator=g) * 0.03).bfloat16(),
                  f"{sp}.up_proj.weight": (torch.randn(SHARED, HIDDEN, generator=g) * 0.03).bfloat16(),
                  f"{sp}.down_proj.weight": (torch.randn(HIDDEN, SHARED, generator=g) * 0.03).bfloat16()}
        self.blocks = {}
        for i, (name, (n, k)) in enumerate((("gate", (WIDTH, HIDDEN)), ("up", (WIDTH, HIDDEN)),
                                            ("down", (HIDDEN, WIDTH)))):
            kind = kinds[name]
            values, _ = gguf.BLOCKS[kind]
            raw = random_blocks(kind, EXPERTS * n * (k // values), seed + 7 * i)
            self.blocks[name] = gguf.Tensor(name=name, dims=(k, n, EXPERTS), type=kind, data=raw)

    def __contains__(self, name):
        return name in self.t

    def tensor(self, name):
        return self.t[name]

    def out_rows(self, module):
        return self.t[f"{module}.weight"].shape[0]

    def kind(self, module):
        return "dense"

    def is_nvfp4(self, module):
        return False

    def linear_part(self, module, rows=None, cols=None):
        w = self.t[f"{module}.weight"]
        r0, r1 = rows or (0, w.shape[0])
        c0, c1 = cols or (0, w.shape[1])
        return w[r0:r1, c0:c1]

    def experts(self, module):
        assert module == f"{PREFIX}.experts"
        return self.blocks


def _pair(kinds, offload, monkeypatch, share=0.0, seed=5):
    """(GPU-path layer, CPU-path layer) of one random layer with experts of kinds (gate, up, down)."""
    ckpt = _Checkpoint(dict(zip(("gate", "up", "down"), kinds)), seed)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", offload)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    monkeypatch.setattr(cpu_experts, "GPU_SHARE", share)
    cpu = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    assert cpu.cpu is not None and gpu.cpu is None
    return gpu, cpu


def _inputs(tokens: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(tokens, HIDDEN, generator=g) * 0.02).half().cuda()


def _close(got, want, rel=2e-3):
    err = (got.float() - want.float()).abs().max().item()
    assert err <= rel * want.float().abs().max().item(), (err, want.float().abs().max().item())


@pytest.mark.parametrize("kinds", [("Q4_K", "Q4_K", "Q6_K"), ("Q8_0", "Q8_0", "Q8_0"), ("IQ2_XXS", "IQ2_XXS", "IQ3_S"),
                                   ("Q4_K", "Q5_K", "Q6_K"), ("IQ4_XS", "IQ4_XS", "Q5_0")])
@pytest.mark.parametrize("offload,share", [(1.0, 0.0), (0.5, 0.0), (0.5, 0.5)])
def test_cpu_decode_matches_the_gpu_path(kinds, offload, share, monkeypatch):
    gpu, cpu = _pair(kinds, offload, monkeypatch, share)
    for tokens in (1, 3, 8):
        x = _inputs(tokens, tokens)
        _close(cpu(x), gpu(x))


def test_cpu_decode_with_the_norm(monkeypatch):
    gpu, cpu = _pair(("Q4_K", "Q4_K", "Q6_K"), 0.75, monkeypatch)
    x = _inputs(2, 4)
    w = torch.rand(HIDDEN, device="cuda") + 0.5
    res = _inputs(2, 9)
    got, want = cpu(x, norm=(w, 1e-6, res)), gpu(x, norm=(w, 1e-6, res))
    for a, b in zip(got, want):
        _close(a, b)


@pytest.mark.parametrize("kinds", [("Q4_K", "Q4_K", "Q6_K"), ("Q8_0", "Q8_0", "Q6_K"), ("Q5_K", "Q5_K", "Q4_K")])
def test_prefill_reads_tiles_in_host_memory(kinds, monkeypatch):
    """Prefill steps of the GPU path and of the CPU path read the 32-row tiles of experts in host memory through
    pointer tables, without a prefill stage: the same bits as with all experts on the GPU. The general GGUF kernels
    need tiles at multiples of 64 bytes (pinned.empty aligns to a page; NumPy's buffers start 16 bytes past one)."""
    from seventy import pinned

    assert pinned.empty((3 << 20,)).data_ptr() % pinned.ALIGN == 0
    ckpt = _Checkpoint(dict(zip(("gate", "up", "down"), kinds)), 5)
    x = _inputs(150, 3)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    want = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)(x)
    gpu, cpu = _pair(kinds, 0.5, monkeypatch)
    assert torch.equal(gpu(x), want) and torch.equal(cpu(x), want)


def test_cpu_prefill_is_the_gpu_path(monkeypatch):
    gpu, cpu = _pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch)
    x = _inputs(150, 3)
    assert torch.equal(cpu(x), gpu(x))
    stage = moe.link_prefill_stage([cpu])
    assert stage is not None and cpu.stage is stage
    assert torch.equal(cpu(x), gpu(x))


def test_cpu_decode_runs_in_a_cuda_graph(monkeypatch):
    _, cpu = _pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch, share=0.25)
    x = _inputs(6, 8)
    eager = cpu(x).clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cpu(x)
    torch.cuda.current_stream().wait_stream(s)
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        out = cpu(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_cpu_decode_counts_every_pick(monkeypatch):
    monkeypatch.setattr(moe, "EXPERT_COUNT", True)
    _, cpu = _pair(("Q8_0", "Q8_0", "Q8_0"), 0.5, monkeypatch)
    cpu(_inputs(5, 4))
    torch.cuda.synchronize()
    assert int(cpu.cache.uses.sum()) == 5 * TOP_K


def test_cpu_rows_are_the_gpu_rows(monkeypatch):
    """Each pick's row from the CPU is the GPU kernel's row up to the order of the FP32 sums."""
    from seventy.ops import kernels

    gpu, cpu = _pair(("Q4_K", "Q4_K", "Q6_K"), 1.0, monkeypatch)
    x = _inputs(4, 11)
    logits, _ = cpu._logits(x)
    ids, weights = cpu._route_logits(logits)
    y_cpu = cpu.cpu.run(x.cpu(), ids.cpu().int(), weights.cpu())
    (gw, gk, hidden), (uw, uk, _), (dw, dk, width) = (gpu.gguf[m] for m in ("gate", "up", "down"))
    plan = kernels.moe_plan(ids.reshape(-1).int(), 0, EXPERTS, 8)
    a = torch.empty(ids.numel(), WIDTH, dtype=torch.float16, device="cuda")
    gp = gpu.gguf_ptrs
    kernels.gguf_gemv_swiglu(x, gw, uw, gk, hidden, a, plan, row_div=TOP_K, gate_ptrs=gp.get("gate"),
                             up_ptrs=gp.get("up"))
    y = torch.empty(ids.numel(), HIDDEN, dtype=torch.float32, device="cuda")
    kernels.gguf_gemv(a, dw, dk, width, y, plan, pair_weight=weights.reshape(-1), ptrs=gp.get("down"))
    _close(y_cpu, y.cpu(), rel=1e-3)
    assert np.isfinite(y_cpu.numpy()).all()


class _Nvfp4Checkpoint(_Checkpoint):
    """The layer of _Checkpoint with NVFP4 routed experts per expert (prefix.experts.E.gate_proj, ... as ModelOpt
    checkpoints: nvfp4_part)."""

    def __init__(self, seed: int):
        super().__init__({"gate": "Q8_0", "up": "Q8_0", "down": "Q8_0"}, seed)
        from seventy import nvfp4

        g = torch.Generator().manual_seed(seed + 1)
        self.parts = {}
        for e in range(EXPERTS):
            for name, (n, k) in (("gate_proj", (WIDTH, HIDDEN)), ("up_proj", (WIDTH, HIDDEN)),
                                 ("down_proj", (HIDDEN, WIDTH))):
                self.parts[f"{PREFIX}.experts.{e}.{name}"] = nvfp4.quantize(torch.randn(n, k, generator=g) * 0.05)

    def __getattribute__(self, name):
        if name == "experts":
            raise AttributeError(name)
        return super().__getattribute__(name)

    def is_nvfp4(self, module):
        return module in self.parts

    def nvfp4_part(self, module, rows=None, cols=None):
        return self.parts[module]


def _nvfp4_pair(offload, monkeypatch, share=0.0):
    ckpt = _Nvfp4Checkpoint(8)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", offload)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    monkeypatch.setattr(cpu_experts, "GPU_SHARE", share)
    cpu = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    assert cpu.cpu is not None and gpu.cpu is None and cpu.gate_up.gemm is not None
    return gpu, cpu


@pytest.mark.parametrize("offload,share", [(1.0, 0.0), (0.5, 0.0), (0.5, 0.5)])
def test_nvfp4_cpu_decode_matches_the_gpu_path(offload, share, monkeypatch):
    gpu, cpu = _nvfp4_pair(offload, monkeypatch, share)
    for tokens in (1, 3, 8):
        x = _inputs(tokens, tokens + 40) * 50
        _close(cpu(x), gpu(x))


def test_nvfp4_cpu_prefill_and_graph(monkeypatch):
    gpu, cpu = _nvfp4_pair(0.5, monkeypatch)
    x = _inputs(150, 3) * 50
    assert torch.equal(cpu(x), gpu(x))
    stage = moe.link_prefill_stage([cpu])
    assert stage is not None and torch.equal(cpu(x), gpu(x))
    x = _inputs(6, 8) * 50
    eager = cpu(x).clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cpu(x)
    torch.cuda.current_stream().wait_stream(s)
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        out = cpu(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@pytest.mark.parametrize("rank", [0, 1])
def test_a_rank_of_several_gpus_computes_its_own_experts_on_the_cpu(rank, monkeypatch):
    """With several GPUs each rank holds the experts e0 .. e1 - 1 and gets the picks of all experts: its CPU store
    takes local ids, the picks of other ranks' experts are left out, and the rank's partial output matches its GPU
    path (rank 1: e0 = 8, the CPU's ids differ from the global ones)."""
    kinds = dict(zip(("gate", "up", "down"), ("Q4_K", "Q4_K", "Q6_K")))
    ckpt = _Checkpoint(kinds, 5)
    par = Parallel(rank=rank, size=2)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = moe.MoE(CFG, ckpt, PREFIX, par, torch.float16, "cuda", False)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    cpu = moe.MoE(CFG, ckpt, PREFIX, par, torch.float16, "cuda", False)
    assert cpu.cpu is not None and (cpu.e0, cpu.e1) == (8 * rank, 8 * rank + 8) and cpu.cpu.experts == 8
    for tokens in (1, 5):
        x = _inputs(tokens, 40 + tokens)
        ids = cpu._route_logits(cpu._logits(x)[0])[0]
        assert bool(((ids < cpu.e0) | (ids >= cpu.e1)).any()) and bool(((ids >= cpu.e0) & (ids < cpu.e1)).any())
        _close(cpu(x), gpu(x))


@pytest.mark.parametrize("offload", [1.0, 0.5])
def test_cpu_decode_rows_do_not_depend_on_the_step(offload, monkeypatch):
    """Each row of a decode step with CPU experts (one row per pick, added by moe_finish in pick order) gives the same
    bits alone and in a step of more rows: a plain step and a speculative verify step of the same tokens agree."""
    _, cpu = _pair(("Q4_K", "Q4_K", "Q6_K"), offload, monkeypatch)
    x = _inputs(8, 13)
    full = cpu(x).clone()
    for i in range(8):
        assert torch.equal(cpu(x[i : i + 1]), full[i : i + 1]), f"row {i}"
    for rows in (2, 5):
        assert torch.equal(cpu(x[-rows:]), full[-rows:]), f"{rows} rows"


@pytest.mark.parametrize("nvfp4", [False, True])
def test_cpu_decode_with_a_late_side_stream(nvfp4, monkeypatch):
    """The CPU step copies its picks on side stream 5 while the current stream goes on. With the side stream busy (a
    sleep kernel of some milliseconds before the step) the step gives the output of the GPU path: the tensors that
    the side stream reads stay allocated until the streams join, so the current stream cannot write their memory
    first (else the CPU gets wrong picks: wrong or NaN rows)."""
    gpu, cpu = _nvfp4_pair(0.5, monkeypatch) if nvfp4 else _pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch)
    side = moe.side_stream(torch.device("cuda", torch.cuda.current_device()), 5)
    for tokens in (1, 4, 8):
        x = _inputs(tokens, 60 + tokens) * (50 if nvfp4 else 1)
        want = gpu(x)
        torch.cuda.synchronize()
        with torch.cuda.stream(side):
            torch.cuda._sleep(20_000_000)
        _close(cpu(x), want)


def _move(pool, expert: int) -> tuple[int, int]:
    """Move expert (a local expert of the pool layer's CPU store without a valid slot) into a slot as decode steps
    do: classify calls of one pick of it that ask for one fill each, until it has more uses than the least used
    expert of a slot and takes that slot, then the filler's copy. (the slot, the expert that left it or -1)."""
    from seventy.ops import expert_pool

    owners = pool.owner.tolist()
    ids = torch.tensor([pool.e0 + expert], dtype=torch.int32, device=pool.device)
    cpu_ids = torch.empty(1, dtype=torch.int32, device=pool.device)
    for _ in range(64):
        pool.classify(ids, cpu_ids, max_fills=1)
        torch.cuda.synchronize()
        if int(pool.slot_of[expert]) >= 0:
            break
    pool.shared.drain()
    expert_pool.wait_fills()
    s = int(pool.slot_of[expert])
    assert s >= 0 and int(pool.valid[s]) == 1, f"expert {expert} did not reach a slot"
    return s, owners[s]


@pytest.mark.parametrize("nvfp4", [False, True])
def test_prefill_reads_the_pool_slots_and_stages_the_other_host_experts(nvfp4, monkeypatch):
    """With a GPU expert pool (4 slots of the 8 experts of the GPU share), the prefill stage has banks for the 8
    experts that are in host memory only, and a prefill step reads the experts that the slots hold from the slots:
    with garbage in the CPU store's copy of a slot's expert the step still gives the GPU path's bits. When a decode
    step's fill moves a staged expert into a slot, the expert that left that slot comes from the bank or host memory,
    the moved one from its slot (garbage in its CPU store copy), also after a new stage copy."""
    import ctypes

    from seventy import memory

    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    gpu, cpu = _nvfp4_pair(0.5, monkeypatch) if nvfp4 else _pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch)
    assert cpu.cpu_pool is not None
    x = _inputs(150, 3) * (50 if nvfp4 else 1)
    want = gpu(x)
    stage = moe.link_prefill_stage([cpu])
    assert stage is not None and cpu.gate_up.host[0].shape[0] == 8
    held = [e for e in cpu.cpu_pool.owner.tolist() if e >= 0]
    assert len(held) == 4
    store = cpu.cpu
    pool = cpu.cpu_pool
    sizes = {region: store.region(region)[1] // store.slots for region in range(cpu_experts.REGIONS)}
    saved = {(e, region): ctypes.string_at(store.expert_pointers(region)[e], size)
             for e in held for region, size in sizes.items() if size}
    for (e, region), data in saved.items():
        ctypes.memset(store.expert_pointers(region)[e], 0x55, len(data))
    assert torch.equal(cpu(x), want)
    for (e, region), data in saved.items():
        ctypes.memmove(store.expert_pointers(region)[e], data, len(data))
    moved = store.held[0]
    _, out = _move(pool, moved)
    assert out in held
    saved = {region: ctypes.string_at(store.expert_pointers(region)[moved], size)
             for region, size in sizes.items() if size}
    for region, data in saved.items():
        ctypes.memset(store.expert_pointers(region)[moved], 0x55, len(data))
    assert torch.equal(cpu(x), want)
    stage.held = [None, None]
    assert torch.equal(cpu(x), want)
    for region, data in saved.items():
        ctypes.memmove(store.expert_pointers(region)[moved], data, len(data))


def test_a_prompt_step_reads_the_slots_without_waiting_for_the_bank_copies(monkeypatch):
    """The first layer of a prompt step reads the slots of the pool layers (moe.PrefillStage._snapshot). It waits for
    the current stream (the decode steps that take slots) and the filler's fills, not for the copy stream: with a
    bank copy of about 100 ms queued there (a sleep kernel), the snapshot returns before that copy ends, also when a
    decode step published a fill since (the slots are read again). The prompt step then gives the GPU path's bits.
    Before, the snapshot waited for the whole GPU, and the GPU then waited for the host after the copy."""
    from seventy import memory

    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    gpu, cpu = _pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch)
    stage = moe.link_prefill_stage([cpu])
    x = _inputs(150, 3)
    want = gpu(x)
    assert torch.equal(cpu(x), want)
    for publish in (False, True):
        if publish:
            _move(cpu.cpu_pool, cpu.cpu.held[0])
        passes = stage.passes
        torch.cuda.synchronize()
        with torch.cuda.stream(stage.stream):
            torch.cuda._sleep(150_000_000)
            busy = torch.cuda.Event()
            busy.record(stage.stream)
        stage._snapshot()
        assert not busy.query(), "the snapshot waited for the copy stream"
        assert stage.passes == passes + publish
        torch.cuda.synchronize()
        assert torch.equal(cpu(x), want)


def test_a_prompt_step_plans_its_first_copy_again_before_its_layers(monkeypatch):
    """The copy of the first pool layer for the next prompt step starts during the step before, with its slots. When
    a decode step then moves an expert of that layer (a published fill), the next prompt step reads the slots and
    plans that copy again before its layers are queued (moe.prefill_pass, PrefillStage.begin): the patch copies run
    while the GPU computes the work before the first layer's products, and that layer's acquire neither reads the
    slots nor plans again. The step gives the GPU path's bits, the moved-out expert comes from the bank, and a step of
    at most SMALL_TOKENS rows does not begin a pass."""
    import gc

    from seventy import memory

    gc.collect()
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    pairs = [_pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch) for _ in range(4)]
    stage = moe.link_prefill_stage([cpu for _, cpu in pairs])
    x = _inputs(150, 3)
    wants = [gpu(x) for gpu, _ in pairs]
    for (_, cpu), want in zip(pairs, wants):
        assert torch.equal(cpu(x), want)
    assert stage.held[0] == 0, "the copy of the first layer starts during the step before"
    first = pairs[0][1]
    pool = first.cpu_pool
    _, out = _move(pool, first.cpu.held[0])
    assert out >= 0
    with moe.prefill_pass(moe.SMALL_TOKENS):
        assert not stage.begun
    calls = []
    snapshot, restage = stage._snapshot, stage._restage
    with moe.prefill_pass(x.shape[0]):
        assert stage.begun and stage.planned[0][:2] == (0, stage.passes)
        monkeypatch.setattr(stage, "_snapshot", lambda: calls.append("snapshot") or snapshot())
        monkeypatch.setattr(stage, "_restage", lambda i, b: calls.append("restage") or restage(i, b))
        assert torch.equal(first(x), wants[0])
    assert calls == [] and not stage.begun
    for a in range(4):
        table, bank = first.stage_ptrs[0][a // 2][a % 2], stage.banks[0][a]
        assert bank.data_ptr() <= int(table[out]) < bank.data_ptr() + bank.numel(), f"array {a}"


def test_the_copies_of_a_snapshot_write_each_layers_tables_once(monkeypatch):
    """Each pool layer has pointer tables of its own per bank. The copies of one snapshot of the slots plan the same
    for each layer, so a second prompt step without a decode step between (the next chunk of a prompt) writes no
    tables (PrefillStage._tables_current) and keeps the GPU path's bits; after a published fill the next step writes
    them again (the slots of the new snapshot)."""
    from seventy import memory

    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    pairs = [_pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch) for _ in range(4)]
    stage = moe.link_prefill_stage([cpu for _, cpu in pairs])
    x = _inputs(150, 3)
    wants = [gpu(x) for gpu, _ in pairs]
    tables = stage._tables
    written = []
    monkeypatch.setattr(stage, "_tables", lambda i, b, pos, held: written.append(i) or tables(i, b, pos, held))
    for step in range(3):
        if step == 2:
            _move(pairs[0][1].cpu_pool, pairs[0][1].cpu.held[0])
        written.clear()
        for (_, cpu), want in zip(pairs, wants):
            assert torch.equal(cpu(x), want), (step, len(written))
        if step == 0:
            assert sorted(set(written)) == [0, 1, 2, 3]
        elif step == 1:
            assert written == [], "a step of the same snapshot wrote tables again"
        else:
            assert sorted(set(written)) == [0, 1, 2, 3]


@pytest.mark.parametrize("nvfp4", [False, True])
def test_the_next_prefill_plans_the_early_copy_again_with_the_new_slots(nvfp4, monkeypatch):
    """Four pool layers share the prefill stage. The copy of the first layer for the next prompt step starts while
    the last layer computes, with the slots of this step. When a decode step then moves an expert of the first
    layer out of its slot (and a staged expert into it), the next prompt step plans that copy again with the new
    slots (moe.restage_plan): the expert that left its slot comes from the bank, not from host memory once per
    64-row slot, and the step gives the GPU path's bits."""
    from seventy import memory

    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    pairs = [_nvfp4_pair(0.5, monkeypatch) if nvfp4 else _pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch)
             for _ in range(4)]
    stage = moe.link_prefill_stage([cpu for _, cpu in pairs])
    x = _inputs(150, 3) * (50 if nvfp4 else 1)
    wants = [gpu(x) for gpu, _ in pairs]
    for (_, cpu), want in zip(pairs, wants):
        assert torch.equal(cpu(x), want)
    assert stage.held[0] == 0, "the copy of the first layer starts during the step before"
    first = pairs[0][1]
    _, out = _move(first.cpu_pool, first.cpu.held[0])
    assert out >= 0
    assert torch.equal(first(x), wants[0])
    for a in range(4):
        table, bank = first.stage_ptrs[0][a // 2][a % 2], stage.banks[0][a]
        assert bank.data_ptr() <= int(table[out]) < bank.data_ptr() + bank.numel(), f"array {a}"


def _device_held(pool) -> np.ndarray:
    """The valid slot of each expert of a pool layer (-1: none) from its GPU arrays."""
    slot, valid = pool.slot_of.cpu().numpy(), pool.valid.cpu().numpy()
    return np.where((slot >= 0) & (valid[np.clip(slot, 0, None)] == 1), slot, -1).astype(np.int32)


def _cache_layers(monkeypatch, nvfp4=False, count=4):
    """(pairs of GPU-path and pool layers, their prefill stage, prompt rows, the GPU path's output of each layer)."""
    from seventy import memory

    gc.collect()
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    pairs = [_nvfp4_pair(0.5, monkeypatch) if nvfp4 else _pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch)
             for _ in range(count)]
    stage = moe.link_prefill_stage([cpu for _, cpu in pairs])
    x = _inputs(150, 3) * (50 if nvfp4 else 1)
    return pairs, stage, x, [gpu(x) for gpu, _ in pairs]


@pytest.mark.parametrize("count", [4, 2])
def test_a_prompt_step_after_decode_fills_finds_its_first_bank_current(count, monkeypatch):
    """At the end of a prompt step the stage gives the plan of its first layer's early copy to the filler, which keeps
    it current while decode steps move that layer's experts: the expert that leaves its slot takes a free bank
    position (copied from the slot before the fill writes it), the expert that takes the slot gives its position
    free, and the pointer tables follow. The next prompt step then copies nothing and writes no tables at its start
    (PrefillStage.begin), its tables send the expert that left to the bank and the moved one to its slot, and every
    layer gives the GPU path's bits. Before, begin planned the copy again and copied the expert that left into the
    bank on the copy stream: about 0.5 ms of host time and 0.7 ms of copies at the start of a prompt step after decode
    steps (Inkling 2 Mini official, one V100, --expert-offload 0.5). The filler keeps only the plans that the next
    step reads before it copies into their bank: with 4 layers not that of bank 1 (layer 3); with 2 layers that of
    bank 1 too, and the step then copies nothing at all."""
    pairs, stage, x, wants = _cache_layers(monkeypatch, count=count)
    with moe.prefill_pass(x.shape[0]):
        for (_, cpu), want in zip(pairs, wants):
            assert torch.equal(cpu(x), want)
    assert stage.given == ([0, None] if count == 4 else [0, 1])
    first = pairs[0][1]
    moved = first.cpu.held[0]
    s, out = _move(first.cpu_pool, moved)
    calls = []
    for name in ("_runs", "_tables"):
        method = getattr(stage, name)
        monkeypatch.setattr(stage, name, lambda *a, method=method, name=name: calls.append(name) or method(*a))
    with moe.prefill_pass(x.shape[0]):
        assert calls == [], "the prompt step copied or wrote tables at its start"
        assert stage.planned[0][:2] == (0, stage.passes)
        for a in range(4):
            table, bank = first.stage_ptrs[0][a // 2][a % 2], stage.banks[0][a]
            assert bank.data_ptr() <= int(table[out]) < bank.data_ptr() + bank.numel(), f"array {a}"
            slot = stage.host_tables[0][a][1]
            if slot is not None:
                assert int(table[moved]) == slot[0] + s * slot[1], f"array {a}"
        for (_, cpu), want in zip(pairs, wants):
            assert torch.equal(cpu(x), want)
    assert count == 4 or calls == []


def test_the_snapshot_reads_the_slots_without_gpu_memory(monkeypatch):
    """After decode fills, the snapshot of a prompt step takes the valid slot of each expert from the filler's own
    record (expert_pool.held), not from the GPU arrays (no concatenation, copy and wait); it equals them."""
    pairs, stage, x, wants = _cache_layers(monkeypatch, count=2)
    for (_, cpu), want in zip(pairs, wants):
        assert torch.equal(cpu(x), want)
    for _, cpu in pairs:
        _move(cpu.cpu_pool, cpu.cpu.held[0])
    stage.raw_parts = None
    stage._snapshot()
    for i, (_, cpu) in enumerate(pairs):
        assert np.array_equal(stage._held(i), _device_held(cpu.cpu_pool)), f"layer {i}"


@pytest.mark.parametrize("nvfp4", [False, True])
def test_prompt_steps_between_decode_fills_keep_the_gpu_path_bits(nvfp4, monkeypatch):
    """Rounds of decode fills of random experts (of the first layer, whose plan the filler keeps, in every round; of
    the other three layers in every second round), each followed by a prompt step: every layer gives the GPU path's
    bits, and the slots of the step's snapshot are those of the GPU arrays."""
    pairs, stage, x, wants = _cache_layers(monkeypatch, nvfp4)
    gen = np.random.default_rng(7)
    for step in range(8):
        for _ in range(3):
            cpu = pairs[int(gen.integers(len(pairs))) if step % 2 else 0][1]
            held = _device_held(cpu.cpu_pool)
            _move(cpu.cpu_pool, int(gen.choice([e for e in cpu.cpu.held if held[e] < 0])))
        with moe.prefill_pass(x.shape[0]):
            got = [cpu(x) for _, cpu in pairs]
        for i, ((_, cpu), want) in enumerate(zip(pairs, wants)):
            assert torch.equal(got[i], want), f"step {step} layer {i}"
            assert np.array_equal(stage._held(i), _device_held(cpu.cpu_pool)), f"step {step} layer {i}"


@pytest.mark.parametrize("nvfp4", [False, True])
def test_one_host_copy_gives_the_bits_of_two_copies(nvfp4, monkeypatch):
    """GGUF and NVFP4 experts with a GPU expert cache that keeps one host copy (memory.EXPERT_CACHE_COPY "single"):
    the store holds the hosted experts outside the 4 slots and memory.CACHE_COPY_SPARES spare store slots. Rounds of
    decode steps (fills move experts between the store and the slots) and a prompt step through the prefill stage:
    each decode step gives the bits of the same layer with two copies, each prompt step the GPU path's bits; afterwards
    each expert of the pool is in exactly one place, the store or a valid slot, and the weight of each (lora_dense,
    for LoRA copies of experts; an expert that only a slot holds is read from the slot) is that of two copies."""
    from seventy import memory
    from seventy.ops import expert_pool

    gc.collect()
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    gpu, both = _nvfp4_pair(0.5, monkeypatch) if nvfp4 else _pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch)
    monkeypatch.setattr(memory, "EXPERT_CACHE_COPY", "single")
    ckpt = _Nvfp4Checkpoint(8) if nvfp4 else _Checkpoint(dict(zip(("gate", "up", "down"), ("Q4_K", "Q4_K", "Q6_K"))), 5)
    one = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    pool = one.cpu_pool
    assert pool.single and one.cpu.slots == len(pool.hosted) - 4 + memory.CACHE_COPY_SPARES
    stages = [moe.link_prefill_stage([layer]) for layer in (both, one)]
    assert all(stages)
    x = _inputs(150, 3) * (50 if nvfp4 else 1)
    want = gpu(x)
    moves = 0
    for step in range(8):
        for t in range(6):
            owners = pool.owner.tolist()
            xd = _inputs(1 + t % 3, 100 * step + t) * (50 if nvfp4 else 1)
            assert torch.equal(one(xd), both(xd)), f"decode step {step}.{t}"
            moves += sum(a != b for a, b in zip(owners, pool.owner.tolist()))
        with moe.prefill_pass(x.shape[0]):
            assert torch.equal(one(x), want), f"prompt step {step}"
            assert torch.equal(both(x), want)
    assert moves >= 4, f"only {moves} slot changes"
    table = one.cpu.slot_table()
    hosted = np.array(pool.hosted)
    for _ in range(100):
        one(_inputs(1, 7))
        torch.cuda.synchronize()
        pool.shared.drain()
        expert_pool.wait_fills()
        time.sleep(0.005)
        held = _device_held(pool)
        if np.array_equal(held[hosted] >= 0, table[hosted] < 0):
            break
    assert np.array_equal(held[hosted] >= 0, table[hosted] < 0), (held[hosted].tolist(), table[hosted].tolist())
    assert len(set(int(q) for q in table if q >= 0)) == int((table >= 0).sum())
    assert bool((table[hosted] < 0).any())
    for e in pool.hosted:
        for proj in ("gate_up", "down"):
            assert torch.equal(one.lora_dense(proj, e), both.lora_dense(proj, e)), (proj, e)


def test_one_host_copy_moves_experts_in_cuda_graphs(monkeypatch):
    """Decode steps of a GPU expert cache with one host copy replayed from CUDA graphs (as the engine's decode runs):
    classify asks for fills and publishes their second phase inside the graph, the CPU's host function reads the
    store's slot table in each replay. Graphs of steps with other inputs, replayed in turn, move experts and give the
    bits of the same layer with two copies (eager)."""
    from seventy import memory

    gc.collect()
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    _, both = _pair(("Q4_K", "Q4_K", "Q6_K"), 0.5, monkeypatch)
    monkeypatch.setattr(memory, "EXPERT_CACHE_COPY", "single")
    one = moe.MoE(CFG, _Checkpoint(dict(zip(("gate", "up", "down"), ("Q4_K", "Q4_K", "Q6_K"))), 5), PREFIX,
                  Parallel(), torch.float16, "cuda", False)
    pool = one.cpu_pool
    assert pool.single
    xs = [_inputs(1 + i % 3, 40 + i) for i in range(6)]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for x in xs:
            one(x)
    torch.cuda.current_stream().wait_stream(s)
    graphs, outs = [], []
    for x in xs:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            outs.append(one(x))
        graphs.append(graph)
    moves = 0
    for round_ in range(10):
        for i, (graph, out) in enumerate(zip(graphs, outs)):
            owners = pool.owner.tolist()
            graph.replay()
            torch.cuda.synchronize()
            moves += sum(a != b for a, b in zip(owners, pool.owner.tolist()))
            assert torch.equal(out, both(xs[i])), f"round {round_} graph {i}"
    assert moves >= 4, f"only {moves} slot changes"
