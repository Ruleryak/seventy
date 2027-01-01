"""The activation reserve counts the memory that the steps map, not only the memory that they allocate
(Engine._measure_reserve, distributed.PoolProfile, memory.fragmentation_estimate). PyTorch's allocator maps more
memory than the steps allocate when blocks that steps freed are in pieces too small for later allocations: a
reserve of the allocated peak lets the allocator run out of memory to map, give its cached blocks back with a device
synchronization and retry the allocation. CPU tests with the allocator's statistics replaced, and a GPU test of the
real allocator (model-free, seconds)."""

from types import SimpleNamespace

import pytest
import torch

from seventy import memory
from seventy.engine import distributed
from seventy.ops import kernels_available

GIB = 2**30
MIB = 2**20


class FakeAllocator:
    """PyTorch's allocator statistics on one GPU: allocated and mapped (reserved) bytes with their peaks since the
    last reset, and the retries. A step allocates `peak` bytes, of which the allocator maps `peak + pieces` (the cached
    blocks of an earlier step take the step's allocations first), and frees them again (the mapped blocks stay)."""

    def __init__(self, monkeypatch, allocated: int, mapped: int):
        self.allocated, self.mapped, self.retries = allocated, mapped, 0
        self.max_allocated, self.max_mapped = allocated, mapped
        self.free_mapped = 0
        cuda = torch.cuda
        for name, fn in (("synchronize", lambda d=None: None), ("empty_cache", self.empty_cache),
                         ("memory_allocated", lambda d=None: self.allocated),
                         ("memory_reserved", lambda d=None: self.mapped),
                         ("max_memory_allocated", lambda d=None: self.max_allocated),
                         ("max_memory_reserved", lambda d=None: self.max_mapped),
                         ("reset_peak_memory_stats", self.reset),
                         ("memory_stats", lambda d=None: {"num_alloc_retries": self.retries}),
                         ("mem_get_info", lambda d=None: (20 * GIB, 32 * GIB))):
            monkeypatch.setattr(cuda, name, fn)

    def empty_cache(self) -> None:
        self.mapped -= self.free_mapped
        self.free_mapped = 0

    def reset(self, device=None) -> None:
        self.max_allocated, self.max_mapped = self.allocated, self.mapped

    def step(self, peak: int, pieces: int) -> None:
        grow = max(0, peak + pieces - self.free_mapped)
        self.mapped += grow
        self.free_mapped += grow
        self.max_allocated = max(self.max_allocated, self.allocated + peak)
        self.max_mapped = max(self.max_mapped, self.mapped)


def _profile_engine(monkeypatch, steps: list[tuple[int, int]]):
    """An engine whose profile run (two prompt steps: one token repeated, spread tokens) makes the steps of steps
    ((allocated peak, mapped beyond it) each) on a FakeAllocator, without a model."""
    from seventy.engine import engine as eng

    gpu = FakeAllocator(monkeypatch, allocated=20 * GIB, mapped=20 * GIB + 300 * MIB)
    gpu.free_mapped = 300 * MIB
    e = object.__new__(eng.Engine)
    e.config = SimpleNamespace(prefill_budget=8192, max_model_len=32768, max_num_seqs=8, block_size=16,
                               cuda_graphs=True, expert_offload=0.0, model="/path/to/model")
    e.device, e._peers, e.workers, e.model, e.drafter = torch.device("cuda", 0), [], [], None, None
    e.model_config = SimpleNamespace(text=SimpleNamespace(vocab_size=1000))
    pending, done = [], iter(steps)
    e._build = lambda *args, **kwargs: 64 * MIB
    e._teardown = lambda: None
    e._graph_rows = lambda: 0
    e.add_request = lambda tokens, params: pending.append(params)
    e.has_work = lambda: bool(pending)

    def step() -> None:
        FakeAllocator.step(gpu, *next(done))
        pending.clear()

    e.step = step
    return e, gpu


def test_the_reserve_reports_what_the_profile_maps_beyond_its_allocations(monkeypatch, capsys):
    """The profile's prompt steps allocate 2 GiB at their peak and map 0.8 GiB more (the second step takes the first
    one's cached blocks): the start's facts give that measure (fragmentation_measured, with the memory mapped), and
    the reserve keeps the prompt step, the CUDA graphs, the allocator margin of 2.1.1 (memory.fragmentation_term:
    512 MiB here) and memory.SERVE_KEEP, not the measure (KV capacity before allocator retries). The cached blocks
    that the allocator held before the profile (300 MiB) go back first and do not count."""
    e, gpu = _profile_engine(monkeypatch, [(2 * GIB, 800 * MIB), (2 * GIB, 800 * MIB)])
    reserve, measured = e._measure_reserve()
    tables = memory.table_bytes(8, 32768, 16)
    assert measured["activations_prompt"] == 2 * GIB + tables
    assert measured["fragmentation_measured"] == 800 * MIB and measured["profile_mapped"] == 2 * GIB + 800 * MIB
    assert measured["fragmentation"] == memory.FRAGMENTATION_FLOOR
    assert measured["profile_alloc_retries"] == 0 and measured["lora_later"] == 0
    assert reserve == 2 * GIB + tables + 64 * MIB + memory.FRAGMENTATION_FLOOR + memory.SERVE_KEEP
    assert "mapped beyond the allocations 0.50 GiB (measured 0.78)" in capsys.readouterr().out


def test_steps_that_map_what_they_allocate_keep_the_least_allocator_term(monkeypatch):
    """A profile whose steps map exactly what they allocate still keeps memory.FRAGMENTATION_FLOOR (or a tenth of the
    activations) for the allocator: serving maps in patterns that the profile does not have (a long mixed load of
    Qwen4-35B-A3B NVFP4 on 4 GPUs, whose profile mapped nothing beyond its allocations, retried 4 allocations with
    the measure alone). The facts give the term and the measure."""
    e, gpu = _profile_engine(monkeypatch, [(GIB, 0), (GIB, 0)])
    reserve, measured = e._measure_reserve()
    assert measured["fragmentation_measured"] == 0 and measured["fragmentation"] == memory.FRAGMENTATION_FLOOR
    assert reserve == GIB + memory.table_bytes(8, 32768, 16) + 64 * MIB + memory.FRAGMENTATION_FLOOR + \
        memory.SERVE_KEEP
    assert memory.fragmentation_term(10 * GIB) == GIB and memory.fragmentation_term(GIB) == memory.FRAGMENTATION_FLOOR


def test_a_retry_in_the_profile_run_is_reported(monkeypatch, capsys):
    """An allocation that the allocator retried during the profile run (the GPU had no free memory to map) shows in
    the start's facts and in one line: the mapped memory that the profile measured is then too small."""
    e, gpu = _profile_engine(monkeypatch, [(GIB, 0), (GIB, 0)])
    step = e.step
    e.step = lambda: (setattr(gpu, "retries", gpu.retries + 1), step())
    reserve, measured = e._measure_reserve()
    assert measured["profile_alloc_retries"] == 2
    assert "the allocator retried 2 allocation(s) in the profile run" in capsys.readouterr().out


def test_the_profile_takes_the_most_that_a_rank_maps_beyond_its_allocations(monkeypatch):
    """With tensor parallel, each rank measures its own profile (the worker's profile_start and profile messages) and
    the engine takes the most memory that one rank mapped beyond its own allocated peak."""
    import multiprocessing
    import pickle

    from seventy.engine import engine as eng

    e, gpu = _profile_engine(monkeypatch, [(GIB, 0), (GIB, 0)])
    mine, theirs = multiprocessing.Pipe()
    replies = {"profile": (3 * GIB, 2 * GIB + GIB // 4, 1)}
    monkeypatch.setattr(eng, "_expect", lambda conn, kind, proc=None, timeout=900.0: replies.get(kind, 0))
    e._peers, e.workers = [mine], [None]
    reserve, measured = e._measure_reserve()
    sent = []
    while theirs.poll():
        sent.append(pickle.loads(theirs.recv_bytes())[0])
    assert sent[0] == "profile_start" and "profile" in sent
    assert measured["fragmentation_measured"] == 3 * GIB - (2 * GIB + GIB // 4)
    assert measured["profile_alloc_retries"] == 1


def test_lora_engines_keep_room_for_the_adapters_that_load_later(monkeypatch):
    """An engine with a LoRA runtime keeps memory.lora_later_bytes of the step's rows for the work of adapters that
    load while it runs (Engine.load_lora refuses more): the 2.1 margin was that room before, and the steps' own
    fragmentation used it too."""
    e, gpu = _profile_engine(monkeypatch, [(GIB, 0), (GIB, 0)])
    e.lora = SimpleNamespace(profile_stack=lambda: ())
    reserve, measured = e._measure_reserve()
    assert measured["lora_later"] == memory.lora_later_bytes(8192) == 8192 * 2048 * 4
    assert reserve == GIB + memory.table_bytes(8, 32768, 16) + 64 * MIB + memory.FRAGMENTATION_FLOOR + \
        memory.lora_later_bytes(8192) + memory.SERVE_KEEP


@pytest.mark.fragmentation_table
def test_the_planner_takes_the_measured_fragmentation_of_the_nearest_starts(monkeypatch):
    """memory.fragmentation_estimate gives the least and the most of the measured starts of the family, GPU count and
    drafter (start_fragmentation.json), else the nearest starts by start_overhead's rules, else those of the other
    drafters; activation_estimate adds the most (least=True: the least) in place of the 2.1 margin."""
    table = {("inkling2", 1, "none"): {"least": 200 * MIB, "most": 500 * MIB, "starts": 3},
             ("inkling2", 4, "none"): {"least": 100 * MIB, "most": 150 * MIB, "starts": 1},
             ("qwen", 1, "DFlash2"): {"least": 300 * MIB, "most": 700 * MIB, "starts": 2}}
    monkeypatch.setattr(memory, "_start_fragmentation", lambda: table)
    got = memory.fragmentation_estimate("inkling2", 1, None)
    assert (got.least, got.most) == (200 * MIB, 500 * MIB) and "3 measured starts" in got.basis
    got = memory.fragmentation_estimate("inkling2", 2, None)
    assert (got.least, got.most) == (100 * MIB, 500 * MIB) and "other GPU counts" in got.basis
    got = memory.fragmentation_estimate("qwen", 1, "MTP")
    assert (got.least, got.most) == (200 * MIB, 700 * MIB)
    got = memory.fragmentation_estimate("qwen", 1, "DFlash2")
    assert (got.least, got.most) == (300 * MIB, 700 * MIB)
    assert memory.start_minimum() == min(e["least"] for e in memory._start_overheads().values()) + \
        memory.FRAGMENTATION_FLOOR + memory.SERVE_KEEP


@pytest.mark.fragmentation_table
def test_every_entry_of_the_fragmentation_table_is_its_measured_starts():
    """Each entry of start_fragmentation.json is the least and the most of its starts' values, names its builds,
    and its drafter is one of the engine's drafter methods."""
    entries = memory._start_fragmentation()
    assert entries
    for (family, gpus, drafter), e in entries.items():
        assert e["least"] == min(e["values"]) and e["most"] == max(e["values"]) and e["starts"] == len(e["values"])
        assert drafter in ("none", "MTP", "DFlash2", "DSpark") and gpus >= 1 and e["builds"]


@pytest.mark.gpu
@pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()), reason="needs a CUDA GPU")
def test_the_measured_mapped_memory_holds_the_steps_without_a_retry():
    """On a real GPU with the engine's allocator settings (expandable segments; a child process, because they are
    set before CUDA starts): a step that keeps a buffer between blocks that it frees maps more than its allocated
    peak. PoolProfile measures both; under a pool limit of the allocated peak the same step retries an allocation,
    under a limit of the mapped growth that PoolProfile measured it does not."""
    import subprocess
    import sys

    script = r'''
import torch
from seventy.engine import distributed

dev = torch.device("cuda", 0)
total = torch.cuda.get_device_properties(dev).total_memory
MIB = 1 << 20


def step():
    a = torch.empty(300 * MIB, dtype=torch.uint8, device=dev)
    kept = torch.empty(40 * MIB, dtype=torch.uint8, device=dev)
    b = torch.empty(200 * MIB, dtype=torch.uint8, device=dev)
    del a
    c = torch.empty(400 * MIB, dtype=torch.uint8, device=dev)
    del b, c
    return kept


def run(limit_growth):
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    base = torch.cuda.memory_reserved(dev)
    torch.cuda.set_per_process_memory_fraction(min(1.0, (base + limit_growth) / total), dev)
    before = distributed.alloc_retries(dev)
    kept = step()
    torch.cuda.synchronize(dev)
    del kept
    torch.cuda.set_per_process_memory_fraction(1.0, dev)
    return distributed.alloc_retries(dev) - before


profile = distributed.PoolProfile(dev)
profile.start()
kept = step()
del kept
mapped, allocated, retries = profile.result()
print("RESULT", mapped, allocated, retries, run(allocated + 20 * MIB), run(mapped))
'''
    env = {**__import__("os").environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    out = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, out.stdout + out.stderr
    mapped, allocated, retries, tight, held = map(int, line[0].split()[1:])
    assert retries == 0 and allocated == (40 + 200 + 400) * MIB
    assert mapped > allocated + 20 * MIB, (mapped, allocated)
    assert tight > 0 and held == 0, (tight, held)
