"""Adapter terms on the routed experts of a Qwen MoE layer whose CPU computes the experts (--expert-compute cpu,
seventy/lora_host.py) against the same layer on the GPU path, from one random checkpoint (GGUF blocks or NVFP4 GEMM
tiles): decode steps with all experts on the CPU, with half of them GPU-resident, and with the GPU expert pool; prompt
steps (the GPU kernels on the host copies); a CUDA graph of a LoRA step; the same for the latent MoE of Mistral 5
Nano. Rows without the adapter keep the bits of the step without adapters; rows with it give the GPU path's output
within the CPU path's own distance from it."""

import gc
import math
from pathlib import Path

import pytest
import torch

from seventy import lora, lora_runtime, memory
from seventy.lora_mix import step_entries
from seventy.model import moe
from seventy.ops import cpu_experts

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and cpu_experts.cpu_supported()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and a CPU with the expert kernels' features")]

RANK = 8
GGUF_SPREAD = 2.0
"""B spread of the adapter of the comparison test on the GGUF layers: their random blocks give outputs of about 1e3,
so B values of 0.02 move the output by less than 4e-3 of its scale; 2.0 moves it clearly (the NVFP4 layers' outputs
are smaller, 0.5 does it there)."""


def _adapter(layer, seed: int, size: float) -> lora.Adapter:
    """An adapter with a term on every part of the layer's routed experts (FP16-exact values), B values of spread
    size."""
    g = torch.Generator().manual_seed(seed)
    geometry = layer.lora_experts()
    terms = []
    for proj in ("gate_up", "down"):
        for part, k, _, n in geometry[proj]:
            a = (torch.randn(layer.cfg.num_experts, RANK, k, generator=g) / math.sqrt(k)).half().float()
            b = (torch.randn(layer.cfg.num_experts, n, RANK, generator=g) * size).half().float()
            terms.append(lora.Term(geometry["module"], "experts", part, a, b, 0.5))
    return lora.Adapter("t", Path("t"), "peft", "test", terms, f"sha{seed}")


def _runtime(layer, adapter: lora.Adapter, rows: list[bool]):
    """(runtime, the slot of each row) of a LoRA runtime of the layer with the adapter on the rows marked True."""
    from test_moe_cpu import HIDDEN

    rt = lora_runtime.LoraRuntime(layer, "", HIDDEN, "cuda")
    rt.add(adapter)
    slots, ops = rt.slots_for([((adapter.name, 1.0),) if r else () for r in rows])
    rt.apply_ops(ops)
    return rt, slots


def _with_terms(layer, adapter: lora.Adapter, rows: list[bool], x: torch.Tensor) -> torch.Tensor:
    rt, slots = _runtime(layer, adapter, rows)
    with rt.run(rt.eager_step(slots)):
        out = layer(x).clone()
    torch.cuda.synchronize()
    return out


def _layers(case: str, offload: float, monkeypatch):
    """(GPU-path layer, CPU-path layer, the input scale) of case: gguf (gate and up on one type), gguf2 (gate and up
    of two types), nvfp4 (GEMM tiles), each also with the GPU expert pool (suffix -pool: 4 slots)."""
    from test_moe_cpu import _nvfp4_pair, _pair

    if case.endswith("-pool"):
        monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
        monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    base = case.removesuffix("-pool")
    if base == "nvfp4":
        gpu, cpu = _nvfp4_pair(offload, monkeypatch)
        scale = 50.0
    else:
        gpu, cpu = _pair(("Q4_K", "Q4_K", "Q6_K") if base == "gguf" else ("Q5_K", "Q4_K", "Q6_K"), offload,
                         monkeypatch)
        scale = 1.0
    assert (cpu.cpu_pool is not None) == case.endswith("-pool")
    return gpu, cpu, scale


def _offload_cases(cases):
    """(offload, case) pairs. The pool takes slots from the GPU share of the experts, so a pool case runs only when
    a part of the experts stays on the GPU (offload 0.5)."""
    return [(o, c) for o in (1.0, 0.5) for c in cases if not (c.endswith("-pool") and o == 1.0)]


@pytest.mark.parametrize("offload,case", _offload_cases(["gguf", "gguf2", "nvfp4", "gguf-pool", "nvfp4-pool"]))
def test_cpu_experts_take_expert_terms(case, offload, monkeypatch):
    """Decode steps of 1, 5 and 24 tokens and a prompt step of 150 tokens: rows without the adapter keep the bits of
    the step without adapters; rows with it are within 2e-3 of the output scale of the GPU path with the adapter,
    whose change is 20 times that distance at least."""
    from test_moe_cpu import _inputs

    gpu, cpu, scale = _layers(case, offload, monkeypatch)
    adapter = _adapter(cpu, 7, GGUF_SPREAD if case.startswith("gguf") else 0.5)
    for tokens in (1, 5, 24, 150):
        x = _inputs(tokens, tokens + 3) * scale
        rows = [i % 3 != 1 for i in range(tokens)]
        mask = torch.tensor(rows, device=x.device)
        plain_cpu, plain_gpu = cpu(x).float(), gpu(x).float()
        got = _with_terms(cpu, adapter, rows, x).float()
        want = _with_terms(gpu, adapter, rows, x).float()
        assert torch.equal(got[~mask], plain_cpu[~mask]), f"{tokens} tokens: rows without the adapter changed"
        top = float(want.abs().max())
        err = float((got[mask] - want[mask]).abs().max())
        change = float((want[mask] - plain_gpu[mask]).abs().max())
        assert err <= 2e-3 * top, (tokens, err, top)
        assert change >= 20 * err and change > 4e-3 * top, (tokens, change, err, top)



def _copies(layer, seed: int, size: float) -> lora.Adapter:
    """An adapter with whole copies of the layer's routed experts (modules_to_save of fused experts: gate_up and down,
    [experts, outputs, inputs]): the layer's weight plus FP16-exact changes of spread size times the weight's spread,
    with experts 2 and 5 left as they are (they take no copy), and a term on every expert part."""
    g = torch.Generator().manual_seed(seed)
    module = layer.lora_experts()["module"]
    saved = []
    for proj in ("gate_up", "down"):
        weights = []
        for e in range(layer.e1 - layer.e0):
            w = layer.lora_dense(proj, e).cpu()
            if e not in (2, 5):
                w = w + torch.randn(w.shape, generator=g) * float(w.std()) * size
            weights.append(w.half())
        saved.append(lora.SavedWeight(module, "experts", torch.stack(weights), None, proj, part=proj))
    adapter = _adapter(layer, seed, 0.02)
    adapter.saved = saved
    return adapter


@pytest.mark.parametrize("offload,case", _offload_cases(["gguf", "nvfp4", "gguf-pool", "nvfp4-pool"]))
def test_cpu_experts_take_whole_copies_of_experts(case, offload, monkeypatch):
    """Whole copies of routed experts with the CPU computing experts: decode steps of 1, 5 and 24 tokens and a prompt
    step of 150 tokens; rows without the adapter keep the bits of the step without adapters; rows with it are within
    2e-3 of the output scale of the GPU path with the same copies, whose change is 20 times that distance at least."""
    from test_moe_cpu import _inputs

    gpu, cpu, scale = _layers(case, offload, monkeypatch)
    adapter = _copies(cpu, 11, 0.5)
    for tokens in (1, 5, 24, 150):
        x = _inputs(tokens, tokens + 5) * scale
        rows = [i % 3 != 1 for i in range(tokens)]
        mask = torch.tensor(rows, device=x.device)
        plain_cpu, plain_gpu = cpu(x).float(), gpu(x).float()
        got = _with_terms(cpu, adapter, rows, x).float()
        want = _with_terms(gpu, adapter, rows, x).float()
        assert torch.equal(got[~mask], plain_cpu[~mask]), f"{tokens} tokens: rows without the adapter changed"
        top = float(want.abs().max())
        err = float((got[mask] - want[mask]).abs().max())
        change = float((want[mask] - plain_gpu[mask]).abs().max())
        assert err <= 2e-3 * top, (tokens, err, top)
        assert change >= 20 * err and change > 4e-3 * top, (tokens, change, err, top)

def test_cpu_rows_with_terms_do_not_depend_on_the_other_rows(monkeypatch):
    """Each row alone in a LoRA step gives the bits that it gets in a step of 12 rows with rows of the adapter and
    rows without (CPU picks, resident GPU picks and pool picks)."""
    from test_moe_cpu import _inputs

    _, cpu, scale = _layers("gguf-pool", 0.5, monkeypatch)
    adapter = _adapter(cpu, 9, 0.02)
    x = _inputs(12, 4) * scale
    rows = [i % 4 != 2 for i in range(12)]
    full = _with_terms(cpu, adapter, rows, x)
    for i in range(12):
        assert torch.equal(_with_terms(cpu, adapter, rows[i:i + 1], x[i:i + 1].contiguous())[0], full[i]), i


@pytest.mark.parametrize("case", ["nvfp4", "gguf-pool"])
def test_a_cuda_graph_of_a_lora_step_gives_the_eager_bits(case, monkeypatch):
    """A decode step of a CPU expert layer with adapter rows captured in a CUDA graph (the step table copied to pinned
    memory and the CPU step in the graph) gives the eager step's bits, also after the rows change slots."""
    from test_moe_cpu import _inputs

    _, cpu, scale = _layers(case, 0.5, monkeypatch)
    adapter = _adapter(cpu, 11, 0.02 if case.startswith("gguf") else 0.5)
    tokens = 6
    rows = [True, False, True, True, False, True]
    rt, slots = _runtime(cpu, adapter, rows)
    x = _inputs(tokens, 21) * scale
    with rt.run(rt.eager_step(slots)):
        eager = cpu(x).clone()
    entries, row_list = step_entries(slots, tokens)
    entries_d = torch.from_numpy(entries).cuda()
    rows_d = torch.from_numpy(row_list).cuda()
    st = rt.graph_step(entries_d, rows_d, tokens, tokens)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), rt.run(st):
        cpu(x)
    torch.cuda.current_stream().wait_stream(s)
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    with rt.run(st), torch.cuda.graph(graph):
        out = cpu(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
    flipped = [not r for r in rows]
    slots2, ops = rt.slots_for([((adapter.name, 1.0),) if r else () for r in flipped])
    rt.apply_ops(ops)
    with rt.run(rt.eager_step(slots2)):
        eager2 = cpu(x).clone()
    entries2, rows2 = step_entries(slots2, tokens)
    entries_d.copy_(torch.from_numpy(entries2))
    rows_d.copy_(torch.from_numpy(rows2))
    with rt.run(st):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager2)


def _latent_adapter(layer, seed: int, size: float) -> lora.Adapter:
    """_adapter for the latent MoE of Mistral 5 Nano (w1 on the latent input, w2 back to the latent width)."""
    g = torch.Generator().manual_seed(seed)
    geometry = layer.lora_experts()
    terms = []
    for proj in ("gate_up", "down"):
        for part, k, _, n in geometry[proj]:
            a = (torch.randn(layer.spec.experts, RANK, k, generator=g) / math.sqrt(k)).half().float()
            b = (torch.randn(layer.spec.experts, n, RANK, generator=g) * size).half().float()
            terms.append(lora.Term(geometry["module"], "experts", part, a, b, 0.5))
    return lora.Adapter("t", Path("t"), "peft", "test", terms, f"sha{seed}")


def _latent_terms(layer, adapter: lora.Adapter, rows: list[bool], r: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """The latent MoE's output for the routed input r and the shared input f in a LoRA step with the adapter on the
    rows marked True."""
    rt = lora_runtime.LoraRuntime(layer, "", layer.spec.hidden, "cuda")
    rt.add(adapter)
    slots, ops = rt.slots_for([((adapter.name, 1.0),) if x else () for x in rows])
    rt.apply_ops(ops)
    with rt.run(rt.eager_step(slots)):
        out = layer(r, f).clone()
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("offload,pool", [(1.0, "off"), (0.5, "off"), (0.5, "4")])
def test_latent_cpu_experts_take_expert_terms(offload, pool, monkeypatch):
    """The latent MoE of Mistral 5 Nano (Mistral's MXFP4 checkpoint: NVFP4 GEMM tiles with one scale per 32 values)
    whose CPU computes the host experts, without the GPU expert pool and with it: decode steps of 1, 5 and 24 tokens
    and a prompt step of 150 tokens; rows without the adapter keep the bits of the step without adapters; rows with it
    are within 2e-3 of the output scale of the GPU path with the adapter, whose change is 20 times that distance at
    least."""
    from test_latent_moe_gguf import SPEC
    from test_latent_moe_gguf import _inputs as latent_inputs
    from test_latent_moe_layer import DictCheckpoint, random_layer

    from seventy.model import latent_moe as lm
    from seventy.parallel import Parallel

    monkeypatch.setattr(memory, "EXPERT_CACHE", "on" if pool != "off" else "off")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", pool)
    ckpt = DictCheckpoint(random_layer(SPEC, 31))
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=offload)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    cpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=offload)
    assert cpu.cpu is not None and gpu.cpu is None and (cpu.pool is not None) == (pool != "off")
    adapter = _latent_adapter(cpu, 7, 0.5)
    for tokens in (1, 5, 24, 150):
        r, f = (x.cuda() for x in latent_inputs(tokens, tokens + 3))
        rows = [i % 3 != 1 for i in range(tokens)]
        mask = torch.tensor(rows, device=r.device)
        plain_cpu, plain_gpu = cpu(r, f).float(), gpu(r, f).float()
        got = _latent_terms(cpu, adapter, rows, r, f).float()
        want = _latent_terms(gpu, adapter, rows, r, f).float()
        assert torch.equal(got[~mask], plain_cpu[~mask]), f"{tokens} tokens: rows without the adapter changed"
        top = float(want.abs().max())
        err = float((got[mask] - want[mask]).abs().max())
        change = float((want[mask] - plain_gpu[mask]).abs().max())
        assert err <= 2e-3 * top, (tokens, err, top)
        assert change >= 20 * err and change > 4e-3 * top, (tokens, change, err, top)
