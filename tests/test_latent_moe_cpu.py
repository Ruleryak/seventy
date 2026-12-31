"""The latent MoE layer of Mistral 5 Nano with its experts in host memory computed on the CPU (--expert-compute cpu,
seventy/ops/cpu_experts.py) against the same layer on the GPU path (the GPU reads the host experts over PCIe): decode
steps with and without GPU-resident experts and with a share of the host experts read by the GPU, decode rows that
do not depend on the step, prefill steps (the same GPU kernels on the same host copy), MXFP4 layers on the GGUF
kernels, the GPU's tiled and planar forms, and decode in a CUDA graph."""

import gc

import pytest
import torch

from seventy.model import latent_moe as lm
from seventy.ops import cpu_experts
from seventy.parallel import Parallel

from test_latent_moe_gguf import SPEC, _close, _inputs, _layer, _reference

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and cpu_experts.cpu_supported()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and an AVX-512 CPU")]


def _pair(kinds, offload, monkeypatch, share=0.0, seed=21):
    """(reference tensors, checkpoint, GPU-path layer, CPU-path layer) of one random layer."""
    t, ckpt = _layer({"w1": kinds[0], "w2": kinds[1]}, seed)
    monkeypatch.setattr(lm, "MXFP4_GGUF", True)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=offload)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    monkeypatch.setattr(cpu_experts, "GPU_SHARE", share)
    cpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=offload)
    assert cpu.cpu is not None and gpu.cpu is None
    return t, ckpt, gpu, cpu


@pytest.mark.parametrize("kinds", [("IQ2_XXS", "IQ1_S"), ("MXFP4", "IQ3_S"), ("MXFP4", "MXFP4"), ("IQ3_XXS", "Q3_K")])
@pytest.mark.parametrize("offload,share", [(1.0, 0.0), (0.5, 0.0), (1.0, 0.25), (0.5, 0.5)])
def test_cpu_decode_matches_the_gpu_path(kinds, offload, share, monkeypatch):
    t, ckpt, gpu, cpu = _pair(kinds, offload, monkeypatch, share)
    for tokens in (1, 4, 9):
        r, f = (x.cuda() for x in _inputs(tokens, tokens))
        want, got = gpu(r, f), cpu(r, f)
        _close(got, _reference(t, ckpt, r.cpu(), f.cpu()))
        _close(got, want.float().cpu(), rel=2e-3)


@pytest.mark.parametrize("offload", [1.0, 0.5])
def test_cpu_decode_rows_do_not_depend_on_the_step(offload, monkeypatch):
    """Each row of a decode step with CPU experts gives the same bits alone and in a step of more rows (a plain step
    against a speculative verify step of the same tokens): the engine's choice of step does not change the tokens."""
    _, _, _, cpu = _pair(("IQ2_XXS", "IQ1_S"), offload, monkeypatch)
    r, f = (x.cuda() for x in _inputs(8, 8))
    full = cpu(r, f).clone()
    for i in range(8):
        assert torch.equal(cpu(r[i : i + 1], f[i : i + 1]), full[i : i + 1]), f"row {i}"
    for rows in (2, 4):
        assert torch.equal(cpu(r[-rows:], f[-rows:]), full[-rows:]), f"{rows} rows"


def test_cpu_prefill_is_the_gpu_path(monkeypatch):
    _, _, gpu, cpu = _pair(("IQ2_XS", "IQ2_S"), 0.5, monkeypatch)
    r, f = (x.cuda() for x in _inputs(150, 3))
    assert torch.equal(cpu(r, f), gpu(r, f))


def test_cpu_decode_runs_in_a_cuda_graph(monkeypatch):
    _, _, _, cpu = _pair(("IQ2_XXS", "IQ2_XS"), 0.5, monkeypatch, share=0.25)
    r, f = (x.cuda() for x in _inputs(6, 8))
    eager = cpu(r, f).clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cpu(r, f)
    torch.cuda.current_stream().wait_stream(s)
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = cpu(r, f)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_cpu_decode_counts_every_pick(monkeypatch):
    from seventy.model import moe

    monkeypatch.setattr(moe, "EXPERT_COUNT", True)
    _, _, _, cpu = _pair(("IQ2_XXS", "IQ1_S"), 0.5, monkeypatch)
    r, f = (x.cuda() for x in _inputs(5, 4))
    cpu(r, f)
    torch.cuda.synchronize()
    assert int(cpu.cache.uses.sum()) == 5 * SPEC.top_k


@pytest.mark.parametrize("kinds", [("Q4_K", "Q6_K"), ("Q5_K", "Q8_0"), ("Q6_K", "IQ4_NL")])
def test_tiled_and_planar_types_run_on_the_cpu(kinds, monkeypatch):
    t, ckpt, gpu, cpu = _pair(kinds, 0.5, monkeypatch)
    assert cpu.cpu is not None and gpu.gguf["w1"][1].endswith(("T", "P"))
    for tokens in (1, 6):
        r, f = (x.cuda() for x in _inputs(tokens, tokens + 30))
        got = cpu(r, f)
        _close(got, _reference(t, ckpt, r.cpu(), f.cpu()))
        _close(got, gpu(r, f).float().cpu(), rel=2e-3)


@pytest.mark.parametrize("pool", ["all", "off"])
@pytest.mark.parametrize("rank", [0, 1])
def test_a_rank_of_several_gpus_sums_its_own_experts(pool, rank, monkeypatch):
    """With several GPUs (rank 1 of 2: experts e0 .. e1 - 1 with e0 > 0) the CPU path's partial latent sums of a
    decode step (routed_sums, before the all-reduce) match the GPU path's, with the GPU expert pool and without it."""
    from seventy import memory

    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", pool)
    t, ckpt = _layer({"w1": "IQ2_XXS", "w2": "IQ1_S"}, 23)
    par = Parallel(rank=rank, size=2)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = lm.LatentMoE(SPEC, ckpt, "layers.0", par, "cuda", offload=0.5)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    cpu = lm.LatentMoE(SPEC, ckpt, "layers.0", par, "cuda", offload=0.5)
    assert cpu.cpu is not None and (cpu.pool is not None) == (pool == "all") and cpu.e0 == rank * (cpu.e1 - cpu.e0)
    for tokens in (1, 6):
        r, _ = (x.cuda() for x in _inputs(tokens, tokens + 50))
        want = gpu.routed_sums(r).clone()
        got = cpu.routed_sums(r)
        assert float(want.abs().max()) > 0
        _close(got, want.float().cpu(), rel=2e-3)


def test_mistral_checkpoint_keeps_one_host_copy(monkeypatch):
    """Mistral's MXFP4 checkpoint of Nano (repacked to NVFP4 GEMM tiles with one scale per 32 values): with the CPU
    experts the stacks' host arrays are views of the CPU store (one host copy, which the prefill steps read; with the
    GPU expert pool, the default for this checkpoint, the store holds the pool's experts after them: store), the
    decode steps match the GPU path and the prefill steps give its bits."""
    from test_latent_moe_layer import DictCheckpoint, random_layer

    ckpt = DictCheckpoint(random_layer(SPEC, 31))
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    cpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    assert cpu.cpu is not None and cpu.gguf is None and cpu.gate_up.scale_group == 32
    for stack, region in ((cpu.gate_up, 0), (cpu.down, 1)):
        address, size = cpu.cpu.region(region)
        store = getattr(stack, "store", stack.host)
        assert stack.host[0].data_ptr() == store[0].data_ptr() == address and store[0].numel() == size
    for tokens in (1, 5):
        r, f = (x.cuda() for x in _inputs(tokens, tokens + 70))
        _close(cpu(r, f), gpu(r, f).float().cpu(), rel=2e-3)
    r, f = (x.cuda() for x in _inputs(150, 3))
    assert torch.equal(cpu(r, f), gpu(r, f))


def test_cache_mode_rows_do_not_depend_on_the_step(monkeypatch):
    """With the GPU expert cache (a GPU share of the experts at 0.5), each decode row gives the same bits alone and in
    a step of more rows, whichever picks the cache or the CPU computes."""
    _, _, _, cpu = _pair(("IQ2_XXS", "IQ1_S"), 0.5, monkeypatch)
    assert cpu.pool is not None
    r, f = (x.cuda() for x in _inputs(8, 17))
    full = cpu(r, f).clone()
    for i in range(8):
        assert torch.equal(cpu(r[i : i + 1], f[i : i + 1]), full[i : i + 1]), f"row {i}"
    for rows in (3, 5):
        assert torch.equal(cpu(r[-rows:], f[-rows:]), full[-rows:]), f"{rows} rows"


def test_mistral_checkpoint_prefill_reads_the_pool_slots(monkeypatch):
    """Mistral's MXFP4 checkpoint of Nano with a GPU expert pool (4 slots of the 8 experts of the GPU share). Nano has
    no prefill stage: a prompt step reads the experts in host memory over PCIe, and the experts in a valid slot from
    the slot. With garbage in the CPU store's copy of every slot's expert the step still gives the GPU path's bits."""
    import ctypes

    from seventy import memory
    from test_latent_moe_layer import DictCheckpoint, random_layer

    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    ckpt = DictCheckpoint(random_layer(SPEC, 31))
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    cpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    assert cpu.pool is not None and cpu.gguf is None and cpu.stage is None
    r, f = (x.cuda() for x in _inputs(150, 3))
    want = gpu(r, f)
    store, pool = cpu.cpu, cpu.pool
    held = [e for e in pool.owner.tolist() if e >= 0]
    assert len(held) == 4
    sizes = {region: store.region(region)[1] // store.slots for region in range(cpu_experts.REGIONS)}
    saved = {(e, region): ctypes.string_at(store.expert_pointers(region)[e], size)
             for e in held for region, size in sizes.items() if size}
    for (e, region), data in saved.items():
        ctypes.memset(store.expert_pointers(region)[e], 0x55, len(data))
    got = cpu(r, f)
    for (e, region), data in saved.items():
        ctypes.memmove(store.expert_pointers(region)[e], data, len(data))
    assert torch.equal(got, want)


@pytest.mark.parametrize("form", ["mistral", "gguf"])
def test_one_host_copy_gives_the_bits_of_two_copies(form, monkeypatch):
    """The latent MoE of Nano (Mistral's checkpoint, NVFP4 tiles; a GGUF build) with a GPU expert cache that keeps one
    host copy (memory.EXPERT_CACHE_COPY "single"), without a prefill stage: rounds of decode steps (fills move experts
    between the store and the slots) give the bits of the same layer with two copies, and prompt steps
    (moe.prefill_pass: one wait for the filler per step, moe.stageless_sync) the GPU path's bits from the store's
    slot table and the valid slots."""
    from seventy import memory
    from seventy.model import moe
    from test_latent_moe_layer import DictCheckpoint, random_layer

    gc.collect()
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "4")
    monkeypatch.setattr(lm, "MXFP4_GGUF", True)
    ckpt = DictCheckpoint(random_layer(SPEC, 31)) if form == "mistral" else _layer({"w1": "IQ2_XXS", "w2": "IQ1_S"},
                                                                                   21)[1]
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    gpu = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "cpu")
    both = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    monkeypatch.setattr(memory, "EXPERT_CACHE_COPY", "single")
    one = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    pool = one.pool
    assert pool is not None and pool.single and one.stage is None and not both.pool.single
    r, f = (x.cuda() for x in _inputs(150, 3))
    want = gpu(r, f)
    moves = 0
    for step in range(8):
        for t in range(8):
            owners = pool.owner.tolist()
            rd, fd = (x.cuda() for x in _inputs(1 + t % 3, 100 * step + t))
            assert torch.equal(one(rd, fd), both(rd, fd)), f"decode step {step}.{t}"
            moves += sum(a != b for a, b in zip(owners, pool.owner.tolist()))
        with moe.prefill_pass(r.shape[0]):
            assert torch.equal(one(r, f), want), f"prompt step {step}"
    assert moves >= 4, f"only {moves} slot changes"
