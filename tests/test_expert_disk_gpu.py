"""Expert disk tier on the GPU (moe.MoE with GGUF experts, --expert-disk): a layer whose offloaded experts stay in
their GGUF file gives the bits of the same layer with all offloaded experts in pinned host memory, step after step
(the expert cache's slots change the same way), in decode steps (eager and replayed from a CUDA graph) and in prompt
steps with and without the prefill stage, while it reads experts from the file."""

import pytest
import torch

from seventy import gguf
from seventy.model import moe
from seventy.ops import cpu_experts
from seventy.parallel import Parallel

from test_gguf import write_gguf
from test_moe_host_tiles import CFG, EXPERTS, HIDDEN, PREFIX, TOP_K, WIDTH, _Checkpoint

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")]

KINDS = [("Q4_K", "Q4_K", "Q6_K"), ("Q5_K", "Q5_K", "Q4_K"), ("Q8_0", "Q8_0", "Q6_K"), ("IQ4_NL", "IQ4_NL", "Q8_0"),
         ("IQ3_S", "IQ3_S", "IQ2_XS")]


class _FileCheckpoint(_Checkpoint):
    """_Checkpoint with its routed experts in a GGUF file, read back memory-mapped (as gguf.GGUFCheckpoint)."""

    def __init__(self, kinds: dict[str, str], seed: int, folder):
        super().__init__(kinds, seed)
        path = folder / "experts.gguf"
        write_gguf(path, {"general.architecture": "test"},
                   [(f"blk.0.ffn_{n}_exps.weight", t.dims, t.type, t.data.tobytes()) for n, t in self.blocks.items()])
        self.file = gguf.GGUFFile(path)
        self.blocks = {n: self.file.tensors[f"blk.0.ffn_{n}_exps.weight"] for n in self.blocks}


def _layers(kinds, tmp_path, monkeypatch, disk: float, stage: bool, compute: str = "gpu"):
    """(host layer, disk layer) of the same weights with half of the experts offloaded; compute "cpu": the CPU
    computes the host experts in decode steps (--expert-compute cpu)."""
    ckpt = _FileCheckpoint(dict(zip(("gate", "up", "down"), kinds)), 11, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", compute)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(moe, "EXPERT_POOL", 3)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    host = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    on_disk = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    assert on_disk.disk_layer is not None and on_disk.disk_pending is not None
    if stage:
        assert moe.link_prefill_stage([host]) is not None and moe.link_prefill_stage([on_disk]) is not None
    else:
        moe.finish_disk_tiers([on_disk])
    assert on_disk.disk_pending is None and (on_disk.cache is not None or compute == "cpu")
    return host, on_disk


def _x(t: int, seed: int) -> torch.Tensor:
    return (torch.randn(t, HIDDEN, generator=torch.Generator().manual_seed(seed)) * 0.02).half().cuda()


@pytest.mark.parametrize("kinds", KINDS)
@pytest.mark.parametrize("disk", [0.5, 1.0])
@pytest.mark.parametrize("stage", [False, True])
def test_disk_layer_steps_give_the_host_layer_bits(kinds, disk, stage, tmp_path, monkeypatch):
    host, on_disk = _layers(kinds, tmp_path, monkeypatch, disk, stage)
    tier = on_disk.disk_tier
    for step, t in enumerate([1, 3, 8, 150, 2, 5, 64, 1, 7, 300, 4]):
        x = _x(t, 100 + step)
        want, got = host(x), on_disk(x)
        assert torch.isfinite(got).all() and torch.equal(got, want), (step, t)
        assert on_disk.cache.residents() == host.cache.residents(), step
    tier.check()
    torch.cuda.synchronize()
    assert tier.jobs() == 0
    stats = tier.stats()
    assert stats["misses"] > 0 and stats["bytes"] > 0
    if disk == 1.0:
        assert all(s < 0 for s in tier.cached(on_disk.disk_layer))


@pytest.mark.parametrize("kinds", KINDS[:2])
def test_a_captured_decode_step_reads_the_disk_tier(kinds, tmp_path, monkeypatch):
    """The stage of a decode step (copy of the ids, host function, plan) replays from a CUDA graph with new inputs."""
    host, on_disk = _layers(kinds, tmp_path, monkeypatch, 0.75, False)
    static = _x(4, 1)
    on_disk(static)
    host(static)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        on_disk(static)
        host(static)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert on_disk.disk_tier.jobs() == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = on_disk(static)
    kept = on_disk.disk_tier.jobs()
    assert kept >= 1
    before = on_disk.disk_tier.stats()["steps"]
    for seed in range(20, 30):
        static.copy_(_x(4, seed))
        graph.replay()
        want = host(static)
        torch.cuda.synchronize()
        assert torch.equal(out, want), seed
        for t in (1 + seed % 3, 150 + seed):
            on_disk(_x(t, seed))
    torch.cuda.synchronize()
    assert on_disk.disk_tier.stats()["steps"] == before + 30
    assert on_disk.disk_tier.jobs() == kept
    on_disk.disk_tier.check()


@pytest.mark.parametrize("t", [1, 2, 5, 8, 64])
def test_the_split_router_and_plan_give_the_bits_of_one_launch(t):
    """A disk layer routes, stages, then plans (moe.MoE._stage_disk): the router and the plan apart give the ids,
    weights and plan of the one launch of both (kernels.moe_route_plan; MiniCPM5's moe_route_sigmoid_plan)."""
    from seventy.ops import kernels
    from seventy.ops.latent_moe import moe_route_sigmoid, moe_route_sigmoid_plan

    g = torch.Generator().manual_seed(t)
    experts, k = 160, 8
    logits = (torch.randn(t, experts, generator=g) * 2).cuda()
    bias = (torch.randn(experts, generator=g) * 0.1).cuda()

    def same_plan(a, b):
        num = int(a[4].item())
        assert num == int(b[4].item())
        for i in (1, 2, 3):
            assert torch.equal(a[i][:num], b[i][:num]), i
        local = int(a[3][:num].sum().item())
        assert torch.equal(a[0][:local], b[0][:local])

    for e0, e1 in ((0, experts), (40, 120)):
        ids, weights, plan = kernels.moe_route_plan(logits, k, True, experts, e0, e1, 8)
        ids2, weights2 = kernels.moe_route(logits, k, True, experts=experts)
        ids2 = ids2.reshape(-1)
        assert torch.equal(ids, ids2) and torch.equal(weights, weights2)
        same_plan(plan, kernels.moe_plan(ids2, e0, e1, 8))
        counter = torch.zeros(1, dtype=torch.int32, device="cuda")
        ids, weights, plan = moe_route_sigmoid_plan(logits, k, bias, 2.5, e0, e1, 8, counter, eps=1e-20,
                                                    experts=experts)
        ids2, weights2 = moe_route_sigmoid(logits, k, bias, 2.5, eps=1e-20, experts=experts)
        ids2 = ids2.reshape(-1)
        assert torch.equal(ids, ids2) and torch.equal(weights, weights2)
        same_plan(plan, kernels.moe_plan(ids2, e0, e1, 8))


def _norm(y: torch.Tensor) -> torch.Tensor:
    """The rows of a layer output scaled to the RMS of _x, as FP16 (the norm between two layers of a model)."""
    y = y.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * 0.02).half()


@pytest.mark.parametrize("disk", [0.5, 1.0])
def test_reads_ahead_keep_the_bits(disk, tmp_path, monkeypatch):
    """With reads ahead (expert_disk.AHEAD), a decode step of a disk layer also reads the next disk layer's predicted
    experts into its host cache (at least top k slots, also with all offloaded experts on disk): two chained disk
    layers still give the host layers' bits, eager and in prompt steps, and some predicted experts are used."""
    from seventy.model import expert_disk

    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(moe, "EXPERT_POOL", 3)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(expert_disk, "AHEAD", True)
    ckpts = []
    for i, kinds in enumerate(KINDS[:2]):
        (tmp_path / str(i)).mkdir()
        ckpts.append(_FileCheckpoint(dict(zip(("gate", "up", "down"), kinds)), 21 + i, tmp_path / str(i)))
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    host = [moe.MoE(CFG, c, PREFIX, Parallel(), torch.float16, "cuda", False) for c in ckpts]
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    layers = [moe.MoE(CFG, c, PREFIX, Parallel(), torch.float16, "cuda", False) for c in ckpts]
    moe.finish_disk_tiers(layers)
    assert layers[0].disk_next is layers[1] and layers[1].disk_next is None
    assert layers[1].disk_layer.slots >= TOP_K
    for step, t in enumerate([1, 2, 4, 1, 3, 150, 1, 2, 8, 1]):
        x = _x(t, 300 + step)
        want = host[1](_norm(host[0](x)))
        got = layers[1](_norm(layers[0](x)))
        assert torch.isfinite(want).all(), (step, t)
        assert torch.equal(got, want), (step, t)
    st = layers[0].disk_tier.stats()
    layers[0].disk_tier.check()
    assert st["ahead"] > 0 and st["ahead_used"] > 0


@pytest.mark.parametrize("stage", [False, True])
def test_int8_steps_of_a_disk_layer_give_the_host_layer_bits(stage, tmp_path, monkeypatch):
    """--gguf-int8 with --expert-disk, once the int8 products take expert offload (the offload of every format,
    which adds MoE._gguf_blocks; skipped before that merge): prompt steps (the per-expert dequantization from the
    host banks, which the disk tier fills first: PrefillStage.acquire with the step's ids, or the tier's stage without
    a prefill stage) and decode steps (the int8 configs of the exact layouts through the pointer tables, every
    projection on an int8 config here) of a disk layer give the bits of the host layer."""
    from seventy.ops import kernels

    if not hasattr(moe.MoE, "_gguf_blocks"):
        pytest.skip("int8 GGUF products take expert offload only with the offload of every format")
    monkeypatch.setattr(moe, "GGUF_INT8", True)
    host, on_disk = _layers(KINDS[0], tmp_path, monkeypatch, 0.5, stage)
    assert host.int8_configs and on_disk.int8_configs
    monkeypatch.setattr(kernels, "GGUF_INT8_TABLE", {(kind, w.shape[-2], k): (1, 9, 3, 13, 21, 5, 1, 9, 3)
                                                     for w, kind, k in host.gguf.values()})
    for step, t in enumerate([150, 1, 300, 4, 70, 2]):
        x = _x(t, 200 + step)
        want, got = host(x), on_disk(x)
        assert torch.isfinite(got).all() and torch.equal(got, want), (step, t)
    on_disk.disk_tier.check()
    assert on_disk.disk_tier.stats()["misses"] > 0


@pytest.mark.parametrize("kinds", [KINDS[0], KINDS[2], KINDS[4]])
@pytest.mark.parametrize("disk", [0.5, 1.0])
@pytest.mark.parametrize("stage", [False, True])
def test_a_cpu_disk_layer_gives_the_bits_of_the_cpu_store_in_host_memory(kinds, disk, stage, tmp_path, monkeypatch):
    """--expert-compute cpu with --expert-disk: decode steps stage the host experts that they use into the staging
    bank (poison bytes before each step) and the CPU computes them from there (CpuExpertLayer.attach), the GPU reads
    the others; prompt steps read the staging bank as the GPU path does. The bits of the same layer with its CPU store
    in host memory, step after step."""
    if not cpu_experts.cpu_supported():
        pytest.skip("needs a CPU with the CPU expert kernels")
    host, on_disk = _layers(kinds, tmp_path, monkeypatch, disk, stage, compute="cpu")
    assert host.cpu is not None and on_disk.cpu is not None and on_disk.cpu.slots == len(host.cpu.held)
    tier = on_disk.disk_tier
    for step, t in enumerate([1, 3, 8, 150, 2, 5, 64, 1, 7, 300, 4]):
        x = _x(t, 100 + step)
        want = host(x)
        torch.cuda.synchronize()
        for s in tier.staging:
            s.fill_(255)
        got = on_disk(x)
        assert torch.isfinite(want).all() and torch.equal(got, want), (step, t)
    tier.check()
    torch.cuda.synchronize()
    assert tier.jobs() == 0
    stats = tier.stats()
    assert stats["misses"] > 0 and stats["bytes"] > 0


class _Nvfp4FileCheckpoint(_Checkpoint):
    """The layer of _Checkpoint with ModelOpt NVFP4 routed experts in a safetensors file (experts.E.gate_proj.weight,
    .weight_scale, .weight_scale_2, ...): nvfp4_part gives them as the loader reads them, tensor_span their place in
    the file (the expert disk tier reads them there)."""

    def __init__(self, seed: int, folder):
        import json

        from safetensors.torch import save_file

        from seventy import nvfp4

        super().__init__({"gate": "Q8_0", "up": "Q8_0", "down": "Q8_0"}, seed)
        g = torch.Generator().manual_seed(seed + 1)
        self.parts, tensors = {}, {}
        for e in range(EXPERTS):
            for name, (n, k) in (("gate_proj", (WIDTH, HIDDEN)), ("up_proj", (WIDTH, HIDDEN)),
                                 ("down_proj", (HIDDEN, WIDTH))):
                m = f"{PREFIX}.experts.{e}.{name}"
                w = nvfp4.quantize(torch.randn(n, k, generator=g) * 0.05)
                self.parts[m] = w
                tensors.update({f"{m}.weight": w.packed, f"{m}.weight_scale": w.scales,
                                f"{m}.weight_scale_2": torch.tensor([1.0 / w.global_scale])})
        self.file = folder / "experts.safetensors"
        save_file(tensors, str(self.file))
        with open(self.file, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            self.header = (8 + size, json.loads(f.read(size)))

    def __getattribute__(self, name):
        if name == "experts":
            raise AttributeError(name)
        return super().__getattribute__(name)

    def __contains__(self, name):
        return name in self.t or name in self.header[1]

    def kind(self, module):
        return "modelopt-nvfp4" if module in self.parts else "dense"

    def shape(self, name):
        return tuple(self.header[1][name]["shape"])

    def tensor_span(self, name):
        a, z = self.header[1][name]["data_offsets"]
        return str(self.file), self.header[0] + a, z - a

    def is_nvfp4(self, module):
        return module in self.parts

    def nvfp4_part(self, module, rows=None, cols=None):
        return self.parts[module]


@pytest.mark.parametrize("disk", [0.5, 1.0])
@pytest.mark.parametrize("stage", [False, True])
@pytest.mark.parametrize("compute", ["gpu", "cpu"])
def test_an_nvfp4_disk_layer_gives_the_host_layer_bits(disk, stage, compute, tmp_path, monkeypatch):
    """NVFP4 checkpoint experts with the disk tier (moe.MoE._disk_nvfp4): the tier reads each offloaded expert's
    codes and scales from the safetensors file into the GEMM tiles of the staging bank (poisoned before each step);
    decode steps (expert cache slots, or the CPU store on the staging bank with --expert-compute cpu) and prompt steps
    (with and without the prefill stage) give the bits of the same layer with every offloaded expert in host
    memory."""
    if compute == "cpu" and not cpu_experts.cpu_supported():
        pytest.skip("needs a CPU with the CPU expert kernels")
    ckpt = _Nvfp4FileCheckpoint(21, tmp_path)
    monkeypatch.setattr(cpu_experts, "COMPUTE", compute)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(moe, "EXPERT_POOL", 3)
    monkeypatch.setattr(moe, "DISK_TIERS", {})
    monkeypatch.setattr(moe, "EXPERT_DISK", 0.0)
    host = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    monkeypatch.setattr(moe, "EXPERT_DISK", disk)
    on_disk = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    assert on_disk.disk_layer is not None and on_disk.gate_up.gemm is not None and on_disk.gate_up.host is None
    assert (on_disk.cpu is not None) == (host.cpu is not None) == (compute == "cpu")
    if stage:
        assert moe.link_prefill_stage([host]) is not None and moe.link_prefill_stage([on_disk]) is not None
    else:
        moe.finish_disk_tiers([on_disk])
    assert on_disk.disk_pending is None and (on_disk.cache is not None or compute == "cpu")
    tier = on_disk.disk_tier
    for step, t in enumerate([1, 3, 8, 150, 2, 5, 64, 1, 7, 300, 4]):
        x = _x(t, 200 + step)
        want = host(x)
        torch.cuda.synchronize()
        for s in tier.staging:
            s.fill_(255)
        got = on_disk(x)
        assert torch.isfinite(want).all() and torch.equal(got, want), (step, t)
        if compute == "gpu":
            assert on_disk.cache.residents() == host.cache.residents(), step
    tier.check()
    torch.cuda.synchronize()
    assert tier.jobs() == 0 and tier.stats()["misses"] > 0
