"""The engine's start line of where the routed experts are (seventy/engine/placement.py): the place, formats and
counts of the layers as the loaders leave them (NVFP4 and MXFP4 stacks, GGUF blocks with tiled and planar types,
16-bit, FP8 and MXFP8 stacks, Inkling 2 layers that run more than once, layers that the CPU computes), the groups of
the line and its grammar (docs/ADVANCED.md), and real Nano layers on the GPU (tiled types on the GPU path, CPU
layers, no offload)."""

import re
from types import SimpleNamespace

import pytest
import torch

from seventy import pinned
from seventy.engine import placement
from seventy.model import moe

GROUP = re.compile(r"^(gpu|host|cpu) (\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*) ([A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*)"
                   r"(?: (\d+)/(\d+) slots (\d+))?(?: pool (\d+))?$")
"""One group of the line, as docs/ADVANCED.md describes it."""


def parse(line: str) -> list[dict]:
    """The groups of a placement line (GROUP), with the layer ranges expanded."""
    assert line.startswith(placement.PREFIX)
    out = []
    for text in line[len(placement.PREFIX):].split(" | "):
        m = GROUP.match(text)
        assert m, text
        layers = []
        for part in m[2].split(","):
            a, _, b = part.partition("-")
            layers += range(int(a), int(b or a) + 1)
        out.append({"where": m[1], "layers": layers, "formats": m[3].split("+"),
                    "hosted": int(m[4]) if m[4] else 0, "experts": int(m[5]) if m[5] else None,
                    "slots": int(m[6]) if m[6] else 0, "pool": int(m[7]) if m[7] else 0})
    return out


@pytest.fixture
def host(monkeypatch):
    """Host arrays without page-locking (no GPU) and no expert cache (it needs the kernel library): the loaders'
    placement code runs as on the GPU."""
    monkeypatch.setattr(pinned, "empty", lambda shape, dtype=torch.uint8: torch.empty(shape, dtype=dtype))
    monkeypatch.setattr(moe, "ExpertCache", lambda *a, **k: None)
    monkeypatch.setattr(moe, "EXPERT_PROFILE", None)
    monkeypatch.setattr(moe, "EXPERT_COUNT", False)


def _nvfp4_stack(experts: int, pairs: bool = False) -> moe.ExpertStack:
    """An NVFP4 stack of 32 rows of 64 values per expert (zero codes; scales that repeat in pairs when pairs)."""
    scales = torch.randint(0, 0x70, (experts, 32, 4), dtype=torch.uint8)
    if pairs:
        scales[..., 1::2] = scales[..., 0::2]
    return moe.ExpertStack(packed=torch.zeros(experts, 32, 32, dtype=torch.uint8), scales=scales,
                           alpha=torch.ones(experts, 32))


def _moe(cls=moe.MoE, experts: int = 8, **fields):
    """A MoE layer object of cls without a checkpoint, with this rank's experts 0 .. experts - 1."""
    m = object.__new__(cls)
    m.e0, m.e1, m.prefix, m.gguf, m.cache = 0, experts, "model.layers.0.mlp", None, None
    for k, v in fields.items():
        setattr(m, k, v)
    return m


def _model(*mlps):
    return SimpleNamespace(layers=[SimpleNamespace(mlp=m) for m in mlps])


def test_layer_ranges():
    assert placement.layer_ranges([7, 3, 4, 5]) == "3-5,7"
    assert placement.layer_ranges([0]) == "0"
    assert placement.layer_ranges([1, 3, 5, 6]) == "1,3,5-6"
    assert placement.layer_ranges([]) == ""


def test_nvfp4_and_mxfp4_stacks_with_and_without_offload(host, monkeypatch):
    monkeypatch.setattr(moe, "EXPERT_POOL", 2)
    resident = _moe(gate_up=_nvfp4_stack(8), down=_nvfp4_stack(8))
    for s in (resident.gate_up, resident.down):
        s.to_gemm()
    moved = _moe(gate_up=_nvfp4_stack(8, True), down=_nvfp4_stack(8, True))
    for s in (moved.gate_up, moved.down):
        s.to_gemm([0, 1, 2], 2, scale_group=32)
    assert placement.layer_place(0, resident) == placement.LayerPlace(0, "gpu", ("NVFP4",), 8, 0, 0)
    assert placement.layer_place(1, moved) == placement.LayerPlace(1, "host", ("MXFP4",), 8, 5, 2)
    assert placement.placement_line(placement.expert_places(_model(resident, moved))) == (
        "seventy: expert placement: gpu 0 NVFP4 | host 1 MXFP4 5/8 slots 2")


def test_gguf_experts_carry_their_gguf_types(host, monkeypatch):
    """MoE._offload_gguf as the loader runs it: the 32-row tiles (Q4_KT) and planes (Q6_KP) of the kernels are named
    by their GGUF types; the GPU slots are EXPERT_POOL, less when the GPU share is too small; host memory keeps the
    share (4 of 8) and the experts that take turns in the slots."""
    def blocks():
        return {"gate": (torch.zeros(8, 32, 144, dtype=torch.uint8), "Q4_KT", 256),
                "up": (torch.zeros(8, 32, 144, dtype=torch.uint8), "Q4_KT", 256),
                "down": (torch.zeros(8, 32, 224, dtype=torch.uint8), "Q6_KP", 256)}

    monkeypatch.setattr(moe, "EXPERT_POOL", 16)
    kept = _moe(gguf=blocks(), gate_up=moe.ExpertStack(), down=moe.ExpertStack())
    half = _moe(gguf=blocks())
    half._offload_gguf(4)
    every = _moe(gguf=blocks())
    every._offload_gguf(8)
    places = placement.expert_places(_model(kept, half, every))
    assert [(p.where, p.formats, p.hosted, p.slots) for p in places] == [
        ("gpu", ("Q4_K", "Q6_K"), 0, 0), ("host", ("Q4_K", "Q6_K"), 7, 3), ("host", ("Q4_K", "Q6_K"), 8, 0)]
    assert placement.placement_line(places) == (
        "seventy: expert placement: gpu 0 Q4_K+Q6_K | host 1 Q4_K+Q6_K 7/8 slots 3 | host 2 Q4_K+Q6_K 8/8 slots 0")


def test_gpu_path_layers_keep_their_slots_beside_cpu_layers(host, monkeypatch):
    """With --expert-compute cpu, a layer whose types the CPU does not compute (Q4_0 blocks of the int8 kernels)
    stays on the GPU path with EXPERT_POOL slots at any share, also with all its experts in host memory (docs/MOE.md);
    without it, the slots come from the GPU share (none at share 1). The loader's banks and host arrays follow
    memory.gpu_path_slots and gpu_path_growth, the rule of the panel's plan and the engine's memory check."""
    from seventy import memory
    from seventy.ops import cpu_experts

    def blocks():
        return {"gate": (torch.zeros(8, 32, 144, dtype=torch.uint8), "Q4_0", 256),
                "up": (torch.zeros(8, 32, 144, dtype=torch.uint8), "Q4_0", 256),
                "down": (torch.zeros(8, 32, 144, dtype=torch.uint8), "Q4_0", 256)}

    monkeypatch.setattr(moe, "EXPERT_POOL", 4)
    got = {}
    for compute in ("gpu", "cpu"):
        monkeypatch.setattr(cpu_experts, "COMPUTE", compute)
        for hosted in (2, 6, 8):
            m = _moe(gguf=blocks())
            m._offload_gguf(hosted)
            p = placement.layer_place(0, m)
            beside = compute == "cpu"
            slots = memory.gpu_path_slots(8, hosted, 4, beside)
            assert (p.hosted, p.slots) == (min(8, hosted + slots), slots), (compute, hosted)
            assert m.gguf["gate"][0].shape[0] == 8 - hosted + memory.gpu_path_growth(8, hosted, 4, beside)
            got[compute, hosted] = p.slots
    assert got == {("gpu", 2): 4, ("gpu", 6): 1, ("gpu", 8): 0, ("cpu", 2): 4, ("cpu", 6): 4, ("cpu", 8): 4}


def test_inkling_layers_that_run_three_times_get_slots_for_each_pass(host, monkeypatch):
    """Inkling2MoE._to_gemm with GGUF gate_up and down blocks (Q4_K tiles, Q5_0 as stored): the loop layers' slots
    for each pass, at most half of the experts in host memory more."""
    monkeypatch.setattr(moe, "EXPERT_POOL", 4)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    layers = []
    for visits in (1, 3):
        m = _moe(moe.Inkling2MoE, experts=32, visits=visits, gate_up=moe.ExpertStack(), down=moe.ExpertStack(),
                 gguf_ptrs={},
                 gguf={"gate_up": (torch.zeros(32, 32, 144, dtype=torch.uint8), "Q4_KT", 256),
                       "down": (torch.zeros(32, 32, 176, dtype=torch.uint8), "Q5_0", 256)})
        m._to_gemm(32)
        layers.append(m)
    assert placement.placement_line(placement.expert_places(_model(*layers))) == (
        "seventy: expert placement: host 0 Q4_K+Q5_0 20/32 slots 4 | host 1 Q4_K+Q5_0 20/32 slots 12")


def test_every_tiled_and_planar_kernel_type_is_named_by_its_gguf_type():
    """The start line names GGUF experts by their GGUF types in every form that the GPU kernels load: 32-row tiles,
    8-row tiles of the i-quant types and planes."""
    from seventy.ops import kernels

    for table in (kernels.GGUF_TILED, kernels.GGUF_IQ_TILED, kernels.GGUF_PLANAR):
        for kind, packed in table.items():
            mlp = SimpleNamespace(gguf={"w1": (None, packed, 256), "w2": (None, packed, 256)})
            assert placement.layer_formats(mlp) == (kind,)


def test_wide_fp8_and_mxfp8_stacks():
    """16-bit stacks (weight, or bank once offloaded), FP8 stacks (fp8) and MXFP8 stacks (mx) by their format; a
    layer of an NVFP4 and a GGUF projection names both."""
    wide = _moe(gate_up=moe.ExpertStack(weight=torch.zeros(8, 4, 4, dtype=torch.float16)),
                down=moe.ExpertStack(weight=torch.zeros(8, 4, 4, dtype=torch.float16)))
    bank = moe.ExpertStack()
    bank.bank, bank.host_index, bank.pool = torch.zeros(6, 4, 4, dtype=torch.float16), {6: 0, 7: 1}, 2
    banked = _moe(gate_up=bank, down=bank)
    fp8 = moe.ExpertStack()
    fp8.fp8 = SimpleNamespace(values=None)
    mx = moe.ExpertStack(mx=(torch.zeros(1), torch.zeros(1)))
    mixed = _moe(moe.Inkling2MoE, gate_up=_nvfp4_stack(8), down=moe.ExpertStack(),
                 gguf={"down": (torch.zeros(8, 32, 34, dtype=torch.uint8), "Q8_0P", 32)})
    places = placement.expert_places(_model(wide, banked, _moe(gate_up=fp8, down=fp8), _moe(gate_up=mx, down=mx),
                                            mixed))
    assert [(p.where, p.formats, p.hosted, p.slots) for p in places] == [
        ("gpu", ("FP16",), 0, 0), ("host", ("FP16",), 2, 2), ("gpu", ("FP8",), 0, 0), ("gpu", ("MXFP8",), 0, 0),
        ("gpu", ("NVFP4", "Q8_0"), 0, 0)]


def test_cpu_layers_and_their_gpu_expert_pool():
    """A layer with a CPU store (cpu) and experts in host memory is a cpu layer; a GPU expert pool (pool.slots) is
    named."""
    def stand_in(hosted):
        return SimpleNamespace(gemm=SimpleNamespace(), host_index={e: i for i, e in enumerate(hosted)}, pool=0,
                               nvfp4=False)

    def layer(hosted, store, pool=None):
        s = stand_in(hosted)
        return _moe(experts=16, gguf={"w1": (None, "IQ3_S", 256), "w2": (None, "IQ3_S", 256)}, gate_up=s, down=s,
                    cpu=store, pool=pool)

    places = placement.expert_places(_model(layer(range(16), object()), layer(range(8, 16), object(),
                                                                              SimpleNamespace(slots=6)),
                                            layer(range(16), None)))
    assert placement.placement_line(places) == (
        "seventy: expert placement: cpu 0 IQ3_S 16/16 slots 0 | cpu 1 IQ3_S 8/16 slots 0 pool 6 | "
        "host 2 IQ3_S 16/16 slots 0")


def test_gated_cpu_layers_name_their_gpu_expert_pool():
    """The GPU expert pool of a gated layer (moe.MoE, moe.Inkling2MoE: cpu_pool) is named as the latent MoE's."""
    s = SimpleNamespace(gemm=SimpleNamespace(), host_index={e: e for e in range(12)}, pool=0, nvfp4=False)
    gated = _moe(experts=16, gguf={"gate": (None, "Q4_K", 256), "up": (None, "Q4_K", 256),
                                   "down": (None, "Q6_K", 256)}, gate_up=s, down=s, cpu=object(),
                 cpu_pool=SimpleNamespace(slots=8))
    inkling = _moe(moe.Inkling2MoE, experts=16, gguf={"gate_up": (None, "Q4_K", 256), "down": (None, "Q5_0", 256)},
                   gate_up=s, down=s, cpu=object(), cpu_pool=SimpleNamespace(slots=8))
    assert placement.placement_line(placement.expert_places(_model(gated, inkling))) == (
        "seventy: expert placement: cpu 0 Q4_K+Q6_K 12/16 slots 0 pool 8 | cpu 1 Q4_K+Q5_0 12/16 slots 0 pool 8")


def test_groups_follow_the_first_layer_and_the_grammar():
    p = placement.LayerPlace
    places = [p(3, "host", ("IQ3_S", "Q4_K"), 128, 128, 0), p(4, "host", ("IQ3_S", "Q4_K"), 128, 128, 0)] + [
        p(i, "cpu", ("IQ3_S",), 128, 128, 0) for i in (5, 7, 8, 9, 10, 12)] + [p(20, "gpu", ("FP16",), 128, 0, 0)]
    line = placement.placement_line(sorted(places, key=lambda x: -x.layer))
    assert line == ("seventy: expert placement: host 3-4 IQ3_S+Q4_K 128/128 slots 0 | cpu 5,7-10,12 IQ3_S 128/128 "
                    "slots 0 | gpu 20 FP16")
    assert parse(line) == [
        {"where": "host", "layers": [3, 4], "formats": ["IQ3_S", "Q4_K"], "hosted": 128, "experts": 128, "slots": 0,
         "pool": 0},
        {"where": "cpu", "layers": [5, 7, 8, 9, 10, 12], "formats": ["IQ3_S"], "hosted": 128, "experts": 128,
         "slots": 0, "pool": 0},
        {"where": "gpu", "layers": [20], "formats": ["FP16"], "hosted": 0, "experts": None, "slots": 0, "pool": 0}]
    assert placement.placement_line([]) is None


def test_say_prints_one_line_for_moe_models_only(capsys):
    dense = SimpleNamespace(gate_up_proj=None)
    placement.say(_model(dense, None))
    assert capsys.readouterr().out == ""
    wide = moe.ExpertStack(weight=torch.zeros(8, 2, 2))
    layer = _moe(gate_up=wide, down=wide)
    placement.say(_model(dense, layer))
    assert capsys.readouterr().out == "seventy: expert placement: gpu 1 FP32\n"


@pytest.mark.gpu
@pytest.mark.parametrize("cache", ["off", "on"])
@pytest.mark.parametrize("kinds,offload,compute,where", [
    (("IQ3_S", "Q4_K"), 1.0, "cpu", "cpu"), (("IQ3_S", "IQ3_S"), 1.0, "cpu", "cpu"),
    (("F16", "F16"), 1.0, "cpu", "host"), (("F16", "F16"), 0.5, "cpu", "host"),
    (("IQ3_S", "Q4_K"), 0.5, "cpu", "cpu"), (("IQ3_S", "IQ3_S"), 0.5, "gpu", "host"),
    (("IQ3_S", "Q6_K"), 0.0, "gpu", "gpu")])
def test_nano_layers_on_the_gpu(kinds, offload, compute, where, cache, monkeypatch):
    """Real Nano GGUF layers (latent_moe.LatentMoE on the GPU): CPU types (memory.CPU_EXPERT_TYPES) go to the CPU
    with --expert-compute cpu, float experts stay on the GPU path with their slots (memory.gpu_path_slots: at any
    share beside the CPU layers), and the GPU slots are those of the layer's expert cache. A layer that the CPU
    computes keeps its GPU share in GPU memory with --expert-cache off; with --expert-cache on, the GPU share becomes
    GPU expert pool slots (expert_pool.slots_for of it), and the CPU store holds those experts too. The names are the
    GGUF types, also for the 8-row tiles of the i-quant types."""
    from seventy import memory
    from seventy.model import latent_moe as lm
    from seventy.ops import cpu_experts, expert_pool
    from seventy.parallel import Parallel

    from test_latent_moe_gguf import SPEC, _layer

    if compute == "cpu" and not cpu_experts.cpu_supported():
        pytest.skip("needs a CPU that the CPU expert library supports")
    _, ckpt = _layer({"w1": kinds[0], "w2": kinds[1]}, 31)
    monkeypatch.setattr(cpu_experts, "COMPUTE", compute)
    monkeypatch.setattr(memory, "EXPERT_CACHE", cache)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=offload)
    place = placement.layer_place(0, layer)
    share = int(round(SPEC.experts * offload))
    slots = memory.gpu_path_slots(SPEC.experts, share, moe.EXPERT_POOL, compute == "cpu") if where == "host" else 0
    pool = 0
    if where == "cpu" and cache == "on" and expert_pool.has_types(*kinds):
        pool = expert_pool.slots_for(SPEC.experts - share)
    hosted = min(SPEC.experts, share + slots + pool)
    assert place == placement.LayerPlace(0, where, tuple(sorted(set(kinds))), SPEC.experts, hosted, slots, pool)
    assert (layer.cpu is not None) == (where == "cpu")
