"""LoRA terms of the routed experts with --expert-compute cpu and the GPU expert pool (seventy/lora_host.py,
csrc/lora_pool.cu, csrc/cpu/cpu_experts.cpp): the pool's picks take the terms in the CPU kernels' order, so a step whose
picks the pool computes in part gives the bits of the CPU computing all of them, with adapter stacks in mix slots and
rows without an adapter beside them, also with whole copies of routed experts. The adapter parts go through the
runtime's host side (HostExperts: host copies, slot tables, the step table posted in stream order)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seventy.ops import cpu_experts

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available() or not cpu_experts.cpu_supported(),
                                                  reason="needs a GPU and a CPU with the expert kernels")]

STACKS = {0: [(16, 1.0)], 5: [(8, 0.5), (5, 2.0)]}
"""Mix slot -> stack of (rank, weight)."""


def runtime_for(cpu, experts: int, k: int, dim: int, width: int, gated: bool, seed: int, copies: bool = False):
    """A LoRA runtime of one MoE layer with a CPU store (the parts of its two expert sites as
    lora_runtime.LoraRuntime holds them: slot tables in GPU memory, a lora_host.HostExperts) with the adapters of
    STACKS written into their slots. copies: the first adapter of slot 0 also holds whole copies of experts 1, 4 and 6
    (W1 and down: D FP16 in GPU memory, as Resident.experts), the second one of slot 5 a copy of the down product of
    expert 4. Returns (runtime, the layer)."""
    from seventy.lora_host import HostExperts
    from seventy.lora_mix import LinearPart, SlotLayout
    from seventy.lora_runtime import ExpertSite, LoraRuntime
    from seventy.ops import kernels

    dev = torch.device("cuda")
    moe = SimpleNamespace(cpu=cpu, top_k=k, e0=0, e1=experts)
    w1 = [("gate", dim, 0, width), ("up", dim, width, width)] if gated else [("up", dim, 0, width)]
    sites = [ExpertSite(moe, "gate_up", "layers.0.mlp.experts", w1),
             ExpertSite(moe, "down", "layers.0.mlp.experts", [("down", width, 0, dim)])]
    layout = SlotLayout(sites)
    gen = torch.Generator().manual_seed(seed)

    def half(*shape):
        return (torch.randn(*shape, generator=gen) * 0.05).half().to(dev)

    def b_rows(b):
        return torch.stack([kernels.lora_b_rows(be) for be in b])

    adapters = {}
    for slot, stack in STACKS.items():
        for i, (r, _) in enumerate(stack):
            w1 = [(0, width), (width, width)] if gated and i == 0 else [(width if gated else 0, width)]
            gate_up = [LinearPart(half(experts, r, dim), b_rows(half(experts, n, r)), r, col, n, 1.25 + i)
                       for col, n in w1]
            down = [LinearPart(half(experts, r, width), b_rows(half(experts, dim, r)), r, 0, dim, 0.75)]
            down = down if i == 0 else []
            adapters[f"a{slot}{i}"] = SimpleNamespace(name=f"a{slot}{i}", parts={0: gate_up, 1: down} if down else
                                                      {0: gate_up}, experts={})
    if copies:
        n_w1 = 2 * width if gated else width
        adapters["a00"].experts = {0: {e: half(n_w1, dim) for e in (1, 4, 6)}, 1: {e: half(dim, width)
                                                                                   for e in (1, 4, 6)}}
        adapters["a51"].experts = {1: {4: half(dim, width)}}
    rt = SimpleNamespace(device=dev, layout=layout, adapters=adapters, step=None,
                         site_groups={i: 64 for i in range(len(layout.sites))},
                         parts=torch.zeros(64 * layout.stride * kernels.LORA_PART_DTYPE.itemsize, dtype=torch.uint8,
                                           device=dev),
                         heads=torch.zeros(64 * len(layout.sites) * 2, dtype=torch.int32, device=dev))
    rt.host = HostExperts(rt)
    rt.copy_names, rt.expert_keep, rt.norm_tables, rt.lane_norms, rt.slot_lane = [], {}, {}, frozenset(), [False] * 64
    rt.slot_coef = torch.zeros(64, 0, dtype=torch.float32, device=dev)
    rt.slot_any = torch.zeros(64, dtype=torch.bool, device=dev)
    rt.spans = lambda rows, row_bytes, fixed=0: [(0, rows)]
    rt.expert_tables = {i: (torch.zeros(64, 8, dtype=torch.int64, device=dev),
                            torch.zeros(64, 8, dtype=torch.float32, device=dev)) for i in range(len(layout.sites))}
    for res in adapters.values():
        rt.host.add(res)
    for slot, stack in STACKS.items():
        mix = tuple((f"a{slot}{i}", w) for i, (_, w) in enumerate(stack))
        parts, heads, _ = layout.block([(adapters[n].parts, float(w)) for n, w in mix])
        size = kernels.LORA_PART_DTYPE.itemsize * layout.stride
        rt.parts[slot * size:(slot + 1) * size].copy_(torch.from_numpy(parts.view(np.uint8)))
        n_sites = len(layout.sites)
        rt.heads[slot * n_sites * 2:(slot + 1) * n_sites * 2].copy_(torch.from_numpy(heads.reshape(-1)))
        rt.host.write(slot, mix)
        LoraRuntime._write_copy_slot(rt, slot, mix)
    return rt, moe


def run_step(rt, moe, cpu, pool, x, ids, weights, scales, row_slots, relu2_rows=False):
    """One decode step of the pool path with the LoRA inputs of row_slots: (pool and CPU rows FP32 [t k, dim] on the
    GPU, the CPU's rows of all picks with the same LoRA inputs, pool_ids)."""
    from seventy.lora_mix import step_entries

    dev = torch.device("cuda")
    t, k = ids.shape
    used = sorted({s for s in row_slots if s >= 0})
    entries, rows = step_entries(row_slots, max(1, len(used)))
    want = cpu.run(x, ids, weights, scales, lora=(torch.from_numpy(entries), torch.from_numpy(rows), None))
    slot_rows = torch.tensor(row_slots, dtype=torch.int32, device=dev)
    rt.step = SimpleNamespace(entries=torch.from_numpy(entries).to(dev), rows=torch.from_numpy(rows).to(dev),
                              n=entries.shape[0], total=t, slots=list(row_slots), slot_rows=lambda: slot_rows,
                              row_slot=None)
    rt.host.begin(rt.step)
    cpu_ids = cpu.pick_ids(t, k)
    gids, pool_ids, plan = pool.classify(ids.reshape(-1).to(dev).contiguous(), cpu_ids, max_fills=0)
    sd = scales.to(dev) if scales is not None else None
    wd = weights.to(dev)
    y_cpu = cpu.step_picks(x.to(dev), wd, sd, lora=rt.host.step_buffers(moe))
    y = torch.full((t * k, x.shape[1]), float("nan"), dtype=torch.float32, device=dev)
    flat = wd.reshape(-1).contiguous()
    terms = rt.host.pool(moe, flat)
    if relu2_rows:
        pool.relu2_rows(x.to(dev), plan, pool_ids, y, k, flat, t, terms)
    else:
        pool.gated_rows(x.to(dev), plan, pool_ids, y, k, flat, sd.reshape(-1).contiguous() if sd is not None else None,
                        tokens=t, lora=terms)
    pool.merge(y, y_cpu, cpu_ids)
    torch.cuda.synchronize()
    rt.host.begin(None)
    rt.step = None
    return y.cpu(), want, pool_ids


def check_splits(make, dim: int, gated: bool, scaled: bool, relu2_rows: bool = False, experts: int = 8, k: int = 4,
                 copies: bool = False, ranges: int = 0):
    """Any split of the picks between the pool and the CPU gives the CPU's bits with adapter terms (and copies);
    the terms move the adapter rows; rows without an adapter keep the bits of a step without LoRA inputs. ranges:
    the pool's terms run in ranges of that many picks (LoraRuntime.spans of an adapter loaded while the engine
    runs), 0: on all picks."""
    from test_expert_pool import same_bits

    for slots, warm in ((0, []), (3, [1, 4, 6]), (experts, list(range(experts)))):
        cpu, pool = make(slots, warm)
        rt, moe = runtime_for(cpu, experts, k, dim, cpu.hidden, gated, seed=slots, copies=copies)
        if ranges:
            rt.spans = lambda rows, row_bytes, fixed=0: [(a, min(a + ranges, rows)) for a in range(0, rows, ranges)]
        for tokens in (1, 5, 20):
            gen = torch.Generator().manual_seed(tokens + slots)
            x = (torch.randn(tokens, dim, generator=gen) * 0.5).half()
            ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
            weights = torch.rand(tokens, k, generator=gen)
            scales = torch.rand(tokens, k, generator=gen) * 2.0 + 0.25 if scaled else None
            row_slots = [(0, -1, 5)[i % 3] for i in range(tokens)]
            got, want, pool_ids = run_step(rt, moe, cpu, pool, x, ids, weights, scales, row_slots, relu2_rows)
            assert same_bits(got, want), (f"slots {slots} tokens {tokens}: {int((got != want).sum())} of "
                                          f"{want.numel()} differ, {int((pool_ids >= 0).sum())} pool picks")
            plain = cpu.run(x, ids, weights, scales)
            lora_rows = torch.tensor([s >= 0 for s in row_slots]).repeat_interleave(k)
            assert same_bits(want[~lora_rows], plain[~lora_rows])
            assert not torch.equal(want[lora_rows], plain[lora_rows])


@pytest.mark.parametrize("case", ["swiglu-tiles", "swiglu-rows", "situ-fused-scaled", "swiglu-nvfp4",
                                  "situ-nvfp4-interleaved", "relu2-nvfp4g32"])
def test_pool_and_cpu_give_the_same_bits_with_adapters(case):
    """Gated layers (SwiGLU, SiTU-GLU with pick factors, NVFP4 tiles with interleaved rows) and the NVFP4 latent MoE."""
    from test_expert_pool import DIM, GATED_CASES, gated_layer

    act, _, _, _, scaled = GATED_CASES[case]
    check_splits(lambda slots, warm: gated_layer(case, 8, slots, warm, 4), DIM, act != cpu_experts.ACT_RELU2, scaled)


@pytest.mark.parametrize("case", ["swiglu-rows", "relu2-nvfp4g32"])
def test_pool_terms_in_pick_ranges_give_the_cpu_bits(case):
    """The pool's terms in ranges of 3 picks (each range a u of its picks, the picks of other ranges skipped) give
    the CPU's bits, as on all picks."""
    from test_expert_pool import DIM, GATED_CASES, gated_layer

    act, _, _, _, scaled = GATED_CASES[case]
    check_splits(lambda slots, warm: gated_layer(case, 8, slots, warm, 4), DIM, act != cpu_experts.ACT_RELU2, scaled,
                 copies=True, ranges=3)


def test_latent_pool_of_gguf_rows_gives_the_cpu_bits_with_adapters():
    """The latent MoE of GGUF rows (no Gated form): the up sums, the terms and the CPU's hidden values (relu2_rows)."""
    from test_expert_pool import LATENT, make_layer

    check_splits(lambda slots, warm: make_layer("IQ2_XXS", "IQ2_XS", 8, list(range(8)), slots, warm, 4), LATENT,
                 False, False, relu2_rows=True)


@pytest.mark.parametrize("case", ["swiglu-rows", "situ-fused-scaled", "situ-nvfp4-interleaved", "relu2-nvfp4g32"])
def test_pool_and_cpu_give_the_same_bits_with_expert_copies(case):
    """Whole copies of routed experts (parts of rank 0 after the LoRA parts on the CPU, kernels.lora_pool_dense on the
    pool's picks): any split of the picks gives the CPU's bits."""
    from test_expert_pool import DIM, GATED_CASES, gated_layer

    act, _, _, _, scaled = GATED_CASES[case]
    check_splits(lambda slots, warm: gated_layer(case, 8, slots, warm, 4), DIM, act != cpu_experts.ACT_RELU2, scaled,
                 copies=True)


def test_latent_pool_of_gguf_rows_gives_the_cpu_bits_with_expert_copies():
    """The latent MoE of GGUF rows with whole copies of routed experts (relu2_rows)."""
    from test_expert_pool import LATENT, make_layer

    check_splits(lambda slots, warm: make_layer("IQ2_XXS", "IQ2_XS", 8, list(range(8)), slots, warm, 4), LATENT,
                 False, False, relu2_rows=True, copies=True)
