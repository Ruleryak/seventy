"""The GPU expert pool of --expert-compute cpu (seventy/ops/expert_pool.py, csrc/expert_pool.cu): its kernels give the
CPU kernels' bits (csrc/cpu, whose AVX2 and AVX-512 libraries give the same bits), a layer step gives the same
weighted rows with any split of the picks between the GPU pool and the CPU, and the filler copies requested experts
into their slots."""

import time

import numpy as np
import pytest
import torch

from seventy.ops import cpu_experts

pytestmark = pytest.mark.skipif(not cpu_experts.cpu_supported(), reason="needs a CPU with the expert kernels")

LATENT, HIDDEN = 768, 4096
KINDS = ["Q8_0", "MXFP4", "IQ4_NL", "IQ4_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M",
         "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"]


def random_rows(kind: str, rows: int, values: int, seed: int) -> np.ndarray:
    """Random rows uint8 [rows, bytes] of kind with small finite scales (tests/test_gguf.py)."""
    from test_gguf import random_blocks
    from seventy import gguf

    per_row = values // gguf.BLOCKS[kind][0]
    return random_blocks(kind, rows * per_row, seed).reshape(rows, -1)


def test_the_avx2_library_gives_the_avx512_bits():
    """libseventy_cpu_avx2.so and libseventy_cpu.so give the same bits (the pool kernels follow one of them): every
    type, both row lengths, 1, 3 and 8 activation rows."""
    import ctypes
    from pathlib import Path

    here = Path(cpu_experts._library()._name).parent
    names = ("libseventy_cpu.so", "libseventy_cpu_avx2.so")
    if not all((here / n).exists() for n in names) or not all(f in cpu_experts._cpu_flags()
                                                              for f in cpu_experts.AVX512_FLAGS):
        pytest.skip("needs both libraries and an AVX-512 CPU")
    libs = [ctypes.CDLL(str(here / n)) for n in names]
    for h in libs:
        h.seventy_cpu_dot.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_int,
                                      ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    for kind in KINDS:
        for k in (768, 4096):
            rows = np.ascontiguousarray(random_rows(kind, 16, k, seed=7))
            for t in (1, 3, 8):
                x = (torch.randn(t, k, generator=torch.Generator().manual_seed(t)) * 2.0).half().float()
                outs = []
                for h in libs:
                    o = torch.empty(16, t, dtype=torch.float32)
                    h.seventy_cpu_dot(cpu_experts.TYPE_IDS[kind], rows.ctypes.data, 16, rows.shape[1], k,
                                      x.data_ptr(), t, o.data_ptr())
                    outs.append(o)
                assert torch.equal(outs[0].view(torch.int32), outs[1].view(torch.int32)), f"{kind} k={k} t={t}"


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("k", [768, 4096])
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_pool_rows_give_the_cpu_kernel_bits(kind, k):
    """The pool's down kernel (FP32 sums) on one expert's rows against the CPU row kernel (seventy_cpu_dot): equal
    bits for 1, 3, 8 and 11 activation rows (11: two plan slots)."""
    from types import SimpleNamespace

    from seventy.ops import expert_pool, kernels

    dev = torch.device("cuda")
    n = 64
    rows = random_rows(kind, n, k, seed=len(kind) + k)
    w = torch.from_numpy(rows).to(dev)
    for tokens in (1, 3, 8, 11):
        x = (torch.randn(tokens, k, generator=torch.Generator().manual_seed(tokens)) * 2.0).half()
        want = cpu_experts.dot(kind, rows, x.float())
        ids = torch.zeros(tokens, dtype=torch.int32, device=dev)
        plan = kernels.moe_plan(ids, 0, 1, 8)
        pool = SimpleNamespace(kinds=(kind, kind), row_bytes=(rows.shape[1], rows.shape[1]), latent=n, hidden=k,
                               ptr_down=torch.tensor([w.data_ptr()], dtype=torch.int64, device=dev),
                               ptr_up=None, table=torch.zeros(1, dtype=torch.int16, device=dev))
        out = torch.full((tokens, n), float("nan"), dtype=torch.float32, device=dev)
        expert_pool.ExpertPool.rows(pool, False, x.to(dev), plan, out, row_div=1, tokens=tokens)
        got = out.cpu().T.contiguous()
        assert torch.equal(got.view(torch.int32), want.view(torch.int32)), \
            f"{kind} k={k} tokens={tokens}: {int((got != want).sum())} of {got.numel()} differ"


@pytest.mark.parametrize("kind", ["Q4_K", "Q5_K"])
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_pool_rows_read_the_gpu_tiles(kind):
    """The pool's down kernel on rows in the GPU's 32-row tiles (Q4_KT, Q5_KT: kernels.gguf_tile_k, the form of the
    CPU store for these types) gives the CPU row kernel's bits of the GGUF rows."""
    from types import SimpleNamespace

    from seventy.ops import expert_pool, kernels

    dev = torch.device("cuda")
    n, k = 64, 4096
    rows = random_rows(kind, n, k, seed=3)
    tiled = kernels.gguf_tile_k(torch.from_numpy(rows).to(dev), kind)
    for tokens in (1, 5):
        x = (torch.randn(tokens, k, generator=torch.Generator().manual_seed(tokens)) * 2.0).half()
        want = cpu_experts.dot(kind, rows, x.float())
        plan = kernels.moe_plan(torch.zeros(tokens, dtype=torch.int32, device=dev), 0, 1, 8)
        tk = kernels.GGUF_TILED[kind]
        pool = SimpleNamespace(kinds=(tk, tk), row_bytes=(rows.shape[1], rows.shape[1]), latent=n, hidden=k,
                               ptr_down=torch.tensor([tiled.data_ptr()], dtype=torch.int64, device=dev),
                               ptr_up=None, table=torch.zeros(1, dtype=torch.int16, device=dev))
        out = torch.full((tokens, n), float("nan"), dtype=torch.float32, device=dev)
        expert_pool.ExpertPool.rows(pool, False, x.to(dev), plan, out, row_div=1, tokens=tokens)
        got = out.cpu().T.contiguous()
        assert torch.equal(got.view(torch.int32), want.view(torch.int32)), f"{kind} tokens={tokens}"


def make_layer(up_kind, down_kind, experts, hosted, slots, warm, top_k, seed=0, e0=0):
    from seventy.ops import expert_pool

    dev = torch.device("cuda")
    cpu = cpu_experts.CpuExpertLayer(up_kind, down_kind, experts, LATENT, HIDDEN, 16.0, device=dev, top_k=top_k,
                                     slots=len(hosted), pairs=True)
    up = np.stack([random_rows(up_kind, HIDDEN, LATENT, seed + 2 * e) for e in range(experts)])
    down = np.stack([random_rows(down_kind, LATENT, HIDDEN, seed + 2 * e + 1) for e in range(experts)])
    cpu.load(hosted, up[hosted], down[hosted])
    cpu.pin()
    pool = expert_pool.ExpertPool(cpu, hosted, slots, (up_kind, down_kind), (up.shape[2], down.shape[2]), 16.0, dev,
                                  warm, e0=e0)
    return cpu, pool


def pool_step(cpu, pool, lat, ids, weights, max_fills=0):
    """One step of the pool path (LatentMoE._pool_normed without resident experts): the weighted output rows FP32
    [tokens * k, latent] of the host picks, and pool_ids."""
    t, k = ids.shape
    dev = lat.device
    flat = ids.reshape(-1).contiguous()
    gw = weights.reshape(-1).contiguous()
    cpu_ids = cpu.pick_ids(t, k)
    gids, pool_ids, plan = pool.classify(flat, cpu_ids, max_fills=max_fills)
    y_cpu = cpu.step_picks(lat, weights)
    a = torch.empty(t * k, HIDDEN, dtype=torch.float16, device=dev)
    pool.rows(True, lat, plan, a, row_div=k, tokens=t)
    y = torch.full((t * k, LATENT), float("nan"), dtype=torch.float32, device=dev)
    pool.rows(False, a, plan, y, row_div=1, pair_weight=gw, tokens=t)
    pool.merge(y, y_cpu, cpu_ids)
    return y, pool_ids


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("up_kind,down_kind", [("IQ2_XXS", "IQ1_S"), ("MXFP4", "IQ3_S"), ("Q3_K", "Q4_K"),
                                               ("IQ2_XS", "IQ2_S"), ("MXFP4", "IQ3_XXS"), ("IQ1_M", "IQ1_M")])
def test_any_split_between_pool_and_cpu_gives_the_cpu_bits(up_kind, down_kind):
    """The weighted output rows of a step whose host picks the GPU pool computes in part are the bits of the CPU
    computing all of them (CpuExpertLayer.run of a layer with one row per pick): one token, 5 tokens that share experts, and 20 (more picks of
    one expert than a slot of the pool plan holds)."""
    experts, k = 10, 4
    hosted = list(range(experts))
    dev = torch.device("cuda")
    for slots, warm in ((0, []), (4, [1, 3, 5, 7]), (10, hosted)):
        cpu, pool = make_layer(up_kind, down_kind, experts, hosted, slots, warm, top_k=k)
        for tokens in (1, 5, 20):
            gen = torch.Generator().manual_seed(tokens)
            lat = (torch.randn(tokens, LATENT, generator=gen) * 4.0).half()
            ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
            weights = torch.rand(tokens, k, generator=gen)
            want = cpu.run(lat, ids, weights)
            got, pool_ids = pool_step(cpu, pool, lat.to(dev), ids.to(dev), weights.to(dev))
            torch.cuda.synchronize()
            on_gpu = int((pool_ids >= 0).sum())
            assert on_gpu == (0 if slots == 0 else int(sum(int(e) in warm for e in ids.reshape(-1))))
            assert same_bits(got.cpu(), want), \
                f"{up_kind}/{down_kind} slots {slots} tokens {tokens}: {int((got.cpu() != want).sum())} differ"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fills_reach_their_slots_and_keep_the_bits():
    """Misses request fills; the filler copies them; the next steps compute those experts on the GPU with the same
    bits. Also in a CUDA graph."""
    experts, k = 12, 3
    hosted = list(range(experts))
    dev = torch.device("cuda")
    cpu, pool = make_layer("IQ2_XXS", "IQ2_S", experts, hosted, 4, [], top_k=k, seed=5)
    gen = torch.Generator().manual_seed(2)
    lat = (torch.randn(1, LATENT, generator=gen) * 4.0).half()
    ids = torch.tensor([[2, 7, 9]], dtype=torch.int32)
    weights = torch.rand(1, k, generator=gen)
    want = cpu.run(lat, ids, weights)
    lat_d, ids_d, w_d = lat.to(dev), ids.to(dev), weights.to(dev)
    got, pool_ids = pool_step(cpu, pool, lat_d, ids_d, w_d, max_fills=2)
    torch.cuda.synchronize()
    assert int((pool_ids >= 0).sum()) == 0 and same_bits(got.cpu(), want)
    for _ in range(200):
        if int(pool.valid.sum()) == 2:
            break
        time.sleep(0.01)
    assert sorted(e for e in pool.owner.tolist() if e >= 0) == [2, 7]
    got, pool_ids = pool_step(cpu, pool, lat_d, ids_d, w_d, max_fills=0)
    torch.cuda.synchronize()
    assert pool_ids.tolist() == [2, 7, -1] and same_bits(got.cpu(), want)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, gp = pool_step(cpu, pool, lat_d, ids_d, w_d, max_fills=1)
    graph.replay()
    torch.cuda.synchronize()
    assert same_bits(out.cpu(), want)
    for _ in range(200):
        if int(pool.valid.sum()) == 3:
            break
        time.sleep(0.01)
    graph.replay()
    torch.cuda.synchronize()
    assert gp.tolist() == [2, 7, 9] and same_bits(out.cpu(), want)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_prefill_pointers_lead_to_valid_slots():
    """prefill_pointers: valid slots for the experts in them, the given tables for the others."""
    experts = 6
    hosted = list(range(experts))
    cpu, pool = make_layer("Q8_0", "Q8_0", experts, hosted, 2, [4, 1], top_k=2)
    static = torch.arange(100, 100 + experts, dtype=torch.int64, device="cuda")
    up, down = pool.prefill_pointers(static, static + 1000)
    base_up, base_down = pool.up_bank.data_ptr(), pool.down_bank.data_ptr()
    assert up.tolist() == [100, base_up + pool.up_bytes, 102, 103, base_up, 105]
    assert down.tolist() == [1100, base_down + pool.down_bytes, 1102, 1103, base_down, 1105]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_rank_of_several_gpus_pools_its_own_experts():
    """Rank 1 of 2 (global experts 10 .. 19 of 20): classify takes global ids, gives the CPU local ids (those of its
    store) and leaves the picks of the other rank's experts to no one; the rows of this rank's picks are the bits of
    the CPU computing all of them with local ids."""
    experts, k, e0 = 10, 4, 10
    hosted = list(range(experts))
    dev = torch.device("cuda")
    cpu, pool = make_layer("IQ2_XXS", "IQ2_S", experts, hosted, 4, [1, 3, 5, 7], top_k=k, seed=3, e0=e0)
    gen = torch.Generator().manual_seed(6)
    tokens = 5
    lat = (torch.randn(tokens, LATENT, generator=gen) * 4.0).half()
    ids = torch.stack([torch.randperm(2 * experts, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    mine = (ids >= e0) & (ids < e0 + experts)
    assert bool(mine.any()) and bool((~mine).any())
    want = cpu.run(lat, torch.where(mine, ids - e0, -1).int(), weights)
    got, pool_ids = pool_step(cpu, pool, lat.to(dev), ids.to(dev), weights.to(dev))
    torch.cuda.synchronize()
    cpu_ids = cpu.pick_ids(tokens, k).cpu().view(tokens, k)
    assert torch.equal(cpu_ids >= 0, mine & ~torch.isin(ids - e0, torch.tensor([1, 3, 5, 7])))
    assert torch.equal(cpu_ids[cpu_ids >= 0], (ids - e0)[cpu_ids >= 0])
    rows = mine.reshape(-1)
    assert same_bits(got.cpu()[rows], want[rows]) and int((pool_ids >= 0).sum()) > 0
