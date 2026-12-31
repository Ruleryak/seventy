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


def make_single_layer(up_kind, down_kind, experts, slots, warm, spares, top_k, seed=0):
    """(a CPU layer of every expert for the reference bits, a CPU layer and a pool that keep one host copy of each
    expert: the store holds the experts outside warm and `spares` free store slots)."""
    from seventy.ops import expert_pool

    dev = torch.device("cuda")
    up = np.stack([random_rows(up_kind, HIDDEN, LATENT, seed + 2 * e) for e in range(experts)])
    down = np.stack([random_rows(down_kind, LATENT, HIDDEN, seed + 2 * e + 1) for e in range(experts)])
    everyone = list(range(experts))
    ref = cpu_experts.CpuExpertLayer(up_kind, down_kind, experts, LATENT, HIDDEN, 16.0, device=dev, top_k=top_k,
                                     slots=experts, pairs=True)
    ref.load(everyone, up, down)
    ref.pin()
    rest = [e for e in everyone if e not in warm]
    cpu = cpu_experts.CpuExpertLayer(up_kind, down_kind, experts, LATENT, HIDDEN, 16.0, device=dev, top_k=top_k,
                                     slots=len(rest) + spares, pairs=True)
    cpu.load(rest, up[rest], down[rest])
    cpu.pin()
    pool = expert_pool.ExpertPool(cpu, everyone, slots, (up_kind, down_kind), (up.shape[2], down.shape[2]), 16.0, dev,
                                  warm, single=True, warm_rows=lambda region, e: (up, down)[region][e])
    return ref, cpu, pool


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
    computing all of them (CpuExpertLayer.run of a layer with one row per pick): one token, 5 tokens that share
    experts, and 20 (more picks of one expert than a slot of the pool plan holds)."""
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
def test_a_rarely_used_expert_does_not_push_out_a_more_used_one():
    """A miss takes the slot of the least used expert only when the miss has more uses: experts 0 and 1, picked in
    5 steps, hold the 2 slots; expert 4, picked once beside 0, stays on the CPU; after 7 picks it has more uses than
    expert 1 and takes its slot."""
    experts, k = 6, 2
    hosted = list(range(experts))
    dev = torch.device("cuda")
    cpu, pool = make_layer("Q8_0", "Q8_0", experts, hosted, 2, [], top_k=k, seed=3)
    gen = torch.Generator().manual_seed(4)
    lat = (torch.randn(1, LATENT, generator=gen) * 4.0).half().to(dev)
    weights = torch.rand(1, k, generator=gen).to(dev)

    def steps(pair, n):
        ids = torch.tensor([pair], dtype=torch.int32, device=dev)
        for _ in range(n):
            pool_step(cpu, pool, lat, ids, weights, max_fills=1)
            torch.cuda.synchronize()
            for _ in range(200):
                if int(pool.valid.sum()) == int((pool.owner >= 0).sum()):
                    break
                time.sleep(0.01)
        return sorted(e for e in pool.owner.tolist() if e >= 0)

    assert steps([0, 1], 5) == [0, 1]
    assert steps([0, 4], 1) == [0, 1]
    assert steps([0, 4], 6) == [0, 4]


def test_a_prompt_step_of_one_host_copy_waits_until_the_filler_took_every_request(monkeypatch):
    """moe.stageless_sync of a pool with one host copy (before a prompt step reads its store and slots; an expert that
    leaves its slot has no store slot until the filler queues its copy): a filler that takes the published requests
    after more than 2 s is waited for, and one that takes none within expert_pool.DRAIN_LIMIT raises RuntimeError.
    Before, the wait ended after 2 s with requests left."""
    import threading
    from types import SimpleNamespace

    from seventy.model import moe
    from seventy.ops import expert_pool

    class Pool:
        """The parts of an ExpertPool that stageless_sync reads."""

    ring = expert_pool._Shared.__new__(expert_pool._Shared)
    ring.pub = torch.tensor([3], dtype=torch.int64)
    ring.tail = torch.tensor([1], dtype=torch.int64)
    pool = Pool()
    pool.device, pool.shared = torch.device("cpu"), ring
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(expert_pool, "wait_fills", lambda: None)
    monkeypatch.setattr(moe, "PROMPT_PASS", {"active": False, "synced": False, "number": 0})
    late = threading.Timer(2.5, lambda: ring.tail.fill_(3))
    late.start()
    try:
        moe.stageless_sync(pool)
        assert int(ring.tail[0]) == 3, "the prompt step went on before the filler took every request"
    finally:
        late.cancel()
    ring.tail.fill_(1)
    monkeypatch.setattr(expert_pool, "DRAIN_LIMIT", 0.2)
    with pytest.raises(RuntimeError, match="took no fill request"):
        moe.stageless_sync(pool)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("up_kind,down_kind,spares", [("IQ2_XXS", "IQ2_S", 2), ("Q4_K", "Q6_K", 2),
                                                      ("IQ2_XXS", "IQ2_S", 1)])
def test_a_pool_with_one_host_copy_keeps_the_cpu_bits_while_experts_move(up_kind, down_kind, spares):
    """A pool that keeps one host copy of each expert (ExpertPool single): an expert that leaves a slot goes to a spare
    store slot (copied from the slot), and the store slot of an expert that takes a slot becomes a spare once no layer
    call can read it. Under random picks that move experts in every step (2 fills a step, 4 slots, 2 spares), each
    step gives the bits of a CPU layer of every expert; the store slots without an expert hold garbage (written before
    each step), so a read of a freed slot shows; when the moves have settled, each expert is in exactly one place, the
    store or a valid slot. With 1 spare, a step's second evicting fill finds no free store slot and is skipped: no
    wait, the same bits."""
    import ctypes

    from seventy.ops import expert_pool

    experts, k, slots = 12, 3, 4
    ref, cpu, pool = make_single_layer(up_kind, down_kind, experts, slots, [0, 1, 2, 3], spares, top_k=k, seed=11)
    dev = torch.device("cuda")
    table = cpu.slot_table()
    regions = [cpu.region(r) for r in range(2)]
    gen = torch.Generator().manual_seed(9)
    moved = 0
    for step in range(48):
        pool.shared.drain()
        expert_pool.wait_fills()
        used = set(int(q) for q in table if q >= 0)
        for q in set(range(cpu.slots)) - used:
            for address, size in regions:
                per = size // cpu.slots
                ctypes.memset(address + q * per, 0x5A, per)
        tokens = 1 + step % 3
        lat = (torch.randn(tokens, LATENT, generator=gen) * 4.0).half()
        ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
        weights = torch.rand(tokens, k, generator=gen)
        want = ref.run(lat, ids, weights)
        owners = pool.owner.tolist()
        got, _ = pool_step(cpu, pool, lat.to(dev), ids.to(dev), weights.to(dev), max_fills=2)
        torch.cuda.synchronize()
        assert same_bits(got.cpu(), want), f"step {step}: {int((got.cpu() != want).sum())} values differ"
        moved += sum(a != b for a, b in zip(owners, pool.owner.tolist()))
    assert moved >= (8 if spares > 1 else 4), f"only {moved} slot changes"
    still = torch.zeros(1, 1, dtype=torch.int32, device=dev)
    for _ in range(3):
        pool_step(cpu, pool, torch.zeros(1, LATENT, dtype=torch.float16, device=dev), still,
                  torch.ones(1, 1, device=dev))
        torch.cuda.synchronize()
        pool.shared.drain()
        expert_pool.wait_fills()
        time.sleep(0.01)
    slot_of, valid = pool.slot_of.cpu().numpy(), pool.valid.cpu().numpy()
    on_gpu = (slot_of >= 0) & (valid[np.clip(slot_of, 0, None)] == 1)
    assert np.array_equal(on_gpu, table < 0), (slot_of.tolist(), valid.tolist(), table.tolist())
    assert len(set(int(q) for q in table if q >= 0)) == int((table >= 0).sum()) == experts - slots


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_evictions_of_one_host_copy_do_not_hold_up_the_filler():
    """With one host copy each eviction copies the leaving expert from its GPU slot into the store (6.7 MB of Q8_0
    rows here). The filler queues those copies and goes on: after a classify call that evicts 4 experts it has taken
    all 4 requests (tail reaches pub) in under half the time that the copies take (wait_fills), and then each leaving
    expert has its store slot and its GPU slot is retiring (valid 3). Before, the filler waited for each copy before
    it took the next request, so the requests behind an eviction waited for it."""
    from seventy.ops import expert_pool

    experts, k, slots = 24, 4, 8
    _, cpu, pool = make_single_layer("Q8_0", "Q8_0", experts, slots, list(range(slots)), 8, top_k=k, seed=3)
    dev = torch.device("cuda")
    cpu_ids = torch.empty(k, dtype=torch.int32, device=dev)
    table = cpu.slot_table()

    def burst(ids, fills):
        pool.classify(torch.tensor(ids, dtype=torch.int32, device=dev), cpu_ids, max_fills=fills)
        torch.cuda.synchronize()
        start = time.perf_counter()
        pool.shared.drain()
        taken = time.perf_counter() - start
        expert_pool.wait_fills()
        return taken, time.perf_counter() - start

    burst([8, 9, 10, 11], 4)
    burst([8, 9, 10, 11], 0)
    leaving = pool.owner.tolist()[4:]
    taken, done = burst([12, 13, 14, 15], 4)
    assert sorted(leaving) == [4, 5, 6, 7] and all(table[e] >= 0 for e in leaving)
    assert pool.valid.tolist()[4:] == [3, 3, 3, 3]
    assert taken < 0.5 * done, f"the filler took the 4 evictions in {taken * 1e3:.2f} ms of {done * 1e3:.2f} ms"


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


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("act,caps", [(cpu_experts.ACT_SWIGLU, (1.0, 1.0)), (cpu_experts.ACT_SITU, (4.0, 6.0))])
@pytest.mark.parametrize("mode", [cpu_experts.MODE_GGUF, cpu_experts.MODE_NVFP4])
def test_pool_gated_kernel_gives_the_cpu_hidden_values(act, caps, mode):
    """The pool's hidden values of the gated forms (seventy_expert_pool_gated: the exp and tanh of csrc/cpu/act_math.h
    on the GPU) are the CPU's (seventy_cpu_experts_gated_values), bit for bit: every finite FP16 gate value (mode 0)
    or random FP32 sums (mode 1), with a scale factor per pick."""
    import act_reference
    from test_cpu_experts import cpu_gated_values

    from seventy.ops._lib import lib
    from seventy.ops.kernels import _stream, check

    g, u, scale = act_reference.gated_inputs(mode, seed=act * 2 + mode)
    width = 512
    pairs = -(-g.size // width)
    pad = np.zeros(pairs * width - g.size, dtype=np.float32)
    g, u = np.concatenate((g, pad)), np.concatenate((u, pad))
    per_pick = np.ascontiguousarray(np.resize(scale, pairs * width)[::width], dtype=np.float32)
    want = cpu_gated_values(act, mode, caps, g, u, np.repeat(per_pick, width))
    dev = torch.device("cuda")
    gd, ud, sd = (torch.from_numpy(v).to(dev) for v in (g, u, per_pick))
    h = torch.full((pairs, width), float("nan"), dtype=torch.float16, device=dev)
    ids = torch.zeros(pairs, dtype=torch.int32, device=dev)
    check("expert_pool_gated", lib().seventy_expert_pool_gated(
        h.data_ptr(), gd.data_ptr(), ud.data_ptr(), width, width, 0, sd.data_ptr(), ids.data_ptr(), pairs, act, mode,
        caps[0], caps[1], None, _stream(gd)))
    got = h.cpu().numpy().view(np.uint16).reshape(-1)
    bad = np.flatnonzero(got != want)
    assert bad.size == 0, f"{bad.size} of {got.size} differ, first g={g[bad[0]]!r} u={u[bad[0]]!r}"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("kind,form", [("Q4_0", None), ("Q4_1", None), ("Q5_0", None), ("Q5_1", None), ("Q2_0", None),
                                       ("Q8_0", "Q8_0P"), ("Q6_K", "Q6_KP"), ("IQ4_NL", "IQ4_NLP"), ("Q2_0", "Q2_0P"),
                                       ("Q6_K", "Q6_KT")])
def test_pool_rows_read_every_form_of_the_cpu_store(kind, form):
    """The pool's down kernel on rows of every other form that the CPU store holds (GGUF rows of the types the pool
    lacked, the GPU's planar rows and the Q6_K tiles: test_cpu_experts.gpu_form) gives the CPU row kernel's bits of
    the GGUF rows, for 1, 3, 8 and 11 activation rows."""
    from types import SimpleNamespace

    from test_cpu_experts import gpu_form

    from seventy.ops import expert_pool, kernels

    dev = torch.device("cuda")
    n, k = 64, 512
    rows = random_rows(kind, n, k, seed=len(kind) + 17)
    stored = np.ascontiguousarray(gpu_form(rows, form) if form else rows)
    w = torch.from_numpy(stored).to(dev)
    f = form or kind
    for tokens in (1, 3, 8, 11):
        x = (torch.randn(tokens, k, generator=torch.Generator().manual_seed(tokens)) * 2.0).half()
        want = cpu_experts.dot(kind, rows, x.float())
        plan = kernels.moe_plan(torch.zeros(tokens, dtype=torch.int32, device=dev), 0, 1, 8)
        pool = SimpleNamespace(kinds=(f, f), row_bytes=(stored.shape[1], stored.shape[1]), latent=n, hidden=k,
                               ptr_down=torch.tensor([w.data_ptr()], dtype=torch.int64, device=dev),
                               ptr_up=None, table=torch.zeros(1, dtype=torch.int16, device=dev))
        out = torch.full((tokens, n), float("nan"), dtype=torch.float32, device=dev)
        expert_pool.ExpertPool.rows(pool, False, x.to(dev), plan, out, row_div=1, tokens=tokens)
        got = out.cpu().T.contiguous()
        assert same_bits(got, want), f"{f} tokens={tokens}: {int((got != want).sum())} of {got.numel()} differ"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("group", [16, 32])
def test_pool_rows_read_nvfp4_gemm_tiles(group):
    """The pool's down kernel on NVFP4 GEMM tiles (codes, then their scales; one scale per 16 or 32 values) with row
    factors and pick weights gives the CPU's bits: the 32-row products (cpu_experts.dot32) times the factor, times the
    weight."""
    from test_cpu_experts import nvfp4_gemm, nvfp4_gemm32

    from seventy.ops import expert_pool, kernels

    dev = torch.device("cuda")
    n, k = 64, 512
    gemm, _, _ = (nvfp4_gemm if group == 16 else nvfp4_gemm32)(n, k, seed=7, scale=0.05)
    form = "NVFP4G" if group == 16 else "NVFP4G32"
    codes, scales = gemm.wpk.reshape(-1), gemm.wsc.reshape(-1)
    buf = torch.cat((codes, scales)).to(dev)
    ptrs = torch.tensor([buf.data_ptr()], dtype=torch.int64, device=dev)
    alpha = torch.rand(1, n, generator=torch.Generator().manual_seed(2)) * 0.01
    for tokens in (1, 5):
        x = (torch.randn(tokens, k, generator=torch.Generator().manual_seed(tokens)) * 0.5).half()
        weight = torch.rand(tokens, generator=torch.Generator().manual_seed(3))
        sums = torch.cat([cpu_experts.dot32(form, gemm.wpk[t].numpy(), x.float(), gemm.wsc[t].numpy())
                          for t in range(n // 32)])
        want = (sums * alpha.T) * weight[None, :]
        plan = kernels.moe_plan(torch.zeros(tokens, dtype=torch.int32, device=dev), 0, 1, 8)
        out = torch.full((tokens, n), float("nan"), dtype=torch.float32, device=dev)
        expert_pool._rows(False, x.to(dev), plan, out, 1, k, n, form, k // 2, ptrs, 0, codes.numel(), k // group,
                          None, alpha.to(dev), weight.to(dev), tokens)
        got = out.cpu().T.contiguous()
        assert same_bits(got, want), f"{form} tokens={tokens}: {int((got != want).sum())} of {got.numel()} differ"


DIM, WIDTH = 512, 1024
GATED_CASES = {
    "swiglu-tiles": (cpu_experts.ACT_SWIGLU, 0, ("Q4_K", "Q4_K", "Q6_K"), ("Q4_KT", "Q4_KT", "Q6_KT"), False),
    "swiglu-planes": (cpu_experts.ACT_SWIGLU, 0, ("IQ2_XXS", "IQ2_XXS", "Q6_K"), ("IQ2_XXS", "IQ2_XXS", "Q6_KP"),
                      False),
    "swiglu-rows": (cpu_experts.ACT_SWIGLU, 0, ("Q8_0", "Q8_0", "Q5_1"), ("Q8_0P", "Q8_0P", "Q5_1"), False),
    "situ-fused-scaled": (cpu_experts.ACT_SITU, cpu_experts.FUSED_ROWS, ("Q4_K", "Q4_K", "Q5_0"),
                          ("Q4_KT", "Q4_KT", "Q5_0"), True),
    "swiglu-nvfp4": (cpu_experts.ACT_SWIGLU, cpu_experts.FUSED_ROWS, None, None, False),
    "situ-nvfp4-interleaved": (cpu_experts.ACT_SITU, cpu_experts.INTERLEAVED, None, None, False),
    "relu2-nvfp4g32": (cpu_experts.ACT_RELU2, 0, None, None, False),
}


def gated_layer(case: str, experts: int, slots: int, warm: list[int], top_k: int):
    """(CpuExpertLayer, ExpertPool) of a gated layer of GATED_CASES (all experts in the CPU store) on the GPU; the
    ACT_RELU2 case is the latent MoE of Mistral's MXFP4 checkpoint of Nano (NVFP4G32 tiles, clamp 16)."""
    from test_cpu_experts import gpu_form, nvfp4_gemm, nvfp4_gemm32

    from seventy.ops import expert_pool

    act, fused, kinds, forms, scaled = GATED_CASES[case]
    dev = torch.device("cuda")
    caps = (4.0, 6.0) if act == cpu_experts.ACT_SITU else (1.0, 1.0)
    hosted = list(range(experts))
    if kinds is None:
        relu2 = act == cpu_experts.ACT_RELU2
        mode = cpu_experts.MODE_NVFP4 if fused == cpu_experts.INTERLEAVED or relu2 else cpu_experts.MODE_GGUF
        form, rows1, clamp = ("NVFP4G32", WIDTH, 16.0) if relu2 else ("NVFP4G", 2 * WIDTH, 0.0)
        make = nvfp4_gemm32 if relu2 else nvfp4_gemm
        cpu = cpu_experts.CpuExpertLayer(form, form, experts, DIM, WIDTH, clamp, device=dev, top_k=top_k, act=act,
                                         gate_type=None if relu2 else form, fused=fused, caps=caps, pairs=True,
                                         mode=mode)
        alpha = {0: torch.empty(experts, rows1), 1: torch.empty(experts, DIM)}
        for e in hosted:
            w1, _, a1 = make(rows1, DIM, seed=10 + e, scale=0.05)
            w2, _, a2 = make(DIM, WIDTH, seed=20 + e, scale=0.05)
            cpu.load([e], w1.wpk.numpy()[None], w2.wpk.numpy()[None], None, w1.wsc.numpy()[None],
                     w2.wsc.numpy()[None])
            r1 = (torch.rand(1, rows1, generator=torch.Generator().manual_seed(e)) + 0.5) * a1
            r2 = (torch.rand(1, DIM, generator=torch.Generator().manual_seed(50 + e)) + 0.5) * a2
            cpu.set_alpha(0, [e], r1.numpy())
            cpu.set_alpha(1, [e], r2.numpy())
            alpha[0][e], alpha[1][e] = r1[0], r2[0]
        cpu.pin()
        gated = expert_pool.Gated(act, mode, fused, caps, {0: form, 1: form}, {r: a.to(dev) for r, a in alpha.items()},
                                  clamp=clamp)
        return cpu, expert_pool.ExpertPool(cpu, hosted, slots, (form, form), (0, 0), 0.0, dev, warm, gated=gated)
    cpu = cpu_experts.CpuExpertLayer(forms[1], forms[2], experts, DIM, WIDTH, 0.0, device=dev, top_k=top_k, act=act,
                                     gate_type=forms[0], fused=fused, caps=caps, pairs=True, scaled=scaled)
    for e in hosted:
        g = gpu_form(random_rows(kinds[0], WIDTH, DIM, 3 * e), forms[0])
        u = gpu_form(random_rows(kinds[1], WIDTH, DIM, 3 * e + 1), forms[1])
        d = gpu_form(random_rows(kinds[2], DIM, WIDTH, 3 * e + 2), forms[2])
        if fused:
            cpu.load([e], np.concatenate((g, u)), d)
        else:
            cpu.load([e], g, d, u)
    cpu.pin()
    regions = {0: forms[0], 1: forms[2]} if fused else {0: forms[0], 2: forms[1], 1: forms[2]}
    gated = expert_pool.Gated(act, cpu_experts.MODE_GGUF, fused, caps, regions)
    return cpu, expert_pool.ExpertPool(cpu, hosted, slots, (forms[1], forms[2]), (0, 0), 0.0, dev, warm, gated=gated)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("case", list(GATED_CASES))
def test_any_split_of_a_gated_layer_gives_the_cpu_bits(case):
    """The weighted output rows of a gated layer's step (SwiGLU and SiTU-GLU; GGUF rows, planes, tiles and NVFP4 GEMM
    tiles with row factors; gate and up rows in two regions, one after the other, or alternating; scale factors per
    pick) whose picks the GPU pool computes in part are the bits of the CPU computing all of them (CpuExpertLayer.run):
    one token, 5 tokens that share experts, and 20. Output and hidden buffers start as NaN."""
    act, fused, kinds, forms, scaled = GATED_CASES[case]
    experts, k = 8, 4
    dev = torch.device("cuda")
    for slots, warm in ((0, []), (3, [1, 4, 6]), (8, list(range(experts)))):
        cpu, pool = gated_layer(case, experts, slots, warm, k)
        for tokens in (1, 5, 20):
            gen = torch.Generator().manual_seed(tokens + slots)
            x = (torch.randn(tokens, DIM, generator=gen) * 0.5).half()
            ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
            weights = torch.rand(tokens, k, generator=gen)
            scales = torch.rand(tokens, k, generator=gen) * 2.0 + 0.25 if scaled else None
            want = cpu.run(x, ids, weights, scales)
            t = tokens
            cpu_ids = cpu.pick_ids(t, k)
            gids, pool_ids, plan = pool.classify(ids.reshape(-1).to(dev).contiguous(), cpu_ids, max_fills=0)
            sd = scales.to(dev) if scales is not None else None
            y_cpu = cpu.step_picks(x.to(dev), weights.to(dev), sd)
            y = torch.full((t * k, DIM), float("nan"), dtype=torch.float32, device=dev)
            pool.gated_rows(x.to(dev), plan, pool_ids, y, k, weights.reshape(-1).to(dev).contiguous(),
                            sd.reshape(-1).contiguous() if sd is not None else None, tokens=t)
            pool.merge(y, y_cpu, cpu_ids)
            torch.cuda.synchronize()
            on_gpu = int((pool_ids >= 0).sum())
            assert on_gpu == (0 if slots == 0 else int(sum(int(e) in warm for e in ids.reshape(-1))))
            assert same_bits(y.cpu(), want), \
                f"{case} slots {slots} tokens {tokens}: {int((y.cpu() != want).sum())} of {want.numel()} differ"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("clamp", [16.0, 0.0])
@pytest.mark.parametrize("mode", [cpu_experts.MODE_GGUF, cpu_experts.MODE_NVFP4])
def test_pool_relu2_kernel_gives_the_cpu_hidden_values(clamp, mode):
    """The pool's hidden values of the latent MoE (seventy_expert_pool_relu2: relu2_clamp of csrc/cpu/act_math.h on the
    GPU) are the CPU's (seventy_cpu_experts_hidden_values), bit for bit: every finite FP16 value and random FP32
    sums of up to 2^9."""
    import ctypes

    from seventy.ops._lib import lib
    from seventy.ops.kernels import _stream, check

    bits = np.arange(65536, dtype=np.uint16)
    halves = bits.view(np.float16)[np.isfinite(bits.view(np.float16))].astype(np.float32)
    rng = np.random.default_rng(5)
    wide = (rng.standard_normal(65536) * np.exp2(rng.integers(-12, 9, 65536))).astype(np.float32)
    v = np.ascontiguousarray(np.concatenate((halves, wide)))
    fn = cpu_experts._library().seventy_cpu_experts_hidden_values
    fn.argtypes = [ctypes.c_float, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    fn.restype = None
    width = 512
    pairs = -(-v.size // width)
    v = np.concatenate((v, np.zeros(pairs * width - v.size, dtype=np.float32)))
    want = np.empty(v.size, dtype=np.uint16)
    fn(clamp, mode, v.ctypes.data, v.size, want.ctypes.data)
    dev = torch.device("cuda")
    vd = torch.from_numpy(v).to(dev)
    h = torch.full((pairs, width), float("nan"), dtype=torch.float16, device=dev)
    ids = torch.zeros(pairs, dtype=torch.int32, device=dev)
    inv = float(np.float32(1.0) / np.float32(clamp)) if clamp > 0 else 0.0
    check("expert_pool_relu2", lib().seventy_expert_pool_relu2(h.data_ptr(), vd.data_ptr(), width, width,
                                                               ids.data_ptr(), pairs, clamp, inv, mode, None,
                                                               _stream(vd)))
    got = h.cpu().numpy().view(np.uint16).reshape(-1)
    bad = np.flatnonzero(got != want)
    assert bad.size == 0, f"{bad.size} of {got.size} differ, first v={v[bad[0]]!r}"


def test_a_new_plan_of_an_early_bank_copy_gives_each_expert_one_valid_copy():
    """moe.restage_plan: a bank copy made with the slots of one prompt step, planned again with the slots after
    decode steps. Each expert of the store is then at its bank position (which its old copy or a patch copy holds,
    no position twice), in a valid slot, or in host memory; the experts without a valid slot and without a copy (they
    left their slot, or stayed in host memory) take the bank positions of experts that now have a slot, while there
    are such positions."""
    from seventy.model import moe

    rng = np.random.default_rng(3)
    for case in range(200):
        experts = int(rng.integers(4, 40))
        resident = set(rng.choice(experts, int(rng.integers(0, experts // 2)), replace=False).tolist())
        order = np.array([e for e in rng.permutation(experts) if e not in resident], dtype=np.int64)
        slots = int(rng.integers(0, order.size + 1))

        def slotted() -> np.ndarray:
            held = np.full(experts, -1, dtype=np.int32)
            picked = rng.choice(order, int(rng.integers(0, slots + 1)), replace=False) if slots else []
            for s, e in enumerate(picked):
                held[e] = s
            return held

        old_held = slotted()
        capacity = int(rng.integers(0, order.size + 1))
        need = np.flatnonzero(old_held[order] < 0)
        old = np.full(experts, -3, dtype=np.int32)
        old[order[old_held[order] >= 0]] = -1
        old[order[need[:capacity]]] = np.arange(min(capacity, need.size))
        old[order[need[capacity:]]] = -2
        bank = {int(q): int(e) for e, q in enumerate(old) if q >= 0}
        held = slotted()
        pos, src, dst = moe.restage_plan(order, old, held)
        assert np.all(np.diff(src) > 0) if src.size else True
        for p, q in zip(src.tolist(), dst.tolist()):
            bank[q] = int(order[p])
        used = [int(q) for q in pos if q >= 0]
        assert len(used) == len(set(used)), case
        for e in range(experts):
            if e in resident:
                assert pos[e] == -3
            elif pos[e] >= 0:
                assert bank[int(pos[e])] == e, (case, e)
            elif pos[e] == -1:
                assert held[e] >= 0, (case, e)
            else:
                assert pos[e] == -2 and held[e] < 0, (case, e)
        want = [e for e in range(experts) if old[e] in (-1, -2) and held[e] < 0]
        spare = [e for e in range(experts) if old[e] >= 0 and held[e] >= 0]
        assert sum(pos[e] >= 0 for e in want) == min(len(want), len(spare)), case
    order = np.array([3, 0, 5, 1, 7, 2])
    old = np.array([1, 3, -1, 0, -3, 2, -3, -1], dtype=np.int32)
    held = np.array([-1, -1, 1, -1, -1, 0, -1, -1], dtype=np.int32)
    pos, src, dst = moe.restage_plan(order, old, held)
    assert pos.tolist() == [1, 3, -1, 0, -3, -1, -3, 2] and src.tolist() == [4] and dst.tolist() == [2]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_copy_runs_give_the_store_bytes_on_a_stream_and_on_the_default_stream():
    """seventy_copy_runs (the prefill stage copy of a pool layer: runs of experts of a page-locked store into a GPU
    bank, every array): the bank gets the store's bytes of each run at its bank positions, on a stream of its own
    (one batch copy where the driver has it) and on the legacy default stream (one copy per run and array)."""
    import ctypes

    from seventy import pinned
    from seventy.ops._lib import lib

    rng = np.random.default_rng(5)
    per, store, bank = [4096, 512, 2048, 256], 40, 24
    src = [pinned.empty((store * p,), torch.uint8) for p in per]
    for s in src:
        s.copy_(torch.from_numpy(rng.integers(0, 256, s.numel(), dtype=np.uint8)))
    take = np.sort(rng.choice(store, bank, replace=False))
    starts = np.concatenate(([0], np.flatnonzero(np.diff(take) != 1) + 1))
    count = np.diff(np.concatenate((starts, [take.size]))).astype(np.int64)
    first, at = take[starts].astype(np.int64), starts.astype(np.int64)
    assert first.size > 4
    for stream in (torch.cuda.Stream(), None):
        dst = [torch.zeros(bank * p, dtype=torch.uint8, device="cuda") for p in per]
        handle = stream.cuda_stream if stream is not None else 0
        err = lib().seventy_copy_runs(
            4, ctypes.cast((ctypes.c_void_p * 4)(*[d.data_ptr() for d in dst]), ctypes.c_void_p),
            ctypes.cast((ctypes.c_void_p * 4)(*[s.data_ptr() for s in src]), ctypes.c_void_p),
            ctypes.cast((ctypes.c_int64 * 4)(*per), ctypes.c_void_p), first.size, first.ctypes.data, at.ctypes.data,
            count.ctypes.data, handle)
        assert err == 0
        torch.cuda.synchronize()
        for a, p in enumerate(per):
            want = src[a].view(store, p)[torch.from_numpy(take)]
            assert torch.equal(dst[a].view(bank, p).cpu(), want), (stream is None, a)
