"""The host tier of the prefix cache: the scheduler's spills and fetches move the right data (checked on a model of
the cache that records which tokens each block row and state slot holds), and ModelCache copies blocks and slots to
the host and back."""

import pytest
import torch

from seventy.engine.sampling import SamplingParams
from seventy.engine.scheduler import Request, Scheduler, Status

BS = 16


class TokenCache:
    """KV blocks as lists of the tokens their rows hold, state slots as the tokens they have seen (a step from
    token 0 starts from an empty state, as the model's does). The GPU blocks and slots of the spills before a
    "spill_end" are in flight until their "spill_wait" (or a fetch, which waits for every spill): a copy or a step
    that writes one of them before that fails (the side stream may still read it)."""

    def __init__(self):
        self.blocks, self.slots, self.host_blocks, self.host_slots = {}, {}, {}, {}
        self.flight, self.pending = {}, set()

    def write(self, block=None, slot=None):
        busy = set().union(*self.flight.values()) if self.flight else set()
        assert block is None or ("b", block) not in busy, f"block {block} written during its spill"
        assert slot is None or ("s", slot) not in busy, f"slot {slot} written during its spill"

    def apply(self, copies):
        for kind, src, dst in copies:
            if kind == "spill_end":
                self.flight[src], self.pending = self.pending, set()
                continue
            if kind == "spill_wait":
                self.flight.pop(src, None)
                continue
            if kind in ("fetch", "fetch_slot"):
                self.flight.clear()
            if kind in ("block", "fetch"):
                for g in ([dst] if kind == "block" else dst):
                    self.write(block=g)
            if kind in ("slot", "fetch_slot"):
                self.write(slot=dst)
            if kind == "spill":
                self.pending.update(("b", g) for g in src)
            if kind == "spill_slot":
                self.pending.add(("s", src))
            if kind == "block":
                self.blocks[dst] = list(self.blocks[src])
            elif kind == "slot":
                self.slots[dst] = self.slots[src]
            elif kind == "spill":
                for g, h in zip(src, dst):
                    self.host_blocks[h] = list(self.blocks[g])
            elif kind == "fetch":
                for h, g in zip(src, dst):
                    self.blocks[g] = list(self.host_blocks[h])
            elif kind == "spill_slot":
                self.host_slots[dst] = self.slots[src]
            elif kind == "fetch_slot":
                self.slots[dst] = self.host_slots[src]

    def check_and_compute(self, r: Request, start: int, count: int):
        tokens = r.key_tokens
        assert start == 0 or self.slots.get(r.slot) == tuple(tokens[:start]), r.id
        for i in range(start):
            assert self.blocks[r.blocks[i // BS]][i % BS] == tokens[i], (r.id, i)
        for i in range(start, start + count):
            self.write(block=r.blocks[i // BS])
            self.blocks.setdefault(r.blocks[i // BS], [None] * BS)[i % BS] = tokens[i]
        self.write(slot=r.slot)
        self.slots[r.slot] = tuple(tokens[: start + count])


def step(s: Scheduler, cache: TokenCache, next_token=7):
    plan = s.schedule()
    cache.apply(plan.copies)
    for w in plan.decode + plan.prefill:
        r = w.request
        cache.check_and_compute(r, w.start, w.count)
        r.computed = w.start + w.count
        if r.computed == r.length:
            r.output.append(next_token)
            if len(r.output) >= r.params.max_tokens:
                s.finish(r, "length")
    return plan


def run(s, cache, requests, steps=400):
    computed = 0
    for r in requests:
        s.add(r)
    for _ in range(steps):
        if not s.has_work():
            break
        plan = step(s, cache)
        computed += sum(w.count for w in plan.prefill)
    assert all(r.status is Status.FINISHED for r in requests)
    return computed


def conversations(n, length, seed=0):
    g = torch.Generator().manual_seed(seed)
    first = [torch.randint(10, 5000, (length,), generator=g).tolist() for _ in range(n)]
    return first


def test_conversations_beyond_the_gpu_cache_come_back_from_the_host():
    """Six conversations of 600 tokens on a GPU cache that holds about two: with a host tier the second turns fetch
    their first turns from the host, compute only their new tokens, and every row they read holds its token."""
    def play(host_blocks, host_slots):
        s = Scheduler(num_blocks=100, block_size=BS, num_slots=6, max_model_len=4096, prefill_budget=4096,
                      max_running=2, cache_entries=4, host_blocks=host_blocks, host_slots=host_slots)
        cache = TokenCache()
        firsts = conversations(6, 600)
        reqs = [Request(f"a{i}", p, SamplingParams(max_tokens=3)) for i, p in enumerate(firsts)]
        total = run(s, cache, reqs)
        seconds = [Request(f"b{i}", r.tokens + [11, 12, 13, 14], SamplingParams(max_tokens=2))
                   for i, r in enumerate(reqs)]
        total += run(s, cache, seconds)
        return s, total

    plain, plain_total = play(0, 0)
    tiered, tiered_total = play(500, 16)
    assert plain.cache.host is None and tiered.cache.host is not None
    assert tiered.cache.host.stored >= 6 and tiered.cache.host.hits == 6
    assert tiered_total < plain_total - 6 * 590


def test_a_preempted_sequence_goes_on_from_the_host():
    s = Scheduler(num_blocks=80, block_size=BS, num_slots=4, max_model_len=4096, prefill_budget=4096,
                  max_running=2, cache_entries=2, host_blocks=200, host_slots=4)
    cache = TokenCache()
    g = torch.Generator().manual_seed(1)
    a = Request("a", torch.randint(10, 5000, (600,), generator=g).tolist(), SamplingParams(max_tokens=400))
    b = Request("b", torch.randint(10, 5000, (600,), generator=g).tolist(), SamplingParams(max_tokens=400))
    run(s, cache, [a, b], steps=2000)
    assert b.preemptions >= 1 and s.cache.host.hits >= 1


def test_a_full_host_tier_drops_its_oldest_entries():
    s = Scheduler(num_blocks=60, block_size=BS, num_slots=4, max_model_len=4096, prefill_budget=4096,
                  max_running=1, cache_entries=1, host_blocks=90, host_slots=2)
    cache = TokenCache()
    firsts = conversations(5, 500, seed=2)
    reqs = [Request(f"a{i}", p, SamplingParams(max_tokens=2)) for i, p in enumerate(firsts)]
    run(s, cache, reqs)
    host = s.cache.host
    assert len(host.entries) <= 2 and len(host.blocks.free) + sum(len(e.host_blocks) for e in host.entries) == 90
    again = Request("c", reqs[-1].tokens + [5], SamplingParams(max_tokens=1))
    run(s, cache, [again])
    assert again.status is Status.FINISHED


def test_a_spill_does_not_hold_back_the_step():
    """An entry that moves to the host tier while no block is short (the cache keeps too many entries) is copied on
    the side stream ("spill_end") and no step waits for that copy; its GPU blocks and slot stay held. The first pass
    that needs them gives them back and waits for the copy ("spill_wait") before its step."""
    s = Scheduler(num_blocks=420, block_size=BS, num_slots=12, max_model_len=8192, prefill_budget=4096,
                  max_running=2, cache_entries=2, host_blocks=400, host_slots=6)
    cache = TokenCache()
    for i in range(3):
        r = Request(f"p{i}", list(range(10_000 * (i + 1), 10_000 * (i + 1) + 1000)), SamplingParams(max_tokens=1))
        s.add(r)
        while r.status is not Status.FINISHED:
            step(s, cache)
    assert s.cache.host.spills and s.cache.host.held
    held = list(s.cache.host.held.values())[0][0]
    assert not set(held) & set(s.blocks.free)
    small = Request("small", list(range(90_000, 90_100)), SamplingParams(max_tokens=2))
    s.add(small)
    plan = step(s, cache)
    kinds = [c[0] for c in plan.copies]
    assert "spill_end" in kinds and "spill_wait" not in kinds, kinds
    while small.status is not Status.FINISHED:
        step(s, cache)
    big = Request("big", list(range(200_000, 200_000 + 16 * 400)), SamplingParams(max_tokens=1))
    s.add(big)
    before, waits = set(s.cache.host.held), set()
    while big.status is not Status.FINISHED:
        waits |= {c[1] for c in step(s, cache).copies if c[0] == "spill_wait"}
    assert before and before <= waits


def test_host_tier_size_splits_the_memory_over_ranks_slots_and_blocks(monkeypatch):
    from seventy import memory

    gib = 2**30
    assert memory.host_tier(0, True, 1, 1 << 20, 64 << 20, 10**6) == (0, 0)
    assert memory.host_tier(8, False, 1, 1 << 20, 64 << 20, 10**6) == (0, 0)
    blocks, slots = memory.host_tier(8, True, 2, 1 << 20, 64 << 20, 10**6)
    assert slots == int(4 * gib * memory.HOST_SLOT_SHARE) // (64 << 20)
    assert blocks == (4 * gib - slots * (64 << 20)) // (1 << 20)
    assert memory.host_tier(8, True, 2, 1 << 20, 64 << 20, 100) == (100, slots)
    monkeypatch.setattr(memory, "available_host_bytes", lambda: 40 * gib)
    assert memory.host_tier(None, True, 1, 1 << 20, 64 << 20, 10**6) == memory.host_tier(10, True, 1, 1 << 20,
                                                                                         64 << 20, 10**6)
    assert memory.host_tier(0.1, True, 1, 1 << 20, 64 << 20, 10**6) == (0, 0)


def _cache(device: str, kv_group: int, num_blocks: int):
    """A ModelCache of a small hybrid model (3 linear and 1 full attention layers), 3 slots."""
    from seventy.config import parse_config
    from seventy.engine.cache import ModelCache

    t = {"model_type": "qwen3_5_text", "attn_output_gate": True, "head_dim": 256, "hidden_act": "silu",
         "hidden_size": 256, "intermediate_size": 512, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
         "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32, "linear_num_key_heads": 2,
         "linear_num_value_heads": 4, "linear_value_head_dim": 32, "max_position_embeddings": 4096,
         "num_attention_heads": 4, "num_hidden_layers": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
         "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                             "mrope_section": [11, 11, 10], "mrope_interleaved": True},
         "vocab_size": 1000, "dtype": "bfloat16", "tie_word_embeddings": False}
    cfg = parse_config({"architectures": ["Qwen3_5ForCausalLM"], "text_config": t}).text
    cache = ModelCache(cfg, num_blocks=num_blocks, block_size=BS, num_slots=3, dtype=torch.float16, device=device,
                       kv_dtype=torch.int8 if device == "cuda" or kv_group else torch.float16, kv_group=kv_group)
    return cache


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("kv_group", [0, 32])
def test_model_cache_moves_blocks_and_slots_to_the_host_and_back(device, kv_group):
    """Spilled and fetched blocks and slots come back bit for bit, also with the BF16 group scales of int8g32."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    cache = _cache(device, kv_group, 12)
    g = torch.Generator(device="cpu").manual_seed(3)
    for t, _ in cache.block_tensors() + cache.slot_tensors():
        t.copy_((torch.randn(t.shape, generator=g) * 50).to(t.dtype))
    before = [t.clone() for t, _ in cache.block_tensors() + cache.slot_tensors()]
    cache.allocate_host(6, 2)
    cache.apply([("spill", [3, 7, 1], [4, 5, 0]), ("spill_slot", 2, 1), ("spill_end", 0, None),
                 ("spill_wait", 0, None)])
    for t, _ in cache.block_tensors() + cache.slot_tensors():
        t.zero_()
    cache.apply([("fetch", [4, 5, 0], [3, 7, 1]), ("fetch_slot", 1, 2)])
    if device == "cuda":
        torch.cuda.synchronize()
    for (t, d), b in zip(cache.block_tensors(), before):
        for i in (3, 7, 1):
            assert torch.equal(t.select(d, i), b.select(d, i))
        assert not t.select(d, 0).any()
    for (t, d), b in zip(cache.slot_tensors(), before[len(cache.block_tensors()):]):
        assert torch.equal(t.select(d, 2), b.select(d, 2)) and not t.select(d, 0).any()


@pytest.mark.model
@pytest.mark.gpu
def test_engine_second_turn_from_the_host_matches_the_gpu_hit(model_path):
    """A conversation's second turn gives the same tokens and log-probabilities when its first turn comes back from
    the host tier as when it is still on the GPU (the same data, the same steps)."""
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from seventy.engine.engine import Engine, EngineConfig

    eng = Engine(EngineConfig(model=str(model_path), max_num_seqs=2, max_model_len=8192, cache_entries=2,
                              host_cache_gib=2.0))
    try:
        g = torch.Generator().manual_seed(5)
        first = torch.randint(1000, 60000, (1500,), generator=g).tolist()
        params = SamplingParams(max_tokens=12, temperature=0.0, logprobs=1)

        def turn(prompt, rid):
            eng.add_request(prompt, params, request_id=rid)
            tokens, logprobs = [], []
            while eng.has_work():
                for out in eng.step():
                    if out.id == rid:
                        tokens += out.new_tokens
                        logprobs += [lp.logprob for lp in out.new_logprobs]
            return tokens, logprobs

        def second(rid):
            reply, _ = turn(first, rid + "-1")
            return turn(first + reply + [198, 151644, 872, 198], rid + "-2")

        on_gpu = second("gpu")
        host = eng.scheduler.cache.host
        assert host is not None and host.hits == 0
        eng.scheduler.cache.clear()
        host.clear()
        reply, _ = turn(first, "host-1")
        while eng.scheduler.cache.entries:
            eng.scheduler.cache.evict()
        from_host = turn(first + reply + [198, 151644, 872, 198], "host-2")
        assert host.hits == 1 and host.hit_tokens >= len(first)
        assert from_host[0] == on_gpu[0] and from_host[1] == on_gpu[1]
    finally:
        eng.close()


@pytest.mark.gpu
def test_a_spill_runs_beside_the_step_on_the_gpu():
    """The spills before "spill_end" run on a side stream (512 MiB of blocks): work queued on the current stream after
    them is done while the copy still runs, and after "spill_wait" the host holds the blocks bit for bit."""
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    n = 32768
    cache = _cache("cuda", 0, n)
    for t, _ in cache.block_tensors():
        t.random_(-100, 100)
    cache.allocate_host(n, 1)
    cache.apply([("spill", list(range(n)), list(range(n))), ("spill_end", 0, None)])
    done = torch.cuda.Event()
    done.record(torch.cuda.current_stream())
    done.synchronize()
    assert not cache._spilling[0].query()
    cache.apply([("spill_wait", 0, None)])
    torch.cuda.synchronize()
    for (t, d), h in zip(cache.block_tensors(), cache.host_block_data):
        assert torch.equal(t.movedim(d, 0)[:n].cpu(), h)


@pytest.mark.gpu
def test_a_spill_on_the_side_stream_takes_no_gpu_memory_past_its_staging_buffer():
    """The spill copies on the side stream gather every part of every block tensor through the one staging buffer,
    also the tensors whose block index is not their first dimension: during the spill the GPU holds no more new memory
    than that buffer and the block numbers."""
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from seventy.engine.cache import SPILL_STAGE_BYTES

    n = 4096
    cache = _cache("cuda", 0, n)
    assert any(d != 0 for _, d in cache.block_tensors())
    for t, _ in cache.block_tensors():
        t.random_(-100, 100)
    cache.allocate_host(n, 1)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    cache.apply([("spill", list(range(n)), list(range(n))), ("spill_end", 0, None)])
    cache.apply([("spill_wait", 0, None)])
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= SPILL_STAGE_BYTES + 8 * n
    for (t, d), h in zip(cache.block_tensors(), cache.host_block_data):
        assert torch.equal(t.movedim(d, 0)[:n].cpu(), h)


def test_a_document_on_the_host_keeps_one_copy_and_serves_another_question():
    """The entries of a long prompt that move to the host tier hold about one host copy of its KV blocks: each entry
    shares the host blocks of the whole blocks that it has in common with a host entry (HostTier.shared) and copies
    the rest; a checkpoint that leaves while a longer entry of its prompt holds its blocks on the GPU leaves without a
    copy. A second question goes on from the document's last checkpoint (its own use keeps it); after another
    document pushed them all to the host, a third question fetches them, computes at most the prefill budget,
    SNAPSHOT_MIN and its own tokens, and every row that it reads holds its token."""
    from seventy.engine.scheduler import SNAPSHOT_MIN

    s = Scheduler(num_blocks=420, block_size=BS, num_slots=1 + 12, max_model_len=8192, prefill_budget=256,
                  max_running=1, cache_entries=12, host_blocks=1000, host_slots=24, checkpoint_tokens=1024)
    cache = TokenCache()
    doc = list(range(10_000, 15_000))
    bound = 256 + SNAPSHOT_MIN + 47 + 2
    run(s, cache, [Request("a", [1, 2] + doc + list(range(500, 530)), SamplingParams(max_tokens=3))])
    assert run(s, cache, [Request("b", [1, 2] + doc + list(range(600, 647)), SamplingParams(max_tokens=3))]) <= bound
    run(s, cache, [Request("o", [3, 4] + list(range(20_000, 25_000)), SamplingParams(max_tokens=3))])
    mine = [e for e in s.cache.host.entries if e.tokens[:2] == [1, 2]]
    assert len(mine) >= 3 and not any(e.tokens[:2] == [1, 2] for e in s.cache.entries)
    used = {b for e in mine for b in e.host_blocks}
    assert len(used) <= -(-(len(doc) + 60) // BS) + len(mine)
    two = [1, 2] + doc + list(range(700, 747))
    assert run(s, cache, [Request("c", two, SamplingParams(max_tokens=2))]) <= bound


def test_the_exact_mode_shares_host_blocks_of_whole_prefill_steps_only():
    """With exact_reuse (grid: the prefill budget) a host entry shares only the blocks of rows that both entries
    computed in whole prefill steps from token 0: the last prompt row and the output rows of a finished request are
    decode rows, and a step's rows depend on its first row and its number of rows."""
    from seventy.engine.scheduler import CacheEntry, HostTier

    for grid, shared in ((64, 12), (0, 18)):
        host = HostTier(100, 4, BS, grid)
        a = CacheEntry(list(range(300)), list(range(19)), 0, 1, prompt_len=200)
        b = CacheEntry(list(range(300)) + [7] * 20, list(range(19)) + [50], 1, 2, snapshot=True)
        assert host.store(a) and host.store(b)
        ha, hb = host.entries[0].host_blocks, host.entries[1].host_blocks
        assert hb[:shared] == ha[:shared] and not set(hb[shared:]) & set(ha)
        assert host.spills[2] == ("spill", list(b.blocks[shared:]), hb[shared:])
