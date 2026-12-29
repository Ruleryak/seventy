from seventy.engine.sampling import SamplingParams
from seventy.engine.scheduler import Request, Scheduler, Status


def run_step(s: Scheduler, plan, next_token=7):
    for w in plan.decode + plan.prefill:
        r = w.request
        r.computed = w.start + w.count
        if r.computed == r.length:
            r.output.append(next_token)
            if len(r.output) >= r.params.max_tokens:
                s.finish(r, "length")


def test_prefill_is_chunked_then_decodes():
    s = Scheduler(num_blocks=64, block_size=16, num_slots=4, max_model_len=4096, prefill_budget=100)
    r = Request("a", list(range(250)), SamplingParams(max_tokens=3))
    s.add(r)
    counts = []
    for _ in range(3):
        plan = s.schedule()
        counts.append([w.count for w in plan.prefill])
        run_step(s, plan)
    assert counts == [[100], [100], [50]]
    assert r.output == [7]
    plan = s.schedule()
    assert [w.count for w in plan.decode] == [1] and not plan.prefill
    run_step(s, plan)
    run_step(s, s.schedule())
    assert r.status is Status.FINISHED and r.finish_reason == "length"
    assert len(s.blocks.free) == 64 and len(s.slots.free) == 4


def test_decode_batch_and_new_prefill_in_one_iteration():
    s = Scheduler(num_blocks=64, block_size=16, num_slots=4, max_model_len=4096, prefill_budget=64)
    a = Request("a", list(range(10)), SamplingParams(max_tokens=10))
    s.add(a)
    run_step(s, s.schedule())
    b = Request("b", list(range(30)), SamplingParams(max_tokens=10))
    s.add(b)
    plan = s.schedule()
    assert [w.request.id for w in plan.decode] == ["a"]
    assert [(w.request.id, w.count) for w in plan.prefill] == [("b", 30)]


def test_preemption_frees_newest_and_recomputes():
    s = Scheduler(num_blocks=6, block_size=16, num_slots=4, max_model_len=4096, prefill_budget=4096)
    a = Request("a", list(range(40)), SamplingParams(max_tokens=100))
    b = Request("b", list(range(40)), SamplingParams(max_tokens=100))
    s.add(a)
    s.add(b)
    run_step(s, s.schedule())
    assert len(a.blocks) == 3 and len(b.blocks) == 3 and not s.blocks.free
    for _ in range(10):
        run_step(s, s.schedule())
    assert b.preemptions >= 1 and b.status is Status.WAITING and b.computed == 0
    assert a.status is Status.RUNNING
    assert len(a.blocks) == -(-a.length // 16)


def test_abort_releases():
    s = Scheduler(num_blocks=8, block_size=16, num_slots=2, max_model_len=4096)
    r = Request("x", list(range(20)), SamplingParams())
    s.add(r)
    s.schedule()
    s.abort("x")
    assert r.finish_reason == "abort" and len(s.blocks.free) == 8 and len(s.slots.free) == 2


def finish_all(s, steps=50):
    for _ in range(steps):
        if not s.has_work():
            return
        run_step(s, s.schedule())


def test_prefix_cache_reuses_finished_sequence():
    s = Scheduler(num_blocks=64, block_size=16, num_slots=4, max_model_len=4096, max_running=2, cache_entries=2)
    a = Request("a", list(range(40)), SamplingParams(max_tokens=3))
    s.add(a)
    finish_all(s)
    assert len(s.cache.entries) == 1 and s.cache.entries[0].tokens == a.tokens[: a.computed]
    turn2 = a.tokens + [900, 901, 902]
    b = Request("b", turn2, SamplingParams(max_tokens=2))
    s.add(b)
    plan = s.schedule()
    assert b.computed == len(s.cache.entries[0].tokens)
    n = len(s.cache.entries[0].tokens)
    assert [w.count for w in plan.prefill] == [len(turn2) - n]
    kinds = sorted(c[0] for c in plan.copies)
    assert kinds == (["block", "slot"] if n % 16 else ["slot"])
    shared = s.cache.entries[0].blocks[: n // 16]
    assert b.blocks[: n // 16] == shared and all(s.blocks.refs[x] == 2 for x in shared)


def test_prompt_logprobs_skip_the_prefix_cache():
    """A request with prompt_logprobs computes its whole prompt (every row's logits) even when the prefix cache holds
    its start; the same prompt without them reuses the cache."""
    s = Scheduler(num_blocks=64, block_size=16, num_slots=4, max_model_len=4096, max_running=2, cache_entries=2)
    a = Request("a", list(range(40)), SamplingParams(max_tokens=3))
    s.add(a)
    finish_all(s)
    turn2 = a.tokens + [900, 901]
    b = Request("b", turn2, SamplingParams(max_tokens=1, prompt_logprobs=5))
    s.add(b)
    plan = s.schedule()
    assert b.computed == 0 and [(w.count, w.logits) for w in plan.prefill] == [(len(turn2), "all")]
    finish_all(s)
    c = Request("c", turn2, SamplingParams(max_tokens=1))
    s.add(c)
    s.schedule()
    assert c.computed > 0


def test_prefix_cache_evicts_before_preempting_and_frees_everything():
    s = Scheduler(num_blocks=8, block_size=16, num_slots=3, max_model_len=4096, max_running=2, cache_entries=1)
    a = Request("a", list(range(60)), SamplingParams(max_tokens=2))
    s.add(a)
    finish_all(s)
    assert len(s.cache.entries) == 1
    b = Request("b", [5] * 100, SamplingParams(max_tokens=2))
    s.add(b)
    finish_all(s)
    assert b.status is Status.FINISHED and b.preemptions == 0
    s.cache.clear()
    assert len(s.blocks.free) == 8 and len(s.slots.free) == 3 and all(x == 0 for x in s.blocks.refs)


def test_no_match_no_reuse():
    s = Scheduler(num_blocks=32, block_size=16, num_slots=3, max_model_len=4096, max_running=2, cache_entries=1)
    s.add(Request("a", list(range(30)), SamplingParams(max_tokens=1)))
    finish_all(s)
    b = Request("b", [7] + list(range(30)), SamplingParams(max_tokens=1))
    s.add(b)
    plan = s.schedule()
    assert not plan.copies and plan.prefill[0].start == 0


def test_request_image_rows_rope_and_cache_key():
    import numpy as np

    from seventy import multimodal as mm

    pad = 248056
    grids = [(1, 4, 6)]
    img = mm.ImageInput(np.zeros((64, 96, 3), np.uint8), grids[0], "ab" * 32)
    ids, info = mm.expand_prompt([1, 2, pad, 3, 4], [img], pad, 2)
    r = Request("r", ids, SamplingParams(), images=info, cache_key=info.cache_key(ids))
    assert info.spans == [(2, 6)] and len(ids) == 10
    assert r.image_rows(0, 4) == [(2, 0, 0, 2)]
    assert r.image_rows(4, 6) == [(0, 0, 2, 4)]
    assert r.image_rows(8, 2) == []
    assert r.rope_delta == info.delta == int(info.positions.max()) + 1 - 10
    assert r.rope(0, 3) == [list(map(int, a)) for a in info.positions[:, :3]]
    r.output = [7, 8]
    assert r.rope(10, 2) == info.delta
    tail = r.rope(9, 2)
    assert tail[0] == [int(info.positions[0, 9]), 10 + info.delta] and tail[0] == tail[1] == tail[2]
    assert r.key_tokens[:2] == [1, 2] and r.key_tokens[2] < 0 and r.key_tokens[-2:] == [7, 8]
    plain = Request("p", [1, 2, 3], SamplingParams())
    assert plain.rope(0, 3) == 0 and plain.image_rows(0, 3) == [] and plain.key_tokens == [1, 2, 3]


def run_to_end(s, r):
    while r.status is not Status.FINISHED:
        run_step(s, s.schedule())


def test_prompt_snapshot_lets_the_same_prompt_compute_one_token():
    s = Scheduler(num_blocks=400, block_size=16, num_slots=6, max_model_len=8192, prefill_budget=4096, cache_entries=4)
    prompt = list(range(1000, 1900))
    a = Request("a", prompt, SamplingParams(max_tokens=1))
    s.add(a)
    plan = s.schedule()
    assert [w.count for w in plan.prefill] == [899]
    run_step(s, plan)
    plan = s.schedule()
    assert plan.copies and plan.copies[0][0] == "slot"
    assert [w.count for w in plan.decode] == [1]
    run_step(s, plan)
    assert a.status is Status.FINISHED
    assert sorted((len(e.tokens), e.snapshot) for e in s.cache.entries) == [(899, True), (900, False)]
    b = Request("b", list(prompt), SamplingParams(max_tokens=1))
    s.add(b)
    plan = s.schedule()
    assert b.computed == 899 and s.cache.hit_tokens == 899
    assert [w.count for w in plan.decode + plan.prefill] == [1]
    run_step(s, plan)
    run_to_end(s, b)
    assert len(s.cache.entries) == 2
    short = Request("c", list(range(100)), SamplingParams(max_tokens=1))
    s.add(short)
    run_to_end(s, short)
    assert not any(e.snapshot and len(e.tokens) == 99 for e in s.cache.entries)


def test_eviction_keeps_the_newest_turn_of_each_conversation():
    s = Scheduler(num_blocks=2000, block_size=16, num_slots=8, max_model_len=8192, prefill_budget=4096, cache_entries=3)
    conv = {}
    for name, base in (("x", 10_000), ("y", 20_000), ("z", 30_000)):
        r = Request(name, list(range(base, base + 600)), SamplingParams(max_tokens=3))
        s.add(r)
        run_to_end(s, r)
        conv[name] = r.tokens[: r.computed]
    finals = [e for e in s.cache.entries if not e.snapshot]
    assert len(s.cache.entries) == 3 and len(finals) >= 2
    nxt = Request("x2", conv["x"] + [7, 7, 5, 5], SamplingParams(max_tokens=3))
    s.add(nxt)
    run_step(s, s.schedule())
    assert nxt.computed > 600
    run_to_end(s, nxt)
    old_x = [e for e in s.cache.entries if e.tokens == conv["x"]]
    assert not old_x or old_x[0].superseded
    assert any(len(e.tokens) > len(conv["x"]) for e in s.cache.entries)
    free_blocks = len(s.blocks.free)
    s.cache.clear()
    assert len(s.slots.free) == 8 and len(s.blocks.free) == 2000 and free_blocks < 2000


def test_identical_prompts_hit_under_slot_pressure():
    """The sweep pattern: send prompts once (1 token), then again; every second send must reuse all but one token,
    with the cache full of older entries."""
    s = Scheduler(num_blocks=20000, block_size=16, num_slots=12, max_model_len=65536, prefill_budget=4096,
                  max_running=4, cache_entries=8)
    base = 0
    for round_size in (1, 4, 4, 1):
        prompts = [list(range(base + i * 5000, base + i * 5000 + 2000 + 37 * i)) for i in range(round_size)]
        base += 100_000
        for p in prompts:
            r = Request(f"w{base}{len(p)}", p, SamplingParams(max_tokens=1))
            s.add(r)
            run_to_end(s, r)
        before = s.cache.hit_tokens
        hot = [Request(f"h{base}{len(p)}", list(p), SamplingParams(max_tokens=5)) for p in prompts]
        for r in hot:
            s.add(r)
        while any(r.status is not Status.FINISHED for r in hot):
            run_step(s, s.schedule())
        assert s.cache.hit_tokens - before == sum(len(p) - 1 for p in prompts), round_size
    assert len(s.cache.entries) <= 8


def test_sweep_runs_that_ask_other_tasks_on_the_same_code_reuse_their_prompts():
    """The pattern of bench/sweep.py: each stream's prompt is sent once (1 token); then, for 1 and 4 streams, run r
    asks task r on the same code: each stream's prompt is sent (1 token), then all streams together. Every request of
    the timed part must reuse all but one prompt token, with a KV cache of about five prompts, so that the pre-sends
    of a new task (whole prompts) evict. The runs of 1 stream match the branch snapshot before the task text; this
    must not make the entries of the other tasks spare, else the 4-stream run of task 1 loses the prompt snapshot
    that its pre-send reused just before (evicted before older entries) and computes the whole prompt again."""
    s = Scheduler(num_blocks=700, block_size=16, num_slots=8 + 24, max_model_len=8192, prefill_budget=4096,
                  max_running=8, cache_entries=24)
    ids = iter(range(1000))

    def prompt(stream: int, task: int) -> list[int]:
        code = list(range(10_000 * (stream + 1), 10_000 * (stream + 1) + 2000))
        return [1, 2, 3, 10 + stream] + code + [500 + 100 * task + k for k in range(25)] + [6, 7, 8]

    def run(prompts: list[list[int]], max_tokens: int) -> None:
        requests = [Request(f"r{next(ids)}", list(p), SamplingParams(max_tokens=max_tokens)) for p in prompts]
        for r in requests:
            s.add(r)
        while any(r.status is not Status.FINISHED for r in requests):
            run_step(s, s.schedule())

    for stream in range(4):
        run([prompt(stream, 0)], 1)
    for streams in (1, 4):
        for task in range(4):
            prompts = [prompt(j, task) for j in range(streams)]
            for p in prompts:
                run([p], 1)
            before = s.cache.hit_tokens
            run(prompts, 16)
            assert s.cache.hit_tokens - before == sum(len(p) - 1 for p in prompts), (streams, task)


def test_an_entry_that_a_gpu_entry_covers_leaves_without_a_host_copy():
    """An entry whose KV blocks another GPU entry holds up to at most SNAPSHOT_MIN tokens before its end leaves the
    GPU without a copy to the host tier: the copy (all of its blocks, before the next step) would save at most
    SNAPSHOT_MIN tokens of prefill. In the sweep pattern such a copy of a 512K-token prompt snapshot (3.8 GB on each
    GPU) ran before the first step of a timed run and held back every first token. An entry with a longer tail, a
    branch entry and an entry with blocks of its own still move to the host tier."""
    from seventy.engine.scheduler import SNAPSHOT_MIN, BlockAllocator, HostTier, PrefixCache, SlotAllocator

    blocks, slots, host = BlockAllocator(400), SlotAllocator(10), HostTier(400, 10, 16)
    cache = PrefixCache(blocks, slots, 8, host)
    doc = list(range(1000, 1000 + 16 * 40))
    fork = blocks.take(40)
    cache.add(doc, fork, slots.take(), snapshot=True, branch=True)
    for tail in (29, SNAPSHOT_MIN + 16):
        blocks.share(fork)
        own = blocks.take(-(-(len(doc) + tail) // 16) - len(fork))
        cache.add(doc + list(range(100_000 * tail, 100_000 * tail + tail)), fork + own, slots.take(), snapshot=True)
    cache.add(list(range(9000, 9700)), blocks.take(44), slots.take())
    order = sorted(cache.entries, key=lambda e: e.used)
    assert [len(e.tokens) - len(doc) for e in order] == [29, SNAPSHOT_MIN + 16, 0, 700 - len(doc)]
    assert cache.evict() and not host.spills and not host.entries
    assert cache.evict() and len(host.entries) == 1 and len(host.entries[0].tokens) == len(doc) + SNAPSHOT_MIN + 16
    assert cache.evict() and cache.evict() and len(host.entries) == 3 and not cache.entries


def test_a_cached_request_does_not_wait_for_a_long_cold_prefill():
    """A request whose prompt is in the prefix cache gets its first token in the step after it arrives while another
    request prefills a long cold prompt in chunks (it took the whole budget of every step before), and the long
    prompt's first token comes at most one step later than without it."""

    def run(cached_too: bool) -> tuple[int, int | None]:
        s = Scheduler(num_blocks=6000, block_size=16, num_slots=16, max_model_len=131072, prefill_budget=4096,
                      max_running=8, cache_entries=8)
        warm = Request("warm", list(range(1, 2001)), SamplingParams(max_tokens=1))
        s.add(warm)
        run_to_end(s, warm)
        cold = Request("cold", list(range(100_000, 100_000 + 16 * 4096)), SamplingParams(max_tokens=1))
        hot = Request("hot", list(range(1, 2001)), SamplingParams(max_tokens=1))
        s.add(cold)
        first = {}
        for n in range(1, 100):
            if n == 3 and cached_too:
                s.add(hot)
            run_step(s, s.schedule())
            for r in (cold, hot):
                if r.output and r.id not in first:
                    first[r.id] = n
            if cold.status is Status.FINISHED and (hot.status is Status.FINISHED or not cached_too):
                break
        return first["cold"], first.get("hot")

    alone, _ = run(False)
    cold, hot = run(True)
    assert hot == 3, hot
    assert cold <= alone + 1, (cold, alone)


def test_a_request_that_starts_beside_a_long_prefill_is_planned_once():
    """A short request that starts beside the last chunk of a long prompt (Scheduler._admit_short) gets one prefill
    work item in that step, not a second one from the loop over the running prompts: with two, its prompt was
    computed twice, the engine's prompt-token count (Engine.stats, /metrics prompt_tokens_total) counted it twice,
    and both items sampled a token from the same logits (the second token of the reply did not follow the first).
    Over the run, the prompt tokens of the plans (Plan.prompt_tokens, the engine's count) add up to the prompts: also
    the last token of the long prompt, which a decode row computes after the snapshot at the prompt's end."""
    s = Scheduler(num_blocks=6000, block_size=16, num_slots=16, max_model_len=131072, prefill_budget=4096,
                  max_running=8, cache_entries=8)
    long = Request("long", list(range(100_000, 100_000 + 4096 + 1000)), SamplingParams(max_tokens=2))
    short = Request("short", list(range(1, 301)), SamplingParams(max_tokens=4))
    s.add(long)
    computed = 0
    plan = s.schedule()
    computed += plan.prompt_tokens()
    run_step(s, plan)
    s.add(short)
    plan = s.schedule()
    assert sorted(w.request.id for w in plan.prefill) == ["long", "short"], [(w.request.id, w.start, w.count)
                                                                             for w in plan.prefill]
    computed += plan.prompt_tokens()
    run_step(s, plan)
    assert short.output == [7]
    for _ in range(10):
        plan = s.schedule()
        computed += plan.prompt_tokens()
        run_step(s, plan)
    assert short.status is Status.FINISHED and long.status is Status.FINISHED
    assert computed == len(long.prompt) + len(short.prompt), computed


def test_a_new_conversation_after_a_shared_system_prompt_leaves_the_others_entries_as_they_are():
    """Conversations that start with the same system prompt share a branch snapshot at its end. A new conversation
    matches only that branch snapshot: the entries of the other conversations are other ways on from it, not
    earlier states of the new request, so they do not become spare (spare entries leave before every other one). The
    final entry of a turn whose prompt the next turn holds still becomes spare (the next turn left inside its
    output)."""
    s = Scheduler(num_blocks=2000, block_size=16, num_slots=8 + 12, max_model_len=8192, prefill_budget=4096,
                  max_running=8, cache_entries=12)
    system = list(range(1000, 1700))
    turns = {}
    for name, base in (("a", 5000), ("b", 6000), ("c", 7000)):
        r = Request(name, system + list(range(base, base + 100)), SamplingParams(max_tokens=3))
        s.add(r)
        run_to_end(s, r)
        turns[name] = r
    branch = [e for e in s.cache.entries if e.branch]
    assert [len(e.tokens) for e in branch] == [len(system) - 1]
    others = [e for e in s.cache.entries if not e.branch and e.tokens[len(system)] in (5000, 6000)]
    assert len(others) == 4 and not any(e.spare for e in others)
    a = turns["a"]
    nxt = Request("a2", a.prompt + [9, 9, 9], SamplingParams(max_tokens=3))
    s.add(nxt)
    run_to_end(s, nxt)
    finals = [e for e in s.cache.entries if e.tokens[: len(a.prompt)] == a.prompt and len(e.tokens) > len(a.prompt)
              and e.tokens[len(a.prompt)] != 9]
    assert finals and all(e.diverged for e in finals)


def test_prompt_logprobs_rows_per_step_are_capped():
    """Requests with prompt_logprobs get FP32 logits for every prompt row: all of them together take at most
    PROMPT_LOGPROBS_CHUNK rows per step, and other requests keep the rest of the budget."""
    from seventy.engine.scheduler import PROMPT_LOGPROBS_CHUNK

    s = Scheduler(num_blocks=512, block_size=16, num_slots=4, max_model_len=8192, prefill_budget=4096)
    a = Request("a", list(range(1500)), SamplingParams(max_tokens=1, prompt_logprobs=1))
    b = Request("b", list(range(900)), SamplingParams(max_tokens=1, prompt_logprobs=1))
    c = Request("c", list(range(2000)), SamplingParams(max_tokens=1))
    for r in (a, b, c):
        s.add(r)
    steps = 0
    while not all(r.status is Status.FINISHED for r in (a, b, c)):
        plan = s.schedule()
        rows = sum(w.count for w in plan.prefill if w.logits == "all")
        assert rows <= PROMPT_LOGPROBS_CHUNK
        if steps == 0:
            assert [(w.request.id, w.count) for w in plan.prefill] == [("a", PROMPT_LOGPROBS_CHUNK), ("c", 2000)]
        run_step(s, plan)
        steps += 1
        assert steps < 20


def test_request_last_token_and_token_range_match_tokens():
    from seventy.engine.sampling import SamplingParams
    from seventy.engine.scheduler import Request

    r = Request("a", list(range(10)), SamplingParams(), 0.0)
    assert r.last_token == 9
    r.output = [100, 101, 102]
    assert r.last_token == 102
    for a in range(0, 14):
        for b in range(a, 14):
            assert r.token_range(a, b) == r.tokens[a:b]


def test_request_blocks_epoch_changes_only_on_new_list():
    from seventy.engine.sampling import SamplingParams
    from seventy.engine.scheduler import Request

    r = Request("a", [1, 2, 3], SamplingParams(), 0.0)
    e = r.blocks_epoch
    r.blocks += [5, 6]
    r.blocks.append(7)
    assert r.blocks_epoch == e
    r.blocks = [9]
    assert r.blocks_epoch == e + 1
    r.blocks = list(r.blocks)
    assert r.blocks_epoch == e + 2


def test_spec_graph_table_updates_track_appends_and_replacements():
    import types

    import numpy as np

    from seventy.engine.spec_graphs import SpecGraphs

    g = SpecGraphs.__new__(SpecGraphs)
    g.sent, g.slot_tables, g.slot_len, g.table_version = {}, {}, {}, 0
    g.cache = types.SimpleNamespace(scratch_block=0)
    peer = SpecGraphs.__new__(SpecGraphs)
    peer.sent, peer.slot_tables, peer.slot_len, peer.table_version = {}, {}, {}, 0
    peer.cache = g.cache

    seqs = {3: ("a", 1, list(range(10, 80))), 5: ("b", 1, list(range(200, 205)))}
    for step in range(40):
        if step == 17:
            seqs[3] = ("c", 1, [7, 8, 9])
        if step == 25:
            seqs[5] = ("b", 2, [1, 2])
        for slot, (rid, epoch, blocks) in seqs.items():
            if step % 3 == 0:
                blocks.append(1000 + step)
        rows = [{"slot": s, "table": b, "table_key": (rid, ep)} for s, (rid, ep, b) in seqs.items()]
        before = peer.table_version
        updates = g._table_updates(rows)
        peer._apply_tables(updates)
        assert peer.table_version == before + (1 if updates else 0)
        for s, (_, _, b) in seqs.items():
            assert peer.slot_tables[s][: peer.slot_len[s]].tolist() == b



def test_agent_turns_that_diverge_inside_the_output_keep_their_prompt_snapshots():
    """Agent clients send the next turn without the model's earlier thinking: it continues the previous prompt and
    diverges inside the previous output, so only the prompt snapshot matches. Eight conversations run at once with
    outputs of different lengths (fast conversations add entries while a slow one runs); every next turn must still
    find its previous prompt with the default three entries per stream."""
    import random

    for seed in range(3):
        rnd = random.Random(seed)
        s = Scheduler(num_blocks=60000, block_size=16, num_slots=8 + 24 + 1, max_model_len=65536, prefill_budget=8192,
                      max_running=8, cache_entries=24)
        prompts = {c: list(range(100_000 * (c + 1), 100_000 * (c + 1) + 700)) for c in range(8)}
        turn, active, previous, checked, misses = dict.fromkeys(range(8), 0), {}, {}, set(), 0

        def new_turn(c):
            p = prompts[c] + ([50_000 + 100 * c + turn[c]] * 40 if turn[c] else [])
            r = Request(f"{c}-{turn[c]}", p, SamplingParams(max_tokens=rnd.choice([3, 5, 40, 120])))
            s.add(r)
            active[c], previous[c], prompts[c] = r, len(prompts[c]), p

        for c in range(8):
            new_turn(c)
        while active:
            plan = s.schedule()
            for w in plan.prefill:
                c = int(w.request.id.split("-")[0])
                if w.request.id not in checked:
                    checked.add(w.request.id)
                    misses += turn[c] > 0 and w.start < previous[c] - 1
            run_step(s, plan)
            for c, r in list(active.items()):
                if r.status is Status.FINISHED:
                    turn[c] += 1
                    if turn[c] < 6:
                        new_turn(c)
                    else:
                        del active[c]
        assert misses == 0, (seed, misses)


def test_cache_salt_and_cache_prompt():
    """vLLM's cache_salt: a request reuses only the prefix-cache entries of requests with the same salt. llama.cpp's
    cache_prompt false: the request does not start from the cache (its own entry is still stored)."""
    s = Scheduler(num_blocks=128, block_size=16, num_slots=4, max_model_len=4096, max_running=2, cache_entries=8)
    a = Request("a", list(range(40)), SamplingParams(max_tokens=3, cache_salt="u1"))
    s.add(a)
    finish_all(s)
    turn2 = a.tokens + [900, 901]
    for rid, salt, hit in (("b", "", False), ("c", "u2", False), ("d", "u1", True)):
        r = Request(rid, list(turn2), SamplingParams(max_tokens=2, cache_salt=salt))
        s.add(r)
        s.schedule()
        assert (r.computed > 0) == hit, rid
        finish_all(s)
    turn3 = turn2 + [7, 7, 902]
    r = Request("e", list(turn3), SamplingParams(max_tokens=2, cache_prompt=False))
    s.add(r)
    s.schedule()
    assert r.computed == 0
    finish_all(s)
    assert any(list(e.tokens[: len(turn3)]) == turn3 for e in s.cache.entries)
    r = Request("f", list(turn3) + [903], SamplingParams(max_tokens=2))
    s.add(r)
    s.schedule()
    assert r.computed > len(turn2)


def _prefill_chunks(single: bool) -> list[list[tuple[str, int, int]]]:
    """(request, start, count) of the prefill steps of three prompts that arrive together, budget 100."""
    s = Scheduler(num_blocks=64, block_size=16, num_slots=4, max_model_len=4096, prefill_budget=100,
                  single_prefill=single)
    for name, n in (("a", 30), ("b", 150), ("c", 40)):
        s.add(Request(name, list(range(n)), SamplingParams(max_tokens=2)))
    steps = []
    for _ in range(6):
        plan = s.schedule()
        if plan.prefill:
            steps.append([(w.request.id, w.start, w.count) for w in plan.prefill])
        run_step(s, plan)
    return steps


def test_single_prefill_takes_one_prompt_per_step_in_its_own_chunks():
    """With single_prefill (the row-invariant mode) each prefill step holds one request, and its chunks start at
    multiples of the budget, as when the request is alone; by default the prompts share steps and the budget, and a
    prompt that fits in SHORT_SHARE of the budget (c, 40 of 100) starts before b goes on with its chunks."""
    assert _prefill_chunks(False) == [[("a", 0, 30), ("b", 0, 70)], [("c", 0, 40), ("b", 70, 60)], [("b", 130, 20)]]
    assert _prefill_chunks(True) == [[("a", 0, 30)], [("b", 0, 100)], [("b", 100, 50)], [("c", 0, 40)]]


def _bounded_evict(monkeypatch, calls: int = 1000) -> None:
    """PrefixCache.evict raises after `calls` calls: a loop that never ends fails the test instead of hanging it."""
    from seventy.engine.scheduler import PrefixCache

    real, count = PrefixCache.evict, [0]

    def evict(self, checkpoint=None):
        count[0] += 1
        assert count[0] <= calls, "evict() called again and again: a loop that does not end"
        return real(self, checkpoint)

    monkeypatch.setattr(PrefixCache, "evict", evict)


def test_a_finish_beside_two_new_snapshots_in_a_full_cache_ends(monkeypatch):
    """Two prompts reach their prompt snapshots in the same step and fill a cache of two entries; a third request
    finishes in that step. Its entry cannot evict the new snapshots (PrefixCache.fresh): the step must still end.
    Inkling 2 Mini with DFlash2 on one GPU (4 streams, 2 saved prompt states) stopped its steps for good this way,
    with /health answering and the engine at full CPU. Every block and slot comes back at the end."""
    _bounded_evict(monkeypatch)
    s = Scheduler(num_blocks=512, block_size=16, num_slots=6, max_model_len=8192, prefill_budget=4096,
                  max_running=4, cache_entries=2)
    a = Request("a", list(range(600)), SamplingParams(max_tokens=50))
    b = Request("b", list(range(1000, 1600)), SamplingParams(max_tokens=50))
    c = Request("c", list(range(5000, 5010)), SamplingParams(max_tokens=2))
    for r in (a, b, c):
        s.add(r)
    run_step(s, s.schedule())
    plan = s.schedule()
    assert sorted(w.request.id for w in plan.decode) == ["a", "b", "c"] and len(s.cache.entries) == 2
    run_step(s, plan)
    assert c.status is Status.FINISHED
    finish_all(s, steps=200)
    assert not s.has_work()
    s.cache.clear()
    assert len(s.blocks.free) == 512 and len(s.slots.free) == 6


def test_a_third_snapshot_in_one_pass_waits_for_room(monkeypatch):
    """Three prompts reach their prompt snapshots in the same pass, with free slots but a cache of two entries:
    the third snapshot is not made (the two new ones stay), and the pass ends."""
    _bounded_evict(monkeypatch)
    s = Scheduler(num_blocks=512, block_size=16, num_slots=6, max_model_len=8192, prefill_budget=4096,
                  max_running=3, cache_entries=2)
    reqs = [Request(n, list(range(i * 1000, i * 1000 + 600)), SamplingParams(max_tokens=4))
            for i, n in enumerate("abc")]
    for r in reqs:
        s.add(r)
    run_step(s, s.schedule())
    plan = s.schedule()
    assert len(plan.decode) == 3 and len(s.cache.entries) == 2
    assert sum(1 for c in plan.copies if c[0] == "slot") == 2


def test_prompts_that_fill_the_kv_cache_inside_their_prompts_preempt_the_newest():
    """a stops at its branch point (an earlier prompt shares its first 700 tokens) and b takes the rest of the
    budget; then the KV cache holds both partial prompts and neither next chunk fits. Nothing would finish, so
    nothing would free blocks: the newest (b) is preempted, a goes on, and both finish."""
    s = Scheduler(num_blocks=230, block_size=16, num_slots=8, max_model_len=8192, prefill_budget=2048,
                  cache_entries=4)
    base = list(range(10000, 10700))
    e = Request("e", base + list(range(20000, 20010)), SamplingParams(max_tokens=1))
    s.add(e)
    finish_all(s)
    a = Request("a", base + list(range(30000, 31800)), SamplingParams(max_tokens=4))
    b = Request("b", list(range(40000, 42900)), SamplingParams(max_tokens=4))
    s.add(a)
    s.add(b)
    plan = s.schedule()
    assert [(w.request.id, w.count) for w in plan.prefill] == [("a", 699), ("b", 1349)]
    run_step(s, plan)
    plan = s.schedule()
    assert plan.prefill and b.preemptions == 1
    run_step(s, plan)
    finish_all(s, steps=100)
    assert a.status is Status.FINISHED and b.status is Status.FINISHED
    assert len(a.output) == 4 and len(b.output) == 4


def test_drafts_that_go_past_the_kv_cache_are_dropped():
    """A sequence whose drafts would need more tokens than the whole KV cache holds verifies no drafts in that step
    (as at the context limit) instead of preempting itself again and again."""
    s = Scheduler(num_blocks=4, block_size=16, num_slots=2, max_model_len=4096, prefill_budget=4096)
    r = Request("a", list(range(60)), SamplingParams(max_tokens=100))
    s.add(r)
    run_step(s, s.schedule())
    r.draft = [1, 2, 3, 4, 5, 6, 7]
    plan = s.schedule()
    assert [(w.request.id, w.count) for w in plan.decode] == [("a", 1)] and not r.draft and r.preemptions == 0


def test_a_sequence_stops_before_it_outgrows_the_kv_cache():
    """With a KV cache shorter than the context limit (a small cache warns at the start), a sequence stops with
    "length" when its next step would need more tokens than the whole cache holds, instead of waiting forever."""
    from types import SimpleNamespace

    from seventy.engine.engine import Engine

    s = Scheduler(num_blocks=4, block_size=16, num_slots=2, max_model_len=4096)
    engine = SimpleNamespace(config=SimpleNamespace(max_model_len=4096), scheduler=s, eos=())
    r = Request("a", list(range(60)), SamplingParams(max_tokens=100))
    r.output = [7] * 4
    assert Engine._stop_reason(engine, r, 7) is None
    r.output.append(7)
    assert Engine._stop_reason(engine, r, 7) == "length"


def _holders(s: Scheduler) -> list[str]:
    """The running requests whose computed tokens end inside one of their images (the engine keeps its embeddings)."""
    return [r.id for r in s.running if r.images is not None
            and any(off < r.computed < off + n for off, n in r.images.spans)]


def test_at_most_one_sequence_holds_an_image_across_steps():
    """The activation reserve counts the images inside a prompt step's chunks, one held from the step before and one
    held after it (memory.pending_image_bytes). a's chunk ends inside its image (prompt log probabilities: 512 rows
    a step) and b would end inside its own with the rest of the budget: b's chunk stops before its image instead,
    in every step, and both prompts finish."""
    from types import SimpleNamespace

    s = Scheduler(num_blocks=512, block_size=16, num_slots=4, max_model_len=8192, prefill_budget=2048)
    a = Request("a", list(range(1500)), SamplingParams(max_tokens=2, prompt_logprobs=1))
    b = Request("b", list(range(5000, 8000)), SamplingParams(max_tokens=2))
    a.images = SimpleNamespace(spans=[(300, 400)], delta=0)
    b.images = SimpleNamespace(spans=[(1000, 1000)], delta=0)
    s.add(a)
    s.add(b)
    plan = s.schedule()
    assert [(w.request.id, w.start, w.count) for w in plan.prefill] == [("a", 0, 512), ("b", 0, 1000)]
    for _ in range(40):
        run_step(s, plan)
        assert len(_holders(s)) <= 1
        if not s.has_work():
            break
        plan = s.schedule()
    assert a.status is Status.FINISHED and b.status is Status.FINISHED


def test_a_plan_names_the_requests_it_preempted():
    """The engine gives back the image embeddings of preempted requests (Plan.preempted): they start again."""
    s = Scheduler(num_blocks=6, block_size=16, num_slots=4, max_model_len=4096, prefill_budget=4096)
    a = Request("a", list(range(40)), SamplingParams(max_tokens=100))
    b = Request("b", list(range(40)), SamplingParams(max_tokens=100))
    s.add(a)
    s.add(b)
    run_step(s, s.schedule())
    named = []
    for _ in range(10):
        plan = s.schedule()
        named += [r.id for r in plan.preempted]
        run_step(s, plan)
    assert named and set(named) == {"b"} and len(named) == b.preemptions


def _image_request(rid: str, lead: int, images: list[tuple[int, int]], tail: int, params: SamplingParams) -> Request:
    """A request whose prompt holds images of the given (tag, tokens): 9 text tokens, then each image between a start
    and an end token with 8 text tokens after it, then `tail` text tokens. Its cache key gives each image's tokens a
    negative tag (as PromptImages.cache_key: the same tag is the same image)."""
    from types import SimpleNamespace

    ids, key, spans = [], [], []
    ids += [lead + i for i in range(9)]
    for j, (tag, n) in enumerate(images):
        ids.append(900)
        spans.append((len(ids), n))
        ids += [901] * n
        ids += [902] + [lead + 20 + 8 * j + i for i in range(8)]
    ids += [lead + 90 + i for i in range(tail)]
    key = list(ids)
    for (off, n), (tag, _) in zip(spans, images):
        key[off : off + n] = [tag] * n
    r = Request(rid, ids, params, images=SimpleNamespace(spans=spans, delta=0), cache_key=key)
    return r


class _ImageLedger:
    """The engine's image embeddings (Engine._encode_images, _release_images) beside a scheduler: a step encodes each
    image that its chunks reach and keeps it until the request's computed tokens pass it; an abort, a preemption and
    a finish give a request's images back. most: the most image tokens held at one step's forward."""

    def __init__(self):
        self.held: dict[tuple[str, int], int] = {}
        self.most = 0

    def step(self, s: Scheduler, plan) -> None:
        for r in plan.preempted:
            self.drop(r)
        for w in plan.prefill:
            r = w.request
            for i, (off, n) in enumerate(r.images.spans if r.images is not None else []):
                if off < w.start + w.count and w.start < off + n:
                    self.held[r.id, i] = n
        self.most = max(self.most, sum(self.held.values()))
        run_step(s, plan)
        for w in plan.prefill:
            r = w.request
            for i, (off, n) in enumerate(r.images.spans if r.images is not None else []):
                if r.status is Status.FINISHED or r.computed >= off + n:
                    self.held.pop((r.id, i), None)

    def drop(self, r: Request) -> None:
        for k in [k for k in self.held if k[0] == r.id]:
            del self.held[k]


def test_a_step_holds_no_more_image_tokens_than_the_reserve_counts():
    """The activation reserve counts a prompt step's image embeddings as prefill_budget + 2 x image_rows tokens
    (memory.pending_image_bytes). x stops inside its image (an abort) and the same prompt comes again three times,
    in the step where the holder a's 512-row chunk goes from its first image into its second, beside a text prompt c.
    A request that resumed inside its image would encode the whole image for its last rows: five images in that step
    (on Qwen4-35B-A3B NVFP4: 167 MiB above the reserve's activation term). No cache entry ends inside an image, so the
    step holds at most the counted images, and every request finishes."""
    budget, n = 2048, 4096
    s = Scheduler(num_blocks=4096, block_size=16, num_slots=8, max_model_len=32768, prefill_budget=budget,
                  cache_entries=8)
    ledger = _ImageLedger()

    def go(plan):
        ledger.step(s, plan)

    x = _image_request("x", 1000, [(-5, n)], 30, SamplingParams(max_tokens=2))
    s.add(x)
    go(s.schedule())
    go(s.schedule())
    assert 10 < x.computed < 10 + n
    s.abort("x")
    ledger.drop(x)
    a = _image_request("a", 2000, [(-6, n), (-7, n)], 20, SamplingParams(max_tokens=2, prompt_logprobs=1))
    s.add(a)
    while a.computed + 512 <= 10 + n:
        go(s.schedule())
    assert a.computed < 10 + n < a.computed + 512
    again = [_image_request(f"r{i}", 1000, [(-5, n)], 30, SamplingParams(max_tokens=2)) for i in range(3)]
    for r in again:
        r.prompt = list(x.prompt)
        s.add(r)
    s.add(Request("c", [5] * 2000, SamplingParams(max_tokens=2)))
    for _ in range(200):
        if not s.has_work():
            break
        go(s.schedule())
    assert not s.has_work() and ledger.most <= budget + 2 * n, ledger.most
    for e in s.cache.entries:
        for r in (x, a, *again):
            if r.key_tokens[: len(e.tokens)] == e.tokens:
                assert not any(off < len(e.tokens) < off + k for off, k in r.images.spans), (r.id, len(e.tokens))


def test_snapshots_and_preemptions_inside_an_image_keep_no_entry():
    """A grid snapshot of the row-invariant mode (exact_reuse: the prompt's last grid point, 1,024) inside an image
    and a preemption inside an image (with the host tier) make no cache entry: the request goes on, or starts again
    from its prompt."""
    s = Scheduler(num_blocks=512, block_size=16, num_slots=4, max_model_len=4096, prefill_budget=512,
                  cache_entries=4, single_prefill=True, exact_reuse=True)
    r = _image_request("g", 3000, [(-8, 1100)], 300, SamplingParams(max_tokens=1))
    s.add(r)
    finish_all(s, steps=20)
    assert r.status is Status.FINISHED and 10 < 1024 < 1110
    assert all(not 10 < len(e.tokens) < 1110 for e in s.cache.entries), [len(e.tokens) for e in s.cache.entries]
    s = Scheduler(num_blocks=512, block_size=16, num_slots=4, max_model_len=4096, prefill_budget=512,
                  cache_entries=4, host_blocks=512, host_slots=4)
    p = _image_request("p", 4000, [(-9, 1000)], 300, SamplingParams(max_tokens=1))
    s.add(p)
    run_step(s, s.schedule())
    assert 10 < p.computed < 1010
    s._preempt(p)
    assert p.computed == 0 and not s.cache.entries and not s.cache.host.entries
    finish_all(s, steps=20)
    assert p.status is Status.FINISHED


def _ask(s: Scheduler, rid: str, prompt: list[int]) -> tuple[int, list[int]]:
    """Run one request to its end alone: (the prompt tokens that its prefill steps computed, their first rows)."""
    r = Request(rid, list(prompt), SamplingParams(max_tokens=2))
    s.add(r)
    computed, starts = 0, []
    while r.status is not Status.FINISHED:
        plan = s.schedule()
        for w in plan.prefill:
            computed += w.count
            starts.append(w.start)
        run_step(s, plan)
    return computed, starts


def test_a_second_question_on_a_cached_document_computes_only_the_tokens_after_a_checkpoint():
    """A second, different question after a cached document matched no entry (each entry is the state after all of
    its tokens) and computed the whole prompt again: about 4 minutes for a 1M-token document on Qwen4-35B-A3B. With
    checkpoint_tokens the first prompt keeps its state at each multiple of it and at the start of its last prefill
    chunk: a question after the same document computes at most the prefill budget, SNAPSHOT_MIN and its own tokens;
    a prompt that leaves the document in its middle computes at most checkpoint_tokens of it. The checkpoints add no
    prefill step to the cold prompt (its steps end at multiples of the budget anyway)."""
    from seventy.engine.scheduler import SNAPSHOT_MIN

    budget, every = 256, 1024
    doc = list(range(10_000, 16_000))
    one = [1, 2, 3] + doc + list(range(500, 540)) + [6, 7]
    two = [1, 2, 3] + doc + list(range(700, 747)) + [6, 7]
    part = [1, 2, 3] + doc[:3500] + list(range(900, 960))

    def make(checkpoints: bool) -> Scheduler:
        return Scheduler(num_blocks=4000, block_size=16, num_slots=4 + 12 + 6, max_model_len=16384,
                         prefill_budget=budget, max_running=4, cache_entries=12,
                         checkpoint_tokens=every if checkpoints else 0, checkpoint_slots=6)

    plain, with_points = make(False), make(True)
    cold_plain, starts_plain = _ask(plain, "a", one)
    cold, starts = _ask(with_points, "a", one)
    assert cold == cold_plain == len(one) - 1 and starts == starts_plain
    assert _ask(plain, "b", two)[0] == len(two) - 1
    assert _ask(with_points, "b", two)[0] <= budget + SNAPSHOT_MIN + 47 + 2
    assert _ask(with_points, "c", part)[0] <= every + 60
    points = sorted(len(e.tokens) for e in with_points.cache.entries if e.checkpoint)
    assert points[:5] == [1024, 2048, 3072, 4096, 5376] and len(points) <= 8


def test_the_snapshot_keys_of_a_prefill_step_are_host_work_of_the_step_before_and_change_no_entry():
    """The step whose prompt chunk ends at a snapshot point (a checkpoint, the prompt snapshot) carries the key of
    that snapshot as host work (Plan.host_work), which the engine does while the GPU computes the step: the next pass
    then takes the key that was made, not a new copy of up to 1M tokens between two steps (6.6 ms at 1M tokens, GPU
    idle time on models that wait for the GPU inside their forward pass). Without the host work, the pass makes the
    key itself: both ways keep the same entries."""
    from seventy.engine import scheduler as sched

    def make() -> Scheduler:
        return Scheduler(num_blocks=4000, block_size=16, num_slots=2 + 6 + 4, max_model_len=16384,
                         prefill_budget=256, max_running=2, cache_entries=6, checkpoint_tokens=1024,
                         checkpoint_slots=4)

    prompt = [1, 2, 3] + list(range(10_000, 15_000))
    runs = {}
    for work in (True, False):
        s = make()
        r = Request("a", list(prompt), SamplingParams(max_tokens=2))
        s.add(r)
        made, built = [], []
        key_range = sched.Request.key_range
        while r.status is not Status.FINISHED:
            sched.Request.key_range = lambda self, end, f=key_range: built.append(end) or f(self, end)
            try:
                plan = s.schedule()
            finally:
                sched.Request.key_range = key_range
            if work:
                for w in plan.host_work:
                    w()
                if r.prepared_key is not None:
                    made.append(r.prepared_key[1])
            run_step(s, plan)
        entries = sorted((list(e.tokens), list(e.blocks), e.checkpoint) for e in s.cache.entries)
        runs[work] = entries
        if work:
            assert made and built == []
            kept = [e.tokens for e in s.cache.entries if any(e.tokens is m for m in made)]
            assert len(kept) == len([e for e in s.cache.entries if e.snapshot])
    assert runs[True] == runs[False]
    assert sum(1 for _, _, ck in runs[True] if ck) == 4


def test_checkpoints_and_the_other_entries_keep_slots_of_their_own():
    """The checkpoints of long prompts have state slots of their own (checkpoint_slots): a checkpoint takes the place
    of another checkpoint only (the least recently used; a prompt's last checkpoints stay longest), another entry the
    place of another entry only. So the prompt snapshots and final entries of two documents stay (the same prompt
    again computes one token), and the newer document's checkpoints replace the older one's."""
    s = Scheduler(num_blocks=6000, block_size=16, num_slots=2 + 5 + 3, max_model_len=16384, prefill_budget=256,
                  max_running=2, cache_entries=5, checkpoint_tokens=512, checkpoint_slots=3)
    docs = [[1, 2] + list(range(10_000 * k, 10_000 * k + 3000)) for k in (1, 2)]
    _ask(s, "d0", docs[0])
    assert sorted((len(e.tokens), e.checkpoint) for e in s.cache.entries) == [
        (1024, True), (1536, True), (2304, True), (3001, False), (3003, False)]
    _ask(s, "d1", docs[1])
    kept = sorted((e.tokens[2] // 10_000, len(e.tokens), e.checkpoint) for e in s.cache.entries)
    assert kept == [(1, 3001, False), (1, 3003, False), (2, 1024, True), (2, 1536, True), (2, 2304, True),
                    (2, 3001, False), (2, 3003, False)]
    assert _ask(s, "again", docs[0])[0] == 1


def test_a_full_prefix_cache_still_gives_a_new_document_its_checkpoints():
    """When the other requests' entries fill the prefix cache, a new long document still keeps its checkpoints (in
    their own slots), so a second question after it computes at most the prefill budget, SNAPSHOT_MIN and its own
    tokens. In the room of the entries, a cache full of recent entries left the document none, and a second question
    after a 1M-token document on Qwen4-35B-A3B computed the whole document again (230 s)."""
    from seventy.engine.scheduler import SNAPSHOT_MIN

    s = Scheduler(num_blocks=6000, block_size=16, num_slots=1 + 4 + 4, max_model_len=16384, prefill_budget=256,
                  max_running=1, cache_entries=4, checkpoint_tokens=1024, checkpoint_slots=4)
    for k in range(4):
        _ask(s, f"o{k}", [5, k] + list(range(20_000 + 1000 * k, 20_700 + 1000 * k)))
    assert len(s.cache.entries) == 4 and not any(e.checkpoint for e in s.cache.entries)
    doc = list(range(10_000, 15_000))
    _ask(s, "a", [1, 2] + doc + list(range(500, 540)))
    assert sorted(len(e.tokens) for e in s.cache.entries if e.checkpoint) == [1024, 2048, 3072, 4352]
    assert _ask(s, "b", [1, 2] + doc + list(range(700, 747)))[0] <= 256 + SNAPSHOT_MIN + 47


def test_the_memory_model_counts_the_checkpoints_that_the_scheduler_keeps():
    """memory.checkpoint_points (which sizes the checkpoint slots, memory.checkpoint_slots) gives the positions of
    the checkpoints that a cold prompt keeps, in both modes, for prompts below, at and above the first tail, with
    the tail threshold at the spacing and below it."""
    from seventy import memory

    for exact in (False, True):
        for every, tail in ((1024, 0), (2048, 1024)):
            for n in (600, 1500, 1800, 2100, 3001, 4610, 5000):
                s = Scheduler(num_blocks=6000, block_size=16, num_slots=1 + 12 + 12, max_model_len=16384,
                              prefill_budget=256, max_running=1, cache_entries=12, single_prefill=exact,
                              exact_reuse=exact, checkpoint_tokens=every, checkpoint_slots=12, checkpoint_tail=tail)
                _ask(s, "p", [1, 2] + list(range(10_000, 10_000 + n - 2)))
                kept = sorted(len(e.tokens) for e in s.cache.entries if e.checkpoint)
                assert kept == memory.checkpoint_points(n, every, 256, exact, tail), (exact, every, n, kept)


def test_one_checkpoint_slot_keeps_the_tail_for_another_question():
    """With one checkpoint slot (the 2 % cap of memory.checkpoint_slots on a small KV cache) the spacing is the whole
    context, so a prompt keeps only its tail checkpoint, which needs a prompt of checkpoint_tail tokens: another
    question after the cached document computes at most the prefill budget, SNAPSHOT_MIN and its own tokens, and the
    next document's tail takes the slot."""
    from seventy.engine.scheduler import SNAPSHOT_MIN

    s = Scheduler(num_blocks=6000, block_size=16, num_slots=1 + 4 + 1, max_model_len=16384, prefill_budget=256,
                  max_running=1, cache_entries=4, checkpoint_tokens=16384, checkpoint_slots=1, checkpoint_tail=1024)
    doc = list(range(10_000, 15_000))
    _ask(s, "a", [1, 2] + doc + list(range(500, 540)))
    assert [len(e.tokens) for e in s.cache.entries if e.checkpoint] == [4352]
    assert _ask(s, "b", [1, 2] + doc + list(range(700, 747)))[0] <= 256 + SNAPSHOT_MIN + 47
    _ask(s, "c", [3, 4] + list(range(20_000, 23_000)))
    assert [(e.tokens[0], len(e.tokens)) for e in s.cache.entries if e.checkpoint] == [(3, 2304)]


def test_checkpoints_in_the_exact_mode_are_grid_points_that_a_fork_reuses():
    """With exact_reuse a request reuses only entries that hold the rows it computes itself from token 0: the
    checkpoints are multiples of the prefill budget (grid points), so a prompt that leaves a cached document in its
    middle reuses the last checkpoint before that point, and its prefill steps start on the grid."""
    s = Scheduler(num_blocks=4000, block_size=16, num_slots=1 + 12 + 6, max_model_len=16384, prefill_budget=256,
                  max_running=1, cache_entries=12, single_prefill=True, exact_reuse=True, checkpoint_tokens=1024,
                  checkpoint_slots=6)
    doc = list(range(10_000, 16_000))
    _ask(s, "a", [1, 2, 3] + doc + list(range(500, 540)))
    part = [1, 2, 3] + doc[:3500] + list(range(900, 960))
    computed, starts = _ask(s, "b", part)
    assert computed == len(part) - 1 - 3072 and starts[0] == 3072
    assert all(x % 256 == 0 for x in starts)


def test_a_checkpoint_inside_an_image_moves_to_the_end_of_the_image():
    """A multiple of checkpoint_tokens inside an image would end a prefill step inside it, where no entry is kept
    (_ends_in_image): the checkpoint goes to the end of the image instead."""
    s = Scheduler(num_blocks=2000, block_size=16, num_slots=1 + 8 + 4, max_model_len=8192, prefill_budget=256,
                  max_running=1, cache_entries=8, checkpoint_tokens=512, checkpoint_slots=4)
    r = _image_request("i", 100, [(-5, 300), (-6, 900)], 1500, SamplingParams(max_tokens=2))
    s.add(r)
    run_to_end(s, r)
    image_end = r.images.spans[1][0] + r.images.spans[1][1]
    points = sorted(len(e.tokens) for e in s.cache.entries if e.checkpoint)
    assert r.images.spans[1][0] < 512 < image_end == 1220 and points == [1220, 2048]


def test_a_key_range_is_the_start_of_the_key():
    """Request.key_range(n) (the key of a snapshot or entry, built without the whole key) equals key_tokens[:n] for a
    plain prompt, a salted one, one with images (cache_key), one with a LoRA adapter stack (lora_key), with and
    without a salt, and with output tokens, at every cut."""
    plain = Request("p", list(range(100, 140)), SamplingParams(max_tokens=4))
    salted = Request("s", list(range(100, 140)), SamplingParams(max_tokens=4, cache_salt="tenant"))
    imaged = Request("i", list(range(100, 140)), SamplingParams(max_tokens=4, cache_salt="tenant"))
    imaged.cache_key = [-7] * 10 + list(range(110, 140))
    adapted = Request("a", list(range(100, 140)), SamplingParams(max_tokens=4, lora_key="x:1.0"))
    both = Request("b", list(range(100, 140)), SamplingParams(max_tokens=4, cache_salt="tenant", lora_key="x:1.0"))
    for r in (plain, salted, imaged, adapted, both):
        r.output = [7, 8, 9]
        for n in (0, 1, 5, 39, 40, 41, 43, 50):
            assert r.key_range(n) == r.key_tokens[:n], (r.id, n)


def test_mtp_draft_passes_get_blocks_of_their_own():
    """With an MTP drafter, whose passes write keys and values up to draft_reach positions past a step's rows, the
    prefill that ends a prompt and every decode or verify step hold blocks for those positions too (up to the context
    limit): no draft pass of a sequence uses the scratch block that every sequence shares."""
    for reach, blocks in ((0, (2, 3, 3)), (2, (3, 4, 3))):
        s = Scheduler(num_blocks=64, block_size=16, num_slots=4, max_model_len=4096, draft_reach=reach)
        r = Request("a", list(range(32)), SamplingParams(max_tokens=100))
        s.add(r)
        plan = s.schedule()
        assert [w.count for w in plan.prefill] == [32] and len(r.blocks) == blocks[0]
        s.finish(r, "stop")
        r = Request("b", list(range(44)), SamplingParams(max_tokens=100))
        s.add(r)
        run_step(s, s.schedule())
        r.draft = [1, 2, 3]
        plan = s.schedule()
        assert [(w.start, w.count) for w in plan.decode] == [(44, 4)] and len(r.blocks) == blocks[1]
        s.finish(r, "stop")
        s.max_model_len = 48
        r = Request("c", list(range(44)), SamplingParams(max_tokens=100))
        s.add(r)
        run_step(s, s.schedule())
        r.draft = [1, 2, 3]
        plan = s.schedule()
        assert [(w.start, w.count) for w in plan.decode] == [(44, 4)] and len(r.blocks) == blocks[2]
