"""Branch snapshots of the prefix cache (seventy.engine.scheduler): a prompt that shares a long start with an entry
but goes on differently inside its prompt keeps a snapshot one token before the end of the common start, so that the
next prompt with that start computes only its own rest. The checks run the scheduler on the model of the cache of
test_host_cache (every row and state that a step reads must hold its tokens)."""

import random
import types

from test_host_cache import BS, TokenCache, step

from seventy.engine.sampling import SamplingParams
from seventy.engine.scheduler import SNAPSHOT_MIN, Request, Scheduler, Status, Work, common_prefix


def send(s: Scheduler, cache: TokenCache, requests: list[Request], add: bool = True) -> tuple[int, list]:
    """Run the requests to their end (add: give them to the scheduler first). Returns the prompt tokens that the
    steps computed and the plans."""
    if add:
        for r in requests:
            s.add(r)
    computed, plans = 0, []
    while any(r.status is not Status.FINISHED for r in requests):
        plan = step(s, cache)
        plans.append(plan)
        for w in plan.decode + plan.prefill:
            computed += max(0, min(w.start + w.count, len(w.request.prompt)) - w.start)
    return computed, plans


def document(seed: int, length: int) -> list[int]:
    rnd = random.Random(seed)
    return [rnd.randrange(10, 50_000) for _ in range(length)]


def test_common_prefix_matches_a_plain_scan():
    rnd = random.Random(0)
    for _ in range(300):
        n = rnd.choice([0, 1, 5, 255, 256, 257, 1000, 5000])
        a = [rnd.randrange(3) for _ in range(n)]
        b = list(a)
        if b and rnd.random() < 0.7:
            b[rnd.randrange(len(b))] = 9
        b = b[: rnd.randrange(len(b) + 1)] if rnd.random() < 0.3 else b + [1] * rnd.randrange(3)
        limit = rnd.choice([n, n + 5, rnd.randrange(n + 1)])
        plain = 0
        while plain < min(len(a), len(b), limit) and a[plain] == b[plain]:
            plain += 1
        assert common_prefix(a, b, limit) == plain


def test_a_second_question_on_the_same_document_keeps_a_branch_and_the_third_reuses_it():
    s = Scheduler(num_blocks=800, block_size=BS, num_slots=8, max_model_len=8192, prefill_budget=4096,
                  cache_entries=6)
    cache = TokenCache()
    doc = document(1, 2000)
    questions = [[60_000 + 100 * q + i for i in range(30)] + [3, 4] for q in range(3)]
    first = Request("q0", doc + questions[0], SamplingParams(max_tokens=2))
    send(s, cache, [first])
    assert not any(e.branch for e in s.cache.entries)
    second = Request("q1", doc + questions[1], SamplingParams(max_tokens=2))
    s.add(second)
    plan = step(s, cache)
    assert second.branch == len(doc) - 1 and [w.count for w in plan.prefill] == [len(doc) - 1]
    computed, _ = send(s, cache, [second], add=False)
    assert computed + len(doc) - 1 == len(second.prompt)
    branches = [e for e in s.cache.entries if e.branch]
    assert [len(e.tokens) for e in branches] == [len(doc) - 1] and branches[0].snapshot
    third = Request("q2", doc + questions[2], SamplingParams(max_tokens=2))
    computed, _ = send(s, cache, [third])
    assert computed == len(questions[2]) + 1
    assert not branches[0].spare and any(e is branches[0] for e in s.cache.entries)


def test_turns_of_a_conversation_and_short_common_starts_make_no_branch():
    s = Scheduler(num_blocks=2000, block_size=BS, num_slots=8, max_model_len=16384, prefill_budget=4096,
                  cache_entries=6)
    cache = TokenCache()
    prompt = document(2, 900)
    for turn in range(4):
        r = Request(f"t{turn}", prompt, SamplingParams(max_tokens=30))
        send(s, cache, [r])
        prompt = prompt + [70_000 + turn] * 3 + r.output[5:] + [80_000 + turn] * 40
    other = Request("o", prompt[: SNAPSHOT_MIN - 100] + [5] * 600, SamplingParams(max_tokens=2))
    send(s, cache, [other])
    assert not any(e.branch for e in s.cache.entries)


def test_the_sweep_pattern_computes_each_document_at_most_twice():
    """bench/sweep.py (method 3) at a small scale: 8 documents, each sent with task 0, then for 1, 4 and 8 streams
    four runs of the first N documents, each run with its own task at the end: a warm-up send of 1 token each, then
    all N together. The KV cache holds about 12 documents, the GPU keeps 24 entries and the host tier 3 documents.
    Without branch snapshots each warm-up with a new task computes its whole document again (44 of them); with
    them, a document is computed again once, at its first new task, and every timed send computes one token."""
    length = 1200
    s = Scheduler(num_blocks=12 * (length + 80) // BS, block_size=BS, num_slots=32, max_model_len=8192,
                  prefill_budget=4096, max_running=8, cache_entries=24, host_blocks=3 * (length + 80) // BS,
                  host_slots=144)
    cache = TokenCache()
    docs = [[1, 2, 100 + j] + document(10 + j, length) for j in range(8)]
    tasks = [[60_000 + 100 * t + i for i in range(25 + 5 * t)] + [3, 4, 5] for t in range(4)]
    ids = iter(range(10**6))

    def prompts(n: int, task: int, tokens: int) -> list[Request]:
        return [Request(str(next(ids)), docs[j] + tasks[task], SamplingParams(max_tokens=tokens)) for j in range(n)]

    warm_total = 0
    for r in prompts(8, 0, 1):
        send(s, cache, [r])
    for n in (1, 4, 8):
        for run in range(4):
            warm = sum(send(s, cache, [r])[0] for r in prompts(n, run, 1))
            warm_total += warm
            timed, _ = send(s, cache, prompts(n, run, 20))
            assert timed == n, (n, run, timed)
            if run >= 2:
                assert warm <= n * 50, (n, run, warm)
    assert warm_total <= 8 * length + 200 * 3 * 13, warm_total
    assert len(s.cache.entries) <= 24


def test_the_drafter_ring_gets_the_rows_before_the_branch_point():
    from seventy.engine.engine import Engine

    written = []
    fake = types.SimpleNamespace(runner=types.SimpleNamespace(mtp=False, context=lambda rows, pos, slots:
                                                              written.extend(pos)),
                                 drafter=types.SimpleNamespace(cfg=types.SimpleNamespace(window=100)))
    r = Request("r", list(range(5000)), SamplingParams(max_tokens=1))
    r.slot, r.branch = 0, 3000
    Engine._prefill_context(fake, [Work(r, 2800, 400, "none"), Work(r, 4800, 200, "last")])
    assert written == list(range(2900, 3000)) + list(range(4900, 5000))
    written.clear()
    r.branch = None
    Engine._prefill_context(fake, [Work(r, 2800, 400, "none")])
    assert written == []


def test_a_prefill_step_writes_the_same_drafter_rows_for_any_end_of_its_sequence():
    """The rows of a prefill step's drafter context depend on the step alone: the step [0, 999) of a prompt of 1,000
    tokens (prompt snapshot at 999), of 1,041 tokens and of a request with its branch point at 999 writes the same
    rows, the step's last window rows, so that a request that resumes from the snapshot of one gets the bits of a cold
    request of another (the drafter's products give a row other bits in a call of other rows). A grid point (exact
    reuse) keeps the window before it like a branch point."""
    from seventy.engine.engine import Engine

    written = []
    fake = types.SimpleNamespace(runner=types.SimpleNamespace(mtp=False, context=lambda rows, pos, slots:
                                                              written.append(list(pos))),
                                 drafter=types.SimpleNamespace(cfg=types.SimpleNamespace(window=100)))
    for length, branch in ((1000, None), (1041, None), (1041, 999)):
        r = Request("r", list(range(length)), SamplingParams(max_tokens=1))
        r.slot, r.branch = 0, branch
        Engine._prefill_context(fake, [Work(r, 0, 999, "none")])
    assert written == [list(range(899, 999))] * 3
    written.clear()
    r = Request("g", list(range(5000)), SamplingParams(max_tokens=1))
    r.slot, r.grid_point = 0, 3000
    Engine._prefill_context(fake, [Work(r, 2000, 1000, "none")])
    assert written == [list(range(2900, 3000))]


def test_a_branch_entry_keeps_its_flag_in_the_host_tier():
    s = Scheduler(num_blocks=400, block_size=BS, num_slots=6, max_model_len=8192, prefill_budget=4096,
                  cache_entries=2, host_blocks=600, host_slots=8)
    cache = TokenCache()
    doc = document(3, 1500)
    for q in range(2):
        send(s, cache, [Request(f"q{q}", doc + [60_000 + q] * 20, SamplingParams(max_tokens=2))])
    for q in range(2, 5):
        send(s, cache, [Request(f"x{q}", document(20 + q, 700), SamplingParams(max_tokens=2))])
    host_branches = [e for e in s.cache.host.entries if e.branch]
    assert [len(e.tokens) for e in host_branches] == [len(doc) - 1]
    again = Request("q9", doc + [60_009] * 20, SamplingParams(max_tokens=2))
    computed, _ = send(s, cache, [again])
    assert computed == 21 and s.cache.host.hits >= 1
