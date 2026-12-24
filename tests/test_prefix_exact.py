"""The row-invariant mode with the prefix cache (seventy.engine.scheduler, exact_reuse): a request gets the same bits
whatever the cache holds. The bits of a prompt row depend on the prefill step that computed it (its first row and
its number of rows) and on the rows before it; decode and verify rows of the mode do not depend on their step. The
checks run the scheduler on a model of the cache whose rows hold a hash of that history, and compare the rows of a
request with those of the same request in a scheduler with an empty cache."""

import random

import pytest
from test_host_cache import BS

from seventy.engine.sampling import SamplingParams
from seventy.engine.scheduler import Request, Scheduler, Status

BUDGET = 512


class HistoryCache:
    """KV blocks whose rows hold the history hash of their token, state slots that hold the hash of the last row
    they have seen. A prefill row's hash takes its step's first row and row count; a decode row's hash does not."""

    def __init__(self):
        self.blocks, self.slots, self.host_blocks, self.host_slots = {}, {}, {}, {}
        self.rows: dict[str, list[int]] = {}

    def apply(self, copies):
        for kind, src, dst in copies:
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

    def row(self, r: Request, i: int) -> int:
        return self.blocks[r.blocks[i // BS]][i % BS]

    def compute(self, r: Request, start: int, count: int, prefill: bool):
        tokens = r.key_tokens
        h = 0
        if start:
            h = self.slots[r.slot]
            assert h == self.row(r, start - 1), (r.id, start)
        shape = ("prefill", start, count) if prefill else ("decode",)
        for i in range(start, start + count):
            h = hash((h, tokens[i]) + shape)
            self.blocks.setdefault(r.blocks[i // BS], [None] * BS)[i % BS] = h
        self.slots[r.slot] = h
        self.rows[r.id] = [self.row(r, i) for i in range(start + count)]


def step(s: Scheduler, cache: HistoryCache):
    plan = s.schedule()
    cache.apply(plan.copies)
    for w in getattr(plan, "replay", []):
        cache.compute(w.request, w.start, w.count, False)
        w.request.computed = w.start + w.count
    for works, prefill in ((plan.decode, False), (plan.prefill, True)):
        for w in works:
            r = w.request
            cache.compute(r, w.start, w.count, prefill)
            r.computed = w.start + w.count
            if r.computed == r.length:
                r.output.append(7 + len(r.output))
                if len(r.output) >= r.params.max_tokens:
                    s.finish(r, "length")
    return plan


def run(s: Scheduler, cache: HistoryCache, requests: list[Request], stagger: bool = False):
    """Run the requests to their end: all given to the scheduler first, or (stagger) one more before each step."""
    pending = list(requests)
    if not stagger:
        for r in pending:
            s.add(r)
        pending = []
    for _ in range(2000):
        if pending:
            s.add(pending.pop(0))
        if not s.has_work() and not pending:
            break
        step(s, cache)
    assert all(r.status is Status.FINISHED for r in requests)


def scheduler(exact: bool = True, budget: int = BUDGET) -> Scheduler:
    return Scheduler(num_blocks=4000, block_size=BS, num_slots=16, max_model_len=16384, prefill_budget=budget,
                     cache_entries=12, single_prefill=exact, exact_reuse=exact)


def text(seed: int, n: int) -> list[int]:
    rnd = random.Random(seed)
    return [rnd.randrange(10, 50_000) for _ in range(n)]


DOC = text(1, 1800)


def alone(prompt: list[int], tokens: int = 12, budget: int = BUDGET) -> list[int]:
    """The rows of a request with this prompt in a scheduler with an empty cache."""
    s, cache = scheduler(budget=budget), HistoryCache()
    r = Request("y", list(prompt), SamplingParams(max_tokens=tokens))
    run(s, cache, [r])
    return cache.rows["y"]


def test_identical_requests_at_once_and_staggered_get_the_rows_of_one_request_alone():
    """N equal requests without a warm-up (all before the first step, or one more per step): the first computes the
    prompt, the others compute it too or start from its prompt snapshot; every one gets the rows of a request alone."""
    prompt = DOC + text(2, 40)
    want = alone(prompt)
    for stagger in (False, True):
        s, cache = scheduler(), HistoryCache()
        rs = [Request(f"r{i}", list(prompt), SamplingParams(max_tokens=12)) for i in range(8)]
        run(s, cache, rs, stagger=stagger)
        for r in rs:
            assert cache.rows[r.id] == want, (stagger, r.id)


@pytest.mark.parametrize("case", ["same-document", "next-turn", "same-prompt-after", "longer-prompt-after"])
def test_a_request_gets_the_rows_of_an_empty_cache_whatever_the_cache_holds(case):
    """A request after another one that shares its start (another question on the same document, the next turn of
    the conversation, the same prompt, a prompt that goes on after the other one's prompt) gets the rows that it
    gets with an empty cache."""
    first = DOC + text(3, 40)
    if case == "same-document":
        second = DOC + text(4, 60)
    elif case == "next-turn":
        second = first + [7 + i for i in range(12)] + text(5, 50)
    elif case == "same-prompt-after":
        second = list(first)
    else:
        second = first + text(6, 700)
    s, cache = scheduler(), HistoryCache()
    run(s, cache, [Request("x", first, SamplingParams(max_tokens=12))])
    y = Request("y", second, SamplingParams(max_tokens=12))
    run(s, cache, [y])
    assert cache.rows["y"] == alone(second)


def test_reuse_in_the_row_invariant_mode_keeps_most_of_a_conversation():
    """The next turn of a conversation starts from the last grid snapshot of the turn before (a multiple of the
    prefill budget), not from token 0."""
    first = DOC + text(3, 40)
    second = first + [7 + i for i in range(12)] + text(5, 50)
    s, cache = scheduler(), HistoryCache()
    run(s, cache, [Request("x", first, SamplingParams(max_tokens=12))])
    y = Request("y", second, SamplingParams(max_tokens=12))
    s.add(y)
    plan = step(s, cache)
    assert [w.start for w in plan.prefill] == [(len(first) - 1) // BUDGET * BUDGET]


def test_default_mode_reuses_what_the_cache_holds():
    """Without the mode the next turn starts from the whole first turn (its finished entry), as before."""
    first = DOC + text(3, 40)
    second = first + [7 + i for i in range(12)] + text(5, 50)
    s, cache = scheduler(exact=False), HistoryCache()
    run(s, cache, [Request("x", first, SamplingParams(max_tokens=12))])
    y = Request("y", second, SamplingParams(max_tokens=12))
    s.add(y)
    plan = step(s, cache)
    assert [w.start for w in plan.prefill] == [len(first) + 11]


def test_a_request_with_prompt_logprobs_leaves_no_entry_for_others():
    """A request with prompt_logprobs takes prefill steps of PROMPT_LOGPROBS_CHUNK rows, not the grid: the same
    prompt after it without prompt_logprobs gets the rows of an empty cache."""
    prompt = DOC + text(7, 40)
    s, cache = scheduler(budget=1024), HistoryCache()
    run(s, cache, [Request("x", list(prompt), SamplingParams(max_tokens=4, prompt_logprobs=1))])
    y = Request("y", list(prompt), SamplingParams(max_tokens=12))
    run(s, cache, [y])
    assert cache.rows["y"] == alone(prompt, budget=1024)


@pytest.mark.parametrize("host", [False, True], ids=["no-host-tier", "host-tier"])
def test_a_preempted_request_gets_the_rows_of_a_request_alone(host):
    """A request that is preempted (newer than the one that needs its KV blocks) goes on from rows that it computes
    as it did before: its own host-tier entry, or its prompt again on the grid and its output positions as decode
    rows (replay); never its output positions as prefill rows."""
    first, second = DOC + text(8, 40), text(9, 1700) + text(10, 40)
    s = Scheduler(num_blocks=226, block_size=BS, num_slots=16, max_model_len=16384, prefill_budget=BUDGET,
                  cache_entries=4, single_prefill=True, exact_reuse=True, host_blocks=400 if host else 0,
                  host_slots=4 if host else 0)
    cache = HistoryCache()
    x = Request("x", list(first), SamplingParams(max_tokens=60))
    y = Request("y", list(second), SamplingParams(max_tokens=60))
    run(s, cache, [x, y])
    assert y.preemptions >= 1
    assert cache.rows["y"] == alone(second, tokens=60)
    assert cache.rows["x"] == alone(first, tokens=60)


def test_exact_reuse_with_many_entries():
    """With many cache entries (more than a prefix index's scan limit after the merge with the indexed lookup), the
    next turn of a conversation still reuses only exact entries: the rows of an empty cache."""
    s = Scheduler(num_blocks=12000, block_size=BS, num_slots=48, max_model_len=16384, prefill_budget=BUDGET,
                  cache_entries=40, single_prefill=True, exact_reuse=True)
    cache = HistoryCache()
    first = DOC + text(3, 40)
    for i in range(12):
        run(s, cache, [Request(f"o{i}", text(100 + i, 600) + text(200 + i, 30), SamplingParams(max_tokens=4))])
    run(s, cache, [Request("x", first, SamplingParams(max_tokens=12))])
    second = first + [7 + i for i in range(12)] + text(5, 50)
    y = Request("y", second, SamplingParams(max_tokens=12))
    run(s, cache, [y])
    assert len(s.cache.entries) > 8
    assert cache.rows["y"] == alone(second)


def test_the_setup_of_the_gpu_preemption_test_preempts_in_the_row_invariant_mode():
    """test_identical_requests.preempt_requests (the GPU test of a preempted request) on the model of the cache, with
    the scheduler settings of that test's engine (2 streams, 6 entries, its prefill budget, steps of 64 rows): the
    two questions share the document past a grid point, so B reuses A's grid snapshot and needs fewer KV blocks than
    its prompt. B must still be preempted, and give the rows of B alone."""
    from test_identical_requests import PATH_TOKENS, PREFILL_BUDGET, preempt_requests

    doc = text(11, 4150)
    a_ids, b_ids = doc + text(12, 15), doc + text(13, 19)

    def go(pressure: bool):
        s = Scheduler(num_blocks=4000, block_size=BS, num_slots=8, max_model_len=8192, prefill_budget=PREFILL_BUDGET,
                      max_running=2, cache_entries=6, single_prefill=True, exact_reuse=True, max_step_rows=64)
        cache, made = HistoryCache(), {}

        def add(ids):
            r = Request(f"r{len(made)}", list(ids), SamplingParams(max_tokens=PATH_TOKENS))
            made[r.id] = r
            s.add(r)
            return r.id

        def advance():
            before = {k: len(r.output) for k, r in made.items()}
            step(s, cache)
            return [(k, r.output[before[k]:]) for k, r in made.items() if len(r.output) > before[k]]

        reply = preempt_requests(s, add, advance, a_ids, b_ids, pressure)
        b = made[f"r{len(made) - 1}"]
        return s, b, reply, cache.rows[b.id]

    s, b, reply, rows = go(True)
    alone_rows = go(False)[3]
    assert s.cache.hits and b.preemptions >= 1
    assert len(reply) == PATH_TOKENS and rows == alone_rows
