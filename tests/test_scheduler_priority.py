"""Priority scheduling (seventy.engine.scheduler): the order in which waiting requests start comes from the request's
tier (OpenAI's service_tier), then its priority (vLLM's integer, lower first), then its arrival. Running streams are
never stopped for a priority request, and a preempted stream resumes before every request that has not started.
Requests with neither field start in the order of today's FIFO queue, step for step."""

import random

from seventy.engine.sampling import SamplingParams
from seventy.engine.scheduler import Request, Scheduler, Status


def run_step(s: Scheduler, plan, next_token=7):
    """Apply a plan as the engine would: computed tokens move on, the last row of a sequence gives one token."""
    for w in plan.decode + plan.prefill + plan.replay:
        r = w.request
        r.computed = w.start + w.count
        if r.computed == r.length:
            r.output.append(next_token)
            if len(r.output) >= r.params.max_tokens:
                s.finish(r, "length")


def req(rid: str, n: int = 20, tier: int = 0, priority: int = 0, max_tokens: int = 2) -> Request:
    return Request(rid, list(range(n)), SamplingParams(max_tokens=max_tokens, tier=tier, priority=priority))


def start_order(s: Scheduler, steps: int = 200) -> list[str]:
    """The ids of the requests in the order of their first prefill row."""
    order: list[str] = []
    for _ in range(steps):
        plan = s.schedule()
        order += [w.request.id for w in plan.prefill if w.start == 0 and w.request.id not in order]
        run_step(s, plan)
        if not s.has_work():
            break
    return order


def test_tier_then_priority_then_arrival_orders_the_start():
    s = Scheduler(num_blocks=64, block_size=16, num_slots=1, max_model_len=4096)
    for r in (req("n1"), req("f1", tier=1), req("p1", tier=-1), req("v1", priority=-2), req("n2"),
              req("p2", tier=-1, priority=3), req("f2", tier=1, priority=-9), req("v2", priority=4)):
        s.add(r)
    assert start_order(s) == ["p1", "p2", "v1", "n1", "n2", "v2", "f2", "f1"]


def test_a_priority_request_waits_for_a_free_slot_and_running_streams_go_on():
    """No preemption for priority: the running streams give a token in every step until they finish."""
    s = Scheduler(num_blocks=64, block_size=16, num_slots=2, max_model_len=4096)
    a, b = req("a", max_tokens=5), req("b", max_tokens=5)
    s.add(a)
    s.add(b)
    run_step(s, s.schedule())
    p = req("p", tier=-1, priority=-100)
    s.add(p)
    while a.status is Status.RUNNING:
        plan = s.schedule()
        assert sorted(w.request.id for w in plan.decode) == ["a", "b"] and not plan.prefill
        run_step(s, plan)
    assert len(a.output) == 5 and len(b.output) == 5
    assert [w.request.id for w in s.schedule().prefill] == ["p"]
    assert s.preempted == 0


def test_a_preempted_stream_resumes_before_a_new_priority_request():
    s = Scheduler(num_blocks=8, block_size=16, num_slots=4, max_model_len=4096)
    a, b = req("a", 40, max_tokens=60), req("b", 40, tier=1, max_tokens=60)
    s.add(a)
    s.add(b)
    while b.preemptions == 0:
        run_step(s, s.schedule())
    s.add(req("p", 4, tier=-1, priority=-5))
    assert [r.id for r in s.waiting] == ["b", "p"]
    assert start_order(s, 400)[:2] == ["b", "p"]


class Fifo(Scheduler):
    """The queue rule before priority scheduling: a new request goes to the end, a preempted one to the front."""

    def _queue(self, r: Request) -> None:
        if r.preemptions:
            self.waiting.appendleft(r)
        else:
            self.waiting.append(r)


def trace(cls, kwargs: dict, seed: int) -> list:
    """The plans of a random workload with no priority fields: arrivals over the steps, next turns of earlier
    requests and prompts that share a long start (prefix cache and host tier hits), long outputs (preemptions) and
    aborts."""
    rng = random.Random(seed)
    s = cls(**kwargs)
    out, made = [], []
    for step in range(5000):
        if len(made) == 40 and not s.has_work():
            return out
        if len(made) < 40 and rng.random() < 0.5:
            tail = [rng.randrange(1000) for _ in range(rng.randrange(1, 200))]
            pick = rng.random()
            if made and pick < 0.4:
                head = rng.choice(made).tokens[:1200]
            else:
                head = [rng.randrange(3)] * (560 if pick < 0.7 else rng.choice((0, 32)))
            made.append(Request(f"r{len(made)}", head + tail, SamplingParams(max_tokens=rng.randrange(1, 60))))
            s.add(made[-1])
        if s.running and rng.random() < 0.03:
            s.abort(rng.choice(s.running).id)
        plan = s.schedule()
        out.append(([(w.request.id, w.start, w.count, w.logits) for w in plan.decode + plan.prefill + plan.replay],
                    plan.copies, [r.id for r in s.waiting], s.preempted))
        run_step(s, plan, next_token=step % 997)
    raise AssertionError("the workload did not finish")


def test_requests_without_priority_fields_keep_the_fifo_order_step_for_step():
    """The proof that requests with neither field behave as before: every plan (rows, cache copies), the waiting
    queue and the preemption count equal those of the FIFO queue rule, with and without the prefix cache, its host
    tier and the row-invariant mode."""
    base = dict(num_blocks=128, block_size=16, num_slots=8, max_model_len=2048, prefill_budget=128)
    cache = {**base, "cache_entries": 8}
    for kwargs in (base, cache, {**cache, "host_blocks": 256, "host_slots": 8},
                   {**cache, "single_prefill": True, "exact_reuse": True}):
        for seed in range(5):
            got, want = trace(Scheduler, kwargs, seed), trace(Fifo, kwargs, seed)
            assert got == want, (kwargs, seed)
            assert want[-1][3] > 0, "the workload must preempt"
