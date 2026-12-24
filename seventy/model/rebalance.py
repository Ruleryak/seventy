"""Expert rebalancing of prompt steps on several GPUs (SEVENTY_EXPERT_REBALANCE, off by default).

Each GPU holds the routed experts of its span [e0, e1) and computes the pairs of those experts for every token of a
step; the all-reduce after the MoE then waits for the GPU with the most pairs. With rebalancing, each GPU also keeps
copies of the gate_up weights of a few experts of every other GPU (replicas: the most used experts of an expert
profile, else the first experts of each span). Before the products of a prompt step, every GPU computes the same plan
from the step's pair counts per expert (rebalance_plan): pairs of the busiest GPU's replicated experts move to the
least busy GPU that holds a replica, in whole slots of 64 pairs, until the costs (gate_up two thirds of a pair, down
one third) are balanced. The helper GPU computes the gate_up products and the SwiGLU of the moved pairs (the first
pairs of the expert in pair order, which are the home GPU's first slots of that expert) and sends these activations
(FP16, moe_intermediate_size values per pair) to the home GPU in one all_to_all. The home GPU skips those slots in its
gate_up product, puts the received activations in their rows and runs the down products of all its pairs as before.
The helper's slots hold the same pairs as the home GPU's, read the same weight bytes and run the same kernel, so the
activations, the down products and the MoE output keep their bits.
"""

from __future__ import annotations

from dataclasses import dataclass

COST_DOWN = 1
COST_GATE = 2
"""Cost units of one pair: the down product (n hidden, k intermediate) and the gate_up product (twice the rows)."""


@dataclass(frozen=True)
class Move:
    """The gate_up products of `count` pairs of `expert` (global id), from its pair `start` on (pair order), that GPU
    `helper` computes for GPU `home`."""

    home: int
    helper: int
    expert: int
    start: int
    count: int


def choose_replicas(spans: list[tuple[int, int]], rank: int, per_rank: int,
                    ranking: list[int] | None = None) -> list[int]:
    """The experts (global ids, sorted) whose gate_up weights GPU `rank` keeps copies of: for each other GPU, the
    per_rank experts of its span that come first in ranking (global ids, most used first; experts not in ranking
    after it, by id)."""
    order = {e: i for i, e in enumerate(ranking or [])}
    chosen = []
    for r, (e0, e1) in enumerate(spans):
        if r == rank:
            continue
        mine = sorted(range(e0, e1), key=lambda e: (order.get(e, len(order)), e))
        chosen += mine[:per_rank]
    return sorted(chosen)


def rank_costs(counts: list[int], spans: list[tuple[int, int]], moves: list[Move]) -> list[int]:
    """Each GPU's cost of a step in units (COST_DOWN + COST_GATE per own pair, COST_GATE per moved pair to the
    helper instead of the home GPU)."""
    cost = [(COST_DOWN + COST_GATE) * sum(counts[e0:e1]) for e0, e1 in spans]
    for m in moves:
        cost[m.home] -= COST_GATE * m.count
        cost[m.helper] += COST_GATE * m.count
    return cost


def rebalance_plan(counts: list[int], spans: list[tuple[int, int]], replicas: list[list[int]], per: int = 64,
                   max_moves: int = 32) -> list[Move]:
    """The moves of a step (the same on every GPU for the same counts). counts: pairs per expert (all experts);
    spans: each GPU's experts; replicas: the experts each GPU holds gate_up copies of. Repeats: the busiest GPU h
    (ties: the lower index) moves pairs of the replicated expert with the most pairs left (ties: the lower id) to the
    least busy GPU that has a replica of one of h's experts with at least per pairs left, as many whole slots of per
    pairs as halve their cost gap (an expert's moves take its pairs in order); stops when no move of a slot is left
    that lowers the cost of the busiest GPU, or after max_moves."""
    ranks = len(spans)
    home = {}
    for r, (e0, e1) in enumerate(spans):
        for e in range(e0, e1):
            home[e] = r
    held = [set(rep) for rep in replicas]
    cost = rank_costs(counts, spans, [])
    moved: dict[int, int] = {}
    moves: list[Move] = []
    while len(moves) < max_moves:
        by_cost = sorted(range(ranks), key=lambda r: (cost[r], r))
        h = max(range(ranks), key=lambda r: (cost[r], -r))
        step = None
        for lo in by_cost:
            if lo == h:
                continue
            want = (cost[h] - cost[lo]) // (2 * COST_GATE) // per * per
            if want < per:
                break
            left = [(counts[e] - moved.get(e, 0), e) for e in held[lo] if home.get(e) == h]
            left = [(n // per * per, e) for n, e in left if n >= per]
            if not left:
                continue
            n, e = min(left, key=lambda v: (-v[0], v[1]))
            step = Move(h, lo, e, moved.get(e, 0), min(want, n))
            break
        if step is None:
            break
        moves.append(step)
        moved[step.expert] = step.start + step.count
        cost[h] -= COST_GATE * step.count
        cost[step.helper] += COST_GATE * step.count
    return moves


def home_skips(moves: list[Move], rank: int, e0: int, e1: int) -> list[int]:
    """Pairs that GPU `rank` skips at the front of each of its local experts e0 .. e1 - 1 (moved to helpers)."""
    skip = [0] * (e1 - e0)
    for m in moves:
        if m.home == rank:
            skip[m.expert - e0] = max(skip[m.expert - e0], m.start + m.count)
    return skip


def exchange_layout(moves: list[Move], rank: int, ranks: int) -> tuple[list[Move], list[int], list[Move], list[int]]:
    """(the moves this GPU computes, in send order; pairs it sends to each GPU; the moves it receives, in receive
    order; pairs it receives from each GPU) for one all_to_all: blocks go in rank order of the other side, each
    side's blocks in plan order."""
    send = sorted((m for m in moves if m.helper == rank), key=lambda m: (m.home, moves.index(m)))
    recv = sorted((m for m in moves if m.home == rank), key=lambda m: (m.helper, moves.index(m)))
    send_split = [sum(m.count for m in send if m.home == r) for r in range(ranks)]
    recv_split = [sum(m.count for m in recv if m.helper == r) for r in range(ranks)]
    return send, send_split, recv, recv_split


def pair_order(ids):
    """All pairs of a step (ids: int [pairs] global expert ids) sorted by (expert, pair): int64 [pairs]."""
    import torch

    pairs = ids.numel()
    return torch.argsort(ids.long() * pairs + torch.arange(pairs, device=ids.device))


def send_pairs(order, counts: list[int], send: list[Move]):
    """The pair ids (int32) of the moves this GPU computes, in send order: each move's pairs of its expert from its
    start on, in pair order. order: pair_order of the step."""
    import torch

    first = [0] * len(counts)
    total = 0
    for e, c in enumerate(counts):
        first[e] = total
        total += c
    parts = [order[first[m.expert] + m.start : first[m.expert] + m.start + m.count] for m in send]
    return torch.cat(parts).int() if parts else order[:0].int()


def receive_rows(recv: list[Move], counts: list[int], e0: int, e1: int) -> list[tuple[int, int]]:
    """(first row in this GPU's plan order, rows) of each received block, in receive order: the local pairs are in
    order of (expert, pair), so the moved pairs of a local expert sit at that expert's first rows."""
    first = {}
    total = 0
    for e in range(e0, e1):
        first[e] = total
        total += counts[e]
    return [(first[m.expert] + m.start, m.count) for m in recv]
