"""Expert rebalancing of prompt steps (seventy/model/rebalance.py): the plan moves whole slots of replicated experts
from the busiest GPU to less busy ones and lowers the largest cost; every GPU derives the same plan; the exchange
layout and the row bookkeeping put each moved activation in the row where the home GPU would have computed it (checked
on the CPU with a row-wise stand-in for the gate_up product)."""

import random

import torch

from seventy.model.rebalance import (COST_DOWN, COST_GATE, Move, choose_replicas, exchange_layout, home_skips,
                                     pair_order, rank_costs, rebalance_plan, receive_rows, send_pairs)
from seventy.split import balanced

SPANS4 = [balanced(256, 4, r) for r in range(4)]


def _skewed_counts(seed: int, experts: int = 256, tokens: int = 8192, k: int = 8, hot: range = range(0, 64)):
    g = random.Random(seed)
    weights = [6.0 if e in hot else 1.0 for e in range(experts)]
    for e in g.sample(range(experts), 12):
        weights[e] *= 8.0
    counts = [0] * experts
    for _ in range(tokens):
        for e in g.choices(range(experts), weights=weights, k=k):
            counts[e] += 1
    return counts


def test_replicas_are_the_most_used_experts_of_the_other_gpus():
    ranking = [200, 3, 70, 130, 5, 199, 71, 129]
    assert choose_replicas(SPANS4, 1, 2, ranking) == [3, 5, 129, 130, 199, 200]
    assert choose_replicas(SPANS4, 0, 1) == [64, 128, 192]
    assert choose_replicas(SPANS4, 3, 2, ranking) == [3, 5, 70, 71, 129, 130]


def test_balanced_counts_move_nothing():
    counts = [32] * 256
    replicas = [choose_replicas(SPANS4, r, 4) for r in range(4)]
    assert rebalance_plan(counts, SPANS4, replicas) == []


def test_plan_moves_whole_slots_of_replicas_and_lowers_the_largest_cost():
    for seed in range(20):
        counts = _skewed_counts(seed)
        ranking = sorted(range(256), key=lambda e: (-counts[(e * 7919) % 256], e))
        replicas = [choose_replicas(SPANS4, r, 3, ranking) for r in range(4)]
        moves = rebalance_plan(counts, SPANS4, replicas)
        before, after = rank_costs(counts, SPANS4, []), rank_costs(counts, SPANS4, moves)
        assert moves, seed
        assert max(after) < max(before)
        assert sum(after) == sum(before) == (COST_DOWN + COST_GATE) * sum(counts)
        taken: dict[int, int] = {}
        for m in moves:
            e0, e1 = SPANS4[m.home]
            assert e0 <= m.expert < e1 and m.expert in replicas[m.helper] and m.helper != m.home
            assert m.count > 0 and m.count % 64 == 0
            assert m.start == taken.get(m.expert, 0)
            taken[m.expert] = m.start + m.count
            assert taken[m.expert] <= counts[m.expert]
        assert rebalance_plan(list(counts), list(SPANS4), [list(r) for r in replicas]) == moves


def test_plan_stops_at_max_moves_and_without_replicas():
    counts = _skewed_counts(3)
    replicas = [choose_replicas(SPANS4, r, 8) for r in range(4)]
    assert len(rebalance_plan(counts, SPANS4, replicas, max_moves=2)) <= 2
    assert rebalance_plan(counts, SPANS4, [[], [], [], []]) == []


def test_exchange_layout_matches_on_both_sides():
    counts = _skewed_counts(5)
    replicas = [choose_replicas(SPANS4, r, 3) for r in range(4)]
    moves = rebalance_plan(counts, SPANS4, replicas)
    layouts = [exchange_layout(moves, r, 4) for r in range(4)]
    for src in range(4):
        for dst in range(4):
            assert layouts[src][1][dst] == layouts[dst][3][src]
            sent = [m for m in layouts[src][0] if m.home == dst]
            got = [m for m in layouts[dst][2] if m.helper == src]
            assert sent == got


def _gate_up(x_rows: torch.Tensor, expert: int) -> torch.Tensor:
    """A row-wise stand-in for one expert's gate_up and SwiGLU: each output row depends on its input row only."""
    return torch.tanh(x_rows[:, :8] * (1 + expert % 5)) + expert


def test_moved_activations_land_in_the_home_rows():
    """Four emulated GPUs with skewed routing: each home GPU's activations (its own rows, the skipped slots filled from
    the received blocks) equal the activations without rebalancing, row for row."""
    g = torch.Generator().manual_seed(9)
    tokens, k, experts = 1500, 8, 256
    weights = torch.ones(experts)
    weights[:64] = 5.0
    ids = torch.multinomial(weights.expand(tokens, -1), k, generator=g).reshape(-1)
    x = torch.randn(tokens, 16, generator=g)
    counts = torch.bincount(ids, minlength=experts).tolist()
    replicas = [choose_replicas(SPANS4, r, 4) for r in range(4)]
    moves = rebalance_plan(counts, SPANS4, replicas)
    assert moves
    order = pair_order(ids)
    sent = {}
    for r in range(4):
        send, send_split, _, _ = exchange_layout(moves, r, 4)
        pairs = send_pairs(order, counts, send).long()
        rows, at = [], 0
        for m in send:
            rows.append(_gate_up(x[pairs[at : at + m.count] // k], m.expert))
            at += m.count
        blocks = torch.cat(rows) if rows else torch.zeros(0, 8)
        sent[r] = list(torch.split(blocks, send_split))
    for r, (e0, e1) in enumerate(SPANS4):
        local = ((ids >= e0) & (ids < e1)).nonzero().reshape(-1)
        local = local[torch.argsort(ids[local] * ids.numel() + local)]
        want = torch.cat([_gate_up(x[p // k : p // k + 1], int(ids[p])) for p in local.tolist()])
        skip = home_skips(moves, r, e0, e1)
        got = torch.full_like(want, float("nan"))
        first = 0
        for e in range(e0, e1):
            mine = local[first + skip[e - e0] : first + counts[e]]
            if mine.numel():
                got[first + skip[e - e0] : first + counts[e]] = _gate_up(x[mine // k], e)
            first += counts[e]
        _, _, recv, recv_split = exchange_layout(moves, r, 4)
        received = torch.cat([sent[src][r] for src in range(4)]) if recv else torch.zeros(0, 8)
        assert received.shape[0] == sum(recv_split)
        at = 0
        for (row, n), m in zip(receive_rows(recv, counts, e0, e1), recv):
            got[row : row + n] = received[at : at + n]
            at += n
        assert torch.equal(got, want), r
