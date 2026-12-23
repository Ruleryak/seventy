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


HIDDEN, WIDTH = 16, 8


def _poisoned(make):
    """torch.empty or torch.empty_like whose floating-point results hold NaN: a row that no kernel writes is NaN."""

    def empty(*args, **kwargs):
        t = make(*args, **kwargs)
        return t.fill_(float("nan")) if t.is_floating_point() else t

    return empty


def _stand_in_experts(x, row_div, stack, plan, per, out, pair_weight=None, compact=0, ptrs=None):
    """A row-wise stand-in for MoE._experts (seventy_moe_mma): only the pairs of the plan's slots are computed (a
    slot with no pairs ends at once, as in the kernel); compact bit 0: x rows in plan order, bit 1: out rows in plan
    order."""
    order, slot_expert, slot_start, slot_count, num, _ = plan
    for s in range(int(num[0])):
        expert = stack.experts[int(slot_expert[s])]
        for pos in range(int(slot_start[s]), int(slot_start[s]) + int(slot_count[s])):
            pair = int(order[pos])
            row = x[pos] if compact & 1 else x[pair // row_div]
            if stack.kind == "gate_up":
                value = (torch.tanh(row.float() * (1 + expert % 5)) + expert % 3).half()
            else:
                value = (row.float() * (expert + 1) / 7).repeat(HIDDEN // WIDTH) * pair_weight[pair]
            out[pos if compact & 2 else pair] = value
    return out


def _stand_in_finish(y, ids, k, e0, e1, shared, gate, rows=None, norm=None):
    """A stand-in for kernels.moe_finish: the shared rows plus each token's rows of y of its local picks, in pick
    order."""
    out = shared.float().clone()
    for p in range(ids.numel()):
        if e0 <= int(ids[p]) < e1:
            out[p // k] += y[int(rows[p]) if rows is not None else p]
    return out.half()


def test_rebalanced_steps_compute_the_down_product_of_the_moved_pairs(monkeypatch):
    """MoE._large of four emulated GPUs with routing that loads GPU 0 more, row-wise stand-ins for the expert kernels
    and every floating-point buffer filled with NaN: each GPU's rebalanced output equals its output without
    rebalancing, bit for bit (the home GPU computes the down product of its moved pairs from the received
    activations)."""
    from types import SimpleNamespace

    from seventy.model import moe as moe_module
    from seventy.model.moe import MoE
    from seventy.ops import kernels
    from seventy.parallel import Parallel

    world, experts, k, tokens = 4, 64, 8, 1500
    spans = [balanced(experts, world, r) for r in range(world)]
    g = torch.Generator().manual_seed(31)
    weights = torch.ones(experts)
    weights[: experts // world] = 6.0
    ids = torch.multinomial(weights.expand(tokens, -1), k, generator=g).int()
    pick_weights = torch.rand(tokens, k, generator=g)
    x = torch.randn(tokens, HIDDEN, generator=g).half()
    counts = torch.bincount(ids.reshape(-1).long(), minlength=experts).tolist()
    ranking = sorted(range(experts), key=lambda e: (-counts[e], e))
    replicas = [choose_replicas(spans, r, 4, ranking) for r in range(world)]
    monkeypatch.setattr(torch, "empty", _poisoned(torch.empty))
    monkeypatch.setattr(torch, "empty_like", _poisoned(torch.empty_like))
    monkeypatch.setattr(kernels, "moe_finish", _stand_in_finish)
    monkeypatch.setattr(moe_module, "REBALANCE_ROWS", 1)
    rank_now = [0]
    sent: dict[int, list] = {}

    def gather(every, mine):
        every.copy_(mine.expand_as(every))

    def exchange(received, out, recv_split, send_split, async_op=False):
        sent[rank_now[0]] = [b.clone() for b in torch.split(out, send_split)]
        if all(r in sent for r in range(world)):
            blocks = [sent[src][rank_now[0]] for src in range(world)]
            received.copy_(torch.cat(blocks) if blocks else received)
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)

    def layer(rank):
        m = MoE.__new__(MoE)
        m.cache, m.stage, m.prefix = None, None, "layer"
        m.cfg = SimpleNamespace(num_experts=experts, experts_per_token=k, norm_topk_prob=True)
        m.par = Parallel(rank, world)
        m.top_k = k
        m.e0, m.e1 = spans[rank]
        m.gate_up = SimpleNamespace(gemm=object(), n=2 * WIDTH, kind="gate_up", experts=list(range(m.e0, m.e1)))
        m.down = SimpleNamespace(gemm=object(), n=HIDDEN, kind="down", experts=list(range(m.e0, m.e1)))
        m._logits = lambda x: (None, None)
        m._route_logits = lambda logits: (ids, pick_weights)
        m.shared_gate_up = lambda x: x[:, : 2 * WIDTH]
        m.shared_down = lambda a: a.repeat(1, HIDDEN // WIDTH)
        m._experts = _stand_in_experts
        stack = SimpleNamespace(gemm=object(), n=2 * WIDTH, kind="gate_up", experts=replicas[rank])
        rb = SimpleNamespace(spans=spans, replicas=replicas, index={e: j for j, e in enumerate(replicas[rank])},
                             stack=stack, moves=0, steps=0)
        return m, rb

    layers = [layer(r) for r in range(world)]
    for r, (m, rb) in enumerate(layers):
        rank_now[0] = r
        m.rebalance = rb
        m._large(x)
    for r, (m, rb) in enumerate(layers):
        rank_now[0] = r
        got = m._large(x)
        m.rebalance = None
        want = m._large(x)
        assert rb.moves > 0
        assert not torch.isnan(want.float()).any(), r
        assert torch.equal(got, want), (r, int(torch.isnan(got.float()).any(dim=1).sum()))
