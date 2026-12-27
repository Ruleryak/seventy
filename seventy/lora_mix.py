"""The LoRA terms of one Linear and the tables of one step for the LoRA kernels (csrc/lora.cu).

A Linear (seventy.model.layers) stacks the row ranges of its sources (row_map: checkpoint module, first row, end row,
output offset) and may take an input column range (cols, the shard of a row-parallel layer). linear_parts gives the
parts of one adapter on such a Linear: for each source that the adapter changes, A restricted to the input columns
and the source's rows of B, at the source's output offset. The same function serves every tensor-parallel shard.

A mix is an ordered stack of (adapter, weight) pairs; each row of a step uses one mix. step_tables gives the shrink
items, the expand parts and items, and the row lists of one Linear for a step: the rows of each mix (in row order)
form one range; each mix's parts take u columns one after the other (adapters in stack order, sources in row_map
order). The order of the parts fixes the order of every row's sums, and it depends only on the row's mix, never on
the other rows of the step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .ops import kernels


def stack_key(stack: list[tuple[str, float]]) -> str:
    """The prefix-cache key of an adapter stack [(adapter content SHA-256, weight)] in stack order (the kernels add
    the parts in that order, so another order can give other bits); empty for an empty stack."""
    return ";".join(f"{sha}:{float(w)!r}" for sha, w in stack)


@dataclass
class LinearPart:
    """One adapter source on a Linear: A FP16 [rank, in columns], B as FP16 rows [n, ld] (kernels.lora_b_rows), the
    first output column, the rows and the term's scale."""

    a: torch.Tensor
    b_rows: torch.Tensor
    rank: int
    y_col: int
    n: int
    scale: float


def linear_parts(row_map: list[tuple[str, int, int, int]], cols: tuple[int, int] | None, terms: dict, prefix: str,
                 device) -> list[LinearPart]:
    """The parts of one adapter on a Linear with the given row_map and cols. terms maps a module name without the
    text model's prefix (lora.Term.module) to its linear Term; prefix is the checkpoint's text prefix of the row_map
    names. A source without a term has no part."""
    out = []
    for module, r0, r1, off in row_map:
        name = module[len(prefix):] if prefix and module.startswith(prefix) else module
        term = terms.get(name)
        if term is None:
            continue
        a = term.a if cols is None else term.a[:, cols[0]:cols[1]]
        b = term.b[r0:r1]
        out.append(LinearPart(a.to(device=device, dtype=torch.float16).contiguous(),
                              kernels.lora_b_rows(b.to(device=device, dtype=torch.float16)), term.rank, off, r1 - r0,
                              term.scale))
    return out


@dataclass
class StepTables:
    """The host tables of one Linear for one step: shrink items, expand parts and items (ctypes entries for
    kernels.lora_table), the row list (rows of each mix one after the other; the kernels' src and dst), the u columns
    and the most rows and the highest rank of an item."""

    shrink: list
    parts: list
    items: list
    rows: list[int]
    u_cols: int
    max_rows: int
    max_rank: int


def step_tables(row_mix: list[int | None], mixes: dict[int, list[tuple[object, float]]],
                parts_of: dict[object, list[LinearPart]]) -> StepTables:
    """The tables of one Linear for a step whose row t uses mix row_mix[t] (None: no adapter). mixes maps a mix id to
    its stack [(adapter key, weight)]; parts_of maps an adapter key to its parts on this Linear (an adapter without
    parts there adds nothing). Mixes go in id order; a mix without parts on this Linear has no item."""
    shrink, parts, items, rows = [], [], [], []
    u_col = max_rows = max_rank = 0
    by_mix: dict[int, list[int]] = {}
    for t, m in enumerate(row_mix):
        if m is not None:
            by_mix.setdefault(m, []).append(t)
    for m in sorted(by_mix):
        mix_parts = [(p, w) for key, w in mixes[m] for p in parts_of.get(key, ())]
        if not mix_parts:
            continue
        r0 = len(rows)
        rows.extend(by_mix[m])
        r1 = len(rows)
        p0 = len(parts)
        for p, w in mix_parts:
            shrink.append(kernels.LoraShrinkItem(p.a.data_ptr(), p.rank, u_col, r0, r1))
            parts.append(kernels.LoraExpandPart(p.b_rows.data_ptr(), p.scale * w, p.rank, u_col, p.y_col, p.n, 0))
            u_col += p.rank
            max_rank = max(max_rank, p.rank)
        items.append(kernels.LoraExpandItem(p0, len(parts), r0, r1))
        max_rows = max(max_rows, r1 - r0)
    return StepTables(shrink, parts, items, rows, u_col, max_rows, max_rank)


def tables_reference(x: torch.Tensor, y: torch.Tensor, tables: StepTables, parts_by_ptr: dict[int, LinearPart],
                     b_by_ptr: dict[int, torch.Tensor]) -> torch.Tensor:
    """What the kernels compute from the tables, on the CPU in FP64 (for tests): y with every item's parts added to
    its rows. parts_by_ptr maps an A address to its part, b_by_ptr a B rows address to its tensor."""
    out = y.double().clone()
    u = torch.zeros(x.shape[0], max(tables.u_cols, 1), dtype=torch.float64)
    for it in tables.shrink:
        part = parts_by_ptr[it.a]
        for pos in range(it.row_begin, it.row_end):
            t = tables.rows[pos]
            u[t, it.u_col:it.u_col + it.rank] = x[t].double() @ part.a.double().T
    for item in tables.items:
        for pos in range(item.row_begin, item.row_end):
            t = tables.rows[pos]
            for pt in tables.parts[item.part_begin:item.part_end]:
                b = b_by_ptr[pt.b][:, :pt.rank].double()
                out[t, pt.y_col:pt.y_col + pt.n] += pt.scale * (u[t, pt.u_col:pt.u_col + pt.rank] @ b.T)
    return out
