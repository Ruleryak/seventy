"""The LoRA terms of one Linear and the tables of one step for the LoRA kernels (csrc/lora.cu).

A Linear (seventy.model.layers) stacks the row ranges of its sources (row_map: checkpoint module, first row, end row,
output offset) and may take an input column range (cols, the shard of a row-parallel layer) or tile-major input
columns (tiled). linear_parts gives the parts of one adapter on such a Linear: for each source that the adapter
changes, A restricted to the Linear's input columns in its order and the source's rows of B, at the source's output
offset. The same function serves every tensor-parallel shard. find_linears finds the Linears of a model.

A mix is an ordered stack of (adapter, weight) pairs; each row of a step uses one mix, which holds a mix slot while
rows use it. SlotLayout gives the slot tables that the kernels read: per slot, the parts of every hooked Linear (in
stack order, then source order: that order fixes every row's sums and depends only on the row's mix, never on the other
rows of the step). A step writes only its step table (step_entries): the rows of each slot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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


def linear_parts(linear, terms: dict, prefix: str, device, shared: dict | None = None) -> list[LinearPart]:
    """The parts of one adapter on a Linear or LoraSite (its row_map, its input column range cols, tiled: the
    tile-major input columns of a GGUF Gated DeltaNet output projection, as the loop adapters read it, and vocab: the
    tokens of an embedding site, the columns that A must have). terms maps a module name without
    the text model's prefix (lora.Term.module) to its linear Term; prefix is the checkpoint's text prefix of the
    row_map names. A source without a term has no part. AdapterRefused when a term's B rows are not the module's
    (Linear.module_rows) or its A has fewer input columns than the Linear's range: an adapter for another model.
    shared: the A tensors of the adapter's parts made so far, by (module, columns): Linears that take rows of one
    module (a split of q_proj or in_proj_qkv) hold one A in GPU memory. A term of a rank above PART_RANK becomes
    parts of PART_RANK ranks (A's rows and B's columns in order) and one part of the rest: the kernels add each part's
    product, so the sum is the term's."""
    from .lora import AdapterRefused
    from .model.loop import tiled_columns

    out = []
    cols, tiled = getattr(linear, "cols", None), getattr(linear, "tiled", None)
    whole = getattr(linear, "module_rows", {})
    for module, r0, r1, off in linear.row_map:
        name = module[len(prefix):] if prefix and module.startswith(prefix) else module
        term = terms.get(name)
        if term is None:
            continue
        rows = whole.get(module)
        if (rows is not None and term.b.shape[0] != rows) or term.b.shape[0] < r1 or \
                (cols is not None and term.a.shape[1] < cols[1]):
            raise AdapterRefused(f"The adapter's {name} is {[term.b.shape[0], term.a.shape[1]]}, which does not fit "
                                 f"the model's weight of {rows if rows is not None else r1} rows. The adapter is for "
                                 "another model.")
        vocab = getattr(linear, "vocab", None)
        if vocab is not None and term.a.shape[1] != vocab:
            raise AdapterRefused(f"The adapter's {name} covers {term.a.shape[1]} tokens, but the model's vocabulary "
                                 f"has {vocab}. The adapter is for another model.")
        b = term.b[r0:r1]
        for k0 in range(0, term.rank, PART_RANK):
            k1 = min(k0 + PART_RANK, term.rank)
            key = (name, cols, tuple(tiled) if tiled else None, k0)
            a = None if shared is None else shared.get(key)
            if a is None:
                a = term.a[k0:k1] if cols is None else term.a[k0:k1, cols[0]:cols[1]]
                if tiled:
                    a = a[:, tiled_columns(*tiled)]
                a = a.to(device=device, dtype=torch.float16).contiguous()
                if shared is not None:
                    shared[key] = a
            out.append(LinearPart(a, kernels.lora_b_rows(b[:, k0:k1].to(device=device, dtype=torch.float16)), k1 - k0,
                                  off, r1 - r0, term.scale))
    return out


def find_linears(root) -> list:
    """Every Linear (seventy.model.layers.Linear) and every LoraSite with rows (layers.LoraSite: a product that does
    not run through Linear) reachable from a model object through its attributes, lists, tuples and dicts, once each,
    in the order of the walk."""
    from .model.layers import Linear, LoraSite

    found, seen, stack = [], set(), [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen or isinstance(obj, (torch.Tensor, str, bytes, int, float, bool)) or obj is None:
            continue
        seen.add(id(obj))
        if isinstance(obj, Linear) or (isinstance(obj, LoraSite) and obj.row_map):
            found.append(obj)
            continue
        if isinstance(obj, dict):
            stack.extend(reversed(list(obj.values())))
        elif isinstance(obj, (list, tuple)):
            stack.extend(reversed(obj))
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith("seventy."):
            stack.extend(reversed(list(vars(obj).values())))
    return found


LORA_STACK = 8
"""Most adapters in one stack (mix)."""

PART_RANK = 256
"""Most ranks of one part: the u values of a part that the kernels keep per row (kMaxRank of csrc/lora.cu and
csrc/lora_pool.cu). A term of a higher rank takes several parts (linear_parts)."""

LORA_U_COLS = 2048
"""Most u columns of one mix on one Linear (the sum of the ranks of its parts there)."""


@dataclass
class Site:
    """A Linear that takes LoRA parts: its index (column of the heads table), the first part entry of its region in a
    slot block and the region's capacity (LORA_STACK x its sources)."""

    linear: object
    index: int
    offset: int
    capacity: int


class SlotLayout:
    """The layout of the slot tables of a model: one block per mix slot that holds every site's region of parts
    (kernels.LORA_PART_DTYPE), and a heads table [slots][sites] of (parts, rank groups). A region holds LORA_STACK x
    the parts of one adapter on the site: its sources, or more once an adapter has more parts there (fit)."""

    def __init__(self, linears: list):
        self.sites = [Site(lin, i, 0, LORA_STACK * len(lin.row_map)) for i, lin in enumerate(linears)]
        self.stride = 0
        self._place()
        self.by_id = {id(s.linear): s for s in self.sites}

    def _place(self) -> None:
        """Put the regions one after the other (Site.offset) and set the block size (stride)."""
        off = 0
        for s in self.sites:
            s.offset = off
            off += s.capacity
        self.stride = off

    def fit(self, by_site: dict[int, list]) -> bool:
        """Make each region hold LORA_STACK x the parts of an adapter (by_site: its parts by site index); whether a
        region grew (then every offset and the stride change: the tables need writing again)."""
        grown = False
        for i, parts in by_site.items():
            if LORA_STACK * len(parts) > self.sites[i].capacity:
                self.sites[i].capacity = LORA_STACK * len(parts)
                grown = True
        if grown:
            self._place()
        return grown

    def block(self, stack: list[tuple[dict, float]]) -> tuple[np.ndarray, np.ndarray, int]:
        """(parts [stride] LORA_PART_DTYPE, heads int32 [sites, 2], most u columns of a site) of the mix stack
        [(parts by site index (LinearPart lists), weight)] in stack order: for each site the parts of each adapter in
        stack order, then source order, with consecutive u columns. ValueError when a mix exceeds a limit."""
        if len(stack) > LORA_STACK:
            raise ValueError(f"a LoRA stack holds at most {LORA_STACK} adapters, not {len(stack)}")
        parts = np.zeros(self.stride, dtype=kernels.LORA_PART_DTYPE)
        heads = np.zeros((len(self.sites), 2), dtype=np.int32)
        widest = 0
        for site in self.sites:
            n = u_col = groups = 0
            for by_site, weight in stack:
                for p in by_site.get(site.index, ()):
                    parts[site.offset + n] = (p.a.data_ptr(), p.b_rows.data_ptr(), p.scale * weight, p.rank, u_col,
                                              p.y_col, p.n, 0)
                    n, u_col, groups = n + 1, u_col + p.rank, groups + (p.rank + 7) // 8
            if u_col > LORA_U_COLS or groups > kernels.LORA_GROUPS:
                raise ValueError(f"the adapters of a stack reach {u_col} ranks on one projection; at most "
                                 f"{LORA_U_COLS} (and {kernels.LORA_GROUPS} groups of 8) fit")
            heads[site.index] = (n, groups)
            widest = max(widest, u_col)
        return parts, heads, widest


def step_entries(row_slots: list[int], capacity: int) -> tuple[np.ndarray, np.ndarray]:
    """The step table of rows whose row t uses mix slot row_slots[t] (-1: no adapter): (entries int32 [capacity, 4]
    of (slot, first, end, 0), in slot order, the unused ones empty; rows int32 [capacity]: the rows of each entry, in
    row order). ValueError when the slots do not fit capacity entries."""
    order: dict[int, list[int]] = {}
    for t, s in enumerate(row_slots):
        if s >= 0:
            order.setdefault(s, []).append(t)
    if len(order) > min(capacity, kernels.LORA_STEPS):
        raise ValueError(f"{len(order)} mixes in one step; at most {min(capacity, kernels.LORA_STEPS)} fit")
    entries = np.zeros((capacity, 4), dtype=np.int32)
    rows = np.zeros(max(capacity, len(row_slots)), dtype=np.int32)
    first = 0
    for i, s in enumerate(sorted(order)):
        ts = order[s]
        rows[first:first + len(ts)] = ts
        entries[i, :3] = (s, first, first + len(ts))
        first += len(ts)
    return entries, rows


def reference(x: torch.Tensor, y: torch.Tensor, parts: np.ndarray, heads: np.ndarray, site: Site, n_sites: int,
              stride: int, entries: np.ndarray, rows: np.ndarray, tensors: dict[int, torch.Tensor]) -> torch.Tensor:
    """What the kernels add to y (for tests), on the CPU in FP64: y plus, for each row of each step entry, the parts of
    the entry's slot on site in their order (parts: the slot blocks [slots x stride]; heads [slots x n_sites, 2]).
    tensors maps each A and B address to its tensor."""
    out = y.to("cpu", torch.float64, copy=True)
    xd = x.to("cpu", torch.float64)
    for slot, first, end, _ in entries:
        count = int(heads[slot * n_sites + site.index, 0])
        for t in rows[first:end]:
            for p in parts[slot * stride + site.offset: slot * stride + site.offset + count]:
                a = tensors[int(p["a"])].to("cpu", torch.float64)
                b = tensors[int(p["b"])][:, :p["rank"]].to("cpu", torch.float64)
                u = xd[t] @ a.T
                out[t, p["y_col"]:p["y_col"] + p["n"]] += float(p["scale"]) * (u @ b.T)
    return out
