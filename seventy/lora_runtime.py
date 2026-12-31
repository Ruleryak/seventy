"""The device side of multi-adapter LoRA on one rank (each tensor-parallel rank holds one): the adapters' parts in GPU
memory, the mix slots and their tables, the workspaces, and the hook that Linear.__call__ runs (seventy.model.layers
LORA_HOOK) while a LoRA step or a LoRA graph runs.

A mix (an ordered stack of (adapter name, weight)) takes one of SLOTS slots while rows use it; its slot block (the
parts of every hooked Linear, seventy.lora_mix.SlotLayout) is written once, when the mix takes the slot, on the stream
before the step. Steps write only their step table (rows of each slot). CUDA graphs of the LoRA set read the slot
tables, the step table and the workspaces at fixed addresses, so loads, new mixes and new row counts never need a new
capture. Steps without adapter rows replay the plain graphs, which hold no LoRA launch.

Products that run on a side stream beside other hooked products (LoraSite.side) take the side workspaces in
LoraRuntime.side(): the shrink of one product and its expand use one u, so two streams need two.

Terms outside the decoder Linears go through LoraSite sites of their kind (layers.LoraSite.kind): router (the FP32
router and gate logits of the MoE layers, before the top k: shrink and expand as a Linear's), embedding (embed_terms:
A's columns of each step token, then the expand) and head (head_terms: this rank's span of the logits, with the step
table of the logit rows).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import numpy as np
import torch

from . import lora as lora_io
from .lora_host import HostExperts
from .lora_mix import (LORA_STACK, LORA_U_COLS, LinearPart, SlotLayout, find_linears, linear_parts, stack_key,
                       step_entries)
from .model import layers
from .ops import kernels

SLOTS = 64
"""Mix slots of a rank: at most this many different mixes run at once."""

SMALL_STEP = 16
"""Graph steps of up to this many rows take expand units of 8 rows (a mix's B is read at most twice)."""

GEMM_SHRINK_BLOCKS = 160
"""Most front blocks of a GEMM launch that also runs the shrink (kernels.nvfp4_gemm_lora; two items at a time in the
8 warps of a decode GEMM block): the 160 blocks that a V100 holds at once of that kernel. A GEMM of one full wave (160
column tiles) starts the tiles that the front blocks displace when they finish, so more front blocks, each with
fewer items, cost less there."""


SITE_KINDS = ("linear", "router", "embedding", "head")
"""The kinds of lora.Term that sites take (layers.LoraSite.kind); "experts" terms go to the ExpertSite of their
layer."""


def term_name(module: str, prefix: str) -> str:
    """The name of a site's module in the adapters' terms (lora.Term.module): without the text prefix when it starts
    with it (the decoder layers), else as it is (the output head of a model whose head is outside the text model)."""
    return module[len(prefix):] if prefix and module.startswith(prefix) else module


class ExpertSite:
    """The routed experts of a MoE layer in one product, as a site of the slot tables: gate_up (the parts before the
    activation: each adapter's gate part, then its up part, on the two halves of h; a layer without a gate has its
    one part on h) or down. module: the experts' name without the text prefix (lora.Term.module of their terms);
    geometry: [(part, inputs, first output column, outputs)] of the product, from the layer's lora_experts."""

    def __init__(self, moe, proj: str, module: str, geometry: list[tuple[str, int, int, int]]):
        self.moe, self.proj, self.module, self.geometry = moe, proj, module, geometry
        self.row_map = [(module, part) for part, *_ in geometry]
        self.cols = None


def find_moes(root) -> list:
    """Every MoE layer reachable from a model object (an object whose class has lora_experts: seventy.model.moe.MoE
    and its subclasses, Inkling2MoE), once each, in the order of the walk."""
    found, seen, stack = [], set(), [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen or isinstance(obj, (torch.Tensor, str, bytes, int, float, bool)) or obj is None:
            continue
        seen.add(id(obj))
        if callable(getattr(type(obj), "lora_experts", None)):
            found.append(obj)
            continue
        if isinstance(obj, dict):
            stack.extend(reversed(list(obj.values())))
        elif isinstance(obj, (list, tuple)):
            stack.extend(reversed(obj))
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith("seventy."):
            stack.extend(reversed(list(vars(obj).values())))
    return found


def expert_sites(moe, prefix: str) -> list[ExpertSite]:
    """The two expert sites (gate_up, down) of a MoE layer whose checkpoint names start with prefix (the text prefix
    of the model), from its lora_experts; none for a layer without routed experts on this rank."""
    geometry = moe.lora_experts()
    if geometry is None:
        return []
    module = geometry["module"][len(prefix):]
    return [ExpertSite(moe, proj, module, geometry[proj]) for proj in ("gate_up", "down")]


def expert_parts(site: ExpertSite, terms: dict, device) -> list[LinearPart]:
    """The parts of one adapter on an expert site: A FP16 [local experts, rank, in] and B rows FP16 [local experts, n,
    rank padded to 4] of the experts e0 .. e1 - 1 of the layer, whatever format the experts have (the geometry
    comes from the layer). terms maps (module, part) to the adapter's "experts" Terms. AdapterRefused when a term
    does not fit the experts' shapes."""
    moe = site.moe
    out = []
    for part, k, y_col, n in site.geometry:
        term = terms.get((site.module, part))
        if term is None:
            continue
        if tuple(term.a.shape[1:]) != (term.rank, k) or tuple(term.b.shape[1:]) != (n, term.rank) or \
                term.a.shape[0] < moe.e1:
            raise lora_io.AdapterRefused(f"{site.module}.{part}: expert terms of shape {tuple(term.a.shape)} and "
                                         f"{tuple(term.b.shape)} do not fit experts of {k} inputs and {n} outputs")
        a = term.a[moe.e0:moe.e1].to(device=device, dtype=torch.float16).contiguous()
        b = torch.stack([kernels.lora_b_rows(term.b[e].to(device=device, dtype=torch.float16))
                         for e in range(moe.e0, moe.e1)])
        out.append(LinearPart(a, b, term.rank, y_col, n, term.scale))
    return out


@dataclass
class Resident:
    """A loaded adapter: its name, content digest, parts by site index (lora_mix.LinearPart lists), GPU bytes,
    whether its parts are in GPU memory (else in pinned host memory), the step clock of its last use, and host: (part,
    A, B rows) in pinned host memory for every part once the adapter was in host memory (the parts never change, so
    a later move to host memory takes these copies again and copies nothing)."""

    name: str
    sha256: str
    parts: dict[int, list] = field(default_factory=dict)
    nbytes: int = 0
    on_gpu: bool = True
    used: int = 0
    host: list = field(default_factory=list)


@dataclass
class StepTables:
    """The LoRA inputs of one step: the step table (int32 [entries, 4]), its row list (int32), the entry count of
    the launches, whether every entry has at most kernels.LORA_TILE_ROWS rows (split shrink), u for its rows, the
    rows of the step (a hooked Linear must take them all), the expand's rows per unit (8 for steps of up to
    SMALL_STEP rows: more blocks at once; else 32: B read once per 32 rows), the u of the side workspaces (None:
    the step has none, so hooked products with terms run on one stream), head_slots: the slot of each logit row
    of an eager step whose logit rows are not all its rows (None: they are, as in every graph step), and head: the
    tables of those logit rows (None: none of them has an adapter)."""

    entries: torch.Tensor
    rows: torch.Tensor
    n: int
    split: bool
    u: torch.Tensor
    total: int
    unit_rows: int = 32
    side_u: torch.Tensor | None = None
    head_slots: list[int] | None = None
    head: "StepTables | None" = None


class LoraRuntime:
    """The LoRA state of one rank for a model whose decoder Linears have checkpoint names under prefix (the text
    prefix + "layers."). hidden: the widest input of a hooked Linear without an input shard (the hidden size).
    site_groups: per hooked Linear, the most rank groups of one loaded adapter there; with the step's rows it bounds
    the grids of the launches (a step with more work loops over it; the grid never changes the bits)."""

    def __init__(self, model, prefix: str, hidden: int, device, budget: int | None = None):
        self.device = torch.device(device)
        self.budget = budget
        self.prefix = prefix
        linears = [lin for lin in find_linears(model)
                   if lin.row_map and (getattr(lin, "kind", "linear") in ("embedding", "head") or
                                       all(m.startswith(f"{prefix}layers.") for m, *_ in lin.row_map))]
        experts = [site for m in find_moes(model) if m.prefix.startswith(f"{prefix}layers.")
                   for site in expert_sites(m, prefix)]
        self.layout = SlotLayout(linears + experts)
        self.expert_sites = {(id(s.linear.moe), s.linear.proj): s for s in self.layout.sites
                             if isinstance(s.linear, ExpertSite)}
        n = len(self.layout.sites)
        self.parts = torch.zeros(SLOTS * self.layout.stride * kernels.LORA_PART_DTYPE.itemsize, dtype=torch.uint8,
                                 device=self.device)
        self.heads = torch.zeros(SLOTS * n * 2, dtype=torch.int32, device=self.device)
        self.adapters: dict[str, Resident] = {}
        self.site_groups: dict[int, int] = {}
        self.slot_mix: list[tuple | None] = [None] * SLOTS
        self.slot_of: dict[tuple, int] = {}
        self.slot_cols = [0] * SLOTS
        self.slot_age = [0] * SLOTS
        self.clock = 0
        widest = max([hidden] + [lin.cols[1] - lin.cols[0] for lin in linears if lin.cols is not None])
        self.chunks = -(-widest // kernels.LORA_CHUNK)
        rows = kernels.LORA_TILE_ROWS
        self.u = torch.zeros(rows, LORA_U_COLS, dtype=torch.float32, device=self.device)
        self.ws = torch.zeros(self.chunks, rows, LORA_U_COLS, dtype=torch.float32, device=self.device)
        self.tickets = kernels.lora_tickets(self.device)
        side = [lin for lin in linears if getattr(lin, "side", False)]
        self.side_chunks = -(-max([hidden if lin.cols is None else lin.cols[1] - lin.cols[0] for lin in side],
                                  default=0) // kernels.LORA_CHUNK)
        self.side_u = self.side_ws = self.side_tickets = None
        if side:
            self.side_u = torch.zeros(rows, LORA_U_COLS, dtype=torch.float32, device=self.device)
            self.side_ws = torch.zeros(self.side_chunks, rows, LORA_U_COLS, dtype=torch.float32, device=self.device)
            self.side_tickets = kernels.lora_tickets(self.device)
        self.on_side = False
        self.step: StepTables | None = None
        self.host: HostExperts = HostExperts(self)

    def nbytes(self) -> int:
        """GPU bytes of the tables and workspaces (without the adapters)."""
        return sum(t.numel() * t.element_size() for t in (self.parts, self.heads, self.u, self.ws, self.tickets,
                                                          self.side_u, self.side_ws, self.side_tickets)
                   if t is not None)

    def add(self, adapter: lora_io.Adapter, host: bool = False) -> Resident:
        """Place adapter's parts on this rank's Linears (FP16 A and B rows in GPU memory; host: in pinned host memory,
        for _to_gpu). AdapterRefused when a term reaches no hooked Linear (an adapter never runs in part)."""
        if adapter.name in self.adapters:
            raise lora_io.AdapterRefused(f"an adapter named {adapter.name} is loaded already")
        terms = {t.module: t for t in adapter.terms if t.kind in SITE_KINDS}
        expert_terms = {(t.module, t.part): t for t in adapter.terms if t.kind == "experts"}
        res = Resident(adapter.name, adapter.sha256)
        reached, shared, counted = set(), {}, set()
        device = torch.device("cpu") if host else self.device
        for site in self.layout.sites:
            if isinstance(site.linear, ExpertSite):
                parts = expert_parts(site.linear, expert_terms, device)
                reached.update(key for key in site.linear.row_map if key in expert_terms)
            else:
                parts = linear_parts(site.linear, terms, self.prefix, device, shared)
                reached.update(term_name(m, self.prefix) for m, *_ in site.linear.row_map
                               if term_name(m, self.prefix) in terms)
            if parts:
                res.parts[site.index] = parts
                for p in parts:
                    res.nbytes += p.b_rows.numel() * 2 + (p.a.numel() * 2 if id(p.a) not in counted else 0)
                    counted.add(id(p.a))
        missing = sorted(key if isinstance(key, str) else ".".join(key)
                         for key in set(terms) | set(expert_terms) if key not in reached)
        if missing:
            raise lora_io.AdapterRefused(f"{missing[0]}: no projection of this model takes this adapter term")
        if host:
            self._pin(res)
            for part, a, b_rows in res.host:
                part.a, part.b_rows = a, b_rows
            res.on_gpu = False
        self.adapters[adapter.name] = res
        self.host.add(res)
        for i, parts in res.parts.items():
            self.site_groups[i] = max(self.site_groups.get(i, 0), sum((p.rank + 7) // 8 for p in parts))
        return res

    def gpu_bytes(self) -> int:
        """Bytes of the adapters whose parts are in GPU memory."""
        return sum(a.nbytes for a in self.adapters.values() if a.on_gpu)

    def spare(self) -> int:
        """GPU bytes that the budget keeps free beside the adapters in GPU memory, for the adapters that come in from
        host memory (the engine leaves them out of the KV cache): the budget, at most the bytes of all adapters, less
        the bytes in GPU memory."""
        return max(0, min(self.budget, sum(a.nbytes for a in self.adapters.values())) - self.gpu_bytes())

    def fits(self, mixes) -> bool:
        """Whether mixes can run in one step: at most SLOTS mixes, and their adapters fit the GPU budget together."""
        live = {m for m in mixes if m}
        names = {n for m in live for n, _ in m}
        return len(live) <= SLOTS and (self.budget is None or
                                       sum(self.adapters[n].nbytes for n in names) <= self.budget)

    def profile_stack(self) -> tuple:
        """The adapter stack of the start's profile run (Engine._measure_reserve), so that the measured activation
        peak holds the LoRA workspaces of a step: the adapters in GPU memory with the most bytes, up to LORA_STACK of
        them whose bytes fit the budget together, each at weight 1."""
        from .lora_mix import LORA_STACK

        out, used = [], 0
        for name, res in sorted(self.adapters.items(), key=lambda kv: -kv[1].nbytes):
            if res.on_gpu and len(out) < LORA_STACK and (self.budget is None or used + res.nbytes <= self.budget):
                out.append((name, 1.0))
                used += res.nbytes
        return tuple(out)

    def key(self, mix: tuple) -> str:
        """The prefix-cache key of a mix (lora_mix.stack_key of the adapters' digests)."""
        return stack_key([(self.adapters[n].sha256, w) for n, w in mix])

    def slots_for(self, mixes: list[tuple]) -> tuple[list[int], list[tuple]]:
        """The slot of each row's mix (() or None: no adapter, -1), and the operations that every rank applies
        (apply_ops) before the step: ("evict", name) moves an idle adapter to host memory, least recently used first,
        until the step's adapters fit the GPU budget; ("write", slot, mix) writes a new mix into a slot (a free slot,
        else the one that no row of this step uses and that ran longest ago). ValueError when the step holds more
        mixes than SLOTS or more adapter bytes than the budget (admission, fits, keeps steps below both)."""
        self.clock += 1
        live = {m for m in mixes if m}
        if len(live) > SLOTS:
            raise ValueError(f"{len(live)} adapter mixes in one step; at most {SLOTS} run at once")
        needed = {n for m in live for n, _ in m}
        for n in needed:
            self.adapters[n].used = self.clock
        ops: list[tuple] = [("evict", n) for n in self._evictions(needed)]
        writes, out = [], []
        for m in mixes:
            if not m:
                out.append(-1)
                continue
            s = self.slot_of.get(m)
            if s is None:
                taken = {self.slot_of[x] for x in live if x in self.slot_of}
                free = [i for i in range(SLOTS) if i not in taken]
                s = min(free, key=lambda i: (self.slot_mix[i] is not None, self.slot_age[i]))
                if self.slot_mix[s] is not None:
                    self.slot_of.pop(self.slot_mix[s], None)
                self.slot_mix[s] = m
                self.slot_of[m] = s
                writes.append((s, m))
            self.slot_age[s] = self.clock
            out.append(s)
        return out, ops + [("write", s, m) for s, m in writes]

    def _evictions(self, needed: set[str]) -> list[str]:
        """The idle adapters (not in needed) to move to host memory, least recently used first, so that needed fits
        the budget."""
        if self.budget is None:
            return []
        want = sum(self.adapters[n].nbytes for n in needed)
        if want > self.budget:
            raise ValueError(f"the adapters of one step need {want} bytes; the LoRA budget is {self.budget}")
        free = self.budget - self.gpu_bytes()
        need = sum(self.adapters[n].nbytes for n in needed if not self.adapters[n].on_gpu)
        out = []
        for a in sorted((a for a in self.adapters.values() if a.on_gpu and a.name not in needed),
                        key=lambda a: a.used):
            if free >= need:
                break
            out.append(a.name)
            free += a.nbytes
        return out

    def apply_ops(self, ops: list[tuple]) -> None:
        """Apply the operations of slots_for on this rank, in order (on the current stream)."""
        for op in ops:
            if op[0] == "evict":
                self._to_host(op[1])
            else:
                self.write(op[1], op[2])

    @staticmethod
    def _pin(res: Resident) -> None:
        """Fill res.host with pinned host copies of res's parts, unless it has them (an A that parts share is copied
        once and stays shared)."""
        if res.host:
            return
        pinned: dict[int, tuple] = {}
        for parts in res.parts.values():
            for p in parts:
                if id(p.a) not in pinned:
                    pinned[id(p.a)] = (p.a, p.a.cpu().pin_memory())
                res.host.append((p, pinned[id(p.a)][1], p.b_rows.cpu().pin_memory()))

    def _to_host(self, name: str) -> None:
        """Move an adapter's parts to host memory, onto its pinned copies (Resident.host, made once), and drop the
        slots that hold it."""
        a = self.adapters[name]
        if not a.on_gpu:
            return
        self._pin(a)
        for part, a_host, b_host in a.host:
            part.a, part.b_rows = a_host, b_host
        a.on_gpu = False
        self._drop_slots(name)

    def _to_gpu(self, name: str) -> None:
        """Copy an adapter's parts from their pinned copies to GPU memory (its slots were dropped when it left); the
        pinned copies stay for the next move to host memory."""
        a = self.adapters[name]
        if a.on_gpu:
            return
        moved: dict[int, torch.Tensor] = {}
        for part, a_host, b_host in a.host:
            if id(a_host) not in moved:
                moved[id(a_host)] = a_host.to(self.device, non_blocking=True)
            part.a, part.b_rows = moved[id(a_host)], b_host.to(self.device, non_blocking=True)
        a.on_gpu = True

    def _drop_slots(self, name: str) -> None:
        """Free every slot whose mix holds adapter name."""
        n = len(self.layout.sites)
        for s, mix in enumerate(self.slot_mix):
            if mix is not None and any(a == name for a, _ in mix):
                self.slot_of.pop(mix, None)
                self.slot_mix[s] = None
                self.heads[s * n * 2:(s + 1) * n * 2].zero_()
                self.host.drop(s)

    def write(self, slot: int, mix: tuple) -> None:
        """Write the slot block of mix (adapter names and weights in stack order) into slot on this rank (one copy of
        the parts and one of the heads, on the current stream)."""
        for n, _ in mix:
            self._to_gpu(n)
        stack = [(self.adapters[n].parts, float(w)) for n, w in mix]
        parts, heads, widest = self.layout.block(stack)
        self.slot_mix[slot], self.slot_of[mix], self.slot_cols[slot] = mix, slot, widest
        size = kernels.LORA_PART_DTYPE.itemsize * self.layout.stride
        self.parts[slot * size:(slot + 1) * size].copy_(torch.from_numpy(parts.view(np.uint8)), non_blocking=False)
        n = len(self.layout.sites)
        self.heads[slot * n * 2:(slot + 1) * n * 2].copy_(torch.from_numpy(heads.reshape(-1)))
        self.host.write(slot, mix)

    def eager_step(self, row_slots: list[int], head_slots: list[int] | None = None) -> StepTables | None:
        """The step tables of an eager step (prefill, steps without a graph) whose row t uses slot row_slots[t]
        (-1: none), or None without adapter rows; u holds every row. head_slots: the slot of each logit row (None: the
        logit rows are the step's rows, in order)."""
        st = self._tables(row_slots)
        if st is not None and head_slots is not None and list(head_slots) != list(row_slots):
            st.head_slots = list(head_slots)
            st.head = self._tables(st.head_slots)
        return st

    def _tables(self, row_slots: list[int], pinned: bool = False) -> StepTables | None:
        """The StepTables of rows whose row t uses slot row_slots[t] (eager_step), or None without adapter rows.
        pinned: copy the tables from page-locked memory without a wait (for tables made while the step runs)."""
        if all(s < 0 for s in row_slots):
            return None
        used = sorted({s for s in row_slots if s >= 0})
        entries, rows = step_entries(row_slots, len(used))
        counts = entries[:, 2] - entries[:, 1]
        split = bool(counts.max() <= kernels.LORA_TILE_ROWS and len(row_slots) <= kernels.LORA_TILE_ROWS)
        if split:
            u = self.u
        else:
            cols = max(self.slot_cols[s] for s in used)
            u = torch.empty(len(row_slots), max(cols, 4), dtype=torch.float32, device=self.device)
        entries, rows = torch.from_numpy(entries), torch.from_numpy(rows)
        if pinned:
            entries, rows = entries.pin_memory(), rows.pin_memory()
        return StepTables(entries.to(self.device, non_blocking=pinned), rows.to(self.device, non_blocking=pinned),
                          len(used), split, u, len(row_slots), side_u=self.side_u if split else None)

    def graph_step(self, entries: torch.Tensor, rows: torch.Tensor, n: int, total: int | None = None) -> StepTables:
        """The step tables of a graph of up to n sequences and total rows (default n): entries and rows are its static
        device views (packed inputs); the split shrink with the shared u and workspace."""
        total = n if total is None else total
        self.reserve_rows(total)
        return StepTables(entries, rows, n, True, self.u, total, 8 if total <= SMALL_STEP else 32, self.side_u)

    def reserve_rows(self, rows: int) -> None:
        """Hold u and the workspace for steps of up to rows rows (before any capture: graphs keep the addresses)."""
        if rows > self.u.shape[0]:
            self.u = torch.zeros(rows, LORA_U_COLS, dtype=torch.float32, device=self.device)
            self.ws = torch.zeros(self.chunks, rows, LORA_U_COLS, dtype=torch.float32, device=self.device)
            if self.side_u is not None:
                self.side_u = torch.zeros(rows, LORA_U_COLS, dtype=torch.float32, device=self.device)
                self.side_ws = torch.zeros(self.side_chunks, rows, LORA_U_COLS, dtype=torch.float32,
                                           device=self.device)

    def side_ready(self) -> bool:
        """Whether the step that runs now has the side workspaces, so that hooked products with terms can run on a
        side stream in side()."""
        return self.step is not None and self.step.side_u is not None

    @contextlib.contextmanager
    def side(self):
        """A context in which hooked products take the side workspaces: for products on a side stream beside other
        hooked products (side_ready() must hold when they have terms). The side stream must finish its products
        before another side() block starts."""
        self.on_side = True
        try:
            yield
        finally:
            self.on_side = False

    def _work(self, st: StepTables) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(u, split workspace, tickets) of the products that run now: the side workspaces in side(), else the
        step's own."""
        if not self.on_side:
            return st.u, self.ws, self.tickets
        if st.side_u is None:
            raise RuntimeError("a LoRA product with terms ran in side() in a step without side workspaces")
        return st.side_u, self.side_ws, self.side_tickets

    def takes(self, linear) -> bool:
        """Whether a loaded adapter has terms on linear (a hooked Linear or LoraSite)."""
        site = self.layout.by_id.get(id(linear))
        return site is not None and self.site_groups.get(site.index, 0) > 0

    def begin(self, linear, x: torch.Tensor, st: StepTables | None = None):
        """Start the LoRA terms of linear for the step (st: other step tables than the step's, as head_terms gives):
        the shrink, before the base product (the expand in finish adds to it). Returns what finish takes, or None when
        linear takes no LoRA term (also when no loaded adapter has terms on it: then nothing launches)."""
        site = self.layout.by_id.get(id(linear))
        st = self.step if st is None else st
        if site is None or st is None or not x.is_cuda or not self.site_groups.get(site.index):
            return None
        if x.shape[0] != st.total:
            raise RuntimeError(f"a LoRA projection ({linear.row_map[0][0]}) took {x.shape[0]} rows of a step of "
                               f"{st.total}")
        if x.dtype != torch.float16:
            x = x.half()
        if x.stride(-1) != 1 or x.stride(0) % 4:
            x = x.contiguous()
        bound = self._shrink_bound(site, st, x.shape[1] if st.split else 1)
        u, ws, tickets = self._work(st)
        kernels.lora_shrink(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                            len(self.layout.sites), st.entries, st.n, st.rows, st.rows, x, u, min(bound, 65535),
                            ws if st.split else None, tickets if st.split else None)
        return site

    def _shrink_bound(self, site, st: StepTables, k: int) -> int:
        """An upper bound of the split shrink items of a step on site (row tiles x rank groups x chunks of k)."""
        tiles = min(st.total, st.n + st.total // 8)
        groups = max(self.site_groups.get(site.index, 1), 1)
        return tiles * groups * -(-k // kernels.LORA_CHUNK)

    def product(self, linear, x: torch.Tensor, out: torch.Tensor | None = None) -> tuple | None:
        """(x W^T, what finish takes) with the shrink of the step's LoRA terms of linear in the product's own launch
        (kernels.nvfp4_gemm_lora: front blocks; the same u and the same product as begin and the GEMM) when the base
        product is the NVFP4 GEMM of up to 64 rows (seventy.model.layers.Linear._product), else None: then begin runs
        the shrink before the product. finish adds the terms in both cases."""
        site = self.layout.by_id.get(id(linear))
        st = self.step
        if site is None or st is None or not st.split or not x.is_cuda or not self.site_groups.get(site.index):
            return None
        if linear.gguf is not None or linear.gemm is None or not kernels.nvfp4_lora_fits(linear.gemm, x.shape[0]):
            return None
        if x.shape[0] != st.total:
            raise RuntimeError(f"a LoRA projection ({linear.row_map[0][0]}) took {x.shape[0]} rows of a step of "
                               f"{st.total}")
        xg = linear.rot_input(x) if linear.rot_input is not None else x
        if not xg.is_contiguous():
            return None
        if x.stride(-1) != 1 or x.stride(0) % 4:
            x = x.contiguous()
        blocks = min(-(-self._shrink_bound(site, st, x.shape[1]) // 2), GEMM_SHRINK_BLOCKS)
        u, ws, tickets = self._work(st)
        lora = kernels.lora_gemm(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                                 len(self.layout.sites), st.entries, st.n, st.rows, x, u, ws, tickets, blocks)
        return kernels.nvfp4_gemm_lora(xg, linear.gemm, lora, out), site

    def expert_site(self, moe, proj: str) -> ExpertSite | None:
        """The expert site of a MoE layer's product proj ("gate_up" or "down"), or None when the layer has none."""
        site = self.expert_sites.get((id(moe), proj))
        return None if site is None else site.linear

    def expert_terms(self, moe) -> bool:
        """Whether the step that runs now adds adapter terms on the routed experts of moe: a LoRA step or graph runs
        and a loaded adapter has terms on one of its products. Adapters load at start, so the answer is the same for
        every step of a start with adapter rows: a path can take its split form (the activation outside the product)
        on it, also in a CUDA graph capture."""
        if self.step is None:
            return False
        return any(self.site_groups.get(site.index, 0) > 0 for site in
                   (self.expert_sites.get((id(moe), proj)) for proj in ("gate_up", "down")) if site is not None)

    def expert_addend(self, moe, x: torch.Tensor, ids: torch.Tensor, rows: int | None = None,
                      prow: torch.Tensor | None = None) -> torch.Tensor | None:
        """The step's adapter terms on the gate/up product of moe's routed experts alone, for a launch that applies
        the activation in its epilogue and adds them there (kernels.gguf_gemv_swiglu, kernels.gguf_gate_up): FP32
        [rows (default: the pairs), gate/up columns] in [gate | up] order, zero where a pair has no term; None when no
        loaded adapter has terms on that product (then the plain launch runs). x, ids and prow as moe_terms."""
        site = self.expert_sites.get((id(moe), "gate_up"))
        if site is None or self.step is None or not self.site_groups.get(site.index):
            return None
        cols = sum(n for *_, n in site.linear.geometry)
        out = torch.zeros(ids.numel() if rows is None else rows, cols, dtype=torch.float32, device=x.device)
        self.moe_terms(moe, "gate_up", x, out, ids, prow=prow)
        return out

    def moe_terms(self, moe, proj: str, x: torch.Tensor, y: torch.Tensor, ids: torch.Tensor,
                  prow: torch.Tensor | None = None, pair_weight: torch.Tensor | None = None) -> None:
        """Add the step's terms of adapters on the routed experts of moe to y, the API of every expert format: proj
        "gate_up": y is the product before the activation (FP16 or FP32, [gate | up] halves, or the one part of a
        layer without a gate) and x the token rows of the step; proj "down": y is the product after it (FP32 with the
        pair weights in, then pass the same pair_weight; or FP16 without them) and x its input rows (row = row of y).
        Pair p = t top_k + j of token row t picks expert ids[p] (global; ids outside the layer's [e0, e1), -1
        included, are skipped); its row of y is prow[p] (-1: none) or p. Nothing when no adapter of the step has such
        terms."""
        site = self.expert_sites.get((id(moe), proj))
        st = self.step
        if site is None or st is None or not x.is_cuda or not self.site_groups.get(site.index):
            return
        if x.shape[0] != (st.total if proj == "gate_up" else y.shape[0]):
            raise RuntimeError(f"routed-expert LoRA terms of {site.linear.module} took {x.shape[0]} rows")
        ids = ids.reshape(-1)
        ids = ids if ids.dtype == torch.int32 else ids.int()
        prow = None if prow is None else (prow if prow.dtype == torch.int32 else prow.int())
        u = torch.empty(y.shape[0], st.u.shape[1], dtype=torch.float32, device=self.device)
        picks = st.total * moe.top_k
        groups = max(self.site_groups.get(site.index, 1), 1)
        args = (self.parts, site.offset, self.layout.stride, self.heads, site.index, len(self.layout.sites),
                st.entries, st.n, st.rows, ids, moe.top_k, moe.e0, moe.e1, prow)
        kernels.lora_moe_shrink(*args, x if x.stride(-1) == 1 and x.stride(0) % 4 == 0 else x.contiguous(),
                                proj == "down", u, min(picks * groups, 65535))
        kernels.lora_moe_expand(*args, u, y, pair_weight, min(-(-picks * -(-y.shape[1] // 32) // 4), 65535))

    def finish(self, site, y: torch.Tensor, st: StepTables | None = None) -> None:
        """Add the LoRA terms that begin started to the base product y (after the shrink; st as begin took it)."""
        st = self.step if st is None else st
        if y.shape[0] != st.total:
            raise RuntimeError(f"a LoRA projection gave {y.shape[0]} rows of a step of {st.total}")
        units = min(st.total, st.n + st.total // st.unit_rows)
        kernels.lora_expand(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                            len(self.layout.sites), st.entries, st.n, st.rows, self._work(st)[0], y,
                            min(units * -(-y.shape[1] // 128), 65535), unit_rows=st.unit_rows)

    def embed_terms(self, linear, ids: torch.Tensor, y: torch.Tensor) -> None:
        """Add the step's LoRA terms on the token embedding (linear: its LoraSite) to y, the embedding rows of the
        step's tokens ids (FP16 [rows, hidden]): u = A[:, token] for each row (lora_gather), then the expand as for a
        Linear. Nothing when no loaded adapter has such terms."""
        site = self.layout.by_id.get(id(linear))
        st = self.step
        if site is None or st is None or not y.is_cuda or not self.site_groups.get(site.index):
            return
        if y.shape[0] != st.total or ids.numel() != st.total:
            raise RuntimeError(f"LoRA embedding terms took {y.shape[0]} rows of a step of {st.total}")
        tokens = ids.reshape(-1)
        tokens = (tokens if tokens.dtype == torch.int32 else tokens.int()).contiguous()
        kernels.lora_gather(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                            len(self.layout.sites), st.entries, st.n, tokens, st.rows, st.rows, linear.vocab,
                            self._work(st)[0], min(st.n * LORA_STACK, 65535))
        self.finish(site, y)

    def head_terms(self, linear, x: torch.Tensor, y: torch.Tensor, row0: int) -> None:
        """Add the step's LoRA terms on the output head (linear: its LoraSite, this rank's span of the vocabulary) to
        y, this rank's FP32 logits of x, the step's logit rows row0 .. row0 + rows - 1 (the head's input, FP16).
        A graph step's logit rows are its rows; an eager step's are its head_slots. Nothing when no loaded adapter
        has such terms or no row of x has an adapter."""
        site = self.layout.by_id.get(id(linear))
        st = self.step
        if site is None or st is None or not x.is_cuda or not self.site_groups.get(site.index):
            return
        if st.head_slots is not None:
            whole = row0 == 0 and x.shape[0] == len(st.head_slots)
            st = st.head if whole else self._tables(st.head_slots[row0:row0 + x.shape[0]], pinned=True)
            if st is None:
                return
        elif row0 or x.shape[0] != st.total:
            raise RuntimeError(f"LoRA head terms took the logit rows {row0} .. {row0 + x.shape[0] - 1} of a step of "
                               f"{st.total} rows")
        token = self.begin(linear, x, st)
        if token is not None:
            self.finish(token, y, st)

    def run(self, step: StepTables | None):
        """A context in which hooked Linears add the LoRA terms of step (None: no LoRA)."""
        return _Active(self, step)


class _Active:
    def __init__(self, runtime: LoraRuntime, step: StepTables | None):
        self.runtime: LoraRuntime = runtime
        self.step = step

    def __enter__(self):
        if self.step is not None:
            self.runtime.step = self.step
            self.runtime.host.begin(self.step)
            layers.LORA_HOOK.runtime = self.runtime
        return self

    def __exit__(self, *exc):
        if self.step is not None:
            layers.LORA_HOOK.runtime = None
            self.runtime.step = None
            self.runtime.host.begin(None)
        return False


def text_prefix(model) -> str:
    """The checkpoint prefix of the decoder layers of a model (the part of its Linears' module names before
    "layers.N."), the one that most Linears have."""
    counts: dict[str, int] = {}
    for lin in find_linears(model):
        for module, *_ in lin.row_map:
            at = module.find("layers.")
            if at >= 0 and (at == 0 or module[at - 1] == ".") and module[at + 7:at + 8].isdigit():
                counts[module[:at]] = counts.get(module[:at], 0) + 1
    return max(counts, key=counts.get) if counts else ""


def start(model, model_path: str, modules: list[tuple[str, str]], hidden: int, device,
          budget: int | None = None) -> LoraRuntime:
    """The LoRA runtime of a rank's model with the adapters modules [(name, path)] read and placed (every rank reads
    the files itself). budget: GPU bytes for adapters (None: room for all of them, as they take it after the load);
    with a budget the adapters go to pinned host memory first and then to the GPU, the largest first, while they
    fit (the start's profile run, profile_stack, then measures the largest stack that fits), and the others wait in
    host memory. AdapterRefused names the adapter and the reason, also an adapter larger than the budget."""
    from pathlib import Path

    from . import families

    raw = families.folder_config(Path(model_path)) or {}
    family = families.for_raw(raw)
    problem = lora_io.runtime_problem(family)
    if problem:
        raise lora_io.AdapterRefused(problem)
    runtime = LoraRuntime(model, text_prefix(model), hidden, device)
    for name, path in modules:
        try:
            res = runtime.add(lora_io.read(path, family, raw, name=name), host=budget is not None)
        except lora_io.AdapterRefused as e:
            raise lora_io.AdapterRefused(f"adapter {name}: {e}") from e
        if budget is not None and res.nbytes > budget:
            raise lora_io.AdapterRefused(f"adapter {name} needs {res.nbytes / 2**20:.1f} MiB of GPU memory; the "
                                         f"adapter memory (--lora-memory) is {budget / 2**20:.1f} MiB")
    if budget is not None:
        for res in sorted(runtime.adapters.values(), key=lambda a: -a.nbytes):
            if runtime.gpu_bytes() + res.nbytes <= budget:
                runtime._to_gpu(res.name)
    runtime.budget = runtime.gpu_bytes() if budget is None else budget
    torch.cuda.synchronize(runtime.device)
    return runtime
