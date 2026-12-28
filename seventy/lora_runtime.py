"""The device side of multi-adapter LoRA on one rank (each tensor-parallel rank holds one): the adapters' parts in GPU
memory, the mix slots and their tables, the workspaces, and the hook that Linear.__call__ runs (seventy.model.layers
LORA_HOOK) while a LoRA step or a LoRA graph runs.

A mix (an ordered stack of (adapter name, weight)) takes one of SLOTS slots while rows use it; its slot block (the
parts of every hooked Linear, seventy.lora_mix.SlotLayout) is written once, when the mix takes the slot, on the stream
before the step. Steps write only their step table (rows of each slot). CUDA graphs of the LoRA set read the slot
tables, the step table and the workspaces at fixed addresses, so loads, new mixes and new row counts never need a new
capture. Steps without adapter rows replay the plain graphs, which hold no LoRA launch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import lora as lora_io
from .lora_mix import LORA_U_COLS, SlotLayout, find_linears, linear_parts, stack_key, step_entries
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


@dataclass
class Resident:
    """A loaded adapter: its name, content digest, parts by site index (lora_mix.LinearPart lists), GPU bytes,
    whether its parts are in GPU memory (else in pinned host memory) and the step clock of its last use."""

    name: str
    sha256: str
    parts: dict[int, list] = field(default_factory=dict)
    nbytes: int = 0
    on_gpu: bool = True
    used: int = 0


@dataclass
class StepTables:
    """The LoRA inputs of one step: the step table (int32 [entries, 4]), its row list (int32), the entry count of
    the launches, whether every entry has at most kernels.LORA_TILE_ROWS rows (split shrink), u for its rows, the
    rows of the step (a hooked Linear must take them all) and the expand's rows per unit (8 for steps of up to
    SMALL_STEP rows: more blocks at once; else 32: B read once per 32 rows)."""

    entries: torch.Tensor
    rows: torch.Tensor
    n: int
    split: bool
    u: torch.Tensor
    total: int
    unit_rows: int = 32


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
                   if lin.row_map and all(m.startswith(f"{prefix}layers.") for m, *_ in lin.row_map)]
        self.layout = SlotLayout(linears)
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
        self.step: StepTables | None = None

    def nbytes(self) -> int:
        """GPU bytes of the tables and workspaces (without the adapters)."""
        return sum(t.numel() * t.element_size() for t in (self.parts, self.heads, self.u, self.ws, self.tickets))

    def add(self, adapter: lora_io.Adapter) -> Resident:
        """Place adapter's parts on this rank's Linears (FP16 A and B rows in GPU memory). AdapterRefused when a term
        reaches no hooked Linear (an adapter never runs in part)."""
        if adapter.name in self.adapters:
            raise lora_io.AdapterRefused(f"an adapter named {adapter.name} is loaded already")
        terms = {t.module: t for t in adapter.terms}
        bad = [t for t in adapter.terms if t.kind != "linear"]
        if bad:
            raise lora_io.AdapterRefused(f"{bad[0].module}: {bad[0].kind} terms do not run in this model yet")
        res = Resident(adapter.name, adapter.sha256)
        reached = set()
        for site in self.layout.sites:
            parts = linear_parts(site.linear, terms, self.prefix, self.device)
            if parts:
                res.parts[site.index] = parts
                res.nbytes += sum(p.a.numel() * 2 + p.b_rows.numel() * 2 for p in parts)
                reached.update(m[len(self.prefix):] for m, *_ in site.linear.row_map
                               if m[len(self.prefix):] in terms)
        missing = sorted(set(terms) - reached)
        if missing:
            raise lora_io.AdapterRefused(f"{missing[0]}: no projection of this model takes this adapter term")
        self.adapters[adapter.name] = res
        for i, parts in res.parts.items():
            self.site_groups[i] = max(self.site_groups.get(i, 0), sum((p.rank + 7) // 8 for p in parts))
        return res

    def remove(self, name: str) -> None:
        """Drop an adapter and every slot whose mix holds it (the caller refuses the unload while requests use it)."""
        self._drop_slots(name)
        self.adapters.pop(name)

    def gpu_bytes(self) -> int:
        """Bytes of the adapters whose parts are in GPU memory."""
        return sum(a.nbytes for a in self.adapters.values() if a.on_gpu)

    def fits(self, mixes) -> bool:
        """Whether mixes can run in one step: at most SLOTS mixes, and their adapters fit the GPU budget together."""
        live = {m for m in mixes if m}
        names = {n for m in live for n, _ in m}
        return len(live) <= SLOTS and (self.budget is None or
                                       sum(self.adapters[n].nbytes for n in names) <= self.budget)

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

    def _to_host(self, name: str) -> None:
        """Move an adapter's parts to pinned host memory and drop the slots that hold it."""
        a = self.adapters[name]
        if not a.on_gpu:
            return
        for parts in a.parts.values():
            for p in parts:
                p.a, p.b_rows = p.a.cpu().pin_memory(), p.b_rows.cpu().pin_memory()
        a.on_gpu = False
        self._drop_slots(name)

    def _to_gpu(self, name: str) -> None:
        """Copy an adapter's parts back to GPU memory (its slots were dropped when it left)."""
        a = self.adapters[name]
        if a.on_gpu:
            return
        for parts in a.parts.values():
            for p in parts:
                p.a = p.a.to(self.device, non_blocking=True)
                p.b_rows = p.b_rows.to(self.device, non_blocking=True)
        a.on_gpu = True

    def _drop_slots(self, name: str) -> None:
        """Free every slot whose mix holds adapter name."""
        n = len(self.layout.sites)
        for s, mix in enumerate(self.slot_mix):
            if mix is not None and any(a == name for a, _ in mix):
                self.slot_of.pop(mix, None)
                self.slot_mix[s] = None
                self.heads[s * n * 2:(s + 1) * n * 2].zero_()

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

    def eager_step(self, row_slots: list[int]) -> StepTables | None:
        """The step tables of an eager step (prefill, steps without a graph) whose row t uses slot row_slots[t]
        (-1: none), or None without adapter rows; u holds every row."""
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
        return StepTables(torch.from_numpy(entries).to(self.device), torch.from_numpy(rows).to(self.device),
                          len(used), split, u, len(row_slots))

    def graph_step(self, entries: torch.Tensor, rows: torch.Tensor, n: int, total: int | None = None) -> StepTables:
        """The step tables of a graph of up to n sequences and total rows (default n): entries and rows are its static
        device views (packed inputs); the split shrink with the shared u and workspace."""
        total = n if total is None else total
        self.reserve_rows(total)
        return StepTables(entries, rows, n, True, self.u, total, 8 if total <= SMALL_STEP else 32)

    def reserve_rows(self, rows: int) -> None:
        """Hold u and the workspace for steps of up to rows rows (before any capture: graphs keep the addresses)."""
        if rows > self.u.shape[0]:
            self.u = torch.zeros(rows, LORA_U_COLS, dtype=torch.float32, device=self.device)
            self.ws = torch.zeros(self.chunks, rows, LORA_U_COLS, dtype=torch.float32, device=self.device)

    def begin(self, linear, x: torch.Tensor):
        """Start the LoRA terms of linear for the step: the shrink, before the base product (the expand in finish
        adds to it). Returns what finish takes, or None when linear takes no LoRA term."""
        site = self.layout.by_id.get(id(linear))
        st = self.step
        if site is None or st is None or not x.is_cuda:
            return None
        if x.shape[0] != st.total:
            raise RuntimeError(f"a LoRA projection ({linear.row_map[0][0]}) took {x.shape[0]} rows of a step of "
                               f"{st.total}")
        if x.stride(-1) != 1 or x.stride(0) % 4:
            x = x.contiguous()
        bound = self._shrink_bound(site, st, x.shape[1] if st.split else 1)
        kernels.lora_shrink(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                            len(self.layout.sites), st.entries, st.n, st.rows, st.rows, x, st.u, min(bound, 65535),
                            self.ws if st.split else None, self.tickets if st.split else None)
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
        if site is None or st is None or not st.split or not x.is_cuda:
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
        lora = kernels.lora_gemm(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                                 len(self.layout.sites), st.entries, st.n, st.rows, x, st.u, self.ws, self.tickets,
                                 blocks)
        return kernels.nvfp4_gemm_lora(xg, linear.gemm, lora, out), site

    def finish(self, site, y: torch.Tensor) -> None:
        """Add the LoRA terms that begin started to the base product y (after the shrink)."""
        st = self.step
        if y.shape[0] != st.total:
            raise RuntimeError(f"a LoRA projection gave {y.shape[0]} rows of a step of {st.total}")
        units = min(st.total, st.n + st.total // st.unit_rows)
        kernels.lora_expand(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                            len(self.layout.sites), st.entries, st.n, st.rows, st.u, y,
                            min(units * -(-y.shape[1] // 128), 65535), unit_rows=st.unit_rows)

    def apply(self, linear, x: torch.Tensor, y: torch.Tensor) -> None:
        """Add the step's LoRA terms of linear to y (begin and finish in one call, after the base product)."""
        site = self.begin(linear, x)
        if site is not None:
            self.finish(site, y)

    def run(self, step: StepTables | None):
        """A context in which hooked Linears add the LoRA terms of step (None: no LoRA)."""
        return _Active(self, step)


class _Active:
    def __init__(self, runtime: LoraRuntime, step: StepTables | None):
        self.runtime, self.step = runtime, step

    def __enter__(self):
        if self.step is not None:
            self.runtime.step = self.step
            layers.LORA_HOOK.runtime = self.runtime
        return self

    def __exit__(self, *exc):
        if self.step is not None:
            layers.LORA_HOOK.runtime = None
            self.runtime.step = None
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
    the files itself). budget: GPU bytes for adapters (None: the start adapters' bytes; the others wait in pinned host
    memory). AdapterRefused names the adapter and the reason."""
    from pathlib import Path

    from . import families

    raw = families.folder_config(Path(model_path)) or {}
    family = families.for_raw(raw)
    runtime = LoraRuntime(model, text_prefix(model), hidden, device)
    for name, path in modules:
        try:
            runtime.add(lora_io.read(path, family, raw, name=name))
        except lora_io.AdapterRefused as e:
            raise lora_io.AdapterRefused(f"adapter {name}: {e}") from e
        if budget is not None and runtime.gpu_bytes() > budget:
            runtime._to_host(name)
    runtime.budget = runtime.gpu_bytes() if budget is None else budget
    torch.cuda.synchronize(runtime.device)
    return runtime
