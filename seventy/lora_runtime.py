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
from .lora_mix import (LORA_STACK, LORA_U_COLS, PART_RANK, LinearPart, SlotLayout, find_linears, linear_parts,
                       stack_key, step_entries)
from . import ops
from .model import layers
from .ops import kernels

SLOTS = 64
"""Mix slots of a rank: at most this many different mixes run at once."""

assert lora_io.NORM_TABLE_ROWS == SLOTS + 1

SMALL_STEP = 16
"""Graph steps of up to this many rows take expand units of 8 rows (a mix's B is read at most twice)."""

COPY_PAIR_ROWS = 64
"""Eager steps of up to this many rows (and every graph step) add the whole copies of routed experts per pick
(kernels.lora_pool_dense: one fixed sum order per pick, so a row has the same bits in a graph and in an eager step);
larger eager steps run one product per copied expert."""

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


def first_shard(lin) -> bool:
    """Whether a site's product holds the shard of the first input columns (or all of them): the shard that adds a
    bias when the all-reduce after a row-parallel product sums the shards."""
    cols = getattr(lin, "cols", None)
    return cols is None or cols[0] == 0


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
    comes from the layer). terms maps (module, part) to the adapter's "experts" Terms; a term of a rank above
    lora_mix.PART_RANK takes several parts, as linear_parts makes them. AdapterRefused when a term does not fit the
    experts' shapes."""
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
        for k0 in range(0, term.rank, PART_RANK):
            k1 = min(k0 + PART_RANK, term.rank)
            a = term.a[moe.e0:moe.e1, k0:k1].to(device=device, dtype=torch.float16).contiguous()
            b = torch.stack([kernels.lora_b_rows(term.b[e, :, k0:k1].to(device=device, dtype=torch.float16))
                             for e in range(moe.e0, moe.e1)])
            out.append(LinearPart(a, b, k1 - k0, y_col, n, term.scale))
    return out


@dataclass
class SiteCopy:
    """An adapter's whole module copies on one site (lora.SavedWeight), only the rows that differ from the base
    module: a product site (linear, router, head) has cols, the output columns of the product that they replace
    (int64), values [cols, inputs] (FP16; FP32 on a router; None: no column is replaced) and bias (FP32 [cols] or
    None); the embedding site has cols, the row of values of each token (int32 [vocab], -1: the base row), and values
    [rows, hidden] FP16. add_cols and add: FP32 values that the adapter adds to those columns (a trained bias, or
    the scaled bias of lora_B), or None."""

    cols: torch.Tensor | None
    values: torch.Tensor | None
    bias: torch.Tensor | None = None
    add_cols: torch.Tensor | None = None
    add: torch.Tensor | None = None

    def tensors(self) -> list[str]:
        """The names of the tensor fields that are set (for the moves between GPU and host memory)."""
        return [n for n in ("cols", "values", "bias", "add_cols", "add") if getattr(self, n) is not None]

    def replaced(self, cols: torch.Tensor, values: torch.Tensor, bias: torch.Tensor | None) -> None:
        """Replace the columns cols of the product too, with the product of values (and bias: FP32 or None)."""
        if self.values is None:
            self.cols, self.values, self.bias = cols, values, bias
            return
        if bias is not None or self.bias is not None:
            zeros = torch.zeros
            bias = bias if bias is not None else zeros(cols.numel(), dtype=torch.float32, device=cols.device)
            self.bias = self.bias if self.bias is not None else zeros(self.cols.numel(), dtype=torch.float32,
                                                                       device=cols.device)
            self.bias = torch.cat([self.bias, bias])
        self.cols, self.values = torch.cat([self.cols, cols]), torch.cat([self.values, values])

    def added(self, cols: torch.Tensor, values: torch.Tensor) -> None:
        """Add values (FP32) to the columns cols of the product too."""
        self.add_cols = cols if self.add_cols is None else torch.cat([self.add_cols, cols])
        self.add = values if self.add is None else torch.cat([self.add, values])

    def nbytes(self) -> int:
        """Bytes of the tensors."""
        return sum(getattr(self, n).numel() * getattr(self, n).element_size() for n in self.tensors())


@dataclass
class CopyStep:
    """The rows of an eager step whose mixes hold adapters with whole module copies (rows, int64 on the device) and,
    for each such adapter, its weight in each of these rows (coef: name -> FP32 [rows], 0 where a row's mix does not
    hold it). A graph step (LoraRuntime.graph_copy) has every row of the step in rows, the weights of every adapter
    with copies (0 in the other rows) and mask: the rows whose mixes hold such adapters (bool on the device); the
    copies change only those rows, so the other rows keep their bits."""

    rows: torch.Tensor
    coef: dict[str, torch.Tensor]
    groups: list = field(default_factory=list)
    """The rows of each mix: [(rows int64 on the device, {adapter: its weight in the mix}, the mix slot of its first
    row)] (norm_groups). None in a graph step."""
    mask: torch.Tensor | None = None
    present: dict[str, torch.Tensor] = field(default_factory=dict)
    """Graph steps: per adapter, whether a row of the step has it (bool scalar on the device)."""
    lanes: list = field(default_factory=list)
    """Graph steps: the norm lanes of the step (LoraRuntime.graph_copy): [(rows int64 [rows of the step]: the rows
    of the lane's mix slot, then its first row again; the slot int64 [1])]."""
    norm_index: torch.Tensor | None = None
    """The row of each step row in the norm tables (int32 on the device: its mix slot, SLOTS without a mix;
    LoraRuntime.row_norms), made once per step."""

    def part(self, first: int, end: int) -> "CopyStep":
        """The CopyStep of the entries first .. end - 1 of rows (a row range of LoraRuntime.spans): their rows,
        weights and mask; groups, presence, lanes and norm index of the whole step. Itself for the whole range."""
        if first == 0 and end == self.rows.numel():
            return self
        return CopyStep(self.rows[first:end], {n: c[first:end] for n, c in self.coef.items()}, self.groups,
                        None if self.mask is None else self.mask[first:end], self.present, self.lanes,
                        self.norm_index)

    def keep(self, rows_mask: torch.Tensor | None, new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
        """new where an eager step would change the values (graph steps: rows_mask, [rows] or broadcastable), else
        old (eager steps: new)."""
        if self.mask is None:
            return new
        m = rows_mask
        while m.dim() < new.dim():
            m = m.unsqueeze(-1)
        return torch.where(m, new, old)


@dataclass
class _Token:
    """What begin gives finish: the site, its input rows x (FP16), whether the site takes LoRA terms in the step
    (terms: the shrink ran) and whether whole module copies apply (copy)."""

    site: object
    x: torch.Tensor
    terms: bool
    copy: bool


@dataclass
class Resident:
    """A loaded adapter: its name, content digest, parts by site index (lora_mix.LinearPart lists), GPU bytes,
    whether its parts are in GPU memory (else in pinned host memory), the step clock of its last use, and host: (part,
    A, B rows) in pinned host memory for every part once the adapter was in host memory (the parts never change, so
    a later move to host memory takes these copies again and copies nothing). copies: its whole module copies by
    site index (SiteCopy; they move with the parts, host_copies holds their pinned copies)."""

    name: str
    sha256: str
    parts: dict[int, list] = field(default_factory=dict)
    nbytes: int = 0
    on_gpu: bool = True
    used: int = 0
    host: list = field(default_factory=list)
    copies: dict[int, SiteCopy] = field(default_factory=dict)
    host_copies: list = field(default_factory=list)
    invocation: tuple[int, ...] = ()
    """The invocation tokens of an activated LoRA (lora.Adapter.invocation), else empty."""
    vision: dict[str, list] = field(default_factory=dict)
    """Its terms on the vision tower's products: product -> [(A FP16 [rank, this rank's inputs], B FP16 [this rank's
    outputs, rank], scale, first output column)], in GPU memory (they stay there when the parts move to host
    memory)."""
    norms: dict[int, torch.Tensor] = field(default_factory=dict)
    """Its whole copies of norms: id of the model's norm weight -> the weight that the copy gives (FP32, with the
    model's offset), in GPU memory."""
    host_experts: list = field(default_factory=list)
    experts: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    """Its whole copies of routed experts: expert site index -> {local expert: the copy less the layer's weight (FP16
    [outputs, inputs] of the site's product)}, in GPU memory (moe_terms adds the products of these differences)."""

    def holds_copies(self) -> bool:
        """Whether the adapter holds whole copies, trainable tokens, added values or norm copies (its requests run
        their graph steps in the copy graphs)."""
        return bool(self.copies or self.norms or self.experts)


@dataclass
class StepTables:
    """The LoRA inputs of one step: the step table (int32 [entries, 4]), its row list (int32), the entry count of
    the launches, whether every entry has at most kernels.LORA_TILE_ROWS rows (split shrink), u for its rows, the
    rows of the step (a hooked Linear must take them all), the expand's rows per unit (8 for steps of up to
    SMALL_STEP rows: more blocks at once; else 32: B read once per 32 rows), the u of the side workspaces (None:
    the step has none, so hooked products with terms run on one stream), head_slots: the slot of each logit row
    of an eager step whose logit rows are not all its rows (None: they are, as in every graph step), head: the
    tables of those logit rows (None: none of them has an adapter), and copy: the rows of the whole module copies
    (CopyStep; None: no row's adapters have copies, as in every graph step)."""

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
    copy: CopyStep | None = None
    slots: list[int] | None = None
    """The mix slot of each row (-1: none) of an eager step (None in graph steps): slot_rows."""
    _slot_rows: torch.Tensor | None = None
    row_slot: torch.Tensor | None = None
    """A graph step of a copy graph: the mix slot of each row (int32 on the device, a static input of the graph)."""
    lanes: torch.Tensor | None = None
    """A graph step of a copy graph with norm lanes: the mix slot of each lane (int32 [lanes] on the device, a
    static input of the graph; LoraRuntime.lanes_for)."""
    ranged: bool = False
    """An eager step whose LoRA terms run in row ranges (LoraRuntime.spans): u holds no row (its width is the
    step's), and finish runs the shrink and the expand of each range in a u of the range's rows."""
    parts: dict = field(default_factory=dict)
    """A ranged step: the StepTables of each row range (first, end) (None: no row of the range has an adapter)."""

    def slot_rows(self) -> torch.Tensor:
        """The mix slot of each row as an int32 device tensor (graph steps: row_slot; eager steps: made once per
        step, on the device of u)."""
        if self.row_slot is not None:
            return self.row_slot
        if self._slot_rows is None:
            self._slot_rows = torch.tensor(self.slots, dtype=torch.int32).to(self.u.device)
        return self._slot_rows


class LoraRuntime:
    """The LoRA state of one rank for a model whose decoder Linears have checkpoint names under prefix (the text
    prefix + "layers."). hidden: the widest input of a hooked Linear without an input shard (the hidden size).
    site_groups: per hooked Linear, the most rank groups of one loaded adapter there; with the step's rows it bounds
    the grids of the launches (a step with more work loops over it; the grid never changes the bits)."""

    copy_sites: frozenset[int] | set[int] = frozenset()
    """The sites where a loaded adapter has whole module copies."""
    expert_copy_sites: frozenset[int] | set[int] = frozenset()
    """The expert sites where a loaded adapter holds whole copies of routed experts."""
    norm_ids: frozenset[int] | set[int] = frozenset()
    """ids of the norm weights of which a loaded adapter holds a copy."""
    norm_sites: dict = {}
    """The model's norms that take whole copies: {name in the adapters' terms: (weight, offset)} (model.lora_norms)."""
    vision_modules: dict = {}
    """The vision tower's projections that take terms: {name: (output rows, input columns)} (lora_modules)."""
    copy_graphs: frozenset[str] | set[str] = frozenset()
    """The graph sets ("decode", "spec") that hold copy graphs (variants with the whole copies; mark_copy_graphs)."""
    graph_copies: frozenset[str] | set[str] = frozenset()
    """The adapters with copies that the copy graphs take (those loaded at their capture)."""
    norm_tables: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    """id of a norm weight that sites apply per mix (norm_groups, row_norms) and that a loaded adapter holds a copy of
    -> (the weight, its table FP32 [SLOTS + 1, *shape]): row s holds the weight of slot s's mix (_mix_norm; the weight
    itself when the mix holds no copy of it, and in row SLOTS). Made at the first step that applies the norm (outside
    a capture), written with each slot (_write_copy_slot)."""
    BASE_ROW = SLOTS
    """The row of the norm tables that holds the model's own weights (rows without a mix; the lanes of a capture)."""
    lane_norms: frozenset[int] | set[int] = frozenset()
    """ids of the norm weights whose copies apply in launches on the rows of each mix (norm_groups), recorded by the
    captures of the copy graphs: steps with rows of mixes that hold copies of them replay the copy graphs with norm
    lanes (lane_counts, lanes_for)."""
    graph_room: int | None = None
    """GPU bytes that the LoRA work of one launch group (a site's copies, its terms, a norm's copies) may take in a
    graph step (CUDA graph captures and their warm-up runs) while adapters that loaded after the start are loaded
    (plan_room); None: each launch group runs on all rows of the step."""
    eager_room: int | None = None
    """The same as graph_room for eager steps."""
    base_weight = None
    """base_weight(name, r0, r1) -> the FP32 rows [r0, r1) of a checkpoint module of the base model (its full name,
    without .weight), or None when the checkpoint has no such dense weight (FP16, BF16 or FP32): add keeps the rows of
    a whole module copy that differ from it. start sets it (base_reader); None: every row counts as different."""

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
        self.layout_hidden = hidden
        self.norm_sites = model.lora_norms() if hasattr(model, "lora_norms") else {}
        outputs = model.lora_output_norms() if hasattr(model, "lora_output_norms") else ()
        self.output_norms = frozenset(id(self.norm_sites[n][0]) for n in outputs if n in self.norm_sites)
        """ids of the norm weights whose copies apply to the norm's output (LoraRuntime.norm): they take no norm
        table."""
        self.norm_numel: dict[int, int] = {}
        """id of a norm weight or bias that a loaded adapter holds a copy of -> its number of values."""
        vision = getattr(model, "vision", None)
        self.vision_modules = vision.lora_modules() if hasattr(vision, "lora_modules") else {}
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
        self.row_width = max([widest] + [off + r1 - r0 for lin in linears if getattr(lin, "kind", "linear") in
                                         ("linear", "router") for _, r0, r1, off in lin.row_map])
        """The most values of a row of a decoder product's input or output (the row bound of norm_groups)."""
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
        self.copy_names: list[str] = []
        """The loaded adapters with whole copies, in load order (the columns of slot_coef)."""
        self.slot_coef = torch.zeros(SLOTS, 0, dtype=torch.float32, device=self.device)
        """Per mix slot, the weight of each adapter of copy_names in the slot's mix (graph copy steps)."""
        self.slot_any = torch.zeros(SLOTS, dtype=torch.bool, device=self.device)
        """Per mix slot, whether its mix holds an adapter with copies."""
        self.expert_tables: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        """Expert site index -> (tabs int64, scales FP32 [SLOTS, LORA_STACK]): per mix slot, the address of a table of
        D addresses per local expert of each adapter with copies of the site's experts, and its weight
        (kernels.lora_pool_dense)."""
        self.expert_keep: dict[int, list[torch.Tensor]] = {}
        self._unions: dict[tuple, tuple] = {}
        self._rows: dict[int, torch.Tensor] = {}
        self.slot_lane = [False] * SLOTS
        """Per mix slot, whether its mix holds a copy of a norm of lane_norms (lanes_for)."""

    def nbytes(self) -> int:
        """GPU bytes of the tables and workspaces (without the adapters)."""
        return sum(t.numel() * t.element_size() for t in (self.parts, self.heads, self.u, self.ws, self.tickets,
                                                          self.side_u, self.side_ws, self.side_tickets)
                   if t is not None) + self.norm_table_bytes()

    def norm_table_bytes(self) -> int:
        """GPU bytes of the norm tables of the loaded adapters' norm copies (norm_tables): made at first use, counted
        from the load (each norm with a copy that does not apply to the norm's output, output_norms)."""
        return sum(4 * (SLOTS + 1) * self.norm_numel.get(i, 0) for i in self.norm_ids if i not in self.output_norms)

    def room(self) -> int:
        """GPU bytes of the budget for the adapters' parts and copies: the budget less the norm tables (which stay in
        GPU memory while their adapters are loaded)."""
        return self.budget - self.norm_table_bytes()

    def plan_room(self, later, room: int, rows: int, graph_rows: int) -> None:
        """Set graph_room and eager_room for the adapters that loaded while the engine runs (later: their names; room:
        the activation reserve's bytes for their work, memory.lora_later_bytes; rows: the most rows of an eager
        step; graph_rows: the most rows of a graph step, 0 without CUDA graphs). Without such adapters both are
        None: the work runs on whole steps, as the start's profile run measured it. Else a launch group whose work
        does not fit its room runs in row ranges (spans): the graph captures (their memory pool keeps what they take)
        get half of room when the engine has CUDA graphs, eager steps the rest, each less the work that does not run
        in ranges (fixed_bytes)."""
        later = [n for n in later if n in self.adapters]
        if not later:
            self.graph_room = self.eager_room = None
            return
        graph = room // 2 if graph_rows else 0
        self.eager_room = max(0, room - graph - max(self.fixed_bytes(n, rows) for n in later))
        self.graph_room = max(0, graph - max(self.fixed_bytes(n, graph_rows, True) for n in later)) if graph_rows \
            else self.eager_room

    def fixed_bytes(self, name: str, rows: int, graph: bool = False) -> int:
        """GPU bytes of the LoRA work of the loaded adapter name that does not run in row ranges, in a step of rows
        rows (the largest of them; they never run at once): the FP32 terms of a gate/up product of routed experts
        that a fused expert launch takes whole (expert_addend; the GPU expert pool's W1 terms), the FP32 products of
        the expert copies on the pool's down picks (top-k picks per row; these launches take steps of up to
        moe.SMALL_TOKENS rows; the prompt launch of a layer with lora_prompt_addend all rows of a graph step, while
        in eager steps it runs in token ranges, prompt_spans), and the FP32 form of one routed-expert copy that the
        per-expert product of an eager step reads (_expert_copies)."""
        from .model.moe import SMALL_TOKENS

        res = self.adapters[name]
        out = 0
        for site in self.expert_sites.values():
            lin = site.linear
            if (lin.proj == "gate_up" and site.index in res.parts) or site.index in res.experts:
                r = rows if graph and getattr(lin.moe, "lora_prompt_addend", False) else min(rows, SMALL_TOKENS)
                out = max(out, r * lin.moe.top_k * sum(n for *_, n in lin.geometry) * 4)
        for store in res.experts.values():
            out = max([out] + [d.numel() * 4 for d in store.values()])
        return out

    def spans(self, rows: int, row_bytes: int, fixed: int = 0, tables: bool = False) -> list[tuple[int, int]]:
        """The row ranges [(first, end)] of a launch group of rows rows whose work takes row_bytes bytes per row and
        fixed bytes per range: [(0, rows)] when the room of the step that runs now (graph_room in graph steps, else
        eager_room) is None or holds it all, else ranges of the most rows that fit the room, at least one; tables: as
        a power of two (the terms of the sites of a step then share the step tables of their ranges). The launches
        are row-wise, so a row gets the same bits in a range as in the whole step (in the row-invariant mode also
        the cuBLAS products of whole copies)."""
        st = self.step
        room = self.eager_room if st is None or st.slots is not None else self.graph_room
        if room is None or rows * row_bytes + fixed <= room:
            return [(0, rows)]
        n = max(1, (room - fixed) // max(1, row_bytes))
        if tables:
            n = 1 << (n.bit_length() - 1)
        n = min(n, rows)
        return [(a, min(a + n, rows)) for a in range(0, rows, n)]

    def add(self, adapter: lora_io.Adapter, host: bool = False) -> Resident:
        """Place adapter's parts on this rank's Linears (FP16 A and B rows in GPU memory; host: in pinned host memory,
        for _to_gpu). AdapterRefused when a term reaches no hooked Linear (an adapter never runs in part)."""
        if adapter.name in self.adapters:
            raise lora_io.AdapterRefused(f"an adapter named {adapter.name} is loaded already")
        terms = {t.module: t for t in adapter.terms if t.kind in SITE_KINDS}
        expert_terms = {(t.module, t.part): t for t in adapter.terms if t.kind == "experts"}
        res = Resident(adapter.name, adapter.sha256, invocation=adapter.invocation)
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
        for term in adapter.terms:
            if term.bias is not None:
                self._place_bias(term.module, term.bias * term.scale, res, device)
            if term.kind == "vision" and self.vision_modules:
                self._place_vision(term, res)
        for saved in adapter.saved:
            if saved.kind == "norm":
                self._place_norm(saved, res, device)
                continue
            if saved.kind == "experts":
                if not self._place_experts(saved, res):
                    raise lora_io.AdapterRefused(f"The adapter holds a whole copy of the routed experts "
                                                 f"{saved.module}, which this model does not have.")
                continue
            if saved.weight is None:
                base = self.base_weight(saved.module, 0, saved.bias.shape[0], "bias") if self.base_weight else None
                if not self._place_bias(saved.module, saved.bias - (0 if base is None else base), res, device):
                    raise lora_io.AdapterRefused(f"The adapter holds a trained bias of {saved.module}, but the model "
                                                 f"has no module {saved.module}.")
                continue
            if not self._place_saved(saved, res, device):
                raise lora_io.AdapterRefused(f"The adapter holds a whole copy of {saved.module}, but the model has no "
                                             f"module {saved.module}.")
        res.nbytes += sum(c.nbytes() for c in res.copies.values())
        res.nbytes += sum(2 * d.numel() for store in res.experts.values() for d in store.values())
        if self.layout.fit(res.parts):
            self._new_tables()
        if host:
            self._pin(res)
            for part, a, b_rows in res.host:
                part.a, part.b_rows = a, b_rows
            for copy, pinned in res.host_copies:
                for n, t in pinned.items():
                    setattr(copy, n, t)
            for store, e, pinned in res.host_experts:
                store[e] = pinned
            res.on_gpu = False
        self.adapters[adapter.name] = res
        self.copy_sites = set(self.copy_sites) | set(res.copies)
        self.norm_ids = set(self.norm_ids) | set(res.norms)
        self.expert_copy_sites = set(self.expert_copy_sites) | set(res.experts)
        self.host.add(res)
        if res.holds_copies():
            self.copy_names.append(res.name)
            self._new_copy_tables()
        for index in res.experts:
            if index not in self.expert_tables:
                self.expert_tables[index] = (
                    torch.zeros(SLOTS, LORA_STACK, dtype=torch.int64, device=self.device),
                    torch.zeros(SLOTS, LORA_STACK, dtype=torch.float32, device=self.device))
        self._unions.clear()
        for i, parts in res.parts.items():
            self.site_groups[i] = max(self.site_groups.get(i, 0), sum((p.rank + 7) // 8 for p in parts))
        return res

    def _new_copy_tables(self) -> None:
        """slot_coef with a column per adapter of copy_names, filled for the slots that hold mixes."""
        self.slot_coef = torch.zeros(SLOTS, len(self.copy_names), dtype=torch.float32, device=self.device)
        for s, mix in enumerate(self.slot_mix):
            if mix is not None:
                self._write_copy_slot(s, mix)

    def _write_copy_slot(self, slot: int, mix: tuple | None) -> None:
        """The copy tables of slot for mix (None: the slot is free): slot_coef, slot_any and the expert tables."""
        coef = np.zeros(len(self.copy_names), dtype=np.float32)
        for n, w in mix or ():
            if n in self.copy_names:
                coef[self.copy_names.index(n)] += np.float32(w)
        if coef.size:
            self.slot_coef[slot].copy_(torch.from_numpy(coef))
        self.slot_any[slot] = bool(any(n in self.copy_names for n, _ in mix or ()))
        if self.norm_tables:
            copies = self._copy_mix(mix)
            for weight, table in self.norm_tables.values():
                table[slot].copy_(self._mix_norm(weight, copies))
        self.slot_lane[slot] = bool(self.lane_norms) and self._lane_mix(mix)
        keep = []
        for index, (tabs, scales) in self.expert_tables.items():
            tabs[slot].zero_()
            scales[slot].zero_()
            at = 0
            for n, w in mix or ():
                store = self.adapters[n].experts.get(index)
                if not store or at >= LORA_STACK:
                    continue
                moe = self.layout.sites[index].linear.moe
                addr = torch.zeros(moe.e1 - moe.e0, dtype=torch.int64)
                for e, d in store.items():
                    addr[e] = d.data_ptr()
                addr = addr.to(self.device)
                keep.append(addr)
                tabs[slot, at] = addr.data_ptr()
                scales[slot, at] = float(w)
                at += 1
        if keep:
            self.expert_keep[slot] = keep
        else:
            self.expert_keep.pop(slot, None)

    def _new_tables(self) -> None:
        """New slot tables after the layout grew (SlotLayout.fit): zero parts and heads of the new size, and no slot
        holds a mix (the next steps write their mixes again)."""
        n = len(self.layout.sites)
        self.parts = torch.zeros(SLOTS * self.layout.stride * kernels.LORA_PART_DTYPE.itemsize, dtype=torch.uint8,
                                 device=self.device)
        self.heads = torch.zeros(SLOTS * n * 2, dtype=torch.int32, device=self.device)
        for s, mix in enumerate(self.slot_mix):
            if mix is not None:
                self.slot_of.pop(mix, None)
                self.slot_mix[s] = None
                self.host.drop(s)
                self._write_copy_slot(s, None)

    def _place_saved(self, saved: lora_io.SavedWeight, res: Resident, device) -> bool:
        """Put a whole module copy of an adapter on the sites of its module (res.copies): the rows that differ from the
        base module (base_weight), in this rank's rows and input columns of each site. Whether a site of this model
        has the module. AdapterRefused when the copy does not fit the module (another vocabulary, another model)."""
        reached = False
        for site in self.layout.sites:
            lin = site.linear
            kind = getattr(lin, "kind", "linear")
            if isinstance(lin, ExpertSite) or (kind == "embedding") != (saved.kind == "embedding"):
                continue
            cols, values, bias = [], [], []
            for module, r0, r1, off in lin.row_map:
                if term_name(module, self.prefix) != saved.module:
                    continue
                reached = True
                w = saved.weight
                whole = getattr(lin, "module_rows", {}).get(module)
                if saved.rows is not None:
                    self._place_tokens(saved, site, lin, kind, (r0, r1, off), res, device)
                    continue
                if kind == "embedding":
                    if w.shape[0] != lin.vocab or w.shape[1] != r1:
                        raise lora_io.AdapterRefused(self._misfit(saved, w, lin.vocab))
                    keep = self._differ(module, w, 0, w.shape[0], False)
                    table = torch.full((w.shape[0],), -1, dtype=torch.int32)
                    table[keep] = torch.arange(keep.numel(), dtype=torch.int32)
                    if keep.numel():
                        res.copies[site.index] = SiteCopy(table.to(device), w[keep].to(device, torch.float16))
                    continue
                n_in = lin.cols[1] if lin.cols is not None else w.shape[1]
                if (whole is not None and w.shape[0] != whole) or w.shape[0] < r1 or w.shape[1] < n_in:
                    raise lora_io.AdapterRefused(self._misfit(saved, w, whole if kind == "head" else None))
                keep = self._differ(module, w, r0, r1, kind == "router")
                rows = w[r0:r1][keep - r0] if keep.numel() else w[:0]
                if lin.cols is not None:
                    rows = rows[:, lin.cols[0]:lin.cols[1]]
                tiled = getattr(lin, "tiled", None)
                if tiled:
                    from .model.loop import tiled_columns

                    rows = rows[:, tiled_columns(*tiled)]
                cols.append(keep - r0 + off)
                values.append(rows)
                if saved.bias is not None:
                    bias.append(saved.bias[keep] if first_shard(lin) else torch.zeros(keep.numel()))
            if values and sum(v.shape[0] for v in values):
                dtype = torch.float32 if kind == "router" else torch.float16
                res.copies.setdefault(site.index, SiteCopy(None, None)).replaced(
                    torch.cat(cols).to(device), torch.cat(values).to(device, dtype).contiguous(),
                    torch.cat(bias).to(device, torch.float32) if bias else None)
        return reached

    def _place_vision(self, term: lora_io.Term, res: Resident) -> None:
        """Put a term on the vision tower's projection term.module: A's columns and B's rows of this rank, FP16 in GPU
        memory (counted in res.nbytes). AdapterRefused when the tower has no such projection (an adapter for another
        model). A start without the vision tower (no images) leaves the vision terms out (add)."""
        shard = self.vision_modules.get(term.module)
        if shard is None:
            raise lora_io.AdapterRefused(f"The adapter changes {term.module} of the vision tower, which this model's "
                                         "vision tower does not have. The adapter is for another model.")
        cols = shard.cols
        a = term.a if cols is None else term.a[:, cols[0]:cols[1]] if isinstance(cols, tuple) else term.a[:, cols]
        b = term.b if shard.rows is None else term.b[shard.rows]
        if shard.row_scale is not None:
            b = b * shard.row_scale.float().cpu()[:, None]
        a, b = (t.to(self.device, torch.float16).contiguous() for t in (a, b))
        res.vision.setdefault(shard.product, []).append((a, b, term.scale, shard.at))
        res.nbytes += 2 * (a.numel() + b.numel())

    def vision_terms(self, mix: tuple) -> dict | None:
        """The terms of the adapters of mix (a request's stack of (adapter, weight)) on the vision tower, for the
        tower's encode (seventy.model.vision.lora_terms): {product: [(A, B, scale x weight, first output column)]} in
        stack order, or None when none has such terms; with eager_room set (adapters loaded while the engine runs),
        also {vision.ROOM: eager_room}: the terms then run in row ranges that fit it."""
        from .model import vision

        out: dict = {}
        for name, weight in mix:
            res = self.adapters.get(name)
            for product, terms in (res.vision.items() if res is not None else ()):
                out.setdefault(product, []).extend((a, b, s * float(weight), at) for a, b, s, at in terms)
        if out and self.eager_room is not None:
            out[vision.ROOM] = self.eager_room
        return out or None

    def _place_experts(self, saved: lora_io.SavedWeight, res: Resident) -> bool:
        """Put a whole copy of routed experts (fused: all experts of a projection; or one projection part of one
        expert) on the layer's expert site of that projection: for each local expert, the copy less the weight that
        the layer computes with (moe.lora_dense, dequantized), FP16 in GPU memory, counted in res.nbytes; an expert
        whose copy equals the layer's weight takes none (a layer whose CPU computes experts also keeps a host copy:
        lora_host.HostExperts). Whether the model has the site. AdapterRefused when the copy does not fit."""
        proj = "down" if saved.part in ("down", "w2") else "gate_up"
        site = next((s for s in self.layout.sites if isinstance(s.linear, ExpertSite) and s.linear.proj == proj
                     and s.linear.module == saved.module), None)
        if site is None:
            return False
        moe, geometry = site.linear.moe, site.linear.geometry
        n_out, k_in = sum(n for *_, n in geometry), geometry[0][1]
        cols = next(((c, n) for part, _, c, n in geometry if part == saved.part), (0, n_out))
        experts = (range(moe.e0, moe.e1) if saved.expert is None
                   else [saved.expert] if moe.e0 <= saved.expert < moe.e1 else [])
        store = res.experts.setdefault(site.index, {})
        for e in experts:
            w = saved.weight[e] if saved.expert is None else saved.weight
            if tuple(w.shape) != (cols[1], k_in):
                raise lora_io.AdapterRefused(f"The adapter's copy of the experts {saved.module} ({saved.part}) is "
                                             f"{list(w.shape)}, which does not fit experts of {k_in} inputs and "
                                             f"{cols[1]} outputs. The adapter is for another model.")
            local = e - moe.e0
            base = moe.lora_dense(proj, local).float()
            d = store.get(local)
            d = torch.zeros(n_out, k_in, device=base.device) if d is None else d.float()
            d[cols[0]:cols[0] + cols[1]] = w.to(base.device).float() - base[cols[0]:cols[0] + cols[1]]
            store[local] = d.half().to(self.device)
        for local in [e for e, d in store.items() if not bool(d.any())]:
            del store[local]
        if not store:
            del res.experts[site.index]
        return True

    def _expert_copies(self, site, moe, proj: str, x: torch.Tensor, y: torch.Tensor, ids: torch.Tensor,
                       prow: torch.Tensor | None, pair_weight: torch.Tensor | None, cs: CopyStep) -> None:
        """The whole copies of routed experts of the step's adapters on an expert product (moe_terms' arguments):
        for each pick of a row of such an adapter whose local expert has a copy, w (x D^T) added to the pick's row of
        y (D: the copy less the layer's weight, w: the adapter's weight in the row's mix; on the down product also
        the pick's routing weight when y has it), in FP32: the pick then takes the copy's product (up to the order
        of the layer's own sums). The picks of one expert run in the ranges of spans (per pick: its input row in
        FP16 and FP32, and four FP32 rows and one row of y's type of the product; per range the index vectors of the
        step's picks); a range of fewer picks than the expert has runs a product of fewer rows."""
        if cs.mask is not None or self.step.total <= COPY_PAIR_ROWS or kernels.ROW_INVARIANT:
            self._expert_copy_pairs(site, moe, proj, x, y, ids, prow, pair_weight)
            return
        k = moe.top_k
        flat = ids.reshape(-1).long()
        rows_t = cs.rows
        pairs = (rows_t[:, None] * k + torch.arange(k, device=rows_t.device)).reshape(-1)
        local = flat[pairs] - moe.e0
        out_rows = pairs if prow is None else prow.reshape(-1)[pairs].long()
        in_rows = torch.div(pairs, k, rounding_mode="floor") if proj == "gate_up" else out_rows
        pick = 6 * x.shape[1] + (16 + y.element_size()) * y.shape[1] + 16
        for n, coef in cs.coef.items():
            deltas = self.adapters[n].experts.get(site.index)
            if not deltas:
                continue
            c = coef.repeat_interleave(k)
            keep = (c != 0) & (local >= 0) & (local < moe.e1 - moe.e0) & (out_rows >= 0)
            for e in torch.unique(local[keep]).tolist():
                d = deltas.get(e)
                if d is None:
                    continue
                sel = torch.nonzero(keep & (local == e)).reshape(-1)
                df = d.float()
                for first, end in self.spans(sel.numel(), pick, 48 * pairs.numel()):
                    at = sel[first:end]
                    add = (x.index_select(0, in_rows[at]).float() @ df.T) * c[at][:, None]
                    if pair_weight is not None:
                        add = add * pair_weight.reshape(-1)[pairs[at]][:, None]
                    y.index_add_(0, out_rows[at], add.to(y.dtype))

    def _expert_copy_pairs(self, site, moe, proj: str, x: torch.Tensor, y: torch.Tensor, ids: torch.Tensor,
                           prow: torch.Tensor | None, pair_weight: torch.Tensor | None) -> None:
        """_expert_copies per pick (kernels.lora_pool_dense with the slot tables of the copies, expert_tables): for
        each pick of a copied expert in a row of a mix with copies of it, d = sum over the mix's adapters of
        fma(w, x D_c, d) in one order per pick (FP32), added to the pick's row of y (times the pick's routing weight
        when y has it); device operations only (graph steps). The token rows run in the row ranges of spans (per
        row: its picks' d, weighted and kept FP32 rows, a row of y's type, and the down input row)."""
        tabs, scales = self.expert_tables[site.index]
        if x.shape[1] != site.linear.geometry[0][1]:
            raise RuntimeError(f"whole copies of the experts {site.linear.module} ({proj}) took inputs of "
                               f"{x.shape[1]} values, not {site.linear.geometry[0][1]}")
        flat = ids.reshape(-1)
        flat = (flat if flat.dtype == torch.int32 else flat.int()).contiguous()
        pairs, k = flat.numel(), moe.top_k
        out_rows = (torch.arange(pairs, dtype=torch.int64, device=y.device) if prow is None
                    else prow.reshape(-1).long())
        xh = x if x.dtype == torch.float16 else x.half()
        if proj == "gate_up":
            xh = xh if xh.stride(-1) == 1 else xh.contiguous()
        slots = self.step.slot_rows()
        row = k * (2 * x.shape[1] * (proj != "gate_up") + (12 + y.element_size()) * y.shape[1] + 16)
        for first, end in self.spans(pairs // k, row):
            p0, p1 = first * k, end * k
            o = out_rows[p0:p1]
            if proj == "gate_up":
                xin, x_pairs = xh[first:end], False
            else:
                xin, x_pairs = xh.index_select(0, o.clamp(min=0)), True
            d = torch.full((p1 - p0, y.shape[1]), -0.0, dtype=torch.float32, device=y.device)
            kernels.lora_pool_dense(flat[p0:p1], k, moe.e0, moe.e1, slots[first:end], tabs, scales, xin, x_pairs, d)
            if pair_weight is not None and proj == "down":
                d = d * pair_weight.reshape(-1)[p0:p1, None]
            d = torch.where((o >= 0)[:, None], d, torch.full((), -0.0, device=y.device))
            y.index_add_(0, o.clamp(min=0), d.to(y.dtype))

    def _place_norm(self, saved: lora_io.SavedWeight, res: Resident, device) -> None:
        """Put a whole copy of a norm (FP32 with the model's offset; norm_sites may give the span of the weight that
        this rank keeps and the model's bias of a layer norm, whose copy goes on it too) on the model's norm of that
        name, unless it equals the model's weight. AdapterRefused when the model applies no copy of that norm."""
        site = self.norm_sites.get(saved.module)
        if site is None:
            raise lora_io.AdapterRefused(
                f"The adapter holds a whole copy of the norm {saved.module} (modules_to_save), which this model does not "
                "have. The adapter is for another model.")
        weight, offset, *more = site
        span = more[0] if more else None
        w = saved.weight.float() + offset
        if span is not None:
            w = w[span[0]:span[1]]
        if tuple(w.shape) != tuple(weight.shape):
            raise lora_io.AdapterRefused(self._misfit(saved, saved.weight, None))
        w = w.to(weight.device)
        if not torch.equal(w, weight):
            res.norms[id(weight)] = w
            self.norm_numel[id(weight)] = weight.numel()
        bias = more[1] if len(more) > 1 else None
        if bias is not None and saved.bias is not None:
            b = saved.bias.float() if span is None else saved.bias.float()[span[0]:span[1]]
            b = b.to(bias.device)
            if not torch.equal(b, bias):
                res.norms[id(bias)] = b
                self.norm_numel[id(bias)] = bias.numel()

    def _copy_mix(self, mix: tuple | None) -> dict[str, float]:
        """The adapters of mix (a stack of (adapter, weight), or None) that hold copies, with the sum of their weights
        in it, by name (the order of the sums of _mix_norm)."""
        out: dict[str, float] = {}
        for n, w in mix or ():
            res = self.adapters.get(n)
            if res is not None and res.holds_copies():
                out[n] = out.get(n, 0.0) + float(w)
        return dict(sorted(out.items()))

    def _mix_norm(self, weight: torch.Tensor, copies: dict[str, float]) -> torch.Tensor:
        """The norm weight that a mix gives the model's norm weight weight (copies: _copy_mix of the mix): (1 - sum
        of w_i) W + sum of w_i copy_i in FP32 over its adapters i with a copy of W; W itself where none has one. At
        weight 1 of one adapter it is the copy as it is."""
        hits = [(c, self.adapters[n].norms[id(weight)]) for n, c in copies.items()
                if id(weight) in self.adapters[n].norms]
        if not hits:
            return weight
        acc = weight.float() * (1.0 - sum(c for c, _ in hits))
        for c, copy in hits:
            acc = acc + c * copy
        return acc

    def _lane_mix(self, mix: tuple | None) -> bool:
        """Whether mix holds an adapter with a copy of a norm of lane_norms."""
        return any(n in self.adapters and not self.lane_norms.isdisjoint(self.adapters[n].norms)
                   for n, _ in mix or ())

    def _table(self, weight: torch.Tensor) -> torch.Tensor:
        """The norm table of the model's norm weight weight (norm_tables), made at its first use. A capture finds
        it made: the warm-up run before each capture makes it."""
        entry = self.norm_tables.get(id(weight))
        if entry is not None:
            return entry[1]
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("a LoRA norm table was not made before the CUDA graph capture")
        with torch.inference_mode(False):  # first use is in a forward (inference mode); later writes are not
            table = torch.empty(SLOTS + 1, *weight.shape, dtype=torch.float32, device=weight.device)
            table.copy_(weight.float().expand_as(table))
            for s, mix in enumerate(self.slot_mix):
                if mix is not None:
                    table[s].copy_(self._mix_norm(weight, self._copy_mix(mix)))
        self.norm_tables = {**self.norm_tables, id(weight): (weight, table)}
        return table

    def norm_groups(self, weights: tuple, whole: bool = False) -> list[tuple[torch.Tensor, list[torch.Tensor]]]:
        """For a norm launch that applies the norm weights weights (the model's) to the step's rows: the rows of each
        mix whose adapters hold a copy of one of them, with the weight that the mix gives each (_mix_norm, from the
        norm tables: the same values in eager steps and in graphs). A launch on those rows with those weights gives
        the norm with the copies (linear in the weight). [] when no row of the step needs it (also outside copy
        steps). A graph step gives its norm lanes instead (graph_copy): each lane's rows (the rows of one mix slot,
        then its first row again) with that slot's weights; a launch on a lane's rows gives its rows the bits of the
        eager launch on that mix's rows (the sites' launches are row-wise, and a repeated row gets its own values
        again). A lane of a slot without copies of these weights takes the model's weights, and repeats the
        step's values of its rows. The rows of a group come in the row ranges of spans (four FP32 values of the
        widest product row per row), one group per range, unless whole: for a site whose launch runs on the whole
        step for each group (a range would only repeat it)."""
        st = self.step
        cs = st.copy if st is not None else None
        if cs is None or not any(id(w) in self.norm_ids for w in weights):
            return []
        tables = [self._table(w) if id(w) in self.norm_ids else None for w in weights]
        if cs.mask is not None:
            self.lane_norms = set(self.lane_norms) | {id(w) for w in weights if id(w) in self.norm_ids}
            out = [(rows, [w if t is None else t.index_select(0, s).view(w.shape) for w, t in zip(weights, tables)])
                   for rows, s in cs.lanes]
        else:
            out = []
            for rows, mix, slot in cs.groups:
                if any(id(w) in self.adapters[n].norms for w in weights for n in mix):
                    out.append((rows, [w if t is None else t[slot] for w, t in zip(weights, tables)]))
        if whole:
            return out
        return [(rows[a:b], ws) for rows, ws in out for a, b in self.spans(rows.numel(), 16 * self.row_width)]

    def row_norms(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        """For a launch that takes a norm weight per row: (the norm table of the model's norm weight weight, FP32
        [SLOTS + 1, *shape]; the table row of each row of the step, int32 [rows]: its mix slot, SLOTS for rows
        without a mix), in eager steps and in graph steps alike. None when no loaded adapter holds a copy of it or
        the step is no copy step."""
        st = self.step
        cs = st.copy if st is not None else None
        if cs is None or id(weight) not in self.norm_ids:
            return None
        if cs.norm_index is None:
            s = st.slot_rows()[:st.total]
            cs.norm_index = torch.where(s >= 0, s, torch.full_like(s, SLOTS))
        return self._table(weight), cs.norm_index

    def norm(self, weight: torch.Tensor, out: torch.Tensor, norm_of) -> None:
        """The whole copies of the norm whose weight is weight, in out (the norm's output for the step's rows): the
        rows of the requests of adapters with a copy become (1 - w) out + w norm_of(rows, copy) for the adapter's
        weight w in the row's mix, in FP32, where norm_of(rows, weight) gives the norm of those rows with another
        weight (the same kernel). A row of one adapter at weight 1 gets the norm with the copy as it is. An out of k
        rows per step row (the heads of each token, token-major) takes rows k t .. k t + k - 1 for step row t. The
        rows run in the row ranges of spans (per row of out: five values of out's type and seven FP32 values)."""
        st = self.step
        cs = st.copy if st is not None else None
        if cs is None or id(weight) not in self.norm_ids:
            return
        names = [n for n in cs.coef if id(weight) in self.adapters[n].norms]
        if not names:
            return
        per = out.shape[0] // st.total if st.total and out.shape[0] % st.total == 0 else 1
        row = per * (out[0].numel() * (5 * out.element_size() + 28) + 8)
        for first, end in self.spans(cs.rows.numel(), row):
            self._norm_rows(weight, out, norm_of, cs.part(first, end), names, per)

    def _norm_rows(self, weight: torch.Tensor, out: torch.Tensor, norm_of, cs: CopyStep, names: list,
                   per: int) -> None:
        """norm on the rows of cs (a row range of the step's copy rows; names: the adapters of the step with a copy
        of weight; per: rows of out per step row)."""
        hits = [(cs.coef[n], self.adapters[n].norms[id(weight)]) for n in names]
        rows = cs.rows
        mask = cs.mask
        if per > 1:
            rows = (rows[:, None] * per + torch.arange(per, device=rows.device)).reshape(-1)
            hits = [(coef.repeat_interleave(per), w) for coef, w in hits]
            mask = None if mask is None else mask.repeat_interleave(per)
        old = out.index_select(0, rows)
        base = old.float()
        acc = torch.zeros_like(base)
        total = torch.zeros(rows.numel(), *([1] * (base.dim() - 1)), dtype=torch.float32, device=out.device)
        for coef, w in hits:
            c = coef.view(-1, *([1] * (base.dim() - 1)))
            acc += c * norm_of(rows, w).float()
            total += c
        new = ((1.0 - total) * base + acc).to(out.dtype)
        out[rows] = cs.keep(None if mask is None else mask & self._present(cs, names), new, old)

    def _place_bias(self, module: str, values: torch.Tensor, res: Resident, device) -> bool:
        """Put values (FP32 [rows of module]) that an adapter adds to the output of module on the sites of the module
        (this rank's rows of each, SiteCopy.add; a site with an input shard: only the shard of the first columns, as
        the all-reduce after it sums the shards); whether a site of this model has the module."""
        reached = False
        for site in self.layout.sites:
            lin = site.linear
            if isinstance(lin, ExpertSite) or getattr(lin, "kind", "linear") == "embedding":
                continue
            for name, r0, r1, off in lin.row_map:
                if term_name(name, self.prefix) != module:
                    continue
                reached = True
                if values.shape[0] < r1:
                    raise lora_io.AdapterRefused(f"The adapter's bias of {module} has {values.shape[0]} values, which "
                                                 "do not fit the model's module. The adapter is for another model.")
                if not first_shard(lin):
                    continue
                copy = res.copies.setdefault(site.index, SiteCopy(None, None))
                copy.added(torch.arange(off, off + r1 - r0).to(device), values[r0:r1].to(device, torch.float32))
        return reached

    @staticmethod
    def _place_tokens(saved: lora_io.SavedWeight, site, lin, kind: str, span: tuple[int, int, int], res: Resident,
                      device) -> None:
        """Put the trainable tokens of an adapter (saved.rows: the token rows that saved.weight's rows replace) on the
        embedding site (its token table) or on this rank's span (r0, r1, off) of the output head."""
        w, rows = saved.weight, saved.rows
        if kind == "embedding":
            if int(rows.max()) >= lin.vocab or w.shape[1] != span[1]:
                raise lora_io.AdapterRefused(LoraRuntime._misfit(saved, w, None))
            table = torch.full((lin.vocab,), -1, dtype=torch.int32)
            table[rows] = torch.arange(rows.numel(), dtype=torch.int32)
            res.copies[site.index] = SiteCopy(table.to(device), w.to(device, torch.float16).contiguous())
            return
        r0, r1, off = span
        inside = (rows >= r0) & (rows < r1)
        if bool(inside.any()):
            res.copies.setdefault(site.index, SiteCopy(None, None)).replaced(
                (rows[inside] - r0 + off).to(device), w[inside].to(device, torch.float16).contiguous(), None)

    @staticmethod
    def _misfit(saved: lora_io.SavedWeight, w: torch.Tensor, vocab: int | None) -> str:
        """The reason why a whole module copy of shape w does not fit its module (vocab: the model's vocabulary, for
        the embedding and the output head)."""
        if vocab is not None and w.shape[0] != vocab:
            return (f"The adapter's copy of {saved.module} has {w.shape[0]} tokens, but the model's vocabulary has "
                    f"{vocab}. A start has one vocabulary for the tokenizer, the sampler, the grammar tables and the "
                    "drafters, so it does not take another.")
        return (f"The adapter's copy of {saved.module} is {list(w.shape)}, which does not fit the model's module. The "
                "adapter is for another model.")

    def _differ(self, module: str, w: torch.Tensor, r0: int, r1: int, fp32: bool) -> torch.Tensor:
        """The rows r0 .. r1 - 1 of the copy w whose values differ from the base module's (int64, ascending; every row
        when base_weight has no dense weight of module): in FP16, the type of the model's products, or in FP32 (fp32:
        a router, whose products are FP32). A copy keeps only those rows: the others give the base model's values."""
        step = 8192
        out = []
        for a in range(r0, r1, step):
            b = min(a + step, r1)
            base = self.base_weight(module, a, b) if self.base_weight is not None else None
            if base is None or tuple(base.shape) != (b - a, w.shape[1]):
                return torch.arange(r0, r1)
            same = (w[a:b] == base).all(dim=1) if fp32 else (w[a:b].half() == base.half()).all(dim=1)
            out.append(torch.nonzero(~same).flatten() + a)
        return torch.cat(out) if out else torch.arange(r0, r0)

    def gpu_bytes(self) -> int:
        """Bytes of the adapters whose parts are in GPU memory."""
        return sum(a.nbytes for a in self.adapters.values() if a.on_gpu)

    def spare(self) -> int:
        """GPU bytes that the budget keeps free beside the adapters in GPU memory, for the adapters that come in from
        host memory and those that load while the engine runs (the engine leaves them out of the KV cache): the budget
        less the bytes in GPU memory and the norm tables (room)."""
        return max(0, self.room() - self.gpu_bytes())

    def fits(self, mixes) -> bool:
        """Whether mixes can run in one step: at most SLOTS mixes, and their adapters fit the GPU budget together."""
        live = {m for m in mixes if m}
        names = {n for m in live for n, _ in m}
        return len(live) <= SLOTS and (self.budget is None or
                                       sum(self.adapters[n].nbytes for n in names) <= self.room())

    def profile_stack(self) -> tuple:
        """The adapter stack of the start's profile run (Engine._measure_reserve), so that the measured activation
        peak holds the LoRA workspaces of a step: the adapters in GPU memory with the most bytes, up to LORA_STACK of
        them whose bytes fit the budget together, each at weight 1."""
        from .lora_mix import LORA_STACK

        out, used = [], 0
        for name, res in sorted(self.adapters.items(), key=lambda kv: -kv[1].nbytes):
            if res.on_gpu and len(out) < LORA_STACK and (self.budget is None or used + res.nbytes <= self.room()):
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
        if want > self.room():
            raise ValueError(f"the adapters of one step need {want} bytes; the LoRA budget is {self.budget} "
                             f"({self.norm_table_bytes()} of them for norm tables)")
        free = self.room() - self.gpu_bytes()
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
        if res.copies and not res.host_copies:
            res.host_copies = [(c, {n: getattr(c, n).cpu().pin_memory() for n in c.tensors()})
                               for c in res.copies.values()]
        if res.experts and not res.host_experts:
            res.host_experts = [(store, e, d.cpu().pin_memory()) for store in res.experts.values()
                                for e, d in store.items()]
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
        for copy, pinned in a.host_copies:
            for n, t in pinned.items():
                setattr(copy, n, t)
        for store, e, pinned in a.host_experts:
            store[e] = pinned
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
        for copy, pinned in a.host_copies:
            for n, t in pinned.items():
                setattr(copy, n, t.to(self.device, non_blocking=True))
        for store, e, pinned in a.host_experts:
            store[e] = pinned.to(self.device, non_blocking=True)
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
                self._write_copy_slot(s, None)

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
        self._write_copy_slot(slot, mix)

    def eager_step(self, row_slots: list[int], head_slots: list[int] | None = None) -> StepTables | None:
        """The step tables of an eager step (prefill, steps without a graph) whose row t uses slot row_slots[t]
        (-1: none), or None without adapter rows; u holds every row. head_slots: the slot of each logit row (None: the
        logit rows are the step's rows, in order)."""
        st = self._tables(row_slots)
        if st is not None and head_slots is not None and list(head_slots) != list(row_slots):
            st.head_slots = list(head_slots)
            st.head = self._tables(st.head_slots)
        return st

    def _tables(self, row_slots: list[int], pinned: bool = False, part: bool = False) -> StepTables | None:
        """The StepTables of rows whose row t uses slot row_slots[t] (eager_step), or None without adapter rows.
        pinned: copy the tables from page-locked memory without a wait (for tables made while the step runs). A step
        without the split shrink holds a u of its rows, unless eager_room is set: then its terms run in row ranges
        (StepTables.ranged). part: the tables of such a range (no CopyStep; a u of no rows unless split)."""
        if all(s < 0 for s in row_slots):
            return None
        used = sorted({s for s in row_slots if s >= 0})
        entries, rows = step_entries(row_slots, len(used))
        counts = entries[:, 2] - entries[:, 1]
        split = bool(counts.max() <= kernels.LORA_TILE_ROWS and len(row_slots) <= kernels.LORA_TILE_ROWS)
        ranged = not split and (part or self.eager_room is not None)
        if split:
            u = self.u
        else:
            cols = max(self.slot_cols[s] for s in used)
            u = torch.empty(0 if ranged else len(row_slots), max(cols, 4), dtype=torch.float32, device=self.device)
        entries, rows = torch.from_numpy(entries), torch.from_numpy(rows)
        if pinned:
            entries, rows = entries.pin_memory(), rows.pin_memory()
        return StepTables(entries.to(self.device, non_blocking=pinned), rows.to(self.device, non_blocking=pinned),
                          len(used), split, u, len(row_slots), side_u=self.side_u if split else None,
                          copy=None if part else self._copy_step(row_slots, pinned), slots=list(row_slots),
                          ranged=ranged)

    def _range_tables(self, st: StepTables, first: int, end: int) -> StepTables | None:
        """The StepTables of the rows first .. end - 1 of the ranged step st (made once per step and range; None
        when none of them has an adapter)."""
        key = (first, end)
        if key not in st.parts:
            st.parts[key] = self._tables(st.slots[first:end], pinned=True, part=True)
        return st.parts[key]

    def prompt_spans(self, rows: int, pair_bytes: int) -> list[tuple[int, int]]:
        """The token ranges in which a layer runs launches that take the LoRA work of all their pairs whole (the
        latent MoE's prompt launches: pair_bytes per token, the FP32 addend of its picks): [(0, rows)] outside an
        eager step or without eager_room, else ranges whose whole work takes at most half of eager_room (rows):
        the work of the range's terms and copies then runs in the other half."""
        st = self.step
        if st is None or st.slots is None or self.eager_room is None:
            return [(0, rows)]
        return self.spans(rows, 2 * pair_bytes)

    @contextlib.contextmanager
    def rows(self, first: int, end: int, held: int):
        """A context in which the eager step that runs now is its rows first .. end - 1 (a range of prompt_spans):
        their step tables and CopyStep (made once per step and range; no step when none of them has an adapter),
        with eager_room less held (the range's whole work, alive while its terms run)."""
        st, room = self.step, self.eager_room
        key = (first, end, "rows")
        if key not in st.parts:
            part = self._tables(st.slots[first:end], pinned=True, part=True)
            if part is not None:
                part.copy = self._copy_step(st.slots[first:end], True)
            st.parts[key] = part
        self.step, self.eager_room = st.parts[key], max(0, room - held)
        try:
            yield
        finally:
            self.step, self.eager_room = st, room

    def _ranged_terms(self, site, x: torch.Tensor | None, y: torch.Tensor, st: StepTables,
                      tokens: torch.Tensor | None = None, vocab: int = 0) -> None:
        """The terms of site in a ranged step st, range by range (spans: a u row of the step's width per row): the
        shrink of the range's rows of x (or, with tokens, the gather of the embedding's A columns of the range's
        tokens of a vocabulary of vocab), then its expand into the range's rows of y. A range of up to
        kernels.LORA_TILE_ROWS rows takes the split shrink in the runtime's u (both forms give the same bits); a
        range of all rows takes the step's own tables."""
        width = st.u.shape[1]
        n_sites = len(self.layout.sites)
        for first, end in self.spans(st.total, 4 * width, tables=True):
            part = st if end - first == st.total else self._range_tables(st, first, end)
            if part is None:
                continue
            if part.split:
                u, ws, tickets = self._work(part)
            else:
                u, ws, tickets = torch.empty(end - first, width, dtype=torch.float32, device=self.device), None, None
            if tokens is None:
                bound = self._shrink_bound(site, part, x.shape[1] if part.split else 1)
                kernels.lora_shrink(self.parts, site.offset, self.layout.stride, self.heads, site.index, n_sites,
                                    part.entries, part.n, part.rows, part.rows, x[first:end], u, min(bound, 65535),
                                    ws, tickets)
            else:
                kernels.lora_gather(self.parts, site.offset, self.layout.stride, self.heads, site.index, n_sites,
                                    part.entries, part.n, tokens[first:end], part.rows, part.rows, vocab, u,
                                    min(part.n * LORA_STACK, 65535))
            self._expand(site, y[first:end], part, u)

    def _copy_step(self, row_slots: list[int], pinned: bool = False) -> CopyStep | None:
        """The CopyStep of rows whose row t uses slot row_slots[t], or None when no row's mix holds an adapter with
        whole module copies. coef follows the load order of the adapters, so a row's sums depend only on its mix."""
        if not self.copy_sites and not self.norm_ids and not self.expert_copy_sites:
            return None
        rows: list[int] = []
        weights: dict[str, dict[int, float]] = {}
        by_mix: dict[tuple, list[int]] = {}
        for t, s in enumerate(row_slots):
            hit = [(n, float(w)) for n, w in (self.slot_mix[s] or ()) if self.adapters[n].holds_copies()] \
                if s >= 0 else []
            if not hit:
                continue
            mix: dict[str, float] = {}
            for n, w in hit:
                at = weights.setdefault(n, {})
                at[len(rows)] = at.get(len(rows), 0.0) + w
                mix[n] = mix.get(n, 0.0) + w
            by_mix.setdefault(tuple(sorted(mix.items())), []).append(t)
            rows.append(t)
        if not rows:
            return None

        def put(values):
            host = torch.as_tensor(values)
            return host.pin_memory().to(self.device, non_blocking=True) if pinned else host.to(self.device)

        coef = {}
        for n in self.adapters:
            if n in weights:
                c = np.zeros(len(rows), dtype=np.float32)
                for i, w in weights[n].items():
                    c[i] = w
                coef[n] = put(c)
        groups = [(put(np.asarray(ts, dtype=np.int64)), dict(mix), row_slots[ts[0]]) for mix, ts in by_mix.items()]
        return CopyStep(put(np.asarray(rows, dtype=np.int64)), coef, groups)

    def start_of(self, name: str, prompt: list[int]) -> int:
        """The first token of a request with the prompt prompt that the loaded adapter name takes
        (lora.invocation_start of its invocation tokens: activated LoRA)."""
        return lora_io.invocation_start(prompt, self.adapters[name].invocation)

    def remove(self, name: str) -> None:
        """Unload the adapter name (no step may use it any more): free the slots that hold it, forget its parts,
        copies and host copies, and set the sites' rank groups from the adapters that stay. The adapter graphs keep
        their launches for sites that lose their terms (they find no parts there); the copy graphs read the copies,
        so the engine captures them again when the copy adapters change (graph_key)."""
        if name not in self.adapters:
            return
        self._drop_slots(name)
        res = self.adapters.pop(name)
        rest = list(self.adapters.values())
        self.copy_sites = {i for a in rest for i in a.copies}
        self.norm_ids = {i for a in rest for i in a.norms}
        self.norm_tables = {i: t for i, t in self.norm_tables.items() if i in self.norm_ids}
        self.expert_copy_sites = {i for a in rest for i in a.experts}
        self.site_groups = {}
        for a in rest:
            for i, parts in a.parts.items():
                self.site_groups[i] = max(self.site_groups.get(i, 0), sum((p.rank + 7) // 8 for p in parts))
        self.host.remove(name)
        if name in self.copy_names:
            self.copy_names.remove(name)
            self._new_copy_tables()
        self._unions.clear()
        res.parts.clear()
        res.copies.clear()
        res.experts.clear()
        res.norms.clear()
        res.vision.clear()
        res.host.clear()
        res.host_copies.clear()
        res.host_experts.clear()

    def graph_key(self) -> tuple:
        """What the adapter graphs capture of the loaded adapters: the slot tables' tensor, the sites with terms, the
        adapters with copies, the expert sites with copies and the norms with copies. A load whose key is not
        covered by the key of the capture (graphs_cover) needs the adapter graphs captured again."""
        return (id(self.parts), frozenset(i for i, g in self.site_groups.items() if g), tuple(self.copy_names),
                frozenset(self.expert_copy_sites), frozenset(self.norm_ids))

    @staticmethod
    def graphs_cover(captured: tuple | None, key: tuple) -> bool:
        """Whether adapter graphs captured with graph_key captured run the adapters of graph_key key: the same slot
        tables, no new site with terms, the same adapters with copies, no new expert site with copies and no new norm
        with copies (the captures make the norm tables and the norm lanes of the norms that have copies)."""
        return captured is not None and key[0] == captured[0] and key[1] <= captured[1] and key[2] == captured[2] \
            and key[3] <= captured[3] and key[4] <= captured[4]

    def has_copies(self) -> bool:
        """Whether a loaded adapter holds whole copies, trainable tokens, added values or norm copies (the graph sets
        then capture copy graphs)."""
        return bool(self.copy_names)

    def copies_in(self, mixes, graphs: str = "decode") -> bool:
        """Whether a mix of mixes (stacks of (adapter, weight)) holds an adapter with whole module copies that the
        copy graphs of the graph set graphs ("decode" or "spec") do not take: the engine runs the steps of such rows
        outside the CUDA graphs. The copy graphs take the adapters loaded at their capture, with their norm copies
        (norm lanes)."""
        for m in mixes:
            for n, _ in m or ():
                res = self.adapters.get(n)
                if res is None or not res.holds_copies():
                    continue
                if graphs not in self.copy_graphs or n not in self.graph_copies:
                    return True
        return False

    def mark_copy_graphs(self, graphs: str) -> None:
        """A graph set (graphs: "decode" or "spec") captured its copy graphs with the adapters loaded now."""
        self.copy_graphs = set(self.copy_graphs) | {graphs}
        self.graph_copies = set(self.copy_names)
        self.slot_lane = [self._lane_mix(mix) for mix in self.slot_mix]

    def lane_counts(self, seqs: int) -> list[int]:
        """The norm lane counts of the copy graphs of a bucket of seqs sequences, after the capture of its copy graph
        without lanes: [] when no loaded adapter holds a copy of a norm of lane_norms, else 1, 2, 4 .. and the most
        mixes that seqs sequences can have (min(seqs, SLOTS)). A step replays the graph of the fewest lanes that hold
        its mixes with such copies (lanes_for)."""
        if self.lane_norms.isdisjoint(self.norm_ids):
            return []
        top, g, out = min(seqs, SLOTS), 1, []
        while g < top:
            out.append(g)
            g *= 2
        return out + [top]

    def lanes_for(self, row_slots, counts: list[int]) -> tuple[int, list[int]]:
        """(the lane count of the copy graph that a step replays, the mix slot of each of its lanes) for the mix slot
        of each row of the step (row_slots, -1: none) and the lane counts of its bucket (lane_counts): the slots
        whose mixes hold a copy of a norm of lane_norms, in row order, then the first of them again in the lanes
        that are left (a lane repeats its launches with the same values). (0, []) when no row has such a slot."""
        seen: list[int] = []
        for s in row_slots:
            s = int(s)
            if s >= 0 and self.slot_lane[s] and s not in seen:
                seen.append(s)
        if not seen or not counts:
            return 0, []
        g = next(c for c in counts if c >= len(seen))
        return g, seen + [seen[0]] * (g - len(seen))

    def copy_slots(self) -> set[int]:
        """The mix slots whose mixes hold an adapter with copies that the copy graphs take (a step with such rows
        replays the copy graphs)."""
        return {s for s, mix in enumerate(self.slot_mix) if mix is not None and
                any(n in self.graph_copies for n, _ in mix)}

    def graph_step(self, entries: torch.Tensor, rows: torch.Tensor, n: int, total: int | None = None,
                   row_slot: torch.Tensor | None = None, lanes: torch.Tensor | None = None) -> StepTables:
        """The step tables of a graph of up to n sequences and total rows (default n): entries and rows are its static
        device views (packed inputs); the split shrink with the shared u and workspace. row_slot: the static mix slot
        of each row (int32 [total]) of a copy graph: its run context makes the step's CopyStep from it (graph_copy).
        lanes: the static mix slot of each norm lane (int32 [lanes]) of a copy graph with norm lanes."""
        total = n if total is None else total
        self.reserve_rows(total)
        return StepTables(entries, rows, n, True, self.u, total, 8 if total <= SMALL_STEP else 32, self.side_u,
                          row_slot=row_slot, lanes=lanes)

    def graph_copy(self, st: StepTables) -> CopyStep:
        """The CopyStep of a copy graph's step from its static row_slot, in device operations only (a graph captures
        them): every row, each copy adapter's weight per row from slot_coef, the mask of rows whose mixes hold copies,
        whether each adapter has a row, and the norm lanes: per lane, the rows of its slot in row order, then its
        first row again up to the step's rows (a static shape)."""
        rs = st.row_slot[:st.total]
        valid = rs >= 0
        at = rs.clamp(min=0).long()
        mask = valid & self.slot_any.index_select(0, at)
        coef, present = {}, {}
        table = self.slot_coef.index_select(0, at)
        for i, n in enumerate(self.copy_names):
            c = torch.where(valid, table[:, i], torch.zeros((), dtype=torch.float32, device=self.device))
            coef[n], present[n] = c, (c != 0).any()
        if st.total not in self._rows:
            self._rows[st.total] = torch.arange(st.total, dtype=torch.int64, device=self.device)
        every = self._rows[st.total]
        lanes = []
        if st.lanes is not None:
            t, rs64 = st.total, rs.long()
            for g in range(st.lanes.numel()):
                s = st.lanes[g:g + 1].long()
                m = rs64 == s
                pos = torch.cumsum(m, 0) - 1
                buf = torch.zeros(t + 1, dtype=torch.int64, device=self.device)
                buf.scatter_(0, torch.where(m, pos, torch.full_like(pos, t)), every)
                lanes.append((torch.where(every < m.sum(), buf[:t], buf[:1]), s))
        return CopyStep(every, coef, None, mask, present, lanes=lanes)

    def _present(self, cs: CopyStep, names) -> torch.Tensor | None:
        """Graph steps: whether one of the adapters names has a row in the step (bool on the device); None in eager
        steps (their coef holds only the step's adapters)."""
        if cs.mask is None:
            return None
        flags = [cs.present[n] for n in names if n in cs.present]
        return torch.stack(flags).any() if flags else torch.zeros((), dtype=torch.bool, device=self.device)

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
        """Whether a loaded adapter has terms or whole module copies on linear (a hooked Linear or LoraSite)."""
        site = self.layout.by_id.get(id(linear))
        return site is not None and (self.site_groups.get(site.index, 0) > 0 or site.index in self.copy_sites)

    def begin(self, linear, x: torch.Tensor, st: StepTables | None = None):
        """Start the LoRA terms of linear for the step (st: other step tables than the step's, as head_terms gives):
        the shrink, before the base product (the expand in finish adds to it; a ranged step runs both in finish).
        Returns what finish takes, or None when linear takes no LoRA term and no whole module copy (also when no
        loaded adapter has them: then nothing launches)."""
        site = self.layout.by_id.get(id(linear))
        st = self.step if st is None else st
        if site is None or st is None or not x.is_cuda:
            return None
        terms, copy = bool(self.site_groups.get(site.index)), self._copies_at(site, st)
        if not terms and not copy:
            return None
        if x.shape[0] != st.total:
            raise RuntimeError(f"a LoRA projection ({linear.row_map[0][0]}) took {x.shape[0]} rows of a step of "
                               f"{st.total}")
        if x.dtype != torch.float16:
            x = x.half()
        if x.stride(-1) != 1 or x.stride(0) % 4:
            x = x.contiguous()
        if terms and not st.ranged:
            bound = self._shrink_bound(site, st, x.shape[1] if st.split else 1)
            u, ws, tickets = self._work(st)
            kernels.lora_shrink(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                                len(self.layout.sites), st.entries, st.n, st.rows, st.rows, x, u, min(bound, 65535),
                                ws if st.split else None, tickets if st.split else None)
        return _Token(site, x, terms, copy)

    def _copies_at(self, site, st: StepTables) -> bool:
        """Whether whole module copies of the step's adapters apply on site (an eager step with rows of such
        adapters)."""
        return (st.copy is not None and site.index in self.copy_sites and
                any(site.index in self.adapters[n].copies for n in st.copy.coef))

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
        copy = self._copies_at(site, st)
        return kernels.nvfp4_gemm_lora(xg, linear.gemm, lora, out), _Token(site, x.half() if copy else x, True, copy)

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
        return any(self.site_groups.get(site.index, 0) > 0 or site.index in self.expert_copy_sites for site in
                   (self.expert_sites.get((id(moe), proj)) for proj in ("gate_up", "down")) if site is not None)

    def expert_addend(self, moe, x: torch.Tensor, ids: torch.Tensor, rows: int | None = None,
                      prow: torch.Tensor | None = None) -> torch.Tensor | None:
        """The step's adapter terms on the gate/up product of moe's routed experts alone, for a launch that applies
        the activation in its epilogue and adds them there (kernels.gguf_gemv_swiglu, kernels.gguf_gate_up): FP32
        [rows (default: the pairs), gate/up columns] in [gate | up] order, zero where a pair has no term; None when no
        loaded adapter has terms on that product (then the plain launch runs). x, ids and prow as moe_terms."""
        site = self.expert_sites.get((id(moe), "gate_up"))
        if site is None or self.step is None or not (self.site_groups.get(site.index) or
                                                     site.index in self.expert_copy_sites):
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
        terms. The terms run in ranges of the rows of y (spans: a u row of the step's width per row), each with the
        picks of its rows."""
        site = self.expert_sites.get((id(moe), proj))
        st = self.step
        if site is None or st is None or not x.is_cuda:
            return
        copies = st.copy is not None and site.index in self.expert_copy_sites
        if not self.site_groups.get(site.index) and not copies:
            return
        if x.shape[0] != (st.total if proj == "gate_up" else y.shape[0]):
            raise RuntimeError(f"routed-expert LoRA terms of {site.linear.module} took {x.shape[0]} rows")
        if copies:
            self._expert_copies(site, moe, proj, x, y, ids, prow, pair_weight, st.copy)
        if not self.site_groups.get(site.index):
            return
        ids = ids.reshape(-1)
        ids = ids if ids.dtype == torch.int32 else ids.int()
        prow = None if prow is None else (prow if prow.dtype == torch.int32 else prow.int())
        width = st.u.shape[1]
        picks = st.total * moe.top_k
        groups = max(self.site_groups.get(site.index, 1), 1)
        tables = (self.parts, site.offset, self.layout.stride, self.heads, site.index, len(self.layout.sites),
                  st.entries, st.n, st.rows)
        x = x if x.stride(-1) == 1 and x.stride(0) % 4 == 0 else x.contiguous()
        spans = self.spans(y.shape[0], 4 * width, 8 * ids.numel())
        out = None if len(spans) == 1 else (prow.reshape(-1) if prow is not None else
                                           torch.arange(ids.numel(), dtype=torch.int32, device=ids.device))
        for r0, r1 in spans:
            pick = ids if out is None else torch.where((out >= r0) & (out < r1), ids, torch.full_like(ids, -1))
            u = torch.empty(r1 - r0, width, dtype=torch.float32, device=self.device)
            args = (*tables, pick, moe.top_k, moe.e0, moe.e1, prow)
            kernels.lora_moe_shrink(*args, x, proj == "down", u, min(picks * groups, 65535), row0=r0)
            kernels.lora_moe_expand(*args, u, y, pair_weight, min(-(-picks * -(-y.shape[1] // 32) // 4), 65535),
                                    row0=r0)

    def finish(self, token: _Token, y: torch.Tensor, st: StepTables | None = None) -> None:
        """Apply the whole module copies of the step's adapters to the base product y (the rows of their requests,
        _apply_copies), then add the LoRA terms that begin started (after the shrink; st as begin took it)."""
        st = self.step if st is None else st
        if y.shape[0] != st.total:
            raise RuntimeError(f"a LoRA projection gave {y.shape[0]} rows of a step of {st.total}")
        if token.copy:
            self._apply_copies(token.site, token.x, y, st.copy)
        if token.terms and st.ranged:
            self._ranged_terms(token.site, token.x, y, st)
        elif token.terms:
            self._expand(token.site, y, st)

    def _apply_copies(self, site, x: torch.Tensor, y: torch.Tensor, cs: CopyStep) -> None:
        """The product of the whole module copies on site for the rows of their adapters, in y (the base product of
        the input x, FP16 or FP32): in each such row, the columns c of a copy become (1 - w) y_c + w (x copy_c^T) for
        the adapter's weight w in the row's mix, in FP32 (several adapters: their weights and products summed, in
        load order). A row of one adapter at weight 1 gets the copy's product as it is. Then the values that the
        adapters add (SiteCopy.add, times the weight) go on top. The rows run in the row ranges of spans
        (_copy_row_bytes per row)."""
        found = [(n, self.adapters[n].copies[site.index]) for n in cs.coef if site.index in self.adapters[n].copies]
        hits = [(n, c) for n, c in found if c.values is not None]
        adds = [(n, c) for n, c in found if c.add is not None]
        if not hits and not adds:
            return
        for first, end in self.spans(cs.rows.numel(), self._copy_row_bytes(site, x, y, hits, adds)):
            part = cs.part(first, end)
            if hits:
                self._replace(site, part.rows, x, y, [(n, part.coef[n], c) for n, c in hits], part)
            if adds:
                self._add(site, y, [(n, part.coef[n], c) for n, c in adds], part)

    def _add(self, site, y: torch.Tensor, adds: list, cs: CopyStep) -> None:
        """The added values of _apply_copies on the rows of cs: adds [(adapter, coef, SiteCopy with add)] in load
        order."""
        union, inverse = self._union(site, "add", adds)
        at = (cs.rows[:, None], union[None, :])
        old = y[at]
        out = old.float()
        first = 0
        for _, coef, c in adds:
            pos = inverse[first:first + c.add_cols.numel()]
            first += c.add_cols.numel()
            out[:, pos] += coef[:, None] * c.add
        y[at] = cs.keep(self._columns(cs, adds, inverse, union.numel(), "add_cols"), out.to(y.dtype), old)

    def _copy_row_bytes(self, site, x: torch.Tensor, y: torch.Tensor, hits: list, adds: list) -> int:
        """Bytes per row of the temporaries of _apply_copies on site (hits and adds: [(adapter, SiteCopy)]; the
        larger of the replaced and the added columns, which run one after the other), counted from their operations:
        x's row (FP16); per union column the old and the new values (y's type), four FP32 values (blends and sums),
        the int64 offset of the indexed write and the graph steps' mask; per column of the widest copy three FP32
        values (product, weighted product, the gather of its positions; four in the row-invariant mode, whose
        products of one row each are joined). A q_proj copy of 12,288 columns over 512 rows measured 32 to 34 bytes
        per column against this bound's 42 (FP16 y) and 46 (FP32 y)."""
        s, out = y.element_size(), 0
        if hits:
            union = self._union(site, "cols", [(n, None, c) for n, c in hits])[0].numel()
            per = 16 if kernels.ROW_INVARIANT else 12
            out = 2 * x.shape[1] + union * (2 * s + 26) + per * max(c.cols.numel() for _, c in hits)
        if adds:
            union = self._union(site, "add", [(n, None, c) for n, c in adds])[0].numel()
            out = max(out, union * (3 * s + 12) + 12 * max(c.add_cols.numel() for _, c in adds))
        return out

    def _union(self, site, what: str, found: list) -> tuple[torch.Tensor, torch.Tensor]:
        """(union, inverse) of the columns of the copies found [(adapter, coef, SiteCopy)] on site (what: "cols" of
        the replaced columns, "add" of the added values), kept per site and adapters (torch.unique waits for the
        device: a graph capture finds them made by its warm-up runs)."""
        key = (site.index, what, tuple(n for n, *_ in found))
        if key not in self._unions:
            cols = [c.cols if what == "cols" else c.add_cols for *_, c in found]
            self._unions[key] = torch.unique(torch.cat(cols), sorted=True, return_inverse=True)
        return self._unions[key]

    def _columns(self, cs: CopyStep, found: list, inverse: torch.Tensor, width: int, what: str
                 ) -> torch.Tensor | None:
        """Graph steps: the positions [rows, union columns] that an eager step changes (the rows of mixes with
        copies, the columns of the copies of the adapters that have a row in the step); None in eager steps."""
        if cs.mask is None:
            return None
        cols = torch.zeros(width, dtype=torch.bool, device=self.device)
        first = 0
        for n, _, c in found:
            size = getattr(c, what).numel()
            pos = inverse[first:first + size]
            first += size
            cols = cols | torch.zeros(width, dtype=torch.bool, device=self.device).index_fill(0, pos, True) & \
                cs.present[n]
        return cs.mask[:, None] & cols[None, :]

    def _replace(self, site, rows: torch.Tensor, x: torch.Tensor, y: torch.Tensor, hits: list,
                 cs: CopyStep) -> None:
        """The replacing part of _apply_copies: hits [(adapter, coef, SiteCopy with values)] in load order."""
        xr = x.index_select(0, rows)
        union, inverse = self._union(site, "cols", hits)
        at = (rows[:, None], union[None, :])
        old = y[at]
        base = old.float()
        acc = torch.zeros_like(base)
        total = torch.zeros_like(base)
        first = 0
        for _, coef, copy in hits:
            pos = inverse[first:first + copy.cols.numel()]
            first += copy.cols.numel()
            acc[:, pos] += coef[:, None] * self._copy_product(xr, copy)
            total[:, pos] += coef[:, None]
        new = ((1.0 - total) * base + acc).to(y.dtype)
        y[at] = cs.keep(self._columns(cs, hits, inverse, union.numel(), "cols"), new, old)

    @staticmethod
    def _copy_product(x: torch.Tensor, copy: SiteCopy) -> torch.Tensor:
        """x copy.values^T (+ the bias), FP32 [rows, cols]: FP16 products with FP32 sums (FP32 for a router's copy).
        In the row-invariant mode (kernels.ROW_INVARIANT) one row per product, so a row has the same bits in a step
        of any rows."""
        v = copy.values

        def product(a: torch.Tensor) -> torch.Tensor:
            return a.float() @ v.T if v.dtype == torch.float32 else torch.mm(a, v.T, out_dtype=torch.float32)

        if kernels.ROW_INVARIANT and x.shape[0] > 1:
            out = torch.cat([product(x[i:i + 1]) for i in range(x.shape[0])])
        else:
            out = product(x)
        return out if copy.bias is None else out + copy.bias

    def _expand(self, site, y: torch.Tensor, st: StepTables, u: torch.Tensor | None = None) -> None:
        """Add the LoRA terms of site to y (the expand, after the shrink of begin or of lora_gather into u; default:
        the u of the products that run now)."""
        units = min(st.total, st.n + st.total // st.unit_rows)
        kernels.lora_expand(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                            len(self.layout.sites), st.entries, st.n, st.rows, self._work(st)[0] if u is None else u, y,
                            min(units * -(-y.shape[1] // 128), 65535), unit_rows=st.unit_rows)

    def embed_terms(self, linear, ids: torch.Tensor, y: torch.Tensor) -> None:
        """Apply the step's whole copies of the token embedding (linear: its LoraSite) to y, the embedding rows of the
        step's tokens ids (FP16 [rows, hidden]), then add the step's LoRA terms on it: u = A[:, token] for each row
        (lora_gather), then the expand as for a Linear. Nothing when no loaded adapter has such terms or copies."""
        site = self.layout.by_id.get(id(linear))
        st = self.step
        terms = site is not None and bool(self.site_groups.get(site.index))
        if site is None or st is None or not y.is_cuda or not (terms or self._copies_at(site, st)):
            return
        if y.shape[0] != st.total or ids.numel() != st.total:
            raise RuntimeError(f"LoRA embedding terms took {y.shape[0]} rows of a step of {st.total}")
        tokens = ids.reshape(-1)
        tokens = (tokens if tokens.dtype == torch.int32 else tokens.int()).contiguous()
        if self._copies_at(site, st):
            self._embed_copies(site, tokens, y, st.copy)
        if not terms:
            return
        if st.ranged:
            self._ranged_terms(site, None, y, st, tokens, linear.vocab)
            return
        kernels.lora_gather(self.parts, site.offset, self.layout.stride, self.heads, site.index,
                            len(self.layout.sites), st.entries, st.n, tokens, st.rows, st.rows, linear.vocab,
                            self._work(st)[0], min(st.n * LORA_STACK, 65535))
        self._expand(site, y, st)

    def _embed_copies(self, site, tokens: torch.Tensor, y: torch.Tensor, cs: CopyStep) -> None:
        """The token rows of the whole embedding copies for the rows of their adapters, in y: a row whose token has a
        row in a copy becomes (1 - w) y + w (that row) for the adapter's weight w in the row's mix, in FP32 (as
        _apply_copies). A row of one adapter at weight 1 gets the copy's row as it is. The rows run in the row
        ranges of spans (per row: the old, new and kept rows and a copy row in y's type, five FP32 rows)."""
        row = (4 * y.element_size() + 24) * y.shape[1] + 24
        for first, end in self.spans(cs.rows.numel(), row):
            self._embed_rows(site, tokens, y, cs.part(first, end))

    def _embed_rows(self, site, tokens: torch.Tensor, y: torch.Tensor, cs: CopyStep) -> None:
        """_embed_copies on the rows of cs (a row range of the step's copy rows)."""
        rows = cs.rows
        tok = tokens.index_select(0, rows).long()
        old = y.index_select(0, rows)
        base = old.float()
        acc = torch.zeros_like(base)
        total = torch.zeros(rows.numel(), 1, dtype=torch.float32, device=y.device)
        names = []
        for n, coef in cs.coef.items():
            copy = self.adapters[n].copies.get(site.index)
            if copy is None:
                continue
            names.append(n)
            at = copy.cols[tok]
            c = (coef * (at >= 0))[:, None]
            acc += c * copy.values[at.clamp(min=0).long()].float()
            total += c
        new = ((1.0 - total) * base + acc).to(y.dtype)
        y[rows] = cs.keep(None if cs.mask is None else cs.mask & self._present(cs, names), new, old)

    def head_terms(self, linear, x: torch.Tensor, y: torch.Tensor, row0: int) -> None:
        """Add the step's LoRA terms on the output head (linear: its LoraSite, this rank's span of the vocabulary) to
        y, this rank's FP32 logits of x, the step's logit rows row0 .. row0 + rows - 1 (the head's input, FP16).
        A graph step's logit rows are its rows; an eager step's are its head_slots, or its rows (slots) when it has
        none, also in parts (host logits). Nothing when no loaded adapter has such terms or no row of x has one."""
        site = self.layout.by_id.get(id(linear))
        st = self.step
        if site is None or st is None or not x.is_cuda or not (self.site_groups.get(site.index) or
                                                               site.index in self.copy_sites):
            return
        if st.head_slots is not None:
            whole = row0 == 0 and x.shape[0] == len(st.head_slots)
            st = st.head if whole else self._tables(st.head_slots[row0:row0 + x.shape[0]], pinned=True)
            if st is None:
                return
        elif st.slots is not None and (row0 or x.shape[0] != st.total):
            st = self._tables(st.slots[row0:row0 + x.shape[0]], pinned=True)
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
            if self.step.row_slot is not None and self.runtime.has_copies():
                self.step.copy = self.runtime.graph_copy(self.step)
            self.runtime.step = self.step
            self.runtime.host.begin(self.step)
            layers.LORA_HOOK.runtime = self.runtime
            if self.step.copy is not None and self.runtime.norm_ids:
                ops.NORM_HOOK = self.runtime
        return self

    def __exit__(self, *exc):
        if self.step is not None:
            layers.LORA_HOOK.runtime = None
            ops.NORM_HOOK = None
            self.runtime.step = None
            self.runtime.host.begin(None)
        return False


def mix_at(params, position: int) -> tuple:
    """The adapters of a request (SamplingParams: lora with lora_starts) that its token at position takes: those
    whose first token (activated LoRA: the start of the invocation sequence) is at or before it."""
    starts = params.lora_starts or (0,) * len(params.lora)
    return tuple(m for m, s in zip(params.lora, starts) if 0 <= s <= position)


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


def base_reader(model_path: str, prefix: str):
    """LoraRuntime.base_weight for the checkpoint at model_path (prefix: its text prefix): the FP32 rows of a module
    that the checkpoint holds as an FP16, BF16 or FP32 weight (the name as it is, or with the prefix; what "bias":
    its bias), else None. None for a GGUF folder."""
    from .checkpoint import Checkpoint

    try:
        ckpt = Checkpoint(model_path)
    except (FileNotFoundError, OSError, ValueError):
        return None
    if not isinstance(ckpt, Checkpoint):
        return None

    def read(module: str, r0: int, r1: int, what: str = "weight") -> torch.Tensor | None:
        for name in (module, f"{prefix}{module}"):
            key = f"{name}.{what}"
            if key in ckpt and ckpt.kind(name) == "dense" and \
                    ckpt._handle(key).get_slice(key).get_dtype() in ("BF16", "F16", "F32"):
                return ckpt.rows(key, r0, r1).float()
        return None

    return read


def load(runtime: LoraRuntime, model_path: str, name: str, path: str) -> Resident:
    """Load the adapter at path as name while the engine runs (every rank reads the file itself): its parts go to
    pinned host memory first, then to the GPU when the budget has room beside the adapters there (else a step that
    uses it moves it in, as with --lora-memory). AdapterRefused, with the runtime as it was, for an adapter that the
    start would refuse, a name that is loaded, and an adapter larger than the budget."""
    from pathlib import Path

    from . import families

    if name in runtime.adapters:
        raise lora_io.AdapterRefused(f"an adapter named {name} is loaded already")
    raw = families.folder_config(Path(model_path)) or {}
    res = runtime.add(lora_io.read(path, families.for_raw(raw), raw, name=name), host=True)
    if res.nbytes > runtime.room():
        need = res.nbytes + runtime.norm_table_bytes()
        runtime.remove(name)
        need -= runtime.norm_table_bytes()
        raise lora_io.AdapterRefused(f"the adapter needs {need / 2**20:.1f} MiB of GPU memory on each GPU; the "
                                     f"engine keeps {runtime.budget / 2**20:.1f} MiB for adapters (--lora-memory)")
    if runtime.gpu_bytes() + res.nbytes <= runtime.room():
        runtime._to_gpu(name)
    if runtime.device.type == "cuda":
        torch.cuda.synchronize(runtime.device)
    return res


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
    runtime.base_weight = base_reader(model_path, runtime.prefix)
    for name, path in modules:
        try:
            res = runtime.add(lora_io.read(path, family, raw, name=name), host=budget is not None)
        except lora_io.AdapterRefused as e:
            raise lora_io.AdapterRefused(f"adapter {name}: {e}") from e
        need = res.nbytes + runtime.norm_table_bytes()
        if budget is not None and need > budget:
            raise lora_io.AdapterRefused(f"adapter {name} needs {need / 2**20:.1f} MiB of GPU memory; the "
                                         f"adapter memory (--lora-memory) is {budget / 2**20:.1f} MiB")
    runtime.budget = budget
    if budget is not None:
        for res in sorted(runtime.adapters.values(), key=lambda a: -a.nbytes):
            if runtime.gpu_bytes() + res.nbytes <= runtime.room():
                runtime._to_gpu(res.name)
    runtime.budget = runtime.gpu_bytes() + runtime.norm_table_bytes() if budget is None else budget
    torch.cuda.synchronize(runtime.device)
    return runtime
