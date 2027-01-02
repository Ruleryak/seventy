"""CUDA graphs of decode steps: one new token for each of up to B sequences, for each batch size bucket B.

A captured step reads its inputs from static device tensors; every step copies the real values in and replays
the graph. Rows beyond the real batch point at the cache's scratch block and scratch state slot. Every
tensor-parallel rank captures the same buckets in the same order, because the graphs contain collectives.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from ..lora_mix import step_entries
from ..memory import BUCKETS
from .cache import ModelCache
from .penalties import CLOSE_MAX, NEUTRAL, NO_FORCE
from .step import StepInput

CAPTURE_MODE = "thread_local"
"""The capture_error_mode of every CUDA graph capture of the engine (torch.cuda.graph). The filler thread of the GPU
expert cache queues its copies on a stream of its own and polls them (cudaEventQuery) while the engine captures: in
PyTorch's default mode ("global") such a call from another thread voids the capture ("operation failed due to a
previous error during capture"), when a warm-up step's fills are still in flight at the capture."""


def spec_buckets(limit: int, mode: str | None = None) -> tuple[int, ...]:
    """Batch sizes that get a graph of a whole speculative step, up to limit sequences: every size (mode "all", the
    default) or the powers of two and limit (mode "pow2"; SEVENTY_SPEC_BUCKETS sets the mode). A batch replays the
    smallest graph that holds it. A speculative step computes a block of rows for each sequence (8 with DFlash2), and
    at those row counts the verify GEMMs cost about as much as the rows they compute, so a batch in a larger graph
    costs about that graph's time."""
    if (mode or os.environ.get("SEVENTY_SPEC_BUCKETS", "all")) == "pow2":
        return tuple(b for b in BUCKETS if b <= limit) + (() if limit in BUCKETS else (limit,))
    return tuple(range(1, limit + 1))


class PinnedInputs:
    """Pinned host mirrors of a graph's static inputs that change rarely (state slots, block tables, penalty
    settings): a step copies them asynchronously and skips the ones that did not change. Each mirror holds what its device tensor holds (it starts as a copy of it,
    and every send copies the same region of the mirror to the device). An event after the copies of a step keeps a
    mirror from changing while an earlier copy from it can still run."""

    def __init__(self, tensors: list[torch.Tensor]):
        self.tensors = tensors
        self.host = [t.cpu().pin_memory() for t in tensors]
        self.arrays = [h.numpy() for h in self.host]
        self.event = torch.cuda.Event()
        self.event.record(torch.cuda.current_stream(tensors[0].device))

    def begin(self) -> None:
        """Wait until the copies of the previous step have run."""
        self.event.synchronize()

    def send(self, i: int, values: np.ndarray) -> None:
        """Make tensor i hold values in its leading region of the same shape (skipped when it already does)."""
        region = tuple(slice(0, n) for n in values.shape)
        mirror = self.arrays[i][region]
        if np.array_equal(mirror, values):
            return
        mirror[...] = values
        self.tensors[i][region].copy_(self.host[i][region], non_blocking=True)

    def end(self) -> None:
        """Mark the end of this step's copies."""
        self.event.record(torch.cuda.current_stream(self.tensors[0].device))


class PackedInputs:
    """The inputs that change at every step (token ids, positions, context lengths, KV slots) of a bucket of b rows
    in one device buffer, which the graph's step reads through typed views, filled from one of two pinned host
    buffers by one asynchronous copy. An event per host buffer keeps it from changing while its last copy can still
    run. With lora, the buffer also holds the step table of the LoRA kernels (b entries of int32 (slot, first, end, 0),
    16-byte aligned: the kernels read an entry as one int4) and its row list (b int32; seventy.lora_mix.step_entries);
    with copies also the mix slot of each row (b int32: the copy graphs' LoraRuntime.graph_copy) and the mix slot of
    each norm lane (b int32: the copy graphs with norm lanes, LoraRuntime.lanes_for).
    """

    def __init__(self, b: int, device: torch.device, lora: bool = False, copies: bool = False):
        self.b = b
        self.lora_at = -(-40 * b // 16) * 16
        size = self.lora_at + (28 if copies else 20) * b if lora else 40 * b
        self.device_buffer = torch.zeros(size, dtype=torch.uint8, device=device)
        self.host = [torch.zeros(size, dtype=torch.uint8).pin_memory() for _ in range(2)]
        self.events = [torch.cuda.Event() for _ in range(2)]
        self.turn = 0

    def views(self, buffer: torch.Tensor) -> tuple:
        """(token ids int64 [b], positions int64 [3, b], context lengths int32 [b], KV slots int32 [b]) of a
        buffer (device tensors or host numpy arrays)."""
        b = self.b
        if buffer.is_cuda:
            return (buffer[: 8 * b].view(torch.int64), buffer[8 * b : 32 * b].view(torch.int64).view(3, b),
                    buffer[32 * b : 36 * b].view(torch.int32), buffer[36 * b : 40 * b].view(torch.int32))
        raw = buffer.numpy()
        return (raw[: 8 * b].view(np.int64), raw[8 * b : 32 * b].view(np.int64).reshape(3, b),
                raw[32 * b : 36 * b].view(np.int32), raw[36 * b : 40 * b].view(np.int32))

    def lora_views(self, buffer: torch.Tensor) -> tuple:
        """(LoRA step table int32 [b, 4], row list int32 [b]) of a buffer of a LoRA bucket (device tensors or host
        numpy arrays)."""
        b, at = self.b, self.lora_at
        if buffer.is_cuda:
            return (buffer[at : at + 16 * b].view(torch.int32).view(b, 4),
                    buffer[at + 16 * b : at + 20 * b].view(torch.int32))
        raw = buffer.numpy()
        return raw[at : at + 16 * b].view(np.int32).reshape(b, 4), raw[at + 16 * b : at + 20 * b].view(np.int32)

    def lora_host(self) -> tuple:
        """The LoRA views of the host buffer of the current turn (after next_host)."""
        return self.lora_views(self.host[self.turn])

    def slot_view(self, buffer: torch.Tensor):
        """The mix slot of each row (int32 [b]) of a buffer of a bucket with copies (device tensor or host array)."""
        b, at = self.b, self.lora_at + 20 * self.b
        if buffer.is_cuda:
            return buffer[at : at + 4 * b].view(torch.int32)
        return buffer.numpy()[at : at + 4 * b].view(np.int32)

    def lane_view(self, buffer: torch.Tensor):
        """The mix slot of each norm lane (int32 [b], the first lanes of a graph's lane count) of a buffer of a bucket
        with copies (device tensor or host array)."""
        b, at = self.b, self.lora_at + 24 * self.b
        if buffer.is_cuda:
            return buffer[at : at + 4 * b].view(torch.int32)
        return buffer.numpy()[at : at + 4 * b].view(np.int32)

    def next_host(self) -> tuple:
        """The numpy views of the next host buffer, once its last copy has run."""
        self.turn ^= 1
        self.events[self.turn].synchronize()
        return self.views(self.host[self.turn])

    def send(self) -> None:
        """Copy the host buffer of next_host to the device."""
        self.device_buffer.copy_(self.host[self.turn], non_blocking=True)
        self.events[self.turn].record()


class DecodeGraphs:
    """The decode graphs of every bucket. With lora (seventy.lora_runtime.LoraRuntime), a second set of the same
    buckets holds the LoRA launches of every hooked Linear; a step with adapter rows replays it, a step without them
    replays the plain set, which holds no LoRA launch. When a loaded adapter holds whole copies (LoraRuntime.has_copies),
    a third set (copy_graphs) holds the LoRA launches and the copies too; a step with rows of such adapters replays it
    (LoraRuntime.copy_slots). When those adapters hold copies of norms that layers apply per mix, each bucket also has
    copy graphs with 1, 2, 4 .. norm lanes (lane_graphs, LoraRuntime.lane_counts); a step whose rows have such mixes
    replays the one with the fewest lanes that hold them (LoraRuntime.lanes_for). They write their logits into the
    logits of the bucket's copy graph."""

    def __init__(self, model, cache: ModelCache, device: torch.device, max_blocks_per_seq: int,
                 buckets: tuple[int, ...] = BUCKETS, lora=None):
        self.model = model
        self.lora = lora
        self.lora_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self.copy_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self.lane_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.lane_counts: dict[int, list[int]] = {}
        self.copies = lora is not None and lora.has_copies()
        self.cache = cache
        self.device = device
        self.width = max_blocks_per_seq
        self.buckets = tuple(sorted(b for b in buckets if b <= cache.num_slots + 64))
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, StepInput, torch.Tensor]] = {}
        self.pen: dict[int, tuple[torch.Tensor, ...]] = {}
        self.inputs: dict[int, PinnedInputs] = {}
        self.packed: dict[int, PackedInputs] = {}
        self.sent_keys: dict[int, tuple] = {}
        self.table_version = 0
        self.penalties = cache.penalties(model.vocab_span)
        self.sent: dict[int, tuple] = {}
        self.tables = np.zeros((0, 0), dtype=np.int32)
        self.slot_len: dict[int, int] = {}

    def _static_step(self, b: int) -> StepInput:
        dev = self.device
        scratch = self.cache.scratch_block
        packed = self.packed[b] = PackedInputs(b, dev, lora=self.lora is not None, copies=self.lora is not None)
        token_ids, positions, context_lens, kv_slots = packed.views(packed.device_buffer)
        context_lens.zero_()
        kv_slots.fill_(scratch * self.cache.block_size)
        return StepInput(
            token_ids=token_ids,
            positions=positions,
            block_tables=torch.full((b, self.width), scratch, dtype=torch.int32, device=dev),
            logit_rows=torch.arange(b, dtype=torch.long, device=dev),
            query_start=list(range(b + 1)),
            context_lens=[0] * b,
            state_slots=[self.cache.scratch_slot] * b,
            block_size=self.cache.block_size,
            query_start_t=torch.arange(b + 1, dtype=torch.int32, device=dev),
            context_lens_t=context_lens,
            state_slots_t=torch.full((b,), self.cache.scratch_slot, dtype=torch.int32, device=dev),
            kv_slots_t=kv_slots,
            max_blocks=0,
        )

    def capture_lora(self) -> None:
        """Capture the LoRA set (and the copy set when a loaded adapter holds copies) again, in the memory pool of
        the start, after the loaded adapters changed (seventy.engine.engine.Engine.load_lora); the plain set stays."""
        self.lora_graphs.clear()
        self.copy_graphs.clear()
        self.lane_graphs.clear()
        self.lane_counts.clear()
        self.copies = self.lora.has_copies()
        side = torch.cuda.Stream(self.device)
        for b in sorted(self.buckets, reverse=True):
            self._capture_lora(b, self.pool, side)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        if self.copies:
            self.lora.mark_copy_graphs("decode")

    def _capture_lora(self, b: int, pool, side) -> None:
        """The LoRA graph of bucket b, and its copy graphs when copies is set (capture): the one without norm lanes,
        then those with the lane counts that the runtime gives after it (lane_counts)."""
        static = self.graphs[b][1]
        pen = self.pen[b]
        args = (static, pen[:len(NEUTRAL)], *pen[len(NEUTRAL):])
        packed = self.packed[b]
        entries, rows = packed.lora_views(packed.device_buffer)
        kinds = [("lora", None)]
        if self.copies:
            row_slot = packed.slot_view(packed.device_buffer)
            row_slot.fill_(-1)
            kinds.append(("copies", row_slot))
        for kind, row_slot in kinds:
            tables = self.lora.graph_step(entries, rows, b, row_slot=row_slot)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side), self.lora.run(tables):
                self._body(*args)
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, capture_error_mode=CAPTURE_MODE), self.lora.run(tables):
                logits = self._body(*args)
            (self.copy_graphs if kind == "copies" else self.lora_graphs)[b] = (graph, logits)
        if not self.copies:
            return
        counts = self.lane_counts[b] = self.lora.lane_counts(b)
        shared = self.copy_graphs[b][1]
        lanes = packed.lane_view(packed.device_buffer)
        lanes.fill_(self.lora.BASE_ROW)
        for g in counts:
            tables = self.lora.graph_step(entries, rows, b, row_slot=row_slot, lanes=lanes[:g])
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side), self.lora.run(tables):
                self._body(*args)
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, capture_error_mode=CAPTURE_MODE), self.lora.run(tables), \
                    torch.inference_mode():
                shared.copy_(self._body(*args))  # shared: the copy graph's logits, an inference tensor of the model
            self.lane_graphs[(b, g)] = graph

    def capture(self) -> None:
        """The graphs of every bucket, in one memory pool; the warm-ups use one side stream and the allocator's cache
        is emptied at the end (see SpecGraphs.capture)."""
        pool = self.pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream(self.device)
        for b in sorted(self.buckets, reverse=True):
            static = self._static_step(b)
            dev = self.device
            pen = tuple(torch.full((b,), v, dtype=torch.float32, device=dev) for v in NEUTRAL)
            ones = torch.ones(b, dtype=torch.long, device=dev)
            leaving = torch.full((b, 1), -1, dtype=torch.long, device=dev)
            force = (torch.full((b,), NO_FORCE, dtype=torch.int32, device=dev),
                     torch.full((b, CLOSE_MAX), -1, dtype=torch.long, device=dev),
                     torch.zeros(b, dtype=torch.int32, device=dev), torch.full((b,), -1, dtype=torch.long, device=dev))
            self.pen[b] = (*pen, ones, leaving, force)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._body(static, pen, ones, leaving, force)
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, capture_error_mode=CAPTURE_MODE):
                logits = self._body(static, pen, ones, leaving, force)
            self.graphs[b] = (graph, static, logits)
            if self.lora is not None:
                self._capture_lora(b, pool, side)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        if self.copies:
            self.lora.mark_copy_graphs("decode")

    def _body(self, static: StepInput, pen: tuple[torch.Tensor, ...], ones: torch.Tensor, leaving: torch.Tensor,
              force: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """One decode step: the input token (the newest output token) joins its slot's penalty counts (and the token
        that leaves its penalty window, if any, leaves them), then the forward step, whose logits get each row's
        penalties and forced token (seventy.engine.penalties)."""
        self.penalties.add(static.state_slots_t, static.token_ids[:, None], ones, leaving)
        self.model.penalty_ctx = self.penalties.context(static.state_slots_t, None, 1, *pen, force=force)
        try:
            logits, _ = self.model.forward(static, self.cache)
        finally:
            self.model.penalty_ctx = None
        return logits

    def bucket(self, n: int) -> int | None:
        return next((b for b in self.buckets if b >= n), None)

    def table_updates(self, rows: list[tuple]) -> list[tuple]:
        """(slot, first, total, ids) for each (slot, blocks, table_key) whose block table differs from what the
        ranks have: the appended blocks when the slot holds the same sequence with the same block list (table_key:
        sequence id, blocks epoch), else the whole table (as SpecGraphs._table_updates)."""
        updates = []
        for slot, blocks, key in rows:
            total = len(blocks)
            sent = self.sent.get(slot)
            same = key is not None and sent is not None and sent[0] == key
            if same and sent[1] == total:
                continue
            first = sent[1] if same and sent[1] < total else 0
            updates.append((slot, first, total, np.asarray(blocks[first:], dtype=np.int32)))
            self.sent[slot] = (key, total)
        return updates

    def _apply_tables(self, updates: list) -> None:
        """Take table_updates into the block tables of the slots: row s of self.tables is the table of slot s, with
        the scratch block after its slot_len[s] blocks, so that a step's table is one gather of its slots' rows."""
        if updates:
            self.table_version += 1
        for slot, first, total, ids in updates:
            rows, width = self.tables.shape
            if slot >= rows or total > width:
                grown = np.full((max(rows, slot + 1), max(width, total, 64, 2 * width if total > width else 0)),
                                self.cache.scratch_block, dtype=np.int32)
                grown[:rows, :width] = self.tables
                self.tables = grown
            row = self.tables[slot]
            row[first:total] = ids
            row[total : self.slot_len.get(slot, 0)] = self.cache.scratch_block
            self.slot_len[slot] = total

    def _send_config(self, b: int, st: StepInput, payload: list[tuple], width: int, slots_changed: bool | None,
                     table_changed: bool | None, penalties_changed: bool | None) -> None:
        """Copy the inputs of bucket b that change rarely (state slots, block tables, penalty settings) through
        their pinned mirrors; None: send it (the first step of the bucket)."""
        inputs = self.inputs.get(b)
        if inputs is None:
            p0, p1, p2, _, leaving, force = self.pen[b]
            inputs = self.inputs[b] = PinnedInputs([st.state_slots_t, st.block_tables, p0, p1, p2, leaving, *force])
        inputs.begin()
        if slots_changed is not False:
            slots = np.full(b, self.cache.scratch_slot, dtype=np.int32)
            slots[: len(payload)] = [p[2] for p in payload]
            inputs.send(0, slots)
        if table_changed is not False:
            table = np.full((b, width), self.cache.scratch_block, dtype=np.int32)
            ids = np.fromiter((p[2] for p in payload), dtype=np.intp, count=len(payload))
            np.take(self.tables[:, :width], ids, axis=0, out=table[: len(payload)])
            inputs.send(1, table)
        if penalties_changed is not False:
            pen = np.array([NEUTRAL] * b, dtype=np.float32)
            leave = np.full((b, 1), -1, dtype=np.int64)
            off = np.full(b, NO_FORCE, dtype=np.int32)
            close = np.full((b, CLOSE_MAX), -1, dtype=np.int64)
            close_len = np.zeros(b, dtype=np.int32)
            end = np.full(b, -1, dtype=np.int64)
            for i, p in enumerate(payload):
                if len(p) > 4:
                    pen[i] = p[4:7]
                if len(p) > 7:
                    leave[i, 0], off[i], end[i] = p[7], p[8], p[10]
                    close[i, : len(p[9])] = p[9]
                    close_len[i] = len(p[9])
            for i, values in enumerate((*pen.T, leave, off, close, close_len, end), start=2):
                inputs.send(i, values)
        inputs.end()

    def run(self, payload: list[tuple], updates: list, rebuilds: list = (), lora_slots: list[int] | None = None
            ) -> torch.Tensor:
        """payload: (token id, context_len, state_slot, rope delta, presence, frequency, repetition, leaving token,
        force_off, closing tokens, think_end) per sequence (all after the rope delta may be left out: none); updates:
        table_updates of the sequences' block tables (every rank keeps per-slot tables); rebuilds: (slot, prompt or
        None, output) to set penalty counts before the step (the output in the window without its newest token, which
        the step adds); lora_slots: the LoRA mix slot of each sequence (-1: none), or None. Returns the logits of the
        real rows."""
        n = len(payload)
        b = self.bucket(n)
        graph, st, logits = self.graphs[b]
        bs = self.cache.block_size
        scratch = self.cache.scratch_block
        self._apply_tables(updates)
        for slot, prompt, output in rebuilds:
            self.penalties.rebuild(slot, prompt, output)
        packed = self.packed[b]
        ids, pos, ctx, kv = packed.next_host()
        for i, (tok, c, slot, delta, *_) in enumerate(payload):
            t = self.tables[slot]
            ids[i], ctx[i] = tok, c
            pos[:, i] = c + delta
            kv[i] = t[c // bs] * bs + c % bs
        if n < b:
            ids[n:], pos[:, n:], ctx[n:], kv[n:] = 0, 0, 0, scratch * bs
        use_lora = lora_slots is not None and any(s >= 0 for s in lora_slots)
        use_copies = use_lora and self.copies and not self.lora.copy_slots().isdisjoint(lora_slots)
        if use_lora:
            entries, rows = packed.lora_host()
            e, r = step_entries(list(lora_slots) + [-1] * (b - n), b)
            entries[...], rows[...] = e, r[:b]
        lanes = 0
        if use_copies:
            packed.slot_view(packed.host[packed.turn])[...] = list(lora_slots) + [-1] * (b - n)
            lanes, slots = self.lora.lanes_for(lora_slots, self.lane_counts.get(b, []))
            if lanes:
                packed.lane_view(packed.host[packed.turn])[:lanes] = slots
        packed.send()
        slot_ids = tuple(p[2] for p in payload)
        width = max(self.slot_len[s] for s in slot_ids)
        keys = (slot_ids, (slot_ids, width, self.table_version), tuple(tuple(p[4:]) for p in payload))
        sent = self.sent_keys.get(b)
        if sent != keys:
            self.sent_keys[b] = keys
            changed = [None if sent is None else old != new for old, new in zip(sent or keys, keys)]
            self._send_config(b, st, payload, width, *changed)
        if use_copies:
            graph, logits = self.copy_graphs[b]
            if lanes:
                graph = self.lane_graphs[(b, lanes)]
        elif use_lora:
            graph, logits = self.lora_graphs[b]
        graph.replay()
        return logits[:n]
