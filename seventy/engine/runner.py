"""Runs scheduled work on the model: builds the step input, sends it to the tensor-parallel workers, runs the
forward pass, and returns the logits (rank 0).

A step payload has one tuple per sequence: (token ids, context length, block table, state slot, logits mode,
rope, image rows). rope is an int delta (positions are token index + delta on all axes) or explicit [3][n]
positions; image rows are (row in the chunk, image key, first image token, tokens), whose embeddings every rank
holds from an earlier encode() until release()."""

from __future__ import annotations

import contextlib
import pickle

import numpy as np
import torch

from ..engine.cache import ModelCache
from ..lora_runtime import mix_at
from ..model.moe import prefill_pass
from ..ops import kernels
from ..parallel import prompt_step
from . import penalties
from .graphs import DecodeGraphs
from .sampling import host_only
from .scheduler import Work
from .spec_graphs import SpecGraphs
from .step import SequenceChunk, StepInput


def broadcast_pixels(pixels: torch.Tensor, device) -> torch.Tensor:
    """pixels of rank 0 on every rank's device (torch.distributed broadcast from rank 0; the other ranks pass an
    empty tensor of the same shape and type on their device)."""
    pixels = pixels.to(device, non_blocking=True)
    torch.distributed.broadcast(pixels, 0)
    return pixels


def _positions(rope, ctx: int, n: int):
    if isinstance(rope, int):
        return None if rope == 0 else [list(range(ctx + rope, ctx + n + rope))] * 3
    return rope


def _head_slots(payload, rows: list[int] | None) -> list[int] | None:
    """The LoRA slot of each logit row of an eager step of payload whose row t uses slot rows[t]: every row of an
    item that asks for the logits of all its rows, the last row of an item that asks for its last one, in order
    (the rows of StepInput.build's logit_rows)."""
    if rows is None:
        return None
    out, at = [], 0
    for item in payload:
        n, mode = len(item[0]), item[4]
        if mode == "all":
            out += rows[at:at + n]
        elif mode == "last" and n:
            out.append(rows[at + n - 1])
        at += n
    return out


def build_step(payload, block_size: int, device, images: dict | None = None) -> StepInput:
    chunks = [SequenceChunk(list(ids), ctx, list(table), slot, positions=_positions(rope, ctx, len(ids)), logits=mode)
              for ids, ctx, table, slot, mode, rope, _ in payload]
    step = StepInput.build(chunks, block_size, device)
    for b, item in enumerate(payload):
        for row, key, first, count in item[6]:
            step.embeds[step.query_start[b] + row] = images[key][first : first + count]
    return step


class ModelRunner:
    def __init__(self, model, cache: ModelCache, device: torch.device, peers=(), drafter=None, lora=None):
        self.model = model
        self.lora = lora
        self.cache = cache
        self.device = device
        self.peers = list(peers)
        self.graphs: DecodeGraphs | None = None
        self.penalized: list[bool] = []
        self.drafter = drafter
        self.mtp = drafter is not None and hasattr(drafter, "after_verify")
        self.layers = drafter.cfg.target_layers if drafter is not None else ()
        self._run_step = None
        self._feats = None
        self._mtp_out = None
        self._stash = None
        self._step = None
        self.spec_graphs: SpecGraphs | None = None
        self.images: dict[str, torch.Tensor] = {}

    def capture_spec(self, max_blocks_per_seq: int, buckets: tuple[int, ...],
                     plain_buckets: tuple[int, ...] = (), narrow: bool = True) -> None:
        """The speculative graphs (SpecGraphs) of buckets, and PLAIN graphs of plain_buckets, on every rank; narrow:
        also the second set on tensor parallel ranks."""
        self._send(("capture_spec", max_blocks_per_seq, list(buckets), list(plain_buckets), narrow))
        self.spec_graphs = SpecGraphs(self.model, self.drafter, self.cache, self.device, max_blocks_per_seq, buckets,
                                      plain_buckets, narrow, self.lora)
        self.spec_graphs.capture()
        for p in self.peers:
            if not p.poll(900):
                raise RuntimeError("a tensor-parallel worker did not finish capturing CUDA graphs")
            reply = p.recv()
            if reply[0] != "captured":
                raise RuntimeError(f"a worker failed to capture CUDA graphs: {reply}")

    def spec_step(self, rows: list[dict], verify: int | None = None, mask_step: int = 0) -> dict:
        """Start a speculative graph step on every rank (SpecGraphs.pack: rows, verify, mask_step) and return its
        outputs on this rank's GPU (not yet computed)."""
        if self.lora is not None and any(r.get("lora") for r in rows):
            for r, s in zip(rows, self._slots([r.get("lora") or () for r in rows])):
                r["lora_slot"] = s
        packed = self.spec_graphs.pack(rows, verify, mask_step)
        self._send(("spec", packed))
        return self.spec_graphs.run_packed(*packed)

    def _send(self, msg) -> None:
        if self.peers:
            data = pickle.dumps(msg)
            for p in self.peers:
                p.send_bytes(data)

    @staticmethod
    def payload(work: list[Work]) -> list[tuple]:
        out = []
        for w in work:
            r = w.request
            rows = [(row, f"{r.id}/{i}", first, n) for row, i, first, n in r.image_rows(w.start, w.count)]
            out.append((w.ids(), w.start, r.blocks, r.slot, w.logits, r.rope(w.start, w.count), rows))
        return out

    def encode(self, key: str, pixels, lora: tuple = ()) -> None:
        """Run the vision tower on a resized image (a numpy array: uint8 [H, W, 3], a video frame pair, or a Pixtral
        tower's float32 input) on every rank; keep the embeddings as key. With tensor-parallel workers, the message
        carries only the shape and type: rank 0 copies the pixels to its GPU and broadcasts them over the process
        group (a pipe would carry the whole array to each worker, about 0.1 s for a large Pixtral image). lora: the
        request's adapter stack, whose terms on the vision tower apply (_vision)."""
        if not self.peers:
            self.encode_local(key, pixels, lora)
            return
        self._send(("encode_bcast", key, tuple(pixels.shape), str(pixels.dtype), tuple(lora)))
        self.images[key] = self._vision(broadcast_pixels(torch.from_numpy(pixels), self.device), lora)

    def encode_local(self, key: str, pixels, lora: tuple = ()) -> None:
        self.images[key] = self._vision(torch.from_numpy(pixels), lora)

    def encode_broadcast(self, key: str, shape: tuple, dtype: str, lora: tuple = ()) -> None:
        """A worker's side of encode(): receive the pixels from rank 0, then run the vision tower."""
        empty = torch.empty(shape, dtype=getattr(torch, dtype), device=self.device)
        self.images[key] = self._vision(broadcast_pixels(empty, self.device), lora)

    def _vision(self, image: torch.Tensor, lora: tuple) -> torch.Tensor:
        """The vision tower's embeddings of image, with the terms of the adapter stack lora on its projections
        (LoraRuntime.vision_terms) when it has any; the launches of a prompt step (kernels.prompt_launches)."""
        terms = self.lora.vision_terms(lora) if self.lora is not None and lora else None
        with kernels.prompt_launches():
            return self.model.vision.encode(image, lora=terms) if terms else self.model.vision.encode(image)

    def release(self, keys: list[str]) -> None:
        if keys:
            self._send(("release", keys))
            self.release_local(keys)

    def release_local(self, keys: list[str]) -> None:
        for k in keys:
            self.images.pop(k, None)

    def capture(self, max_blocks_per_seq: int, buckets: tuple[int, ...]) -> None:
        msg = pickle.dumps(("capture", max_blocks_per_seq, list(buckets)))
        for p in self.peers:
            p.send_bytes(msg)
        self.graphs = DecodeGraphs(self.model, self.cache, self.device, max_blocks_per_seq, buckets, self.lora)
        self.graphs.capture()
        for p in self.peers:
            if not p.poll(900):
                raise RuntimeError("a tensor-parallel worker did not finish capturing CUDA graphs")
            reply = p.recv()
            if reply[0] != "captured":
                raise RuntimeError(f"a worker failed to capture CUDA graphs: {reply}")

    def copy(self, copies: list[tuple[str, int, int]]) -> None:
        """Make the plan's cache copies (prefix cache) on every rank before the step."""
        self._send(("copy", copies))
        self.cache.apply(copies)

    def run_decode(self, work: list[Work]) -> torch.Tensor:
        """Decode work (one new token per sequence) through the CUDA graphs when a bucket fits and no request uses an
        adapter with whole module copies that the copy graphs do not take (LoraRuntime.copies_in). self.penalized
        tells, for each row, whether its logits already have its sampling penalties (the graphs apply them; rows that
        ask for logprobs keep the host path)."""
        if self.graphs is None or self.graphs.bucket(len(work)) is None or (
                getattr(self, "lora", None) is not None and self.lora.copies_in([w.request.params.lora for w in work])):
            self.penalized = [False] * len(work)
            return self.run(work)
        payload, rebuilds, self.penalized = [], [], []
        for w in work:
            r, p = w.request, w.request.params
            on = penalties.in_graph(p) and p.logprobs is None and not p.logit_bias and host_only(p) is None
            counted = on and penalties.has_penalty(p)
            if counted and (r.pen_slot != r.slot or r.pen_len != len(r.output) - 1):
                rebuilds.append((r.slot, penalties.prompt_ids(r),
                                 np.asarray(penalties.windowed(p, r.output[:-1]), dtype=np.int32)))
            row = (int(r.token_range(w.start, w.start + 1)[0]), w.start, r.slot, r.rope_delta,
                   *(penalties.values(p) if counted else penalties.NEUTRAL))
            if on:
                leave = penalties.leaving_tokens(p, r.output, len(r.output) - 1, 1)[0] if counted else -1
                row += (leave, *penalties.force_inputs(r))
            payload.append(row)
            r.pen_slot, r.pen_len = (r.slot, len(r.output)) if counted else (None, -1)
            self.penalized.append(on)
        updates = self.graphs.table_updates([(w.request.slot, w.request.blocks, (w.request.id, w.request.blocks_epoch))
                                             for w in work])
        lora_slots = self.lora_slots(work)
        self._send(("decode", payload, updates, rebuilds, lora_slots))
        return self.graphs.run(payload, updates, rebuilds, lora_slots)

    def lora_slots(self, work: list[Work]) -> list[int] | None:
        """The LoRA mix slot of each work item's request at its first token (-1: no adapter; lora_runtime.mix_at:
        an activated LoRA only from the start of its invocation sequence), or None when no request has adapters."""
        if self.lora is None or not any(w.request.params.lora for w in work):
            return None
        return self._slots([mix_at(w.request.params, w.start) for w in work])

    def _slots(self, mixes: list[tuple]) -> list[int]:
        """The slots of mixes; every rank applies the slot operations (evictions, slot writes) now, on the stream
        before the step (seventy.lora_runtime.LoraRuntime.slots_for)."""
        slots, ops = self.lora.slots_for(mixes)
        if ops:
            self._send(("lora_ops", ops))
            self.lora.apply_ops(ops)
        return slots

    def apply_lora(self, ops: list[tuple]) -> None:
        """A worker's side of _slots: apply rank 0's slot operations."""
        self.lora.apply_ops(ops)

    def lora_load(self, name: str, path: str, model_path: str) -> None:
        """Load an adapter on every rank (lora_runtime.load); AdapterRefused with the first reason, after every
        rank that loaded it unloaded it again."""
        from .. import lora as lora_io
        from .. import lora_runtime

        self._send(("lora_load", name, path, model_path))
        reason = None
        try:
            lora_runtime.load(self.lora, model_path, name, path)
        except (lora_io.AdapterRefused, OSError, ValueError, RuntimeError) as e:
            reason = str(e)
        for p in self.peers:
            if not p.poll(900):
                raise RuntimeError("a tensor-parallel worker did not answer the adapter load")
            reply = p.recv()
            if reply[0] != "lora_loaded" and reason is None:
                reason = str(reply[1])
        if reason is not None:
            self.lora_unload(name)
            raise lora_io.AdapterRefused(reason)

    def lora_room(self, later: tuple, room: int, rows: int, graph_rows: int) -> None:
        """Set the work rooms of the adapters loaded while the engine runs on every rank (LoraRuntime.plan_room)."""
        self._send(("lora_room", later, room, rows, graph_rows))
        self.lora.plan_room(later, room, rows, graph_rows)

    def lora_unload(self, name: str) -> None:
        """Unload an adapter on every rank (LoraRuntime.remove; no step uses it)."""
        self._send(("lora_unload", name))
        self.lora.remove(name)

    def capture_lora(self) -> None:
        """Capture the adapter graphs (the LoRA and copy sets of DecodeGraphs and SpecGraphs) again on every
        rank."""
        self._send(("capture_lora",))
        if self.graphs is not None:
            self.graphs.capture_lora()
        if self.spec_graphs is not None:
            self.spec_graphs.capture_lora()
        for p in self.peers:
            if not p.poll(900):
                raise RuntimeError("a tensor-parallel worker did not finish capturing CUDA graphs")
            reply = p.recv()
            if reply[0] != "captured":
                raise RuntimeError(f"a worker failed to capture CUDA graphs: {reply}")

    def _lora_rows(self, work: list[Work]) -> list[int] | None:
        """The LoRA slot of every row of an eager step (each token's mix, lora_runtime.mix_at: an activated LoRA from
        the start of its invocation sequence on), or None when no request has adapters."""
        if self.lora is None or not any(w.request.params.lora for w in work):
            return None
        return self._slots([mix_at(w.request.params, w.start + i) for w in work for i in range(w.count)])

    def run(self, work: list[Work], capture: bool = False, prompt: bool = False) -> torch.Tensor:
        """FP32 logits for the rows each work item asked for ("last": its last token, "all": every token), in order.
        With capture (speculative decoding), the drafter's context features of every row are kept. prompt: a prefill
        step (kernels.prompt_launches)."""
        payload = self.payload(work)
        rows = self._lora_rows(work)
        self._send(("step", payload, capture, rows, prompt))
        self._release_features()
        step = build_step(payload, self.cache.block_size, self.device, self.images)
        launches = kernels.prompt_launches() if prompt else contextlib.nullcontext()
        with launches, prompt_step(step), prefill_pass(step.num_tokens), self._lora_step(rows, payload):
            logits, cap = self.model.forward(step, self.cache, capture=self.layers if capture else ())
        self._feats = torch.cat([cap[i] for i in self.layers], dim=-1) if capture else None
        self._run_step = step if capture else None
        return logits

    def _release_features(self) -> None:
        """Drop the drafter features and the step input of the last forward step before the next one: the engine
        uses them only in the step that made them (drafter context, first drafts), and a prompt step's features (a
        value per row, target layer and hidden value) would otherwise stay allocated during the next prompt step,
        which the activation reserve's profile does not hold. The outputs of the prompt step's MTP pass (mtp_prefill,
        for mtp_first in the same step) go for the same reason."""
        self._feats = None
        self._run_step = None
        self._mtp_out = None

    def _lora_step(self, rows: list[int] | None, payload):
        """The LoRA context of an eager step of payload whose row t uses slot rows[t] (seventy.lora_runtime; None:
        none), with the slots of its logit rows (_head_slots)."""
        if self.lora is None:
            return contextlib.nullcontext()
        return self.lora.run(self.lora.eager_step(rows, _head_slots(payload, rows)) if rows is not None else None)

    def run_payload(self, payload, capture: bool, rows: list[int] | None = None, prompt: bool = False) -> None:
        """A worker's side of run()."""
        self._release_features()
        step = build_step(payload, self.cache.block_size, self.device, self.images)
        launches = kernels.prompt_launches() if prompt else contextlib.nullcontext()
        with launches, prompt_step(step), prefill_pass(step.num_tokens), self._lora_step(rows, payload):
            _, cap = self.model.forward(step, self.cache, capture=self.layers if capture else ())
        self._feats = torch.cat([cap[i] for i in self.layers], dim=-1) if capture else None
        self._run_step = step if capture else None

    def verify_payload(self, payload, rows: list[int] | None = None) -> None:
        self._release_features()
        self._step = build_step(payload, self.cache.block_size, self.device)
        self._stash = {}
        with self._lora_step(rows, payload):
            _, cap = self.model.forward(self._step, self.cache, capture=self.layers, stash=self._stash)
        self._feats = torch.cat([cap[i] for i in self.layers], dim=-1)

    def verify(self, work: list[Work]) -> torch.Tensor:
        """Speculative verify step: logits of every row; state commits wait for accept()."""
        payload = self.payload(work)
        rows = self._lora_rows(work)
        self._send(("verify", payload, rows))
        self._release_features()
        self._step = build_step(payload, self.cache.block_size, self.device)
        self._stash = {}
        with self._lora_step(rows, payload):
            logits, cap = self.model.forward(self._step, self.cache, capture=self.layers, stash=self._stash)
        self._feats = torch.cat([cap[i] for i in self.layers], dim=-1)
        return logits

    def accept(self, commit_lens: list[int], rows: list[int], positions: list[int], slots: list[int]) -> None:
        """Commit the accepted rows of the last verify step and add their context to the drafter."""
        self._send(("accept", commit_lens, rows, positions, slots))
        lens = torch.tensor(commit_lens, dtype=torch.int32, device=self.device)
        self.model.commit(self._step, self.cache, self._stash, lens)
        self._stash = None
        if not self.mtp:
            self.context(rows, positions, slots, send=False)

    def context(self, rows: list[int], positions: list[int], slots: list[int], send: bool = True) -> None:
        """Write the drafter context of rows of the last step's features."""
        if send:
            self._send(("context", rows, positions, slots))
        if not rows:
            return
        r, pos, sl = (self._upload(x) for x in (rows, positions, slots))
        with kernels.row_variant():
            self.drafter.write_context(self._feats[r], pos, sl)

    def _upload(self, values: list[int]) -> torch.Tensor:
        """values as an int64 tensor on the device, without making the host wait: through page-locked memory and a
        non-blocking copy. A copy from pageable memory (torch.tensor(values, device=...)) waits for every kernel
        queued on the stream: in the middle of a prompt's prefill, the host then prepared the next step while the
        GPU waited (the drafter context of each checkpoint of a 1M-token prompt on Qwen4-35B-A3B with DFlash2 on 4
        GPUs: 1.0 s, 0.45 %, of its cold prefill)."""
        t = torch.tensor(values, dtype=torch.long)
        if self.device.type != "cuda":
            return t.to(self.device)
        return t.pin_memory().to(self.device, non_blocking=True)

    def draft(self, anchors: list[int], starts: list[int], slots: list[int], temperatures: list[float], generators):
        self._send(("draft", anchors, starts, slots))
        dev = self.device
        with kernels.row_variant():
            return self.drafter.draft(torch.tensor(anchors, device=dev), torch.tensor(starts, device=dev),
                                      torch.tensor(slots, device=dev), temperatures, generators)

    def _tensors(self, *lists, dtype=torch.long):
        return [torch.tensor(x, dtype=dtype, device=self.device) for x in lists]

    def _tables(self, tables: list[list[int]]) -> torch.Tensor:
        """Block tables padded with the scratch block, with columns past the longest table for the MTP drafts
        (which run up to two blocks of rows past a sequence's end; the attention reads the table at each position)."""
        width = max((len(t) for t in tables), default=1) + self.drafter.table_margin(self.cache.block_size)
        out = torch.full((len(tables), max(width, 1)), self.cache.scratch_block, dtype=torch.int32)
        for i, t in enumerate(tables):
            out[i, : len(t)] = torch.tensor(t, dtype=torch.int32)
        return out.to(self.device)

    def mtp_prefill(self, row_tokens: list[int], send: bool = True) -> None:
        """MTP keys and values of the last prefill step's rows (row_tokens: the token after each row); keeps the
        pass's outputs for mtp_first."""
        if send:
            self._send(("mtp_prefill", row_tokens))
        (tokens,) = self._tensors(row_tokens)
        with kernels.row_variant():
            self._mtp_out = self.drafter.run(tokens, self._feats, self._run_step, self.cache)

    def mtp_first(self, rows, tokens, positions, tables, deltas, slots, ready=None, send: bool = True):
        """First drafts after a prefill: rows index the last prefill step's rows (each sequence's last prefill row);
        ready flags the rows whose token the prefill's MTP pass already took (MtpDrafter.first)."""
        if send:
            self._send(("mtp_first", rows, tokens, positions, tables, deltas, slots, ready))
        r, tok, pos, dl, sl = self._tensors(rows, tokens, positions, deltas, slots)
        out = self._mtp_out[r] if ready and any(ready) else None
        with kernels.row_variant():
            return self.drafter.first(self._feats[r], tok, pos, self._tables(tables), dl, sl, self.cache, out, ready)

    def mtp_verify(self, row_tokens, last_rows, positions, tables, deltas, slots, send: bool = True):
        """Drafts after a verify step outside the CUDA graphs: row_tokens is the token after each verify row,
        last_rows each sequence's last accepted row, positions where the next MTP pass of each sequence goes."""
        if send:
            self._send(("mtp_verify", row_tokens, last_rows, positions, tables, deltas, slots))
        rt, lr, pos, dl, sl = self._tensors(row_tokens, last_rows, positions, deltas, slots)
        with kernels.row_variant():
            return self.drafter.after_rows(self._step, self._feats, rt, lr, pos, self._tables(tables), dl, sl,
                                           self.cache)

    def close(self) -> None:
        for p in self.peers:
            try:
                p.send_bytes(pickle.dumps(("exit",)))
            except (BrokenPipeError, EOFError, OSError):
                pass
