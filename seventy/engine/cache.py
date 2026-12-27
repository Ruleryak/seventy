"""The model's per-sequence memory, as the model family's cache layout (seventy.families.CacheLayout) gives it: a
paged KV cache for each KV cache group of the layers (the attention keys and values, indexer keys), per-token data
of no layer (rotary positions), and a state slot per sequence for each per-layer state group (Gated DeltaNet
convolution and recurrent states, rings of keys), for windowed KV caches and for per-sequence data of no layer.

For the qwen family the layout is: a KV cache per attention layer, and a slot of Gated DeltaNet convolution and
recurrent state per sequence for the linear-attention layers. Qwen4-Exp models also keep, per KV cache token, the
token's rotary positions and per block of indexer_compress tokens the pooled QSA indexer key of each attention layer,
and per slot the last tokens and convolution inputs of each PLE layer and the last IDX_RING raw indexer keys of each
attention layer (csrc/qsa.cu, qsa_pool). On the CPU the raw indexer keys stay per token (idx_k), for the reference
path. The family's bind_cache sets the attribute names that its model code reads (k, v, conv, state, ...).

Each group is one stacked tensor over its layers, so copying a state slot or a KV block (for the prefix cache) is one
copy per group for all layers. The per-layer dictionaries are views into the stacks.

Host tier (allocate_host): page-locked host copies of KV blocks and state slots, for prefix-cache entries that leave
the GPU (scheduler.HostTier). A host block or slot holds the same data as a GPU block or slot, all layers together,
with the block or slot index first, so that consecutive host blocks are one contiguous copy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .. import families
from ..config import TextConfig
from ..families import ACTIVATION, KV_FORMAT, KVSpec, StateSpec
from ..families.qwen import IDX_RING
from ..parallel import SINGLE, Parallel
from ..split import kv_groups

HOST_COPY_BYTES = 64 << 20
"""Most bytes of KV blocks one gather or scatter on the GPU moves for a host copy (the size of its staging tensor)."""
SPILL_STAGE_BYTES = 8 << 20
"""The staging buffer of the spills on the side stream (ModelCache._spill): made once, at the first spill, and used
again for every gather (a buffer of the side stream's own pool, which the other streams cannot use)."""

__all__ = ["IDX_RING", "HOST_COPY_BYTES", "KVGroup", "StateGroup", "ModelCache"]


@dataclass
class KVGroup:
    """The stacked tensors of one KV cache name: k (keys), v (values or None), k_scale and v_scale (the scales of
    the INT8 KV formats: FP32 per row and head for int8, BF16 per group of KV_GROUP values for int8g32 (one more
    dimension); else None), with the layer (index 0) first, then the block (or for a windowed cache the slot), the
    row, and the vector. index: the stack position of each cache index (a layer that reads another layer's cache
    maps to the position of that cache)."""

    spec: KVSpec
    k: torch.Tensor
    v: torch.Tensor | None
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None
    index: dict[int, int]

    def views(self, which: str = "k") -> dict[int, torch.Tensor]:
        """{cache index: that layer's view} of one of the tensors (k, v, k_scale, v_scale)."""
        stacked = getattr(self, which)
        return {layer: stacked[i] for layer, i in self.index.items()}

    def tensors(self) -> list[torch.Tensor]:
        """The tensors of the group that exist."""
        return [t for t in (self.k, self.v, self.k_scale, self.v_scale) if t is not None]


@dataclass
class StateGroup:
    """The stacked tensor of one per-layer state name: data[stack position, slot, *spec.shape]; index: the stack
    position of each cache index."""

    spec: StateSpec
    data: torch.Tensor
    index: dict[int, int]

    def views(self) -> dict[int, torch.Tensor]:
        """{cache index: that layer's states of all slots}."""
        return {layer: self.data[i] for layer, i in self.index.items()}


def _dtype(name: str, act: torch.dtype, kv: torch.dtype) -> torch.dtype:
    if name == KV_FORMAT:
        return kv
    if name == ACTIVATION:
        return act
    return getattr(torch, name)


class ModelCache:
    def __init__(
        self,
        cfg: TextConfig,
        num_blocks: int,
        block_size: int,
        num_slots: int,
        dtype: torch.dtype,
        device: torch.device | str,
        par: Parallel = SINGLE,
        kv_dtype: torch.dtype | None = None,
        extra_attention_layers: tuple[int, ...] = (),
        kv_split: int = 1,
        max_context: int = 0,
        kv_group: int = 0,
    ):
        """kv_dtype: the attention KV cache format, torch.int8 (with per-token, per-head FP32 scales) or the activation
        dtype. Default: int8 on CUDA, the activation dtype elsewhere. kv_group > 0 (with torch.int8): one BF16 scale
        per group of kv_group values of each head instead (the int8g32 format).

        One extra block (index num_blocks) and one extra state slot (index num_slots) take the writes of padding
        rows in CUDA-graph steps.

        extra_attention_layers: layer indices past the model's layers with a KV cache of their own (the MTP
        drafter's attention layer), in the same blocks as the model's attention layers. A looped model (cfg.loop)
        also keeps the KV cache and the states of its layers in the extra passes (cfg.loop_attention_visits,
        cfg.loop_linear_visits), after the others.

        kv_split: the ranks of each group that shares a KV head (split.kv_groups, memory.kv_split) keep one share of
        its tokens each: this rank, index kv_part of its group, keeps the keys and values of slots s with
        s % kv_split == kv_part, at row s // kv_split (blocks of block_size // kv_split rows). The pooled indexer
        keys and the positions stay per token on every rank.

        max_context: the longest context of a sequence (the engine's max_model_len; 0: not known). Layers whose
        prompt-step buffers grow with the context make them this size in every prompt step (the Qwen4-Exp prefill
        selection: qwen4_exp.prefill_key_blocks), so that the profile of the engine measures them."""
        device = torch.device(device)
        self.device = device
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.num_slots = num_slots
        self.max_context = max_context
        self.scratch_block = num_blocks
        self.scratch_slot = num_slots
        self.kv_dtype = kv_dtype or (torch.int8 if device.type == "cuda" else dtype)
        if kv_group and self.kv_dtype != torch.int8:
            raise ValueError("KV scale groups need an int8 KV cache")
        self.kv_group = kv_group
        self.kv_split, self.kv_part = kv_split, 0
        if kv_split > 1:
            groups = kv_groups(cfg.num_heads, cfg.num_kv_heads, par.size)
            group = next(g for g in groups if par.rank in g)
            if len(group) != kv_split or block_size % kv_split:
                raise ValueError(f"a KV split of {kv_split} does not fit groups {groups} and blocks of {block_size}")
            self.kv_part = group.index(par.rank)
        family = families.of(cfg)
        self.layout = family.cache_layout(cfg, tp=par.size, rank=par.rank,
                                          extra_attention_layers=tuple(extra_attention_layers), kv_split=kv_split,
                                          device_type=device.type)
        self.kv_groups: dict[str, KVGroup] = {}
        self.state_groups: dict[str, StateGroup] = {}
        self._block: list[tuple[torch.Tensor, int]] = []
        self._slot: list[tuple[torch.Tensor, int]] = []
        int8 = self.kv_dtype == torch.int8
        for spec, owners, readers in self.layout.kv_groups():
            per = num_slots if spec.window else num_blocks
            shape = (len(owners), per + 1, spec.rows(block_size)) + spec.vector_shape()
            data_dtype = _dtype(spec.dtype, dtype, self.kv_dtype)
            k = torch.zeros(shape, dtype=data_dtype, device=device)
            v = torch.zeros(shape, dtype=data_dtype, device=device) if spec.values else None
            k_scale = v_scale = None
            if spec.dtype == KV_FORMAT and int8:
                if kv_group and spec.head_dim % kv_group:
                    raise ValueError(f"cache {spec.name}: heads of {spec.head_dim} values do not split into groups of "
                                     f"{kv_group}")
                sshape, sdtype = ((shape[:-1] + (spec.head_dim // kv_group,), torch.bfloat16) if kv_group
                                  else (shape[:-1], torch.float32))
                k_scale = torch.zeros(sshape, dtype=sdtype, device=device)
                v_scale = torch.zeros(sshape, dtype=sdtype, device=device) if spec.values else None
            index = {layer: i for i, layer in enumerate(owners)}
            index.update({reader: index[owner] for reader, owner in readers.items()})
            group = KVGroup(spec, k, v, k_scale, v_scale, index)
            self.kv_groups[spec.name] = group
            (self._slot if spec.window else self._block).extend((t, 1) for t in group.tensors())
        self.token_data: dict[str, torch.Tensor] = {}
        for spec in self.layout.token:
            t = torch.zeros((num_blocks + 1, spec.rows(block_size)) + spec.vector_shape(),
                            dtype=_dtype(spec.dtype, dtype, self.kv_dtype), device=device)
            self.token_data[spec.name] = t
            self._block.append((t, 0))
        for spec, layers in self.layout.state_groups():
            data = torch.zeros((len(layers), num_slots + 1) + tuple(spec.shape),
                               dtype=_dtype(spec.dtype, dtype, self.kv_dtype), device=device)
            self.state_groups[spec.name] = StateGroup(spec, data, {layer: i for i, layer in enumerate(layers)})
            self._slot.append((data, 1))
        self.slot_data: dict[str, torch.Tensor] = {}
        for spec in self.layout.slot:
            t = torch.zeros((num_slots + 1,) + tuple(spec.shape), dtype=_dtype(spec.dtype, dtype, self.kv_dtype),
                            device=device)
            self.slot_data[spec.name] = t
            self._slot.append((t, 0))
        self.slot_peers: list = []
        self.host_block_data: list[torch.Tensor] = []
        self.host_slot_data: list[torch.Tensor] = []
        self._side: torch.cuda.Stream | None = None
        self._spilling: dict[int, torch.cuda.Event] = {}
        self._stage: torch.Tensor | None = None
        family.bind_cache(self)

    def penalties(self, vocab_span: tuple[int, int]):
        """The sampling-penalty counts of every state slot for the vocabulary shard vocab_span (created at the first
        call; seventy.engine.penalties.SlotPenalties). They are not part of a slot's state: copies, spills and
        fetches of slots leave them, and the engine rebuilds them from the request."""
        if getattr(self, "_penalties", None) is None:
            from .penalties import SlotPenalties

            self._penalties = SlotPenalties(self.num_slots + 1, vocab_span, self.device)
        return self._penalties

    def copy_slot(self, src: int, dst: int) -> None:
        """Copy every state of every layer (and the drafter's) from one slot to another."""
        for t, d in self._slot:
            t.select(d, dst).copy_(t.select(d, src))
        for peer in self.slot_peers:
            peer.copy_slot(src, dst)

    def copy_block(self, src: int, dst: int) -> None:
        """Copy one KV block (all layers: keys, values, scales and the per-token data)."""
        for t, d in self._block:
            t.select(d, dst).copy_(t.select(d, src))

    def block_tensors(self) -> list[tuple[torch.Tensor, int]]:
        """(tensor, dimension of the block index) of every tensor with data per KV block."""
        return list(self._block)

    def slot_tensors(self) -> list[tuple[torch.Tensor, int]]:
        """(tensor, dimension of the slot index) of every tensor with data per state slot, the drafter's included."""
        out = list(self._slot)
        for peer in self.slot_peers:
            out += peer.slot_tensors()
        return out

    @staticmethod
    def _bytes_per(tensors: list[tuple[torch.Tensor, int]]) -> int:
        return sum(t.numel() // t.shape[d] * t.element_size() for t, d in tensors)

    def bytes_per_block(self) -> int:
        """Bytes of one KV block, all layers (one host block)."""
        return self._bytes_per(self.block_tensors())

    def bytes_per_slot(self) -> int:
        """Bytes of one state slot, all layers and the drafter's ring (one host slot)."""
        return self._bytes_per(self.slot_tensors())

    def allocate_host(self, blocks: int, slots: int) -> None:
        """Host blocks and slots for the host tier of the prefix cache, page-locked on CUDA (seventy.pinned)."""
        from .. import pinned

        cuda = self.device.type == "cuda"

        def host(t: torch.Tensor, d: int, n: int) -> torch.Tensor:
            shape = (n,) + tuple(t.select(d, 0).shape)
            return pinned.empty(shape, t.dtype) if cuda and n else torch.empty(shape, dtype=t.dtype)

        self.host_block_data = [host(t, d, blocks) for t, d in self.block_tensors()]
        self.host_slot_data = [host(t, d, slots) for t, d in self.slot_tensors()]

    def _runs(self, gpu: list[int], host: list[int]):
        """(start in the lists, end) of runs of consecutive host indices."""
        start = 0
        for i in range(1, len(host) + 1):
            if i == len(host) or host[i] != host[i - 1] + 1:
                yield start, i
                start = i

    def _chunks(self, n: int):
        per = max(1, HOST_COPY_BYTES // max(1, self.bytes_per_block()))
        for a in range(0, n, per):
            yield a, min(n, a + per)

    def spill_blocks(self, gpu: list[int], host: list[int]) -> None:
        """Copy GPU blocks to host blocks (asynchronous on the current stream)."""
        dev = self.device
        for a, b in self._chunks(len(gpu)):
            idx = torch.tensor(gpu[a:b], dtype=torch.long, device=dev)
            for (t, d), h in zip(self.block_tensors(), self.host_block_data):
                staged = t.index_select(d, idx).movedim(d, 0).contiguous()
                for i, j in self._runs(gpu[a:b], host[a:b]):
                    h[host[a + i] : host[a + i] + j - i].copy_(staged[i:j], non_blocking=True)

    def fetch_blocks(self, host: list[int], gpu: list[int]) -> None:
        """Copy host blocks to GPU blocks (asynchronous on the current stream)."""
        dev = self.device
        for a, b in self._chunks(len(gpu)):
            idx = torch.tensor(gpu[a:b], dtype=torch.long, device=dev)
            for (t, d), h in zip(self.block_tensors(), self.host_block_data):
                staged = torch.empty((b - a,) + tuple(t.select(d, 0).shape), dtype=t.dtype, device=dev)
                for i, j in self._runs(gpu[a:b], host[a:b]):
                    staged[i:j].copy_(h[host[a + i] : host[a + i] + j - i], non_blocking=True)
                t.index_copy_(d, idx, staged.movedim(0, d))

    def spill_slot(self, slot: int, host: int) -> None:
        for (t, d), h in zip(self.slot_tensors(), self.host_slot_data):
            h[host].copy_(t.select(d, slot).contiguous(), non_blocking=True)

    def fetch_slot(self, host: int, slot: int) -> None:
        for (t, d), h in zip(self.slot_tensors(), self.host_slot_data):
            t.select(d, slot).copy_(h[host].to(t.device, non_blocking=True))

    def apply(self, copies: list[tuple]) -> None:
        """Make the copies of a plan, in order: ("slot" | "block", src, dst) on the GPU; ("spill", GPU blocks, host
        blocks), ("fetch", host blocks, GPU blocks), ("spill_slot", slot, host slot) and ("fetch_slot", host slot,
        slot) between the GPU and the host tier. ("spill_end", pass, None) runs the spills before it on a side stream
        (after the work queued so far) and keeps an event for the pass; ("spill_wait", pass, None) makes the current
        stream wait for that event (the GPU waits, not the host). A fetch waits for every spill still kept, because a
        spill can write the host blocks it reads."""
        spills: list[tuple] = []
        for kind, src, dst in copies:
            if kind in ("spill", "spill_slot"):
                spills.append((kind, src, dst))
                continue
            if spills and kind != "spill_end":
                self._copy(spills)
                spills = []
            if kind == "spill_end":
                self._spill(spills, src)
                spills = []
            elif kind == "spill_wait":
                event = self._spilling.pop(src, None)
                if event is not None:
                    torch.cuda.current_stream(self.device).wait_event(event)
            else:
                if kind in ("fetch", "fetch_slot"):
                    for event in self._spilling.values():
                        torch.cuda.current_stream(self.device).wait_event(event)
                self._copy([(kind, src, dst)])
        self._copy(spills)

    def _spill(self, spills: list[tuple], key: int) -> None:
        """The spill copies of a pass on the side stream (on the current stream without CUDA), with an event. The
        index tensors are made on the current stream first (a copy from pageable memory on the side stream would
        wait in the host for the copies queued there); the gathers go through one staging buffer of
        SPILL_STAGE_BYTES, so the side stream's pool holds no more than that."""
        if self.device.type != "cuda":
            self._copy(spills)
            return
        main = torch.cuda.current_stream(self.device)
        if self._side is None:
            self._side = torch.cuda.Stream(self.device)
        jobs = []
        for kind, src, dst in spills:
            idx = torch.tensor(src, dtype=torch.long, device=self.device) if kind == "spill" else None
            if idx is not None:
                idx.record_stream(self._side)
            jobs.append((kind, src, dst, idx))
        self._side.wait_stream(main)
        with torch.cuda.stream(self._side):
            if self._stage is None:
                self._stage = torch.empty(SPILL_STAGE_BYTES, dtype=torch.uint8, device=self.device)
            for kind, src, dst, idx in jobs:
                if kind == "spill":
                    self._spill_staged(idx, src, dst)
                else:
                    self.spill_slot(src, dst)
        event = torch.cuda.Event()
        event.record(self._side)
        self._spilling[key] = event

    def _spill_staged(self, idx: torch.Tensor, gpu: list[int], host: list[int]) -> None:
        """spill_blocks through the staging buffer: each part of one tensor is gathered into the first half and, when
        the block index is not the first dimension, put in block order in the second half (at most half of
        SPILL_STAGE_BYTES each); a block larger than that is gathered into a new tensor."""
        half = SPILL_STAGE_BYTES // 2
        for (t, d), h in zip(self.block_tensors(), self.host_block_data):
            shape = tuple(t.select(d, 0).shape)
            size = t.select(d, 0).numel() * t.element_size()
            per = max(1, half // max(1, size))
            for a in range(0, len(gpu), per):
                b = min(len(gpu), a + per)
                n = (b - a) * size
                if n > half:
                    staged = t.index_select(d, idx[a:b]).movedim(d, 0).contiguous()
                elif d == 0:
                    staged = self._stage[:n].view(t.dtype).view((b - a,) + shape)
                    torch.index_select(t, 0, idx[a:b], out=staged)
                else:
                    gathered = list(t.shape)
                    gathered[d] = b - a
                    raw = self._stage[:n].view(t.dtype).view(gathered)
                    torch.index_select(t, d, idx[a:b], out=raw)
                    staged = self._stage[half : half + n].view(t.dtype).view((b - a,) + shape)
                    staged.copy_(raw.movedim(d, 0))
                for i, j in self._runs(gpu[a:b], host[a:b]):
                    h[host[a + i] : host[a + i] + j - i].copy_(staged[i:j], non_blocking=True)

    def spill_blocks(self, gpu: list[int], host: list[int]) -> None:
        """Copy GPU blocks to host blocks (asynchronous on the current stream)."""
        dev = self.device
        for a, b in self._chunks(len(gpu)):
            idx = torch.tensor(gpu[a:b], dtype=torch.long, device=dev)
            for (t, d), h in zip(self.block_tensors(), self.host_block_data):
                staged = t.index_select(d, idx).movedim(d, 0).contiguous()
                for i, j in self._runs(gpu[a:b], host[a:b]):
                    h[host[a + i] : host[a + i] + j - i].copy_(staged[i:j], non_blocking=True)

    def fetch_blocks(self, host: list[int], gpu: list[int]) -> None:
        """Copy host blocks to GPU blocks (asynchronous on the current stream)."""
        dev = self.device
        for a, b in self._chunks(len(gpu)):
            idx = torch.tensor(gpu[a:b], dtype=torch.long, device=dev)
            for (t, d), h in zip(self.block_tensors(), self.host_block_data):
                staged = torch.empty((b - a,) + tuple(t.select(d, 0).shape), dtype=t.dtype, device=dev)
                for i, j in self._runs(gpu[a:b], host[a:b]):
                    staged[i:j].copy_(h[host[a + i] : host[a + i] + j - i], non_blocking=True)
                t.index_copy_(d, idx, staged.movedim(0, d))

    def spill_slot(self, slot: int, host: int) -> None:
        for (t, d), h in zip(self.slot_tensors(), self.host_slot_data):
            h[host].copy_(t.select(d, slot).contiguous(), non_blocking=True)

    def fetch_slot(self, host: int, slot: int) -> None:
        for (t, d), h in zip(self.slot_tensors(), self.host_slot_data):
            t.select(d, slot).copy_(h[host].to(t.device, non_blocking=True))

    def apply(self, copies: list[tuple]) -> None:
        """Make the copies of a plan, in order: ("slot" | "block", src, dst) on the GPU; ("spill", GPU blocks, host
        blocks), ("fetch", host blocks, GPU blocks), ("spill_slot", slot, host slot) and ("fetch_slot", host slot,
        slot) between the GPU and the host tier. ("spill_end", pass, None) runs the spills before it on a side stream
        (after the work queued so far) and keeps an event for the pass; ("spill_wait", pass, None) makes the current
        stream wait for that event (the GPU waits, not the host). A fetch waits for every spill still kept, because a
        spill can write the host blocks it reads."""
        spills: list[tuple] = []
        for kind, src, dst in copies:
            if kind in ("spill", "spill_slot"):
                spills.append((kind, src, dst))
                continue
            if spills and kind != "spill_end":
                self._copy(spills)
                spills = []
            if kind == "spill_end":
                self._spill(spills, src)
                spills = []
            elif kind == "spill_wait":
                event = self._spilling.pop(src, None)
                if event is not None:
                    torch.cuda.current_stream(self.device).wait_event(event)
            else:
                if kind in ("fetch", "fetch_slot"):
                    for event in self._spilling.values():
                        torch.cuda.current_stream(self.device).wait_event(event)
                self._copy([(kind, src, dst)])
        self._copy(spills)

    def _spill(self, spills: list[tuple], key: int) -> None:
        """The spill copies of a pass on the side stream (on the current stream without CUDA), with an event. The
        index tensors are made on the current stream first (a copy from pageable memory on the side stream would
        wait in the host for the copies queued there); the gathers go through one staging buffer of
        SPILL_STAGE_BYTES, so the side stream's pool holds no more than that."""
        if self.device.type != "cuda":
            self._copy(spills)
            return
        main = torch.cuda.current_stream(self.device)
        if self._side is None:
            self._side = torch.cuda.Stream(self.device)
        jobs = []
        for kind, src, dst in spills:
            idx = torch.tensor(src, dtype=torch.long, device=self.device) if kind == "spill" else None
            if idx is not None:
                idx.record_stream(self._side)
            jobs.append((kind, src, dst, idx))
        self._side.wait_stream(main)
        with torch.cuda.stream(self._side):
            if self._stage is None:
                self._stage = torch.empty(SPILL_STAGE_BYTES, dtype=torch.uint8, device=self.device)
            for kind, src, dst, idx in jobs:
                if kind == "spill":
                    self._spill_staged(idx, src, dst)
                else:
                    self.spill_slot(src, dst)
        event = torch.cuda.Event()
        event.record(self._side)
        self._spilling[key] = event

    def _spill_staged(self, idx: torch.Tensor, gpu: list[int], host: list[int]) -> None:
        """spill_blocks through the staging buffer, in parts of at most SPILL_STAGE_BYTES of one tensor."""
        for (t, d), h in zip(self.block_tensors(), self.host_block_data):
            shape = tuple(t.select(d, 0).shape)
            per = max(1, SPILL_STAGE_BYTES // max(1, t.select(d, 0).numel() * t.element_size()))
            for a in range(0, len(gpu), per):
                b = min(len(gpu), a + per)
                part = (b - a,) + shape
                n = (b - a) * t.select(d, 0).numel() * t.element_size()
                if d == 0 and n <= SPILL_STAGE_BYTES:
                    staged = self._stage[:n].view(t.dtype).view(part)
                    torch.index_select(t, 0, idx[a:b], out=staged)
                else:
                    staged = t.index_select(d, idx[a:b]).movedim(d, 0).contiguous()
                for i, j in self._runs(gpu[a:b], host[a:b]):
                    h[host[a + i] : host[a + i] + j - i].copy_(staged[i:j], non_blocking=True)

    def _copy(self, copies: list[tuple]) -> None:
        for kind, src, dst in copies:
            if kind == "slot":
                self.copy_slot(src, dst)
            elif kind == "block":
                self.copy_block(src, dst)
            elif kind == "spill":
                self.spill_blocks(src, dst)
            elif kind == "fetch":
                self.fetch_blocks(src, dst)
            elif kind == "spill_slot":
                self.spill_slot(src, dst)
            elif kind == "fetch_slot":
                self.fetch_slot(src, dst)
            else:
                raise ValueError(f"unknown cache copy {kind!r}")

    def nbytes(self) -> int:
        """Bytes of the cache's own tensors (the drafter's not counted)."""
        return sum(t.numel() * t.element_size() for t, _ in self._block + self._slot)
