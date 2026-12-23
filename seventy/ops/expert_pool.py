"""The GPU expert pool of --expert-compute cpu (csrc/expert_pool.cu): per MoE layer an LRU pool of GPU slots that hold
copies of experts from the CPU expert store (cpu_experts.CpuExpertLayer). In a decode step the GPU computes the picks
of the experts in a valid slot, the CPU those of the others (the misses) at once, and a host thread (the filler)
copies some of the misses into slots in the background (the least recently used slots), for later steps.

The pool kernels compute an expert with the numerics of the CPU kernels, bit for bit, and both sides give the
weighted output of each pick, which the GPU path's own sum (latent_moe.moe_latent_norm) adds up in pick order. So at
one setting of SEVENTY_CPU_EXPERT_POOL the output of a step does not depend on which experts the pool holds or when a
fill completes: a run gives the same bits whatever the pool's history. Another setting can give other bits: with a
number of slots below the GPU share the rest of the share stays resident and computes with the GPU's own kernels, and
"off" (no pool) adds the GPU's sum and the CPU's sum of a token's picks (LatentMoE._cpu_sums: another FP32 order).

Prefill steps read every expert with the GPU kernels, from its slot when it has a valid one, else from the CPU store
over PCIe (the same bits either way).
"""

from __future__ import annotations

import ctypes
import os

import numpy as np
import torch

from .. import memory
from . import cpu_experts

FILLS = int(os.environ.get("SEVENTY_CPU_EXPERT_FILLS", "2"))
"""Misses per MoE layer and decode step that the filler copies into slots (SEVENTY_CPU_EXPERT_FILLS)."""
EVERY = int(os.environ.get("SEVENTY_CPU_EXPERT_FILL_EVERY", "1"))
"""The pool requests fills in every EVERY-th decode step of a layer (SEVENTY_CPU_EXPERT_FILL_EVERY)."""
INFLIGHT = int(os.environ.get("SEVENTY_CPU_EXPERT_INFLIGHT", "4"))
"""Fills that the filler keeps in flight on its copy stream (SEVENTY_CPU_EXPERT_INFLIGHT)."""
STATS = os.environ.get("SEVENTY_EXPERT_POOL_STATS", "0") == "1"
"""SEVENTY_EXPERT_POOL_STATS=1: count host picks, pool hits, fills and skipped fills per layer (stats(); the filler
prints their sums every 10 s). The counts go to host memory from each decode step (a few microseconds per layer)."""
RING = 4096
"""Fill requests the ring holds."""


POOL_TYPES = ("Q8_0", "MXFP4", "IQ4_NL", "IQ4_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M",
              "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q4_KT", "Q5_KT")
"""The expert forms that the pool kernels read (seventy_expert_pool_rows): GGUF rows of these types and the GPU's
32-row tiles of Q4_K and Q5_K. A layer of other forms (the GPU's planes, Q6_K tiles) has no pool: the CPU computes
every pick of its host experts."""


def has_types(*kinds: str) -> bool:
    """Whether the pool kernels read experts of these forms (POOL_TYPES)."""
    return bool(kinds) and all(k in POOL_TYPES for k in kinds)


_NOTED: set[tuple[str, ...]] = set()


def note_no_pool(kinds: tuple[str, ...]) -> None:
    """Say once per set of forms that layers of these expert forms have no GPU expert pool (has_types)."""
    if kinds not in _NOTED:
        _NOTED.add(kinds)
        print(f"seventy: --expert-compute cpu: the {'/'.join(kinds)} experts have no GPU expert pool (the CPU computes "
              "every pick of their host experts)", flush=True)


def enabled() -> bool:
    """Whether --expert-compute cpu uses the pool (memory.CPU_EXPERT_POOL is not "off")."""
    return memory.CPU_EXPERT_POOL != "off"


def slots_for(gpu_share: int) -> int:
    """Pool slots of a layer whose GPU share is gpu_share experts (memory.cpu_expert_pool)."""
    return memory.cpu_expert_pool(gpu_share)


class _PoolDev(ctypes.Structure):
    _fields_ = [("slot_of", ctypes.c_void_p), ("owner", ctypes.c_void_p), ("stamp", ctypes.c_void_p),
                ("valid", ctypes.c_void_p), ("clock", ctypes.c_void_p), ("ptr_up", ctypes.c_void_p),
                ("ptr_down", ctypes.c_void_p), ("up_base", ctypes.c_int64), ("down_base", ctypes.c_int64),
                ("up_bytes", ctypes.c_int64), ("down_bytes", ctypes.c_int64), ("ring", ctypes.c_void_p),
                ("head", ctypes.c_void_p), ("pub", ctypes.c_void_p), ("tail", ctypes.c_void_p),
                ("stats", ctypes.c_void_p), ("slots", ctypes.c_int32), ("ring_size", ctypes.c_int32),
                ("layer", ctypes.c_int32), ("pad", ctypes.c_int32)]


class _Shared:
    """The request ring and the filler, shared by the layers of a process (one GPU)."""

    def __init__(self, device: torch.device):
        from .. import pinned

        self.device = device
        self.ring = pinned.empty((RING * 4,), torch.int32)
        self.ring.zero_()
        self.pub = pinned.empty((1,), torch.int64)
        self.tail = pinned.empty((1,), torch.int64)
        self.pub.zero_()
        self.tail.zero_()
        self.head = torch.zeros(1, dtype=torch.int64, device=device)
        self.layers: list[ExpertPool] = []
        self.started = False

    def start(self) -> None:
        """Start the filler thread (once)."""
        if self.started:
            return
        from ._lib import lib

        err = lib().seventy_expert_pool_start(self.device.index or 0, self.ring.data_ptr(), RING,
                                              self.pub.data_ptr(), self.tail.data_ptr(), INFLIGHT)
        if err:
            raise RuntimeError(f"the expert pool filler did not start ({err})")
        self.started = True


_shared: dict[int, _Shared] = {}


def _hidden_table(clamp: float, mode: int, device: torch.device) -> torch.Tensor:
    """The CPU kernels' hidden values for every FP16 value (seventy_cpu_experts_hidden_table) as int16 bits on the GPU,
    one table per (clamp, mode) and device."""
    key = (float(clamp), mode, str(device))
    table = _TABLES.get(key)
    if table is None:
        lib = cpu_experts._library()
        lib.seventy_cpu_experts_hidden_table.argtypes = [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        lib.seventy_cpu_experts_hidden_table.restype = None
        host = np.empty(65536, dtype=np.uint16)
        lib.seventy_cpu_experts_hidden_table(float(clamp), mode, host.ctypes.data)
        table = torch.from_numpy(host.view(np.int16)).to(device)
        _TABLES[key] = table
    return table


_TABLES: dict = {}


class ExpertPool:
    """The pool of one MoE layer: `slots` GPU slots for the experts of cpu (a CpuExpertLayer of up_kind / down_kind
    rows), whose host experts are hosted (local ids); host_mask marks them among the layer's experts. warm: experts
    to put in the slots first (in order). e0: the global id of the rank's first expert (several GPUs)."""

    def __init__(self, cpu: cpu_experts.CpuExpertLayer, hosted: list[int], slots: int, kinds: tuple[str, str],
                 row_bytes: tuple[int, int], clamp: float, device: torch.device, warm: list[int], e0: int = 0):
        from ._lib import lib

        self.cpu, self.device, self.e0 = cpu, torch.device(device), e0
        self.kinds, self.row_bytes = kinds, row_bytes
        self.experts, self.latent, self.hidden = cpu.experts, cpu.latent, cpu.hidden
        self.slots = slots
        dev = self.device
        shared = _shared.get(dev.index or 0)
        if shared is None:
            shared = _shared[dev.index or 0] = _Shared(dev)
        self.shared = shared
        self.layer = len(shared.layers)
        shared.layers.append(self)
        self.up_bytes = self.hidden * row_bytes[0]
        self.down_bytes = self.latent * row_bytes[1]
        self.up_bank = torch.empty(max(slots, 1), self.up_bytes, dtype=torch.uint8, device=dev)
        self.down_bank = torch.empty(max(slots, 1), self.down_bytes, dtype=torch.uint8, device=dev)
        mask = torch.zeros(self.experts, dtype=torch.int8)
        mask[hosted] = 1
        self.host_mask = mask.to(dev)
        self.hosted = list(hosted)
        up_host, down_host = cpu.expert_pointers(0), cpu.expert_pointers(1)
        self.host_up = torch.tensor([up_host.get(e, 0) for e in range(self.experts)], dtype=torch.int64)
        self.host_down = torch.tensor([down_host.get(e, 0) for e in range(self.experts)], dtype=torch.int64)
        slot_of = [-1] * self.experts
        owner = [-1] * max(slots, 1)
        valid = [0] * max(slots, 1)
        for s, e in enumerate([e for e in warm if mask[e]][:slots]):
            owner[s], slot_of[e], valid[s] = e, s, 1
            self.up_bank[s].copy_(_host_view(up_host[e], self.up_bytes))
            self.down_bank[s].copy_(_host_view(down_host[e], self.down_bytes))
        self.slot_of = torch.tensor(slot_of, dtype=torch.int32, device=dev)
        self.owner = torch.tensor(owner, dtype=torch.int32, device=dev)
        self.stamp = torch.zeros(max(slots, 1), dtype=torch.int32, device=dev)
        self.valid = torch.tensor(valid, dtype=torch.int32, device=dev)
        self.clock = torch.zeros(1, dtype=torch.int32, device=dev)
        base_up, base_down = self.up_bank.data_ptr(), self.down_bank.data_ptr()
        self.ptr_up = torch.tensor([base_up + slot_of[e] * self.up_bytes if slot_of[e] >= 0 else 0
                                    for e in range(self.experts)], dtype=torch.int64, device=dev)
        self.ptr_down = torch.tensor([base_down + slot_of[e] * self.down_bytes if slot_of[e] >= 0 else 0
                                      for e in range(self.experts)], dtype=torch.int64, device=dev)
        self.stats_host = None
        if STATS:
            from .. import pinned

            self.stats_host = pinned.empty((4,), torch.int64)
            self.stats_host.zero_()
        self.table = _hidden_table(clamp, cpu_experts.MODE_GGUF, dev)
        d = _PoolDev()
        if ctypes.sizeof(d) != lib().seventy_expert_pool_bytes():
            raise RuntimeError("the expert pool struct does not match the kernel library")
        d.slot_of, d.owner, d.stamp, d.valid, d.clock = (t.data_ptr() for t in (self.slot_of, self.owner, self.stamp,
                                                                                  self.valid, self.clock))
        d.ptr_up, d.ptr_down = self.ptr_up.data_ptr(), self.ptr_down.data_ptr()
        d.up_base, d.down_base, d.up_bytes, d.down_bytes = base_up, base_down, self.up_bytes, self.down_bytes
        d.ring, d.head, d.pub, d.tail = (shared.ring.data_ptr(), shared.head.data_ptr(), shared.pub.data_ptr(),
                                         shared.tail.data_ptr())
        d.stats = self.stats_host.data_ptr() if self.stats_host is not None else None
        d.slots, d.ring_size, d.layer = slots, RING, self.layer
        self._dev = d
        err = lib().seventy_expert_pool_add_layer(self.layer, base_up, self.up_bytes, base_down, self.down_bytes,
                                                  self.valid.data_ptr(), self.host_up.data_ptr(),
                                                  self.host_down.data_ptr(), self.experts, d.stats)
        if err:
            raise RuntimeError(f"expert pool layer {self.layer}: the filler did not take it ({err})")
        shared.start()

    def classify(self, ids: torch.Tensor, cpu_ids: torch.Tensor,
                 max_fills: int | None = None) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """Sort the picks ids (int32 [pairs], global expert ids; this rank's are e0 .. e0 + experts - 1) into
        (gids, pool_ids) on the GPU and cpu_ids (int32 [pairs], may be host memory): the GPU's resident experts and
        the host experts in a valid slot (global ids), the host experts without one (local ids, those of the CPU
        store; -1 elsewhere); the third result is the plan of the pool picks for rows (the form of kernels.moe_plan).
        Requests up to max_fills (FILLS) fills."""
        from ._lib import lib
        from .kernels import _stream, check

        pairs = ids.numel()
        dev = ids.device
        gids = torch.empty(pairs, dtype=torch.int32, device=dev)
        pool_ids = torch.empty(pairs, dtype=torch.int32, device=dev)
        order = torch.empty(max(pairs, 1), dtype=torch.int32, device=dev)
        slots = torch.empty(3, max(pairs, 1), dtype=torch.int32, device=dev)
        num = torch.empty(1, dtype=torch.int32, device=dev)
        check("expert_pool_classify", lib().seventy_expert_pool_classify(
            ids.data_ptr(), pairs, self.e0, self.e0 + self.experts, self.host_mask.data_ptr(),
            ctypes.addressof(self._dev),
            gids.data_ptr(), pool_ids.data_ptr(), cpu_ids.data_ptr(), FILLS if max_fills is None else max_fills,
            EVERY if max_fills is None else 1, order.data_ptr(), slots[0].data_ptr(), slots[1].data_ptr(),
            slots[2].data_ptr(), num.data_ptr(), _stream(ids)))
        return gids, pool_ids, (order, slots[0], slots[1], slots[2], num, max(pairs, 1))

    def rows(self, up: bool, x: torch.Tensor, plan: tuple, out: torch.Tensor, row_div: int,
             pair_weight: torch.Tensor | None = None, tokens: int | None = None) -> torch.Tensor:
        """The pool picks of plan (classify's) with the CPU kernels' numerics: up, the FP16 hidden
        values [pairs, hidden] of the latent rows x[pair / row_div]; else the FP32 outputs [pairs, latent] of the
        hidden rows x[pair], times pair_weight (FP32 [pairs]) when given. tokens: the step's tokens (the most picks of
        one expert; default 8)."""
        from ._lib import lib
        from .kernels import GGUF_TYPE_IDS, _stream, check

        order, slot_expert, slot_start, slot_count, num, max_slots = plan
        kind = self.kinds[0 if up else 1]
        k, n = (self.latent, self.hidden) if up else (self.hidden, self.latent)
        check("expert_pool_rows", lib().seventy_expert_pool_rows(
            int(up), out.data_ptr(), x.data_ptr(), row_div, k, n, self.row_bytes[0 if up else 1], GGUF_TYPE_IDS[kind],
            (self.ptr_up if up else self.ptr_down).data_ptr(), order.data_ptr(), slot_expert.data_ptr(),
            slot_start.data_ptr(), slot_count.data_ptr(), num.data_ptr(), max_slots, self.table.data_ptr(),
            pair_weight.data_ptr() if pair_weight is not None else None, min(8, tokens or 8), _stream(x)))
        return out

    def merge(self, y: torch.Tensor, cpu_out: torch.Tensor, cpu_ids: torch.Tensor) -> torch.Tensor:
        """Copy the CPU's rows (cpu_out, pinned FP32 [pairs, latent]) of the picks it computed (cpu_ids >= 0, pinned)
        into y FP32 [pairs, latent] on the GPU (seventy_expert_pool_merge)."""
        from ._lib import lib
        from .kernels import _stream, check

        check("expert_pool_merge", lib().seventy_expert_pool_merge(y.data_ptr(), cpu_out.data_ptr(), cpu_ids.data_ptr(),
                                                                   y.shape[0], y.shape[1], _stream(y)))
        return y

    def prefill_pointers(self, static_up: torch.Tensor, static_down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pointer tables (int64 [experts] on the GPU) for the GPU kernels of a prefill step: an expert's valid slot,
        else its entry of static_up / static_down (the resident bank or the CPU store)."""
        slot = self.slot_of.clamp(min=0).long()
        held = (self.slot_of >= 0) & (self.valid[slot] == 1)
        up = torch.where(held, self.up_bank.data_ptr() + slot * self.up_bytes, static_up)
        down = torch.where(held, self.down_bank.data_ptr() + slot * self.down_bytes, static_down)
        return up, down

    def stats(self) -> tuple[int, ...] | None:
        """(host picks, pool hits, fills, skipped fills) of this layer so far (STATS), or None."""
        return tuple(self.stats_host.tolist()) if self.stats_host is not None else None


def _host_view(address: int, size: int) -> torch.Tensor:
    """A uint8 CPU tensor over size bytes of host memory at address (the CPU store)."""
    buf = (ctypes.c_uint8 * size).from_address(address)
    return torch.frombuffer(buf, dtype=torch.uint8)


def all_stats(device: torch.device | int = 0) -> tuple[int, int, int, int] | None:
    """The sums of stats() over the layers of a device, or None without STATS."""
    shared = _shared.get(torch.device(device).index or 0 if not isinstance(device, int) else device)
    if shared is None or not STATS:
        return None
    tot = [0, 0, 0, 0]
    for layer in shared.layers:
        for i, v in enumerate(layer.stats()):
            tot[i] += v
    return tuple(tot)
