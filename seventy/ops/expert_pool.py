"""The GPU expert pool of --expert-compute cpu (csrc/expert_pool.cu): per MoE layer a pool of GPU slots that hold
copies of experts from the CPU expert store (cpu_experts.CpuExpertLayer). In a decode step the GPU computes the picks
of the experts in a valid slot, the CPU those of the others (the misses) at once, and a host thread (the filler)
copies some of the misses into slots in the background, for later steps: a miss takes the slot of the least used
expert when the miss has more uses (use counts of the recent steps, csrc/expert_pool.cu).

The pool kernels compute an expert with the numerics of the CPU kernels, bit for bit, and both sides give the
weighted output of each pick, which the GPU path's own sum (latent_moe.moe_latent_norm, kernels.moe_finish) adds up in
pick order. The gated forms (SwiGLU, SiTU-GLU: moe.MoE, moe.Inkling2MoE) take the CPU's activation through the exp and
tanh of csrc/cpu/act_math.h, which the host and the GPU compile alike (gated). So at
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
from ..lora_host import PoolTerms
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
DRAIN_LIMIT = 60.0
"""Seconds that a wait for the filler of the pools with one host copy (_Shared.drain every) allows before it raises
RuntimeError. A prompt step must not read their store and slots while the filler holds a request: an expert that leaves
its slot has no store slot until the filler queues its copy, so only the slot holds its rows. The filler always takes
a request (classify asks for an evicting fill only with a free spare store slot): only a filler that stopped reaches
the limit."""
RING = 16
"""Fill requests the ring holds: the most fills that wait for the filler (a decode step that finds the ring full
skips its fills). A filling slot holds neither its old nor its new expert, and a prompt step waits for the
waiting fills (moe.PrefillStage._snapshot), so a deep ring keeps slots out of use and delays prompts.
"""


POOL_TYPES = ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_0", "MXFP4", "IQ4_NL", "IQ4_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S",
              "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0P", "Q6_KP", "IQ4_NLP",
              "Q2_0P", "Q4_KT", "Q5_KT", "Q6_KT", "NVFP4G", "NVFP4G32")
"""The expert forms that the pool kernels read (seventy_expert_pool_rows): every form of the CPU store (GGUF rows,
the GPU's planar rows and 32-row tiles, NVFP4 GEMM tiles). A layer of other forms has no pool: the CPU computes every
pick of its host experts."""
UP_REGIONS, DOWN_REGIONS = (0, 2, 3), (1, 4)
"""The regions of the CPU store (cpu_experts.CpuExpertLayer.region) that a slot holds in its up part (W1: gate or up
rows, the up rows of two-tensor gated forms, NVFP4 scales) and in its down part (down rows, NVFP4 scales)."""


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
                ("stats", ctypes.c_void_p), ("uses", ctypes.c_void_p), ("slots", ctypes.c_int32),
                ("ring_size", ctypes.c_int32), ("layer", ctypes.c_int32), ("swap", ctypes.c_int32),
                ("taken", ctypes.c_void_p), ("freed", ctypes.c_void_p), ("clock_host", ctypes.c_void_p),
                ("spares", ctypes.c_int64), ("incoming", ctypes.c_void_p)]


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

    def drain(self, timeout: float = 2.0, every: bool = False) -> bool:
        """After a wait for the GPU: wait until the filler has taken every fill request that the decode steps
        published (tail reaches pub; it has issued their copies then), at most timeout seconds; every (pools with one
        host copy): until it has taken them, at most DRAIN_LIMIT seconds, then RuntimeError. Whether any was left (the
        caller then waits for the GPU again, for the copies)."""
        import time

        pub = int(self.pub[0])
        if int(self.tail[0]) >= pub:
            return False
        limit = DRAIN_LIMIT if every else timeout
        end = time.monotonic() + limit
        while int(self.tail[0]) < pub and time.monotonic() < end:
            time.sleep(50e-6)
        if every and int(self.tail[0]) < pub:
            raise RuntimeError(f"the filler of the GPU expert cache took no fill request in {limit:.0f} s")
        return True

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


def held(layers: np.ndarray, out: np.ndarray) -> None:
    """The valid slot of each expert (-1: none) of the pool layers `layers` (int32, ExpertPool.layer) into out (int32,
    their experts one layer after the other), as the filler keeps it: the slots after every fill request that it has
    taken, valid once those fills are done (wait_fills). It reads no GPU memory."""
    from ._lib import lib
    from .kernels import check

    check("expert_pool_held", lib().seventy_expert_pool_held(layers.ctypes.data, layers.size, out.ctypes.data))


def wait_fills() -> None:
    """Wait until the fills that the filler of this process has issued are done (their copies and the valid flags,
    on the filler's own stream; nothing to wait for before it starts): no other stream of the GPU is waited for."""
    from ._lib import lib
    from .kernels import check

    check("expert_pool_sync", lib().seventy_expert_pool_sync())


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


class Gated:
    """The form of a pool layer whose hidden values the pool computes from FP32 sums (moe.MoE, moe.Inkling2MoE, and
    the NVFP4 latent MoE: act ACT_RELU2 with clamp): act (cpu_experts.ACT_SWIGLU, ACT_SITU or ACT_RELU2), mode
    (cpu_experts.MODE_GGUF rounds the scaled gate and up sums to FP16 first), fused (0: gate rows in region 0, up rows
    in region 2; cpu_experts.FUSED_ROWS: region 0 holds the gate rows, then the up rows; cpu_experts.INTERLEAVED: gate
    and up rows alternating), caps (SiTU-GLU), kinds {region: stored form} of regions 0, 2 (two tensors) and 1,
    and the NVFP4 row factors alpha {region: FP32 [experts, rows]} of regions 0 and 1 (the CPU's set_alpha)."""

    def __init__(self, act: int, mode: int, fused: int, caps: tuple[float, float], kinds: dict[int, str],
                 alpha: dict[int, torch.Tensor] | None = None, clamp: float = 0.0):
        self.act, self.mode, self.fused, self.caps, self.kinds = act, mode, fused, caps, kinds
        self.alpha = alpha or {}
        self.clamp = float(np.float32(clamp))
        self.inv_clamp = float(np.float32(1.0) / np.float32(clamp)) if clamp > 0 else 0.0


class ExpertPool:
    """The pool of one MoE layer: `slots` GPU slots for the experts of cpu (a CpuExpertLayer of up_kind / down_kind
    rows), whose host experts are hosted (local ids); host_mask marks them among the layer's experts. warm: experts
    to put in the slots first (in order). e0: the global id of the rank's first expert (several GPUs). gated: the
    gated form (Gated) of a layer of moe.MoE or moe.Inkling2MoE, else the latent MoE's clamped squared ReLU (kinds,
    row_bytes, clamp). A slot holds the expert's rows of every region of the CPU store (UP_REGIONS in the up bank,
    DOWN_REGIONS in the down bank, each part at a 16-byte boundary).

    single: keep one host copy of each expert. The CPU store then holds the hosted experts that are not in warm's
    slots, and its other store slots are spares: an expert that leaves a GPU slot goes to a spare store slot (copied
    from the slot), and the store slot of an expert that takes a GPU slot becomes a spare (csrc/expert_pool.cu,
    SwapState). warm_rows(region, expert): the rows of a warm expert's region in the store's form (uint8), which the
    store does not hold."""

    def __init__(self, cpu: cpu_experts.CpuExpertLayer, hosted: list[int], slots: int, kinds: tuple[str, str],
                 row_bytes: tuple[int, int], clamp: float, device: torch.device, warm: list[int], e0: int = 0,
                 gated: Gated | None = None, single: bool = False, warm_rows=None):
        from ._lib import lib

        self.cpu, self.device, self.e0, self.gated = cpu, torch.device(device), e0, gated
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
        per = {r: cpu.region(r)[1] // max(cpu.slots, 1) for r in range(cpu_experts.REGIONS)}
        self.parts: list[tuple[int, int, int, int]] = []
        """(region, bank 0 up / 1 down, offset in the slot, bytes) of each part of a slot."""
        self.offset: dict[int, int] = {}
        sizes = [0, 0]
        for bank, regions in enumerate((UP_REGIONS, DOWN_REGIONS)):
            for r in regions:
                if per[r]:
                    self.offset[r] = sizes[bank]
                    self.parts.append((r, bank, sizes[bank], per[r]))
                    sizes[bank] = -(-(sizes[bank] + per[r]) // 16) * 16
        self.per_region = per
        self.up_bytes, self.down_bytes = sizes
        self.up_bank = torch.empty(max(slots, 1), self.up_bytes, dtype=torch.uint8, device=dev)
        self.down_bank = torch.empty(max(slots, 1), self.down_bytes, dtype=torch.uint8, device=dev)
        mask = torch.zeros(self.experts, dtype=torch.int8)
        mask[hosted] = 1
        self.host_mask = mask.to(dev)
        self.hosted = list(hosted)
        hosts = {r: cpu.expert_pointers(r) for r, _, _, _ in self.parts}
        self.host_parts = torch.tensor([[hosts[r].get(e, 0) for e in range(self.experts)] for r, _, _, _ in self.parts],
                                       dtype=torch.int64)
        slot_of = [-1] * self.experts
        owner = [-1] * max(slots, 1)
        valid = [0] * max(slots, 1)
        banks = (self.up_bank, self.down_bank)
        self.first = [e for e in warm if mask[e]][:slots]
        """The experts that the slots hold at the start (in slot order)."""
        for s, e in enumerate(self.first):
            owner[s], slot_of[e], valid[s] = e, s, 1
            for r, bank, off, size in self.parts:
                src = (_host_view(hosts[r][e], size) if not single else
                       torch.from_numpy(np.ascontiguousarray(warm_rows(r, e)).view(np.uint8).reshape(-1)))
                banks[bank][s, off : off + size].copy_(src)
        self.slot_of = torch.tensor(slot_of, dtype=torch.int32, device=dev)
        self.owner = torch.tensor(owner, dtype=torch.int32, device=dev)
        self.stamp = torch.zeros(max(slots, 1), dtype=torch.int32, device=dev)
        self.valid = torch.tensor(valid, dtype=torch.int32, device=dev)
        self.clock = torch.zeros(1, dtype=torch.int32, device=dev)
        self.uses = torch.zeros(self.experts, dtype=torch.int32, device=dev)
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
        self.table = _hidden_table(clamp, cpu_experts.MODE_GGUF, dev) if gated is None else None
        self.relu2 = (float(np.float32(clamp)), float(np.float32(1.0) / np.float32(clamp)) if clamp > 0 else 0.0)
        """(clamp, the host's 1 / clamp) of the latent MoE's clamped squared ReLU (relu2_rows)."""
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
        d.uses = self.uses.data_ptr()
        d.slots, d.ring_size, d.layer = slots, RING, self.layer
        self.single = single
        self._statics: dict[int, np.ndarray] = {}
        """Host copies of the static pointer tables that store_bases starts from, by their GPU address."""
        if single:
            from .. import pinned

            self.taken = torch.zeros(1, dtype=torch.int64, device=dev)
            self.freed = pinned.empty((1,), torch.int64)
            self.freed.zero_()
            self.clock_host = pinned.empty((1,), torch.int32)
            self.clock_host.zero_()
            self.incoming = torch.full((max(slots, 1),), -1, dtype=torch.int32, device=dev)
            d.incoming = self.incoming.data_ptr()
            self.spare_slots = np.arange(len(cpu.held), cpu.slots, dtype=np.int32)
            if not self.spare_slots.size:
                raise ValueError("a pool with one host copy needs a spare store slot")
            d.swap, d.spares = 1, int(self.spare_slots.size)
            d.taken, d.freed, d.clock_host = (self.taken.data_ptr(), self.freed.data_ptr(),
                                              self.clock_host.data_ptr())
        self._dev = d
        n = len(self.parts)
        self._part_args = (torch.tensor([b for _, b, _, _ in self.parts], dtype=torch.int32),
                           torch.tensor([o for _, _, o, _ in self.parts], dtype=torch.int64),
                           torch.tensor([z for _, _, _, z in self.parts], dtype=torch.int64))
        err = lib().seventy_expert_pool_add_layer(self.layer, base_up, self.up_bytes, base_down, self.down_bytes,
                                                  self.valid.data_ptr(), n, self._part_args[0].data_ptr(),
                                                  self._part_args[1].data_ptr(), self._part_args[2].data_ptr(),
                                                  self.host_parts.data_ptr(), self.experts, d.stats)
        if err:
            raise RuntimeError(f"expert pool layer {self.layer}: the filler did not take it ({err})")
        held = np.full(self.experts, -1, dtype=np.int32)
        held[self.first] = np.arange(len(self.first), dtype=np.int32)
        err = lib().seventy_expert_pool_set_held(self.layer, held.ctypes.data, self.experts)
        if err:
            raise RuntimeError(f"expert pool layer {self.layer}: the filler did not take its slots ({err})")
        if single:
            base = np.array([cpu.region(r)[0] for r, _, _, _ in self.parts], dtype=np.int64)
            step = np.array([per[r] for r, _, _, _ in self.parts], dtype=np.int64)
            err = lib().seventy_expert_pool_swap(self.layer, cpu.slot_table().ctypes.data, self.spare_slots.ctypes.data,
                                                 self.spare_slots.size, base.ctypes.data, step.ctypes.data,
                                                 self.slot_of.data_ptr(), self.owner.data_ptr(),
                                                 self.freed.data_ptr(), self.clock_host.data_ptr())
            if err:
                raise RuntimeError(f"expert pool layer {self.layer}: the filler did not take its store ({err})")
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
        kind = self.kinds[0 if up else 1]
        k, n = (self.latent, self.hidden) if up else (self.hidden, self.latent)
        return _rows(up, x, plan, out, row_div, k, n, kind, self.row_bytes[0 if up else 1],
                     self.ptr_up if up else self.ptr_down, 0, -1, 0, self.table, None, pair_weight, tokens)

    def project(self, region: int, x: torch.Tensor, plan: tuple, out: torch.Tensor, row_div: int,
                pair_weight: torch.Tensor | None = None, tokens: int | None = None) -> torch.Tensor:
        """The FP32 sums [pairs, rows] of the rows of region (0 or 2: W1, the activations x[pair / row_div]; 1: down,
        x[pair]) of the pool picks of plan, with the CPU kernels' numerics: times the NVFP4 row factor (Gated.alpha)
        and pair_weight (FP32 [pairs]) when given."""
        g = self.gated
        k = self.latent if region != 1 else self.hidden
        n = (self.latent if region == 1 else
             2 * self.hidden if region == 0 and g.fused else self.hidden)
        scale = {0: 3, 1: 4}.get(region, -1)
        has_scale = scale in self.offset
        alpha = g.alpha.get(region)
        return _rows(False, x, plan, out, row_div, k, n, g.kinds[region], self.per_region[region] // n,
                     self.ptr_down if region == 1 else self.ptr_up, self.offset[region],
                     self.offset[scale] if has_scale else -1, self.per_region[scale] // n if has_scale else 0, None,
                     alpha, pair_weight, tokens)

    def gated_rows(self, x: torch.Tensor, plan: tuple, pool_ids: torch.Tensor, out: torch.Tensor, top_k: int,
                   pair_weight: torch.Tensor, scales: torch.Tensor | None = None, tokens: int | None = None,
                   lora: PoolTerms | None = None) -> torch.Tensor:
        """The weighted output rows (out FP32 [pairs, dim]) of the pool picks of plan (classify's; pool_ids >= 0) of a
        layer of Gated form, with the CPU kernels' numerics: the W1 sums of x[pair / top_k], the hidden values (CPU's
        gated_value: scales, the pick's factor FP32 [pairs] on the gate and up sums, or None; or its hidden_value of
        the latent MoE), the down sums times pair_weight. lora: the LoRA terms of the step on the layer's experts
        (seventy.lora_host.PoolTerms: the picks take them as the CPU does), or None."""
        from ._lib import lib
        from .kernels import _stream, check

        g, pairs, width = self.gated, out.shape[0], self.hidden
        dev = x.device
        if g.act == cpu_experts.ACT_RELU2:
            s = torch.empty(pairs, width, dtype=torch.float32, device=dev)
            self.project(0, x, plan, s, top_k, tokens=tokens)
            h = self._relu2(s, pool_ids, g.clamp, g.inv_clamp, g.mode,
                            lora.w1(x, pool_ids, width) if lora is not None else None)
            out = self.project(1, h, plan, out, 1, pair_weight=pair_weight, tokens=tokens)
            return lora.down(h, pool_ids, out) if lora is not None else out
        if g.fused:
            s = torch.empty(pairs, 2 * width, dtype=torch.float32, device=dev)
            self.project(0, x, plan, s, top_k, tokens=tokens)
            gate, up = s.data_ptr(), s.data_ptr() + 4 * (1 if g.fused == cpu_experts.INTERLEAVED else width)
            ld, keep = 2 * width, (s,)
        else:
            sg = torch.empty(pairs, width, dtype=torch.float32, device=dev)
            su = torch.empty(pairs, width, dtype=torch.float32, device=dev)
            self.project(0, x, plan, sg, top_k, tokens=tokens)
            self.project(2, x, plan, su, top_k, tokens=tokens)
            gate, up, ld, keep = sg.data_ptr(), su.data_ptr(), width, (sg, su)
        h = torch.empty(pairs, width, dtype=torch.float16, device=dev)
        terms = lora.w1(x, pool_ids, 2 * width) if lora is not None else None
        check("expert_pool_gated", lib().seventy_expert_pool_gated(
            h.data_ptr(), gate, up, ld, width, int(g.fused == cpu_experts.INTERLEAVED),
            scales.data_ptr() if scales is not None else None, pool_ids.data_ptr(), pairs, g.act, g.mode,
            float(g.caps[0]), float(g.caps[1]), terms.data_ptr() if terms is not None else None, _stream(x)))
        del keep
        out = self.project(1, h, plan, out, 1, pair_weight=pair_weight, tokens=tokens)
        return lora.down(h, pool_ids, out) if lora is not None else out

    def relu2_rows(self, x: torch.Tensor, plan: tuple, pool_ids: torch.Tensor, out: torch.Tensor, top_k: int,
                   pair_weight: torch.Tensor, tokens: int, lora: PoolTerms) -> torch.Tensor:
        """The weighted output rows (out FP32 [pairs, dim]) of the pool picks of a latent MoE layer of GGUF rows (no
        Gated form) with adapter terms on its experts (lora as gated_rows): the FP32 up sums, the terms, the CPU's
        hidden_value (mode 0) and the down sums times pair_weight, then the down terms. Without terms the hidden
        values come from the table in one launch (rows): the same bits."""
        width = self.hidden
        s = torch.empty(out.shape[0], width, dtype=torch.float32, device=x.device)
        _rows(False, x, plan, s, top_k, self.latent, width, self.kinds[0], self.row_bytes[0], self.ptr_up, 0, -1, 0,
              None, None, None, tokens)
        h = self._relu2(s, pool_ids, *self.relu2, cpu_experts.MODE_GGUF, lora.w1(x, pool_ids, width))
        return lora.down(h, pool_ids, self.rows(False, h, plan, out, row_div=1, pair_weight=pair_weight, tokens=tokens))

    @staticmethod
    def _relu2(s: torch.Tensor, pool_ids: torch.Tensor, clamp: float, inv_clamp: float, mode: int,
               terms: torch.Tensor | None) -> torch.Tensor:
        """The FP16 hidden values [pairs, width] of the pool picks from the FP32 up sums s (pool_relu2_kernel), with
        the LoRA terms of the up products (or None)."""
        from ._lib import lib
        from .kernels import _stream, check

        pairs, width = s.shape
        h = torch.empty(pairs, width, dtype=torch.float16, device=s.device)
        check("expert_pool_relu2", lib().seventy_expert_pool_relu2(
            h.data_ptr(), s.data_ptr(), width, width, pool_ids.data_ptr(), pairs, clamp, inv_clamp, mode,
            terms.data_ptr() if terms is not None else None, _stream(s)))
        return h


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

    def slot_place(self, table: torch.Tensor) -> tuple[int, int] | None:
        """(region, offset) of the rows that a pointer table of the layer (int64 [experts] on the GPU, as the GPU
        kernels read: host experts at their rows in the CPU store) gives for the experts of the store: the region of
        the store and the bytes from the start of the expert's part of it, found at the pool's first expert (with one
        host copy: at an expert of the store at the start); None when the table does not lead into a region of a slot
        (or there is no first expert)."""
        if not self.first:
            return None
        e = self.first[0]
        if self.single:
            e = next((x for x in self.hosted if int(self.host_parts[0][x])), e)
        value = int(table[e])
        for i, (region, _, _, size) in enumerate(self.parts):
            start = int(self.host_parts[i][e])
            if start <= value < start + size:
                return region, value - start
        return None

    def store_bases(self, static: torch.Tensor, place: tuple[int, int] | None) -> torch.Tensor:
        """A pointer table (int64 [experts] on the GPU) of a layer with one host copy (single) for a prompt step
        without a prefill stage: each expert of the store at its rows in its store slot now (place: slot_place of
        static), every other expert at its entry of static (the GPU's resident bank; an expert that only a slot holds
        is read from its slot by prefill_table). Read only after the filler has taken every request
        (moe.stageless_sync)."""
        if place is None:
            return static
        region, offset = place
        key = static.data_ptr()
        host = self._statics.get(key)
        if host is None:
            host = self._statics[key] = static.cpu().numpy()
        table = self.cpu.slot_table()
        have = table >= 0
        out = host.copy()
        address, size = self.cpu.region(region)
        out[have] = address + table[have].astype(np.int64) * (size // self.cpu.slots) + offset
        return torch.from_numpy(out).to(static.device)

    def slot_copy(self, stack, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Views of expert e's rows in its valid slot (uint8 on the GPU, [1, ...] in the form of each host array of
        stack, a stand-in or repacked stack over this pool's store), for an expert without a host copy (single). An
        array that the slots do not hold gives its store row 0 (a placeholder)."""
        s = int(self.slot_of[e])
        if s < 0 or int(self.valid[s]) != 1:
            raise ValueError(f"expert {e} has neither a host copy nor a valid slot")
        out = []
        for half in range(2):
            store = stack.store[half]
            place = self.slot_place(stack.gemm_ptrs[half])
            if place is None:
                out.append(store[:1])
                continue
            region, offset = place
            bank = self.up_bank if region in UP_REGIONS else self.down_bank
            start = self.offset[region] + offset
            rows = bank[s, start : start + store[0].numel()]
            out.append(rows.view(1, *store.shape[1:]))
        return out[0], out[1]

    def slot_rows(self, place: tuple[int, int] | None) -> tuple[int, int] | None:
        """(address, bytes per slot): where the rows that place (slot_place) gives start in slot 0, and the step to
        the next slot; None for None."""
        if place is None:
            return None
        region, offset = place
        start, size = (self.up_bank, self.up_bytes) if region in UP_REGIONS else (self.down_bank, self.down_bytes)
        return start.data_ptr() + self.offset[region] + offset, size

    def prefill_table(self, base: torch.Tensor, place: tuple[int, int] | None, pos: torch.Tensor,
                      held: torch.Tensor, bank: int, per: int) -> torch.Tensor:
        """The pointer table of one array for a prefill step after stage (pos, held): an expert with a bank position
        at bank + pos * per; an expert that was in a valid slot then and still is, at its rows in the slot (place:
        slot_place of base); every other expert at its entry of base (the CPU store, or the resident bank)."""
        table = torch.where(pos >= 0, bank + pos.long() * per, base)
        if place is None:
            return table
        region, offset = place
        slot = held.long().clamp(min=0)
        same = (held >= 0) & (pos == -1) & (self.slot_of == held) & (self.valid[slot] == 1)
        start, size = (self.up_bank, self.up_bytes) if region in UP_REGIONS else (self.down_bank, self.down_bytes)
        return torch.where(same, start.data_ptr() + slot * size + (self.offset[region] + offset), table)


def _rows(up: bool, x: torch.Tensor, plan: tuple, out: torch.Tensor, row_div: int, k: int, n: int, kind: str,
          row_bytes: int, ptrs: torch.Tensor, offset: int, scale_offset: int, scale_row: int,
          table: torch.Tensor | None, alpha: torch.Tensor | None, pair_weight: torch.Tensor | None,
          tokens: int | None) -> torch.Tensor:
    """seventy_expert_pool_rows of the pool picks of plan: rows [0, n) of k values of the stored form kind
    (cpu_experts.TYPE_IDS) at ptrs[expert] + offset (NVFP4 scales at ptrs[expert] + scale_offset, scale_row bytes per
    row; -1: none); up: the FP16 hidden values table[sum], else the FP32 sums times alpha [experts, n] and
    pair_weight [pairs] when given. tokens: the step's tokens (the most picks of one expert; default 8)."""
    from ._lib import lib
    from .kernels import _stream, check

    order, slot_expert, slot_start, slot_count, num, max_slots = plan
    check("expert_pool_rows", lib().seventy_expert_pool_rows(
        int(up), out.data_ptr(), x.data_ptr(), row_div, k, n, row_bytes, cpu_experts.TYPE_IDS[kind], ptrs.data_ptr(),
        offset, scale_offset, scale_row, order.data_ptr(), slot_expert.data_ptr(), slot_start.data_ptr(),
        slot_count.data_ptr(), num.data_ptr(), max_slots, table.data_ptr() if table is not None else None,
        alpha.data_ptr() if alpha is not None else None,
        pair_weight.data_ptr() if pair_weight is not None else None, min(8, tokens or 8), _stream(x)))
    return out


def _host_view(address: int, size: int) -> torch.Tensor:
    """A uint8 CPU tensor over size bytes of host memory at address (the CPU store)."""
    buf = (ctypes.c_uint8 * size).from_address(address)
    return torch.frombuffer(buf, dtype=torch.uint8)
