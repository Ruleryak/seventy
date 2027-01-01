"""The memory model shared by the engine and the control panel (no PyTorch import).

Per GPU, the engine gives the KV cache and the state slots what is left of utilization x total after loading
(weights, the drafter, and other memory in use: CUDA context, NCCL and all-reduce buffers) and after the activation
reserve, which also holds the CUDA graph pools. The panel predicts the same numbers before a start, from the
checkpoint sizes and from what earlier starts measured.
"""

from __future__ import annotations

import functools

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from .config import ModelConfig
from .families import KV_FORMATS
from .folder_cache import kept_once, per_folder_state

from .split import MLP_ALIGN, VOCAB_ALIGN, balanced, max_head_split

KV_DTYPES = KV_FORMATS
UNEVEN_MAX_GPUS = 4
"""Uneven splits (split.balanced, split.HeadSplit) are tested on up to 4 GPUs; with more GPUs, every count must
split evenly."""


def kv_split(cfg: ModelConfig, tp: int, block_size: int) -> int:
    """How many ranks share each KV head and keep one share of its tokens each (1: every rank keeps all tokens of
    its KV heads), from the model's family (families.Family.kv_split; Qwen4-Exp models on more GPUs than KV heads)."""
    from . import families

    return families.of(cfg).kv_split(cfg, tp, block_size)


def cache_layout(cfg: ModelConfig, tp: int = 1, extra_layers: int = 0, split: int = 1):
    """The cache layout (families.CacheLayout) of the fullest of tp ranks, with extra_layers attention layers past
    the model's layers (the MTP drafter's)."""
    from . import families

    t = cfg.text
    extra = tuple(t.num_layers + i for i in range(extra_layers))
    return families.of(cfg).cache_layout(t, tp=tp, rank=None, extra_attention_layers=extra, kv_split=split)


def kv_bytes_per_block(cfg: ModelConfig, block_size: int, kv_dtype: str, tp: int = 1, extra_layers: int = 0,
                       split: int = 1) -> int:
    """Bytes of one KV block on one rank, from the family's cache layout (families.CacheLayout.bytes_per_block): for
    the qwen family K and V of the local KV heads of every full-attention layer, and of extra_layers more (the MTP
    drafter's attention layer), as INT8 values plus one FP32 scale per token and head, or FP16, for one share of the
    block's tokens when split ranks share the KV heads (kv_split). Qwen4-Exp models add the token's rotary positions
    and the FP16 pooled indexer key of every attention layer per block of indexer_compress tokens (on every rank)."""
    return cache_layout(cfg, tp, extra_layers, split).bytes_per_block(block_size, kv_dtype)


HOST_CACHE_SHARE = 0.25
"""Share of the available host memory (available_host_bytes) the host tier of the prefix cache takes by default."""
HOST_SLOT_SHARE = 0.2
"""Share of the host tier for state slots (one per entry); the rest is KV blocks."""
ENTRY_SHARE = 0.1
"""With the host tier, the largest share of each GPU's memory for the KV cache and the states that the default
prefix-cache entries take (down to ENTRY_FLOOR_SHARE); the other entries wait in host memory."""
ENTRY_FLOOR_SHARE = 0.25
"""With the host tier, the default keeps one prefix-cache entry per stream on the GPUs when these entries take at
most this share of each GPU's memory for the KV cache and the states, else as many as fit in this share (at least
one): on small GPUs (Inkling 2 Mini on two 16 GB V100s), one entry per stream would leave the KV cache almost no
memory."""


def _unescape_mountinfo(field: bytes) -> str:
    """Decode Linux procfs mountinfo octal escapes as filesystem paths preserving raw bytes."""
    raw = re.sub(br"\\([0-7]{3})", lambda m: bytes([int(m.group(1), 8)]), field)
    return os.fsdecode(raw)


def _strip_mount_root(rel: str, mount_root: str) -> str | None:
    """Path of `rel` relative to `mount_root` (both stripped of leading/trailing '/'), or None if outside it."""
    if not mount_root:
        return rel
    if rel == mount_root:
        return ""
    if rel.startswith(mount_root + "/"):
        return rel[len(mount_root) + 1 :]
    return None


def _cgroup_mounts(mountinfo: str) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Return ([(v2_mountpoint, v2_mount_root), ...], [(v1_mem_mountpoint, v1_mount_root), ...]) from mountinfo."""
    v2: list[tuple[Path, str]] = []
    v1: list[tuple[Path, str]] = []
    try:
        for line in Path(mountinfo).read_bytes().split(b"\n"):
            head, sep, tail = line.partition(b" - ")
            if not sep:
                continue
            hfields = [f for f in head.split(b" ") if f]
            tfields = [f for f in tail.split(b" ") if f]
            if len(hfields) < 5 or len(tfields) < 3:
                continue
            mroot = _unescape_mountinfo(hfields[3]).strip("/")
            mpoint = Path(_unescape_mountinfo(hfields[4]))
            fstype = tfields[0]
            opts = tfields[2].split(b",")
            if fstype == b"cgroup2":
                v2.append((mpoint, mroot))
            elif fstype == b"cgroup" and b"memory" in opts:
                v1.append((mpoint, mroot))
    except OSError:
        pass
    return v2, v1


def _read_cgroup_stat(stat_path: Path, key: str) -> int:
    """Return the named integer counter from a cgroup memory.stat file (0 when missing or unreadable)."""
    try:
        for line in stat_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == key:
                return max(0, int(parts[1]))
    except (OSError, ValueError):
        pass
    return 0


def _walk_cgroup_v2_memory(root: Path, rel: str, notes: list[str] | None = None) -> int | None:
    """Return the tightest remaining cgroup v2 memory headroom along rel..root, or None when unlimited.

    Subtracts memory.stat inactive_file from memory.current via limit - max(0, current - inactive_file) because
    the kernel counts reclaimable file pages in memory.current and reclaims them before an OOM kill. A finite limit
    whose memory.current cannot be read counts as wholly free (the limit stays an upper bound), with a line in notes.
    """
    best: int | None = None
    cur = root / rel if rel else root
    while True:
        try:
            raw_max = (cur / "memory.max").read_text().strip()
            if raw_max != "max":
                limit = int(raw_max)
                try:
                    used = int((cur / "memory.current").read_text().strip())
                except (OSError, ValueError) as e:
                    used = 0
                    _note(notes, cur / "memory.current", e)
                reclaimable = _read_cgroup_stat(cur / "memory.stat", "inactive_file")
                avail = max(0, limit - max(0, used - reclaimable))
                best = avail if best is None else min(best, avail)
        except (OSError, ValueError):
            pass
        if cur == root or cur == cur.parent:
            break
        cur = cur.parent
    return best


def _walk_cgroup_v1_memory(mem_root: Path, rel: str, notes: list[str] | None = None) -> int | None:
    """Return the tightest remaining cgroup v1 memory headroom along rel..mem_root, or None when unlimited.

    Subtracts memory.stat total_inactive_file from memory.usage_in_bytes via
    limit - max(0, current - total_inactive_file) to match kernel working-set / reclaimable page-cache semantics.
    A finite limit whose usage cannot be read counts as wholly free, with a line in notes (as the v2 walk).
    """
    best: int | None = None
    cur = mem_root / rel if rel else mem_root
    while True:
        try:
            limit = int((cur / "memory.limit_in_bytes").read_text().strip())
            if 0 <= limit < (1 << 60):
                try:
                    used = int((cur / "memory.usage_in_bytes").read_text().strip())
                except (OSError, ValueError) as e:
                    used = 0
                    _note(notes, cur / "memory.usage_in_bytes", e)
                reclaimable = _read_cgroup_stat(cur / "memory.stat", "total_inactive_file")
                avail = max(0, limit - max(0, used - reclaimable))
                best = avail if best is None else min(best, avail)
        except (OSError, ValueError):
            pass
        if cur == mem_root or cur == cur.parent:
            break
        cur = cur.parent
    return best


def _note(notes: list[str] | None, f: Path, e: Exception) -> None:
    """Add to notes that the memory in use of a cgroup with a limit (file f) cannot be read."""
    if notes is not None:
        notes.append(f"the memory in use of a cgroup with a memory limit cannot be read ({f}: {e}); the plan counts "
                     f"that whole limit as free")


def _cgroup_memory_available(cgroup: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup",
                             mountinfo: str | None = None, notes: list[str] | None = None) -> int | None:
    """Remaining host memory (bytes) allowed by this process's cgroup v2 or v1 memory limit, or None when unlimited.
    Resolves subtree mounts via mountinfo when present; if a finite limit is readable but current usage cannot be read,
    usage defaults to 0 so the finite limit itself still acts as an upper bound, and notes gets the reason."""
    root = Path(cgroup)
    v2_rel = ""
    v1_rel = ""
    try:
        for line in Path(proc_cgroup).read_bytes().split(b"\n"):
            parts = line.split(b":", 2)
            if len(parts) != 3:
                continue
            hid, ctrls, path = parts
            clean = os.fsdecode(path).strip("/")
            if hid == b"0" and ctrls == b"":
                v2_rel = clean
            elif b"memory" in ctrls.split(b","):
                v1_rel = clean
    except OSError:
        pass
    mi = mountinfo if mountinfo is not None else ("/proc/self/mountinfo" if cgroup == "/sys/fs/cgroup" else None)
    v2_mounts, v1_mounts = _cgroup_mounts(mi) if mi is not None else ([], [])
    best: int | None = None
    if v2_mounts:
        for mpoint, mroot in v2_mounts:
            vis = _strip_mount_root(v2_rel, mroot)
            if vis is not None:
                cand = _walk_cgroup_v2_memory(mpoint, vis, notes)
                if cand is not None:
                    best = cand if best is None else min(best, cand)
    else:
        best = _walk_cgroup_v2_memory(root, v2_rel, notes)
    if best is not None:
        return best
    if v1_mounts:
        for mpoint, mroot in v1_mounts:
            vis = _strip_mount_root(v1_rel, mroot)
            if vis is not None:
                cand = _walk_cgroup_v1_memory(mpoint, vis, notes)
                if cand is not None:
                    best = cand if best is None else min(best, cand)
        return best
    return _walk_cgroup_v1_memory(root / "memory", v1_rel, notes)


def available_host_memory(cgroup: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup",
                          meminfo: str = "/proc/meminfo",
                          mountinfo: str | None = None, notes: list[str] | None = None) -> int | None:
    """Host memory available to this process in bytes: MemAvailable of /proc/meminfo, capped by any cgroup v2 or v1
    memory limit (as distributed.usable_cpus caps CPU threads to a cgroup quota). Returns None only when neither
    /proc/meminfo nor a cgroup limit can be read; a measured zero returns 0. notes: gets a line for each figure that
    cannot be read (the plan shows them as warnings)."""
    host: int | None = None
    try:
        raw_meminfo = Path(meminfo).read_text(encoding="utf-8", errors="surrogateescape")
        fields = dict(row.split(":", 1) for row in raw_meminfo.splitlines() if ":" in row)
        host = max(0, int(fields["MemAvailable"].split()[0]) * 1024)
    except (OSError, KeyError, ValueError) as e:
        if notes is not None:
            notes.append(f"MemAvailable of {meminfo} cannot be read ({type(e).__name__}: {e})")
    cg = _cgroup_memory_available(cgroup, proc_cgroup, mountinfo, notes)
    if host is None and cg is None and notes is not None:
        notes.append("the free host memory is not known; the plan does not check host memory")
    if host is None:
        return cg
    if cg is None:
        return host
    return min(host, cg)


def available_host_bytes(cgroup: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup",
                         meminfo: str = "/proc/meminfo",
                         mountinfo: str | None = None, notes: list[str] | None = None) -> int:
    """Host memory available to this process in bytes (0 when unknown or exhausted; notes as for
    available_host_memory)."""
    avail = available_host_memory(cgroup, proc_cgroup, meminfo, mountinfo, notes)
    return 0 if avail is None else avail


def default_host_cache(available: int, kept: int = 0) -> int:
    """The default host tier of the prefix cache for all ranks together: HOST_CACHE_SHARE of the host memory that is
    available once the engine keeps its tables and page-locked buffers (kept: their bytes, when available was read
    before the engine took them; the engine reads it after loading, the panel's plan before the start)."""
    return int(max(0, available - kept) * HOST_CACHE_SHARE)


def host_tier(host_cache_gib: float | None, prefix_cache: bool, tp: int, per_block: int, per_slot: int,
              max_blocks: int) -> tuple[int, int]:
    """(host blocks, host slots) of each rank for the host tier of the prefix cache: host_cache_gib GiB of host
    memory for all ranks together, or by default HOST_CACHE_SHARE of the available memory; at most max_blocks
    blocks. (0, 0) without a prefix cache, with 0 GiB, or when less than two slots fit."""
    if not prefix_cache or host_cache_gib == 0:
        return 0, 0
    if host_cache_gib is not None:
        total = int(host_cache_gib * 2**30)
    else:
        total = default_host_cache(available_host_bytes())
    per_rank = total // max(1, tp)
    slots = int(per_rank * HOST_SLOT_SHARE) // max(1, per_slot)
    if slots < 2:
        return 0, 0
    blocks = min(max_blocks, (per_rank - slots * per_slot) // max(1, per_block))
    return (blocks, slots) if blocks > 0 else (0, 0)


def host_tier_minimum(per_slot: int, per_block: int, tp: int) -> int:
    """The smallest host tier of the prefix cache that host_tier keeps (two state slots and one KV block on each
    rank), in bytes for all tp ranks together: per_slot and per_block are one rank's bytes of a state slot and of a
    KV block."""
    per_rank = math.ceil(2 * per_slot / HOST_SLOT_SHARE) + 1
    return tp * (per_rank + max(per_block, math.ceil(per_block / (1 - HOST_SLOT_SHARE))))


def prefix_entries(max_num_seqs: int, prefix_cache: bool, cache_entries: int = 0, room: int = 0, per_slot: int = 0,
                   host: bool = False, kv_floor: int = 0, kv_want: int = 0) -> int:
    """State slots the prefix cache keeps on the GPUs besides the running streams: cache_entries, or by default three
    per stream. room: each GPU's bytes for the KV cache and all states; per_slot: the bytes of one state slot;
    kv_floor: the bytes of the smallest KV cache that the engine starts with; kv_want: the bytes of the KV cache that
    one request of SMALL_KV_TOKENS needs (kv_blocks). With the host tier (host), the default is smaller, down to
    one per stream (fewer when they take more than ENTRY_FLOOR_SHARE of room, at least one), when those states would
    take more than ENTRY_SHARE of room: the other entries wait in host memory, and one that comes back costs a copy
    of a few milliseconds, while the KV cache gets the memory for longer contexts. Without the host tier, the default
    gets smaller in the same way, down to one per stream, only when three per stream leave less than kv_want (at
    least kv_floor) for the KV cache: so fewer streams never leave a smaller KV cache than more streams. In both
    cases, the default is never more than what leaves kv_floor for the KV cache (0 when the states of the streams do
    not fit). Without room or per_slot: three per stream."""
    n, fit = _entry_target(max_num_seqs, prefix_cache, cache_entries, room, per_slot, host, kv_floor, kv_want)
    return n if fit is None else min(n, fit)


def _entry_target(max_num_seqs: int, prefix_cache: bool, cache_entries: int, room: int, per_slot: int, host: bool,
                  kv_floor: int, kv_want: int) -> tuple[int, int | None]:
    """(the entries that prefix_entries aims at, the most that leave kv_floor for the KV cache; None: no such
    limit) of prefix_entries' arguments."""
    if not prefix_cache:
        return 0, None
    if cache_entries:
        return cache_entries, None
    n = 3 * max_num_seqs
    if room <= 0 or per_slot <= 0:
        return n, None
    fit = max(0, (room - kv_floor) // per_slot - max_num_seqs - 1)
    if host or n > (room - max(kv_floor, kv_want)) // per_slot - max_num_seqs - 1:
        least = min(max_num_seqs, max(1, int(room * ENTRY_FLOOR_SHARE) // per_slot)) if host else max_num_seqs
        n = max(least, min(n, int(room * ENTRY_SHARE) // per_slot))
    return n, fit


CHECKPOINT_SHARE = 8
"""A checkpoint of a long prompt (scheduler.Scheduler checkpoint_tokens) holds one state slot, which takes at most
1 / CHECKPOINT_SHARE of the KV cache bytes of the tokens since the one before it (checkpoint_tokens)."""


CHECKPOINT_ENTRY_SHARE = 2
"""The checkpoints of one prompt at the full context take at most 1 / CHECKPOINT_ENTRY_SHARE as many state slots as
the prefix-cache entries (checkpoint_slots)."""

CHECKPOINT_KV_SHARE = 0.02
"""The state slots of the checkpoints take at most this share of the memory that the KV cache has without them (at
least one slot when one fits past a request at the full context: checkpoint_slots). Without the cap, Inkling 2 Mini on
2 GPUs kept 7 slots of 112 MB, 5.8 % of its KV cache."""

SNAPSHOT_MIN = 512
"""The fewest tokens that a snapshot of a prompt saves against another snapshot or entry of it (scheduler.SNAPSHOT_MIN:
no branch snapshot nearer than this to the end of a common start, no two checkpoints of a prompt this near, no host
copy of an entry that another GPU entry covers this near)."""


def checkpoint_points(prompt_len: int, every: int, prefill_budget: int, exact: bool = False,
                      tail_min: int = 0) -> list[int]:
    """The positions where the prefill of a prompt of prompt_len tokens from token 0 (no cache match, no images, no
    branch point) keeps checkpoints, as scheduler.Scheduler places them with checkpoint_tokens every (a multiple of
    prefill_budget) and checkpoint_tail tail_min (0: every): the tail, the last multiple of prefill_budget that is more
    than SNAPSHOT_MIN tokens before the prompt snapshot (prompt_len - 1), when it is at least tail_min; then each
    multiple of every that is more than SNAPSHOT_MIN tokens before the tail (without a tail: before the prompt
    snapshot). With exact (exact_reuse) the grid point (the last multiple of prefill_budget before the prompt
    snapshot) is a branch entry, not a checkpoint, and the multiples of every end more than SNAPSHOT_MIN tokens before
    it. A longer prompt has at least as many."""
    if not every or prompt_len < SNAPSHOT_MIN:
        return []
    tail_min = tail_min or every

    def grid(point: int) -> int | None:
        g = point // prefill_budget * prefill_budget
        return g if g > 0 and g >= SNAPSHOT_MIN else None

    tail = None
    if exact:
        end = grid(prompt_len - 1)
        if end is None or end == prompt_len - 1:
            end = prompt_len - 1
    else:
        tail = grid(prompt_len - 2 - SNAPSHOT_MIN)
        if tail is not None and tail < tail_min:
            tail = None
        end = prompt_len - 1 if tail is None else tail
    points = list(range(every, end - SNAPSHOT_MIN, every))
    return points + ([tail] if tail is not None else [])


def checkpoint_slots(budget: int, streams: int, entries: int, per_slot: int, per_block: int, max_model_len: int,
                     block_size: int, prefill_budget: int, exact: bool = False) -> tuple[int, int, int]:
    """(checkpoint spacing, checkpoint slots, smallest tail checkpoint) of one GPU whose KV budget is budget bytes with
    streams state slots and entries prefix-cache entries. The checkpoints of long prompts have state slots of their
    own: as many as the longest prompt (max_model_len - 1 tokens) keeps at the spacing of checkpoint_tokens (a slot
    for at least CHECKPOINT_SHARE times its bytes of KV cache), at most entries / CHECKPOINT_ENTRY_SHARE, only from
    the memory that the KV cache of one request at max_model_len leaves, and at most CHECKPOINT_KV_SHARE of the KV
    cache's memory (at least one when one fits): so they never make the longest request wait, take little of the KV
    cache, and a full prefix cache still gives a new long prompt its checkpoints (in the room of the entries, a cache
    full of other entries left a new 1M-token document none). The spacing is then the context over the slots (a
    multiple of prefill_budget, at least checkpoint_tokens): a request that leaves a cached prompt computes at most
    that much of it again. The tail checkpoint (another question after the same document) needs a prompt of
    checkpoint_tokens only. Qwen4-35B-A3B NVFP4 with DFlash2 on 4 GPUs (1,048,576 tokens): 12 slots of 22.1 MB, 1.2 %
    of the KV cache, every 90,112 tokens; Inkling 2 Mini on 4 GPUs: 7 slots of 56.9 MB every 155,648 tokens instead of
    10 every 114,688. (0, 0, 0) without entries or without a slot."""
    if not entries or per_slot <= 0:
        return 0, 0, 0
    tail = checkpoint_tokens(per_slot, per_block, block_size, prefill_budget)
    need = -(-max_model_len // block_size)
    free = budget - (streams + entries + 1) * per_slot
    fit = (free - need * per_block) // per_slot
    kv = min(free // per_block, need * (streams + entries)) * per_block
    want = len(checkpoint_points(max_model_len - 1, tail, prefill_budget, exact, tail))
    count = min(entries // CHECKPOINT_ENTRY_SHARE, want, fit)
    if count <= 0:
        return 0, 0, 0
    count = max(1, min(count, int(CHECKPOINT_KV_SHARE * kv) // per_slot))
    every = max(tail, -(-max_model_len // (count * prefill_budget)) * prefill_budget)
    count = len(checkpoint_points(max_model_len - 1, every, prefill_budget, exact, tail))
    return (every, count, tail) if count else (0, 0, 0)


def checkpoint_tokens(per_slot: int, per_block: int, block_size: int, prefill_budget: int) -> int:
    """The fewest tokens that a checkpoint of a long prompt saves (the prefix cache keeps the state there, so that a
    request that goes on differently computes at most the tokens after it again): the smallest multiple of
    prefill_budget whose KV cache bytes (per_block per block_size tokens) are at least CHECKPOINT_SHARE times the bytes
    of one state slot (per_slot). Qwen4-35B-A3B NVFP4 with DFlash2 on 4 GPUs (22.1 MB per slot, 3,372 KV bytes per
    token): 57,344 tokens at the prefill budget of 8,192. checkpoint_slots spaces the checkpoints wider when the slots
    are fewer than a prompt of the full context needs (MiniCPM5-15B-A2.5B with DSpark: 16,384 tokens here, the
    checkpoints 49,152 apart)."""
    tokens = math.ceil(CHECKPOINT_SHARE * per_slot * block_size / max(1, per_block))
    return max(1, math.ceil(tokens / prefill_budget)) * prefill_budget


def state_bytes_per_slot(cfg: ModelConfig, tp: int = 1, extra_layers: int = 0, kv_dtype: str = "int8") -> int:
    """Bytes of one state slot on one rank (of the fullest rank when the heads do not split evenly), from the
    family's cache layout (families.CacheLayout.bytes_per_slot), with the sampling-penalty counts. For the qwen
    family: the FP32 recurrent state and the FP16 convolution state of every linear-attention layer (Qwen4-Exp: also
    the PLE tokens and convolution inputs and the ring of raw indexer keys)."""
    return cache_layout(cfg, tp, extra_layers).bytes_per_slot(kv_dtype) + penalty_bytes_per_slot(cfg, tp)


def penalty_bytes_per_slot(cfg: ModelConfig, tp: int = 1) -> int:
    """Bytes of one state slot's sampling-penalty counts (int32) and prompt flags (uint8) on one rank: its vocabulary
    shard (the widest) and one more column (seventy.engine.penalties.SlotPenalties)."""
    from .parallel import Parallel

    shard = max(b - a for a, b in (Parallel(r, tp).span(cfg.text.vocab_size, VOCAB_ALIGN) for r in range(tp)))
    return (shard + 1) * 5


DSPARK_WINDOW = 4096
"""Default context window of a DSpark drafter's rings (seventy/model/dspark.py)."""


def dspark_window() -> int:
    """The context window of a DSpark drafter's rings: SEVENTY_DSPARK_WINDOW, else DSPARK_WINDOW."""
    return int(os.environ.get("SEVENTY_DSPARK_WINDOW", DSPARK_WINDOW))


DRAFTERS = {"DFlash2DraftModel": "DFlash2", "Qwen3DSparkModel": "DSpark"}
"""The architectures of drafter checkpoints (config.json) that seventy loads, with the name of their method."""


def drafter_quant_problem(raw: dict) -> str | None:
    """Why seventy cannot read a drafter because of its quantization (the quantization_config of its config.json):
    seventy reads drafters with BF16 or FP16 weights. None for those."""
    quant = raw.get("quantization_config")
    if not quant:
        return None
    return (f"the drafter's weights are quantized ({quant.get('quant_method')}): seventy reads drafters with BF16 or "
            f"FP16 weights")


def drafter_config(path: str | Path) -> dict:
    """The config.json of a drafter folder, or the one of its GGUF drafter file (gguf_drafter.folder_config).
    Raises OSError without either, ValueError for a GGUF layout that seventy does not read."""
    p = Path(path)
    if (p / "config.json").is_file():
        return json.loads((p / "config.json").read_text())
    from .gguf_drafter import folder_config

    raw = folder_config(p)
    if raw is None:
        raise FileNotFoundError(f"no config.json or GGUF drafter file in {p}")
    return raw


def drafter_method(raw: dict) -> str | None:
    """The method of a drafter checkpoint's config.json (DRAFTERS), or None when it is not a drafter."""
    return next((DRAFTERS[a] for a in raw.get("architectures") or [] if a in DRAFTERS), None)


def _drafter_block(raw: dict) -> tuple[int, int, list[int]]:
    """(window, query rows of a block, target layer ids) of a drafter's config.json: DFlash2 (dflash_config) or
    DSpark (top-level block_size and target_layer_ids)."""
    d = raw.get("dflash_config")
    if d is not None:
        return int(raw.get("sliding_window") or 2048), int(d["block_size"]), list(d.get("target_layer_ids") or [])
    return dspark_window(), int(raw["block_size"]), list(raw.get("target_layer_ids") or [])


@dataclass(frozen=True)
class DrafterShape:
    layers: int
    kv_heads: int
    head_dim: int
    ring: int
    heads: int = 0
    intermediate: int = 0
    method: str | None = None
    """drafter_method of its config.json: "DFlash2" or "DSpark"."""

    @staticmethod
    def from_checkpoint(path: str | Path) -> "DrafterShape":
        """The shape of the drafter in a folder (drafter_config)."""
        return DrafterShape.from_config(drafter_config(path))

    @staticmethod
    def from_config(raw: dict) -> "DrafterShape":
        """The shape of a drafter from its config.json (DFlash2 or DSpark)."""
        window, block, _ = _drafter_block(raw)
        return DrafterShape(
            layers=int(raw["num_hidden_layers"]),
            kv_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"]),
            ring=-(-(window + block) // 16) * 16,
            heads=int(raw["num_attention_heads"]),
            intermediate=int(raw.get("intermediate_size") or 0),
            method=drafter_method(raw),
        )


EXP_BASES = ("qwen4", "flash-next")
"""Name parts of the base models of drafters for Qwen4-Exp models (their features come from Qwen4ExpTextModel.tap)."""


def drafter_base(path: str | Path) -> str | None:
    """The first base_model of a drafter's model card (the front matter of its README.md), or None when it has no
    card or the card names none. UnreadableFile when the card is there but cannot be read."""
    card = Path(path) / "README.md"
    try:
        lines = card.read_text(errors="replace").splitlines()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise UnreadableFile(f"{card} cannot be read ({e})") from e
    if not lines or lines[0].strip() != "---":
        return None
    for k, line in enumerate(lines[1:], 1):
        if line.strip() == "---":
            return None
        if line.startswith("base_model:"):
            value = line.split(":", 1)[1].strip()
            if value:
                return value.strip("'\"[]") or None
            for item in lines[k + 1 :]:
                if item.strip().startswith("- "):
                    return item.strip()[2:].strip().strip("'\"") or None
                if item.strip():
                    return None
    return None


def drafter_for_exp(base: str | None) -> bool | None:
    """Whether a drafter's base model is a Qwen4-Exp model (EXP_BASES), or None when its card names none."""
    return None if base is None else any(part in base.lower() for part in EXP_BASES)


def drafter_problems(cfg: ModelConfig, path: str | Path) -> list[str]:
    """Why a DFlash2 or DSpark drafter (its config.json) does not fit a target model: drafters read the hidden states
    of certain target layers (target_layer_ids), with the target's hidden size (of a Qwen4-Exp model, one value per
    position of its hidden size for each layer: Qwen4ExpTextModel.tap), and a DSpark drafter names the target's
    layer count (num_target_layers)."""
    try:
        raw = drafter_config(path)
    except (OSError, ValueError, KeyError) as e:
        if any(Path(path).glob("*.gguf")):
            return [f"the drafter's GGUF file cannot be read: {e}"]
        return ["the drafter's config.json cannot be read"]
    t, out = cfg.text, []
    quant = drafter_quant_problem(raw)
    if quant is not None:
        out.append(quant)
    base = drafter_base(path)
    family = drafter_for_exp(base)
    if family is not None and family != (t.exp is not None):
        out.append(f"the drafter is for {base}, a model of another architecture")
    hidden = raw.get("hidden_size")
    if hidden is not None and int(hidden) != t.hidden_size:
        out.append(f"the drafter is for a model of hidden size {hidden}; this model's is {t.hidden_size}")
    try:
        _drafter_block(raw)
    except (KeyError, TypeError, ValueError):
        out.append("the drafter's config.json has no block size")
    layers = [int(i) for i in (raw.get("dflash_config") or raw).get("target_layer_ids") or []]
    from . import families

    own, top = families.of(cfg).drafter_layers(cfg)
    count = raw.get("num_target_layers") if raw.get("dflash_config") is None else None
    if count is not None and int(count) != own:
        out.append(f"the drafter is for a model of {count} layers; this model has {own}")
    if layers and max(layers) > top:
        out.append(f"the drafter reads layer {max(layers)}; this model has {top + 1} layers")
    return out


HADAMARD_ONE_GPU = "this build runs on 1 GPU only"
"""The reason of memory.split_problems for more than 1 GPU and a GGUF model with a Hadamard rotation (prism.hadamard):
seventy applies the rotation on 1 GPU, because the rotated inputs of the row-parallel projections do not split over
GPUs."""


def split_problems(cfg: ModelConfig, tp: int, drafter: DrafterShape | None = None) -> list[str]:
    """Why the model (and its drafter) cannot be split over tp GPUs (empty when it can). On up to UNEVEN_MAX_GPUS
    GPUs, counts that do not split evenly split into parts of whole units (split.balanced): each GPU needs at least
    one query head, and the MLP and the vocabulary need sizes that are multiples of their units. A GGUF model with a
    Hadamard rotation (gguf.hadamard_folder) runs on 1 GPU (HADAMARD_ONE_GPU)."""
    from . import families

    t = cfg.text
    family = families.of(cfg)
    if family.max_gpus is not None and tp > family.max_gpus:
        return [f"{family.display_name} models run on at most {family.max_gpus} GPU"
                f"{'s' if family.max_gpus > 1 else ''} in this version of seventy"]
    if tp > 1 and cfg.path is not None:
        from .config import is_gguf_folder
        from .gguf import hadamard_folder

        if is_gguf_folder(cfg.path) and hadamard_folder(cfg.path):
            return [HADAMARD_ONE_GPU]
    own = family.split_problems(cfg, tp)
    if tp > UNEVEN_MAX_GPUS:
        return own + _even_split_problems(cfg, tp, drafter)
    problems = list(own)
    heads = list(family.split_counts(cfg))
    if cfg.vision is not None:
        heads.append(("vision heads", cfg.vision.num_heads))
    if drafter is not None and drafter.heads:
        heads.append(("drafter attention heads", drafter.heads))
    problems += [f"{total} {what} do not split over {tp} GPUs" for what, total in heads if total < tp]
    if t.is_moe:
        heads.append(("experts", t.num_experts))
    sizes = [("MLP columns", t.intermediate_size, MLP_ALIGN), ("vocabulary rows", t.vocab_size, VOCAB_ALIGN)]
    if t.is_moe:
        sizes.append(("shared expert columns", t.shared_expert_intermediate_size, MLP_ALIGN))
    if drafter is not None and drafter.intermediate:
        sizes.append(("drafter MLP columns", drafter.intermediate, MLP_ALIGN))
    for what, total, align in sizes:
        try:
            balanced(total, tp, 0, align)
        except ValueError:
            problems.append(f"{total} {what} do not split over {tp} GPUs (not a multiple of {align})")
    return problems


def _even_split_problems(cfg: ModelConfig, tp: int, drafter: DrafterShape | None) -> list[str]:
    """Why the model cannot be split evenly over tp GPUs: the rule for more than UNEVEN_MAX_GPUS GPUs."""
    t = cfg.text
    problems = [f"{total} {what} do not split over {tp} GPUs"
                for what, total in (("attention KV heads", t.num_kv_heads), ("attention heads", t.num_heads),
                                    ("Gated DeltaNet value heads", t.gdn_v_heads),
                                    ("Gated DeltaNet key heads", t.gdn_k_heads), ("vocabulary rows", t.vocab_size),
                                    ("MLP columns", t.intermediate_size))
                if total % tp]
    if cfg.vision is not None and (cfg.vision.num_heads % tp or cfg.vision.intermediate_size % tp):
        problems.append(f"the vision tower does not split over {tp} GPUs")
    if drafter is not None and drafter.kv_heads % tp:
        problems.append(f"the drafter's {drafter.kv_heads} KV heads do not split over {tp} GPUs")
    return problems


def drafter_bytes_per_slot(shape: DrafterShape, tp: int = 1) -> int:
    """Bytes of one slot's drafter context ring on one rank (FP16 K and V of the KV heads of the fullest rank)."""
    kv = max_head_split(shape.heads, shape.kv_heads, tp)[0] if shape.heads else -(-shape.kv_heads // tp)
    return 2 * shape.layers * shape.ring * kv * shape.head_dim * 2


def fp8_packed_bytes(rows: int, cols: int) -> int:
    """GPU bytes of an FP8 weight of rows x cols as ops.kernels.DenseWeightFP8 packs it: one byte per value and one
    FP32 scale per row, with the rows padded to a multiple of 32."""
    padded = -(-rows // 32) * 32
    return padded * cols + padded * 4


def drafter_gpu_bytes(raw: dict, target: ModelConfig, tp: int = 1, fp16_head: bool = True) -> int:
    """GPU bytes on the fullest of tp ranks of a DFlash2 or DSpark drafter (its config.json raw: drafter_config) once
    the engine has loaded it for the target model (the start's drafter bytes): the layers' projections, the input
    projection (fc), a second copy of the key and value projections (kv_all), the convolutions' kernel projections
    and the selector's hidden projection (DFlash2) in FP8 (fp8_packed_bytes), the selector codebooks (DFlash2) or the
    Markov head (DSpark) in FP16, the norms in FP32, the context rings of the one state slot and the scratch slot
    that the drafter has before the KV cache is made (FP16), and, when the target keeps its LM head in FP16
    (fp16_head: head_in_fp16), an FP8 copy of the rank's head rows for the candidates. The layers split by heads
    (split.head_split), the MLP by its inner size and fc by its input columns, as the drafter's loader splits them.
    The checkpoint's file size counts none of this: the Inkling 2 Mini DFlash2 drafter takes 1.17 GB for a 0.99 GB
    file, RadixArk's Qwen4 DFlash2 1.06 GB for 0.79 GB, and openbmb's MiniCPM5 DSpark drafters with a GGUF target
    0.54 and 0.44 GB for 0.86 and 0.65 GB (engine starts on one GPU)."""
    from .split import head_split

    shape = DrafterShape.from_config(raw)
    hidden, inter, d, layers = int(raw["hidden_size"]), int(raw["intermediate_size"]), shape.head_dim, shape.layers
    targets = len(_drafter_block(raw)[2])
    dflash = drafter_method(raw) == "DFlash2"
    fullest = 0
    for rank in range(tp):
        split = head_split(shape.heads, shape.kv_heads, rank, tp).narrow()
        heads, kv, own = split.num_heads, split.num_kv, split.num_own
        i0, i1 = balanced(inter, tp, rank, MLP_ALIGN)
        qkv = (fp8_packed_bytes((heads + 2 * kv) * d, hidden) if d == 128
               else fp8_packed_bytes(heads * d, hidden) + fp8_packed_bytes(2 * kv * d, hidden))
        layer = (qkv + fp8_packed_bytes(hidden, own * d) + fp8_packed_bytes(2 * (i1 - i0), hidden)
                 + fp8_packed_bytes(hidden, i1 - i0) + 4 * (2 * hidden + 2 * d))
        total = layers * layer + fp8_packed_bytes(layers * 2 * kv * d, hidden) + 4 * 2 * hidden
        cols = hidden * targets
        f0, f1 = balanced(cols, tp, rank, 64) if cols % 64 == 0 else (0, cols)
        if tp == 1 or (f1 - f0) % 64:
            f0, f1 = 0, cols
        total += fp8_packed_bytes(hidden, f1 - f0)
        if dflash:
            d2 = raw["dflash_config"]
            taps, group, rank_sel = int(d2["conv_kernel_size"]), int(d2["conv_group_size"]), int(d2["selector_rank"])
            total += layers * 2 * (fp8_packed_bytes(2 * taps * hidden // group, hidden) + 4 * 2 * taps * hidden)
            total += fp8_packed_bytes(rank_sel, hidden) + 2 * 2 * int(raw["vocab_size"]) * rank_sel
        else:
            total += 2 * 2 * int(raw["vocab_size"]) * int(raw.get("markov_rank") or 0)
        if fp16_head:
            v0, v1 = balanced(target.text.vocab_size, tp, rank, VOCAB_ALIGN)
            total += fp8_packed_bytes(v1 - v0, target.text.hidden_size)
        total += 2 * 2 * layers * shape.ring * kv * d * 2
        fullest = max(fullest, total)
    return fullest


@per_folder_state
def head_in_fp16(cfg: ModelConfig, path: str | Path, dense_q8: bool = False) -> bool:
    """Whether the engine keeps the LM head of the model in a folder in FP16 on the GPUs (ops.kernels.DenseWeight),
    of which a DFlash2 or DSpark drafter keeps an FP8 copy (drafter_gpu_bytes). Not with --dense-q8 (a Q8_0 head),
    not for a safetensors head in NVFP4, and not for a block-quantized head of a GGUF folder whose family keeps its
    head in its blocks (gguf_tables_on_gpu: Inkling 2 keeps it in FP16)."""
    from .config import is_gguf_folder

    if dense_q8:
        return False
    if is_gguf_folder(path):
        from .gguf import header, model_files

        main = model_files(path)[0]
        if not main:
            raise UnreadableFile(f"{path} has no GGUF model file")
        h = header(main[0])
        if gguf_tables_on_gpu(h.metadata.get("general.architecture")):
            return True
        kinds = {name: kind for f in main for name, _, kind, _ in header(f).tensors
                 if name in ("output.weight", "token_embd.weight")}
        return kinds.get("output.weight", kinds.get("token_embd.weight")) in ("F32", "F16", "BF16")
    return not _tensor_bytes(path, lambda name: name.endswith(("lm_head.weight_packed", "lm_head.weight_scale_2")))


INDEX_FILES = ("model.safetensors.index.json", "consolidated.safetensors.index.json")
"""The safetensors index files of a checkpoint folder (Hugging Face and Mistral formats), first found first."""


def _index_file(path: Path) -> Path | None:
    """The safetensors index file of a checkpoint folder (INDEX_FILES), or None."""
    return next((path / n for n in INDEX_FILES if (path / n).is_file()), None)


def _shard_files(path: Path) -> list[Path]:
    """The safetensors files of a checkpoint folder's model: those of its index, else all; none in a GGUF folder (its
    drafter file beside the GGUF files, config.GGUF_DRAFTER_SAFETENSORS, is not the model)."""
    from .config import is_gguf_folder

    index = path / "model.safetensors.index.json"
    if index.is_file():
        return [path / f for f in index_files(index)]
    if is_gguf_folder(path):
        return []
    return sorted(path.glob("*.safetensors"))


def index_files(index: Path) -> tuple[str, ...]:
    """The file names that a safetensors index names, read once per version of the index."""
    st = index.stat()
    return _index_files(str(index), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=256)
def _index_files(index: str, size: int, mtime: int) -> tuple[str, ...]:
    """The file names of a safetensors index; cached by path, size and time of change."""
    return tuple(sorted(set(json.loads(Path(index).read_text())["weight_map"].values())))


def _gguf_tensors(path: Path) -> list[tuple[str, int, int]]:
    """(checkpoint-like name, values, bytes) of the tensors of a folder's GGUF files (gguf.model_files and the
    vision projector file; not drafter files): routed experts as *.mlp.experts.* (those of an MTP file as mtp.*), the
    PLE table as *.ngram_embedding.shard_0, the vision projector's tensors as model.visual.* at 2 bytes a value (the
    towers load them in FP16, and checkpoint_bytes counts them so: Nano's F32 patch merger of 64 MiB takes 32 MiB)."""
    from .gguf import folder_files, header, model_files, vision_file

    out = []
    main, mtp = model_files(path)
    vision = vision_file(path)
    for f in folder_files(path):
        prefix = "mtp." if f in mtp else ""
        if f not in main and f not in mtp and f != vision:
            continue
        for name, dims, _, nbytes in header(f).tensors:
            like = (f"model.visual.{name}" if f == vision else f"{prefix}{name}.mlp.experts." if "_exps" in name
                    else "per_layer.ngram_embedding.shard_0" if name.startswith("per_layer_token_embd") else name)
            values = 1
            for d in dims:
                values *= d
            out.append((like, values, 2 * values if f == vision else nbytes))
    return out


class UnreadableFile(ValueError):
    """A model, drafter or adapter file that cannot be read: the plan, the folder check and the engine's checks name
    the file instead of counting 0 bytes for it."""


def shard_header(f: Path, reader=None):
    """reader(path, size, mtime) of the safetensors file f (default _shard_sizes); UnreadableFile with the file and the
    reason when the file is missing or its header cannot be read."""
    import struct

    try:
        st = f.stat()
        return (reader or _shard_sizes)(str(f), st.st_size, st.st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as e:
        raise UnreadableFile(f"{f} cannot be read ({type(e).__name__}: {e})") from e


def _tensor_bytes(path: str | Path, keep) -> int:
    """Bytes of the tensors whose names keep(name) accepts, from the headers of the checkpoint's files (GGUF files:
    _gguf_tensors)."""
    if any(Path(path).glob("*.gguf")) and not _shard_files(Path(path)):
        return sum(size for name, _, size in _gguf_tensors(Path(path)) if keep(name))
    total = 0
    for f in _shard_files(Path(path)):
        total += sum(b for name, _, _, b in shard_header(f, _shard_meta) if keep(name))
    return total


def _selected(path: str | Path, keep) -> tuple[int, dict[str, tuple[str, tuple[int, ...], int]]]:
    """(_tensor_bytes, _header_meta) of keep, with one call of keep for each tensor name."""
    if any(Path(path).glob("*.gguf")) and not _shard_files(Path(path)):
        return _tensor_bytes(path, keep), {}
    total, meta = 0, {}
    for f in _shard_files(Path(path)):
        for name, dtype, dims, nbytes in shard_header(f, _shard_meta):
            if keep(name):
                total += nbytes
                meta[name] = (dtype, dims, nbytes)
    return total, meta


@kept_once(4096)
def _shard_meta(path: str, size: int, mtime: int) -> tuple[tuple[str, str, tuple[int, ...], int], ...]:
    """(tensor name, dtype, shape, bytes) of one safetensors file, from its header; cached by path, size and time of
    change."""
    import struct

    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n > size - 8:
            raise ValueError(f"the header length {n} is beyond the end of the file ({size} bytes)")
        header = json.loads(fh.read(n))
    return tuple((name, m["dtype"], tuple(m["shape"]), m["data_offsets"][1] - m["data_offsets"][0])
                 for name, m in header.items() if name != "__metadata__")


def _shard_sizes(path: str, size: int, mtime: int) -> tuple[tuple[str, int], ...]:
    """(tensor name, bytes) of one safetensors file (_shard_meta)."""
    return tuple((name, nbytes) for name, _, _, nbytes in _shard_meta(path, size, mtime))


def activation_estimate(cfg: ModelConfig, tp: int, prefill_budget: int = 8192, max_image_pixels: int | None = None,
                        vision: bool = True, dflash2: bool = False, graphs: bool = True, gguf: bool = False,
                        scaled: bool = False, vision_fp32: bool = False, drafter: str | None = None,
                        repeatable: bool | None = None, streams: int | None = None, least: bool = False) -> int:
    """An estimate, before a first start, of the memory the engine keeps free on each GPU (the engine measures it
    when it starts: Engine._measure_reserve). Fitted to measured starts with a margin: the prompt step holds the
    logits of LOGIT_ROWS rows over the whole vocabulary (FP32, twice, on rank 0; prompt logprobs take them
    LOGIT_ROWS at a time), the hidden states of the
    step (12 bytes a value; Qwen4-Exp models also their hc_count residual streams in FP32, 3 copies) and, with
    DFlash2, the captured features of 5 layers, and the family's own buffers (Family.activation_bytes; gguf: a GGUF
    checkpoint), or the family's model of its largest layer when that is more (Family.layer_peak_bytes; scaled: GGUF
    experts with .scale factors, Family.gguf_scaled_experts), or with the MTP drafter (drafter "MTP") its pass over
    the step's rows when that is more (Family.mtp_pass_bytes); a loop adapter adds what it keeps beside the layers
    (loop_activation_bytes), or the memory of a LoopUS gate added to the step's memory outside the largest layer when
    that is more (loop_gate_bytes); the
    vision tower takes its peak on the largest image (Family.vision_peak_bytes, Family.largest_image; vision_fp32:
    the FP32 tower of --vision-precision fp32, which adds Family.vision_fp32_activation) beside the embeddings that
    wait meanwhile, or the prompt step with the embeddings that it can hold (pending_image_bytes), when that is
    more (repeatable: the engine's mode, which sets the tower's all-reduce temporaries; None: the mode of this
    process); the CUDA graphs take the family's Family.graph_bytes (drafter: the method of the drafter,
    drafter_method; streams: --max-num-seqs, None for the automatic count); the memory that the allocator maps beyond
    the allocations (fragmentation_estimate: measured starts of the family, GPU count and drafter; least: the least
    of them, else the most); and SERVE_KEEP stays free outside PyTorch's pool. A start with the vision tower runs the
    tower's profile before its prompt step (the family's layer peak then has no cuBLAS workspace:
    Family.layer_peak_bytes' tower). least: the reserve of the high end of a plan's range, with only the parts of the family's counts that
    every start has (Family.graph_bytes, Family.layer_peak_bytes, Family.activation_bytes: without the rest that the
    estimate takes at the most that starts measured)."""
    t = cfg.text
    from .model.qwen3_5 import LOGIT_ROWS

    prompt = LOGIT_ROWS * t.vocab_size * 8 + prefill_budget * t.hidden_size * 12
    if t.exp is not None:
        prompt += prefill_budget * t.hidden_size * t.exp.hc_count * 12
    if dflash2:
        prompt += prefill_budget * t.hidden_size * 5 * 2
    from . import families

    base = prompt + families.of(cfg).activation_bytes(cfg, prefill_budget, tp, gguf, least=least)
    tower = vision and cfg.vision is not None
    prompt = max(base, families.of(cfg).layer_peak_bytes(cfg, prefill_budget, tp, dflash2, gguf, scaled, tower=tower,
                                                         least=least))
    if drafter == "MTP":
        prompt = max(prompt, families.of(cfg).mtp_pass_bytes(cfg, prefill_budget, tp, gguf, scaled))
    prompt = max(prompt + loop_activation_bytes(cfg, prefill_budget), base + loop_gate_bytes(cfg, prefill_budget))
    image = 0
    if tower:
        pixels, tokens = families.of(cfg).largest_image(cfg, max_image_pixels)
        held, waiting = pending_image_bytes(2 * t.hidden_size, tokens, prefill_budget)
        image = families.of(cfg).vision_peak_bytes(cfg, max_image_pixels, tp, repeatable) + waiting
        if vision_fp32:
            image += families.of(cfg).vision_fp32_activation(cfg, pixels, tp)
        image = max(image, prompt + held)
    activations = max(prompt, image)
    graph = families.of(cfg).graph_bytes(cfg, tp, dflash2, drafter, streams=streams, least=least) if graphs else 0
    pieces = fragmentation_estimate(families.of(cfg).name, tp, drafter or ("DFlash2" if dflash2 else None))
    frag = fragmentation_term(pieces.least if least else pieces.most, activations)
    return activations + graph + frag + SERVE_KEEP


def pending_image_bytes(row_bytes: int, image_rows: int, prefill_budget: int) -> tuple[int, int]:
    """(embeddings that a prompt step can hold, embeddings that can wait while an image is encoded) in bytes, for
    images of at most image_rows tokens of row_bytes each: the engine encodes an image whole when a prompt step
    first reaches its rows and keeps it until the request has passed it (Engine._encode_images, _release_images).
    A step can hold the chunks of several prompts, but at most one sequence holds an image across steps (the
    scheduler stops other chunks before an image that they would not finish: Scheduler._image_cut; a preempted
    request gives its images back) and no request resumes inside an image (no cache entry ends inside one:
    Scheduler._ends_in_image), so the images that overlap a step of prefill_budget rows are the ones inside its
    chunks, the one held from the step before and the one held after it: at most prefill_budget + 2 x image_rows
    rows; while one of them is encoded, the others: at most prefill_budget + image_rows rows."""
    return row_bytes * (prefill_budget + 2 * image_rows), row_bytes * (prefill_budget + image_rows)


def moe_gguf_pair_bytes(cfg: ModelConfig, rows: int, tp: int = 1) -> int:
    """The buffers of moe.MoE's tiled GGUF expert kernel in a prompt step of rows tokens on the fullest of tp GPUs
    (the Qwen and MiniCPM5 families; 0 for a model without routed experts): for each (token, expert) pair, the FP32
    output of the down projection (4 bytes per hidden value) and the FP16 gate and up values and their SwiGLU product
    (6 bytes per expert intermediate value). Each GPU computes the pairs of its own experts, and the engine's profile
    prompt (one token repeated) sends them to few experts: the share of the pairs on the fullest GPU is 0.25 + 0.8 /
    tp (at most 1). Qwen4-35B-A3B UD-Q4_K_XL on one GPU: 0.69 GiB at 8192 rows, as the engine's allocations show
    (moe.MoE._gguf_call 512 + 128 MiB, silu_mul 64 MiB)."""
    t = cfg.text
    if not t.is_moe:
        return 0
    pair = 4 * t.hidden_size + 6 * t.moe_intermediate_size
    share = min(1.0, 0.25 + 0.8 / max(1, tp))
    return int(rows * t.experts_per_token * pair * share)


@per_folder_state
def vision_bytes(path: str | Path, prefixes: tuple[str, ...] = ("model.visual.",)) -> int:
    """Bytes of the vision tower's tensors (names that start with one of prefixes: the family's vision_prefixes; in a
    GGUF folder the vision projector file's, _gguf_tensors) as checkpoint_bytes counts them (with fp8_growth:
    quantized weights at 2 bytes a value, vision_fp16_growth_of): the GPU memory that --no-vision leaves for the KV
    cache (split over the GPUs like the tower)."""
    from .config import is_gguf_folder

    if is_gguf_folder(path):
        return _tensor_bytes(path, lambda name: name.startswith("model.visual."))
    total, meta = _selected(path, lambda name: name.startswith(prefixes))
    return total + fp8_growth_of_meta(meta)


@per_folder_state
def vision_fp32_growth(path: str | Path, prefixes: tuple[str, ...] = ("model.visual.",), tp: int = 1,
                       whole: tuple[str, ...] = ()) -> int:
    """GPU bytes that the FP32 vision tower (--vision-precision fp32) holds beyond the count of checkpoint_bytes and
    vision_bytes, for all tp GPUs together: it keeps 16-bit values as they are and the values of other types in FP32.
    The tensors whose names start with one of whole (the family's vision_whole) are on every GPU, so they count tp
    times; the others split over the GPUs. A GGUF projector file (counted at 2 bytes a value): 2 bytes more for each
    value of another type (F32, Q8_0); 3.3 GB for ggml-org's Q8_0 projector of Mistral 5 Nano on one GPU.
    Safetensors files (counted at their size): 4 bytes less the stored size for each value of a type below 4 bytes
    that is not 16-bit; 0 for Mistral's BF16 checkpoint."""
    from .config import is_gguf_folder

    times = lambda name: tp if whole and name.startswith(whole) else 1
    if is_gguf_folder(path):
        from .gguf import header, vision_file

        vision = vision_file(path)
        if vision is None:
            return 0
        return sum(2 * math.prod(dims) * times(name) for name, dims, kind, _ in header(vision).tensors
                   if kind not in ("F16", "BF16"))
    total = 0
    for f in _shard_files(Path(path)):
        st = f.stat()
        for name, dtype, shape, nbytes in _shard_meta(str(f), st.st_size, st.st_mtime_ns):
            if name.startswith(prefixes) and dtype not in ("F16", "BF16", "F32"):
                total += max(0, 4 * math.prod(shape) - nbytes) * times(name)
    return total


@per_folder_state
def mtp_layer_bytes(cfg: ModelConfig, path: str | Path) -> int:
    """Bytes of the MTP layer's tensors in a safetensors checkpoint (the family's mtp_prefixes), with their format terms
    (fp8_growth): the engine loads them only with the MTP drafter (--draft-model mtp). A GGUF folder: the family's
    count of an MTP layer inside its model files (Family.gguf_mtp_layer_bytes), which checkpoint_bytes holds."""
    from . import families
    from .config import is_gguf_folder

    if is_gguf_folder(path):
        return families.of(cfg).gguf_mtp_layer_bytes(path)
    prefixes = families.of(cfg).mtp_prefixes
    total, meta = _selected(path, lambda name: name.startswith(prefixes))
    return total + fp8_growth_of_meta(meta)


def unloaded_bytes(cfg: ModelConfig, path: str | Path) -> int:
    """Bytes of checkpoint_bytes that the engine does not load: the vision tower's tensors (the family's
    vision_prefixes) of a model without a vision tower in seventy (cfg.vision is None), as Inkling 2's today."""
    from . import families
    from .config import is_gguf_folder

    if cfg.vision is not None or is_gguf_folder(path):
        return 0
    return vision_bytes(path, families.of(cfg).vision_prefixes)


@per_folder_state
def own_drafter_bytes(path: str | Path) -> int:
    """Bytes of the safetensors files of a checkpoint folder that its index does not name: a drafter in files of its
    own (families.Family.folder_has_mtp, as Inkling's mtp.safetensors). A GGUF folder: its drafter file in safetensors
    (config.GGUF_DRAFTER_SAFETENSORS, which the drafter reads first), else the drafter of an Inkling 2 DSpark GGUF file
    beside the model at two bytes a value (gguf_drafter.markov_context_file)."""
    from .config import GGUF_DRAFTER_SAFETENSORS

    p = Path(path)
    index = _index_file(p)
    if index is None:
        from .gguf_drafter import markov_context_file

        own = [p / name for name in GGUF_DRAFTER_SAFETENSORS if (p / name).is_file()]
        if own:
            return sum(f.stat().st_size for f in own)
        f = markov_context_file(p)
        return _gguf_values(f) * 2 if f is not None else 0
    named = set(index_files(index))
    return sum(f.stat().st_size for f in p.glob("*.safetensors") if f.name not in named)


def loop_activation_bytes(cfg: ModelConfig, rows: int) -> int:
    """The memory that a loop adapter (seventy/model/loop.py) keeps beside the layers in a prompt step of rows tokens,
    which adds to the step's peak in a layer: the FP32 product of the mixers (their ranks from the adapter's tensors)
    and, with the FP32 streams of a Qwen4-Exp model, two copies of the streams (the anchor and the previous pass's
    output); with an FP16 hidden state, four copies (the anchor, the last two passes' outputs and the stream) and the
    FP32 temporaries of one piece of loop.CHUNK_ROWS rows. Qwen4-35B-A3B NVFP4 on one GPU, 8192 rows, 3 passes: the
    prompt step of Looped-Qwen4-35B-A3B took 553,648,128 bytes more than without it, as this rule gives; that of
    Looped-Qwen3.8-27B (FP16) 0.53 GiB more."""
    lp = cfg.text.loop
    if lp is None:
        return 0
    from .model.loop import CHUNK_ROWS

    t = cfg.text
    shapes = _adapter_shapes(Path(lp.adapter))
    mixers = sum(s[0] for name, s in shapes.items() if name.endswith(".mixer.mix_a")) * 4
    if getattr(t, "exp", None) is not None:
        return rows * (2 * t.hidden_size * t.exp.hc_count * 4 + mixers)
    return rows * (t.hidden_size * 2 * 4 + mixers) + min(rows, CHUNK_ROWS) * t.hidden_size * 4 * 8


def loop_gate_bytes(cfg: ModelConfig, rows: int) -> int:
    """The memory of the selective gates of a LoopUS adapter (model.loop.SelectiveGate) in a prompt step of rows
    tokens, beside the step's memory between layers: the anchor and the previous pass's output (FP32 streams of a
    Qwen4-Exp model, else the FP16 hidden state) and the FP32 values of one gate (the two normed inputs side by side,
    the bottleneck after SiLU, the output of the second layer and its sigmoid); 0 for other adapters."""
    lp = cfg.text.loop
    if lp is None or Path(lp.adapter).name != "loopus_adapter.pt":
        return 0
    t = cfg.text
    stream = t.hidden_size * t.exp.hc_count * 4 if getattr(t, "exp", None) is not None else t.hidden_size * 2
    width, bottleneck = _adapter_shapes(Path(lp.adapter))["out_gate.fc2.weight"]
    return rows * (2 * stream + (4 * width + bottleneck) * 4)


@functools.lru_cache(maxsize=64)
def _torch_shapes(path: str, size: int, mtime: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """(tensor name, shape) of the state_dict of a torch.save file (a LoopUS adapter), cached by path, size and time of
    change. The file is read as the loader reads it, with torch.load and weights_only (no code of the file runs); its
    tensors are mapped, not read."""
    import pickle

    import torch

    try:
        t = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    except (RuntimeError, pickle.UnpicklingError, EOFError) as e:
        raise ValueError((str(e).splitlines() or [type(e).__name__])[0]) from e
    return tuple((name, tuple(v.shape)) for name, v in t.items() if isinstance(v, torch.Tensor))


def _adapter_shapes(f: Path) -> dict[str, tuple[int, ...]]:
    """{tensor name: shape} of a loop adapter file: a safetensors file, or the torch.save file of a LoopUS adapter
    (config.LOOP_ADAPTER_FILES). UnreadableFile when the file cannot be read."""
    if f.name == "loopus_adapter.pt":
        return dict(shard_header(f, _torch_shapes))
    return {name: shape for name, _, shape, _ in shard_header(f, _shard_meta)}


def _lora_a_bytes(ranks: list[int], cols: int) -> int:
    """GPU bytes of the A of the low-rank terms of one Linear in one layer (model.loop.LoraGroup, one for all passes)
    with these ranks on cols input columns: the joined A in FP16 and, when cols is a multiple of 64, its copy for the
    dense GEMM (ops.kernels.DenseWeight: the ranks padded to a multiple of 32, an int32 counter for each 32)."""
    rank = sum(ranks)
    if cols % 64:
        return cols * rank * 2
    padded = -(-rank // 32) * 32
    return cols * rank * 2 + padded * cols * 2 + padded // 32 * 4


def _lora_layer_bytes(terms: dict[str, tuple[tuple[int, ...], tuple[int, ...]]], visits: int) -> int:
    """GPU bytes of the low-rank terms of one layer for visits layer visits that share their A (model.loop
    LoopAdapter._terms). terms: {module: (shape of A, shape of B)} with the module names of model.loop.LORA_TARGETS
    and the router mlp.gate (the loader drops other modules). Each Linear's A once (_lora_a_bytes), each B in FP16 for
    each visit, and the A and B of a router in FP32 for each visit (model.loop.RouterTerm). A term whose B is all
    zeros (which the loader drops) counts too: the rule reads the shapes only."""
    from .model.loop import LORA_TARGETS

    total, linears = 0, {}
    for module, (a, b) in terms.items():
        if module == "mlp.gate":
            total += (math.prod(a) + math.prod(b)) * 4 * visits
        elif module in LORA_TARGETS:
            linears.setdefault(LORA_TARGETS[module], []).append(a)
            total += math.prod(b) * 2 * visits
    return total + sum(_lora_a_bytes([a[0] for a in shapes], shapes[0][1]) for shapes in linears.values())


def _lora_terms(shapes: dict, pattern: str) -> dict[int, dict[str, tuple[tuple[int, ...], tuple[int, ...]]]]:
    """{layer: {module: (shape of A, shape of B)}} of the tensors whose names match pattern (groups: the layer, the
    module and A or B, in either case); a term without its A or B is left out, as the loader cannot use it."""
    found: dict = {}
    for name, shape in shapes.items():
        m = re.match(pattern, name)
        if m is not None:
            found.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3).lower()] = shape
    out: dict = {}
    for (layer, module), ab in found.items():
        if "a" in ab and "b" in ab:
            out.setdefault(layer, {})[module] = (ab["a"], ab["b"])
    return out


LOOPUS_FP32 = ("step_embed.weight", *(f"{g}.{n}" for g in ("in_gate", "out_gate") for n in (
    "norm_a.weight", "norm_b.weight", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")))
"""The tensors of a LoopUS adapter that model.loop.LoopAdapter._loopus keeps in FP32 on every GPU: the step
embeddings and the selective gates of the entry and the exit."""


def _loopus_bytes(lp, shapes: dict) -> int:
    """GPU bytes of a LoopUS adapter (model.loop.LoopAdapter._loopus): LOOPUS_FP32, and the low-rank terms of the core
    layers once, as all passes use the same terms."""
    terms = _lora_terms(shapes, r"(?:.*\.)?layers\.(\d+)\.(.+)\.lora_([AB])$")
    return (sum(math.prod(shapes[n]) * 4 for n in LOOPUS_FP32 if n in shapes)
            + sum(_lora_layer_bytes(t, 1) for i, t in terms.items() if lp.core_start <= i < lp.core_end))


def _peft_loop_bytes(cfg: ModelConfig, shapes: dict, meta: dict) -> int:
    """GPU bytes of a PEFT loop adapter (model.loop.LoopAdapter._peft): the low-rank terms of each layer of the model
    once (the keys of the looped model's layers mapped to the model's layers; its routers replace the model's)."""
    lp, lc = cfg.text.loop, meta["loop_config"]
    band, trained = lp.core_end - lp.core_start, int(lc["num_passes"])

    def layer_of(k: int) -> int:
        if k < lp.core_end:
            return k
        return (lp.core_start + (k - lp.core_end) % band if k < lp.core_end + (trained - 1) * band
                else k - (trained - 1) * band)

    terms: dict = {}
    for k, t in _lora_terms(shapes, r"(?:.*\.)?layers\.(\d+)\.(?:layer\.)?(.+)\.lora_([AB])\.weight$").items():
        terms.setdefault(layer_of(k), {}).update(t)
    return sum(_lora_layer_bytes(t, 1) for i, t in terms.items() if i < cfg.text.num_layers)


def _workspace_loop_bytes(cfg: ModelConfig, shapes: dict, meta: dict) -> int:
    """GPU bytes of a loop adapter with an entry and mixers (model.loop.LoopAdapter: the Looped-Qwen3.8 form), in FP32
    unless named: the entry's matrices and norm weights once and its two gates for each extra pass (Entry); the joined
    A and stacked B of the mixers once and their two gate rows for each extra pass (MixerPass); the low-rank terms of
    the core layers for each extra pass with their A once (_lora_layer_bytes) and those of the coda layers once."""
    lp, lc = cfg.text.loop, meta.get("loop_config", meta)
    extra = lp.passes - 1
    entry = ("workspace_entry.entry_a", "workspace_entry.entry_b", "workspace_entry.norm_s.weight",
             "workspace_entry.norm_a.weight")
    total = sum(math.prod(shapes[n]) for n in entry if n in shapes) * 4
    if "workspace_entry.entry_b" in shapes:
        total += extra * 2 * shapes["workspace_entry.entry_b"][0] * 4
    mixers = [i for i in range(lp.core_end - lp.core_start) if f"core_steps.{i}.mixer.mix_a" in shapes]
    for i in mixers:
        a, b = shapes[f"core_steps.{i}.mixer.mix_a"], shapes[f"core_steps.{i}.mixer.mix_b"]
        total += (math.prod(a) + math.prod(b) + extra * 2 * b[0]) * 4
    core = _lora_terms(shapes, r"core_steps\.(\d+)\.layer\.(.+)\.lora_([ab])$")
    total += sum(_lora_layer_bytes(t, extra) for i, t in core.items() if i < lp.core_end - lp.core_start)
    coda = min(int(lc.get("coda_lora_layers", 0)), cfg.text.num_layers - lp.core_end)
    return total + sum(_lora_layer_bytes(t, 1) for j, t in _lora_terms(shapes, r"coda\.(\d+)\.(.+)\.lora_([ab])$")
                       .items() if j < coda)


def _loop_visit_bytes(cfg: ModelConfig) -> int:
    """GPU bytes of the Gated DeltaNet parameters of a looped model's layer visits (model.qwen3_5 _gdn_and_loop): with a
    loop adapter, the convolution weights, A_log, dt_bias and norm weight (FP32) of every visit (each Gated DeltaNet
    layer once and the core's in each extra pass) are stacked once more."""
    t, lp = cfg.text, cfg.text.loop
    visits = len(t.linear_layers) + (lp.passes - 1) * sum(lp.core_start <= i < lp.core_end for i in t.linear_layers)
    return visits * (t.conv_dim * t.conv_kernel + 2 * t.gdn_v_heads + t.gdn_v_dim) * 4 if t.linear_layers else 0


LORA_TABLE_BYTES = 22 * 2**20
"""GPU bytes of the LoRA runtime beside its adapters on each GPU (its slot tables and workspaces,
lora_runtime.LoraRuntime.nbytes): 21.2 MiB measured on Qwen3.8-27B NVFP4 (256 hooked projections) and 17.7 MiB on
Qwen4-35B-A3B NVFP4 (492), on one GPU."""


def lora_problems(model: str | Path, adapters: list[str]) -> list[str]:
    """Why the start would refuse the LoRA adapters at the paths adapters (--lora-modules) for the model folder model,
    from their headers as the start checks them (seventy.lora.plan): one line per adapter that cannot run."""
    from . import families, lora

    raw = families.folder_config(Path(model)) or {}
    problem = lora.runtime_problem(families.for_raw(raw))
    if problem:
        return [problem]
    out = []
    for path in adapters:
        try:
            lora.plan(path, families.for_raw(raw), raw)
        except (lora.AdapterRefused, OSError, ValueError, KeyError) as e:
            out.append(f"the adapter {Path(path).name} cannot run with this model: {e}")
    return out


def lora_sizes(model: str | Path, adapters: list[str]) -> list[int]:
    """GPU bytes of each LoRA adapter at the paths adapters (--lora-modules) on a GPU that holds all of it, as the
    start places it (seventy.lora.gpu_bytes); 0 for an adapter that cannot run (lora_problems names it)."""
    from . import families, lora

    raw = families.folder_config(Path(model)) or {}
    out = []
    for path in adapters:
        try:
            out.append(lora.gpu_bytes(path, families.for_raw(raw), raw))
        except (lora.AdapterRefused, OSError, ValueError, KeyError):
            out.append(0)
    return out


def lora_adapter_bytes(model: str | Path, adapters: list[str], budget: int | None = None) -> int:
    """GPU bytes that the LoRA adapters at the paths adapters (--lora-modules) take on each GPU (lora_sizes), counted
    whole on every GPU, as loop_adapter_bytes counts (with tensor parallel a GPU holds a part of some of them), and
    LORA_TABLE_BYTES; 0 without adapters and budget. budget (--lora-memory in bytes): the GPU bytes that the start
    keeps for the adapters, whole (the adapters that do not fit wait in host memory; adapters that load while the
    engine runs take the room that the others leave)."""
    if not adapters and budget is None:
        return 0
    return LORA_TABLE_BYTES + (sum(lora_sizes(model, adapters)) if budget is None else budget)


def lora_host_bytes(model: str | Path, adapters: list[str], budget: int | None, tp: int = 1,
                    cpu_layers: frozenset[int] = frozenset()) -> int:
    """Host bytes of the LoRA adapters at the paths adapters: with a budget (--lora-memory) every adapter keeps a
    pinned copy on each GPU's process (lora_runtime.LoraRuntime: the start places them from there, and moves take
    them again), counted whole for each of the tp GPUs as lora_adapter_bytes counts; 0 without a budget. Plus, for
    the MoE layers whose CPU computes the experts (cpu_layers, --expert-compute cpu), the copies of their routed-expert
    terms (lora.cpu_expert_bytes: each rank holds those of its own experts)."""
    pinned = sum(lora_sizes(model, adapters)) * tp if adapters and budget is not None else 0
    if not adapters or not cpu_layers:
        return pinned
    from . import families, lora

    raw = families.folder_config(Path(model)) or {}
    family = families.for_raw(raw)
    total = pinned
    for path in adapters:
        try:
            total += lora.cpu_expert_bytes(path, family, raw, cpu_layers)
        except (lora.AdapterRefused, OSError, ValueError, KeyError):
            continue
    return total


def loop_adapter_bytes(cfg: ModelConfig) -> int:
    """GPU bytes that a model's loop adapter (config.LoopSpec) adds on each rank, as model/loop.py loads it from any of
    its forms (config.LOOP_ADAPTER_FILES): the adapter (_loopus_bytes for a LoopUS adapter, _peft_loop_bytes for a
    PEFT adapter, else _workspace_loop_bytes) and the stacked Gated DeltaNet parameters of the layer visits
    (_loop_visit_bytes), from the shapes of its tensors (_adapter_shapes), counted whole on every rank."""
    lp = cfg.text.loop
    if lp is None:
        return 0
    from .config import loop_meta

    f = Path(lp.adapter)
    shapes = _adapter_shapes(f)
    if f.name == "loopus_adapter.pt":
        own = _loopus_bytes(lp, shapes)
    elif f.name == "adapter_model.safetensors":
        own = _peft_loop_bytes(cfg, shapes, loop_meta(f))
    else:
        own = _workspace_loop_bytes(cfg, shapes, loop_meta(f))
    return own + _loop_visit_bytes(cfg)


HOST_TABLE = ".ngram_embedding.shard_"
"""The name part of the tensors that stay in host memory: the n-gram embedding tables of Qwen4-Exp checkpoints."""


NGRAM_MODES = ("auto", "preload", "mapped", "stream")
"""How the GPUs reach the n-gram table of a Qwen4-Exp model (--ngram-table): preload copies it into pinned host
memory when the model loads; mapped reads the rows that a step needs from the mapped checkpoint file (the page
cache keeps them while memory is free); stream reads them from the file for each step and keeps none of them in
memory; auto preloads when the table takes at most NGRAM_PRELOAD_SHARE of the available host memory and the whole
host memory of the start with it leaves HOST_SPARE free, else maps (ngram_mode)."""
NGRAM_PRELOAD_SHARE = 0.5
HOST_SPARE = 4 << 30
"""Host memory that a start leaves free for the system and the engine's processes: the host-memory check of the
control panel's plan (panel.planner) and the choice of the n-gram table mode (ngram_mode)."""


def ngram_mode(setting: str | None, table_bytes: int, available: int | None = None, rest: int = 0) -> str:
    """The n-gram table mode (preload, mapped or stream) of setting (one of NGRAM_MODES; None: auto) for a table of
    table_bytes, with available bytes of host memory (default: available_host_bytes now). rest: the other host memory
    of the start (the experts in host memory and the engine's page-locked buffers, host_memory, and a host tier of
    the prefix cache set by hand). auto preloads when the table takes at most NGRAM_PRELOAD_SHARE of available and
    table_bytes + rest leave HOST_SPARE of it free, else maps (a mapped table takes no page-locked memory). The one
    rule of the engine's start check (engine._check_weights_fit), the plan of the control panel and its Models
    page."""
    setting = setting or "auto"
    if setting not in NGRAM_MODES:
        raise ValueError(f"the n-gram table mode must be one of {', '.join(NGRAM_MODES)}, not {setting}")
    if setting != "auto":
        return setting
    if available is None:
        available = available_host_bytes()
    fits = table_bytes + rest <= available - HOST_SPARE
    return "preload" if fits and table_bytes <= available * NGRAM_PRELOAD_SHARE else "mapped"


@per_folder_state
def host_table_bytes(path: str | Path) -> int:
    """Bytes of the tensors that stay in host memory (HOST_TABLE), from the headers of the checkpoint's files."""
    return _tensor_bytes(path, lambda name: HOST_TABLE in name)


PROMPT_LOGPROBS_CHUNK = 512
"""Most prompt tokens per step of all requests with prompt_logprobs together (engine.scheduler): every row of their
chunks gets FP32 logits over the whole vocabulary (about 1 MB per row for the Qwen3.8 vocabulary)."""


def host_logits_bytes(cfg: ModelConfig, max_num_seqs: int = 8, drafts: int = 0) -> int:
    """Bytes of the page-locked buffer of FP32 logits over the whole vocabulary that rank 0 keeps for the steps that
    need the logits of every row (model.qwen3_5 logits with host): a prompt step with prompt_logprobs
    (PROMPT_LOGPROBS_CHUNK rows and the last row of each other prompt of the step) and a verify step outside the CUDA
    graphs (each stream's token and its drafts). The engine's profile run makes it (513 rows with 8 streams); a later
    step can make it as large as the larger of the two. drafts: most drafts per stream of a step (draft_tokens)."""
    rows = max(PROMPT_LOGPROBS_CHUNK + max_num_seqs - 1, max_num_seqs * (1 + drafts))
    return rows * cfg.text.vocab_size * 4


ROW_INVARIANT_ROWS = 64
"""Most rows of one forward pass of a decode or verify step in the row-invariant mode (kernels.ROW_INVARIANT_ROWS):
a step of more rows runs as parts of at most this many rows (engine.step_parts)."""

HD_DECODE_ROWS = 512
"""Most query rows of a step that the decode path of seventy.ops.attention_hd covers (its DECODE_ROWS; here without
the kernel module, so that the control panel reads it without PyTorch)."""


def row_invariant_scope(max_num_seqs: int, tokens: int | None, block: int | None) -> str | None:
    """Why the row-invariant mode cannot cover an engine with these settings, or None: a verify step holds up to the
    drafter's block of rows per sequence, which the family's row-invariant attention covers up to `tokens`
    (Family.row_invariant_tokens; None: no limit). Any number of sequences is covered: a decode step of more than
    ROW_INVARIANT_ROWS rows runs in parts (engine.step_parts). max_num_seqs stays for the callers."""
    if block is not None and tokens is not None and block > tokens:
        return (f"the drafter verifies up to {block} tokens of a sequence in one step, and the model's "
                f"row-invariant attention covers {tokens}")
    return None


def draft_tokens(cfg: ModelConfig, draft_model: str | None, mtp_tokens: int | None = None) -> int:
    """Most drafts per stream of a verify step: for the MTP drafter (draft_model "mtp") mtp_tokens or the model's
    default (config.mtp_tokens_default); for a DFlash2 drafter its block less one, for a DSpark drafter its block
    (drafter_config); 0 without a drafter. UnreadableFile when its config cannot be read."""
    if not draft_model:
        return 0
    if draft_model == "mtp":
        from .config import mtp_tokens_default

        return mtp_tokens or mtp_tokens_default(cfg.architecture)
    try:
        raw = drafter_config(draft_model)
        _, block, _ = _drafter_block(raw)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise UnreadableFile(f"the drafter {draft_model} cannot be read ({type(e).__name__}: {e})") from e
    return block - 1 if drafter_method(raw) == "DFlash2" else block


def _host_embedding(name: str, dims: tuple[int, ...], kind: str) -> bool:
    """Whether a GGUF tensor is a block-quantized embedding table that the engine keeps in page-locked host memory
    (model.qwen3_5.load_embedding: rows of a multiple of 8 values, at most 8192), when the family does not keep its
    tables in FP16 on the GPUs (gguf_tables_on_gpu)."""
    return name == "token_embd.weight" and kind not in ("F32", "F16", "BF16") and dims[0] % 8 == 0 and dims[0] <= 8192


def gguf_host_embedding_bytes(path: str | Path) -> int:
    """Bytes of a GGUF model's embedding table in page-locked host memory (_host_embedding, as gguf_gpu_bytes counts
    it): 0 for safetensors checkpoints and for families that keep their tables in FP16 on the GPUs."""
    if _shard_files(Path(path)) or not any(Path(path).glob("*.gguf")):
        return 0
    from .gguf import header, model_files

    main, _ = model_files(path)
    if not main:
        return 0
    arch = header(main[0]).metadata.get("general.architecture")
    return gguf_host_embedding_of([(n, dims, kind) for f in main for n, dims, kind, _ in header(f).tensors], arch)


def gguf_host_embedding_of(tensors, arch: str | None) -> int:
    """gguf_host_embedding_bytes of the tensors (name, dims, type) of a GGUF model of an architecture."""
    from .gguf import BLOCKS

    if gguf_tables_on_gpu(arch):
        return 0
    fp16 = gguf_fp16_names(arch)
    total = 0
    for name, dims, kind in tensors:
        if _host_embedding(name, dims, kind) and not any(part in name for part in fp16):
            per, size = BLOCKS.get(kind, (1, 2))
            total += math.prod(dims) // per * size
    return total


class HostMemory(NamedTuple):
    """The page-locked host memory of an engine start besides the n-gram tables (host_table_bytes) and the prefix
    cache in host memory (host_memory)."""

    experts: int
    """The routed experts that --expert-offload keeps in host memory (offload_split, or a probe's measurement)."""
    embedding: int
    """A GGUF model's embedding table (gguf_host_embedding_bytes)."""
    logits: int
    """Rank 0's buffer of the logits of every row (host_logits_bytes)."""
    lora: int = 0
    """The pinned copies of the LoRA adapters with --lora-memory and the copies of their routed-expert terms in the
    layers that the CPU computes (lora_host_bytes)."""

    @property
    def buffers(self) -> int:
        """The bytes besides the experts: the embedding table and the logits buffer."""
        return self.embedding + self.logits

    @property
    def total(self) -> int:
        """All of it."""
        return self.experts + self.embedding + self.logits + self.lora


def host_memory(path: str | Path | None, cfg: ModelConfig, experts: int, max_num_seqs: int = 8, drafts: int = 0,
                embedding: int | None = None, lora: int = 0) -> HostMemory:
    """The page-locked host memory of a start of the model in path with experts bytes of routed experts in host
    memory, max_num_seqs streams and drafts drafts per stream and step (draft_tokens): the one rule of the engine's
    host-memory check and of the panel's host-memory figures. embedding: the bytes of gguf_host_embedding_bytes when
    the files are not there (the catalog fact host_embed). lora: lora_host_bytes."""
    if embedding is None:
        embedding = gguf_host_embedding_bytes(path) if path is not None else 0
    return HostMemory(experts, embedding, host_logits_bytes(cfg, max_num_seqs, drafts), lora)


def fp8_head_growth_of(meta: dict[str, tuple[str, tuple[int, ...], int]]) -> int:
    """The growth of an FP8 lm_head (E4M3 lm_head.weight with lm_head.weight_scale, as the FP8 groups of
    compressed-tensors mixed-precision checkpoints have it), from the dtype, shape and bytes of each tensor (name:
    tuple): the Qwen models keep the lm_head in FP16 (Checkpoint.linear_part), two bytes a value, without its
    scale."""
    weight, scale = meta.get("lm_head.weight"), meta.get("lm_head.weight_scale")
    if weight is None or scale is None or weight[0] != "F8_E4M3":
        return 0
    return weight[2] - scale[2]


def fp8_growth_of(sizes: dict[str, int]) -> int:
    """fp8_growth of the block-scaled FP8 weights that are not routed experts, from the bytes of each tensor (name:
    bytes): FP16 copies, two bytes a value, without their scales (routed experts: fp8_expert_growth_of)."""
    suffix = "_scale_inv"
    return sum(sizes.get(name[: -len(suffix)], 0) - b for name, b in sizes.items()
               if name.endswith(suffix) and not ROUTED_EXPERT.search(name))


def fp8_experts_stay() -> bool:
    """Whether the loader keeps FP8 routed experts in FP8 (moe.FP8_EXPERTS: SEVENTY_FP8_EXPERTS is not 0)."""
    return os.environ.get("SEVENTY_FP8_EXPERTS", "1") != "0"


def fp8_expert_scale_bytes(shape: tuple[int, ...], scale_shape: tuple[int, ...], block: bool) -> int | None:
    """GPU bytes of the scales of one FP8 routed expert module (weight [n, k]) as moe.Fp8Experts keeps them: block
    FP8 (block: weight_scale_inv [n / bn, k / bk]) one FP32 scale per (32-row tile, 64-k step); FP8 with a scale per
    row one FP32 factor per row of the 32-row tiles. None when the loader cannot keep the module in FP8
    (moe.fp8_experts: k or the k blocks not a multiple of 64, row blocks not a multiple of 32)."""
    n, k = shape
    tiles = -(-n // 32)
    if k % 64:
        return None
    if not block:
        return tiles * 32 * 4
    bn, bk = -(-n // scale_shape[0]), -(-k // scale_shape[1])
    if bk % 64 or bn % 32:
        return None
    return tiles * (k // 64) * 4


def fp8_expert_arrays_of(meta: dict[str, tuple[str, tuple[int, ...], int]]) -> dict[str, int]:
    """Bytes that the GPUs hold beyond the files for each FP8 routed expert tensor (name: growth), from (dtype, shape,
    bytes) of each tensor: with fp8_experts_stay, the values as stored and the scales as moe.Fp8Experts keeps them
    (fp8_expert_scale_bytes, less the stored scale); else, and for a module that cannot stay FP8, an FP16 copy (two
    bytes a value) without the scale. The FP8 weights are the E4M3 tensors of two dimensions with a weight_scale_inv
    (block FP8) or an F32 weight_scale (one per row or tensor)."""
    stay = fp8_experts_stay()
    out: dict[str, int] = {}
    for name, (dtype, shape, nbytes) in meta.items():
        if dtype != "F8_E4M3" or len(shape) != 2 or not name.endswith(".weight") or not ROUTED_EXPERT.search(name):
            continue
        base = name[: -len(".weight")]
        block = meta.get(f"{base}.weight_scale_inv")
        row = meta.get(f"{base}.weight_scale")
        scale_name = f"{base}.weight_scale_inv" if block is not None else f"{base}.weight_scale"
        scale = block if block is not None else row
        if scale is None or (block is None and scale[0] != "F32"):
            continue
        gpu = fp8_expert_scale_bytes(shape, scale[1], block is not None) if stay else None
        if gpu is None:
            out[name] = nbytes
            out[scale_name] = -scale[2]
        else:
            out[scale_name] = gpu - scale[2]
    return out


def fp8_expert_growth_of(meta: dict[str, tuple[str, tuple[int, ...], int]]) -> int:
    """fp8_growth of the FP8 routed experts (fp8_expert_arrays_of summed)."""
    return sum(fp8_expert_arrays_of(meta).values())


def mxfp8_stack_arrays_of(meta: dict[str, tuple[str, tuple[int, ...], int]]) -> dict[str, int]:
    """Bytes that the GPUs hold beyond the files for each tensor of stacked MXFP8 experts (name: growth), from (dtype,
    shape, bytes) of each tensor (name: tuple): an F8_E4M3 tensor of three dimensions with a U8 <name>_scale and no
    <name>_amax (the MXFP8 expert layers of Inkling 2 Mini). The engine keeps these experts in FP16, at two bytes a
    value, and not their scales (moe.Inkling2MoE)."""
    out: dict[str, int] = {}
    for name, (dtype, shape, nbytes) in meta.items():
        scale = meta.get(f"{name}_scale")
        if dtype == "F8_E4M3" and len(shape) == 3 and scale and scale[0] == "U8" and f"{name}_amax" not in meta:
            out[name] = nbytes
            out[f"{name}_scale"] = -scale[2]
    return out


def mxfp8_stack_growth_of(meta: dict[str, tuple[str, tuple[int, ...], int]]) -> int:
    """mxfp8_stack_arrays_of summed."""
    return sum(mxfp8_stack_arrays_of(meta).values())


def routed_growth(path: str | Path) -> dict[str, int]:
    """Bytes that the GPUs hold beyond the files for each routed expert tensor of a safetensors checkpoint (name:
    growth; fp8_expert_arrays_of and mxfp8_stack_arrays_of): the part of fp8_growth that moves with the experts under
    --expert-offload. Empty for a GGUF folder."""
    meta: dict[str, tuple[str, tuple[int, ...], int]] = {}
    for f in _shard_files(Path(path)):
        meta.update({name: (dtype, dims, nbytes) for name, dtype, dims, nbytes in shard_header(f, _shard_meta)})
    return {**fp8_expert_arrays_of(meta), **mxfp8_stack_arrays_of(meta)}


def qscale_growth_of(meta: dict[str, tuple[str, tuple[int, ...], int]], fp8: bool | None = None) -> int:
    """Bytes that the GPUs hold beyond the files (negative: less) for the BF16 weights of Mistral's format that have an
    FP8 scale tensor (<name>.qscale_weight, FP32 per 32 values; Mistral 5 Nano's attention, indexer, shared experts,
    dense FFN layers and MTP projections), from (dtype, shape, bytes) of each tensor (name: tuple): the engine keeps
    the masters in FP16 (two bytes a value, as stored) without the FP32 scales; with fp8 (default: SEVENTY_NANO_FP8=1,
    the option --nano-fp8) in FP8 E4M3 with an exponent byte per 32 values and an FP32 factor per output row
    (latent_moe block_linear)."""
    if fp8 is None:
        fp8 = os.environ.get("SEVENTY_NANO_FP8", "0") == "1"
    out = 0
    suffix = ".qscale_weight"
    for name, (_, _, nbytes) in meta.items():
        if not name.endswith(suffix):
            continue
        weight = meta.get(name[: -len(suffix)] + ".weight")
        if weight is None or weight[0] != "BF16" or len(weight[1]) != 2:
            continue
        values = weight[2] // 2
        out += (values + values // 32 + 4 * weight[1][0] - weight[2] - nbytes) if fp8 else -nbytes
    return out


@per_folder_state
def has_fp8_masters(path: str | Path) -> bool:
    """Whether a checkpoint folder holds BF16 weights with an FP8 scale tensor of Mistral's format (the weights that
    --nano-fp8 rounds to FP8: qscale_growth_of). False for a GGUF folder."""
    meta = _header_meta(path, lambda name: name.endswith((".qscale_weight", ".weight")))
    suffix = ".qscale_weight"
    for name in meta:
        if name.endswith(suffix):
            weight = meta.get(name[: -len(suffix)] + ".weight")
            if weight is not None and weight[0] == "BF16" and len(weight[1]) == 2:
                return True
    return False


@per_folder_state
def has_mxfp8_values(path: str | Path) -> bool:
    """Whether a checkpoint folder holds linear modules of MXFP8 values: a two-dimensional FP8 E4M3 weight with a U8
    power-of-two scale per 32 columns (Checkpoint.kind "mxfp8" without master weights), which --mxfp8-rows changes
    to one scale per row. False for a GGUF folder."""
    meta = _header_meta(path, lambda name: name.endswith((".weight", ".weight_scale")))
    suffix = ".weight_scale"
    for name, (dtype, _, _) in meta.items():
        if name.endswith(suffix) and dtype == "U8":
            weight = meta.get(name[: -len(suffix)] + ".weight")
            if weight is not None and weight[0] == "F8_E4M3" and len(weight[1]) == 2:
                return True
    return False


@per_folder_state
def nano_fp8_change(path: str | Path) -> int:
    """Bytes that --nano-fp8 adds to the GPUs (negative: it saves them) against the default 16-bit masters, for all
    GPUs together (qscale_growth_of with and without fp8)."""
    meta = _header_meta(path, lambda name: name.endswith((".qscale_weight", ".weight")))
    return qscale_growth_of(meta, fp8=True) - qscale_growth_of(meta, fp8=False)


Q8_BLOCK_BYTES = 34
"""Bytes of a Q8_0 block of 32 values (an FP16 scale and 32 int8 values): the form of a dense FP16 weight with
--dense-q8 (layers.Linear._q8), against 64 bytes in FP16."""


@per_folder_state
def _dense_q8_bytes(path: str | Path, keep: tuple[str, ...], whole: tuple[str, ...], skip: tuple[str, ...]
                    ) -> tuple[int, int]:
    """(bytes that --dense-q8 frees in the weights split over the GPUs, bytes it frees in those that every GPU keeps
    whole) of the safetensors files of path (none in a GGUF folder): each 2-D BF16 or F16 weight [n, k] with n a
    multiple of 32 and k of 64 (the shapes that layers.Linear._q8 takes) keeps 34 instead of 64 bytes per 32 values,
    except the weights whose names start with skip or that a pattern of keep finds; whole: the patterns of the weights
    that every GPU keeps whole."""
    keep_re = [re.compile(p) for p in keep]
    whole_re = [re.compile(p) for p in whole]
    split = full = 0
    for name, (dtype, shape, _) in _header_meta(path).items():
        if dtype not in ("BF16", "F16") or len(shape) != 2 or not name.endswith(".weight"):
            continue
        n, k = shape
        if n % 32 or k % 64 or name.startswith(skip) or ROUTED_EXPERT.search(name) is not None:
            continue
        if any(p.search(name) for p in keep_re):
            continue
        saved = n * k * 2 - n * (k // 32) * Q8_BLOCK_BYTES
        if any(p.search(name) for p in whole_re):
            full += saved
        else:
            split += saved
    return split, full


def dense_q8_change(path: str | Path, cfg: ModelConfig, tp: int = 1, mtp: bool = False) -> int:
    """Bytes that --dense-q8 adds to each of tp GPUs (negative: it frees them): the dense BF16 and F16 weights that
    the GPUs keep as Q8_0 blocks (_dense_q8_bytes), without the routed experts, the vision tower, the MTP layer
    without the MTP drafter (mtp) and the weights of Family.dense_q8_keep; the weights of Family.dense_q8_whole on
    every GPU, the others split over the GPUs. 0 for a family without the term (Family.dense_q8_keep None)."""
    from . import families

    fam = families.of(cfg)
    if fam.dense_q8_keep is None:
        return 0
    skip = tuple(fam.vision_prefixes) + (() if mtp else tuple(fam.mtp_prefixes))
    split, full = _dense_q8_bytes(path, tuple(fam.dense_q8_keep), tuple(fam.dense_q8_whole(cfg)), skip)
    return -(split // tp + full)


CSF_FIXED = ".weight_scale.nvfp4_csf_fixed"
"""The suffix of the CSF code of a module's NVFP4 block scales (checkpoint.csf_decode); the exceptions are in
.weight_scale.nvfp4_csf_exceptions."""


def vision_fp16_growth_of(meta: dict[str, tuple[str, tuple[int, ...], int]]) -> int:
    """Bytes that the GPUs hold beyond the files for the quantized weights of a vision tower (names that start with
    a family's vision_prefixes), from (dtype, shape, bytes) of each tensor (name: tuple): the towers keep their
    weights in FP16 (model.vision._weight dequantizes NVFP4, FP8 and MXFP8), two bytes a value, and not their scales
    (weight_scale, weight_scale_2, input_scale): an F8_E4M3 weight holds a value per byte, a U8 weight with an
    F8_E4M3 weight_scale (NVFP4) two values per byte. Block-scaled FP8 weights (weight_scale_inv) count in
    fp8_growth_of. Qwen3.8 Flash-Next FP4: 545 MiB more than its 312 MiB of tower in the files."""
    from . import families

    prefixes = tuple(sorted({p for f in families.families() for p in f.vision_prefixes}))
    out = 0
    for name, (dtype, shape, nbytes) in meta.items():
        if not name.startswith(prefixes) or not name.endswith(".weight") or len(shape) != 2 \
                or f"{name}_scale_inv" in meta:
            continue
        module = name[: -len(".weight")]
        scale = meta.get(f"{module}.weight_scale")
        if dtype == "F8_E4M3":
            values = math.prod(shape)
        elif dtype == "U8" and scale is not None and scale[0] == "F8_E4M3":
            values = 2 * math.prod(shape)
        else:
            continue
        scales = sum(meta[s][2] for s in (f"{module}.weight_scale", f"{module}.weight_scale_2", f"{module}.input_scale")
                     if s in meta)
        out += 2 * values - nbytes - scales
    return out


def csf_growth_of(meta: dict[str, tuple[str, tuple[int, ...], int]]) -> int:
    """Bytes that the GPUs hold beyond the files for NVFP4 block scales in the CSF code of ModelOpt checkpoints, from
    (dtype, shape, bytes) of each tensor (name: tuple): the loader decodes them to one FP8 E4M3 byte per 16 values
    (checkpoint.csf_decode) of the U8 weight [rows, values / 2]. Qwen3.8 Flash-Next FP4: 3,417.8 MiB more than the
    3,782.2 MiB of code of its routed experts."""
    out = 0
    for name, (_, _, nbytes) in meta.items():
        if not name.endswith(CSF_FIXED):
            continue
        module = name[: -len(CSF_FIXED)]
        weight = meta.get(f"{module}.weight")
        if weight is None or len(weight[1]) != 2:
            continue
        exceptions = meta.get(f"{module}.weight_scale.nvfp4_csf_exceptions")
        out += weight[1][0] * weight[1][1] * 2 // 16 - nbytes - (exceptions[2] if exceptions else 0)
    return out


def expert_factor_bytes_of(meta: dict[str, tuple[str, tuple[int, ...], int]]) -> int:
    """GPU bytes of the FP32 row factors of a checkpoint's NVFP4 and MXFP4 routed experts (moe.ExpertStack.alpha: one
    per output row of each expert's projection), which the files do not hold (they keep one global scale per
    projection, or none), from (dtype, shape, bytes) of each tensor (name: tuple): the routed expert weights packed
    two values per U8 byte. They stay on the GPUs for the offloaded experts too: Qwen4-35B-A3B NVFP4 126 MB, Mistral 5
    Nano 279 MB (measured)."""
    out = 0
    for name, (dtype, shape, _) in meta.items():
        if dtype == "U8" and len(shape) in (2, 3) and name.endswith(("weight", "weight_packed", "_proj")) and \
                ROUTED_EXPERT.search(name):
            out += 4 * shape[-2] * (shape[0] if len(shape) == 3 else 1)
    return out


@per_folder_state
def pool_factor_bytes(path: str | Path, layers: frozenset[int]) -> int:
    """GPU bytes on all ranks together of the second copy of the FP32 row factors that the GPU expert pool of each
    of layers keeps (--expert-compute cpu with the GPU expert cache: moe.MoE._nvfp4_to_cpu gives
    expert_pool.Gated the row factors of all the layer's experts, divided by 2^7, beside the stacks' own factors, which
    the prompt steps read): expert_factor_bytes_of of the routed experts of layers, without the MTP layer's. Mistral's
    checkpoint of Mistral 5 Nano with the pool in all 28 MoE layers: 278,921,216 bytes. 0 for a GGUF folder (its
    pools keep no row factors)."""
    from . import families
    from .config import is_gguf_folder

    if not layers or is_gguf_folder(path):
        return 0
    mtp = tuple(sorted({"mtp.", *(p for f in families.families() for p in f.mtp_prefixes)}))

    def chosen(name: str) -> bool:
        layer = LAYER_NUMBER.search(name)
        return (layer is not None and int(layer.group(1)) in layers and ROUTED_EXPERT.search(name) is not None
                and not name.startswith(mtp))

    return expert_factor_bytes_of(_header_meta(path, chosen))


def expert_pool(cfg: ModelConfig) -> int:
    """GPU slots per MoE layer and GPU for offloaded experts (the expert cache, seventy/model/moe.py), out of the GPU
    share of --expert-offload: SEVENTY_EXPERT_POOL, else the model's count in its family
    (families.Family.model_expert_pool: 16 for Mistral 5 Nano, Inkling 2, MiniCPM5 and the Qwen mixture-of-experts
    models, else 8), the number that the engine's workers set (moe.EXPERT_POOL)."""
    if os.environ.get("SEVENTY_EXPERT_POOL"):
        return int(os.environ["SEVENTY_EXPERT_POOL"])
    from . import families

    return families.of(cfg).model_expert_pool(cfg)


CPU_EXPERT_POOL = os.environ.get("SEVENTY_CPU_EXPERT_POOL", "all")
"""GPU expert pool slots per MoE layer with --expert-compute cpu (SEVENTY_CPU_EXPERT_POOL; seventy/ops/expert_pool.py):
"all" (the default: the whole GPU share of the experts), a number (taken from that share; the rest stay resident on
the GPU with its own kernels), or "off" (no pool: the whole share stays resident)."""


CPU_POOL_SPARE = 4 << 30
"""Host memory that the GPU expert pool leaves free: a start (engine._check_weights_fit) and a plan of the control
panel (panel.planner.plan) turn the pool off when the experts in host memory with the copies of the pool's experts,
the n-gram tables and the engine's buffers take more than the available host memory less this, and fit without
the copies."""


def cpu_pool_off() -> None:
    """Turn the GPU expert pool off in this process and in the worker processes that it starts (CPU_EXPERT_POOL and
    SEVENTY_CPU_EXPERT_POOL "off")."""
    global CPU_EXPERT_POOL
    CPU_EXPERT_POOL = "off"
    os.environ["SEVENTY_CPU_EXPERT_POOL"] = "off"


def cpu_expert_pool(gpu_share: int) -> int:
    """The pool slots (CPU_EXPERT_POOL) of a MoE layer whose GPU share with --expert-compute cpu is gpu_share
    experts. The CPU store holds the offloaded experts and those of the slots."""
    if CPU_EXPERT_POOL == "off":
        return 0
    if CPU_EXPERT_POOL == "all":
        return max(0, gpu_share)
    return max(0, min(int(CPU_EXPERT_POOL), gpu_share))


def gpu_path_slots(experts: int, hosted: int, pool: int, beside_cpu: bool = False) -> int:
    """The GPU slots of the expert cache of a MoE layer on the GPU path (moe.MoE) with `hosted` of its `experts` (on
    one GPU) in host memory and the model's expert_pool slots `pool`: taken from the experts that stay on the GPU, at
    least one of them resident. beside_cpu: a layer that stays on the GPU path with --expert-compute cpu (its types are
    not CPU_EXPERT_TYPES) keeps `pool` slots at any share, also with all its experts in host memory: the slots that its
    GPU share does not hold take GPU memory of their own (gpu_path_growth). No slots without experts in host memory."""
    if not hosted:
        return 0
    return max(0, min(pool, experts - 1 if beside_cpu else experts - hosted - 1))


def gpu_path_growth(experts: int, hosted: int, pool: int, beside_cpu: bool = False) -> int:
    """The experts' worth of GPU memory beyond the GPU share (experts - hosted) of a layer on the GPU path: the slots
    of gpu_path_slots that the share does not hold (only beside_cpu)."""
    return max(0, gpu_path_slots(experts, hosted, pool, beside_cpu) - (experts - hosted))


def expert_host_share(cfg: ModelConfig, tp: int, offload: float, pool: int | None = None,
                      cpu: bool = False, beside_cpu: bool = False, copy: str | None = None) -> float:
    """The share of a MoE model's routed experts in host memory with --expert-offload offload: the offloaded ones
    and those that take turns in the GPU slots of the expert cache (pool slots, default expert_pool; beside_cpu: of a
    layer on the GPU path with --expert-compute cpu, gpu_path_slots), or with --expert-compute cpu (cpu) those of the
    GPU expert pool (cpu_expert_pool; with one host copy, copy or EXPERT_CACHE_COPY "single": CACHE_COPY_SPARES spare
    store slots instead)."""
    t = cfg.text
    per_gpu = max(1, t.num_experts // tp) if t.is_moe else 1
    hosted = round(per_gpu * offload)
    if hosted == 0:
        return 0.0
    if cpu:
        pool = cpu_expert_pool(per_gpu - hosted)
        if pool and (copy or EXPERT_CACHE_COPY) == "single":
            return min(per_gpu, hosted + CACHE_COPY_SPARES) / per_gpu
        return (hosted + pool) / per_gpu
    pool = gpu_path_slots(per_gpu, hosted, expert_pool(cfg) if pool is None else pool, beside_cpu)
    return min(per_gpu, hosted + pool) / per_gpu


def can_offload(cfg: ModelConfig, path: str | Path) -> bool:
    """Whether --expert-offload works for a checkpoint: a mixture-of-experts model of a family whose experts can stay
    in host memory (families.Family.expert_offload), with routed experts in any format that the loaders read: NVFP4,
    MXFP4 (repacked to NVFP4), FP8 (kept FP8), BF16 and FP16, MXFP8 (FP16 on the GPU), and GGUF blocks for the exact
    products or the int8 products (--gguf-int8), GGUF float types as FP16. path: the checkpoint (not read)."""
    from . import families

    return bool(cfg.text.is_moe and families.of(cfg).expert_offload)


EXPERT_DISK_AHEAD = os.environ.get("SEVENTY_EXPERT_DISK_AHEAD", "0") == "1"
"""Reads ahead of the expert disk tier (model/expert_disk.py AHEAD): each disk layer keeps at least top k experts in
its host cache."""

EXPERT_DISK_THREADS = int(os.environ.get("SEVENTY_EXPERT_DISK_THREADS", "16"))
"""Reads in parallel of the expert disk tier per rank (model/expert_disk.py; a disk reads faster with several
requests in flight), each with a read buffer of one expert array. 16 by default: MiniCPM5-15B-A2.5B Q4_K_M on one
V100 with half of the experts in host memory decodes faster with 16 than with 8, with all of the offloaded experts
on disk (2.58 against 2.49 tokens/s, +3.7 %) and with half of them (5.47 against 5.39 tokens/s, +1.5 %)."""


def disk_problem(cfg: ModelConfig, path: str | Path, offload: float, share: float, compute: str | None = None
                 ) -> str | None:
    """Why --expert-disk share cannot run with this model and options (the end of a sentence after "--expert-disk"),
    or None: a share from 0 to 1 of the experts that --expert-offload moves to host memory, of a GGUF build of a
    family with the disk tier (families.Family.expert_disk) whose routed experts load as stored (disk_refused_types).
    With --expert-compute cpu the CPU computes from the staging bank that the tier fills for each step, and a layer
    has no GPU expert pool (memory.CpuExpertLayers.pool does not apply)."""
    from . import families
    from .config import is_gguf_folder

    if share == 0:
        return None
    if not 0 < share <= 1:
        return f"is a share of the offloaded experts from 0 to 1, not {share:g}"
    if offload <= 0:
        return "keeps in the model files a share of the experts that --expert-offload moves off the GPUs: give " \
               "--expert-offload too"
    family = families.of(cfg)
    if not cfg.text.is_moe or not family.expert_disk:
        return (f"is not available for {family.title} models (the GGUF builds of the mixture-of-experts models of "
                f"{', '.join(expert_disk_families())} have it)")
    if not is_gguf_folder(path):
        nvfp4 = family.disk_nvfp4 and cfg.quant.method in ("nvfp4", "modelopt") and nvfp4_experts(path)
        mx = family.disk_mxfp4 and cfg.quant.method == "mxfp4"
        if not (nvfp4 or mx):
            what = ("GGUF builds and NVFP4 checkpoints" if family.disk_nvfp4 else
                    "GGUF builds and MXFP4 checkpoints" if family.disk_mxfp4 else "GGUF builds")
            return f"reads the experts from the model files of {what}: give one of them"
        if nvfp4_csf_scales(path):
            return "reads the E4M3 block scales of NVFP4 experts as stored; this checkpoint keeps them CSF-coded"
        return None
    refused = disk_refused_types(cfg, path)
    if refused:
        return (f"reads GGUF experts as stored, and the {' and '.join(refused)} experts of this build load converted: "
                "use --expert-offload without --expert-disk")
    return None


@per_folder_state
def nvfp4_experts(path: str | Path) -> bool:
    """Whether the routed experts of a safetensors checkpoint are NVFP4 (ModelOpt weight_scale_2 or
    compressed-tensors weight_global_scale tensors among them, or the _weight_amax tensors of stacked NVFP4 experts
    as Inkling 2 stores them, from the file headers)."""
    found = []

    def note(name: str) -> bool:
        if ROUTED_EXPERT.search(name) and name.endswith((".weight_scale_2", ".weight_global_scale", "_weight_amax")):
            found.append(name)
        return False

    _tensor_bytes(path, note)
    return bool(found)


@per_folder_state
def nvfp4_csf_scales(path: str | Path) -> bool:
    """Whether a safetensors checkpoint keeps NVFP4 block scales CSF-coded (weight_scale.nvfp4_csf_fixed tensors in
    its file headers), which the expert disk tier cannot read as stored."""
    found = []
    _tensor_bytes(path, lambda name: found.append(name) if name.endswith(".nvfp4_csf_fixed") else False)
    return bool(found)


def disk_refused_types(cfg: ModelConfig, path: str | Path) -> list[str]:
    """The GGUF types of the routed experts of a folder that the expert disk tier cannot read as stored for the
    model's family (families.Family.disk_refused_types), sorted; empty for a folder without GGUF model files."""
    from . import families

    return sorted(gguf_expert_types(path) & set(families.of(cfg).disk_refused_types))


def expert_disk_families() -> list[str]:
    """The titles of the families whose GGUF builds can keep experts in the model files (--expert-disk)."""
    from . import families

    return [f.display_name for f in families.families() if f.expert_disk]


@per_folder_state
def gguf_expert_types(path: str | Path) -> frozenset[str]:
    """The GGUF types of the routed expert weights (blk.N.*_exps.weight) of a folder's model files (gguf.model_files),
    without the MTP layer (blocks from block_count less nextn_predict_layers); empty for a folder without them."""
    from .gguf import header, model_files

    files = model_files(path)[0]
    if not files:
        return frozenset()
    meta = header(files[0]).metadata
    arch = meta.get("general.architecture")
    blocks = meta.get(f"{arch}.block_count")
    last = int(blocks) - int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0) if blocks is not None else None
    kinds = set()
    for f in files:
        for name, _, kind, _ in header(f).tensors:
            parts = name.split(".")
            if (parts[0] == "blk" and parts[1].isdigit() and "_exps" in parts[2] and parts[-1] == "weight"
                    and (last is None or int(parts[1]) < last)):
                kinds.add(kind)
    return frozenset(kinds)


def expert_disk_split(path: str | Path, cfg: ModelConfig, tp: int, offload: float, share: float,
                      pool: int | None = None, host: int | None = None) -> tuple[int, int, int]:
    """(host memory, of it the pinned staging bank, bytes left in the model files) of the offloaded experts of all
    ranks together with --expert-offload offload and --expert-disk share (model/expert_disk.py): each rank and layer
    keeps off - round(off x share) of its off offloaded experts (expert_host_share) in its host cache, and one staging
    bank per rank holds one layer's offloaded experts (the largest of each array over the layers, as
    prefill_bank_bytes counts a bank), plus a read buffer per read thread. The rest stays in the model files: it takes
    no more disk space. host: the bytes of all offloaded experts when the caller has them (default offload_split's).
    share 0: (host, 0, 0)."""
    if host is None:
        _, host = offload_split(path, cfg, tp, offload, pool)
    if share <= 0 or not host:
        return host, 0, 0
    hshare = expert_host_share(cfg, tp, offload, pool)
    per_gpu = max(1, cfg.text.num_experts // tp)
    off = round(per_gpu * hshare)
    kept = (off - round(off * share)) / off if off else 0.0
    if EXPERT_DISK_AHEAD and off:
        kept = max(kept, min(off, cfg.text.experts_per_token) / off)
    largest: dict[str, int] = {}
    for (_, array), nbytes in _bank_arrays(path, cfg).items():
        largest[array] = max(largest.get(array, 0), nbytes)
    staging = int(sum(largest.values()) * hshare)
    reads = tp * EXPERT_DISK_THREADS * (max(largest.values(), default=0) // max(1, cfg.text.num_experts) + 8192)
    cached = int(host * kept)
    return cached + staging + reads, staging, host - cached


def can_prefetch(cfg: ModelConfig, path: str | Path) -> bool:
    """Whether --expert-prefetch works for a checkpoint: experts that can stay in host memory (can_offload) in MoE
    layers of a family with the decode prefetch (families.Family.expert_prefetch)."""
    from . import families

    return can_offload(cfg, path) and families.of(cfg).expert_prefetch


CPU_EXPERT_FLAGS = ("avx2", "bmi2", "fma", "f16c")
"""The x86 features that the CPU expert kernels need (--expert-compute cpu: libseventy_cpu_avx2.so)."""


def cpu_flags() -> set[str]:
    """The x86 feature flags of this CPU (/proc/cpuinfo; empty when unknown)."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return set()
    line = next((ln for ln in text.splitlines() if ln.startswith("flags")), "")
    return set(line.split(":", 1)[-1].split())


def cpu_has_expert_kernels() -> bool:
    """Whether this CPU has the features of the CPU expert kernels (CPU_EXPERT_FLAGS)."""
    flags = cpu_flags()
    return all(f in flags for f in CPU_EXPERT_FLAGS)


def can_cpu_experts(cfg: ModelConfig, path: str | Path) -> bool:
    """Whether the CPU can compute the experts in host memory of a checkpoint in decode steps (--expert-compute cpu,
    with --expert-offload above 0, on any number of GPUs and a CPU with CPU_EXPERT_FLAGS): a model of a family that
    has it (families.Family.cpu_experts_model) as a GGUF build, or as an NVFP4 or MXFP4 checkpoint (cpu_expert_quant:
    the CPU reads the GPU's NVFP4 GEMM tiles, one host copy)."""
    from . import families

    return can_offload(cfg, path) and families.of(cfg).cpu_experts_model(cfg) and cpu_expert_format(cfg, path)


def cpu_expert_format(cfg: ModelConfig, path: str | Path) -> bool:
    """Whether the experts of a checkpoint are in a format whose host copy the CPU reads (--expert-compute cpu): a
    GGUF build, or a checkpoint of cpu_expert_quant."""
    from .config import is_gguf_folder

    return is_gguf_folder(path) or cpu_expert_quant(cfg)


def cpu_expert_quant(cfg: ModelConfig) -> bool:
    """Whether the CPU computes the experts of a safetensors checkpoint with this quantization from the GPU's own
    host copy: NVFP4 (compressed-tensors or ModelOpt), and MXFP4 (Mistral's checkpoint of Mistral 5 Nano), which the
    loader repacks to NVFP4 GEMM tiles (with one scale per 32 values: cpu_experts NVFP4G32)."""
    return cfg.quant.method in ("nvfp4", "modelopt", "mxfp4")


CPU_EXPERT_MODELS = ("GGUF builds of Mistral 5 Nano, Qwen4-35B-A3B, MiniCPM5 and Inkling 2, NVFP4 checkpoints of "
                     "Qwen4-35B-A3B and Inkling 2, and Mistral's checkpoint of Mistral 5 Nano")
"""The models whose experts in host memory the CPU computes (--expert-compute cpu; can_cpu_experts), for messages."""


def cpu_expert_families() -> list[str]:
    """The names of the families whose GGUF builds can compute their experts on the CPU (can_cpu_experts)."""
    from . import families

    return [f.display_name for f in families.families() if f.cpu_experts]


CPU_EXPERT_TYPES = ("IQ1_M", "IQ1_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S", "IQ3_XXS", "IQ4_NL", "IQ4_XS", "MXFP4",
                    "NVFP4", "Q2_0", "Q2_K", "Q3_K", "Q4_0", "Q4_1", "Q4_K", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0")
"""The GGUF types of routed experts that --expert-compute cpu computes on the CPU: every type of the exact GPU kernels
and NVFP4 (csrc/cpu/cpu_experts.cpp). The CPU reads the experts in the form that the GPU kernels read (Q4_K, Q5_K and
Q6_K as 32-row tiles, Q8_0, IQ4_NL and Q2_0 as planes: ops.kernels.GGUF_TILED, GGUF_PLANAR; NVFP4 as GEMM tiles), so
that prefill steps on the GPU read the CPU's copy in host memory."""
GPU_FORM_TYPES = {"Q4_KT": "Q4_K", "Q5_KT": "Q5_K", "Q6_KT": "Q6_K", "Q8_0P": "Q8_0", "Q6_KP": "Q6_K",
                  "IQ4_NLP": "IQ4_NL", "Q2_0P": "Q2_0", "NVFP4G": "NVFP4", "NVFP4G32": "NVFP4"}
"""The GGUF type of each form in which the GPU kernels keep experts (tiles, planes, NVFP4 GEMM tiles)."""


def cpu_expert_types_ok(*kinds: str) -> bool:
    """Whether --expert-compute cpu computes on the CPU a MoE layer whose routed experts have these GGUF types (for
    example up and down; a GPU form of GPU_FORM_TYPES counts as its GGUF type): all of them in CPU_EXPERT_TYPES. The
    engine keeps the other layers on the GPU path, with their expert_pool GPU slots."""
    return bool(kinds) and all(GPU_FORM_TYPES.get(k, k) in CPU_EXPERT_TYPES for k in kinds)


class CpuExpertLayers(NamedTuple):
    """The MoE layers of a GGUF build for --expert-compute cpu (cpu_expert_layers)."""

    cpu: frozenset[int]
    """The GGUF block numbers whose routed experts the CPU computes (cpu_expert_types_ok)."""
    moe: frozenset[int]
    """All GGUF block numbers with routed experts, without the MTP layer."""
    refused: tuple[str, ...]
    """The GGUF expert types (sorted) of the blocks that stay on the GPU path."""
    pool: frozenset[int] = frozenset()
    """The blocks of cpu with a GPU expert pool (the GPU expert cache: expert_cache_on, CPU_POOL_TYPES,
    CPU_EXPERT_POOL not "off" or 0; with the model's config only). A layer whose GPU share is empty (--expert-offload
    1) has no pool slots either way."""


EXPERT_CACHES = ("auto", "on", "off")
"""The values of --expert-cache (EXPERT_CACHE)."""

EXPERT_CACHE = os.environ.get("SEVENTY_EXPERT_CACHE", "auto")
"""--expert-cache (SEVENTY_EXPERT_CACHE in the engine's processes): whether the MoE layers that the CPU computes
(--expert-compute cpu) keep the GPU share of their experts as a GPU expert cache (ops.expert_pool: LRU slots that the
GPU computes with the CPU's numerics; the CPU store keeps a copy of each expert of the cache). "auto" (the default):
the family's default for the form of its experts (expert_cache_on); "on" and "off" for every family that has the
cache. Measured on 1 V100 with --expert-compute cpu, prompt tok/s with the cache against without at 2K / 32K / 128K /
240K tokens (3, 3, 2 and 1 samples) and decode of one stream: Mistral's Nano checkpoint (--expert-offload 0.6) +20.6
/ +34.6 / +39.1 / +13.5 %, decode +76..+110 %: on; Inkling 2 Mini UD-IQ2_XXS (0.5) -0.1 / -0.3 / -0.0 / +0.0 %
(within the ranges of the samples), decode +26..+58 %: on; Inkling 2 Mini NVFP4 (0.5) -0.1 / -0.1 / -0.4 / -0.3 %
(at 128K outside the ranges of the samples), decode +18..+37 %: off; Qwen4-35B-A3B NVFP4 (0.5) +1.0 / -0.6 / -0.6 /
+0.5 %, decode +63..+76 %: off; Qwen4-35B-A3B Q4_K_M (0.5) +0.6 / -1.0 / -0.8 / -0.1 %, decode +28..+58 %: off;
MiniCPM5 Q4_K_M (0.5) +3.6 / -1.1 / -0.1 / -0.2 %, decode +45..+67 %: off. The GGUF builds of Mistral 5 Nano: on."""


EXPERT_CACHE_COPIES = ("both", "single")
"""The values of --expert-cache-copy."""

EXPERT_CACHE_COPY = os.environ.get("SEVENTY_EXPERT_CACHE_COPY", "both")
"""--expert-cache-copy (SEVENTY_EXPERT_CACHE_COPY in the engine's processes): "both" (the default: the CPU store keeps
a copy of each expert of the GPU expert cache too) or "single" (one host copy: an expert that leaves the cache goes
back to the store, ops.expert_pool.ExpertPool single; every layer with a GPU expert cache)."""

CACHE_COPY_SPARES = 6
"""Spare store slots per layer with EXPERT_CACHE_COPY "single": an expert that leaves a GPU slot takes one until the
store slot of the expert that replaced it is free again (the fills in flight, ops.expert_pool.INFLIGHT, and the 2
layer calls before a store slot is free)."""


def set_expert_cache_copy(value: str) -> None:
    """Set the host copies of the GPU expert cache (EXPERT_CACHE_COPY) of this process and of the worker processes
    that it starts (SEVENTY_EXPERT_CACHE_COPY). A value that is not in EXPERT_CACHE_COPIES raises ValueError."""
    global EXPERT_CACHE_COPY
    if value not in EXPERT_CACHE_COPIES:
        raise ValueError(f"--expert-cache-copy is one of {', '.join(EXPERT_CACHE_COPIES)}, not {value!r}")
    EXPERT_CACHE_COPY = value
    os.environ["SEVENTY_EXPERT_CACHE_COPY"] = value


def set_expert_cache(value: str) -> None:
    """Set the GPU expert cache setting (EXPERT_CACHE) of this process and of the worker processes that it starts
    (SEVENTY_EXPERT_CACHE). A value that is not in EXPERT_CACHES raises ValueError."""
    global EXPERT_CACHE
    if value not in EXPERT_CACHES:
        raise ValueError(f"--expert-cache is one of {', '.join(EXPERT_CACHES)}, not {value!r}")
    EXPERT_CACHE = value
    os.environ["SEVENTY_EXPERT_CACHE"] = value


def expert_cache_on(family, nvfp4: bool, setting: str | None = None) -> bool:
    """Whether the MoE layers of a model of family (families.Family) that the CPU computes keep a GPU expert cache:
    the layers of NVFP4 GEMM tiles (nvfp4: NVFP4 and MXFP4 checkpoints), or of GGUF blocks. The family must have the
    cache for that form (Family.cpu_expert_pool_nvfp4, Family.cpu_expert_pool). setting (default EXPERT_CACHE): "on"
    and "off" decide; "auto" takes the family's default (Family.cpu_expert_pool_nvfp4_default,
    Family.cpu_expert_pool_default)."""
    setting = EXPERT_CACHE if setting is None else setting
    if not (family.cpu_expert_pool_nvfp4 if nvfp4 else family.cpu_expert_pool) or setting == "off":
        return False
    if setting == "on":
        return True
    return family.cpu_expert_pool_nvfp4_default if nvfp4 else family.cpu_expert_pool_default

CPU_POOL_TYPES = CPU_EXPERT_TYPES
"""The GGUF expert types whose form on the GPU the GPU expert pool reads (ops.expert_pool.POOL_TYPES: every form of
the CPU store)."""


@per_folder_state
def _routed_layers(path: str | Path) -> frozenset[int]:
    """The layer numbers of a safetensors checkpoint's routed expert tensors (ROUTED_EXPERT, without the MTP
    layer's), from the headers of its files."""
    layers: set[int] = set()

    def note(name: str) -> bool:
        layer = LAYER_NUMBER.search(name)
        if layer is not None and ROUTED_EXPERT.search(name) is not None and not name.startswith("mtp."):
            layers.add(int(layer.group(1)))
        return False

    _tensor_bytes(path, note)
    return frozenset(layers)


def cpu_expert_layers(path: str | Path, cfg: ModelConfig | None = None,
                      cache: str | None = None) -> CpuExpertLayers:
    """The MoE layers of a checkpoint whose routed experts the CPU computes with --expert-compute cpu. A GGUF folder:
    from the headers of its model files (gguf.model_files), blk.N.*_exps weights, without the MTP layer (blocks from
    block_count less nextn_predict_layers, or MTP files). An NVFP4 checkpoint (cfg's quantization nvfp4 or modelopt):
    every layer with routed experts (the CPU reads the GPU's NVFP4 GEMM tiles) less the layers whose experts are in
    another form (families.Family.gpu_path_expert_layers: Inkling 2 Mini's MXFP8 layers), and so for an MXFP4
    checkpoint (cpu_expert_quant). Empty for other checkpoints. The layers with a GPU expert cache (pool): the CPU
    layers when the cache is on for the family and the form of its experts (expert_cache_on with cache, default
    EXPERT_CACHE) and CPU_EXPERT_POOL is not "off"."""
    from .config import is_gguf_folder

    if not is_gguf_folder(path):
        if cfg is not None and cpu_expert_quant(cfg):
            from . import families

            layers = _routed_layers(path)
            family = families.of(cfg)
            cpu = layers - family.gpu_path_expert_layers(path)
            pooled = expert_cache_on(family, True, cache) and cpu_expert_pool(1)
            return CpuExpertLayers(cpu, layers, (), cpu if pooled else frozenset())
        return CpuExpertLayers(frozenset(), frozenset(), ())
    from .gguf import header, model_files

    files = model_files(path)[0]
    if not files:
        return CpuExpertLayers(frozenset(), frozenset(), ())
    meta = header(files[0]).metadata
    arch = meta.get("general.architecture")
    blocks = meta.get(f"{arch}.block_count")
    last = int(blocks) - int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0) if blocks is not None else None
    kinds: dict[int, set[str]] = {}
    for f in files:
        for name, _, kind, _ in header(f).tensors:
            parts = name.split(".")
            if parts[0] != "blk" or not parts[1].isdigit() or "_exps" not in parts[2] or parts[-1] != "weight":
                continue
            if last is None or int(parts[1]) < last:
                kinds.setdefault(int(parts[1]), set()).add(kind)
    cpu = frozenset(b for b, k in kinds.items() if cpu_expert_types_ok(*k))
    refused = sorted({k for b, ks in kinds.items() if b not in cpu for k in ks if k not in CPU_EXPERT_TYPES})
    pool = frozenset()
    if cfg is not None and cpu_expert_pool(1):
        from . import families

        family = families.of(cfg)
        if expert_cache_on(family, False, cache):
            pool = frozenset(b for b in cpu if all(k in CPU_POOL_TYPES for k in kinds[b]))
    return CpuExpertLayers(cpu, frozenset(kinds), tuple(refused), pool)


def cpu_experts_type_problem(path: str | Path) -> str | None:
    """Why --expert-compute cpu computes no MoE layer of a GGUF build (cpu_expert_layers; the end of a sentence after
    "--expert-compute cpu"), or None when it computes at least one."""
    layers = cpu_expert_layers(path)
    if not layers.moe or layers.cpu:
        return None
    return (f"computes no layer of this build: every MoE layer has experts of {', '.join(layers.refused)}, which "
            f"stay on the GPU path (the CPU computes the expert types {', '.join(CPU_EXPERT_TYPES)})")


def offload_split(path: str | Path, cfg: ModelConfig, tp: int, offload: float, pool: int | None = None,
                  cpu_layers: frozenset[int] = frozenset(),
                  pool_layers: frozenset[int] = frozenset(), copy: str | None = None) -> tuple[int, int]:
    """(bytes on the GPUs of all ranks together, bytes of experts in host memory) with --expert-offload offload: the
    GPUs keep the checkpoint less the offloaded share of the routed experts (round(experts per GPU x offload) of them,
    as moe.MoE and latent_moe.LatentMoE count them; GGUF rows padded as checkpoint_bytes counts them), plus the two
    prefill banks (prefill_bank_bytes) and the extra slots of layers that run more than once per token
    (loop_pool_bytes); host memory keeps the offloaded experts and copies of those that take turns in the GPU slots
    (expert_host_share with pool), with the rows of GGUF_PLANES padded as the GPU keeps them. cpu_layers: the layers
    whose experts the CPU computes (--expert-compute cpu, cpu_expert_layers), which have no GPU slots; pool_layers:
    those of them with a GPU expert pool (CpuExpertLayers.pool), whose host memory holds the experts of the pool too
    (cpu_expert_pool; with one host copy, copy or EXPERT_CACHE_COPY "single", spare store slots in their place), and
    whose pool keeps a second copy of the row factors of NVFP4 experts on the GPUs
    (pool_factor_bytes). The routed experts of the layers that keep them on the GPUs
    (families.Family.gpu_expert_layers) do not move. Tables that always stay in host memory (host_table_bytes) are
    not counted."""
    total = checkpoint_bytes(path)
    if offload <= 0 or not cfg.text.is_moe:
        return total, 0
    from . import families

    family = families.of(cfg)
    kept = family.gpu_expert_layers(path)
    routed = routed_expert_bytes(path, kept)
    on_cpu = routed_expert_bytes(path, kept, cpu_layers) if cpu_layers else 0
    on_pool = routed_expert_bytes(path, kept, pool_layers & cpu_layers) if pool_layers else 0
    padding = sum(_bank_arrays(path, cfg, padding=True).values())
    banks = prefill_bank_bytes(path, cfg, tp, offload, pool, cpu_layers) if family.prefill_banks else 0
    return offload_terms(cfg, tp, offload, total, routed, padding, banks,
                         loop_pool_bytes(path, cfg, tp, offload, cpu_layers), pool, on_cpu, on_pool,
                         pool_factor_bytes(path, pool_layers & cpu_layers), copy)


def offload_terms(cfg: ModelConfig, tp: int, offload: float, total: int, routed: int, padding: int, banks: int,
                  loop_pool: int, pool: int | None = None, on_cpu: int = 0, on_pool: int = 0,
                  pool_factors: int = 0, copy: str | None = None) -> tuple[int, int]:
    """offload_split from the sizes: total (checkpoint_bytes), routed (routed_expert_bytes of the experts that can
    move), padding (the bytes that the GPU layout adds to their GGUF blocks: _bank_arrays with padding), banks
    (prefill_bank_bytes, 0 for a family without prefill banks), loop_pool (loop_pool_bytes), on_cpu (the routed
    bytes of the layers whose experts the CPU computes), on_pool (those of them with a GPU expert pool, whose
    host memory holds the experts of the pool too: cpu_expert_pool; copy as expert_host_share's) and pool_factors
    (pool_factor_bytes of those layers). The GPUs keep total less round(experts per GPU x offload) of the experts of
    each GPU, and with CPU layers (on_cpu) the slots of the other layers that their GPU share does not hold
    (gpu_path_growth), and with pool slots (a GPU share that is not empty) the pools' copy of the row factors
    (pool_factors); host memory keeps the share of expert_host_share. The rule of offload_split and of the catalog
    rows (models.fit_tokens, with the catalog facts)."""
    grown = routed + padding
    beside = on_cpu > 0
    host = int((grown - on_cpu) * expert_host_share(cfg, tp, offload, pool, beside_cpu=beside)
               + (on_cpu - on_pool) * expert_host_share(cfg, tp, offload, 0)
               + on_pool * expert_host_share(cfg, tp, offload, cpu=True, copy=copy))
    per_gpu = max(1, cfg.text.num_experts // tp)
    hosted = round(per_gpu * offload)
    moved = int(grown * hosted / per_gpu)
    growth = gpu_path_growth(per_gpu, hosted, expert_pool(cfg) if pool is None else pool, beside)
    if growth:
        moved -= int((grown - on_cpu) * growth / per_gpu)
    tables = cfg.text.num_layers * OFFLOAD_TABLE_BYTES if hosted else 0
    factors = pool_factors if on_pool and hosted and cpu_expert_pool(per_gpu - hosted) else 0
    return total - moved + banks + loop_pool + tables + factors, host


OFFLOAD_TABLE_BYTES = 32 << 10
"""GPU bytes per MoE layer with experts in host memory beside its experts: the pointer table of each projection's
experts, the expert cache's index arrays and its slot state (moe.expert_table, moe.ExpertCache), and its share of the
GGUF kernels' permutation tables (kernels._iq_perm). A load census of Mistral 5 Nano UD-IQ2_XXS on one GPU (28 MoE
layers, --expert-offload 0.95) measured 0.75 MiB of them."""


BANK_PLACEHOLDER = 16
"""Bytes per expert of the placeholder array that a projection in GGUF blocks has beside its blocks in host memory
(moe.MoE._offload_gguf, moe.Inkling2MoE._host_gguf)."""


EXPERT_INDEX = re.compile(r"(^|\.)experts\.\d+\.")
"""The expert number in the name of a per-expert tensor (experts.E.)."""


GGUF_PLANES = ("Q6_K", "Q8_0", "IQ4_NL", "Q2_0")
"""GGUF types that the GPU keeps in planes, each row padded to a multiple of 16 bytes (ops.kernels.GGUF_PLANAR). Q6_K
loads as 32-row tiles of its own size instead when its rows fill the tiles (ops.kernels.GGUF_TILED)."""


def gguf_stack_bytes(kind: str, dims: tuple[int, ...]) -> int:
    """Bytes on the GPU of a GGUF tensor of routed experts (dims fastest first: row length, rows, experts) of a block
    type: its blocks, with the rows padded to 16 bytes for GGUF_PLANES."""
    from .gguf import BLOCKS

    per, size = BLOCKS[kind]
    row = dims[0] // per * size
    rows = math.prod(dims[1:])
    if kind in GGUF_PLANES and not (kind == "Q6_K" and len(dims) > 1 and dims[1] % 32 == 0):
        row = -(-row // 16) * 16
    return row * rows


@per_folder_state
def _bank_arrays(path: str | Path, cfg: ModelConfig, padding: bool = False) -> dict[tuple[int, str], int]:
    """{(layer, array): bytes} of the routed experts of the layers whose experts can move to host memory, as the host
    arrays of moe.PrefillStage hold them for all experts: an NVFP4 projection has its 4-bit values (32 of 36 bytes of
    a GGUF NVFP4 block) and its scales (decoded from a CSF code: one byte per 16 values, csf_growth_of), another
    GGUF projection its blocks as the GPU keeps them (gguf_gpu_stack_bytes) and BANK_PLACEHOLDER bytes per expert.
    The names of a safetensors checkpoint give the arrays (experts.E. of per-expert tensors summed), with the bytes
    that the GPU keeps (routed_growth: FP8 scales as the FP8 kernel reads them, MXFP8 stacks in FP16). Not the MTP
    layer, not the layers of families.Family.gpu_expert_layers. padding: only the bytes that the GPU layout adds
    to the stored ones (negative: fewer)."""
    from . import families
    from .config import is_gguf_folder

    kept = families.of(cfg).gpu_expert_layers(path)
    count = cfg.text.num_layers
    out: dict[tuple[int, str], int] = {}

    def add(layer: int, array: str, nbytes: int) -> None:
        if layer < count and layer not in kept:
            out[layer, array] = out.get((layer, array), 0) + nbytes

    if is_gguf_folder(path):
        from .gguf import header, model_files

        tensors = [t for f in model_files(path)[0] for t in header(f).tensors]
        return gguf_bank_arrays(tensors, cfg, kept, padding)
    growth = routed_growth(path)
    sizes: dict[str, int] = {}
    for f in _shard_files(Path(path)):
        sizes.update(shard_header(f))
    for name, nbytes in sizes.items():
        layer = LAYER_NUMBER.search(name)
        if layer is None or name.startswith("mtp.") or ROUTED_EXPERT.search(name) is None or ".nvfp4_csf_" in name:
            continue
        array = EXPERT_INDEX.sub(r"\1experts.", name[layer.end():])
        add(int(layer.group(1)), array, growth.get(name, 0) + (0 if padding else nbytes))
        if not padding and name.endswith(".weight") and f"{name[:-len('.weight')]}{CSF_FIXED}" in sizes:
            add(int(layer.group(1)), f"{array}_scale", nbytes // 8)
    return out


def gguf_bank_arrays(tensors, cfg: ModelConfig, kept: frozenset[int] = frozenset(),
                     padding: bool = False) -> dict[tuple[int, str], int]:
    """_bank_arrays of the tensors (name, dims, type, bytes) of a GGUF model's files; kept: the layers whose experts
    stay on the GPUs. In a family with Family.gguf_float_layers_whole, all projections of a layer with a float-type
    expert tensor count as FP16 stacks (two bytes a value), as moe.MoE._load_gguf_float loads them."""
    from . import families
    from .gguf import FLOAT_TYPES

    out: dict[tuple[int, str], int] = {}

    def add(layer: int, array: str, nbytes: int) -> None:
        if layer < cfg.text.num_layers and layer not in kept:
            out[layer, array] = out.get((layer, array), 0) + nbytes

    def expert_parts(name: str) -> list[str] | None:
        parts = name.split(".")
        ok = len(parts) == 4 and parts[0] == "blk" and parts[2].endswith("_exps") and parts[3] == "weight"
        return parts if ok else None

    whole: set[int] = set()
    if families.of(cfg).gguf_float_layers_whole:
        whole = {int(name.split(".")[1]) for name, _, kind, _ in tensors if expert_parts(name) and kind in FLOAT_TYPES}
    for name, dims, kind, nbytes in tensors:
        parts = expert_parts(name)
        if parts is None:
            continue
        layer = int(parts[1])
        if layer in whole:
            kind = "F16"
        if padding:
            add(layer, parts[2], gguf_gpu_stack_bytes(kind, dims) - nbytes if kind != "NVFP4" else 0)
        elif kind == "NVFP4":
            add(layer, parts[2], nbytes * 32 // 36)
            add(layer, parts[2] + ".scales", nbytes - nbytes * 32 // 36)
        else:
            add(layer, parts[2], gguf_gpu_stack_bytes(kind, dims))
            add(layer, parts[2] + ".placeholder", BANK_PLACEHOLDER * cfg.text.num_experts)
    return out


def gguf_gpu_stack_bytes(kind: str, dims: tuple[int, ...]) -> int:
    """Bytes on the GPU of a GGUF tensor of routed experts (gguf_stack_bytes), with a float type (gguf.FLOAT_TYPES) at
    two bytes a value: the loaders keep float experts as FP16 values."""
    from .gguf import FLOAT_TYPES

    return 2 * math.prod(dims) if kind in FLOAT_TYPES else gguf_stack_bytes(kind, dims)


def bank_arrays(path: str | Path, cfg: ModelConfig) -> dict[str, dict[str, int]]:
    """_bank_arrays as {layer: {array: bytes}} with the layer as text (seventy.probe stores it in its JSON)."""
    out: dict[str, dict[str, int]] = {}
    for (layer, array), nbytes in _bank_arrays(path, cfg).items():
        out.setdefault(str(layer), {})[array] = nbytes
    return out


def prefill_bank_bytes(path: str | Path, cfg: ModelConfig, tp: int, offload: float, pool: int | None = None,
                       cpu_layers: frozenset[int] = frozenset()) -> int:
    """Bytes on the GPUs of all ranks together of the two banks of moe.PrefillStage with --expert-offload offload:
    each bank has an array for each host array of a layer, as large as the largest of that array over the layers
    whose experts move (_bank_arrays), each layer with its share of experts in host memory (expert_host_share with
    pool slots, gpu_path_slots beside cpu_layers; none in cpu_layers, the layers whose experts the CPU computes).
    Each of those layers also has four pointer tables per bank (8 bytes per expert of the rank). The allocator gives
    each array blocks of 512 bytes."""
    shares = {False: expert_host_share(cfg, tp, offload, pool, beside_cpu=bool(cpu_layers)),
              True: expert_host_share(cfg, tp, offload, 0)}
    largest: dict[str, float] = {}
    layers = set()
    for (layer, array), nbytes in _bank_arrays(path, cfg).items():
        largest[array] = max(largest.get(array, 0.0), nbytes * shares[layer in cpu_layers])
        layers.add(layer)
    if not (shares[False] or shares[True]):
        return 0
    return _banks_of(largest, len(layers), cfg, tp)


def _banks_of(largest: dict[str, float], layers: int, cfg: ModelConfig, tp: int) -> int:
    """prefill_bank_bytes of the host bytes of each bank array (all experts of the layer with the largest one, times
    the share in host memory) and the count of layers whose experts move."""
    if not largest:
        return 0
    block = lambda nbytes: -(-int(nbytes) // 512) * 512
    tables = layers * 2 * 4 * block(8 * max(1, cfg.text.num_experts // tp))
    return tp * (2 * sum(block(nbytes / tp) for nbytes in largest.values()) + tables)


def bank_layer_bytes(arrays: dict[tuple[int, str], int]) -> dict[str, int]:
    """{array: bytes} of the largest layer of each host array of moe.PrefillStage, from _bank_arrays or
    gguf_bank_arrays (all experts): the catalog fact bank_arrays, from which catalog_bank_bytes sizes the prefill banks
    of a build that is not on the machine."""
    out: dict[str, int] = {}
    for (_, array), nbytes in arrays.items():
        out[array] = max(out.get(array, 0), nbytes)
    return out


def catalog_bank_bytes(arrays: dict[str, int], cfg: ModelConfig, tp: int, offload: float) -> int:
    """prefill_bank_bytes of a build from its catalog fact bank_arrays (bank_layer_bytes) with --expert-offload
    offload on tp GPUs, every MoE layer's experts moving (as in the recommended builds), the default slots."""
    share = expert_host_share(cfg, tp, offload)
    if not share:
        return 0
    return _banks_of({a: b * share for a, b in arrays.items()}, cfg.text.num_layers, cfg, tp)


def extra_pool_slots(experts_per_gpu: int, offload: float, visits: int, pool: int, beside_cpu: bool = False) -> int:
    """GPU slots beyond expert_pool of a MoE layer that runs `visits` times per token, on one GPU with
    experts_per_gpu experts (moe.Inkling2MoE: expert_pool slots for each run, at most half of the offloaded experts,
    so that the layer keeps at least half of the GPU memory that its offload frees). pool: the model's expert_pool
    slots (no default: a default would differ from the engine's number for some families); beside_cpu: a layer on
    the GPU path with --expert-compute cpu (gpu_path_slots)."""
    hosted = round(experts_per_gpu * offload)
    if hosted == 0 or visits < 2:
        return 0
    pool = gpu_path_slots(experts_per_gpu, hosted, pool, beside_cpu)
    return min(pool * (visits - 1), hosted // 2)


def loop_pool_share(cfg: ModelConfig, tp: int, offload: float) -> float:
    """The extra expert slots of loop_pool_bytes as a share of all routed experts, when every MoE layer's experts
    have the same size: for estimates without the checkpoint's files (the catalog)."""
    from . import families

    visits = families.of(cfg).expert_visits(cfg) if offload > 0 and cfg.text.is_moe else {}
    if not visits:
        return 0.0
    per_gpu = max(1, cfg.text.num_experts // tp)
    slots = sum(extra_pool_slots(per_gpu, offload, v, expert_pool(cfg)) for v in visits.values())
    return slots * tp / (cfg.text.num_experts * max(1, cfg.text.num_layers))


def loop_pool_bytes(path: str | Path, cfg: ModelConfig, tp: int, offload: float,
                    cpu_layers: frozenset[int] = frozenset()) -> int:
    """Bytes on the GPUs of all ranks together of the extra expert slots (extra_pool_slots) of the MoE layers that run
    more than once per token (Family.expert_visits), from the size of their routed experts in the checkpoint. Layers
    whose experts stay on the GPUs (Family.gpu_expert_layers) have no slots. cpu_layers: the layers whose experts the
    CPU computes (--expert-compute cpu); the others then have the slots of gpu_path_slots (beside_cpu)."""
    from . import families

    family = families.of(cfg)
    visits = family.expert_visits(cfg) if offload > 0 and cfg.text.is_moe else {}
    if not visits:
        return 0
    kept = family.gpu_expert_layers(path)
    per_gpu = max(1, cfg.text.num_experts // tp)
    total = 0
    beside = {i: bool(cpu_layers) and i not in cpu_layers for i in visits}
    for runs, gpu_path in sorted({(v, beside[i]) for i, v in visits.items()}):
        layers = {i for i, v in visits.items() if v == runs and beside[i] == gpu_path and i not in kept}
        slots = extra_pool_slots(per_gpu, offload, runs, expert_pool(cfg), gpu_path)
        if not slots:
            continue
        total += layer_expert_bytes(path, frozenset(layers)) * slots * tp // cfg.text.num_experts
    return total


@per_folder_state
def layer_expert_bytes(path: str | Path, layers: frozenset[int]) -> int:
    """Bytes in the files of the routed expert tensors (ROUTED_EXPERT, not the MTP layer's) of layers, from the
    headers of the checkpoint's files (loop_pool_bytes)."""
    def in_layers(name: str) -> bool:
        layer = LAYER_NUMBER.search(name)
        return (ROUTED_EXPERT.search(name) is not None and not name.startswith("mtp.") and layer is not None
                and int(layer.group(1)) in layers)

    return _tensor_bytes(path, in_layers)


ENGINE_ALLOC_CONF = "expandable_segments:True"
"""The settings of PyTorch's CUDA allocator that seventy engine sets when PYTORCH_CUDA_ALLOC_CONF is not set
(expandable segments: less fragmentation). seventy.probe builds with the same settings (engine_alloc_conf): with
PyTorch's default settings the allocator kept the rest of blocks that it did not split, which the engine does not
have. Flash-Next FP4 on 4 GPUs (rank 0): the start measured 20,528,071,168 bytes of weights, the tensors plus
0.14 MB; the shard built with the default settings took 61.6 MB more, and the probe's layers 1.9 MB more each."""


def engine_alloc_conf() -> str:
    """The CUDA allocator settings of an engine that starts in this environment: PYTORCH_CUDA_ALLOC_CONF, else
    ENGINE_ALLOC_CONF."""
    return os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ENGINE_ALLOC_CONF)


PROBE_VERSION = 5
"""The format of seventy.probe's measurement; the panel measures again when its stored one has another version (3:
FP8 routed experts measured in FP8, and the experts of every format counted as movable; 4: the workspaces that the
kernels keep for a device count once, in base, not in the bytes of each layer; the builds use the engine's allocator
settings, ENGINE_ALLOC_CONF; 5: the MTP drafter also as it loads with --expert-offload, mtp_offload, when the MTP
layer then loads another count of experts)."""


def probe_weights(probe: dict, offload: float = 0.0, vision: bool = True, mtp: bool = False,
                  mtp_experts: str = "model", banks: bool = True,
                  visits: dict[int, int] | None = None, *, pool: int,
                  cpu_layers: frozenset[int] = frozenset(),
                  pool_layers: frozenset[int] = frozenset(), copy: str | None = None) -> tuple[int, int]:
    """(bytes of the weights on the GPU of rank 0, bytes of experts in host memory on all ranks) from a measurement
    of seventy.probe, with --expert-offload offload: each MoE layer keeps on the GPU the experts that are not
    offloaded (resident ones and expert_pool slots, moe.MoE), the FP32 row factors of all its experts (alpha), and
    the two prefill banks of moe.PrefillStage: each as large as the largest layer's host experts, or, with the
    probe's bank_arrays (bank_arrays of the files), as the sum of the largest layer's bytes of each host array, when
    that is more; host memory keeps the offloaded experts and the copies of those in the slots. vision and
    mtp: count the vision tower and the MTP layer (the probe measures both when the model has them; with offload, its
    mtp_offload when it has one); mtp_experts q2_0: the MTP layer with its experts in Q2_0 (--mtp-experts q2_0, GGUF
    models; the probe's mtp_q2_0). With the
    probe's per-layer scales (GGUF models), each layer's other tensors and experts scale from the measured layer of
    its kind. banks: the family keeps the prefill banks (families.Family.prefill_banks). visits: the layers that run
    more than once per token and their runs (Family.expert_visits), with their extra expert slots on the GPU
    (extra_pool_slots). pool: the model's expert_pool slots (memory.expert_pool(cfg); no default). cpu_layers: the
    layers whose experts the CPU computes (--expert-compute cpu, cpu_expert_layers), without slots, beside which the
    other layers have the slots of gpu_path_slots (beside_cpu: also those beyond their GPU share, on the GPU);
    pool_layers: those of them with a GPU expert pool (CpuExpertLayers.pool), with its slots (cpu_expert_pool) in host
    memory too (with one host copy, copy or EXPERT_CACHE_COPY "single": CACHE_COPY_SPARES spare store slots instead)
    and, when it has slots, a second copy of the layer's row factors on the GPU (the probe's alpha:
    pool_factor_bytes)."""
    n = probe.get("experts_per_rank") or 0
    hosted = round(n * offload) if n else 0
    pool_slots = pool
    beside = bool(cpu_layers)
    pool = gpu_path_slots(n, hosted, pool_slots, beside)
    growth = gpu_path_growth(n, hosted, pool_slots, beside)
    cpu_pool = cpu_expert_pool(n - hosted) if hosted else 0
    side = "_offload" if offload > 0 and probe.get("mtp_offload") else ""
    drafter = ((probe.get("mtp_q2_0" + side) or probe["mtp" + side]) if mtp_experts == "q2_0"
               else probe["mtp" + side])
    gpu = probe["base"] + (probe["vision"] if vision else 0) + (drafter if mtp else 0)
    bank = host = 0
    layers = probe.get("kinds") or [k for k, c in probe["count"].items() for _ in range(c)]
    for i, kind in enumerate(layers):
        stack, alpha = probe["experts"][kind], probe.get("alpha", {}).get(kind, 0)
        e = probe["expert_scale"][i] if "expert_scale" in probe else 1.0
        o = probe["other_scale"][i] if "other_scale" in probe else 1.0
        per = (stack - alpha) * e / n if n else 0.0
        on_path = i not in cpu_layers
        extra = extra_pool_slots(n, offload, (visits or {}).get(i, 1), pool_slots, beside and on_path) if n else 0
        gpu += int((probe["layer"][kind] - stack) * o + stack * e
                   - per * (hosted - extra - (growth if on_path else 0)))
        if i in pool_layers and i in cpu_layers and cpu_pool:
            gpu += int(alpha * e)
        slots = cpu_pool if i in pool_layers else 0 if i in cpu_layers else pool
        single = i in pool_layers and cpu_pool and (copy or EXPERT_CACHE_COPY) == "single"
        stored = CACHE_COPY_SPARES if single else slots
        host += int(per * min(n, hosted + stored))
        bank = max(bank, int(per * min(n, hosted + slots)))
    if probe.get("bank_arrays") and hosted:
        largest: dict[str, float] = {}
        for layer, arrays in probe["bank_arrays"].items():
            off = min(n, hosted + (cpu_pool if int(layer) in pool_layers else 0 if int(layer) in cpu_layers
                                   else pool))
            for array, nbytes in arrays.items():
                largest[array] = max(largest.get(array, 0.0), nbytes * off / (n * probe["tp"]))
        bank = max(bank, int(sum(largest.values())))
    return gpu + (2 * bank if banks else 0), host * probe["tp"]


LAYER_NUMBER = re.compile(r"(?:^|\.)(?:layers|blk)\.(\d+)\.")
"""The layer number in a tensor name (layers.N. in checkpoints, blk.N. in GGUF files)."""
ROUTED_EXPERT = re.compile(r"\.mlp\.experts\.|(^|\.)experts\.\d+\.")
"""The names of routed expert tensors: *.mlp.experts.* (Hugging Face checkpoints, GGUF folders), and
layers.N.experts.E.* (Mistral's format; not shared_experts)."""


@per_folder_state
def routed_expert_bytes(path: str | Path, gpu_layers: frozenset[int] = frozenset(),
                        only: frozenset[int] | None = None) -> int:
    """Bytes of the routed experts of a MoE checkpoint (ROUTED_EXPERT) without the MTP layer's (the names that start
    with a family's mtp_prefixes, or mtp. in GGUF folders), from the headers of its files, with their block scales
    decoded from the CSF code (csf_growth_of): the part that --expert-offload can keep in host memory (the MTP layer
    keeps all its experts on the GPUs: moe.MoE, latent_moe.LatentMoE). gpu_layers: layers whose experts stay on the
    GPUs (families.Family.gpu_expert_layers), left out. only: count these layers only."""
    from . import families

    mtp = tuple(sorted({"mtp.", *(p for f in families.families() for p in f.mtp_prefixes)}))

    def kept(name: str) -> bool:
        layer = LAYER_NUMBER.search(name)
        if only is not None and (layer is None or int(layer.group(1)) not in only):
            return True
        return layer is not None and int(layer.group(1)) in gpu_layers

    def routed(name: str) -> bool:
        return ROUTED_EXPERT.search(name) is not None and not name.startswith(mtp) and not kept(name)

    total, meta = _selected(path, routed)
    return total + csf_growth_of(meta)


def gguf_tables_on_gpu(arch: str | None) -> bool:
    """Whether the family of a GGUF architecture keeps the embedding table and the output head in FP16 on the GPUs
    (families.Family.gguf_tables_on_gpu)."""
    from . import families

    return any(arch in f.gguf_architectures and f.gguf_tables_on_gpu for f in families.families())


def gguf_float_layers_whole(arch: str | None) -> bool:
    """Whether the family of a GGUF architecture loads a MoE layer with a float-type expert tensor all in FP16
    (families.Family.gguf_float_layers_whole)."""
    from . import families

    return any(arch in f.gguf_architectures and f.gguf_float_layers_whole for f in families.families())


def gguf_fp16_keep(arch: str | None) -> tuple[str, ...]:
    """The GGUF types that the gguf_fp16_names tensors of a GGUF architecture's family keep on the GPUs
    (families.Family.gguf_fp16_keep)."""
    from . import families

    return next((f.gguf_fp16_keep for f in families.families() if arch in f.gguf_architectures), ())


def gguf_fp16_names(arch: str | None) -> tuple[str, ...]:
    """The name parts of GGUF tensors that the family of a GGUF architecture keeps in FP16 on the GPUs whatever their
    type (families.Family.gguf_fp16_names)."""
    from . import families

    return next((f.gguf_fp16_names for f in families.families() if arch in f.gguf_architectures), ())


MXFP4_ROW_FACTOR = 4
"""GPU bytes per expert row of GGUF MXFP4 routed experts beyond the stored blocks: the engine repacks the blocks to
NVFP4 stacks of the same size (4-bit codes, one E4M3 scale byte per 32 values: latent_moe.SCALE_GROUP) and keeps an FP32
factor per row (latent_moe.load_mxfp4_experts: alpha), for every expert, also with --expert-offload."""


def gguf_gpu_bytes(tensors, fp16_tables: bool = False, fp16_names: tuple[str, ...] = (),
                   float_layers_whole: bool = False, fp16_keep: tuple[str, ...] = ()) -> tuple[int, int]:
    """(GPU bytes, host bytes) of GGUF tensors (name, dims, type) as the engine keeps them: routed experts in their
    blocks with the rows of GGUF_PLANES padded (gguf_stack_bytes), or in FP16 when their type is a float type
    (gguf.FLOAT_TYPES: the loaders keep them as FP16 values), the output head and the block-quantized
    projections in their blocks (as stored), the PLE table and a block-quantized
    embedding table in host memory, and the rest at FP16 (norms and F32, F16 or BF16 tensors). Trailing dimensions of
    1 (Nano files store matrices as [k, n, 1, 1]) do not count. Without an output head (tied embeddings) the head is a
    second copy of the embedding table. fp16_tables (gguf_tables_on_gpu): the embedding table and the head are FP16 on
    the GPUs. fp16_names (gguf_fp16_names): tensors with one of these parts in their names are FP16 on the GPUs, except
    those of a type in fp16_keep (gguf_fp16_keep: Q8_0, kept as Q8_0P rows of k + k / 16 bytes padded to 16).
    float_layers_whole (gguf_float_layers_whole): all routed experts of a layer with a float-type expert weight are
    FP16, also those of a block type (not for the F32 factors of NVFP4 experts, *_exps.scale)."""
    from .gguf import BLOCKS, FLOAT_TYPES

    gpu = host = 0
    names = set()
    tables = ("token_embd.weight", "output.weight")
    layer = lambda name: name.split(".")[1] if name.startswith("blk.") else None
    whole = ({layer(n) for n, _, k in tensors if n.endswith("_exps.weight") and k in FLOAT_TYPES} if float_layers_whole
             else set())
    for name, dims, kind in tensors:
        names.add(name)
        values = 1
        for d in dims:
            values *= d
        rank = len(dims)
        while rank > 1 and dims[rank - 1] == 1:
            rank -= 1
        per, size = BLOCKS.get(kind, (1, 2))
        stored = values // per * size
        if kind in fp16_keep and kind == "Q8_0" and rank == 2 and any(part in name for part in fp16_names):
            gpu += values // dims[0] * -(-(dims[0] + dims[0] // 16) // 16) * 16
        elif (fp16_tables and name in tables) or any(part in name for part in fp16_names) or (
                "_exps" in name and layer(name) in whole):
            gpu += 2 * values
        elif name.startswith("per_layer_token_embd") or _host_embedding(name, dims, kind):
            host += stored
        elif "_exps" in name and kind == "MXFP4":
            gpu += stored + MXFP4_ROW_FACTOR * math.prod(dims[1:rank])
        elif name.endswith("_exps.weight") and kind in FLOAT_TYPES:
            gpu += 2 * values
        elif "_exps" in name:
            gpu += gguf_stack_bytes(kind, tuple(dims)) if kind in BLOCKS else stored
        elif kind not in ("F32", "F16", "BF16") and rank == 2:
            gpu += stored
        else:
            gpu += 2 * values
    if "output.weight" not in names:
        for n, d, kind in tensors:
            if n == "token_embd.weight":
                per, size = BLOCKS.get(kind, (1, 2))
                gpu += 2 * d[0] * d[1] if fp16_tables else d[0] * d[1] // per * size
    return gpu, host


@per_folder_state
def _all_header_meta(path: str | Path) -> dict[str, tuple[str, tuple[int, ...], int]]:
    """(dtype, shape, bytes) of every tensor of a checkpoint's safetensors files (name: tuple), read once per state of
    the folder: each count that filters it (_header_meta) reads no header again."""
    meta: dict[str, tuple[str, tuple[int, ...], int]] = {}
    for f in _shard_files(Path(path)):
        meta.update({name: (dtype, dims, nbytes) for name, dtype, dims, nbytes in shard_header(f, _shard_meta)})
    return meta


def _header_meta(path: str | Path, keep=None) -> dict[str, tuple[str, tuple[int, ...], int]]:
    """(dtype, shape, bytes) of each tensor of a checkpoint's safetensors files (name: tuple) whose name keep(name)
    accepts (default all); shard_header gives UnreadableFile for a file that cannot be read."""
    meta = _all_header_meta(path)
    return meta if keep is None else {name: v for name, v in meta.items() if keep(name)}


def fp8_growth(path: str | Path, keep=None) -> int:
    """Bytes that the GPUs hold beyond the files for the formats that the engine keeps in another size: the
    block-scaled FP8 weights of a checkpoint other than routed experts (the weights with a weight_scale_inv tensor)
    and its stacked MXFP8 experts (mxfp8_stack_growth_of), which it keeps in FP16, at two bytes a value, and not their
    scales; FP8 routed experts with their scales as the FP8 kernel reads them (fp8_expert_growth_of); the BF16 weights
    with FP8 scales of Mistral's format, which it keeps in FP16 without the scales, or in FP8 with --nano-fp8
    (qscale_growth_of, negative); the FP32 row factors of NVFP4 and MXFP4 routed experts (expert_factor_bytes_of);
    the NVFP4 block scales in the CSF code, which it decodes (csf_growth_of); the quantized weights of a vision tower,
    which it keeps in FP16 (vision_fp16_growth_of); and an FP8 lm_head, which the Qwen models keep in FP16
    (fp8_head_growth_of). keep(name): the tensors to count (default all)."""
    return fp8_growth_of_meta(_header_meta(path, keep))


def fp8_growth_of_meta(meta: dict[str, tuple[str, tuple[int, ...], int]]) -> int:
    """fp8_growth from (dtype, shape, bytes) of each tensor to count (name: tuple, as _header_meta gives them)."""
    return (fp8_growth_of({name: m[2] for name, m in meta.items()}) + fp8_expert_growth_of(meta)
            + mxfp8_stack_growth_of(meta) + qscale_growth_of(meta) + expert_factor_bytes_of(meta)
            + csf_growth_of(meta) + vision_fp16_growth_of(meta) + fp8_head_growth_of(meta))


def _gguf_values(path: Path) -> int:
    """Values of all tensors of a GGUF file."""
    from .gguf import header

    total = 0
    for _, dims, _, _ in header(path).tensors:
        values = 1
        for d in dims:
            values *= d
        total += values
    return total


@per_folder_state
def checkpoint_bytes(path: str | Path) -> int:
    """Total size of a checkpoint's safetensors files (the files of its index, which may be in a subfolder), less
    the tensors that stay in host memory (host_table_bytes), plus the growth of block-scaled FP8 weights and stacked
    MXFP8 experts to FP16 (fp8_growth). A GGUF folder: what gguf_gpu_bytes counts on the GPUs for its model files
    (not a separate MTP file) and its vision projector file at two bytes a value (the towers run in FP16: Nano's Q8_0
    projector of 1.8 GB takes 3.3 GB on the GPUs, as the probe measured); a folder of a GGUF drafter only, its weights
    at two bytes a value."""
    files = _shard_files(Path(path))
    if not files and any(Path(path).glob("*.gguf")):
        from .gguf import header, model_files, vision_file
        from .gguf_drafter import gpu_bytes as drafter_gpu_bytes

        main, _ = model_files(path)
        if not main:
            return drafter_gpu_bytes(path)
        vision = vision_file(path)
        tensors = [(n, dims, kind) for f in main for n, dims, kind, _ in header(f).tensors]
        arch = header(main[0]).metadata.get("general.architecture") if main else None
        tower = sum(2 * math.prod(dims) for _, dims, _, _ in header(vision).tensors) if vision else 0
        return gguf_gpu_bytes(tensors, gguf_tables_on_gpu(arch), gguf_fp16_names(arch),
                              gguf_float_layers_whole(arch), gguf_fp16_keep(arch))[0] + tower
    total = sum(f.stat().st_size for f in files if f.is_file())
    return total - host_table_bytes(path) + fp8_growth(path) if total else total


def counted_bytes(path: str | Path, keep, vision: bool = True) -> int:
    """The bytes that checkpoint_bytes counts for the tensors whose names keep(name) accepts (safetensors names;
    GGUF names, of the model files and of the vision projector file): the files' bytes with their format terms
    (fp8_growth), or gguf_gpu_bytes of a GGUF folder (a vision projector at two bytes a value). Used for the tensors
    that a family's loader keeps whole on every GPU (Family.weight_growth). vision False: not the vision projector
    file of a GGUF folder (its names, such as v.blk.0.attn_qkv.weight, can be like those of the model's layers)."""
    files = _shard_files(Path(path))
    if not files and any(Path(path).glob("*.gguf")):
        from .gguf import header, model_files, vision_file

        main, _ = model_files(path)
        projector = vision_file(path) if vision else None
        tensors = [(n, dims, kind) for f in main for n, dims, kind, _ in header(f).tensors if keep(n)]
        arch = header(main[0]).metadata.get("general.architecture") if main else None
        tower = sum(2 * math.prod(dims) for n, dims, _, _ in header(projector).tensors if keep(n)) if projector else 0
        return gguf_gpu_bytes(tensors, gguf_tables_on_gpu(arch), gguf_fp16_names(arch),
                              gguf_float_layers_whole(arch), gguf_fp16_keep(arch))[0] + tower
    total, meta = _selected(path, keep)
    return total + fp8_growth_of_meta(meta)


def counted_parts(path: str | Path, keeps: dict, near=None, vision: bool = True) -> dict:
    """counted_bytes of each predicate of keeps (part: keep), with one pass over the tensor names of a safetensors
    checkpoint. near(name): a quick test that is false for each name that no predicate of keeps accepts (the names
    that fail it are not given to the predicates), or None. vision: as counted_bytes (a GGUF folder's vision
    projector file)."""
    files = _shard_files(Path(path))
    if not files and any(Path(path).glob("*.gguf")):
        return {part: counted_bytes(path, keep, vision=vision) for part, keep in keeps.items()}
    totals = dict.fromkeys(keeps, 0)
    metas: dict = {part: {} for part in keeps}
    for f in files:
        for name, dtype, dims, nbytes in shard_header(f, _shard_meta):
            if near is not None and not near(name):
                continue
            for part, keep in keeps.items():
                if keep(name):
                    totals[part] += nbytes
                    metas[part][name] = (dtype, dims, nbytes)
    return {part: totals[part] + fp8_growth_of_meta(metas[part]) for part in keeps}


def tied_head_bytes(cfg: ModelConfig, tp: int = 1) -> int:
    """Bytes on one rank of the output head that the checkpoint files do not hold. With tied embeddings
    (tie_word_embeddings), the files store the embedding once, and the engine keeps the head as its own FP16 copy of
    the rank's vocab rows: about 1.2 GiB for a 2560-wide model with a 248K vocabulary on one GPU."""
    t = cfg.text
    if not t.tie_word_embeddings:
        return 0
    v0, v1 = balanced(t.vocab_size, tp, 0, VOCAB_ALIGN)
    return (v1 - v0) * t.hidden_size * 2


def weights_per_gpu(cfg: ModelConfig, total: int, tp: int, path: str | Path | None = None, mtp: bool = False,
                    routed: int | None = None, offload: float = 0.0) -> int:
    """GPU bytes of the weights on each of tp GPUs: total (the bytes of all GPUs together that the files give, as
    checkpoint_bytes and offload_split count them) split over the GPUs, the head copy of tied embeddings
    (tied_head_bytes) and what the family's loader keeps beyond that on every GPU (Family.weight_growth: second
    copies, parts that every GPU holds in full; path: the model folder, None for the catalog; mtp: with the MTP
    drafter; routed: without path, the bytes of the routed experts, Family.weight_growth; offload: the share of the
    routed experts in host memory). The rule of the engine's weights check, of the panel's first plan and of its
    catalog rows."""
    from . import families

    return total // tp + tied_head_bytes(cfg, tp) + families.of(cfg).weight_growth(cfg, path, tp, mtp, routed,
                                                                                   offload=offload)


def start_weights(cfg: ModelConfig, total: int, tp: int, path: str | Path, mtp: bool = False,
                  vision: bool = True, offload: float = 0.0) -> int:
    """GPU bytes of the weights that a start loads on each of tp GPUs from the model folder path, before the weight
    options and a DFlash2 or DSpark drafter: total (the bytes of all GPUs together of offload_split) by
    weights_per_gpu, less the tensors that the engine does not load: those of unloaded_bytes, the vision tower
    without vision (vision_bytes) and the MTP layer without the MTP drafter (mtp_layer_bytes: 1.75 GiB in Mistral's
    checkpoint of Mistral 5 Nano). With the MTP drafter (mtp) the drafter in the model's own drafter file
    (own_drafter_bytes, Family.own_drafter_growth) and in a separate GGUF file (Family.gguf_mtp_bytes) are added.
    offload: the share of the routed experts in host memory (--expert-offload; the MTP layer of a Qwen model loads its
    own count of experts only without it: families.qwen.mtp_layer_experts). The rule of the engine's weights check
    (engine._check_weights_fit) and of the panel's first plan (panel.planner)."""
    from . import families

    fam = families.of(cfg)
    weights = weights_per_gpu(cfg, total, tp, path, mtp, offload=offload) - unloaded_bytes(cfg, path) // tp
    if not vision and cfg.vision is not None:
        weights -= vision_bytes(path, fam.vision_prefixes) // tp
    if not mtp:
        return weights - mtp_layer_bytes(cfg, path) // tp
    return (weights + own_drafter_bytes(path) // (1 if fam.own_drafter_whole else tp)
            + fam.own_drafter_growth(cfg, path) + fam.gguf_mtp_bytes(path, offload) // tp)


CAP_NOTE = " that the memory cap allows (--gpu-memory, --gpu-memory-utilization)"
"""The words that a shortage message adds to the GPU's memory when a cap sets it."""

START_OVERHEADS = Path(__file__).with_name("start_overheads.json")
"""The memory outside the weights, the drafter, the KV cache and the activation reserve that engine starts measured
on the tightest GPU (CUDA context, libraries, NCCL buffers, allocator blocks and kept buffers), less the family's
workspace (Family.workspace_bytes) and less memory that other programs held: the least and the most of each family,
GPU count and drafter class (start_overhead). Each entry names the builds, GPUs and code of its starts."""


@functools.lru_cache(maxsize=1)
def _start_overheads() -> dict[tuple[str, int, str], dict]:
    return {(e["family"], e["gpus"], e["drafter"]): e for e in json.loads(START_OVERHEADS.read_text())["entries"]}


def drafter_class(draft_model: str | None) -> str:
    """The drafter class of start_overhead: "none", "mtp" (the model's MTP layer) or "draft" (a DFlash2 or DSpark
    checkpoint)."""
    return "none" if not draft_model else ("mtp" if draft_model == "mtp" else "draft")


class StartOverhead(NamedTuple):
    least: int
    most: int
    basis: str
    """Which starts the figures come from, in plain words."""


def start_overhead(family: str, tp: int, drafter: str) -> StartOverhead:
    """The least and the most memory outside the weights of measured starts (START_OVERHEADS) for a model of family
    on tp GPUs with a drafter of class drafter (drafter_class). Without starts of that key: the starts of the family
    and drafter class on the other GPU counts (the most of them) when tp is within the counts measured for the
    family, else those of all families with tp GPUs and the drafter class, else those of all families and GPU counts
    with the drafter class (8 GPUs: no start measured); basis says which."""
    return _nearest_starts(_start_overheads(), family, tp, drafter, "drafter class", START_OVERHEADS.name)


def _nearest_starts(table: dict[tuple[str, int, str], dict], family: str, tp: int, drafter: str, kind: str,
                    name: str, other_drafters: bool = False) -> StartOverhead:
    """The least and the most of the measured starts of table (keys (family, GPUs, drafter)) for a model of family on
    tp GPUs with drafter (start_overhead's rules; kind names the drafter key in basis); other_drafters: without a
    start of that drafter, the starts of all drafters by the same rules."""
    got = table.get((family, tp, drafter))
    if got is not None:
        return StartOverhead(got["least"], got["most"], f"{got['starts']} measured starts of this family on {tp} "
                                                        f"GPU{'s' if tp > 1 else ''} with this {kind}")
    for same in ((lambda d: d == drafter), (lambda d: True)) if other_drafters else ((lambda d: d == drafter),):
        counts = [n for (f, n, d) in table if f == family and same(d)]
        within = bool(counts) and tp < max(counts)
        rules = ((lambda f, n: within and f == family, f"no measured start of this family on {tp} "
                                                       f"GPU{'s' if tp > 1 else ''}; the starts of this family on "
                                                       f"other GPU counts"),
                 (lambda f, n: n == tp, f"no measured start of this family; the starts of the other families on {tp} "
                                        f"GPU{'s' if tp > 1 else ''}"),
                 (lambda f, n: True, f"no measured start on {tp} GPU{'s' if tp > 1 else ''}; the starts of all "
                                     f"families and GPU counts"))
        for keep, basis in rules:
            near = [e for (f, n, d), e in table.items() if same(d) and keep(f, n)]
            if near:
                return StartOverhead(min(e["least"] for e in near), max(e["most"] for e in near), basis)
    raise ValueError(f"{name} has no start with the {kind} {drafter}")


START_FRAGMENTATION = Path(__file__).with_name("start_fragmentation.json")
"""The memory that the profile run of engine starts mapped beyond the memory that it allocated at its peak, on the
rank with the most (Engine._measure_reserve, distributed.PoolProfile): the least and the most of each family, GPU
count and drafter (fragmentation_estimate). Each entry names the builds, settings and code of its starts."""


@functools.lru_cache(maxsize=1)
def _start_fragmentation() -> dict[tuple[str, int, str], dict]:
    return {(e["family"], e["gpus"], e["drafter"]): e for e in json.loads(START_FRAGMENTATION.read_text())["entries"]}


def fragmentation_estimate(family: str, tp: int, drafter: str | None) -> StartOverhead:
    """The least and the most memory that measured starts (START_FRAGMENTATION) of a model of family on tp GPUs with
    drafter (the drafter's method, drafter_method; None without one) mapped beyond their allocated peak in the
    profile run, the term of the activation reserve that Engine._measure_reserve measures in place of a margin. The
    allocator maps more than the steps allocate: blocks that steps freed are in pieces too small for later
    allocations, buffers that stay sit between free blocks, a stream's cached blocks serve that stream only, and an
    expandable segment maps whole pages. Without starts of that key, the nearest starts by start_overhead's rules,
    then those of the other drafters."""
    return _nearest_starts(_start_fragmentation(), family, tp, drafter or "none", "drafter",
                           START_FRAGMENTATION.name, other_drafters=True)


def lora_later_bytes(rows: int) -> int:
    """The activation reserve's room for the LoRA work of adapters that load while the engine runs, in a step of
    rows rows (the prefill budget, or the most rows of a CUDA graph step): the shrink's u in FP32 at its widest
    (lora_mix.LORA_U_COLS columns). The start's profile run measures the adapters of the start; the work of the
    adapters loaded later runs in row ranges that fit this room (LoraRuntime.plan_room, LoraRuntime.spans)."""
    from .lora_mix import LORA_U_COLS

    return rows * LORA_U_COLS * 4


SERVE_KEEP = 22 << 20
"""Memory below the cap that PyTorch's pool leaves free while the engine serves (distributed.hold_cap's keep, held
again every engine.CAP_CHECK_SECONDS), a part of the activation reserve. Allocations outside the pool after the start
(CUDA loads the code of a kernel at its first run, 2 MiB at a time; libraries make buffers at first use) cannot take
the pool's cached blocks, and without a limit the pool maps every free page under a long mixed load
(tests/test_reserve_margin.py on CLI starts, 2026-12-23: 0.8 MiB free at the least for Inkling 2 Mini with DFlash2 on
one GPU, 10.8 MiB for Mistral 5 Nano UD-IQ2_XXS with MTP). Measured under that load, the memory outside the pool grew
after the start by 4 MiB for Mistral 5 Nano UD-IQ2_XXS with MTP and for Qwen4-35B-A3B UD-Q4_K_XL with MTP on one GPU,
and by 0 for Qwen4-35B-A3B NVFP4 with DFlash2 on four GPUs. Inkling 2 Mini with DFlash2 on one GPU and 4 streams
(2026-12-25, 38,432 and 65,120 KV tokens) loaded 2 MiB of kernel code outside the pool in the load's round of mixed
prompts and images (seventy:gpu_outside_pool_growth_bytes); with no keep, that load failed inside cuBLAS
(CUBLAS_STATUS_INTERNAL_ERROR in the vision tower's FP32-output product) and stopped the engine. 22 MiB is the 4 MiB
plus EXPANDABLE_PASS (18 MiB), which one allocation in an expandable segment can take above the pool's limit."""

FRAGMENTATION_FLOOR = 512 << 20
"""The least memory that an activation reserve keeps for what the allocator maps beyond its allocations
(fragmentation_term)."""


def fragmentation_term(measured: int, activations: int) -> int:
    """The memory that an activation reserve keeps for what the allocator maps beyond its allocations: what the
    start's profile run measured (measured), at least FRAGMENTATION_FLOOR or a tenth of the activations (the margin of
    seventy 2.1.1). Serving maps in patterns that the profile run does not have: a long mixed load of Qwen4-35B-A3B
    NVFP4 on 4 GPUs, whose profile run mapped nothing beyond its allocations, retried 4 allocations with the measure
    alone."""
    return max(measured, FRAGMENTATION_FLOOR, activations // 10)



def start_minimum(reserve: int | None = None) -> int:
    """GPU memory that every start needs besides the weights and the drafter: the least memory outside the weights
    of all measured starts (START_OVERHEADS; MiniCPM5-1B on one V100 without a drafter: 438 MiB) and the least
    activation reserve (the least memory mapped beyond the allocations of all measured starts, START_FRAGMENTATION,
    and SERVE_KEEP, or reserve: a reserve set by hand). A GPU that cannot hold the weights with this much more cannot
    start the model."""
    least = min(e["least"] for e in _start_overheads().values())
    pieces = min(e["least"] for e in _start_fragmentation().values())
    return least + (max(pieces, FRAGMENTATION_FLOOR) + SERVE_KEEP if reserve is None else reserve)


def weights_shortage(per_gpu: int, total: int, gpus: int, drafter: bool, offload: bool,
                     reserve: int | None = None, capped: bool = False) -> str:
    """Why the engine cannot start, beginning with "does not fit on N GPUs": the weights (with the drafter: drafter)
    take per_gpu bytes on each of gpus GPUs, and with start_minimum(reserve) they need more than total, the memory
    of the smallest GPU (reserve: an activation reserve set by hand; capped: the memory that --gpu-memory or
    --gpu-memory-utilization allows). offload: the model has routed experts that can stay in host memory
    (can_offload). The message names the options that free GPU memory."""
    gib = 2**30
    what = "the model and the drafter do" if drafter else "the model does"
    need = "they need" if drafter else "it needs"
    options = ["more GPUs (--gpus)"]
    if offload:
        options.append("a part of the experts in host memory (--expert-offload)")
    if drafter:
        options.append("no drafter")
    return (f"{what} not fit on {gpus} GPU{'s' if gpus > 1 else ''}: {need} about {per_gpu / gib:.1f} GiB per GPU, "
            f"and a start needs about {start_minimum(reserve) / gib:.1f} GiB more (the CUDA context and the activation "
            f"memory), but the smallest GPU has {total / gib:.1f} GiB{CAP_NOTE if capped else ''}; use "
            f"{_listed(options)}")


def load_shortage(part: str, used: int, total: int, gpus: int, drafter: bool, offload: bool,
                  capped: bool = False) -> str:
    """Why the engine cannot start, beginning with "does not fit on N GPUs": loading part ("the model" or "the
    drafter") ran out of GPU memory with used bytes in use of total, the memory of the GPU (capped: the memory that
    --gpu-memory or --gpu-memory-utilization allows). drafter: a drafter is part of the start; offload: the model has
    routed experts that can stay in host memory (can_offload). The message names the options that free GPU
    memory."""
    gib = 2**30
    what = "the model and the drafter do" if drafter else "the model does"
    options = ["more GPUs (--gpus)"]
    if offload:
        options.append("a part of the experts in host memory (--expert-offload)")
    if drafter:
        options.append("no drafter")
    return (f"{what} not fit on {gpus} GPU{'s' if gpus > 1 else ''}: loading {part} ran out of GPU memory with "
            f"{used / gib:.1f} GiB of the GPU's {total / gib:.1f} GiB{CAP_NOTE if capped else ''} in use; use "
            f"{_listed(options)}")


def activation_shortage(used: int, total: int, prefill_budget: int, drafter: bool, offload: bool,
                        vision: bool, capped: bool = False) -> str:
    """Why the engine cannot start: the profile run of one prompt step of prefill_budget tokens (and of the largest
    image, with vision) ran out of GPU memory on a GPU of total bytes (capped: the memory that --gpu-memory or
    --gpu-memory-utilization allows), of which the weights, the drafter and the CUDA context took used. offload: the
    model has routed experts that can stay in host memory. The message names the options that free GPU memory or make
    the prompt step smaller."""
    gib = 2**30
    options = [f"a smaller prompt step (--prefill-budget, for example {max(512, prefill_budget // 2)})",
               "more GPUs (--gpus)"]
    if offload:
        options.append("a part of the experts in host memory (--expert-offload)")
    if vision:
        options.append("no vision tower (--no-vision)")
    if drafter:
        options.append("no drafter")
    loaded = "the weights and the drafter" if drafter else "the weights"
    return (f"not enough GPU memory for the activations: {loaded} take {used / gib:.1f} GiB of the "
            f"{total / gib:.1f} GiB of the GPU{CAP_NOTE if capped else ''}, and one prompt step of "
            f"{prefill_budget:,} tokens"
            f"{' or the largest image' if vision else ''} needs more than the {max(0, total - used) / gib:.1f} GiB "
            f"that is left. Use {_listed(options)}")


def _listed(options: list[str]) -> str:
    """Options in a sentence: "a", "a or b", "a, b or c"."""
    return options[0] if len(options) == 1 else ", ".join(options[:-1]) + " or " + options[-1]


SMALL_KV_TOKENS = 32768
"""A KV cache of fewer tokens per GPU than this (or than the longest context, when that is shorter) gets a warning at
start: one long request does not fit it."""


def entry_floor(budget: int, streams: int, per_slot: int, per_block: int, max_model_len: int, block_size: int,
                prefix_cache: bool) -> int:
    """The kv_floor of prefix_entries for one GPU whose KV budget is budget bytes with streams state slots: the KV
    blocks of one request at max_model_len when the state slots of the streams, the scratch slot and one entry (with
    the prefix cache) leave them, else the engine's smallest KV cache (64 blocks, or max_model_len when shorter). So
    the default entries never take the memory of one request at the full context: on Flash-Next with its MTP drafter
    and an int8 KV cache on three 32 GB GPUs, 2 streams with 4 entries left 246,160 KV tokens, with 1 entry 263,600
    (context 262,144)."""
    need = -(-max_model_len // block_size)
    if budget - (streams + 1 + int(prefix_cache)) * per_slot >= need * per_block:
        return need * per_block
    return min(need, 64) * per_block


def kv_pinned(budget: int, streams: int, per_slot: int, per_block: int, max_model_len: int, block_size: int,
              prefix_cache: bool, cache_entries: int = 0, host: bool = False, prefill_budget: int = 0,
              exact: bool = False) -> bool:
    """Whether one GPU's KV budget (kv_blocks) lies where more memory gives the prefix cache more state slots instead
    of the KV cache more tokens: the KV cache holds one request at max_model_len, and the entries (prefix_entries) or
    the checkpoint slots (checkpoint_pinned) are fewer than they would be with more memory, because each takes only
    memory past that request. A start with a little more memory than a plan's estimate then keeps one request at the
    full context and less than one slot more, so a plan there promises that one request only (planner.kv_plan)."""
    need = -(-max_model_len // block_size)
    blocks, entries = kv_blocks(budget, streams, per_slot, per_block, max_model_len, block_size, prefix_cache,
                                cache_entries, host, prefill_budget, exact)
    if not prefix_cache or blocks < need:
        return False
    floor = entry_floor(budget, streams, per_slot, per_block, max_model_len, block_size, prefix_cache)
    want = -(-min(SMALL_KV_TOKENS, max_model_len) // block_size) * per_block
    n, fit = _entry_target(streams, prefix_cache, cache_entries, budget, per_slot, host, floor, want)
    if fit is not None and fit < n:
        return True
    return bool(prefill_budget) and checkpoint_pinned(budget, streams, entries, per_slot, per_block, max_model_len,
                                                      block_size, prefill_budget, exact)


def checkpoint_pinned(budget: int, streams: int, entries: int, per_slot: int, per_block: int, max_model_len: int,
                      block_size: int, prefill_budget: int, exact: bool = False) -> bool:
    """Whether one GPU's KV budget lies where more memory gives the checkpoints more slots instead of the KV cache more
    tokens (checkpoint_slots): it holds one request at max_model_len, and the memory past that request holds fewer
    slots than the checkpoints would take with more memory (kv_pinned). Mistral 5 Nano MXFP4 on 2 GPUs (a quarter of
    the experts in host memory) was planned at 1,049,968 KV tokens with 17 entries and no slot, and its start kept 24
    entries, 7 slots and 1,049,840 tokens."""
    if not entries or per_slot <= 0:
        return False
    need = -(-max_model_len // block_size)
    free = budget - (streams + entries + 1) * per_slot
    past = free - need * per_block
    if past < 0:
        return False
    tail = checkpoint_tokens(per_slot, per_block, block_size, prefill_budget)
    want = len(checkpoint_points(max_model_len - 1, tail, prefill_budget, exact, tail))
    kv = min(free // per_block, need * (streams + entries)) * per_block
    most = min(entries // CHECKPOINT_ENTRY_SHARE, want, max(1, int(CHECKPOINT_KV_SHARE * kv) // per_slot))
    return past // per_slot < most


def kv_blocks(budget: int, streams: int, per_slot: int, per_block: int, max_model_len: int, block_size: int,
              prefix_cache: bool, cache_entries: int = 0, host: bool = False, prefill_budget: int = 0,
              exact: bool = False) -> tuple[int, int]:
    """(KV blocks, prefix-cache entries) of one GPU whose KV budget is budget bytes with streams state slots, as the
    engine (Engine.__init__) and the panel's plan (planner.kv_plan) size them: the entries of prefix_entries with
    entry_floor and the small KV cache of SMALL_KV_TOKENS (or max_model_len) as kv_want, one scratch slot, with
    prefill_budget the checkpoint slots (checkpoint_slots; exact: exact_reuse), and at most the blocks that all slots
    at the full context take. The checkpoint slots take only memory past one request at max_model_len, so they change
    no count of auto_streams or capacity, which leave them out."""
    need = -(-max_model_len // block_size)
    floor = entry_floor(budget, streams, per_slot, per_block, max_model_len, block_size, prefix_cache)
    want = -(-min(SMALL_KV_TOKENS, max_model_len) // block_size) * per_block
    entries = prefix_entries(streams, prefix_cache, cache_entries, budget, per_slot, host, floor, want)
    total = streams + entries
    if prefill_budget:
        total += checkpoint_slots(budget, streams, entries, per_slot, per_block, max_model_len, block_size,
                                  prefill_budget, exact)[1]
    blocks = (budget - (total + 1) * per_slot) // per_block
    return max(0, min(blocks, need * total)), entries


AUTO_STREAMS = 8
"""The most streams of a start without --max-num-seqs (auto_streams)."""
AUTO_FULL_STREAMS = 2
"""The fewest streams that auto_streams takes to keep one request at the full context in the KV cache."""


BUCKETS = (1, 2, 4, 8, 16, 32, 64)
"""The batch sizes of the CUDA graphs beyond EVERY_SIZE (decode_buckets) and of the speculative graphs in
mode pow2 (engine.graphs.spec_buckets)."""


EVERY_SIZE = 16
"""Decode steps without a drafter get a graph for every batch size up to this many sequences."""


def decode_buckets(slots: int, mode: str | None = None) -> tuple[int, ...]:
    """Batch sizes that get a graph of a decode step without a drafter, for up to slots sequences: every size up to
    EVERY_SIZE, then the powers of two (mode "all", the default), or only the powers of two (mode "pow2";
    SEVENTY_DECODE_BUCKETS sets the mode); slots itself too when it is at most 64. A batch replays the smallest graph
    that holds it. With powers of two only, Qwen4-35B-A3B on one GPU took the step time of 4 sequences for 3 and of 8
    for 5 to 7."""
    slots = max(1, slots)
    if (mode or os.environ.get("SEVENTY_DECODE_BUCKETS", "all")) == "pow2":
        out = tuple(b for b in BUCKETS if b <= slots)
    else:
        out = tuple(range(1, min(slots, EVERY_SIZE) + 1)) + tuple(b for b in BUCKETS if EVERY_SIZE < b <= slots)
    return out + ((slots,) if slots not in out and slots <= 64 else ())


def decode_graph_bytes(vocab_size: int, streams: int | None, max_model_len: int, block_size: int = 16) -> int:
    """The tensors that the CUDA graphs of decode steps without a drafter keep for their buckets (decode_buckets of
    the streams that a start plans for: streams, else AUTO_STREAMS): the logits of each bucket, FP32 over the whole
    vocabulary (the graph's output, gathered from the GPUs' shards: every GPU holds all of it), and its block tables
    (int32 at max_model_len: table_bytes). Qwen3.8 27B QUASAR NVFP4 with 8 streams at 262,144 tokens: 36 rows,
    38,117,376 bytes of the 42,807,296 and 42,844,160 bytes of CUDA graphs that starts measured on 1 and 4 GPUs."""
    rows = sum(decode_buckets(AUTO_STREAMS if streams is None else streams))
    return rows * vocab_size * 4 + table_bytes(rows, max_model_len, block_size)


def auto_streams(budget: int, per_slot: int, per_block: int, max_model_len: int, block_size: int,
                 prefix_cache: bool, cache_entries: int = 0, host: bool = False) -> int:
    """The streams of a start without --max-num-seqs: the most, up to AUTO_STREAMS, whose state slots leave a KV
    cache of one request at max_model_len, when at least AUTO_FULL_STREAMS streams do; else the most that leave at
    least SMALL_KV_TOKENS tokens per GPU (or max_model_len, when that is shorter: small_kv_warning), else the most that
    leave the engine's smallest KV cache (64 blocks, or max_model_len), else 1 (the engine then refuses with
    kv_shortage). On two 16 GB V100s, Inkling 2 Mini NVFP4 gets 3 streams (37,616 KV tokens) instead of 8 (5,216)."""
    need = -(-max_model_len // block_size)
    targets = ((max_model_len, AUTO_FULL_STREAMS), (min(SMALL_KV_TOKENS, max_model_len), 1),
               (min(need, 64) * block_size, 1))
    for least, fewest in targets:
        for streams in range(AUTO_STREAMS, fewest - 1, -1):
            blocks, _ = kv_blocks(budget, streams, per_slot, per_block, max_model_len, block_size, prefix_cache,
                                  cache_entries, host)
            if blocks * block_size >= least:
                return streams
    return 1


def engine_streams(max_num_seqs: int | None, budget: int, per_slot: int, per_block: int, max_model_len: int,
                   block_size: int, prefix_cache: bool, cache_entries: int = 0, host: bool = False) -> int:
    """The streams of a start (EngineConfig.max_num_seqs): a given count exactly (--max-num-seqs N, never fewer:
    a start that it does not fit is refused, kv_shortage), None: auto_streams of the measured budget."""
    if max_num_seqs is not None:
        return max_num_seqs
    return auto_streams(budget, per_slot, per_block, max_model_len, block_size, prefix_cache, cache_entries, host)


def table_bytes(streams: int, max_model_len: int, block_size: int) -> int:
    """The GPU bytes of one step's block tables when every sequence of the step (at most streams) is at
    max_model_len: int32, one row per sequence (StepInput.build). The engine's profile measures prompt steps of short
    prompts, so it adds this: a 1,044,837-token prompt of Qwen4 grew 251,392 bytes past the measured prompt step, all
    of it its table row (260,096 bytes against 3,840 in the profile)."""
    return streams * -(-max_model_len // block_size) * 4


def capacity(max_num_seqs: int | None, budget: int, per_slot: int, per_block: int, max_model_len: int,
             block_size: int, prefix_cache: bool, cache_entries: int = 0, host: bool = False) -> tuple[int, int]:
    """(streams, KV target) of a start with budget bytes of KV budget per GPU: engine_streams, and the first of the
    targets of auto_streams that the KV blocks of kv_blocks hold (capacity_text): 0 one request at max_model_len,
    1 SMALL_KV_TOKENS (or max_model_len when shorter), 2 the engine's smallest cache (64 blocks, or max_model_len),
    3 none. Two budgets with the same capacity give a start the same planned capacity (Engine._narrow_set)."""
    streams = engine_streams(max_num_seqs, budget, per_slot, per_block, max_model_len, block_size, prefix_cache,
                             cache_entries, host)
    blocks, _ = kv_blocks(budget, streams, per_slot, per_block, max_model_len, block_size, prefix_cache,
                          cache_entries, host)
    need = -(-max_model_len // block_size)
    tokens = blocks * block_size
    targets = (max_model_len, min(SMALL_KV_TOKENS, max_model_len), min(need, 64) * block_size)
    return streams, next((i for i, t in enumerate(targets) if tokens >= t), len(targets))


def capacity_text(cap: tuple[int, int], max_model_len: int) -> str:
    """A capacity (streams, KV target) in words."""
    target = (f"one request at the full context ({max_model_len:,} tokens)",
              f"a KV cache of at least {min(SMALL_KV_TOKENS, max_model_len):,} tokens", "the smallest KV cache",
              "less than the smallest KV cache")[cap[1]]
    return f"{cap[0]} streams with {target}"


def small_kv_warning(tokens: int, max_model_len: int, streams: int, per_slot: int) -> str | None:
    """The warning of a start whose KV cache holds fewer than SMALL_KV_TOKENS tokens per GPU (or fewer than
    max_model_len, when that is shorter), else None. per_slot: the bytes of one stream's state on one GPU. On two
    16 GB V100s, Inkling 2 Mini NVFP4 with 8 streams starts with 5,456 KV tokens; with 2 streams, 56,112."""
    want = min(SMALL_KV_TOKENS, max_model_len)
    if tokens >= want:
        return None
    fewer = (f"; fewer streams give it more memory (--max-num-seqs, now {streams}: each stream's state takes "
             f"{per_slot / 2**20:,.0f} MiB of each GPU)" if streams > 1 else "")
    return (f"the KV cache holds only {tokens:,} tokens on each GPU, less than {want:,}: longer requests wait or are "
            f"cut{fewer}")


def kv_shortage(free: int, state: int, streams: int, entries: int, offload: bool = True) -> str:
    """Why the engine cannot start: free is what one rank has after the weights, the drafter, the other memory in
    use and the activation reserve; state is what the state slots of the streams and the prefix-cache entries take
    from it. The message names the options that free memory (the prefix-cache options only when there are
    entries, expert offload only when offload: the model has routed experts that can stay in host memory)."""
    gib = 2**30
    if free <= 0:
        why = (f"the weights and the activation reserve take {-free / gib:.1f} GiB more than the budget of the "
               f"smallest GPU (--gpu-memory, --gpu-memory-utilization)")
    else:
        why = (f"{free / gib:.1f} GiB is left after the weights and the activation reserve, and the state of "
               f"{streams} streams and {entries} prefix-cache entries takes {state / gib:.1f} GiB of it")
    options = ["fewer streams (--max-num-seqs)"]
    if entries:
        options += ["fewer prefix-cache entries (--cache-entries)", "no prefix cache (--no-prefix-cache)"]
    options += ["a smaller prompt step (--prefill-budget)", "more GPUs (--gpus)"]
    if offload:
        options.append("a part of the experts in host memory (--expert-offload)")
    return f"not enough GPU memory for the KV cache: {why}. Use {_listed(options)}"


@dataclass(frozen=True)
class Plan:
    """What one rank holds and how many KV tokens fit."""

    used: int
    reserve: int
    state: int
    kv_per_block: int
    blocks: int
    block_size: int

    @property
    def kv_tokens(self) -> int:
        return self.blocks * self.block_size


def plan(cfg: ModelConfig, gpu_bytes: int, used: int, tp: int, slots: int, block_size: int = 16,
         kv_dtype: str = "int8", utilization: float = 1.0, reserve: int | None = None,
         drafter: DrafterShape | None = None, max_model_len: int | None = None, extra_layers: int = 0,
         extra_slot_bytes: int = 0) -> Plan:
    """The KV blocks left on the tightest rank, as the engine computes them. gpu_bytes: the memory CUDA reports;
    used: what is in use after loading (weights, drafter, other); slots: state slots including prefix-cache
    entries (the scratch slot is added here); reserve: the activation reserve that the engine measures (None:
    activation_estimate with the default settings); extra_layers: attention layers in the KV cache and the state
    slots besides the model's (1 for the MTP drafter); extra_slot_bytes: more bytes per state slot (the context of
    an MTP drafter in a file of its own, families.Family.mtp_ring_bytes)."""
    if reserve is None:
        reserve = activation_estimate(cfg, tp, dflash2=drafter is not None,
                                      drafter=drafter.method if drafter is not None else None)
    per_slot = (state_bytes_per_slot(cfg, tp, extra_layers, kv_dtype=kv_dtype)
                + (drafter_bytes_per_slot(drafter, tp) if drafter else 0))
    per_slot += extra_slot_bytes
    state = (slots + 1) * per_slot
    per_block = kv_bytes_per_block(cfg, block_size, kv_dtype, tp, extra_layers, kv_split(cfg, tp, block_size))
    free = int(gpu_bytes * utilization) - used - reserve - state
    blocks = max(0, free // per_block)
    if max_model_len:
        blocks = min(blocks, -(-max_model_len // block_size) * slots)
    return Plan(used, reserve, state, per_block, blocks, block_size)
