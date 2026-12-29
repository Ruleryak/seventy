"""Requests, cache allocation and the scheduling policy.

Each engine iteration runs up to two model steps: one decode step with one new token for every running sequence,
and one prefill step with prompt chunks of waiting sequences, up to a token budget. A sequence holds KV cache
blocks for all of its tokens and one Gated DeltaNet state slot. When blocks run out, the least recently used
prefix-cache entries are evicted first; then the newest running sequence is preempted: its blocks and slot are
freed and it starts again from its prompt and the tokens it has generated.

Prefix cache: when a sequence finishes, its KV blocks and state slot (the state after its last computed token)
become a cache entry instead of being freed. A new request whose tokens start with an entry's tokens shares the
entry's full KV blocks (reference counted), gets a copy of the entry's partly filled last block and of its state
slot, and computes only the rest. The copies are part of the plan; the runner makes them before the step. Entries
are matched on key_tokens, where image tokens stand for the image's content (seventy.multimodal).

Prompt snapshots: for prompts of SNAPSHOT_MIN tokens or more, prefill stops one token before the end of the prompt;
the state at that point becomes an entry too, so the same prompt sent again computes only its last token (and a
request that diverges inside its output still reuses its prompt).

Branch snapshots: entries keep the state after their whole token list only, so a prompt that shares a long start
with an entry but goes on differently inside its prompt (the same document or system prompt with another question)
matches none of it and computes everything. When a new request's prompt shares at least SNAPSHOT_MIN tokens more with
an entry than its longest match, its prefill also stops one token before the end of that common start, and the state
there becomes a branch entry. The next prompt that starts the same way computes only its own rest. The point is one
token before the end of the common start because the MTP drafter's keys of a prefill row take the next prompt token.
A branch entry is never spare (neither a newer entry that extends it nor a request that goes on differently before its
end makes it spare): it serves every way that goes on from it, and it leaves the cache by least recent use, where the
use of an entry that holds its KV blocks counts as its use too (PrefixCache.touch), so that it leaves after those
entries.

Checkpoints (checkpoint_tokens N, a multiple of the prefill budget, and checkpoint_tail T <= N; the engine sets them
from the bytes of a state slot, of the KV cache and the checkpoint slots: memory.checkpoint_slots): a branch snapshot
is made only when a second request diverges from an entry, so that request computes the whole common start again (a
second, different question about a cached 1M-token document computed 1M tokens). So the prefill of a prompt also
stops at each multiple of N (more than SNAPSHOT_MIN tokens before its prompt snapshot) and at its last multiple of the
prefill budget when that is at least T (outside exact_reuse, where that grid point exists already), and keeps the
state there as a branch entry. A request that
goes on differently from a cached prompt then computes at most N tokens of the common start, and at most the
prefill budget plus SNAPSHOT_MIN tokens when it goes on differently in the prompt's last tokens (another question
after the same document). A cold prefill from token 0 already ends its steps at multiples of the prefill budget,
so the checkpoints add no steps to it; with exact_reuse they are grid points. The checkpoints have state slots of
their own (checkpoint_slots, as many as one prompt of the full context keeps: memory.checkpoint_slots): a checkpoint
takes the place of another checkpoint only, and the other entries take the places of other entries only. In the
shared room, a cache full of the entries of other requests left a new long document no checkpoint, and the
checkpoints of a document pushed out the entries that a sweep of other prompts reused. For KV blocks, eviction takes
the least recently used entry of either kind.

Host tier (optional, HostTier): an entry that eviction takes from the GPU, unless it is spare, moves to host blocks
and a host slot (page-locked RAM, ModelCache.allocate_host) instead of being dropped; a sequence that is preempted
becomes an entry first, so it moves there too. A request whose longest match is a host entry gets GPU blocks and its
slot filled from the host and computes only the rest. An entry that moves there shares the host blocks of the whole
blocks that it has in common with a host entry instead of copying them (HostTier.shared): the checkpoints of a long
prompt then hold one host copy of its KV blocks. The host tier evicts spare entries first, then the least
recently used. An entry that another GPU entry covers (PrefixCache.covered: it holds the entry's KV blocks up to at
most SNAPSHOT_MIN tokens before its end) is dropped instead: a host copy is a copy of all of its blocks before the next
step, and it would save at most SNAPSHOT_MIN tokens of prefill, the same limit under which no branch snapshot is made.
A spill does not hold back the steps: the copies of a pass run on a side stream (ModelCache.apply, "spill_end"), and
the GPU blocks and slot of the entry stay held (HostTier.held) until a pass needs them (PrefixCache.release); only
then does the plan make the step wait for that copy ("spill_wait"), as it does before it fetches from the host.

Eviction takes spare entries first, then the least recently used. An entry is spare when a newer entry extends it (a
conversation's earlier turn; a snapshot only when a newer snapshot extends it: a final entry never supersedes the
snapshot of its own prompt, which the next turn needs when it diverges inside the output), or when it diverged: a
request matched a shorter entry with the same tokens at the start, holds the entry's whole prompt and goes on
differently inside the entry's output (agent clients send the next turn without the model's earlier thinking, so the
final entries of their turns never match again). A request that goes on differently inside an entry's prompt (another
question on the same code, another conversation after the same system prompt) does not make the entry spare: it is
another way on from the shared start, not an earlier state of the request. The entry that a request reuses is not
spare after that (it can be spare from an earlier request), so eviction takes it by least recent use.

Priority: waiting requests start in the order of their tier (SamplingParams.tier: priority, normal, flex), then their
priority (lower first), then their arrival. The order applies only to requests that have not started. A running
stream is never preempted for a request of a higher priority, and it decodes in every step as before. When KV blocks
run out, the newest running stream is preempted (whatever its tier), and it resumes before every request that has not
started, in arrival order. So the oldest stream is never preempted, and every stream that starts also finishes.
Requests with the default tier and priority start in arrival order, as in a FIFO queue.

Short requests first: while a prompt is prefilled in chunks, the waiting requests whose rest after their cache match
fits in SHORT_SHARE of the step's prefill budget start before the running prompts take the budget, in the order of the
queue (not with single_prefill). A request that finds its prompt in the prefix cache then gets its first token in the
next step instead of after a long cold prefill (minutes at 1M tokens); the long prefill keeps the rest of every step.
"""

from __future__ import annotations

import enum
import functools
import itertools
from collections import deque
from dataclasses import dataclass, field

import torch

from .. import memory
from .sampling import SamplingParams, TokenLogprobs


class Status(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


def salt_tag(salt: str, token: int) -> int:
    """A negative number from a prefix-cache salt and the first token of a prompt: below every token id and every
    image tag of multimodal.PromptImages.cache_key, within int64."""
    import hashlib

    return -(1 << 62) - int(hashlib.sha256(f"{salt}\0{token}".encode()).hexdigest()[:15], 16)


@dataclass
class Request:
    id: str
    prompt: list[int]
    params: SamplingParams
    arrival: int = 0
    output: list[int] = field(default_factory=list)
    status: Status = Status.WAITING
    computed: int = 0
    blocks: list[int] = field(default_factory=list)
    slot: int | None = None
    finish_reason: str | None = None
    generator: torch.Generator | None = None
    logprobs: list[TokenLogprobs] = field(default_factory=list)
    prompt_logprobs: list[TokenLogprobs | None] = field(default_factory=list)
    preemptions: int = 0
    draft: list[int] = field(default_factory=list)
    draft_q: torch.Tensor | None = None
    draft_cand: torch.Tensor | None = None
    draft_conf: object = None
    cacheable: bool = True
    images: object | None = None
    cache_key: list[int] | None = None
    snapshot_done: bool = False
    branch: int | None = None
    grid_point: int | None = None
    checkpoint: int | None = None
    """The next point of the prompt where the request keeps a checkpoint (Scheduler checkpoint_tokens), or None."""
    pen_slot: int | None = None
    pen_len: int = -1
    blocks_epoch: int = 0
    think_scan: int = 0
    think_closed: bool = False
    grammar: object = None
    """The request's seventy.engine.constrain.Constrained (the grammar of its reply), or None."""
    sampler_state: dict = field(default_factory=dict)
    prompt_logprobs_sent: bool = False
    ran: int = 0
    """engine.RUNS when a part of a decode step last held this sequence (engine.step_parts: in steps of more rows
    than one part, the sequences that ran longest ago go first; 0: never)."""
    image_held: bool = False
    """Whether the last prompt chunk that the scheduler gave this sequence ends inside one of its images: the engine
    then keeps that image's embeddings until a later chunk passes it (Scheduler._image_cut). False again when the
    sequence is preempted (the engine gives its images back)."""
    prepared_key: tuple[int, list[int]] | None = None
    """(end, key_range(end)) made ahead of the snapshot at end (prepare_key, Plan.host_work), or None."""

    def __setattr__(self, name, value):
        """A new blocks list (not an append to the current one) bumps blocks_epoch, so that the spec graphs know
        when a sequence's block table must be sent whole. A slot assignment (also of the same slot again) clears
        pen_slot: another sequence may have changed the slot's penalty counts meanwhile, so the engine rebuilds
        them (seventy.engine.penalties)."""
        if name == "blocks" and value is not self.__dict__.get("blocks"):
            object.__setattr__(self, "blocks_epoch", self.__dict__.get("blocks_epoch", 0) + 1)
        if name == "slot":
            object.__setattr__(self, "pen_slot", None)
        object.__setattr__(self, name, value)

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    @property
    def last_token(self) -> int:
        """tokens[-1], without building the token list (decode steps call this for every sequence)."""
        return self.output[-1] if self.output else self.prompt[-1]

    def token_range(self, start: int, end: int) -> list[int]:
        """tokens[start:end], without building the whole token list."""
        p = len(self.prompt)
        if end <= p:
            return self.prompt[start:end]
        if start >= p:
            return self.output[start - p : end - p]
        return self.prompt[start:] + self.output[: end - p]

    @property
    def key_tokens(self) -> list[int]:
        """The prefix-cache key of the request's tokens: images by their content (cache_key); with a cache_salt or a
        LoRA adapter stack (lora_key), the first token replaced by a negative number from both and that token
        (salt_tag), so that only requests of the same salt and the same adapter stack share entries. Requests without
        adapters keep the keys of the salt alone."""
        key = self.tokens if self.cache_key is None else self.cache_key + self.output
        salt = self.key_salt
        if salt and key:
            key = [salt_tag(salt, key[0]), *key[1:]]
        return key

    @property
    def key_salt(self) -> str:
        """The salt of the prefix-cache keys (key_tokens, key_range): the cache_salt, and the LoRA adapter stack
        (lora_key) when the request has one."""
        salt = self.params.cache_salt
        if self.params.lora_key:
            salt = f"{salt}\0{self.params.lora_key}"
        return salt

    def key_range(self, end: int) -> list[int]:
        """key_tokens[:end] in one new list, without building the whole key (a snapshot of a 1M-token prompt built
        the key and then cut it: two copies of up to 1M tokens per checkpoint)."""
        if self.cache_key is None:
            key = self.token_range(0, end)
        else:
            p = len(self.cache_key)
            key = self.cache_key[:end] if end <= p else self.cache_key + self.output[: end - p]
        salt = self.key_salt
        if salt and key:
            key[0] = salt_tag(salt, key[0])
        return key

    def prepare_key(self, end: int) -> None:
        """Make key_range(end) now and keep it for the snapshot at end (snapshot_key)."""
        self.prepared_key = (end, self.key_range(end))

    def snapshot_key(self, end: int) -> list[int]:
        """key_range(end): the key that prepare_key made for end, else a new one. The key does not change between the
        two calls (the tokens before end are fixed), so the result is the same either way."""
        made, self.prepared_key = self.prepared_key, None
        if made is not None and made[0] == end:
            return made[1]
        return self.key_range(end)

    @property
    def rope_delta(self) -> int:
        """Rotary position minus token index for every token after the last image (0 without images)."""
        return self.images.delta if self.images is not None else 0

    def rope(self, start: int, count: int):
        """Rotary positions of tokens [start, start + count): an int delta when they are index + delta on all
        three axes, else explicit [3][count] lists."""
        if self.images is None:
            return 0
        n = len(self.prompt)
        delta = self.images.delta
        if start >= n:
            return delta
        end = start + count
        pos = [list(map(int, axis)) for axis in self.images.positions[:, start : min(end, n)]]
        if end > n:
            for axis in pos:
                axis += range(n + delta, end + delta)
        return pos

    def image_rows(self, start: int, count: int) -> list[tuple[int, int, int, int]]:
        """(row in the chunk, image index, first image token, tokens) of image tokens in [start, start + count)."""
        if self.images is None:
            return []
        out = []
        for i, (off, n) in enumerate(self.images.spans):
            lo, hi = max(start, off), min(start + count, off + n)
            if lo < hi:
                out.append((lo - start, i, lo - off, hi - lo))
        return out

    @property
    def length(self) -> int:
        return len(self.prompt) + len(self.output)


class BlockAllocator:
    """KV blocks with reference counts: a block returns to the free list when its last user gives it back."""

    def __init__(self, num_blocks: int):
        self.free = deque(range(num_blocks))
        self.total = num_blocks
        self.refs = [0] * num_blocks

    def take(self, n: int) -> list[int] | None:
        if n > len(self.free):
            return None
        out = [self.free.popleft() for _ in range(n)]
        for b in out:
            self.refs[b] = 1
        return out

    def share(self, blocks: list[int]) -> None:
        for b in blocks:
            self.refs[b] += 1

    def give(self, blocks: list[int]) -> None:
        for b in blocks:
            self.refs[b] -= 1
            if self.refs[b] == 0:
                self.free.append(b)


class SlotAllocator:
    def __init__(self, num_slots: int):
        self.free = deque(range(num_slots))
        self.total = num_slots

    def take(self) -> int | None:
        return self.free.popleft() if self.free else None

    def give(self, slot: int) -> None:
        self.free.append(slot)


SNAPSHOT_MIN = memory.SNAPSHOT_MIN
"""The fewest tokens that a snapshot saves (memory.SNAPSHOT_MIN, which memory.checkpoint_points also counts)."""
SHORT_SHARE = 0.5
"""The share of each step's prefill budget that waiting requests with a short rest (after their cache match) take
before the running prompts while a prompt is prefilled in chunks (Scheduler._admit_short): a long prefill keeps at
least the other half of every step."""
PROMPT_LOGPROBS_CHUNK = memory.PROMPT_LOGPROBS_CHUNK
"""Most prompt tokens per step of all requests with prompt_logprobs together (memory.PROMPT_LOGPROBS_CHUNK, which
the host-memory rule memory.host_logits_bytes also counts)."""
COMMON_PREFIX_STEP = 256
"""Tokens of the first slice comparison of common_prefix."""


def common_prefix(a: list[int], b: list[int], limit: int, start: int = 0) -> int:
    """The number of leading tokens that a and b share, at most limit; start: a number of leading tokens that they
    are known to share. The slice comparisons grow from COMMON_PREFIX_STEP tokens while they match, then get half
    as long at each step around the first difference."""
    n = min(len(a), len(b), limit)
    i, step, grow = min(start, n), COMMON_PREFIX_STEP, True
    while step and i < n:
        j = min(n, i + step)
        if a[i:j] == b[i:j]:
            i = j
            step = step * 2 if grow else step // 2
        else:
            grow = False
            step //= 2
    return i


@dataclass(eq=False)
class CacheEntry:
    """A prefix-cache entry: the KV blocks and state slot after `tokens`, on the GPU (blocks, slot) or in the host
    tier (host_blocks, host_slot; blocks empty and slot None). Entries compare by identity (each one is its own
    blocks and slot), so list membership and removal do not compare token lists."""

    tokens: list[int]
    blocks: list[int]
    slot: int | None
    used: int
    snapshot: bool = False
    superseded: bool = False
    diverged: bool = False
    host_blocks: list[int] = field(default_factory=list)
    host_slot: int | None = None
    branch: bool = False
    owner: str | None = None
    """The id of the preempted request whose computed tokens this entry keeps (Scheduler._keep_as_entry)."""
    prompt_len: int | None = None
    """The number of leading tokens that were the prompt of the request that made the entry (the tokens after them
    are its output tokens); None: all of its tokens (a snapshot, or a request that ended inside its prompt)."""
    checkpoint: bool = False
    """A checkpoint of a long prompt (a branch entry in a state slot of the checkpoints: PrefixCache
    max_checkpoints)."""

    @property
    def on_host(self) -> bool:
        return self.host_slot is not None

    @property
    def spare(self) -> bool:
        return self.superseded or self.diverged

    def left_in_output(self, tokens: list[int], start: int) -> bool:
        """Whether tokens, which start with the first `start` tokens of this entry, hold all of its prompt tokens
        (prompt_len): a request with these tokens then goes on differently only inside the entry's output."""
        n = len(self.tokens) if self.prompt_len is None else self.prompt_len
        return n <= start or common_prefix(tokens, self.tokens, n, start) == n


def shares_blocks(e: CacheEntry, b: CacheEntry) -> bool:
    """Whether GPU entry e holds the KV blocks of GPU entry b, which it extends: b has at least two blocks and e
    holds the last one of b that is always full (the second last; only the last block of an entry can be partly
    filled). An entry that started from b or from an entry made from b holds all full blocks of b."""
    k = len(b.blocks) - 2
    return k >= 0 and len(e.tokens) > len(b.tokens) and len(e.blocks) > k and e.blocks[k] == b.blocks[k]


class _Node:
    """A node of PrefixIndex at depth tokens from the root: ref holds its path's tokens ([0, depth); the tokens of
    an entry under it), children are by the token at depth, ends are the entries of exactly depth tokens and under
    the entries of its subtree (by id). parent is the node above it (None for the root and for a node that left the
    tree)."""

    __slots__ = ("depth", "ref", "parent", "children", "ends", "under")

    def __init__(self, depth: int, ref: list[int], parent: "_Node | None" = None):
        self.depth = depth
        self.ref = ref
        self.parent = parent
        self.children: dict[int, _Node] = {}
        self.ends: dict[int, CacheEntry] = {}
        self.under: dict[int, CacheEntry] = {}


class PrefixIndex:
    """The prefix-cache entries of one list (GPU or host tier) by their tokens: a radix tree whose edges are spans of
    the entries' own token lists, with a node where an entry ends or two entries part. A walk takes the child by its
    next token and compares the child's span with list comparisons (exact, in C): first at most COMMON_PREFIX_STEP
    tokens, then the rest. A call so costs about one comparison of the tokens that the request shares with the
    entries, not the sum of the entries' lengths. Entries with the same number of tokens are also kept together
    (lengths, exact), and each entry's last node (nodes), so that a removal goes up the parents without comparing
    tokens. Results come in the order in which the entries were added (the order of the list, which only appends).
    New entries wait in pending until calls put them into the tree (catch_up, a budget of tokens at a time), so a
    cache whose list scans stay cheap does not pay for it, an entry that leaves before that never goes in, and no
    single call pays for many entries. version counts the changes of the tree (a path of an older version can name
    nodes that the tree no longer has)."""

    def __init__(self, entries=()):
        self.root = _Node(0, [])
        self.order: dict[int, int] = {}
        self.lengths: dict[int, dict[int, CacheEntry]] = {}
        self.pending: dict[int, CacheEntry] = {}
        self.nodes: dict[int, _Node] = {}
        self.count = itertools.count()
        self.version = 0
        for e in entries:
            self.add(e)

    def catch_up(self, budget: int | None = None) -> int:
        """Put the pending entries into the tree: all of them, in the order they were added; or with a budget of
        tokens, the newest first (they stay longest: evictions take the least recently used), each when its token
        count fits into what is left of the budget, for which it then counts the tokens that it shares with the tree
        before plus COMMON_PREFIX_STEP. Returns the budget that is left (0 without a budget). The slices of the node
        spans that their walks make are kept for all of them (spans), so that an entry costs about one slice of the
        tokens that it shares with the tree."""
        spans: dict = {}
        if budget is None:
            pending, self.pending = self.pending, {}
            for e in pending.values():
                self._insert(e, spans=spans)
            return 0
        for key in reversed(list(self.pending)):
            e = self.pending[key]
            if len(e.tokens) <= budget:
                del self.pending[key]
                budget -= self._insert(e, spans=spans) + COMMON_PREFIX_STEP
                if budget <= 0:
                    return 0
        return budget

    def path(self, tokens: list[int]) -> list[_Node]:
        """The nodes whose whole path tokens start tokens, from the root (walk)."""
        return self.walk(tokens)[0]

    def walk(self, tokens: list[int], spans: dict | None = None) -> tuple[list[_Node], int]:
        """The nodes whose whole path tokens start tokens, from the root, and the most leading tokens that tokens
        shares with an entry of the tree (at most len(tokens)). The span of the next child is compared with
        common_prefix (slices that grow while they match, so an early difference costs little); spans: the slices of
        node spans made so far, kept by the caller (catch_up), compared after a probe of COMMON_PREFIX_STEP tokens."""
        nodes = [self.root]
        node, n = self.root, len(tokens)
        while node.depth < n:
            child = node.children.get(tokens[node.depth])
            if child is None:
                return nodes, node.depth
            lo, hi = node.depth + 1, min(child.depth, n)
            reach, start = None, lo
            if spans is not None and hi == child.depth:
                span = spans.get((child, lo))
                if span is None:
                    span = spans[child, lo] = child.ref[lo:hi]
                probe = min(hi, lo + COMMON_PREFIX_STEP)
                if tokens[lo:probe] == span[: probe - lo]:
                    start = probe
                    if tokens[lo:hi] == span:
                        reach = hi
            if reach is None:
                reach = common_prefix(tokens, child.ref, hi, start)
            if reach < child.depth:
                return nodes, reach
            nodes.append(child)
            node = child
        return nodes, node.depth

    @staticmethod
    def _attached(path: list[_Node]) -> bool:
        """Whether each node of path is still the child of the node before it."""
        return all(b.parent is a for a, b in zip(path, path[1:]))

    def add(self, e: CacheEntry) -> None:
        """Index entry e (pending until catch_up)."""
        key = id(e)
        self.order[key] = next(self.count)
        self._length_add(key, e)
        self.pending[key] = e

    def insert(self, e: CacheEntry, path: list[_Node] | None = None) -> None:
        """Put entry e into the tree now, after the pending entries (e must not be indexed yet). path: path(e.tokens)
        from before removals only; it is used while each of its nodes is still the child of the one before (a
        removal only takes out or joins nodes, so such a path still ends where a new walk would). When pending
        entries go in first, e walks again."""
        if self.pending:
            self.catch_up()
            path = None
        key = id(e)
        self.order[key] = next(self.count)
        self._length_add(key, e)
        self._insert(e, path if path is not None and self._attached(path) else None)

    def _insert(self, e: CacheEntry, path: list[_Node] | None = None, spans: dict | None = None) -> int:
        """Put e into the tree (catch_up, insert). Returns the tokens that e shares with the tree before (its walk's
        reach; len(e.tokens) when a path was given)."""
        key, tokens = id(e), e.tokens
        n = len(tokens)
        self.version += 1
        if path is None:
            nodes, reach = self.walk(tokens, spans)
        else:
            nodes, reach = list(path), None
        node = nodes[-1]
        if node.depth < n:
            child = node.children.get(tokens[node.depth])
            if child is None:
                leaf = node.children[tokens[node.depth]] = _Node(n, tokens, node)
                nodes.append(leaf)
            else:
                split = reach if reach is not None else common_prefix(tokens, child.ref, min(child.depth, n),
                                                                      node.depth + 1)
                mid = _Node(split, child.ref, node)
                mid.children[child.ref[split]] = child
                child.parent = mid
                mid.under = dict(child.under)
                node.children[tokens[node.depth]] = mid
                nodes.append(mid)
                if split < n:
                    leaf = mid.children[tokens[split]] = _Node(n, tokens, mid)
                    nodes.append(leaf)
        for node in nodes:
            node.under[key] = e
        nodes[-1].ends[key] = e
        self.nodes[key] = nodes[-1]
        return n if reach is None else reach

    def remove(self, e: CacheEntry) -> None:
        key, tokens = id(e), e.tokens
        if self.order.pop(key, None) is None:
            return
        same = self.lengths[len(tokens)]
        del same[key]
        if not same:
            del self.lengths[len(tokens)]
        if self.pending.pop(key, None) is not None:
            return
        self.version += 1
        node = self.nodes.pop(key)
        del node.ends[key]
        while node is not None:
            del node.under[key]
            if node.ref is tokens and node.under:
                node.ref = next(iter(node.under.values())).tokens
            parent = node.parent
            if parent is not None:
                first = node.ref[parent.depth]
                if not node.under:
                    del parent.children[first]
                    node.parent = None
                elif not node.ends and len(node.children) == 1:
                    only = next(iter(node.children.values()))
                    parent.children[first] = only
                    only.parent = parent
                    node.parent = None
            node = parent

    def prefixes(self, tokens: list[int], limit: int, path: list[_Node]) -> list[CacheEntry]:
        """The entries whose tokens are the first n of tokens, for n up to limit, in the order they were added. path:
        path(tokens)."""
        stop = min(limit, len(tokens))
        out = [e for node in path if node.depth <= stop for e in node.ends.values()]
        return sorted(out, key=lambda e: self.order[id(e)])

    def _length_add(self, key: int, e: CacheEntry) -> None:
        same = self.lengths.get(len(e.tokens))
        if same is None:
            same = self.lengths[len(e.tokens)] = {}
        same[key] = e

    def exact(self, tokens: list[int]) -> list[CacheEntry]:
        """The entries with exactly these tokens, in the order they were added."""
        return [e for e in self.lengths.get(len(tokens), {}).values() if e.tokens == tokens]

    def first_exact(self, tokens: list[int]) -> CacheEntry | None:
        """The first entry added with exactly these tokens, or None."""
        same = self.lengths.get(len(tokens))
        if same:
            for e in same.values():
                if e.tokens == tokens:
                    return e
        return None

    def extending(self, tokens: list[int], path: list[_Node]) -> list[CacheEntry]:
        """The entries whose tokens are longer than tokens and start with them. path: the path of tokens or of a
        token list that starts with them."""
        n = len(tokens)
        node = next((x for x in path if x.depth >= n), None)
        if node is None:
            last = path[-1]
            if last.depth == n:
                node = last
            else:
                child = last.children.get(tokens[last.depth]) if last.depth < n else None
                if child is None or child.depth <= n or tokens[last.depth :] != child.ref[last.depth : n]:
                    return []
                node = child
        if node.depth > n:
            return list(node.under.values())
        return [e for k, e in node.under.items() if k not in node.ends]


class _IndexedList:
    """A list of prefix-cache entries (entries, oldest first) and its PrefixIndex (index). The index is made from
    the list at its first use, so that a cache whose calls only scan never keeps one; after that the methods of
    the subclass keep it current, and it is made again when code changed the list's length directly."""

    def __init__(self):
        self._entries: list[CacheEntry] = []
        self._index: PrefixIndex | None = None

    @property
    def entries(self) -> list[CacheEntry]:
        """The entries, oldest first (the methods of the subclass change them; see index)."""
        return self._entries

    @entries.setter
    def entries(self, entries: list[CacheEntry]) -> None:
        self._entries = list(entries)
        self._index = None

    @property
    def index(self) -> PrefixIndex:
        """The PrefixIndex of the entries (made now when there is none or the list's length changed directly)."""
        if self._index is None or len(self._index.order) != len(self._entries):
            self._index = PrefixIndex(self._entries)
        return self._index

    def made(self) -> PrefixIndex | None:
        """index when it was made before (None: the calls so far only scanned the list)."""
        return self.index if self._index is not None else None


class HostTier(_IndexedList):
    """Host blocks and slots for prefix-cache entries off the GPU, and those entries. The spill copies collect in
    `spills` until the scheduler puts them at the start of a plan's copies (before anything reuses the GPU blocks
    and slots they read); entries in `busy` are being fetched by the plan in the making and stay."""

    def __init__(self, num_blocks: int, num_slots: int, block_size: int, grid: int = 0):
        """grid: the prefill budget with exact_reuse (store shares the blocks of whole prefill steps only), else 0."""
        super().__init__()
        self.blocks = BlockAllocator(num_blocks)
        self.slots = SlotAllocator(num_slots)
        self.block_size = block_size
        self.grid = grid
        self.spills: list[tuple] = []
        self.busy: set[int] = set()
        self.epoch = 0
        """The number of the spills of the current pass (take_spills ends it)."""
        self.held: dict[int, tuple[list[int], list[int]]] = {}
        """GPU blocks and slots of entries that moved here, by the pass whose spills copy them: they go back to the
        GPU allocators only when a pass needs them (PrefixCache.release)."""
        self.released: list[int] = []
        """The passes whose held blocks and slots the current pass gave back: the step waits for their copies."""
        self.stored = 0
        self.hits = 0
        self.hit_tokens = 0

    def _evict(self) -> bool:
        candidates = [e for e in self._entries if id(e) not in self.busy]
        if not candidates:
            return False
        e = min(candidates, key=lambda x: (not x.spare, x.used))
        if self._index is not None:
            self.index.remove(e)
        self._entries.remove(e)
        self.blocks.give(e.host_blocks)
        self.slots.give(e.host_slot)
        return True

    def _computed_rows(self, e: CacheEntry) -> int:
        """The leading tokens of e whose rows a prefill computed (all of them; with grid, those before the last
        prompt token of a prompt with output tokens or of a preempted request, whose last prompt row and output rows
        are decode rows)."""
        n = len(e.tokens)
        return n if e.prompt_len is None else min(n, e.prompt_len - 1)

    def shared(self, e: CacheEntry) -> tuple[CacheEntry | None, int]:
        """(the host entry whose first host blocks e can share, the number of them): the whole blocks of the longest
        start that e has in common with a host entry (newest first; the search stops at the first entry that starts
        with all whole blocks of e). With grid (exact_reuse) only the blocks of whole prefill steps of both entries:
        the rows of a prompt step depend on the step's first row and its number of rows, so only rows that both
        computed in steps of grid rows from a multiple of grid are the same bits."""
        bs, tokens = self.block_size, e.tokens
        most = len(tokens) // bs
        if self.grid:
            most = min(most, self._computed_rows(e) // self.grid * self.grid // bs)
        best, count = None, 0
        if not most:
            return None, 0
        for h in reversed(self._entries):
            t = h.tokens
            if len(t) < bs or t[:bs] != tokens[:bs]:
                continue
            k = common_prefix(tokens, t, most * bs) // bs
            if self.grid:
                k = min(k, self._computed_rows(h) // self.grid * self.grid // bs)
            if k > count:
                best, count = h, k
                if k == most:
                    break
        return best, count

    def store(self, e: CacheEntry) -> bool:
        """Move a GPU entry here (spill copies of its blocks and slot); False when it does not fit. The host blocks
        of the whole blocks that e has in common with a host entry (shared) are shared instead of copied: the
        checkpoints of a long prompt then take one copy of its KV blocks."""
        n = len(e.blocks)
        if n > self.blocks.total or not self.slots.total:
            return False
        source, k = self.shared(e)
        reuse = list(source.host_blocks[:k]) if source is not None else []
        self.blocks.share(reuse)
        got = self.blocks.take(n - k)
        while got is None and self._evict():
            got = self.blocks.take(n - k)
        if got is None:
            self.blocks.give(reuse)
            return False
        slot = self.slots.take()
        while slot is None and self._evict():
            slot = self.slots.take()
        if slot is None:
            self.blocks.give(reuse + got)
            return False
        if got:
            self.spills.append(("spill", list(e.blocks[k:]), got))
        self.spills.append(("spill_slot", e.slot, slot))
        entry = CacheEntry(e.tokens, [], None, e.used, e.snapshot, e.superseded, e.diverged, reuse + got, slot,
                           e.branch, e.owner, e.prompt_len, e.checkpoint)
        if self._index is not None:
            self.index.add(entry)
        self._entries.append(entry)
        self.stored += 1
        return True

    def clear(self) -> None:
        """Drop every host entry."""
        for e in self._entries:
            self.blocks.give(e.host_blocks)
            self.slots.give(e.host_slot)
        self.entries = []

    def hold(self, blocks: list[int], slot: int) -> None:
        """Keep the GPU blocks and slot of an entry that moved here in the current pass until its copy is done."""
        held = self.held.setdefault(self.epoch, ([], []))
        held[0].extend(blocks)
        held[1].append(slot)

    def take_spills(self) -> list[tuple]:
        """The copies that start a plan: a wait for the spills of each earlier pass whose held blocks this pass gave
        back ("spill_wait"), the spill copies of this pass and their end ("spill_end": the copies so far run on a
        side stream), and a wait for them when this pass gave their blocks back too. The entries fetched meanwhile
        can be evicted again."""
        out = [("spill_wait", e, None) for e in self.released if e != self.epoch] + self.spills
        if self.spills:
            out.append(("spill_end", self.epoch, None))
        if self.epoch in self.released:
            out.append(("spill_wait", self.epoch, None))
        self.spills, self.released = [], []
        self.busy.clear()
        self.epoch += 1
        return out


INDEX_FACTOR = 8
"""PrefixCache takes its indexes instead of the list scans for a token list of n tokens when the scans would read
more than INDEX_FACTOR * n tokens: a call through the indexes reads about n to 2 n tokens (two slices of the shared
spans), and each pending entry about as many as it shares with the tree when it goes in."""
CATCH_UP_SHARE = 4
"""The calls through the indexes put pending entries into the trees with the tokens that they read less than the
list scans would, divided by CATCH_UP_SHARE (an entry that goes in reads up to about 4 times its length: slices of
its tokens and of the node spans, and the steps of common_prefix), so that they read no more than the list scans
would. lookup keeps its part for the next add (_credit; the next lookup through the indexes replaces it), so that the
walks that lookup leaves for branch_point stay valid."""


def _starts(entries, tokens: list[int], floor: int, accept=None) -> tuple[list[CacheEntry], int]:
    """Of entries (in their order), those whose tokens are the first m of tokens for floor <= m < len(tokens) and
    that accept gives True for (all without accept), and the tokens that the comparisons read. An entry is compared
    in full only when its last token is the token of tokens at that place."""
    n, out, read = len(tokens), [], 0
    for e in entries:
        t = e.tokens
        m = len(t)
        if floor <= m < n and (accept is None or accept(e)) and (not m or t[m - 1] == tokens[m - 1]):
            read += m
            if tokens[:m] == t:
                out.append(e)
    return out, read


class PrefixCache(_IndexedList):
    """The prefix-cache entries on the GPU (and the host tier's, through host). A call scans the entry lists while
    that reads few tokens; when the scans would read more than INDEX_FACTOR times the request's tokens (many entries
    that start as the request does), it takes the PrefixIndex of each list, which costs about the request's length
    however many entries the cache holds. Both give the same entries and flags."""

    def __init__(self, blocks: BlockAllocator, slots: SlotAllocator, max_entries: int,
                 host: HostTier | None = None, max_checkpoints: int = 0):
        """max_entries: the entries that are not checkpoints; max_checkpoints: the checkpoints of long prompts
        (CacheEntry.checkpoint), in state slots of their own."""
        super().__init__()
        self.blocks = blocks
        self.slots = slots
        self.max_entries = max_entries
        self.max_checkpoints = max_checkpoints if max_entries else 0
        self.host = host
        self._walked: tuple | None = None
        self._credit = 0
        self.clock = itertools.count()
        self.pinned: CacheEntry | None = None
        self.fresh: set[int] = set()
        """ids of the snapshots made in the current schedule pass: their slot copies come later in the plan than the
        spill copies, so evict() keeps them while the pass plans. The pass ends with the set empty: the engine makes
        the plan's copies before anything else can evict (Scheduler.finish after the step)."""
        self.hits = 0
        self.hit_tokens = 0
        self.copy_held = True
        """Whether evict() moves a checkpoint whose blocks a longer GPU entry holds to the host tier (no prompt is
        prefilled: Scheduler.schedule sets it at the start of each pass)."""

    def _all(self) -> list[CacheEntry]:
        return self._entries + self.host._entries if self.host is not None else self._entries

    def _catch_up(self, budget: int) -> None:
        """Put pending entries of the GPU index, then of the host index, into their trees: those whose token counts
        fit into budget tokens together (PrefixIndex.catch_up)."""
        for index in self._indexes():
            if budget <= 0:
                return
            if index.pending:
                budget = index.catch_up(budget)

    def _indexes(self) -> list[PrefixIndex]:
        """The index of the GPU entries, then that of the host tier's."""
        return [self.index] + ([self.host.index] if self.host is not None else [])

    def _walks(self, tokens: list[int]) -> list[tuple[PrefixIndex, list[_Node], int]]:
        """(index, path of tokens, reach: the most leading tokens that tokens shares with one of its entries) for
        the GPU and the host index (PrefixIndex.walk). The scheduler passes the same token list to lookup and
        branch_point (and to find and add): the walks of the last list are kept while neither index changed (the
        caller does not change a list that it passed)."""
        kept = self._kept(tokens)
        if kept is not None:
            return kept
        indexes = self._indexes()
        walks = [(index, *index.walk(tokens)) for index in indexes]
        self._walked = (tokens, len(tokens), [(index, index.version) for index in indexes], walks)
        return walks

    def _kept(self, tokens: list[int]) -> list | None:
        """The walks of _walks when they are kept for this token list (neither index changed since), else None."""
        walked = self._walked
        if (walked is not None and walked[0] is tokens and walked[1] == len(tokens)
                and walked[2] == [(index, index.version) for index in self._indexes()]):
            return walked[3]
        return None

    def lookup(self, tokens: list[int], accept=None) -> CacheEntry | None:
        """The entry with the longest token prefix of `tokens` (leaving at least one token to compute), on the GPU
        or in the host tier; the GPU entry when both have the same tokens. accept: only entries for which it gives
        True (on both paths). The entry found becomes the most recently used (touch) and is not spare after the
        call. Entries that extend it, are not branch entries and whose whole prompt `tokens` holds
        (CacheEntry.left_in_output) become diverged. Each of the two
        passes scans the lists while that reads at most INDEX_FACTOR times the tokens (the first slices tokens for
        every shorter entry, the second the match for every longer entry that is not diverged or a branch entry),
        else it takes the indexes and compares the entries that are not in the trees yet (pending) as the scans do
        (_starts)."""
        n, entries = len(tokens), self._all()
        many = len(entries) > INDEX_FACTOR
        saved = 0
        if many and (scans := sum(len(e.tokens) for e in entries if len(e.tokens) < n)) > INDEX_FACTOR * max(n, 1):
            best = None
            for index, path, _ in self._walks(tokens):
                found = index.prefixes(tokens, n - 1, path)
                if index.pending:
                    floor = max((len(e.tokens) for e in found if accept is None or accept(e)), default=0)
                    more, read = _starts(index.pending.values(), tokens, floor, accept)
                    scans -= read
                    if more:
                        found = sorted(found + more, key=lambda e: index.order[id(e)])
                for e in found:
                    if (best is None or len(e.tokens) > len(best.tokens)) and (accept is None or accept(e)):
                        best = e
            saved = max(1, scans)
        else:
            best = None
            for e in entries:
                m = len(e.tokens)
                if (m < n and (best is None or m > len(best.tokens)) and (accept is None or accept(e))
                        and tokens[:m] == e.tokens):
                    best = e
        if best is None:
            if saved:
                self._credit = saved // CATCH_UP_SHARE
            return None
        self.touch(best)
        best.superseded = best.diverged = False
        m = len(best.tokens)
        if many and (scans := m * sum(1 for e in entries if len(e.tokens) > m and not e.diverged
                                      and not e.branch)) > INDEX_FACTOR * max(n, 1):
            last = best.tokens[m - 1] if m else None
            for index, path, _ in self._walks(tokens):
                for e in index.extending(best.tokens, path):
                    if not e.diverged and not e.branch and e.left_in_output(tokens, m):
                        e.diverged = True
                for e in index.pending.values():
                    t = e.tokens
                    if len(t) > m and not e.diverged and not e.branch and (not m or t[m - 1] == last):
                        scans -= m
                        if t[:m] == best.tokens and e.left_in_output(tokens, m):
                            e.diverged = True
            saved += max(1, scans)
        else:
            for e in entries:
                if (len(e.tokens) > m and not e.diverged and not e.branch and e.tokens[:m] == best.tokens
                        and e.left_in_output(tokens, m)):
                    e.diverged = True
        if saved:
            self._credit = saved // CATCH_UP_SHARE
        return best

    def touch(self, e: CacheEntry) -> None:
        """Make e the most recently used entry, then the branch entries on the GPU whose KV blocks it shares (the
        shortest last). A branch entry serves every way that goes on from it, so eviction takes it only after the
        entries that go on from it. An entry that starts with the tokens of a branch entry but holds blocks of its
        own (computed before that branch entry was made) does not make it more recent: the two hold separate copies
        of those tokens, and the copy used least recently leaves first. The checkpoints among them come first, the
        longest last, and a checkpoint e after them: when the slots of the checkpoints run short, a prompt keeps its
        last checkpoints longest (another question after the same document goes on from the last one)."""
        e.used = next(self.clock)
        forks = [b for b in self._entries if b.branch and b is not e and shares_blocks(e, b)]
        for b in sorted(forks, key=lambda x: (not x.checkpoint, len(x.tokens) if x.checkpoint else -len(x.tokens))):
            b.used = next(self.clock)
        if e.checkpoint:
            e.used = next(self.clock)

    def find(self, tokens: list[int]) -> CacheEntry | None:
        """The entry with exactly these tokens."""
        if self._index is None:
            n = len(tokens)
            return next((e for e in self._entries if len(e.tokens) == n and e.tokens == tokens), None)
        return self.index.first_exact(tokens)

    def branch_point(self, tokens: list[int], matched: int, end: int) -> int | None:
        """Where a request with these key tokens keeps a branch snapshot: one token before the end of the longest
        start that it shares with an entry (on the GPU or in the host tier), when that start is at least
        SNAPSHOT_MIN + 1 tokens longer than matched (the tokens that it reuses) and ends before end (the point of its
        prompt snapshot). None otherwise. An entry is compared in full only when its token at the last position of
        a longer start than the best so far is the same."""
        need = matched + SNAPSHOT_MIN + 1
        if need > end:
            return None
        host = self.host
        best, rest = 0, None
        if self._index is not None and (host is None or host._index is not None):
            walks = self._kept(tokens)
            if walks is None and not any(index.pending for index in self._indexes()):
                walks = self._walks(tokens)
            if walks is not None:
                best = min(end, max(reach for _, _, reach in walks))
                rest = [e for index, _, _ in walks for e in index.pending.values()]
        for e in self._all() if rest is None else rest:
            m = max(need, best + 1)
            if m <= end and len(e.tokens) >= m and e.tokens[m - 1] == tokens[m - 1]:
                best = max(best, common_prefix(tokens, e.tokens, end))
        return best - 1 if need <= best < end else None

    def _full(self, checkpoint: bool) -> bool:
        """Whether the GPU entries of a kind (checkpoints, or the others) fill their slots (max_checkpoints,
        max_entries)."""
        return (sum(x.checkpoint == checkpoint for x in self._entries)
                >= (self.max_checkpoints if checkpoint else self.max_entries))

    def room(self, checkpoint: bool = False) -> bool:
        """Whether add() can keep one more entry of a kind now (checkpoint: a checkpoint, else another entry): the
        entries of that kind do not fill their slots (_full), or evict() can take one of them (neither pinned nor
        fresh)."""
        return not self._full(checkpoint) or any(
            x is not self.pinned and id(x) not in self.fresh and x.checkpoint == checkpoint for x in self._entries)

    def add(self, tokens: list[int], blocks: list[int], slot: int, snapshot: bool = False,
            branch: bool = False, owner: str | None = None, prompt_len: int | None = None,
            checkpoint: bool = False) -> bool:
        """Keep blocks and slot as the entry of tokens. Returns False when the cache cannot keep it (no entries, or
        a full cache whose entries are all pinned or fresh, room): blocks and slot are then given back. prompt_len:
        the leading tokens that were the request's prompt (CacheEntry.prompt_len; None: all of them); an entry with
        the same tokens keeps the larger count."""
        if not self.max_entries:
            self.blocks.give(blocks)
            self.slots.give(slot)
            return False
        n = len(tokens)
        if self._index is None:
            same = None
            for e in self._entries:
                if len(e.tokens) == n and e.tokens == tokens:
                    same = e
                    break
        else:
            same = self.index.first_exact(tokens)
        if prompt_len is not None and prompt_len >= n:
            prompt_len = None
        if same is not None:
            self.touch(same)
            same.snapshot = same.snapshot and snapshot
            same.branch = same.branch or branch
            if same.prompt_len is not None:
                same.prompt_len = None if prompt_len is None else max(same.prompt_len, prompt_len)
            self.blocks.give(blocks)
            self.slots.give(slot)
            return True
        if not self.room(checkpoint):
            self.blocks.give(blocks)
            self.slots.give(slot)
            return False
        entries, walked, budget = self._all(), None, self._credit
        if len(entries) > INDEX_FACTOR and (scans := sum(
                len(e.tokens) for e in entries
                if len(e.tokens) < n and not e.branch and (not e.snapshot or snapshot))) > INDEX_FACTOR * n:
            walks = self._walks(tokens)
            for index, path, _ in walks:
                for e in index.prefixes(tokens, n - 1, path):
                    if not e.branch and (not e.snapshot or snapshot):
                        e.superseded = True
                if index.pending:
                    more, read = _starts((e for e in index.pending.values()
                                          if not e.branch and (not e.snapshot or snapshot)), tokens, 0)
                    scans -= read
                    for e in more:
                        e.superseded = True
            walked = walks[0]
            budget += max(0, scans) // CATCH_UP_SHARE
        else:
            for e in entries:
                if (not e.branch and (not e.snapshot or snapshot) and len(e.tokens) < n
                        and tokens[: len(e.tokens)] == e.tokens):
                    e.superseded = True
        host = self.host
        if host is not None and host._index is None:
            for e in host._entries:
                if len(e.tokens) == n and e.tokens == tokens:
                    e.superseded = True
        elif host is not None:
            for e in host.index.exact(tokens):
                e.superseded = True
        while self._full(checkpoint) and self.evict(checkpoint):
            pass
        entry = CacheEntry(tokens, blocks, slot, next(self.clock), snapshot, branch=branch or checkpoint, owner=owner,
                           prompt_len=prompt_len, checkpoint=checkpoint)
        if self._index is not None:
            index = self.index
            if walked is not None and walked[0] is index and not index.pending:
                index.insert(entry, walked[1])
            else:
                index.add(entry)
        self._entries.append(entry)
        self.touch(entry)
        if budget:
            self._credit = 0
            self._catch_up(budget)
        return True

    def covered(self, e: CacheEntry) -> bool:
        """Whether another GPU entry holds the KV blocks of e (shares_blocks) and ends at most SNAPSHOT_MIN tokens
        before it: a request with the tokens of e then reuses that entry and computes the rest. Not an entry that
        keeps a preempted request's tokens (owner): with exact_reuse that request resumes only from its own entry."""
        n = len(e.tokens)
        return e.owner is None and any(b is not e and n - len(b.tokens) <= SNAPSHOT_MIN and shares_blocks(e, b)
                                       for b in self._entries)

    def evict(self, checkpoint: bool | None = None) -> bool:
        """Free the GPU blocks and slot of one entry: spare first, then the least recently used (checkpoint True:
        only a checkpoint, False: only another entry, None: either, as for KV blocks; a checkpoint frees no blocks
        while a longer entry of its prompt holds them, and PrefixCache.touch makes them more recent than it). An entry
        that is not spare moves to the host tier if there is one, unless another GPU entry covers it (covered); a
        checkpoint shares the host blocks that its prompt has there already (HostTier.shared). While prompts are
        prefilled (copy_held False), a checkpoint whose blocks a longer GPU entry holds leaves without a copy: the copy
        would move blocks that stay on the GPU, beside the prefill steps (Qwen4-35B-A3B on 4 GPUs: 1 to 3 % slower
        prefills)."""
        if not self._entries:
            return False
        candidates = [x for x in self._entries if x is not self.pinned and id(x) not in self.fresh
                      and (checkpoint is None or x.checkpoint == checkpoint)]
        if not candidates:
            return False
        e = min(candidates, key=lambda x: (not x.spare, x.used))
        keep = (self.host is not None and not e.spare and not self.covered(e)
                and (self.copy_held or not e.checkpoint or not any(b is not e and shares_blocks(b, e)
                                                                    for b in self._entries)))
        if self._index is not None:
            self.index.remove(e)
        self._entries.remove(e)
        if keep and self.host.store(e):
            self.host.hold(e.blocks, e.slot)
        else:
            self.blocks.give(e.blocks)
            self.slots.give(e.slot)
        return True

    def release(self) -> bool:
        """Give the GPU blocks and slots of the oldest pass's spills back to the allocators (HostTier.held); the plan
        then waits for those copies before the step. False when nothing is held."""
        host = self.host
        if host is None or not host.held:
            return False
        epoch = min(host.held)
        blocks, slots = host.held.pop(epoch)
        self.blocks.give(blocks)
        for slot in slots:
            self.slots.give(slot)
        host.released.append(epoch)
        return True

    def clear(self) -> None:
        while self.evict():
            pass
        while self.release():
            pass


@dataclass
class Work:
    """One sequence's part of a model step: tokens [start, start + count) of request.tokens, or `tokens` (a
    speculative verify: the newest token and the drafts)."""

    request: Request
    start: int
    count: int
    logits: str
    tokens: list[int] | None = None

    def ids(self) -> list[int]:
        return self.tokens if self.tokens is not None else self.request.token_range(self.start, self.start + self.count)


@dataclass
class Plan:
    decode: list[Work] = field(default_factory=list)
    prefill: list[Work] = field(default_factory=list)
    replay: list[Work] = field(default_factory=list)
    """exact_reuse: rows of preempted requests' output positions, computed again as decode rows (no new token)."""
    finished: list[Request] = field(default_factory=list)
    copies: list[tuple[str, int, int]] = field(default_factory=list)
    preempted: list[Request] = field(default_factory=list)
    """The requests that this pass preempted: the engine gives back their image embeddings (they start again from
    their prompt or a cache entry and encode the images that they need again)."""
    host_work: list = field(default_factory=list)
    """Host work that the engine may do while the GPU computes the step (kernels.defer_host_work): the prefix-cache
    keys of the snapshots that the next pass takes at the ends of this step's prompt chunks (Request.prepare_key).
    The next pass makes the keys that are not ready itself, so its decisions do not depend on this work. The prefill
    steps of Qwen4-35B-A3B wait for the GPU at each MoE layer, so the host work between two steps leaves the GPU
    idle: a key of 1M tokens took 6.6 ms."""

    def empty(self) -> bool:
        return not self.decode and not self.prefill and not self.replay

    def prompt_tokens(self) -> int:
        """The prompt tokens that the step computes (Engine.stats prompt_tokens, /metrics prompt_tokens_total): the
        positions inside its request's prompt of every work item. A prompt's chunks are prefill items; after a
        snapshot at the end of a prompt, its last token is a decode row."""
        return sum(max(0, min(w.start + w.count, len(w.request.prompt)) - w.start)
                   for w in self.prefill + self.decode + self.replay)


class Scheduler:
    def __init__(self, num_blocks: int, block_size: int, num_slots: int, max_model_len: int,
                 prefill_budget: int = 4096, max_running: int | None = None, cache_entries: int = 0,
                 host_blocks: int = 0, host_slots: int = 0, single_prefill: bool = False,
                 exact_reuse: bool = False, max_step_rows: int = 0, checkpoint_tokens: int = 0,
                 checkpoint_slots: int = 0, checkpoint_tail: int = 0, draft_reach: int = 0):
        """single_prefill: a prefill step takes the prompt chunk of one request only (the row-invariant mode,
        kernels.ROW_INVARIANT): the bits of a prompt's prefill then do not depend on the other requests.

        exact_reuse (the row-invariant mode, with single_prefill): the bits of a prompt row depend on the prefill step
        that computes it (its first row and its number of rows), so a request reuses only cache entries that hold
        the rows it computes itself from token 0, whatever the cache holds. Its prefill steps start at multiples of
        prefill_budget (the grid) or at its prompt snapshot; it reuses snapshots at grid points and the prompt
        snapshot of a prompt of the same length (exact_entry); its branch snapshots go to grid points, and a prompt
        keeps one more snapshot at its last grid point (the next turn of a conversation starts there); the last
        token of the prompt is a decode row also after a cache hit. A request with prompt_logprobs (prefill steps of
        PROMPT_LOGPROBS_CHUNK rows) leaves no entry.

        max_step_rows (64 in the row-invariant mode and with CUDA graphs, the rows of the largest decode graph): a
        decode step holds at most this many rows of drafts; sequences that would go beyond it verify no drafts in
        that step (a plain row; with keyed sampling the drafts change only how many
        tokens a step gives). The CUDA graphs of speculative steps stay within it by their buckets; this covers the
        host verify steps.

        checkpoint_tokens (a multiple of prefill_budget; 0: none) with checkpoint_slots state slots of their own (of
        num_slots, besides those of the running requests and the cache_entries; 0: no checkpoints): the prefill of a
        prompt keeps a checkpoint at each multiple of it and at its last multiple of prefill_budget when that is at
        least checkpoint_tail (0: checkpoint_tokens; see the module docstring, Checkpoints).

        draft_reach (the MTP drafters, MtpDrafter.draft_reach): positions past the last row of a decode step, and of
        a prompt chunk that the first drafts follow (the last chunk, or the chunk that ends at the prompt snapshot),
        whose keys and values the drafter's passes write. The sequence gets blocks for them too (up to the context
        limit and the KV cache), so that a draft pass never reads the scratch block that every sequence shares.

        admit (set by the engine with LoRA adapters): admit(running, request) tells whether request may start beside
        the running requests (its adapters fit the GPU budget and the mix slots); a waiting request that may not start
        stays in its place and the requests behind it may start."""
        self.admit = None
        self.blocks = BlockAllocator(num_blocks)
        self.single_prefill = single_prefill
        self.exact_reuse = exact_reuse
        self.max_step_rows = max_step_rows
        self.checkpoint_tokens = checkpoint_tokens if checkpoint_slots and cache_entries else 0
        self.checkpoint_tail = checkpoint_tail or self.checkpoint_tokens
        self.draft_reach = draft_reach
        self.slots = SlotAllocator(num_slots)
        self.block_size = block_size
        self.max_model_len = max_model_len
        self.prefill_budget = prefill_budget
        self.max_running = max_running or num_slots
        host = (HostTier(host_blocks, host_slots, block_size, prefill_budget if exact_reuse else 0)
                if cache_entries and host_blocks and host_slots else None)
        self.cache = PrefixCache(self.blocks, self.slots, cache_entries, host,
                                 checkpoint_slots if self.checkpoint_tokens else 0)
        self.preempted = 0
        self._preempted: list[Request] = []
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self._arrivals = itertools.count()

    def add(self, request: Request) -> None:
        if len(request.prompt) == 0:
            raise ValueError("the prompt is empty")
        if len(request.prompt) >= self.max_model_len:
            raise ValueError(f"the prompt has {len(request.prompt)} tokens; the limit is {self.max_model_len - 1}")
        need = -(-min(self.max_model_len, len(request.prompt) + 1) // self.block_size)
        if need > self.blocks.total:
            raise ValueError("the prompt does not fit in the KV cache")
        request.arrival = next(self._arrivals)
        self._queue(request)

    @staticmethod
    def _order(r: Request) -> tuple:
        """The key of r in the waiting queue: preempted requests first by arrival, then the others by tier, priority
        and arrival (see the module docstring, Priority)."""
        return (0, 0, 0, r.arrival) if r.preemptions else (1, r.params.tier, r.params.priority, r.arrival)

    def _queue(self, r: Request) -> None:
        """Put r into the waiting queue after every request with a key that is not larger (_order). The search
        starts at the end for a new request and at the front for a preempted one, so that a FIFO queue (default
        fields) needs one comparison."""
        key, w = self._order(r), self.waiting
        if r.preemptions:
            i = 0
            while i < len(w) and self._order(w[i]) <= key:
                i += 1
        else:
            i = len(w)
            while i and self._order(w[i - 1]) > key:
                i -= 1
        w.insert(i, r)

    def abort(self, request_id: str) -> Request | None:
        for r in list(self.running):
            if r.id == request_id:
                self.finish(r, "abort")
                return r
        for r in list(self.waiting):
            if r.id == request_id:
                self._release(r)
                self.waiting.remove(r)
                r.status, r.finish_reason = Status.FINISHED, "abort"
                return r
        return None

    def _release(self, r: Request) -> None:
        self.blocks.give(r.blocks)
        r.blocks = []
        if r.slot is not None:
            self.slots.give(r.slot)
            r.slot = None

    def _take_blocks(self, n: int) -> list[int] | None:
        got = self.blocks.take(n)
        while got is None and (self.cache.release() or self.cache.evict()):
            got = self.blocks.take(n)
        return got

    def _take_slot(self) -> int | None:
        slot = self.slots.take()
        while slot is None and (self.cache.release() or self.cache.evict()):
            slot = self.slots.take()
        return slot

    def _reach(self, tokens: int) -> int:
        """The tokens to hold blocks for when a step's rows end at tokens: draft_reach more for the drafter's
        passes, at most the context limit and the KV cache (never fewer than tokens)."""
        return max(tokens, min(tokens + self.draft_reach, self.max_model_len, self.capacity))

    def _grow(self, r: Request, tokens: int) -> bool:
        need = -(-tokens // self.block_size) - len(r.blocks)
        if need <= 0:
            return True
        got = self._take_blocks(need)
        if got is None:
            return False
        r.blocks += got
        return True

    def _reuse(self, r: Request, entry: CacheEntry | None) -> list[tuple]:
        """Start a fresh request from a matching prefix-cache entry (found before its slot was taken, and pinned
        meanwhile). Returns the copies to make."""
        host = self.cache.host
        if entry is not None and host is not None and any(e is entry for e in host.entries):
            return self._fetch(r, entry)
        if entry is None or entry not in self.cache.entries:
            return []
        n = len(entry.tokens)
        full = n // self.block_size
        copies = []
        self.blocks.share(entry.blocks[:full])
        r.blocks = list(entry.blocks[:full])
        if n % self.block_size:
            extra = self._take_blocks(1)
            if extra is None:
                self.blocks.give(r.blocks)
                r.blocks = []
                return []
            copies.append(("block", entry.blocks[full], extra[0]))
            r.blocks.append(extra[0])
        copies.append(("slot", entry.slot, r.slot))
        r.computed = n
        self.cache.hits += 1
        self.cache.hit_tokens += n
        return copies

    def _fetch(self, r: Request, entry: CacheEntry) -> list[tuple]:
        """Start a fresh request from a host-tier entry: new GPU blocks and its slot, filled from the host."""
        got = self._take_blocks(len(entry.host_blocks))
        if got is None:
            return []
        r.blocks = got
        r.computed = len(entry.tokens)
        host = self.cache.host
        host.hits += 1
        host.hit_tokens += r.computed
        self.cache.hits += 1
        self.cache.hit_tokens += r.computed
        return [("fetch", list(entry.host_blocks), list(got)), ("fetch_slot", entry.host_slot, r.slot)]

    def _keep_as_entry(self, r: Request) -> bool:
        """Make a preempted request's computed tokens a prefix-cache entry (when there is a host tier to move it
        to), so that it goes on from there instead of from its prompt. Not when they end inside an image
        (_ends_in_image)."""
        if (self.cache.host is None or not r.cacheable or r.slot is None or r.computed < SNAPSHOT_MIN
                or not self.cache.room() or self._ends_in_image(r)):
            return False
        keep = -(-r.computed // self.block_size)
        self.blocks.give(r.blocks[keep:])
        self.cache.add(r.key_range(r.computed), r.blocks[:keep], r.slot, owner=r.id, prompt_len=len(r.prompt))
        r.blocks, r.slot = [], None
        return True

    def _preempt(self, r: Request) -> None:
        if not self._keep_as_entry(r):
            self._release(r)
        r.draft, r.draft_q, r.draft_cand = [], None, None
        r.image_held = False
        self.running.remove(r)
        r.computed = 0
        r.status = Status.WAITING
        r.preemptions += 1
        self.preempted += 1
        self._preempted.append(r)
        self._queue(r)

    def schedule(self) -> Plan:
        plan = Plan()
        self.cache.fresh.clear()
        self.cache.copy_held = not self.waiting and all(x.computed >= x.length - 1 for x in self.running)
        decoders = [r for r in self.running if r.computed == r.length - 1 or self._replays(r)]
        draft_room = self.max_step_rows - len(decoders) if self.max_step_rows else None
        for r in sorted(decoders, key=lambda x: x.arrival):
            if r.status is not Status.RUNNING:
                continue
            if draft_room is not None and r.draft:
                if len(r.draft) > draft_room:
                    r.draft, r.draft_q, r.draft_cand = [], None, None
                else:
                    draft_room -= len(r.draft)
            if self._snapshot_point(r) == r.computed:
                self._take_snapshot(plan, r)
            if self._replays(r):
                while not self._grow(r, r.computed + 1):
                    victim = max((x for x in self.running if x is not r), key=lambda x: x.arrival, default=None)
                    if victim is None or victim.arrival < r.arrival:
                        victim = r
                    self._preempt(victim)
                    if victim is r:
                        break
                if r.status is Status.RUNNING:
                    plan.replay.append(Work(r, r.computed, 1, "none"))
                continue
            if r.draft and r.computed + 1 + len(r.draft) > min(self.max_model_len, self.capacity):
                r.draft, r.draft_q, r.draft_cand = [], None, None
            count = 1 + len(r.draft)
            while not self._grow(r, self._reach(r.computed + count)):
                victim = max((x for x in self.running if x is not r), key=lambda x: x.arrival, default=None)
                if victim is None or victim.arrival < r.arrival:
                    victim = r
                self._preempt(victim)
                if victim is r:
                    break
            if r.status is Status.RUNNING:
                if r.draft:
                    plan.decode.append(Work(r, r.computed, count, "all", tokens=[r.last_token] + r.draft))
                else:
                    plan.decode.append(Work(r, r.computed, 1, "last"))
        prefilling = [x for x in self.running if x.computed < x.length - 1]
        budget = self._admit_short(plan, self.prefill_budget)
        for r in prefilling:
            if self.single_prefill and plan.prefill:
                break
            budget = self._plan_prefill(plan, r, budget)
        skipped: list[Request] = []
        while self.waiting and budget > 0 and len(self.running) < self.max_running:
            if self.single_prefill and plan.prefill:
                break
            r = self.waiting[0]
            if self.admit is not None and not self.admit(self.running, r):
                skipped.append(self.waiting.popleft())
                continue
            left = self._admit(plan, r, budget)
            if left is None:
                break
            budget = left
        self.waiting.extendleft(reversed(skipped))
        if self.running and plan.empty():
            self._unblock(plan, budget)
        if self.cache.host is not None:
            plan.copies = self.cache.host.take_spills() + plan.copies
        self.cache.fresh.clear()
        plan.preempted, self._preempted = self._preempted, []
        return plan

    def _key(self, r: Request) -> list[int] | None:
        """The prefix-cache key of a waiting request, None when it does not use the cache."""
        return (r.key_tokens if r.computed == 0 and self.cache.max_entries and r.params.prompt_logprobs is None
                and r.params.cache_prompt else None)

    def _admit_short(self, plan: Plan, budget: int) -> int:
        """While a prompt is prefilled in chunks (a running sequence inside its prompt), start first the waiting
        requests whose rest after their cache match fits in what is left of SHORT_SHARE of the budget, in the order
        of the queue: a request that finds its prompt in the cache (or a short prompt) does not wait for a long cold
        prefill, which keeps the rest of every step. A request that the admission rule (admit) refuses stays in its
        place. Not with single_prefill. Returns the budget left."""
        if self.single_prefill or not any(x.computed < x.length - 1 for x in self.running):
            return budget
        share = int(budget * SHORT_SHARE)
        for r in list(self.waiting):
            if share <= 0 or len(self.running) >= self.max_running:
                break
            if self.admit is not None and not self.admit(self.running, r):
                continue
            key = self._key(r)
            entry = self.cache.lookup(key) if key is not None else None
            if r.length - (len(entry.tokens) if entry is not None else r.computed) > share:
                continue
            left = self._admit(plan, r, share)
            if left is None:
                break
            budget -= share - left
            share = left
        return budget

    def _admit(self, plan: Plan, r: Request, budget: int) -> int | None:
        """Start waiting request r: its cache match, slot and blocks, and its first prompt chunk within budget.
        Returns the budget left, or None when r cannot start now (no slot or blocks)."""
        key = self._key(r)
        accept = (lambda e, r=r: self.exact_entry(e, r)) if self.exact_reuse else None
        entry = self.cache.lookup(key, accept) if key is not None else None
        self.cache.pinned = entry
        if entry is not None and entry.on_host:
            self.cache.host.busy.add(id(entry))
        slot = self._take_slot()
        if slot is None:
            self.cache.pinned = None
            return None
        r.slot = slot
        copies = self._reuse(r, entry)
        self.cache.pinned = None
        if not self._grow(r, min(r.length, r.computed + budget)):
            self._release(r)
            r.computed = 0
            return None
        plan.copies += copies
        self.waiting.remove(r)
        r.status = Status.RUNNING
        self.running.append(r)
        r.branch, r.grid_point, r.checkpoint, r.prepared_key = None, None, None, None
        if self.exact_reuse and r.params.prompt_logprobs is not None:
            r.cacheable = False
        if key is not None and r.cacheable and len(r.prompt) >= SNAPSHOT_MIN:
            r.branch = self.cache.branch_point(key, r.computed, len(r.prompt) - 1)
            if self.exact_reuse:
                r.branch, r.grid_point = self._on_grid(r, r.branch), self._on_grid(r, len(r.prompt) - 1)
                if r.grid_point == len(r.prompt) - 1 or r.grid_point == r.branch:
                    r.grid_point = None
            elif self.checkpoint_tokens:
                tail = self._on_grid(r, len(r.prompt) - 2 - SNAPSHOT_MIN)
                if tail is not None and tail >= self.checkpoint_tail and tail != r.branch:
                    r.grid_point = tail
            r.checkpoint = self._next_checkpoint(r, r.computed)
        if self.exact_reuse and r.computed == r.length - 1:
            return budget
        return self._plan_prefill(plan, r, budget)

    @property
    def capacity(self) -> int:
        """The most tokens that one sequence can hold in the KV cache (every block)."""
        return self.blocks.total * self.block_size

    def _unblock(self, plan: Plan, budget: int) -> None:
        """A plan with no work while sequences run: each running sequence is inside its prompt and cannot take the
        blocks of its next chunk, because the KV cache holds the partial prompts of all of them. Nothing finishes
        then, so nothing frees blocks: preempt the newest running sequence until a chunk fits. One sequence alone
        always fits (add: a prompt fits in the KV cache; Engine._stop_reason: a sequence stops before it outgrows
        it) once the cache entries give their blocks back; a snapshot made in this pass keeps its blocks until the
        next pass (PrefixCache.fresh), so the next step makes progress at the latest."""
        while len(self.running) > 1 and not plan.prefill:
            self._preempt(max(self.running, key=lambda x: x.arrival))
            for r in [x for x in self.running if x.computed < x.length - 1]:
                if self.single_prefill and plan.prefill:
                    break
                budget = self._plan_prefill(plan, r, budget)

    def exact_entry(self, e: CacheEntry, r: Request) -> bool:
        """With exact_reuse: whether entry e holds the rows that r computes itself from token 0 (a snapshot at a
        grid point, the prompt snapshot of a prompt as long as r's, or r's own rows kept when it was preempted)."""
        n = len(e.tokens)
        return e.owner == r.id or (e.snapshot and (n % self.prefill_budget == 0
                                                  or (not e.branch and n == len(r.prompt) - 1)))

    def _prompt_end(self, r: Request) -> int:
        """With exact_reuse: where r's prefill steps end: one token before the end of the prompt when the prompt has
        a prompt snapshot (the last prompt token is then a decode row), else the end of the prompt."""
        snap = self.cache.max_entries and r.cacheable and len(r.prompt) >= SNAPSHOT_MIN
        return len(r.prompt) - 1 if snap else len(r.prompt)

    def _replays(self, r: Request) -> bool:
        """With exact_reuse: whether r (preempted and resumed) computes an output position again as a decode row
        (its prefill ended at _prompt_end; output positions were decode rows when r computed them first)."""
        return self.exact_reuse and self._prompt_end(r) <= r.computed < r.length - 1

    def _on_grid(self, r: Request, point: int | None) -> int | None:
        """point rounded down to a multiple of prefill_budget, when that is past r's computed tokens and at least
        SNAPSHOT_MIN; else None."""
        if point is None:
            return None
        g = point // self.prefill_budget * self.prefill_budget
        return g if g > r.computed and g >= SNAPSHOT_MIN else None

    def _next_checkpoint(self, r: Request, after: int) -> int | None:
        """The first multiple of checkpoint_tokens after the token position `after` that is more than SNAPSHOT_MIN
        tokens before r's grid point (else before its prompt snapshot), or the end of the image that holds it; None
        when there is none (or no checkpoints). So no two snapshots of a prompt are SNAPSHOT_MIN tokens apart or
        closer (the shorter one would cover the other, PrefixCache.covered, which then leaves the GPU without a host
        copy), and no checkpoint ends a prefill step inside an image (it would keep no entry: _ends_in_image)."""
        every = self.checkpoint_tokens
        if not every:
            return None
        point = (after // every + 1) * every
        span = self._held_image(r, point)
        if span is not None:
            point = span[0] + span[1]
        end = len(r.prompt) - 1 if r.grid_point is None else r.grid_point
        return point if point + SNAPSHOT_MIN < end else None

    def _snapshot_point(self, r: Request) -> int | None:
        """Where this request's next snapshot goes, if it gets one: the first of its branch point (Request.branch),
        its next checkpoint (Request.checkpoint) and its grid point (Request.grid_point) that it has not passed,
        then one token before the end of the prompt."""
        if not self.cache.max_entries or not r.cacheable:
            return None
        points = [p for p in (r.branch, r.checkpoint, r.grid_point) if p is not None and r.computed <= p]
        if points:
            return min(points)
        if r.snapshot_done or len(r.prompt) < SNAPSHOT_MIN:
            return None
        return len(r.prompt) - 1

    def _take_snapshot(self, plan: Plan, r: Request) -> None:
        """Keep the state after r's computed tokens as a snapshot entry: a branch entry at its branch point, grid
        point or checkpoint (which then moves to the next one), else its prompt snapshot. A checkpoint (also the grid
        point outside exact_reuse, unless it is the branch point) takes a slot of the checkpoints (the place of another
        checkpoint only), any other snapshot the place of another entry that is not a checkpoint."""
        n = r.computed
        branch = n in (r.branch, r.grid_point, r.checkpoint)
        ck = n != r.branch and (n == r.checkpoint or (n == r.grid_point and not self.exact_reuse))
        if r.branch == n:
            r.branch = None
        if r.grid_point == n:
            r.grid_point = None
        if r.checkpoint == n:
            r.checkpoint = self._next_checkpoint(r, n)
        if not branch:
            r.snapshot_done = True
        if self._ends_in_image(r):
            r.prepared_key = None
            return
        key = r.snapshot_key(r.computed)
        same = self.cache.find(key)
        if same is not None:
            self.cache.touch(same)
            same.branch = same.branch or branch
            return
        if not self.cache.room(ck):
            return
        slot = self.slots.take()
        while slot is None and (self.cache.release() or self.cache.entries and self.cache.evict(ck)):
            slot = self.slots.take()
        if slot is None:
            return
        blocks = r.blocks[: -(-n // self.block_size)]
        self.blocks.share(blocks)
        plan.copies.append(("slot", r.slot, slot))
        self.cache.add(key, blocks, slot, snapshot=True, branch=branch, checkpoint=ck)
        made = self.cache.find(key)
        if made is not None:
            self.cache.fresh.add(id(made))

    def _plan_prefill(self, plan: Plan, r: Request, budget: int) -> int:
        point = self._snapshot_point(r)
        if point is not None and r.computed == point:
            self._take_snapshot(plan, r)
            point = self._snapshot_point(r)
        remaining = r.length - r.computed
        if point is not None and r.computed < point:
            remaining = point - r.computed
        if self.exact_reuse:
            remaining = min(remaining, self._prompt_end(r) - r.computed)
        count = min(remaining, budget)
        if r.params.prompt_logprobs is not None:
            count = min(count, PROMPT_LOGPROBS_CHUNK - sum(w.count for w in plan.prefill if w.logits == "all"))
        count = self._image_cut(r, count)
        end = r.computed + count
        if count <= 0 or not self._grow(r, self._reach(end) if end >= r.length - 1 else end):
            return budget
        r.image_held = self._held_image(r, r.computed + count) is not None
        last = r.computed + count == r.length
        want = "all" if r.params.prompt_logprobs is not None else ("last" if last else "none")
        plan.prefill.append(Work(r, r.computed, count, want))
        if point is not None and r.computed + count == point:
            plan.host_work.append(functools.partial(r.prepare_key, point))
        return budget - count

    @staticmethod
    def _held_image(r: Request, end: int) -> tuple[int, int] | None:
        """The image span (first token, tokens) of r that ends after token position end and starts before it: the
        engine keeps the image's embeddings while r's computed tokens end there (Engine._release_images)."""
        if r.images is None:
            return None
        return next(((off, n) for off, n in r.images.spans if off < end < off + n), None)

    def _ends_in_image(self, r: Request) -> bool:
        """Whether r's computed tokens end inside one of its images. Such tokens make no prefix-cache entry (finish,
        _keep_as_entry, _take_snapshot): a request that resumed from it would start a step inside the image without
        its embeddings, and the engine would encode the whole image for its last rows, beside the images of the
        sequence that holds one and of the step's chunks, more than the activation reserve counts
        (memory.pending_image_bytes). Measured on Qwen4-35B-A3B NVFP4 (one GPU, 16,384-row images, prefill budget
        8,192): the step's peak was 36 MiB above the reserve's activation term with one such request beside the
        holder, 167 MiB with three."""
        return self._held_image(r, r.computed) is not None

    def _image_cut(self, r: Request, count: int) -> int:
        """count, or fewer tokens so that at most one sequence holds an image across steps: a chunk that would end
        inside an image while another running sequence holds one (Request.image_held, after its chunk of this pass)
        stops before that image (with exact_reuse, whose chunks keep their grid, the request waits instead). The
        images of a prompt step are then those inside its chunks (at most prefill_budget rows), the one held from the
        step before and the one held after it, as the activation reserve counts them (memory.pending_image_bytes).
        A sequence starts a chunk inside an image only when it holds that image: no cache entry ends inside an image
        (_ends_in_image)."""
        span = self._held_image(r, r.computed + count)
        if span is None:
            return count
        if any(x is not r and x.image_held for x in self.running):
            return 0 if self.exact_reuse else max(0, span[0] - r.computed)
        return count

    def finish(self, r: Request, reason: str) -> None:
        """End r with reason. Its computed tokens become a prefix-cache entry when the cache keeps entries, unless they
        end inside one of its images (an abort inside a prompt: _ends_in_image)."""
        if (self.cache.max_entries and r.slot is not None and r.computed > 0 and r.cacheable
                and not self._ends_in_image(r)):
            keep = -(-r.computed // self.block_size)
            self.blocks.give(r.blocks[keep:])
            self.cache.add(r.key_range(r.computed), r.blocks[:keep], r.slot, prompt_len=len(r.prompt))
            r.blocks, r.slot = [], None
        else:
            self._release(r)
        if r in self.running:
            self.running.remove(r)
        r.status, r.finish_reason = Status.FINISHED, reason

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)
