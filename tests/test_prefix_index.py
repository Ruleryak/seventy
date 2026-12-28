"""The prefix-cache index (seventy.engine.scheduler.PrefixIndex): the cache finds the same entries, marks the same
ones spare and keeps the same lists as the list scans it replaced (the reference classes below, the code before the index),
over random sequences of adds, lookups, finds, branch points and evictions with a host tier; and a lookup reads
about the request's tokens, not the sum of the entries' lengths."""

import itertools
import random

import pytest

from seventy.engine import scheduler
from seventy.engine.scheduler import (BlockAllocator, CacheEntry, HostTier, PrefixCache, SlotAllocator,
                                      common_prefix)


class OldHostTier:
    """HostTier before the index (list scans), the reference."""

    """Host blocks and slots for prefix-cache entries off the GPU, and those entries. The spill copies collect in
    `spills` until the scheduler puts them at the start of a plan's copies (before anything reuses the GPU blocks
    and slots they read); entries in `busy` are being fetched by the plan in the making and stay."""

    def __init__(self, num_blocks: int, num_slots: int, block_size: int):
        self.blocks = BlockAllocator(num_blocks)
        self.slots = SlotAllocator(num_slots)
        self.block_size = block_size
        self.entries: list[CacheEntry] = []
        self.spills: list[tuple] = []
        self.busy: set[int] = set()
        self.epoch, self.held, self.released = 0, {}, []
        self.stored = 0
        self.hits = 0
        self.hit_tokens = 0
        self.grid = 0

    @property
    def _entries(self) -> list[CacheEntry]:
        return self.entries

    shared = HostTier.shared
    _computed_rows = HostTier._computed_rows

    def _evict(self) -> bool:
        candidates = [e for e in self.entries if id(e) not in self.busy]
        if not candidates:
            return False
        e = min(candidates, key=lambda x: (not x.spare, x.used))
        self.entries.remove(e)
        self.blocks.give(e.host_blocks)
        self.slots.give(e.host_slot)
        return True

    def store(self, e: CacheEntry) -> bool:
        """Move a GPU entry here (spill copies of its blocks and slot); False when it does not fit."""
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
        self.entries.append(CacheEntry(e.tokens, [], None, e.used, e.snapshot, e.superseded, e.diverged, reuse + got,
                                       slot, e.branch, prompt_len=e.prompt_len))
        self.stored += 1
        return True

    def clear(self) -> None:
        """Drop every host entry."""
        for e in self.entries:
            self.blocks.give(e.host_blocks)
            self.slots.give(e.host_slot)
        self.entries = []

    def take_spills(self) -> list[tuple]:
        """The spill copies since the last call, with the waits and the end of HostTier.take_spills."""
        out = [("spill_wait", e, None) for e in self.released if e != self.epoch] + self.spills
        if self.spills:
            out.append(("spill_end", self.epoch, None))
        if self.epoch in self.released:
            out.append(("spill_wait", self.epoch, None))
        self.spills, self.released = [], []
        self.busy.clear()
        self.epoch += 1
        return out


class OldPrefixCache:
    """PrefixCache before the index (list scans), the reference."""

    def __init__(self, blocks: BlockAllocator, slots: SlotAllocator, max_entries: int,
                 host: OldHostTier | None = None):
        self.blocks = blocks
        self.slots = slots
        self.max_entries = max_entries
        self.host = host
        self.entries: list[CacheEntry] = []
        self.clock = itertools.count()
        self.pinned: CacheEntry | None = None
        self.hits = 0
        self.hit_tokens = 0

    def _all(self) -> list[CacheEntry]:
        return self.entries + self.host.entries if self.host is not None else self.entries

    def lookup(self, tokens: list[int]) -> CacheEntry | None:
        """The entry with the longest token prefix of `tokens` (leaving at least one token to compute), on the GPU
        or in the host tier; the GPU entry when both have the same tokens."""
        best = None
        for e in self._all():
            n = len(e.tokens)
            if n < len(tokens) and (best is None or n > len(best.tokens)) and tokens[:n] == e.tokens:
                best = e
        if best is not None:
            self.touch(best)
            best.superseded = best.diverged = False
            n = len(best.tokens)
            for e in self._all():
                if len(e.tokens) > n and not e.diverged and not e.branch and e.tokens[:n] == best.tokens:
                    p = len(e.tokens) if e.prompt_len is None else e.prompt_len
                    if tokens[:p] == e.tokens[:p]:
                        e.diverged = True
        return best

    def touch(self, e: CacheEntry) -> None:
        """e, then the GPU branch entries whose full blocks it holds (the shortest last), become the most recently
        used."""
        e.used = next(self.clock)
        forks = [b for b in self.entries if b.branch and b is not e and len(b.blocks) >= 2
                 and len(e.tokens) > len(b.tokens) and len(e.blocks) >= len(b.blocks) - 1
                 and e.blocks[len(b.blocks) - 2] == b.blocks[-2]]
        for b in sorted(forks, key=lambda x: -len(x.tokens)):
            b.used = next(self.clock)

    def find(self, tokens: list[int]) -> CacheEntry | None:
        """The entry with exactly these tokens."""
        n = len(tokens)
        return next((e for e in self.entries if len(e.tokens) == n and e.tokens == tokens), None)

    def branch_point(self, tokens: list[int], matched: int, end: int) -> int | None:
        """Where a request with these key tokens keeps a branch snapshot: one token before the end of the longest
        start that it shares with an entry (on the GPU or in the host tier), when that start is at least
        SNAPSHOT_MIN + 1 tokens longer than matched (the tokens that it reuses) and ends before end (the point of its
        prompt snapshot). None otherwise. An entry is compared in full only when its token at the last position of
        a longer start than the best so far is the same."""
        need = matched + scheduler.SNAPSHOT_MIN + 1
        best = 0
        for e in self._all():
            m = max(need, best + 1)
            if m <= end and len(e.tokens) >= m and e.tokens[m - 1] == tokens[m - 1]:
                best = max(best, common_prefix(tokens, e.tokens, end))
        return best - 1 if need <= best < end else None

    def add(self, tokens: list[int], blocks: list[int], slot: int, snapshot: bool = False,
            branch: bool = False, prompt_len: int | None = None) -> None:
        if not self.max_entries:
            self.blocks.give(blocks)
            self.slots.give(slot)
            return
        n = len(tokens)
        if prompt_len is not None and prompt_len >= n:
            prompt_len = None
        for e in self.entries:
            if len(e.tokens) == n and e.tokens == tokens:
                self.touch(e)
                e.snapshot = e.snapshot and snapshot
                e.branch = e.branch or branch
                if e.prompt_len is not None:
                    e.prompt_len = None if prompt_len is None else max(e.prompt_len, prompt_len)
                self.blocks.give(blocks)
                self.slots.give(slot)
                return
        for e in self._all():
            if (not e.branch and (not e.snapshot or snapshot) and len(e.tokens) < n
                    and tokens[: len(e.tokens)] == e.tokens):
                e.superseded = True
        if self.host is not None:
            for e in self.host.entries:
                if len(e.tokens) == n and e.tokens == tokens:
                    e.superseded = True
        while len(self.entries) >= self.max_entries:
            self.evict()
        self.entries.append(CacheEntry(tokens, blocks, slot, next(self.clock), snapshot, branch=branch,
                                       prompt_len=prompt_len))
        self.touch(self.entries[-1])

    def evict(self) -> bool:
        """Free the GPU blocks and slot of one entry (spare first, then the least recently used); an entry that is
        not spare moves to the host tier if there is one."""
        if not self.entries:
            return False
        candidates = [x for x in self.entries if x is not self.pinned]
        if not candidates:
            return False
        e = min(candidates, key=lambda x: (not x.spare, x.used))
        covered = any(b is not e and len(e.tokens) - len(b.tokens) <= scheduler.SNAPSHOT_MIN and len(b.blocks) >= 2
                      and len(e.tokens) > len(b.tokens) and len(e.blocks) >= len(b.blocks) - 1
                      and e.blocks[len(b.blocks) - 2] == b.blocks[-2] for b in self.entries)
        self.entries.remove(e)
        if self.host is not None and not e.spare and (e.owner is not None or not covered) and self.host.store(e):
            held = self.host.held.setdefault(self.host.epoch, ([], []))
            held[0].extend(e.blocks)
            held[1].append(e.slot)
        else:
            self.blocks.give(e.blocks)
            self.slots.give(e.slot)
        return True

    def release(self) -> bool:
        """Give back the GPU blocks and slots of the oldest pass's spills (PrefixCache.release)."""
        if self.host is None or not self.host.held:
            return False
        epoch = min(self.host.held)
        blocks, slots = self.host.held.pop(epoch)
        self.blocks.give(blocks)
        for slot in slots:
            self.slots.give(slot)
        self.host.released.append(epoch)
        return True

    def clear(self) -> None:
        while self.evict():
            pass
        while self.release():
            pass



def _state(cache) -> tuple:
    """Everything the scheduler can see of a cache: each GPU and host entry's tokens, blocks, slot, clock and flags,
    in list order."""
    def row(e):
        return (tuple(e.tokens), tuple(e.blocks), e.slot, tuple(e.host_blocks), e.host_slot, e.used, e.snapshot,
                e.superseded, e.diverged, e.branch, e.prompt_len)
    host = cache.host
    return ([row(e) for e in cache.entries], [row(e) for e in host.entries] if host else [],
            list(host.spills) if host else [])


def _check_tree(index, entries) -> None:
    """The radix tree of index holds exactly entries: each ends at the node of its tokens (also its node in
    index.nodes); every node below the root has entries under it, its path tokens in ref, the node above it as
    parent, and an entry ending at it or two children (no chain of one)."""
    for e in entries:
        node = index.path(e.tokens)[-1]
        assert node.depth == len(e.tokens) and node.ends.get(id(e)) is e and index.nodes[id(e)] is node
    assert len(index.nodes) == len(entries) and index.root.parent is None
    stack, seen = [(index.root, None)], 0
    while stack:
        node, parent = stack.pop()
        seen += len(node.ends)
        assert set(node.under) == set(node.ends).union(*(c.under for c in node.children.values()))
        if parent is not None:
            assert node.under and (node.ends or len(node.children) >= 2) and node.depth > parent.depth
            assert all(e.tokens[: node.depth] == node.ref[: node.depth] for e in node.under.values())
            assert node.parent is parent
        for first, child in node.children.items():
            assert child.ref[node.depth] == first
            stack.append((child, node))
    assert seen == len(entries)


def _where(cache, e) -> tuple | None:
    if e is None:
        return None
    for tier, entries in (("gpu", cache.entries), ("host", cache.host.entries if cache.host else [])):
        for i, x in enumerate(entries):
            if x is e:
                return tier, i
    raise AssertionError("the entry is in no list")


def _tokens(rng: random.Random, docs: list[list[int]], alphabet: int) -> list[int]:
    """A token list that shares a start with one of docs (often all of it, sometimes none) and goes on randomly."""
    doc = rng.choice(docs)
    cut = rng.choice([0, len(doc), rng.randrange(len(doc) + 1)])
    return doc[:cut] + [rng.randrange(alphabet) for _ in range(rng.randrange(0, 12))] or [rng.randrange(alphabet)]


@pytest.mark.parametrize("factor", [-1, scheduler.INDEX_FACTOR, 10**9])
@pytest.mark.parametrize("alphabet", [2, 3, 8])
@pytest.mark.parametrize("seed", range(6))
def test_the_index_gives_the_results_of_the_list_scans(monkeypatch, factor, alphabet, seed):
    """Random adds (prompt snapshots, branch entries, final entries with prompts of random length), lookups (with
    pinning and host fetches), finds, branch points, evictions to the host tier and clears on the cache and on the
    list scans: equal results and equal lists after every step, with tokens from alphabets of 2, 3 and 8 (many splits
    and joins of the tree). The
    same token list often goes to several calls in a row, with changes of the cache between them (the kept paths of
    the last list). The cache takes its indexes always (factor -1), never (10**9: it makes none), or when the scans
    would read more (the default: both during the run; the indexes take their pending entries then)."""
    monkeypatch.setattr(scheduler, "SNAPSHOT_MIN", 4)
    monkeypatch.setattr(scheduler, "INDEX_FACTOR", factor)
    rng = random.Random(seed)
    docs = [[rng.randrange(alphabet) for _ in range(rng.randrange(1, 40))] for _ in range(4)]
    caches, most = [], rng.choice([3, 5, 8])
    for host_cls, cache_cls in ((HostTier, PrefixCache), (OldHostTier, OldPrefixCache)):
        caches.append(cache_cls(BlockAllocator(400), SlotAllocator(40), most, host_cls(60, 6, 16)))
    new, old = caches
    tokens = _tokens(rng, docs, alphabet)
    for _ in range(400):
        op = rng.choice(["add", "add", "add", "lookup", "lookup", "find", "branch", "evict", "spills", "clear"])
        if rng.random() < 0.6:
            tokens = _tokens(rng, docs, alphabet)
        if op == "add":
            snapshot, branch, nblocks = rng.random() < 0.4, rng.random() < 0.2, rng.randrange(1, 4)
            prompt_len = None if snapshot or rng.random() < 0.3 else rng.randrange(len(tokens) + 1)
            for cache in caches:
                blocks, slot = cache.blocks.take(nblocks), cache.slots.take()
                if blocks is None or slot is None:
                    if blocks:
                        cache.blocks.give(blocks)
                    if slot is not None:
                        cache.slots.give(slot)
                    continue
                cache.add(tokens, blocks, slot, snapshot, branch, prompt_len=prompt_len)
        elif op == "lookup":
            got = [cache.lookup(tokens) for cache in caches]
            assert _where(new, got[0]) == _where(old, got[1])
            if rng.random() < 0.5:
                for cache, e in zip(caches, got):
                    cache.pinned = e
                    if e is not None and e.on_host:
                        cache.host.busy.add(id(e))
        elif op == "find":
            assert _where(new, new.find(tokens)) == _where(old, old.find(tokens))
        elif op == "branch":
            matched, end = rng.randrange(0, 6), rng.randrange(0, len(tokens) + 1)
            assert new.branch_point(tokens, matched, end) == old.branch_point(tokens, matched, end)
        elif op == "evict":
            assert new.evict() == old.evict()
        elif op == "spills":
            assert new.host.take_spills() == old.host.take_spills()
            new.pinned = old.pinned = None
        elif rng.random() < 0.3:
            new.clear()
            old.clear()
        assert _state(new) == _state(old)
        for owner in (new, new.host):
            index, entries = owner.made(), owner.entries
            if index is None:
                continue
            assert list(index.pending.values()) == [e for e in entries if id(e) in index.pending]
            assert len(index.order) == len(entries)
            _check_tree(index, [e for e in entries if id(e) not in index.pending])
    if factor < 0:
        assert new.made() is not None
    elif factor > 10**6:
        assert new.made() is None and new.host.made() is None


class Counted(list):
    """A token list that counts the tokens read through slices of it."""

    reads = 0

    def __getitem__(self, i):
        out = super().__getitem__(i)
        if isinstance(i, slice):
            Counted.reads += len(out)
        return out


@pytest.mark.parametrize("cls", [PrefixCache, OldPrefixCache])
def test_a_lookup_reads_about_the_request_not_every_entry(cls):
    """200 entries of 4,000 tokens that share a 1,000-token document and go on differently: a request with the same
    document and another question reads at most a few times its own length in lookup, branch_point, find and add.
    The list scans read more than 40 times that in lookup and add (every entry: 800,000 tokens)."""
    doc = list(range(1000))
    cache = cls(BlockAllocator(70000), SlotAllocator(300), 300)
    for i in range(200):
        tail = [10_000 + 3_000 * i + j for j in range(3000)]
        cache.add(doc + tail, cache.blocks.take(250), cache.slots.take())
    query = Counted(doc + [5] * 3500)
    bound = 4 * len(query)
    steps = {"lookup": lambda: cache.lookup(query), "branch": lambda: cache.branch_point(query, 0, len(query) - 1),
             "find": lambda: cache.find(query),
             "add": lambda: cache.add(query, cache.blocks.take(250), cache.slots.take())}
    results, reads = {}, {}
    for name, step in steps.items():
        Counted.reads = 0
        results[name] = step()
        reads[name] = Counted.reads
    assert (results["lookup"], results["branch"], results["find"]) == (None, 999, None)
    if cls is OldPrefixCache:
        assert min(reads["lookup"], reads["add"]) > 40 * bound
    else:
        assert max(reads.values()) <= bound, reads


def test_entries_put_into_the_lists_directly_are_found():
    """The entry lists stay the truth: entries that code appends to cache.entries or cache.host.entries (or removes
    from them) directly are found as before (the index is made again from a list whose length changed)."""
    cache = PrefixCache(BlockAllocator(10), SlotAllocator(10), 24, HostTier(10, 10, 16))
    body = list(range(3000))
    cache.entries.append(CacheEntry(body[:1000] + [5], [], 0, 0))
    cache.host.entries.append(CacheEntry(body[:2000] + [6], [], None, 1, host_slot=1))
    cache.host.entries.append(CacheEntry(body[:2500], [], None, 2, host_slot=2))
    assert cache.lookup(body + [7]) is cache.host.entries[1]
    cache.host.entries.pop()
    assert cache.lookup(body + [7]) is None and cache.lookup(body[:1000] + [5, 9]) is cache.entries[0]
    assert cache.branch_point(body + [7], 0, 2900) == 1999


def test_a_path_from_before_removals_is_used_only_while_its_nodes_stay_linked(monkeypatch):
    """PrefixIndex.insert takes a caller's path of an earlier version (PrefixCache.add walks before its evictions)
    while each node is still the child of the one before; a removal that joins a node of the path, or a pending entry
    that goes in first (it can extend the path), makes it walk again. Removals go up the parents and compare no
    tokens."""
    walks = []
    real = scheduler.PrefixIndex.walk
    monkeypatch.setattr(scheduler.PrefixIndex, "walk",
                        lambda self, t, spans=None: walks.append(len(t)) or real(self, t, spans))
    a, b, c, f = (CacheEntry(t, [], 0, 0) for t in ([1, 2, 3, 4], [1, 2, 3, 9, 9], [1, 2, 5], [1, 2, 5, 6]))
    index = scheduler.PrefixIndex([a, b, c, f])
    index.catch_up()
    walks.clear()
    new = [1, 2, 3, 4, 7]
    path = index.path(new)
    assert [n.depth for n in path] == [0, 2, 3, 4]
    index.remove(c)
    assert len(walks) == 1
    d = CacheEntry(new, [], 0, 0)
    index.insert(d, path)
    assert len(walks) == 1 and index.nodes[id(d)].parent is path[-1]
    path = index.path([1, 2, 3, 4, 7, 7])
    index.remove(b)
    assert len(walks) == 2 and path[2].parent is None
    e = CacheEntry([1, 2, 3, 4, 7, 7], [], 0, 0)
    index.insert(e, path)
    assert len(walks) == 3
    g, h = CacheEntry([1, 2, 3, 4, 7, 7, 1, 9], [], 0, 0), CacheEntry([1, 2, 3, 4, 7, 7, 1], [], 0, 0)
    path = index.path(g.tokens)
    index.add(h)
    index.insert(g, path)
    assert len(walks) == 6 and not index.pending and index.nodes[id(g)].parent is index.nodes[id(h)]
    _check_tree(index, [a, f, d, e, h, g])
    walks.clear()
    for x in (a, f, d, e, h, g):
        index.remove(x)
    assert not walks and not index.root.children and not index.root.under and not index.nodes


def test_a_cache_whose_calls_only_scan_makes_no_index():
    """With at most INDEX_FACTOR entries every call scans the lists, so the cache and its host tier make no index;
    the first call that takes the indexes makes them from the lists."""
    cache = PrefixCache(BlockAllocator(100), SlotAllocator(20), 3, HostTier(100, 5, 16))
    rng = random.Random(0)
    for _ in range(40):
        tokens = [rng.randrange(50) for _ in range(rng.randrange(1, 30))]
        cache.lookup(tokens)
        cache.branch_point(tokens, 0, len(tokens) - 1)
        if cache.find(tokens) is None:
            cache.add(tokens, cache.blocks.take(1), cache.slots.take())
        cache.host.take_spills()
    assert len(cache.entries) == 3 and len(cache.host.entries) == 5
    assert cache.made() is None and cache.host.made() is None
    extra = [CacheEntry([1] * 40 + [i], [], None, i, host_slot=100 + i) for i in range(10)]
    cache.host.entries.extend(extra)
    assert cache.lookup([1] * 40 + [3, 3]) is extra[3]
    assert cache.made() is not None and cache.host.made() is not None


def test_branch_point_after_lookup_reads_no_tokens():
    """lookup and branch_point of the same token list share one walk of each index, which also gives the longest
    start that the list shares with an entry: when the trees hold every entry, branch_point then reads no tokens,
    also when the walk stops inside the span of a node (here the entries part from the request one token after their
    shared body). The first indexed calls put the entries into the trees a part at a time."""
    body = list(range(5000))
    cache = PrefixCache(BlockAllocator(100), SlotAllocator(40), 30, HostTier(100, 20, 16))
    for k in range(12):
        cache.add(Counted(body + [5, k]), cache.blocks.take(1), cache.slots.take())
    query = Counted(body + [7, 7, 7])
    assert cache.lookup(query) is None and cache.made() is not None
    rounds = 0
    while cache.index.pending:
        rounds += 1
        assert rounds < 12
        cache.add(Counted(body + [9, rounds]), cache.blocks.take(1), cache.slots.take())
        assert cache.lookup(query) is None
    Counted.reads = 0
    assert cache.branch_point(query, 0, len(query) - 1) == len(body) - 1
    assert Counted.reads == 0


def test_the_first_indexed_call_reads_each_entry_about_once():
    """The first call that takes the indexes reads at most what the list scans read in the same lookup
    (each shorter entry's length): it compares the pending entries as the scans do, but in full only those whose
    last token is the request's token at that place, and puts entries into the trees only with the tokens that it
    reads less (CATCH_UP_SHARE). A catch_up of every entry keeps the slices of the node spans for all of them, so
    each entry reads the tokens that it shares with the tree about once: at most 1.5 times what the scans read."""
    body = list(range(3000))
    entries = [CacheEntry(Counted(body + [5, k]), [], 0, k) for k in range(30)]
    query = Counted(body + [7, 7, 7])
    reads = {}
    for cls in (PrefixCache, OldPrefixCache):
        cache = cls(BlockAllocator(10), SlotAllocator(10), 40)
        cache.entries.extend(entries)
        Counted.reads = 0
        assert cache.lookup(query) is None
        reads[cls] = Counted.reads
    assert reads[OldPrefixCache] == 30 * len(entries[0].tokens)
    assert reads[PrefixCache] <= reads[OldPrefixCache], reads
    index = scheduler.PrefixIndex(entries)
    Counted.reads = 0
    index.catch_up()
    assert not index.pending and Counted.reads <= 1.5 * reads[OldPrefixCache]


def _admit(cache, key: list[int], answer: list[int]) -> int:
    """The cache calls of one admission in the scheduler's order (lookup, branch_point, find and add of the branch
    and prompt snapshots, add of the final entry); returns the tokens that they read (Counted lists)."""
    Counted.reads = 0
    n = len(key)
    entry = cache.lookup(key)
    matched = len(entry.tokens) if entry is not None else 0
    branch = cache.branch_point(key, matched, n - 1) if n >= scheduler.SNAPSHOT_MIN else None
    if cache.host is not None:
        cache.host.take_spills()
    points = ([branch] if branch is not None and branch > matched else []) + [n - 1]
    lists = [Counted(list(key)[:p]) for p in points] + [Counted((list(key) + answer)[:-1])]
    for i, tokens in enumerate(lists):
        last = i == len(lists) - 1
        if last or cache.find(tokens) is None:
            slot = cache.slots.take()
            while slot is None and (cache.release() or cache.entries and cache.evict()):
                slot = cache.slots.take()
            cache.add(tokens, cache.blocks.take(1), slot, snapshot=not last, branch=i == 0 and len(points) == 2)
    if cache.host is not None:
        cache.host.take_spills()
    return Counted.reads


def _requests(pattern: str, length: int, streams: int, count: int) -> list[tuple[list[int], list[int]]]:
    """(key, answer) of count admissions: chat (unrelated prompts of length tokens), document (one document and
    short questions) or agent (3 conversations per stream that share a system prompt and grow by tool results)."""
    rng = random.Random(3)
    system = [rng.randrange(10**6) for _ in range(length // 8)]
    doc = [rng.randrange(10**6) for _ in range(length)]
    convs = [list(system) for _ in range(3 * streams)]
    out = []
    for _ in range(count):
        if pattern == "chat":
            key = [rng.randrange(10**6) for _ in range(length)]
        elif pattern == "document":
            key = doc + [rng.randrange(10**6) for _ in range(length // 40)]
        else:
            c = rng.randrange(len(convs))
            if len(convs[c]) > length:
                convs[c] = list(system)
            convs[c] += [rng.randrange(10**6) for _ in range(rng.randrange(length // 20, length // 6))]
            key = list(convs[c])
        answer = [rng.randrange(10**6) for _ in range(length // 8)]
        if pattern == "agent":
            convs[c] += answer
        out.append((key, answer))
    return out


@pytest.mark.parametrize("pattern", ["chat", "document", "agent"])
@pytest.mark.parametrize("host_entries", [0, 24])
def test_no_admission_reads_more_than_the_list_scans_while_the_index_is_built(pattern, host_entries):
    """The indexes go into use when the list scans read many times the request (8 streams: 24 GPU entries, and a
    host tier). No admission reads more tokens than the same admission with the list scans, also the
    admissions that make the indexes, except for one walk of the request through each index (at most 2 slices of
    the request each): the pending entries go into the trees a part at a time, with the tokens that the calls read
    less than the list scans, and the calls compare the other pending entries as the list scans do. The slowest
    admission reads no more than that of the list scans, and the last 20 admissions read less."""
    reqs = _requests(pattern, 3000, 8, 80)
    reads = {}
    for cls, host_cls in ((PrefixCache, HostTier), (OldPrefixCache, OldHostTier)):
        host = host_cls(10_000, host_entries, 16) if host_entries else None
        cache = cls(BlockAllocator(10_000), SlotAllocator(25), 24, host)
        reads[cls] = [_admit(cache, Counted(t + 0 for t in key), list(answer)) for key, answer in reqs]
        if cls is PrefixCache:
            final = cache
    new, old = reads[PrefixCache], reads[OldPrefixCache]
    walks = 2 if host_entries else 1
    assert final.made() is not None
    for i, (key, _) in enumerate(reqs):
        assert new[i] <= old[i] + 2 * walks * len(key), (i, new[i], old[i])
    assert max(new) <= max(old)
    assert sum(new[-20:]) < sum(old[-20:])
