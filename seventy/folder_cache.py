"""Counts from the files of a model folder kept per state of those files (no PyTorch import).

The panel's plans read the same counts of a checkpoint many times (each GPU count, each share of experts in host
memory, each Guided choice), and each count reads every tensor name of the checkpoint's file headers: Qwen3.8
Flash-Next FP4 has about a million. per_folder_state keeps each count's result until a file of the folder changes.
"""

from __future__ import annotations

import functools
import inspect
import os
import stat
import threading
from collections import OrderedDict
from pathlib import Path


FOLDER_STATE_DEPTH = 3
"""The subfolder levels of a model folder that folder_state reads."""

FOLDER_CACHE_SIZE = 1024
"""The results that each count of per_folder_state keeps (the least recently used go first)."""

SETTINGS_PREFIX = "SEVENTY_"
"""The prefix of the environment variables that counts can read (memory.fp8_experts reads SEVENTY_FP8_EXPERTS, the
expert pool and cache settings change them in a start): their values are a part of each key of per_folder_state."""


def settings_state() -> tuple:
    """The environment variables that start with SETTINGS_PREFIX, with their values, sorted by name."""
    return tuple(sorted((k, os.environ[k]) for k in os.environ if k.startswith(SETTINGS_PREFIX)))


def folder_state(path: str | Path) -> tuple:
    """The state of the files of a model folder: (name in the folder, size, time of change, inode) of each file in
    it and in its subfolders down to FOLDER_STATE_DEPTH levels, links followed, hidden names (.git, .cache) left out;
    of the file itself when path is a file; None for no path (a count without a folder). A file that changes,
    comes or goes gives another state."""
    if path is None:
        return None
    out: list[tuple] = []

    def walk(folder: str, rel: str, depth: int) -> None:
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name)
        except OSError:
            return
        for e in entries:
            if e.name.startswith("."):
                continue
            name = f"{rel}{e.name}"
            try:
                st = e.stat()
            except OSError:
                out.append((name, None))
                continue
            if stat.S_ISDIR(st.st_mode):
                if depth < FOLDER_STATE_DEPTH:
                    walk(e.path, name + "/", depth + 1)
            else:
                out.append((name, st.st_size, st.st_mtime_ns, st.st_ino))

    p = os.fspath(path)
    try:
        st = os.stat(p)
    except OSError:
        return (p, None)
    if not stat.S_ISDIR(st.st_mode):
        return (p, st.st_size, st.st_mtime_ns, st.st_ino)
    walk(p, "", 0)
    return (p, tuple(out))


class _Kept:
    """The results of one count by key, the least recently used first, at most size (default FOLDER_CACHE_SIZE). A
    key that another thread computes now is waited for, not computed twice (the Start page asks for the plans of the
    GPU counts and for the Guided choices of the same model at once, and the panel's warm-up reads the same files)."""

    def __init__(self, size: int | None = None):
        self.data: OrderedDict = OrderedDict()
        self.busy: dict = {}
        self.lock = threading.Lock()
        self.size = size

    def get(self, key, make):
        """The result of key, from make() when no thread has it."""
        while True:
            with self.lock:
                if key in self.data:
                    self.data.move_to_end(key)
                    return self.data[key]
                done = self.busy.get(key)
                if done is None:
                    done = self.busy[key] = threading.Event()
                    break
            done.wait()
        try:
            got = make()
            with self.lock:
                self.data[key] = got
                if len(self.data) > (self.size or FOLDER_CACHE_SIZE):
                    self.data.popitem(last=False)
            return got
        finally:
            with self.lock:
                self.busy.pop(key, None)
            done.set()

    def clear(self) -> None:
        """Forget every result."""
        with self.lock:
            self.data.clear()


_FOLDER_CACHES: list[_Kept] = []


def per_folder_state(fn):
    """fn, a count from the files of the model folder given as its argument path, computed once per state of the
    folder's files (folder_state), arguments (with their defaults) and settings in the environment (settings_state):
    each plan of the panel needs the same counts many times (the GPU counts, the shares of experts in host memory, the
    Guided choices), and each count reads every tensor name of the checkpoint. A dict result is given as a copy.
    Arguments that cannot be hashed skip the cache; an error is not kept (the next call runs fn again).
    clear_folder_caches empties every such cache."""
    sig = inspect.signature(fn)
    kept = _Kept()

    @functools.wraps(fn)
    def cached(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        key = tuple(bound.arguments.items())
        try:
            hash(key)
        except TypeError:
            return fn(*args, **kwargs)
        got = kept.get((folder_state(bound.arguments["path"]), settings_state(), key),
                       lambda: fn(*bound.args, **bound.kwargs))
        return dict(got) if isinstance(got, dict) else got

    cached.cache_clear = kept.clear
    _FOLDER_CACHES.append(kept)
    return cached


def clear_folder_caches() -> None:
    """Empty the caches of per_folder_state (every count reads the headers again)."""
    for c in _FOLDER_CACHES:
        c.clear()


def kept_once(size: int):
    """functools.lru_cache(maxsize=size) of a function of hashable arguments, with the wait of _Kept: a call that
    another thread runs now with the same arguments waits for its result (the header reads of a checkpoint's files,
    which the requests and the panel's warm-up need at the same time)."""
    def wrap(fn):
        kept = _Kept(size)

        @functools.wraps(fn)
        def cached(*args):
            return kept.get(args, lambda: fn(*args))

        cached.cache_clear = kept.clear
        return cached
    return wrap
