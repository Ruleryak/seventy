"""Parallel reads of memory-mapped model files.

A loader that copies a slice of a mapped file touches its pages one after the other: each page fault reads the
file's readahead window (128 KiB on NFS by default) and waits for it, so a network disk has one small request in
flight. Over a 1 Gbit/s link, 1 GiB of a Mistral 5 Nano GGUF file came at 80 MB/s through page faults in one
process and at 104 MB/s in three at once (the ranks of a 3-GPU start). 8 preads of 4 MiB at once took it at 108
and 112 MB/s into a new array, at 100 and 112 MB/s into 32 MiB buffers (fill), and at 93 and 109 MB/s with
prefetch and then the copy: about what the link carries.

The files register their mappings here (register). fill reads a file range into a caller's buffer with
READ_THREADS threads of READ_PIECE-byte preads (seventy.upload fills its pinned buffers so when it copies a slice
of a mapping to a GPU); prefetch reads a slice into the page cache the same way before the caller copies it
through the mapping (each thread reads into its own READ_PIECE buffer, so the process memory stays the same).
Slices under READ_MIN bytes, and arrays outside the registered mappings, are copied through the mapping as before.
The bytes are those of the mapping.
"""

from __future__ import annotations

import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np

READ_THREADS = 8
"""Preads in flight at once."""
READ_PIECE = 4 << 20
"""Bytes per pread."""
READ_MIN = 8 << 20
"""Slices under this many bytes are copied through the mapping."""

_maps: dict[int, tuple[int, str]] = {}
_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None
_scratch = threading.local()


def register(buffer, path) -> None:
    """Note that buffer (an mmap.mmap of the whole file at path) maps path from its first byte. The note goes away
    when the mapping does (no array refers to it any more)."""
    if len(buffer) == 0:
        return
    base = np.frombuffer(buffer, dtype=np.uint8).ctypes.data
    with _lock:
        _maps[base] = (len(buffer), os.fspath(path))
    weakref.finalize(buffer, _forget, base)


def bytes_of(buffer) -> np.ndarray:
    """All bytes of a read-only mapping (an mmap.mmap with ACCESS_READ) as a uint8 array that torch.from_numpy takes
    without a warning. A NumPy array over such a mapping is not writable, and PyTorch, which has no read-only tensors,
    warns for it ("The given NumPy array is not writable"). This array has the same addresses and is flagged
    writable, but the pages stay read-only (PROT_READ): a write through it or through a tensor over it stops the
    process with SIGSEGV and never changes the file. No byte is copied. Its base keeps an export of the mapping, so
    the mapping stays open (mmap.close fails) while an array or tensor over it lives."""
    import ctypes

    exported = np.frombuffer(buffer, dtype=np.uint8)
    raw = (ctypes.c_uint8 * exported.size).from_address(exported.ctypes.data)
    raw.exported = exported
    return np.frombuffer(raw, dtype=np.uint8)


def _forget(base: int) -> None:
    with _lock:
        _maps.pop(base, None)


def locate(array: np.ndarray) -> tuple[str, int, int] | None:
    """(path, offset, bytes) of the file range from the first to the last byte of array, or None when array is
    empty, has a negative stride, or is not inside a registered mapping."""
    if array.size == 0 or any(s < 0 for s in array.strides):
        return None
    first = array.ctypes.data
    last = first + sum((n - 1) * s for n, s in zip(array.shape, array.strides)) + array.itemsize
    with _lock:
        for base, (size, path) in _maps.items():
            if base <= first and last <= base + size:
                return path, first - base, last - first
    return None


def _executor() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(READ_THREADS, thread_name_prefix="seventy-read")
    return _pool


def _read_into(fd: int, view: memoryview, offset: int) -> None:
    done = 0
    while done < len(view):
        got = os.preadv(fd, [view[done:]], offset + done)
        if got <= 0:
            raise OSError(f"the file ended {len(view) - done} bytes before the mapped range did")
        done += got


def fill(dst: np.ndarray, path: str, offset: int) -> None:
    """Read len(dst) bytes of path from offset into dst (contiguous uint8) with READ_PIECE-byte preads in
    READ_THREADS threads."""
    view = memoryview(dst).cast("B")
    fd = os.open(path, os.O_RDONLY)
    try:
        jobs = [_executor().submit(_read_into, fd, view[a : a + READ_PIECE], offset + a)
                for a in range(0, len(view), READ_PIECE)]
        for job in jobs:
            job.result()
    finally:
        os.close(fd)


def _touch(fd: int, offset: int, nbytes: int) -> None:
    buf = getattr(_scratch, "buffer", None)
    if buf is None:
        buf = _scratch.buffer = memoryview(bytearray(READ_PIECE))
    _read_into(fd, buf[:nbytes], offset)


def prefetch(array: np.ndarray) -> None:
    """Read the file range under array (a slice of a registered mapping of at least READ_MIN bytes; else nothing)
    into the page cache with parallel preads, so that a copy through the mapping that follows does not wait for
    page faults."""
    place = locate(array) if array.nbytes >= READ_MIN else None
    if place is None:
        return
    path, offset, nbytes = place
    fd = os.open(path, os.O_RDONLY)
    try:
        jobs = [_executor().submit(_touch, fd, offset + a, min(READ_PIECE, nbytes - a))
                for a in range(0, nbytes, READ_PIECE)]
        for job in jobs:
            job.result()
    finally:
        os.close(fd)
