"""The fit of a Hub repository before its download, from the headers of its files.

The check reads the first bytes of each weight file with HTTP range requests (at most HEADER_CAP bytes for each
file, and only until the header is complete) and writes them into a folder of sparse files of the real sizes: the
header at its place, the rest a hole that takes no disk space. That folder holds the same headers as the folder that
Download makes, so the planner of the folders on this machine (planner.count_plans) plans it, and the GPU columns of
the check are the columns that the Installed tab shows after the download.

Header reads go to HUB_URL also when downloads go through a mirror: a caching mirror can fetch the whole file to
answer a range request (a header read of a few MB would then pull a file of many GB into the mirror)."""

from __future__ import annotations

import os
import struct
from pathlib import Path

HUB_URL = "https://huggingface.co"
"""The public Hugging Face Hub, where the check reads the file headers."""

HEADER_CAP = 32 << 20
"""The most bytes that the check reads from one weight file. The largest headers are those of the first GGUF file
of a model with a large vocabulary: its tokens and merges (Qwen4, 248K tokens: 10 MB; Mistral 5 Nano: 17 MB). Other
files of the same check skip those arrays (read_ggufs). A header that does not end within the cap is not read."""

FIRST_READ = 128 << 10
"""The bytes of the first range request of a file. Most headers end before this (safetensors files, later GGUF
shards, vision projector files)."""

JUMP_READ = 16 << 10
"""The bytes of the first range request after a skipped array (later requests of a part double in size)."""

SMALL_FILE = 512 << 10
"""The largest configuration file (JSON) that the check reads in full; larger files (tokenizers) stay empty."""

TOKENIZER_KEYS = "tokenizer.ggml."
"""The GGUF metadata keys of the tokenizer: their numeric arrays are skipped, and their string arrays of the same
count and length as in another file of the same check are skipped too (the variants of a repository share them):
the folder then takes the bytes of that file's array (some families read the vocabulary, for example the image
tokens of Mistral 5 Nano)."""


class HeaderCap(ValueError):
    """The header of a file does not end within HEADER_CAP bytes."""


class Ranged:
    """Range reads of one Hub file: f is a file object of HfFileSystem opened with cache_type "none" (each read is one
    range request of the bytes asked for). read counts the bytes; a read past cap (default HEADER_CAP) raises
    HeaderCap."""

    def __init__(self, f, size: int, cap: int | None = None):
        self.f, self.size, self.cap, self.read = f, size, HEADER_CAP if cap is None else cap, 0

    def at(self, pos: int, n: int) -> bytes:
        """The bytes from pos, at most n (fewer at the end of the file)."""
        n = min(n, self.size - pos)
        if n <= 0:
            return b""
        if self.read + n > self.cap:
            raise HeaderCap(f"the header is larger than {self.cap >> 20} MB")
        self.f.seek(pos)
        data = self.f.read(n)
        self.read += len(data)
        return data


class _Cursor:
    """A forward reader of a Ranged file: take and skip read the bytes on demand (more at once as the header grows),
    jump moves past bytes without a read. segments are the bytes read: [(offset, bytes)]."""

    def __init__(self, r: Ranged):
        self.r, self.segs, self.start, self.pos, self.buf = r, [], 0, 0, bytearray()

    def need(self, n: int) -> None:
        from ..gguf import TruncatedHeader

        have = self.start + len(self.buf)
        if self.pos + n <= have:
            return
        want = self.pos + n - have
        step = min(2 << 20, len(self.buf)) if self.buf else JUMP_READ if self.segs else FIRST_READ
        more = max(want, min(self.r.cap - self.r.read, step))
        got = self.r.at(have, more)
        self.buf += got
        if self.pos + n > self.start + len(self.buf):
            raise TruncatedHeader("the GGUF header ends before its last field (a truncated or partial file)")

    def take(self, fmt: str):
        size = struct.calcsize("<" + fmt)
        self.need(size)
        v = struct.unpack_from("<" + fmt, self.buf, self.pos - self.start)
        self.pos += size
        return v[0] if len(v) == 1 else v

    def raw(self, n: int) -> bytes:
        self.need(n)
        out = bytes(self.buf[self.pos - self.start:self.pos - self.start + n])
        self.pos += n
        return out

    def string(self) -> str:
        return self.raw(self.take("Q")).decode("utf-8", "replace")

    def jump(self, to: int) -> None:
        if to <= self.start + len(self.buf):
            self.pos = to
            return
        self.segs.append((self.start, bytes(self.buf)))
        self.start = self.pos = to
        self.buf = bytearray()

    def segments(self) -> list[tuple[int, bytes]]:
        return self.segs + [(self.start, bytes(self.buf))]


class _RefMismatch(ValueError):
    """A skipped tokenizer array of a file is not the one of the reference file."""


def gguf_head(r: Ranged, refs: dict | None = None):
    """(metadata, tensors [(name, dims, type name or None)], segments, fillers, refs) of the GGUF file of r, from its
    header. The numeric arrays of the tokenizer (TOKENIZER_KEYS) are skipped (metadata None); a string array of the
    tokenizer with the count of refs[key] (count, length, bytes, next key) is skipped by its length, and the next key
    must be the next key of the reference (else _RefMismatch). fillers: (offset, bytes) of the skipped string arrays,
    with the bytes of the reference. refs out: the string arrays of the tokenizer that this file read. The tensors
    must end within the file (else ValueError)."""
    import numpy as np

    from ..gguf import _VALUE_TYPES, BLOCKS, TYPE_NAMES, ggml_dims

    refs = refs or {}
    c = _Cursor(r)
    if c.take("4s") != b"GGUF":
        raise ValueError("not a GGUF file")
    if c.take("I") != 3:
        raise ValueError("only GGUF version 3 is read")
    n_tensors, n_kv = c.take("Q"), c.take("Q")
    meta, fillers, found, expect, last = {}, [], {}, None, None

    def value(t: int):
        if t in _VALUE_TYPES:
            return c.take(_VALUE_TYPES[t])
        if t == 8:
            return c.string()
        if t == 9:
            item, n = c.take("I"), c.take("Q")
            if item in _VALUE_TYPES and item != 7:
                size = struct.calcsize("<" + _VALUE_TYPES[item])
                return np.frombuffer(c.raw(n * size), dtype=np.dtype("<" + _VALUE_TYPES[item]), count=n)
            return [value(item) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {t}")

    for _ in range(n_kv):
        key = c.string()
        if expect is not None and key != expect:
            raise _RefMismatch(f"{key} where {expect} was expected")
        expect = None
        if last is not None:
            found[last] = (*found[last], key)
            last = None
        t = c.take("I")
        if t == 9 and key.startswith(TOKENIZER_KEYS):
            at = c.pos
            item, n = c.take("I"), c.take("Q")
            if item in _VALUE_TYPES and item != 7:
                c.jump(c.pos + n * struct.calcsize("<" + _VALUE_TYPES[item]))
                meta[key] = None
                continue
            if item == 8:
                begin = c.pos
                ref = refs.get(key)
                if ref is not None and ref[0] == n:
                    c.jump(begin + ref[1])
                    fillers.append((begin, ref[2]))
                    expect = ref[3]
                else:
                    for _ in range(n):
                        c.raw(c.take("Q"))
                    found[key] = (n, c.pos - begin, bytes(c.buf[begin - c.start:c.pos - c.start]))
                    last = key
                meta[key] = None
                continue
            c.pos = at
        meta[key] = value(t)
    if expect is not None or last is not None:
        if expect not in (None, ""):
            raise _RefMismatch(f"the tensors where {expect} was expected")
        if last is not None:
            found[last] = (*found[last], "")
    tensors, ends = [], []
    for _ in range(n_tensors):
        name = c.string()
        dims = ggml_dims(tuple(c.take("Q") for _ in range(c.take("I"))))
        kind = TYPE_NAMES.get(c.take("I"))
        offset = c.take("Q")
        tensors.append((name, dims, kind))
        if kind in BLOCKS:
            values, size = BLOCKS[kind]
            rows = 1
            for d in dims[1:]:
                rows *= d
            ends.append(offset + -(-dims[0] // values) * size * rows)
    align = int(meta.get("general.alignment") or 32)
    data = -(-c.pos // align) * align
    if ends and data + max(ends) > r.size:
        raise ValueError("the tensors of the header run past the end of the file")
    return meta, tensors, c.segments(), fillers, found


def read_gguf(open_file, path: str, size: int, refs: dict | None = None):
    """gguf_head of a Hub file (open_file(path): its file object), with refs when they match, else again without
    them. Returns (gguf_head's result, bytes read)."""
    used = 0
    if refs:
        r = Ranged(open_file(path), size)
        try:
            return gguf_head(r, refs), r.read
        except _RefMismatch:
            used = r.read
    r = Ranged(open_file(path), size, HEADER_CAP - used)
    return gguf_head(r), used + r.read


def safetensors_head(open_file, path: str, size: int) -> tuple[list[tuple[int, bytes]], int]:
    """([(0, header bytes)], bytes read) of a safetensors file on the Hub: its 8-byte length and JSON header."""
    r = Ranged(open_file(path), size)
    head = r.at(0, FIRST_READ)
    if len(head) < 8:
        raise ValueError("the safetensors file is shorter than its header length")
    n = struct.unpack_from("<Q", head)[0] + 8
    if n > size:
        raise ValueError(f"the header length {n} is beyond the end of the file ({size} bytes)")
    if n > len(head):
        head += r.at(len(head), n - len(head))
    return [(0, bytes(head[:n]))], r.read


def write_sparse(path: Path, size: int, segments, fillers=()) -> None:
    """A file of size bytes at path with the bytes of segments and then those of fillers (gguf_head) at their
    offsets, and holes elsewhere. Raises OSError when the file system does not keep holes (the file is removed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(path, "wb") as f:
        for start, data in segments:
            f.seek(start)
            f.write(data)
            written += len(data)
        for start, data in fillers:
            f.seek(start)
            f.write(data)
            written += len(data)
        f.truncate(size)
    if os.stat(path).st_blocks * 512 > written + (64 << 20):
        path.unlink()
        raise OSError(f"the file system of {path.parent} does not keep sparse files")


def hub_files(token: str | None = None):
    """open_file(path) for range reads of Hub files ("owner/name@revision/file") at HUB_URL: a file object of
    HfFileSystem with cache_type "none", whose reads are range requests of the bytes asked for."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(endpoint=HUB_URL, token=token or None)
    return lambda path: fs.open(path, "rb", block_size=FIRST_READ, cache_type="none")


def read_ggufs(open_file, paths: list[str], sizes: dict[str, int], workers: int = 8) -> tuple[dict, int]:
    """({path: (metadata, tensors, segments, fillers) or the exception of its read}, bytes read) of GGUF files on the
    Hub. The first file of a model (the one with the tokenizer) is read first; the other files skip the tokenizer
    arrays that it read (read_gguf)."""
    import re
    from concurrent.futures import ThreadPoolExecutor

    from .models import hub_errors

    def first(p: str) -> bool:
        m = re.search(r"-(\d{5})-of-\d{5}\.gguf$", p)
        return not m or int(m.group(1)) == 1

    out, total, refs = {}, 0, {}

    def one(p: str, with_refs: dict):
        try:
            (meta, tensors, segs, fillers, found), used = read_gguf(open_file, p, sizes[p], with_refs)
            return p, (meta, tensors, segs, fillers), used, found
        except hub_errors() as e:
            return p, e, 0, {}

    lead = next((p for p in paths if first(p)), None)
    rest = [p for p in paths if p != lead]
    if lead is not None:
        p, got, used, refs = one(lead, {})
        out[p], total = got, used
    with ThreadPoolExecutor(workers) as pool:
        for p, got, used, _ in pool.map(lambda q: one(q, refs if first(q) else {}), rest):
            out[p] = got
            total += used
    return out, total


def read_safetensors(open_file, paths: list[str], sizes: dict[str, int], workers: int = 8) -> tuple[dict, int]:
    """({path: segments of safetensors_head}, bytes read) of safetensors files on the Hub, workers at a time. The
    first failed read raises its exception."""
    from concurrent.futures import ThreadPoolExecutor

    out, total = {}, 0
    with ThreadPoolExecutor(workers) as pool:
        for p, (segs, used) in zip(paths, pool.map(lambda q: safetensors_head(open_file, q, sizes[q]), paths)):
            out[p] = segs
            total += used
    return out, total
