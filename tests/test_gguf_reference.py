"""seventy.gguf.dequantize against llama.cpp's reference decoder for every block type of gguf.BLOCKS.

tests/data/gguf_reference.json holds SHA-256 sums of the FP32 values that ggml's C functions dequantize_row_*
(ggml/src/ggml-quants.c, MIT License) give for the blocks of reference_blocks: 32 parts per type, enough blocks to
reach every entry of the codebooks. tests/make_gguf_reference.py writes the file from a llama.cpp source tree (and
compares gguf-py's quants.dequantize when it is there). The values must be FP32 and equal bit for bit, the sign of
zeros included. The float types are checked against Python's struct module."""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from seventy import gguf

REFERENCE = Path(__file__).parent / "data" / "gguf_reference.json"
PARTS = 32
"""Parts per type, each with its own sum (a failure names the part)."""
FP16_FIELDS = {"Q6_K": [208], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q4_1": [0, 2], "Q5_1": [0, 2], "Q2_K": [80, 82],
               "Q3_K": [108], "IQ1_M": [], "MXFP4": [], "NVFP4": [], "F8_E4M3": []}
"""Byte offsets of the FP16 fields of a block (d, dmin, m); the other types have one at offset 0. F8_E4M3 (one byte
per value, no scale) has none: its reference blocks are all 256 bytes, NaN codes included."""
QUANT_TYPES = [kind for kind in gguf.BLOCKS if kind not in gguf.FLOAT_TYPES]


def block_count(kind: str) -> int:
    """Blocks of reference_blocks: 2048 of the 256-value types (65536 codebook picks of 8 values), else 8192."""
    return 2048 if gguf.BLOCKS[kind][0] == 256 else 8192


def reference_blocks(kind: str) -> np.ndarray:
    """block_count(kind) blocks of kind, uint8 [blocks, bytes]: bytes of NumPy's legacy generator (MT19937, a frozen
    stream) with seed = the block size, then each FP16 field with the exponent bits 01001 (a finite value of either
    sign, 2^-6 to 2^-5), the composed FP16 scale of IQ1_M the same, and MXFP4's scale byte in 118 .. 127."""
    values, size = gguf.BLOCKS[kind]
    count = block_count(kind)
    b = np.frombuffer(np.random.RandomState(size).bytes(count * size), dtype=np.uint8).reshape(count, size).copy()
    for at in FP16_FIELDS.get(kind, [0]):
        h = b[:, at : at + 2].copy().view("<u2")
        b[:, at : at + 2] = ((h & 0x83FF) | 0x2400).view(np.uint8)
    if kind == "IQ1_M":
        sc = b[:, 48:56].copy().view("<u2")
        sc[:, 3] = (sc[:, 3] & 0x0FFF) | 0x2000 | (sc[:, 3] & 0x8000)
        sc[:, 2] = (sc[:, 2] & 0x0FFF) | 0x4000 | (sc[:, 2] & 0x3000)
        b[:, 48:56] = sc.view(np.uint8)
    if kind == "MXFP4":
        b[:, 0] = 118 + b[:, 0] % 10
    return b


def part_sums(values: np.ndarray) -> list[str]:
    """The SHA-256 sums of the PARTS equal parts of FP32 values [blocks, block values] (little-endian bytes; every
    NaN as 0x7fc00000)."""
    v = np.ascontiguousarray(values, dtype="<f4").copy()
    v.view("<u4")[np.isnan(v)] = 0x7FC00000
    return [hashlib.sha256(part.tobytes()).hexdigest() for part in np.split(v, PARTS)]


def test_the_reference_file_has_every_block_type():
    ref = json.loads(REFERENCE.read_text())
    assert sorted(ref["types"]) == sorted(QUANT_TYPES)
    assert "ggml-quants.c" in ref["source"]
    for kind in QUANT_TYPES:
        assert ref["types"][kind]["blocks"] == block_count(kind) and len(ref["types"][kind]["sha256"]) == PARTS


@pytest.mark.parametrize("kind", QUANT_TYPES)
def test_dequantize_gives_the_bits_of_the_ggml_reference(kind):
    ref = json.loads(REFERENCE.read_text())["types"][kind]
    blocks = reference_blocks(kind)
    assert hashlib.sha256(blocks.tobytes()).hexdigest() == ref["input_sha256"], "the test blocks changed"
    got = gguf.dequantize(blocks, kind)
    assert got.shape == (blocks.shape[0], gguf.BLOCKS[kind][0])
    assert got.dtype == np.float32, f"{kind}: {got.dtype} values, not FP32"
    sums = part_sums(got)
    wrong = [i for i in range(PARTS) if sums[i] != ref["sha256"][i]]
    assert not wrong, f"{kind}: parts {wrong} of {PARTS} differ from ggml's dequantize_row"


def test_the_reference_blocks_reach_every_entry_of_the_largest_codebooks():
    """IQ1_S and IQ1_M pick 8 values with an 11-bit index (8 bits of qs, 3 of qh): the blocks use all 2048 entries."""
    b = reference_blocks("IQ1_S")
    qs, qh = b[:, 2:34].astype(np.int32).reshape(-1, 8, 4), b[:, 34:50].copy().view("<u2").astype(np.int32)
    index = qs | (((qh[:, :, None] >> (3 * np.arange(4))) & 7) << 8)
    assert len(np.unique(index)) == 2048
    b = reference_blocks("IQ1_M")
    qs, qh = b[:, 0:32].astype(np.int32).reshape(-1, 16, 2), b[:, 32:48].astype(np.int32)
    index = qs | (((qh[:, :, None] >> (4 * np.arange(2))) & 7) << 8)
    assert len(np.unique(index)) == 2048


def test_float_types_against_struct():
    rng = np.random.RandomState(7)
    raw = rng.bytes(4 * 4096)
    f32 = np.array(struct.unpack("<4096f", raw), dtype=np.float32)
    got = gguf.dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(64, -1), "F32")
    assert got.dtype == np.float32 and np.array_equal(got.reshape(-1), f32, equal_nan=True)
    raw = rng.bytes(2 * 4096)
    f16 = np.array(struct.unpack("<4096e", raw), dtype=np.float32)
    got = gguf.dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(64, -1), "F16")
    assert got.dtype == np.float32 and np.array_equal(got.reshape(-1), f16, equal_nan=True)
    words = struct.unpack("<4096H", raw)
    bf16 = np.array(struct.unpack("<4096f", struct.pack("<4096I", *(w << 16 for w in words))), dtype=np.float32)
    got = gguf.dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(64, -1), "BF16")
    assert got.dtype == np.float32 and np.array_equal(got.reshape(-1), bf16, equal_nan=True)
    assert np.signbit(got.reshape(-1)[~np.isnan(bf16)]).tolist() == np.signbit(bf16[~np.isnan(bf16)]).tolist()
