"""Parallel reads of mapped model files (seventy.mapped): fill and prefetch give the bytes of the mapping for slices
of every shape (with pieces much smaller than the slices, so that many preads run at once), the note of a mapping
goes away with it, and GGUF reads through the parallel path give what they gave through page faults."""

import gc
import mmap

import numpy as np
import pytest
import torch

from seventy import gguf, mapped


@pytest.fixture
def small_pieces(monkeypatch):
    """Parallel reads for every slice, in pieces of 4 KiB + 3 bytes (pieces that do not end on pages)."""
    monkeypatch.setattr(mapped, "READ_MIN", 0)
    monkeypatch.setattr(mapped, "READ_PIECE", 4099)


def _mapping(path, size: int, seed: int = 0):
    """(mapping, its bytes, the data written) of a file of size random bytes, mapped and registered as GGUFFile maps
    its file (mapped.bytes_of: the array that torch.from_numpy takes without a warning)."""
    data = np.random.default_rng(seed).integers(0, 256, size, dtype=np.uint8)
    path.write_bytes(data.tobytes())
    with open(path, "rb") as f:
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    mapped.register(buf, path)
    return buf, mapped.bytes_of(buf), data


def test_fill_and_prefetch_give_the_mapped_bytes(tmp_path, small_pieces):
    buf, arr, data = _mapping(tmp_path / "f.bin", 300_001)
    rows = arr[: 300_000].reshape(1000, 300)
    cases = [arr[17:250_017], rows[3:900], rows[5:6], arr[299_000:], rows[:, 10:20], rows[::2], arr[:0]]
    for view in cases:
        before = np.array(view)
        mapped.prefetch(view)
        assert np.array_equal(np.array(view), before)
    path = str(tmp_path / "f.bin")
    assert mapped.locate(rows[3:900]) == (path, 900, 897 * 300)
    assert mapped.locate(rows[:, 10:20]) == (path, 10, 999 * 300 + 10)
    assert mapped.locate(np.arange(10)) is None and mapped.locate(rows[::-1]) is None
    for offset, size in ((5, 123_457), (0, 300_001), (299_990, 11), (4099, 4099 * 7)):
        out = np.zeros(size, dtype=np.uint8)
        mapped.fill(out, path, offset)
        assert np.array_equal(out, data[offset : offset + size])
    with pytest.raises(OSError, match="ended"):
        mapped.fill(np.zeros(100, dtype=np.uint8), path, 300_000)
    del rows, cases, view, arr
    buf.close()


def test_the_note_of_a_mapping_goes_with_it(tmp_path):
    buf, arr, _ = _mapping(tmp_path / "g.bin", 10_000, 1)
    base = arr.ctypes.data
    assert base in mapped._maps
    view = arr[100:200]
    del arr, buf
    gc.collect()
    assert base in mapped._maps and mapped.locate(view) is not None
    del view
    gc.collect()
    assert base not in mapped._maps


def _q8_0(x: np.ndarray) -> np.ndarray:
    rows, k = x.shape
    v = x.reshape(rows, k // 32, 32)
    d = np.abs(v).max(axis=2, keepdims=True) / 127.0
    q = np.round(v / np.where(d == 0, 1, d)).astype(np.int8)
    out = np.empty((rows, k // 32, 34), dtype=np.uint8)
    out[:, :, :2] = d.astype(np.float16).view(np.uint8).reshape(rows, k // 32, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.reshape(rows, -1)


def test_gguf_reads_through_parallel_reads_give_the_same_values(tmp_path, monkeypatch):
    """GGUFCheckpoint row, column and ordered parts of Q8_0 weights in their blocks, and dequantized tensors, read
    through the parallel path (every slice) equal those read through page faults (no slice)."""
    from test_gguf import _write_meta

    rng = np.random.default_rng(3)
    G, R, kd, vd, h, inter = 2, 3, 32, 32, 64, 96
    qkv = rng.standard_normal((2 * G * kd + G * R * vd, h)).astype(np.float32)
    down = rng.standard_normal((h, inter)).astype(np.float32)
    raw = {"attn_qkv.weight": qkv, "ffn_down.weight": down}
    tensors = [(f"blk.0.{k}", tuple(reversed(v.shape)), "Q8_0", _q8_0(v).tobytes()) for k, v in raw.items()]
    meta = {"general.architecture": "qwen35", "qwen35.ssm.group_count": G, "qwen35.ssm.time_step_rank": G * R,
            "qwen35.ssm.state_size": kd, "qwen35.ssm.inner_size": G * R * vd, "qwen35.block_count": 1}
    _write_meta(tmp_path / "m.gguf", meta, tensors)
    p = "model.language_model.layers.0."
    results = []
    for least in (1 << 40, 0):
        monkeypatch.setattr(mapped, "READ_MIN", least)
        monkeypatch.setattr(mapped, "READ_PIECE", 1000)
        ckpt = gguf.GGUFCheckpoint(tmp_path)
        got = [ckpt.gguf_part(p + "linear_attn.in_proj_qkv", rows=(32, 96))[0],
               ckpt.gguf_part(p + "linear_attn.in_proj_qkv", rows=(200, 260))[0],
               ckpt.gguf_part(p + "mlp.down_proj", cols=(32, 96))[0],
               ckpt.linear_part(p + "mlp.down_proj").numpy(), ckpt.tensor(p + "linear_attn.in_proj_qkv.weight").numpy()]
        results.append(got)
    for a, b in zip(*results):
        assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.gpu
def test_upload_of_a_mapped_slice_reads_it_in_parallel(tmp_path, small_pieces):
    """seventy.upload.to_device of a slice of a mapping (its pinned buffers filled by parallel preads) gives the bytes
    of Tensor.to, for slices of one and of several pinned buffers."""
    from seventy import upload

    _, arr, _ = _mapping(tmp_path / "u.bin", upload.CHUNK_BYTES * 2 + 77_777, 2)
    for view in (arr[1 : upload.CHUNK_BYTES * 2 + 70_001], arr[: (1 << 20) + 5]):
        got = upload.to_device(torch.from_numpy(view), "cuda:0")
        assert torch.equal(got.cpu(), torch.from_numpy(np.array(view)))
    upload.release()
