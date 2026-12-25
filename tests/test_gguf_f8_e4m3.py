"""GGML type 43, F8_E4M3 (one OCP FP8 E4M3 byte per value, no block scale), as llama.cpp's converter writes it for the
PLE n-gram table of an FP8 checkpoint (qwen4exp: per_layer_token_embd.weight with the F32 scale
per_layer_token_embd.scale, which llama.cpp applies to the gathered rows):

- the CPU decoder gives the values of ggml_f8_e4m3_to_fp32 (ggml/src/ggml-impl.h) for all 256 bytes, bit for bit;
- the n-gram table of a GGUF file gives its rows times the scale, on the CPU (NGramTable.rows) and on the GPU (the
  gather kernel of FP8 tables, ROW_E4M3, then the scale);
- the check of a repository on the Hub accepts a variant with such a table (host memory: one byte per value) and
  refuses a variant with the type in another tensor, as the reader does.

The test files are written with the type id 43 itself, so that a reader without the type fails these tests."""
import io
import struct

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.ops import kernels_available

GPU = torch.cuda.is_available() and kernels_available()
F8_E4M3 = 43
"""The GGML type id of F8_E4M3 (ggml/include/ggml.h, enum ggml_type)."""
F32, Q8_0 = 0, 8
TABLE = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
DIM, SIZES, OFFSETS = 16, [11, 13], [0, 11]
ROWS = sum(SIZES)
SCALE = np.float32(0.0123)
CODES = (np.arange(ROWS * DIM) % 256).astype(np.uint8).reshape(ROWS, DIM)
"""The table's bytes: every one of the 256 bytes, NaN codes included."""


def ggml_e4m3(codes: np.ndarray) -> np.ndarray:
    """ggml_f8_e4m3_to_fp32 step by step on FP32 bits: 0x7F and 0xFF give NAN; exponent field E = 0 gives M / 512; else
    the FP32 bits (E + 120) << 23 | M << 20; then bit 7 of the byte as the sign bit."""
    x = codes.astype(np.uint32)
    ax = x & 0x7F
    exp, man = (ax >> 3) & 0xF, ax & 0x7
    normal = np.ascontiguousarray(((exp + 120) << 23) | (man << 20), dtype=np.uint32).view(np.float32)
    value = np.where(exp == 0, man.astype(np.float32) * np.float32(1.0 / 512.0), normal).astype(np.float32)
    signed = (value.view(np.uint32) | ((x & 0x80) << 24)).astype(np.uint32).view(np.float32)
    return np.where(ax == 0x7F, np.float32(np.nan), signed)


def _string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write(path, metadata: dict, tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> bytes:
    """A GGUF v3 file with string, uint32 and int64-array metadata and tensors (name, dims fastest first, GGML type
    id, raw bytes); returns its bytes."""
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        head += _string(k)
        if isinstance(v, str):
            head += struct.pack("<I", 8) + _string(v)
        elif isinstance(v, list):
            head += struct.pack("<IIQ", 9, 11, len(v)) + b"".join(struct.pack("<q", x) for x in v)
        else:
            head += struct.pack("<II", 4, v)
    offset = 0
    for name, dims, kind, raw in tensors:
        head += _string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", kind, offset)
        offset += -(-len(raw) // 32) * 32
    head += b"\0" * (-len(head) % 32)
    data = head + b"".join(raw + b"\0" * (-len(raw) % 32) for _, _, _, raw in tensors)
    path.write_bytes(data)
    return data


def table_tensors(scale=SCALE) -> list:
    """The PLE table of CODES as F8_E4M3 and its F32 scale."""
    return [("per_layer_token_embd.weight", (DIM, ROWS), F8_E4M3, CODES.tobytes()),
            ("per_layer_token_embd.scale", (1,), F32, np.float32(scale).tobytes())]


def ple_model(folder) -> gguf.GGUFCheckpoint:
    """A qwen4exp GGUF model with one PLE layer (two heads of SIZES rows) and its F8_E4M3 table."""
    meta = {"general.architecture": "qwen4exp", "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 2,
            "qwen4exp.ssm.state_size": 4, "qwen4exp.ssm.inner_size": 8, "qwen4exp.block_count": 1,
            "qwen4exp.ple.layers": [0], "qwen4exp.ple.layer_multipliers": [3, 5, 7],
            "qwen4exp.ple.head_vocab_sizes": SIZES, "qwen4exp.ple.head_offsets": OFFSETS}
    write(folder / "m.gguf", meta, table_tensors())
    return gguf.GGUFCheckpoint(folder)


def test_every_byte_decodes_as_ggml_decodes_it():
    """The 256 bytes give ggml's FP32 bits (the sign of zero included; NaN for 0x7F and 0xFF only; 448 the largest
    value), which are also PyTorch's float8_e4m3fn values."""
    codes = np.arange(256, dtype=np.uint8).reshape(2, 128)
    got = gguf.dequantize(codes, "F8_E4M3")
    want = ggml_e4m3(codes)
    assert got.dtype == np.float32 and got.shape == (2, 128)
    nan = np.isnan(want)
    assert np.flatnonzero(nan).tolist() == [0x7F, 0xFF] and np.array_equal(np.isnan(got), nan)
    assert np.array_equal(got.view(np.uint32)[~nan], want.view(np.uint32)[~nan])
    assert got.reshape(-1)[0x7E] == 448 and got.reshape(-1)[0xFE] == -448 and np.signbit(got.reshape(-1)[0x80])
    torch_values = torch.from_numpy(codes).view(torch.float8_e4m3fn).float().numpy()
    assert np.array_equal(torch_values.view(np.uint32)[~nan], want.view(np.uint32)[~nan])


def test_the_reader_takes_the_table_and_its_scale(tmp_path):
    """A file with the F8_E4M3 table reads as one byte per value; its scale is one F32 value."""
    write(tmp_path / "t.gguf", {"general.architecture": "qwen4exp"}, table_tensors())
    f = gguf.GGUFFile(tmp_path / "t.gguf")
    t = f.tensors["per_layer_token_embd.weight"]
    assert t.type == "F8_E4M3" and t.data.shape == (ROWS, DIM) and np.array_equal(t.data, CODES)
    assert gguf.tensor_problems([(n, x.dims, x.type) for n, x in f.tensors.items()]) == []


@pytest.mark.parametrize("scale, problem", [((1,), None), ((2,), "must be one F32 value"),
                                            ("F16", "must be one F32 value")])
def test_the_scale_of_the_table_is_one_f32_value(scale, problem):
    """llama.cpp's loader refuses a table scale that is not one F32 value; so does seventy (tensor_problems)."""
    dims, kind = (scale, "F32") if isinstance(scale, tuple) else ((1,), scale)
    tensors = [("per_layer_token_embd.weight", (DIM, ROWS), "F8_E4M3"), ("per_layer_token_embd.scale", dims, kind)]
    found = gguf.tensor_problems(tensors)
    assert found == [] if problem is None else (len(found) == 1 and problem in found[0])


def test_the_ple_table_of_a_gguf_file_gives_its_rows_times_the_scale(tmp_path):
    """NGramTable of a GGUF model with an F8_E4M3 table: one byte per value in the files, ggml's values times the
    scale in FP32 (as llama.cpp's ggml_scale after ggml_get_rows), and the gather kernel's type ROW_E4M3 with the scale
    for the GPU path."""
    from seventy.model.qwen4_exp import NGramTable

    ckpt = ple_model(tmp_path)
    table = NGramTable(ckpt, TABLE)
    assert (table.dim, table.num_rows, table.nbytes) == (DIM, ROWS, ROWS * DIM)
    assert table.gguf_kind() == {"kind": "ROW_E4M3", "scale": float(SCALE)}
    ids = torch.tensor([[0, 23], [7, 16], [15, 11]], dtype=torch.int64)
    got = table.rows(ids)
    want = ggml_e4m3(CODES[ids.reshape(-1).numpy()]) * SCALE
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, torch.from_numpy(want), rtol=0, atol=0, equal_nan=True)


def test_the_hub_check_reads_the_table_only_where_the_engine_reads_it(tmp_path, monkeypatch):
    """check_gguf_remote: a variant with the F8_E4M3 table has no reason and counts the table in host memory at one
    byte per value (and its scale); a variant with an F8_E4M3 projection is refused with the reader's reason."""
    import huggingface_hub

    from seventy.panel import models

    q = np.zeros((4, 34), np.uint8)
    expert = ("blk.0.ffn_gate_exps.weight", (32, 2, 2), Q8_0, q.tobytes())
    meta = {"general.architecture": "qwen4exp"}
    files = {"NVFP4/M-NVFP4.gguf": write(tmp_path / "a.gguf", meta, [expert] + table_tensors()),
             "BAD/M-BAD.gguf": write(tmp_path / "b.gguf", meta, [expert, ("blk.0.attn_q.weight", (32, 4), F8_E4M3,
                                                                          bytes(128))])}
    with pytest.raises(ValueError, match="reads only for per_layer_token_embd.weight"):
        gguf.GGUFFile(tmp_path / "b.gguf")

    class Fs:
        def read_text(self, path):
            raise FileNotFoundError(path)

        def open(self, path, mode="rb", block_size=0):
            return io.BytesIO(files[path.split("/", 2)[2]])

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **kw: Fs())
    info = type("I", (), {"card_data": None})()
    sizes = {k: len(v) for k, v in files.items()}
    by = {}
    for only in ("NVFP4", "BAD"):
        check = models.check_gguf_remote("o/m", info, sizes, None, None, None, only=only)
        by[only] = next(v for v in check.details["variants"] if v["name"] == only)
    assert by["NVFP4"]["reasons"] == [] and by["NVFP4"]["host_bytes"] == ROWS * DIM + 4
    assert len(by["BAD"]["reasons"]) == 1 and "reads only for per_layer_token_embd.weight" in by["BAD"]["reasons"][0]


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
def test_the_gpu_gather_of_the_table_gives_the_cpu_rows(tmp_path):
    """The GPU path of the table (PLE._to_gpu: the gather kernel of NGramTable.gguf_kind, then the scale) gives the CPU
    rows in FP16 for every byte, NaN codes included."""
    from seventy.model.qwen4_exp import NGramTable
    from seventy.ops import kernels

    table = NGramTable(ple_model(tmp_path), TABLE)
    g = table.gguf_kind()
    raw = torch.from_numpy(np.array(table.gguf.data)).cuda()
    ids = torch.arange(ROWS, dtype=torch.int64).reshape(-1, 2)
    part = kernels.gguf_gather(ids.cuda(), 0, 2, raw, 0, DIM, g["kind"]) * g["scale"]
    want = table.rows(ids).reshape(ids.shape[0], 2 * DIM).half()
    torch.testing.assert_close(part.cpu(), want, rtol=0, atol=0, equal_nan=True)
