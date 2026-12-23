"""Alignment of expert memory for the tiled GGUF kernels (csrc/gguf_gemv.cu): a Q6_KT row address carries its lane in
the low 6 bits, so every expert's blocks start at a multiple of 64 bytes. seventy.pinned.empty gives page-aligned host
memory for every size (a large NumPy buffer alone starts 16 bytes after a page), and moe.expert_table refuses an
address that is not aligned. CPU only: the page-lock calls of the CUDA runtime are stand-ins."""

import numpy as np
import pytest
import torch

from seventy import pinned
from seventy.model import moe


class _Runtime:
    """The two CUDA runtime calls of pinned.empty, with a record of the registered addresses."""

    def __init__(self):
        self.registered = []

    def cudaHostRegister(self, ptr, size, flags):
        self.registered.append((ptr, size))
        return 0

    def cudaHostUnregister(self, ptr):
        return 0


@pytest.mark.parametrize("size", [1, 63, 4096, 100_000, 3 << 20, (1 << 24) + 17, (1 << 26) + 6720])
def test_host_memory_starts_at_a_page_for_every_size(size, monkeypatch):
    rt = _Runtime()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    t = pinned.empty((size,))
    assert t.numel() == size and t.data_ptr() % pinned.ALIGN == 0
    assert rt.registered == [(t.data_ptr(), size)]
    assert pinned.ALIGN % moe.TILE_ALIGN == 0


def test_a_large_numpy_buffer_alone_is_not_aligned_for_tiles():
    """The cause of the wrong tile reads: the allocator's header puts a large NumPy buffer 16 bytes after a page."""
    assert np.empty(1 << 26, dtype=np.uint8).ctypes.data % moe.TILE_ALIGN == 16


@pytest.mark.parametrize("rows, k, block", [(512, 512, 210), (32, 256, 210), (640, 2048, 144), (96, 768, 176)])
def test_experts_of_tiled_blocks_in_host_memory_are_all_aligned(rows, k, block, monkeypatch):
    """Experts of 32-row tiles (Q6_KT 210, Q4_KT 144, Q5_KT 176 bytes per 256 values) one after the other in host
    memory: each expert starts at a multiple of TILE_ALIGN, and expert_table gives their addresses."""
    monkeypatch.setattr(torch.cuda, "cudart", lambda: _Runtime())
    host = pinned.empty((7, rows, k // 256 * block))
    table = moe.expert_table([host[e] for e in range(7)], "cpu")
    assert table.dtype == torch.int64 and table.tolist() == [host[e].data_ptr() for e in range(7)]
    assert all(ptr % moe.TILE_ALIGN == 0 for ptr in table.tolist())


@pytest.mark.parametrize("shift", [1, 8, 16, 48])
def test_the_pointer_table_refuses_expert_memory_that_is_not_aligned(shift, monkeypatch):
    monkeypatch.setattr(torch.cuda, "cudart", lambda: _Runtime())
    host = pinned.empty((4 * 6720 + 64,))
    rows = [host[shift + e * 6720 : shift + (e + 1) * 6720] for e in range(4)]
    with pytest.raises(RuntimeError, match=f"{shift} bytes after a multiple of 64"):
        moe.expert_table(rows, "cpu")


def test_the_placeholders_of_a_stand_in_stack_follow_each_other_in_16_bytes(monkeypatch):
    """The second array of a GGUF expert in a stand-in stack is a 16-byte placeholder per expert: its table takes
    PAD_ALIGN, and the alignment of GGUF blocks refuses it."""
    monkeypatch.setattr(torch.cuda, "cudart", lambda: _Runtime())
    host = pinned.empty((6, 1, moe.PAD_ALIGN))
    table = moe.expert_table([host[e] for e in range(6)], "cpu", moe.PAD_ALIGN)
    assert [ptr - table[0].item() for ptr in table.tolist()] == [16 * e for e in range(6)]
    with pytest.raises(RuntimeError, match="16 bytes after a multiple of 64"):
        moe.expert_table([host[e] for e in range(6)], "cpu")
