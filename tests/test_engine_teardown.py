"""Engine.close leaves nothing of the engine in its process: the PLE stagers close their files
(seventy_ple_stager_free) and the CPU expert workers stop and free their layers (seventy_cpu_experts_shutdown). A second
engine in the same process then starts from the same open files and threads, and its CPU experts give the same bits.
"""

import os
import time
import types

import numpy as np
import pytest
import torch

from seventy.engine.engine import Engine
from seventy.ops import cpu_experts, kernels

pytestmark = pytest.mark.skipif(not cpu_experts.cpu_supported(), reason="needs a CPU with AVX-512")

LATENT, HIDDEN, EXPERTS = 256, 512, 4


def _kernel_library() -> bool:
    try:
        kernels.lib()
    except Exception:
        return False
    return True


def _counts() -> tuple[int, int]:
    """(threads, open file descriptors) of this process."""
    return len(os.listdir("/proc/self/task")), len(os.listdir("/proc/self/fd"))


def _settles_at(want: tuple[int, int]) -> bool:
    """Whether the counts reach want within a second (a stopped worker leaves the thread list a moment later)."""
    for _ in range(100):
        if _counts() == want:
            return True
        time.sleep(0.01)
    return _counts() == want


def _stand_in_engine() -> Engine:
    """An engine with nothing to stop but what Engine.close frees at its end."""
    eng = Engine.__new__(Engine)
    eng.config = types.SimpleNamespace(expert_profile=None)
    eng.runner = types.SimpleNamespace(close=lambda: None)
    eng.workers = []
    eng.device = torch.device("cpu")
    return eng


def _engine_round(table_path) -> torch.Tensor:
    """Start what an engine with CPU experts and a streamed n-gram table holds (a layer of Q8_0 experts, a stager on
    table_path), compute one step of the layer, check that the workers and the stager's file are open, then close
    the engine. Returns the step's output."""
    from seventy.model.qwen4_exp import _file_span

    before = _counts()
    rng = np.random.default_rng(5)
    layer = cpu_experts.CpuExpertLayer("Q8_0", "Q8_0", EXPERTS, LATENT, HIDDEN, 16.0)
    for e in range(EXPERTS):
        up = np.zeros((HIDDEN, LATENT // 32, 34), dtype=np.uint8)
        down = np.zeros((LATENT, HIDDEN // 32, 34), dtype=np.uint8)
        for rows in (up, down):
            rows[:, :, :2] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
            rows[:, :, 2:] = rng.integers(0, 256, rows[:, :, 2:].shape, dtype=np.uint8)
        layer.load([e], up.reshape(HIDDEN, -1), down.reshape(LATENT, -1))
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(3, LATENT, generator=gen).half()
    ids = torch.tensor([[0, 1], [2, 3], [1, 2]], dtype=torch.int32)
    y = layer.run(x, ids, torch.rand(3, 2, generator=gen))
    table = np.memmap(table_path, dtype=np.uint8, mode="r", shape=(64, 16))
    kernels.PleStager("stream", [(0, 64, table.ctypes.data, *_file_span(table))], 16)
    threads, fds = _counts()
    assert threads > before[0] and fds > before[1]
    del table
    _stand_in_engine().close()
    return y


@pytest.mark.skipif(not _kernel_library(), reason="needs the kernel library")
def test_a_second_engine_in_one_process_leaves_no_open_files_or_threads(tmp_path):
    table = tmp_path / "table.bin"
    table.write_bytes(np.random.default_rng(1).integers(0, 255, (64, 16), dtype=np.uint8).tobytes())
    _stand_in_engine().close()
    first = _engine_round(table)
    time.sleep(0.1)
    base = _counts()
    second = _engine_round(table)
    assert _settles_at(base), (_counts(), base)
    assert torch.equal(first, second)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_page_locked_cpu_experts_unlock_at_shutdown():
    """The page-locked regions of the CPU expert layers (pin: cudaHostRegister) unlock before the store frees them:
    the layers of a second engine lock their regions again, also where the new regions take the old addresses."""
    for _ in range(3):
        layer = cpu_experts.CpuExpertLayer("Q8_0", "Q8_0", EXPERTS, LATENT, HIDDEN, 16.0)
        layer.pin()
        assert layer._own_pins
        cpu_experts.shutdown()
        assert not cpu_experts._LAYERS
