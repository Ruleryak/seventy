"""A failed read of the n-gram table rows from its files (--ngram-table mapped or stream) stops the engine with the
reason before the step's tokens are returned, and the next stage call refuses to continue; the GPU test reads a
truncated file and a row outside the table through the kernel library."""
import os

import numpy as np
import pytest
import torch


class _FakeStager:
    """A stager that reports one failure reason once (as seventy_ple_stager_error clears it)."""

    def __init__(self, reason):
        self.reason = reason
        self.staged = 0

    def error(self):
        reason, self.reason = self.reason, None
        return reason

    def stage(self, *args, **kwargs):
        self.staged += 1


def _layers(*reasons):
    from seventy.model.qwen4_exp import PLE

    layers = []
    for reason in reasons:
        ple = PLE.__new__(PLE)
        ple.gpu = {"stage": [(_FakeStager(reason), 16)]}
        layers.append(type("Layer", (), {"ple": ple})())
    layers.append(type("Layer", (), {"ple": None})())
    return layers


def test_model_read_error_gives_the_reason_once():
    from seventy.model.qwen4_exp import Qwen4ExpTextModel

    model = Qwen4ExpTextModel.__new__(Qwen4ExpTextModel)
    model.layers = _layers(None, "row 7 of the n-gram table in table.bin: the file ends before the row")
    assert model.read_error() == "row 7 of the n-gram table in table.bin: the file ends before the row"
    assert model.read_error() is None


def test_engine_step_check_stops_with_the_reason():
    from seventy.engine.engine import Engine
    from seventy.model.qwen4_exp import Qwen4ExpTextModel

    engine = Engine.__new__(Engine)
    engine.model = Qwen4ExpTextModel.__new__(Qwen4ExpTextModel)
    engine.model.layers = _layers("row 3 of the n-gram table in t.bin: the read failed: Input/output error")
    with pytest.raises(RuntimeError, match="the read failed: Input/output error"):
        engine._check_reads()
    engine._check_reads()
    engine.model = object()
    engine._check_reads()


def test_engine_step_runs_the_read_check_before_it_returns_tokens():
    import inspect

    from seventy.engine.engine import Engine

    src = inspect.getsource(Engine.step)
    assert "self._check_reads()" in src
    assert src.index("self._check_reads()") < src.index("result = []")


def test_stage_refuses_after_a_failed_read(monkeypatch):
    from seventy.model.qwen4_exp import PLE

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    stager = _FakeStager("row 9 of the n-gram table: outside the table")
    bufs = {"cap": 8, "ids_host": None, "staging": [None], "sids": torch.zeros(8, 2, dtype=torch.int64)}
    g = {"h0": 0, "h1": 2, "stage": [(stager, 16)], "bufs": bufs, "old": []}
    with pytest.raises(RuntimeError, match="outside the table"):
        PLE._stage(PLE.__new__(PLE), torch.zeros(4, 2, dtype=torch.int64), g)
    assert stager.staged == 0


@pytest.mark.gpu
@pytest.mark.parametrize("case", ["truncated", "outside"])
def test_stager_reports_a_truncated_file_and_a_row_outside_the_table(tmp_path, case):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from seventy.model.qwen4_exp import PLE, _file_span
    from seventy.ops import kernels

    try:
        kernels.lib()
    except OSError:
        pytest.skip("needs the kernel library")
    rows, width, heads = 1000, 34, 2
    f = tmp_path / "table.bin"
    f.write_bytes(np.random.default_rng(1).integers(0, 255, (rows, width), dtype=np.uint8).tobytes())
    table = np.memmap(f, dtype=np.uint8, mode="r", shape=(rows, width))
    stager = kernels.PleStager("stream", [(0, rows, table.ctypes.data, *_file_span(table))], width)
    g = {"h0": 0, "h1": heads, "stage": [(stager, width)], "bufs": None, "old": []}
    ids = torch.full((4, heads), 5, dtype=torch.int64)
    if case == "truncated":
        os.truncate(f, 500 * width)
        ids[2, 1] = 900
        want = "row 900 of the n-gram table in .*table.bin: the file ends before the row"
    else:
        ids[1, 0] = rows + 3
        want = f"row {rows + 3} of the n-gram table: outside the table"
    PLE._stage(PLE.__new__(PLE), ids.cuda(), g)
    torch.cuda.synchronize()
    with pytest.raises(RuntimeError, match=want):
        PLE._stage(PLE.__new__(PLE), ids.cuda(), g)
    assert stager.error() is None
