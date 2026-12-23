"""The collection rules of the GPU tests (conftest.pytest_collection_modifyitems): on a machine with CUDA GPUs a
kernel library that does not load stops the run with its error, instead of turning every GPU test into a skip; on a
machine without CUDA the GPU tests skip; a run without GPU tests does not need the library."""

import types

import conftest
import pytest

from seventy.ops import _lib


def gpu_item():
    marks = []
    return types.SimpleNamespace(keywords={"gpu": True}, add_marker=marks.append, marks=marks)


def test_gpu_tests_stop_the_run_when_the_kernel_library_does_not_load(monkeypatch, tmp_path):
    monkeypatch.setattr(conftest.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(conftest, "kernels_available", lambda: False)
    monkeypatch.setenv("SEVENTY_KERNELS_LIB", str(tmp_path / "libseventy_kernels.so"))
    monkeypatch.setattr(_lib, "_lib", None)
    monkeypatch.setattr(_lib, "_error", None)
    with pytest.raises(pytest.UsageError, match="kernel library does not load: .*not found"):
        conftest.pytest_collection_modifyitems(None, [gpu_item()])


def test_gpu_tests_skip_without_cuda_and_cpu_runs_need_no_library(monkeypatch):
    monkeypatch.setattr(conftest.torch.cuda, "is_available", lambda: False)
    item = gpu_item()
    conftest.pytest_collection_modifyitems(None, [item])
    assert [m.kwargs["reason"] for m in item.marks] == ["needs a CUDA GPU and the kernel library"]
    monkeypatch.setattr(conftest.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(conftest, "kernels_available", lambda: False)
    conftest.pytest_collection_modifyitems(None, [types.SimpleNamespace(keywords={})])


def test_a_failed_all_reduce_start_check_skips_only_without_peer_access():
    """test_allreduce: a start check that failed on every rank is a skip only on GPUs without peer access; on GPUs
    that report peer access (NVLink, PCIe peer-to-peer) it fails the test, so that a broken check or setup is not
    reported as "skipped"."""
    import test_allreduce

    test_allreduce.start_check_outcome({}, 2, True)
    failed = {0: "check: rank 1: peer writes did not arrive", 1: "check: rank 1: peer writes did not arrive"}
    with pytest.raises(pytest.fail.Exception, match="report peer access: rank 1: peer writes did not arrive"):
        test_allreduce.start_check_outcome(failed, 2, True)
    with pytest.raises(pytest.skip.Exception, match="no peer access"):
        test_allreduce.start_check_outcome(failed, 2, False)
    with pytest.raises(AssertionError):
        test_allreduce.start_check_outcome({0: failed[0]}, 2, True)
