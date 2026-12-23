"""upload.staged: when the pinned buffers for the weight copies cannot be allocated, the first failure reports the
reason (seventy.fallbacks), the copies go from pageable memory without a new try per tensor, and release() lets the
next load try again."""

import torch

from seventy import fallbacks, upload


def test_a_failed_pinned_allocation_is_reported_once_with_its_reason(monkeypatch):
    tries = []

    def fail(device):
        tries.append(device)
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(upload, "_Stage", fail)
    upload.release()
    fallbacks.taken()
    gpu = torch.device("cuda", 1)
    assert upload.staged(gpu) is None
    assert upload.staged(gpu) is None
    assert tries == [gpu]
    assert fallbacks.taken() == ["pinned host buffers for the weight copies to cuda:1 cannot be allocated (CUDA "
                                 "error: out of memory); the weights load from pageable memory, which can be much "
                                 "slower"]
    upload.release()
    assert upload.staged(gpu) is None
    assert tries == [gpu, gpu]
    upload.release()
