"""The drafter context of a prefill step (ModelRunner.context) queues its work without making the host wait."""

import pytest
import torch

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available():
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU")]


def test_the_drafter_context_does_not_make_the_host_wait():
    """ModelRunner.context uploads its rows, positions and slots through page-locked memory with non-blocking copies:
    with CUDA's sync debug mode set to error, a copy from pageable memory (which waits for every queued kernel) raises.
    Each checkpoint of a long prompt calls it in the middle of the prefill: 12 such waits made a cold 1M-token prefill
    of Qwen4-35B-A3B with DFlash2 on 4 GPUs 1.0 s slower than without checkpoints."""
    from seventy.engine.runner import ModelRunner

    dev = torch.device("cuda")
    seen = []

    class Drafter:
        def write_context(self, features, positions, slots):
            seen.append((features.clone(), positions.clone(), slots.clone()))

    runner = ModelRunner.__new__(ModelRunner)
    runner.device, runner.drafter = dev, Drafter()
    runner._feats = torch.arange(40, device=dev, dtype=torch.float32).view(10, 4)
    runner._send = lambda msg: None
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        runner.context([2, 5, 7], [100, 101, 102], [3, 3, 4])
    finally:
        torch.cuda.set_sync_debug_mode(0)
    features, positions, slots = seen[0]
    assert features.tolist() == runner._feats[[2, 5, 7]].tolist()
    assert positions.tolist() == [100, 101, 102] and slots.tolist() == [3, 3, 4]
