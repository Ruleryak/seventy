"""The GPU memory cap on a real GPU: PyTorch's allocator (with the engine's expandable segments) refuses an
allocation above the cap that distributed.hold_cap sets, also inside a CUDA graph capture, and the memory in use stays
at the cap or less. Each case runs in a process of its own, so that the allocator limit does not stay set."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.gpu

SCRIPT = textwrap.dedent("""
    import json
    import torch
    from seventy.engine import distributed

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.zeros(1, device=dev)
    gib = 2**30
    cap = distributed.memory_in_use(dev) + gib
    distributed.hold_cap(dev, cap)
    out = {"cap": cap}
    try:
        big = torch.empty(2 * gib, dtype=torch.uint8, device=dev)
        out["big"] = "allocated"
    except torch.OutOfMemoryError:
        out["big"] = "refused"
    small = torch.empty(gib // 2, dtype=torch.uint8, device=dev)
    out["small"] = "allocated"
    out["in_use_small"] = distributed.memory_in_use(dev)
    del small
    torch.cuda.empty_cache()
    graph = torch.cuda.CUDAGraph()
    x = torch.ones(1024, device=dev)
    try:
        with torch.cuda.graph(graph):
            y = x.repeat(2 * gib // 4096)
        out["graph"] = "captured"
    except Exception as e:
        oom = isinstance(e, torch.OutOfMemoryError) or isinstance(e.__context__, torch.OutOfMemoryError)
        out["graph"] = "refused" if oom else f"{type(e).__name__}: {e}"
    out["in_use_end"] = distributed.memory_in_use(dev)
    print(json.dumps(out))
""")


def test_the_cap_refuses_allocations_above_it_also_in_a_graph_capture():
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    r = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["big"] == "refused"
    assert out["small"] == "allocated" and out["in_use_small"] <= out["cap"]
    assert out["graph"] == "refused"
    assert out["in_use_end"] <= out["cap"]
