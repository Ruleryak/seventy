"""Run-to-run repeatability of Inkling 2 Mini in the engine: the same greedy requests, run twice in one engine, give
the same tokens and the same log probabilities (top 5 of each token), on 1 GPU and on 4 GPUs, without a drafter and
with the DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2; every step verifies drafts, SEVENTY_SPEC_PLAIN=0, so that
the steps do not depend on the measured speed). Needs the checkpoint (SEVENTY_TEST_INKLING_MODEL, else the Hugging
Face cache) and, for the drafter cases, the drafter (SEVENTY_TEST_INKLING_DFLASH2, else the cache). The engine runs in
a process of its own; a 1-GPU engine takes the visible GPU with the most free memory, so that it does not share a GPU
with what the test process (other tests of the session) still holds."""

import os
import signal
from queue import Empty

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                 reason="needs a CUDA GPU and the kernel library")]

TEXTS = ("Write a Python function that checks whether a string is a palindrome, with two tests.",
         "A train leaves at 9:40 and travels 315 km at 84 km/h. When does it arrive?")
TOKENS = 96


def _snapshot(env: str, repo: str):
    from pathlib import Path

    if os.environ.get(env):
        return Path(os.environ[env])
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo, local_files_only=True))
    except Exception:
        return None


def _greedy(eng, prompts):
    from seventy.engine.sampling import SamplingParams

    params = SamplingParams(max_tokens=TOKENS, temperature=0.0, logprobs=5, ignore_eos=True)
    ids = [eng.add_request(p, params) for p in prompts]
    tokens = {i: [] for i in ids}
    logprobs = {i: [] for i in ids}
    while eng.has_work():
        for out in eng.step():
            tokens[out.id] += out.new_tokens
            logprobs[out.id] += [(lp.token, lp.logprob, tuple(lp.top)) for lp in out.new_logprobs]
    return [tokens[i] for i in ids], [logprobs[i] for i in ids]


def _engine_runs(gpus: int, path: str, draft: str | None, queue) -> None:
    """Run the greedy requests twice in one engine (in a process of its own: an engine on several GPUs sets up its
    all-reduce buffers once per process) and put both results in queue. The process leads a process group of its own,
    so that the test can stop the engine's workers when it fails."""
    os.setsid()
    from seventy.api.inkling2_chat import prompt_encoder
    from seventy.engine.engine import Engine, EngineConfig

    os.environ["SEVENTY_SPEC_PLAIN"] = "0"
    _, prompt, _ = prompt_encoder(path)
    prompts = [prompt([{"role": "user", "content": t}], None, {}, False)[0] for t in TEXTS]
    eng = Engine(EngineConfig(model=str(path), max_num_seqs=4, max_model_len=4096, tensor_parallel=gpus,
                              prefix_cache=False, host_cache_gib=0.0, gpu_memory_utilization=0.9,
                              draft_model=draft, vision=False))
    try:
        queue.put((_greedy(eng, prompts), _greedy(eng, prompts)))
    finally:
        eng.close()


NEED_GIB = 31.0
"""Free GPU memory that a 1-GPU engine of these tests needs (the weights take 28.7 GiB of the 31.7 GiB of a 32 GB V100;
alone, the tests pass with the CUDA context of another process on the GPU)."""


def _free_gib() -> dict[str, float]:
    """Free memory of every GPU (nvidia-smi index: GiB), or an empty dict when nvidia-smi does not answer."""
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = [line.split(",") for line in out.strip().splitlines() if "," in line]
    return {i.strip(): float(m) / 1024 for i, m in rows}


def _engine_gpus(gpus: int) -> str | None:
    """CUDA_VISIBLE_DEVICES for the engine process: for 1 GPU the visible GPU with the most free memory (the last one
    on a tie: the test process itself works on the first), else the visible GPUs. The test process first gives back
    its cached GPU memory. None: no visible GPU has NEED_GIB free (1 GPU)."""
    torch.cuda.empty_cache()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = [g.strip() for g in visible.split(",")] if visible else [str(i) for i in range(torch.cuda.device_count())]
    if gpus > 1:
        return ",".join(ids)
    free = _free_gib()
    if not free:
        return ids[-1]
    best = max(reversed(ids), key=lambda g: free.get(g, 0.0))
    return best if free.get(best, 0.0) >= NEED_GIB else None


def _stop_group(pgid: int) -> None:
    """Kill what is left of a process group and wait until all of it has exited."""
    import time

    for _ in range(600):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return
        time.sleep(0.1)


@pytest.mark.parametrize("drafter", [False, True], ids=["plain", "dflash2"])
@pytest.mark.parametrize("gpus", [1, 4])
def test_two_runs_give_the_same_tokens_and_log_probabilities(gpus, drafter):
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < gpus:
        pytest.skip(f"needs {gpus} GPUs")
    path = _snapshot("SEVENTY_TEST_INKLING_MODEL", "thinkingmachines/Inkling-2-Mini")
    draft = _snapshot("SEVENTY_TEST_INKLING_DFLASH2", "incoai/Inkling-2-Mini-DFlash2") if drafter else None
    if path is None or (drafter and draft is None):
        pytest.skip("needs the Inkling 2 Mini checkpoint (and its DFlash2 drafter)")
    devices = _engine_gpus(gpus)
    if devices is None:
        pytest.skip(f"no visible GPU has {NEED_GIB:.0f} GiB free for a 1-GPU Inkling 2 Mini engine")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_engine_runs, args=(gpus, str(path), str(draft) if draft else None, queue))
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices
    try:
        proc.start()
    finally:
        if before is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = before
    result = None
    while result is None and (proc.is_alive() or not queue.empty()):
        try:
            result = queue.get(timeout=5)
        except Empty:
            pass
    proc.join(timeout=300)
    _stop_group(proc.pid)
    assert result is not None, "the engine process ended without results"
    first, again = result
    assert [len(t) for t in first[0]] == [TOKENS] * len(TEXTS)
    assert again[0] == first[0]
    assert again[1] == first[1]
