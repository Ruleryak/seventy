"""A tensor-parallel worker that exits while the engine starts must stop rank 0 with the reason, not leave it waiting.

The engine runs in a child process with tensor_parallel=2 on the CPU. Its worker fails at once (it cannot select its
CUDA device), and rank 0 then waits in a collective that never completes (distributed.init is replaced by a wait
that does not end, the way the first NCCL collective waits for every rank). The worker watch must end rank 0 with
exit code 70 and name the worker and its exit code.
"""

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HANG = textwrap.dedent("""
    import time
    from types import SimpleNamespace

    import torch

    import seventy.engine.engine as E

    def stuck(*args, **kwargs):
        time.sleep(3600)

    if __name__ == "__main__":
        cfg = SimpleNamespace(architecture="test", text=None)
        family = SimpleNamespace(kv_dtypes=("int8",), display_name="test", row_invariant_gap=lambda *a: None,
                                 vision_precisions=("fp16",), start_kv_default=lambda c, lora=False: "int8",
                                 start_kv_problem=lambda c, kv, lora=False: None, lora_kv=None)
        E.load_config = lambda *a, **k: cfg
        E.families.of = lambda c: family
        E.distributed.init = stuck
        torch.cuda.set_device = lambda device: None
        E.Engine.START_GRACE = 2.0
        E.Engine(E.EngineConfig(model="test-model", device="cpu", tensor_parallel=2))
        print("ENGINE STARTED")
""")

QUIET = textwrap.dedent("""
    import multiprocessing as mp
    import sys
    import time

    import seventy.engine.engine as E

    def fail():
        sys.exit(3)

    if __name__ == "__main__":
        eng = E.Engine.__new__(E.Engine)
        worker = mp.get_context("spawn").Process(target=fail, name="rank 1")
        worker.start()
        worker.join()
        eng.workers, eng._closing, eng._starting = [worker], False, True
        eng.START_GRACE = 5.0
        eng._watch_start()
        time.sleep(1.0)
        eng._closing = True
        time.sleep(7.0)
        print("RAISED IN TIME")
""")


def _run(tmp_path: Path, name: str, text: str, timeout: float) -> subprocess.CompletedProcess:
    script = tmp_path / name
    script.write_text(text)
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="")
    return subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=timeout)


def test_a_worker_that_exits_at_the_start_stops_rank_0_with_the_reason(tmp_path):
    """Rank 0 waits in a collective that never completes; the watch ends it a few seconds after the worker exits."""
    start = time.monotonic()
    done = _run(tmp_path, "hang.py", HANG, timeout=120)
    took = time.monotonic() - start
    assert done.returncode == 70, done.stdout[-2000:] + done.stderr[-2000:]
    assert "ENGINE STARTED" not in done.stdout
    assert "tensor-parallel worker rank 1 exited with code 1 while the engine started; stopping" in done.stdout
    assert took < 60


def test_the_watch_leaves_a_failed_start_to_rank_0_within_the_grace(tmp_path):
    """When rank 0 stops the start itself (an error from its wait for a worker message), the watch ends quietly."""
    done = _run(tmp_path, "quiet.py", QUIET, timeout=60)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "RAISED IN TIME" in done.stdout
    assert "stopping" not in done.stdout


def test_a_worker_takes_the_row_invariant_mode_of_rank_0(monkeypatch):
    """A tensor-parallel worker loads its shard in the row-invariant mode of rank 0 (worker_main's row_invariant, the
    engine's kernels.ROW_INVARIANT), also when rank 0 set it in its process without SEVENTY_ROW_INVARIANT (an engine
    made in a test or a program): load_shard's all-to-all runs on every rank or on none (one rank without it left
    rank 0 waiting in the collective). None keeps the worker's own setting. --exact-drafts also sends
    kernels.PROMPT_DEFAULT (prompt steps with the default launches)."""
    import pytest

    from seventy.engine import worker
    from seventy.ops import kernels

    seen, prompts = [], []

    def load(*a, **k):
        seen.append(kernels.ROW_INVARIANT)
        prompts.append(kernels.PROMPT_DEFAULT)
        raise RuntimeError("no shard in this test")

    class Conn:
        def send(self, msg):
            pass

    monkeypatch.delenv("SEVENTY_ROW_INVARIANT", raising=False)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    monkeypatch.setattr(worker, "_watch_parent", lambda: None)
    monkeypatch.setattr(worker.faulthandler, "register", lambda *a, **k: None)
    monkeypatch.setattr(worker.signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(worker.distributed, "share_cpus", lambda *a: None)
    monkeypatch.setattr(worker.distributed, "init", lambda *a: None)
    monkeypatch.setattr(worker.distributed, "shutdown", lambda: None)
    monkeypatch.setattr(worker, "load_shard", load)
    for mode, want in ((True, True), (None, False)):
        monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
        with pytest.raises(SystemExit):
            worker.worker_main(1, 2, 0, "gloo", "cpu", "/path/to/model", "float32", 1.0, Conn(), row_invariant=mode)
        assert seen[-1] is want and prompts[-1] is False
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", False)
    monkeypatch.setattr(kernels, "EXACT_ATTENTION", False)
    with pytest.raises(SystemExit):
        worker.worker_main(1, 2, 0, "gloo", "cpu", "/path/to/model", "float32", 1.0, Conn(), row_invariant=True,
                           exact_attention=True, prompt_default=True)
    assert seen[-1] is True and prompts[-1] is True
