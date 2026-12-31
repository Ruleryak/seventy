import faulthandler
import gc
import os
import signal
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

from seventy.ops import kernels_available

MODEL_REPO = "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """GPU tests skip on a machine without a CUDA GPU. With a GPU, a kernel library that does not load stops the run
    with its error when GPU tests are selected (they would all skip, and the run would look green)."""
    gpu = [item for item in items if "gpu" in item.keywords]
    if not gpu:
        return
    if torch.cuda.is_available() and not kernels_available():
        from seventy.ops import _lib

        try:
            _lib.lib()
        except (_lib.KernelError, OSError) as e:
            raise pytest.UsageError(f"{len(gpu)} GPU tests are selected and CUDA GPUs are visible, but the kernel "
                                    f"library does not load: {e}") from e
    if not torch.cuda.is_available():
        for item in gpu:
            item.add_marker(pytest.mark.skip(reason="needs a CUDA GPU and the kernel library"))


TEST_TIMEOUT = float(os.environ.get("SEVENTY_TEST_TIMEOUT", "1800"))
"""Seconds that one test may take before _hang_guard fails it (0: no limit)."""


@contextmanager
def stall_limit(seconds: float):
    """Raises TimeoutError in the main thread when the block runs longer than seconds, and first writes the stacks of
    all threads to stderr. The SIGALRM handler runs when the main thread executes Python again: a wait that a signal
    interrupts (a lock, a queue, a sleep) ends; a wait inside C code that no signal ends stays. A limit that is
    already running (an outer block) continues after the block with its remaining time."""
    if seconds <= 0 or threading.current_thread() is not threading.main_thread():
        yield
        return

    def expired(signum, frame):
        faulthandler.dump_traceback(all_threads=True)
        raise TimeoutError(f"the test ran longer than {seconds:g} s (SEVENTY_TEST_TIMEOUT)")

    started = time.monotonic()
    before = signal.signal(signal.SIGALRM, expired)
    outer = signal.setitimer(signal.ITIMER_REAL, seconds)[0]
    try:
        yield
    finally:
        left = outer - (time.monotonic() - started) if outer else 0.0
        signal.setitimer(signal.ITIMER_REAL, max(left, 0.001) if outer else 0.0)
        signal.signal(signal.SIGALRM, before)


@pytest.fixture(autouse=True)
def _hang_guard():
    """Every test runs under stall_limit(TEST_TIMEOUT), so that a stalled test fails with the stacks of all threads
    instead of stopping the whole run. For a stall that no signal ends, pytest's faulthandler_timeout
    (pyproject.toml) writes the stacks."""
    with stall_limit(TEST_TIMEOUT):
        yield


@pytest.fixture(autouse=True)
def _fill_rings_stay_whole():
    """After each test: the fill ring of the GPU expert pool (seventy.ops.expert_pool, one per process and GPU) is
    whole: the published requests (pub) are those that the decode steps wrote into the ring (head), and the filler
    has taken them all (tail). The ring outlives the test, so a test that leaves it broken breaks the later ones: a
    test that moved pub and tail by hand put them ahead of head, the filler then took no request of the next tests
    (tail >= pub), and their fills never reached their slots."""
    yield
    pools = sys.modules.get("seventy.ops.expert_pool")
    if pools is None or not pools._shared:
        return
    torch.cuda.synchronize()
    for shared in pools._shared.values():
        shared.drain()
        head, pub, tail = int(shared.head), int(shared.pub[0]), int(shared.tail[0])
        assert head == pub == tail, f"the expert pool's fill ring is broken: head {head}, pub {pub}, tail {tail}"


def release_gpu_memory() -> None:
    """Give the GPU memory that the test process no longer uses back to the driver: collect unreachable objects, wait
    for the GPU, free the cuBLAS workspaces that PyTorch keeps for each stream, empty PyTorch's cache of every device.
    Engines and rank processes that tests start then find the GPU memory that the earlier tests of the session used.
    A workspace is a live block of the allocator: made after a large tensor was freed, it can sit in that tensor's
    segment, and the cache then keeps the whole segment (1.7 GiB of GPU 0 after the Inkling 2 DSpark GGUF test, with
    8 MiB in use: an Inkling engine started by a later test refused to start)."""
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return
    gc.collect()
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()


@pytest.fixture(autouse=True, scope="module")
def _release_gpu_memory_per_module():
    """Before and after each test module (after its own fixtures end): release_gpu_memory. A module's models and
    caches stay in PyTorch's cache after its tests; without this, a later module's engine (its own process) found
    9.3 GiB of GPU 0 held by the test process."""
    release_gpu_memory()
    yield
    release_gpu_memory()


@pytest.fixture(autouse=True)
def _release_gpu_memory_per_test():
    """After each test: release_gpu_memory. A loaded model's modules refer to each other, so its GPU memory stays
    until a garbage collection: in one module, Inkling 2 Mini's 24-layer offload test ran out of GPU memory in its
    GGUF case with the checkpoint case's 30 GiB still allocated, and passed after a collection."""
    yield
    release_gpu_memory()


RESERVE_MARGIN_21 = 512 << 20
"""The allocator term of the activation reserve of seventy 2.1.x starts: a margin of a tenth of the activations, at
least 512 MiB (every start that the tests pin had activations below 5 GiB, so 512 MiB). Since then the reserve holds
the memory that the profile run mapped beyond its allocations, measured at each start (memory.fragmentation_estimate,
start_fragmentation.json)."""

LEGACY_FRAGMENTATION = {("2.1 starts", 1, d): {"family": "2.1 starts", "gpus": 1, "drafter": d,
                                                "least": RESERVE_MARGIN_21, "most": RESERVE_MARGIN_21, "starts": 0}
                        for d in ("none", "MTP", "DFlash2", "DSpark")}


@pytest.fixture(autouse=True)
def _reserve_rows_of_21_starts(request, monkeypatch):
    """The reserves that the tests pin come from engine starts of seventy 2.1.x, whose reserve held RESERVE_MARGIN_21
    where a start now holds its measured fragmentation: the planner's allocator term is RESERVE_MARGIN_21 for them, so
    the estimate and those starts compare with the same term on both sides (the other terms are as the starts
    measured them). Tests marked fragmentation_table use the measured table (start_fragmentation.json)."""
    if "fragmentation_table" not in request.keywords:
        from seventy import memory

        monkeypatch.setattr(memory, "_start_fragmentation", lambda: LEGACY_FRAGMENTATION)
    yield


def from_ranks(queue, procs, timeout: float):
    """The next result that a rank process puts on queue. Fails at once when every process has exited without one
    (an exception in a rank shows in the captured stderr), else after timeout seconds."""
    import queue as q
    import time

    end = time.monotonic() + timeout
    while True:
        try:
            return queue.get(timeout=2)
        except q.Empty:
            if all(not p.is_alive() for p in procs):
                codes = [p.exitcode for p in procs]
                raise RuntimeError(f"the rank processes exited (codes {codes}) without a result") from None
            if time.monotonic() > end:
                raise


def start_check_outcome(checks: dict, world: int, peer: bool) -> None:
    """The result of a start check that failed (checks: rank -> "check: reason"): it fails on every rank or on none;
    a skip only where these GPUs have no peer access (the kernels cannot run there; the engine uses NCCL); on GPUs
    that report peer access (NVLink, or PCIe peer-to-peer) the failed check fails the test with its reason."""
    if not checks:
        return
    assert len(checks) == world, checks
    reason = checks[0][len("check: "):]
    if not peer:
        pytest.skip(f"these {world} GPUs have no peer access ({reason}); the engine uses NCCL here")
    pytest.fail(f"the start check of the peer-to-peer all-reduce failed on every rank of {world} GPUs that report "
                f"peer access: {reason}")


def available_memory() -> int:
    """Bytes of host memory that the tests can still use: MemAvailable, or less under a cgroup memory limit (as in a
    container)."""
    fields = dict(row.split(":", 1) for row in Path("/proc/meminfo").read_text().splitlines() if ":" in row)
    avail = int(fields.get("MemAvailable", "0 kB").split()[0]) * 1024
    for limit_file, usage_file in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                                   ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                                    "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            limit = Path(limit_file).read_text().strip()
            usage = int(Path(usage_file).read_text())
        except (OSError, ValueError):
            continue
        if limit != "max" and int(limit) < 1 << 60:
            avail = min(avail, int(limit) - usage)
        break
    return avail


def _find_model() -> Path | None:
    override = os.environ.get("SEVENTY_TEST_MODEL")
    if override:
        return Path(override)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(MODEL_REPO, local_files_only=True))
    except LocalEntryNotFoundError:
        return None


FLASH_NEXT_REPO = "nvidia/Qwen3.8-Flash-Next-FP4-Local"


@pytest.fixture(scope="session")
def flash_next_path() -> Path:
    """A Qwen4-Exp checkpoint: SEVENTY_TEST_FLASH_NEXT, else FLASH_NEXT_REPO in the Hugging Face cache."""
    override = os.environ.get("SEVENTY_TEST_FLASH_NEXT")
    path = None
    if override:
        path = Path(override)
    else:
        try:
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(FLASH_NEXT_REPO, local_files_only=True))
        except LocalEntryNotFoundError:
            path = None
    if path is None or not (path / "config.json").is_file():
        pytest.skip(f"Flash-Next checkpoint not found (set SEVENTY_TEST_FLASH_NEXT or download {FLASH_NEXT_REPO})")
    return path


@pytest.fixture(scope="session")
def model_path() -> Path:
    path = _find_model()
    if path is None or not (path / "config.json").is_file():
        pytest.skip(f"model checkpoint not found (set SEVENTY_TEST_MODEL or download {MODEL_REPO})")
    return path


LOOP_ADAPTER_REPO = "sliderforthewin/Looped-Qwen3.8-27B"
FLASH_NEXT_LOOP_REPO = "sliderforthewin/Looped-Qwen3.8-Flash-Next"


def _cached_loop_adapter(env: str, repo: str) -> Path:
    """A loop adapter file: the environment variable env, else the first of config.LOOP_ADAPTER_FILES of repo in the
    Hugging Face cache (with its JSON file)."""
    from seventy.config import LOOP_ADAPTER_FILES, loop_adapter_companions, loop_adapter_file

    path = os.environ.get(env)
    if path:
        return loop_adapter_file(path)
    from huggingface_hub import try_to_load_from_cache

    for f in LOOP_ADAPTER_FILES:
        found = [try_to_load_from_cache(repo, x) for x in (f, *loop_adapter_companions(f))]
        if all(isinstance(x, str) for x in found):
            return Path(found[0])
    pytest.skip(f"loop adapter not found (set {env} or download {repo})")


@pytest.fixture(scope="session")
def loop_adapter_path() -> Path:
    """The 27B's loop adapter file (SEVENTY_TEST_LOOP_ADAPTER or LOOP_ADAPTER_REPO)."""
    return _cached_loop_adapter("SEVENTY_TEST_LOOP_ADAPTER", LOOP_ADAPTER_REPO)


QWEN4_REPOS = ("Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen4-35B-A3B")


@pytest.fixture(scope="session")
def qwen4_path() -> Path:
    """A Qwen4 checkpoint folder (its tokenizer and chat encoding): SEVENTY_TEST_QWEN4_MODEL, else one of
    QWEN4_REPOS in the Hugging Face cache."""
    path = os.environ.get("SEVENTY_TEST_QWEN4_MODEL")
    if path:
        return Path(path)
    from huggingface_hub import try_to_load_from_cache

    for repo in QWEN4_REPOS:
        found = try_to_load_from_cache(repo, "tokenizer-compat/tokenizer.json")
        if isinstance(found, str):
            return Path(found).parent.parent
    pytest.skip(f"no Qwen4 checkpoint (set SEVENTY_TEST_QWEN4_MODEL or download {QWEN4_REPOS[0]})")


QWEN4_BF16_REPO = "Qwen/Qwen4-35B-A3B"


@pytest.fixture(scope="session")
def qwen4_bf16_path() -> Path:
    """The BF16 checkpoint of Qwen4-35B-A3B (a mixture of experts with 16-bit experts): SEVENTY_TEST_QWEN4_BF16, else
    QWEN4_BF16_REPO in the Hugging Face cache."""
    override = os.environ.get("SEVENTY_TEST_QWEN4_BF16")
    path = None
    if override:
        path = Path(override)
    else:
        try:
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(QWEN4_BF16_REPO, local_files_only=True))
        except LocalEntryNotFoundError:
            path = None
    if path is None or not (path / "config.json").is_file():
        pytest.skip(f"Qwen4 BF16 checkpoint not found (set SEVENTY_TEST_QWEN4_BF16 or download {QWEN4_BF16_REPO})")
    return path


@pytest.fixture(scope="session")
def flash_next_loop_path() -> Path:
    """Flash-Next's loop adapter file (SEVENTY_TEST_FLASH_NEXT_LOOP or FLASH_NEXT_LOOP_REPO)."""
    return _cached_loop_adapter("SEVENTY_TEST_FLASH_NEXT_LOOP", FLASH_NEXT_LOOP_REPO)


DRAFTER_REPO = "incoai/Qwen3.8-27B-DFlash2"


@pytest.fixture(scope="session")
def drafter_path() -> Path:
    """The 27B's DFlash2 drafter: SEVENTY_TEST_DRAFTER, else DRAFTER_REPO in the Hugging Face cache."""
    path = os.environ.get("SEVENTY_TEST_DRAFTER")
    if path:
        return Path(path)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(DRAFTER_REPO, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"drafter checkpoint not found (set SEVENTY_TEST_DRAFTER or download {DRAFTER_REPO})")


def minicpm5_reference_module():
    """transformers' MiniCPM5 modeling module. Fails (no skip) when transformers has none: the reference extra pins
    transformers 5.25.0, the first release with it; an older transformers would skip every MiniCPM5 reference test."""
    transformers = pytest.importorskip("transformers")
    try:
        import transformers.models.minicpm5_moe.modeling_minicpm5_moe as mod
    except ImportError:
        pytest.fail(f"transformers {transformers.__version__} has no MiniCPM5 model; install the reference extra "
                    "(transformers 5.25.0)")
    return mod

