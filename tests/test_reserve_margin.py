"""The activation reserve under a long mixed load on a real server (`seventy engine`): rounds of prompts of all sizes
up to the prefill budget and beyond, prompt log probabilities, one long prompt beside short ones, and images of
mixed sizes (vision models), three times over, so that the allocator's cached blocks are freed and taken again in
other sizes. Every request succeeds, the allocator of the first GPU has no failed allocation
(seventy:gpu_alloc_ooms_total) and the allocators of all GPUs retry fewer allocations than the panel's problem line
(seventy:gpu_alloc_retries_total under telemetry.RETRY_BURST: the reserve holds the memory that the steps map, not
only what they allocate; Mistral 5 Nano UD-IQ2_XXS with MTP retried 9 in this load, 254 with seventy 2.1.1's
reserve), the steps allocate on the first GPU
at most the activations that the engine measured at its start (seventy:gpu_activation_peak_bytes against /info
memory: the reserve less the CUDA graphs, the memory mapped beyond the allocations, the room for LoRA adapters loaded
later and the memory kept outside PyTorch's pool), the memory in use outside the pool grows at most by what the
pool keeps free for it (seventy:gpu_outside_pool_growth_bytes against memory.outside_keep, less the most that an
expandable segment takes above the pool's limit), and on every GPU the device memory used during the load (NVML)
stays within the reserve above the memory used at ready. The long prompt follows the start that ran out of memory
with a margin of 256 MiB (a 32K-token prompt after a few requests, 406 MiB free in pieces of 18 MiB at most); this
load took Inkling 2 Mini with DFlash2 on one GPU out of memory while a prompt step kept the drafter features of the
step before.

Needs the model (SEVENTY_TEST_RESERVE_MODEL: a folder or a model ID in the Hugging Face cache) and its GPUs
(CUDA_VISIBLE_DEVICES, physical ids); SEVENTY_TEST_RESERVE_ARGS adds engine arguments, for example
"--draft-model mtp --tensor-parallel 4"."""

import base64
import io
import json
import os
import random
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from seventy.engine.distributed import EXPANDABLE_PASS
from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                 reason="needs a CUDA GPU and the kernel library")]

WORDS = ("river stone market window garden yellow quickly measure number engine silver table orange morning history "
         "planet signal letter winter forest bridge copper simple answer travel summer doctor village pencil rocket "
         "thunder lantern harbor violin meadow crystal").split()
IMAGE_SIZES = ((256, 256), (640, 480), (1024, 1024), (1920, 1080), (2048, 2048), (4096, 4096))
READY_SECONDS = 1800
REQUEST_SECONDS = 900
STATS_SECONDS = 2.5
"""The wait for an idle stats message of the engine (one a second when idle, allocator counters at most a second
old) before /metrics is read."""


def _get(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.read().decode()
    except (urllib.error.URLError, OSError):
        return -1, ""


def _post(url: str, body: dict) -> int:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_SECONDS) as r:
            r.read()
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return -1


def _image(rng: random.Random, width: int, height: int) -> str:
    from PIL import Image

    img = Image.effect_noise((width, height), 64).convert("RGB")
    img = img.rotate(rng.randint(0, 3) * 90, expand=True)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _rounds(rng: random.Random, vision: bool, longest: int) -> list[tuple[str, list[tuple]]]:
    """The rounds of the load: (name, [(words, max_tokens, image size or None, prompt log probabilities)])."""
    rounds = []
    for rep in range(3):
        rounds.append((f"mix{rep}", [(w, 96, None, False) for w in rng.sample(
            [300, 1500, 4000, 6500, 9000, 12000, 2500, 600], 8)]))
        rounds.append((f"logprobs{rep}", [(6000, 1, None, True)] + [(200, 64, None, False)] * 3))
        rounds.append((f"long{rep}", [(longest, 32, None, False)]
                       + [(rng.randint(100, 800), 128, None, False) for _ in range(7)]))
        if vision:
            sizes = list(IMAGE_SIZES)
            rng.shuffle(sizes)
            rounds.append((f"images{rep}", [(rng.randint(50, 400), 32, s, False) for s in sizes]))
        mixed = [(rng.randint(100, 16000), 128, None, False) for _ in range(10)]
        if vision:
            mixed += [(rng.randint(100, 3000), 64, (rng.randint(300, 3000), rng.randint(300, 3000)), False)
                      for _ in range(4)]
        rng.shuffle(mixed)
        rounds.append((f"wave{rep}", mixed))
    return rounds


class UsedMemory:
    """The most device memory in use on each GPU (NVML) since start(), sampled every 50 ms in a thread."""

    def __init__(self, gpus: list[str]):
        import pynvml

        pynvml.nvmlInit()
        self.nvml = pynvml
        self.handles = [pynvml.nvmlDeviceGetHandleByUUID(g) if g.startswith(("GPU-", "MIG-"))
                        else pynvml.nvmlDeviceGetHandleByIndex(int(g)) for g in gpus]
        self.most = [0] * len(gpus)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def now(self) -> list[int]:
        return [self.nvml.nvmlDeviceGetMemoryInfo(h).used for h in self.handles]

    def _run(self) -> None:
        while not self.stop.is_set():
            self.most = [max(m, u) for m, u in zip(self.most, self.now())]
            time.sleep(0.05)

    def start(self) -> list[int]:
        """Starts sampling; returns the memory in use now."""
        self.most = self.now()
        self.thread.start()
        return list(self.most)

    def end(self) -> list[int]:
        self.stop.set()
        self.thread.join()
        self.nvml.nvmlShutdown()
        return self.most


def _metric(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith(f"seventy:{name} "):
            return float(line.split()[1])
    raise AssertionError(f"/metrics has no seventy:{name}")


def _stop(proc: subprocess.Popen) -> None:
    """SIGINT to the server's process group (the API process, the engine and its tensor-parallel workers), then
    SIGKILL after 90 s."""
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
    except ProcessLookupError:
        pass


def test_a_long_mixed_load_stays_within_the_activation_reserve(tmp_path):
    """The module's load on one server start: no failed request, no failed allocation, and on each GPU at most the
    measured reserve above the memory used at ready."""
    model = os.environ.get("SEVENTY_TEST_RESERVE_MODEL")
    if not model:
        pytest.skip("set SEVENTY_TEST_RESERVE_MODEL to a model folder or ID (and the GPUs with CUDA_VISIBLE_DEVICES)")
    extra = shlex.split(os.environ.get("SEVENTY_TEST_RESERVE_ARGS", ""))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    log = open(tmp_path / "server.log", "w")
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    proc = subprocess.Popen([sys.executable, "-m", "seventy", "engine", "--model", model, "--host", "127.0.0.1",
                             "--port", str(port), *extra], stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    try:
        deadline = time.monotonic() + READY_SECONDS
        while _get(f"{base}/health")[0] != 200:
            assert proc.poll() is None, (tmp_path / "server.log").read_text()[-3000:]
            assert time.monotonic() < deadline, "the server was not ready in time"
            time.sleep(2)
        info = json.loads(_get(f"{base}/info")[1])
        reserve, tp = info["memory"]["reserve"], info["tensor_parallel"]
        visible = [g for g in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()] or \
            [str(i) for i in range(tp)]
        used = UsedMemory([g.strip() for g in visible[:tp]])
        rng = random.Random(1234)
        longest = min(30000, info["max_model_len"] // 4, info["kv_tokens"] // 2)
        cap = info["kv_tokens"] // 2

        def ask(seed: int, words: int, max_tokens: int, size, logprobs: bool) -> int:
            local = random.Random(seed)
            text = "Summarize in one line: " + " ".join(local.choice(WORDS) for _ in range(min(words, cap)))
            content = text if size is None else [{"type": "image_url", "image_url": {"url": _image(local, *size)}},
                                                 {"type": "text", "text": text}]
            body = {"model": "m", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                    "temperature": 0.7}
            if logprobs:
                body["prompt_logprobs"] = 1
            return _post(f"{base}/v1/chat/completions", body)

        failed, seed = [], 0
        ready = used.start()
        with ThreadPoolExecutor(16) as pool:
            for name, requests in _rounds(rng, info["vision"], longest):
                codes = list(pool.map(lambda r: ask(*r), [(seed + i, *r) for i, r in enumerate(requests)]))
                seed += len(requests)
                failed += [(name, r[0], r[2], c) for r, c in zip(requests, codes) if c != 200]
        most = used.end()
        time.sleep(STATS_SECONDS)
        metrics = _get(f"{base}/metrics")[1]
    finally:
        _stop(proc)
        log.close()
    memory = info["memory"]
    keep = memory["outside_keep"]
    activations = (memory["reserve"] - memory["graphs_measured"] - memory["fragmentation"] - memory["lora_later"]
                   - keep)
    peak = _metric(metrics, "gpu_activation_peak_bytes")
    outside = _metric(metrics, "gpu_outside_pool_growth_bytes")
    growth = [m - r for m, r in zip(most, ready)]
    print(json.dumps({"reserve": memory["reserve"], "activations": activations,
                      "fragmentation": memory["fragmentation"], "profile_mapped": memory["profile_mapped"],
                      "outside_keep": keep, "activation_peak": peak, "outside_growth": outside,
                      "retries": _metric(metrics, "gpu_alloc_retries_total"),
                      "ooms": _metric(metrics, "gpu_alloc_ooms_total"), "nvml_growth": growth,
                      "failed": failed[:8]}))
    assert not failed, f"requests that failed (round, words, image, status): {failed[:8]}"
    assert _metric(metrics, "gpu_alloc_ooms_total") == 0
    from seventy.panel.telemetry import RETRY_BURST

    assert _metric(metrics, "gpu_alloc_retries_total") < RETRY_BURST, "the allocators retried allocations: steps " \
        "mapped more memory than the activation reserve holds"
    assert peak <= activations, f"steps allocated {peak / 2**20:.1f} MiB, measured activations {activations >> 20} MiB"
    assert outside <= keep - EXPANDABLE_PASS, (f"memory outside the pool grew {outside / 2**20:.1f} MiB; the pool "
                                               f"keeps {keep >> 20} MiB free, less {EXPANDABLE_PASS >> 20} MiB that "
                                               f"an expandable segment can take above its limit")
    assert max(growth) <= reserve, (f"device memory used beyond the ready state {[g >> 20 for g in growth]} MiB, "
                                    f"reserve {reserve >> 20} MiB")
