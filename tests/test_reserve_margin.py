"""The activation reserve under a long mixed load on a real server (`seventy engine`): rounds of prompts of all sizes
up to the prefill budget and beyond, prompt log probabilities, one long prompt beside short ones, and images of
mixed sizes (vision models), three times over, so that the allocator's cached blocks are freed and taken again in
other sizes. Every request succeeds, the allocator of the first GPU has no failed allocation
(seventy:gpu_alloc_ooms_total), no GPU's allocator retries an allocation after the engine is ready (/info memory
alloc_retries_ranks: a retry gives the cached blocks back with a device synchronization; Mistral 5 Nano with MTP on
4 GPUs retried about 1,400 times in one 512K-token prompt on a full prefix cache and lost 15 % of its prefill speed,
while the first GPU alone retried once), the engine prints no GPU memory warning, the steps allocate on the first GPU
at most the activations that the engine measured at its start (seventy:gpu_activation_peak_bytes against /info
memory: the reserve less the CUDA graphs, the memory mapped beyond the allocations, the room for LoRA adapters loaded
later and the memory kept outside PyTorch's pool), the memory in use outside the pool grows at most by what the
pool keeps free for it (seventy:gpu_outside_pool_growth_bytes against memory.outside_keep, less the most that an
expandable segment takes above the pool's limit), and on every GPU the device memory used during the load (NVML)
stays within the reserve above the memory used at ready. The long prompt follows the start that ran out of memory
with a margin of 256 MiB (a 32K-token prompt after a few requests, 406 MiB free in pieces of 18 MiB at most); this
load took Inkling 2 Mini with DFlash2 on one GPU out of memory while a prompt step kept the drafter features of the
step before.

The second test fills the prefix cache the way a long session does (streams of 1, 4 and 8 at short and long
contexts, then long prompts past the checkpoint spacing until the KV cache is full and the prefix cache moves entries
to host memory) and times the same length of prompt on the fresh engine and on the full cache: the second keeps at
least FULL_CACHE_SPEED of the first, with no allocator retry and no GPU memory warning.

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
FULL_CACHE_SPEED = 0.95
"""The least prefill speed of a long prompt on a full prefix cache, as a share of the same length on the fresh engine
(Mistral 5 Nano with MTP on 4 GPUs, 512K tokens: 0.99 without allocator retries, 0.82 with them)."""
LONG_PROMPT = 524288
"""The longest prompt of the full-cache test (at most half of the context and a quarter of the KV cache)."""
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


def _start(tmp_path) -> tuple[subprocess.Popen, str, object, dict]:
    """A server of SEVENTY_TEST_RESERVE_MODEL (with SEVENTY_TEST_RESERVE_ARGS) on a free port, ready: (process, base
    URL, its open log file tmp_path/server.log, its environment)."""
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
    except BaseException:
        _stop(proc)
        log.close()
        raise
    return proc, base, log, env


def _assert_no_retries(memory: dict, log_path) -> None:
    """No GPU's allocator retried an allocation after the engine was ready (/info memory), and the engine printed no
    GPU memory warning."""
    ranks = memory.get("alloc_retries_ranks") or []
    assert memory.get("alloc_retries", 0) == 0 and not any(ranks), \
        f"allocator retries after ready on each GPU: {ranks} (the steps mapped more than the activation reserve)"
    warnings = [line for line in log_path.read_text().splitlines() if line.startswith("seventy: GPU memory")]
    assert not warnings, "\n".join(warnings[:5])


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
    proc, base, log, env = _start(tmp_path)
    try:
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
        after = json.loads(_get(f"{base}/info")[1])["memory"]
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
    _assert_no_retries(after, tmp_path / "server.log")
    assert peak <= activations, f"steps allocated {peak / 2**20:.1f} MiB, measured activations {activations >> 20} MiB"
    assert outside <= keep - EXPANDABLE_PASS, (f"memory outside the pool grew {outside / 2**20:.1f} MiB; the pool "
                                               f"keeps {keep >> 20} MiB free, less {EXPANDABLE_PASS >> 20} MiB that "
                                               f"an expandable segment can take above its limit")
    assert max(growth) <= reserve, (f"device memory used beyond the ready state {[g >> 20 for g in growth]} MiB, "
                                    f"reserve {reserve >> 20} MiB")



def _chat(base: str, text: str, max_tokens: int) -> tuple[int, int, float]:
    """(status, prompt tokens, seconds) of one chat request with temperature 0.7."""
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": 0.7}
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_SECONDS) as r:
            usage = json.loads(r.read()).get("usage") or {}
            return r.status, int(usage.get("prompt_tokens", 0)), time.monotonic() - start
    except urllib.error.HTTPError as e:
        return e.code, 0, time.monotonic() - start
    except (urllib.error.URLError, OSError):
        return -1, 0, time.monotonic() - start


def _text(seed: int, words: int) -> str:
    """A prompt of random words that shares no prefix with another seed's prompt."""
    local = random.Random(seed)
    return f"Document {seed}. Summarize it in one line: " + " ".join(local.choice(WORDS) for _ in range(words))


def _sweep():
    """bench/sweep.py (the speed charts' requests: prompts cut from the Python sources, messages, seeds, streamed
    requests that check their token counts)."""
    import importlib.util
    from pathlib import Path

    bench = Path(__file__).resolve().parents[1] / "bench"
    spec = importlib.util.spec_from_file_location("sweep_reserve_under_test", bench / "sweep.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(bench))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(bench))
    return mod


def _chart_cells(sw, base: str, kv: int, contexts: tuple, counts: tuple = (1, 4, 8), output: int = 1024) -> None:
    """The speed charts' cells at contexts in their order (bench/sweep.py, method 4) from an empty cache: the warm-up
    request, then per context the cold prefill of each stream's prompt and, for the stream counts that fit the KV
    cache, four runs: each prompt again with one output token, then all streams at once with output tokens and the
    run's sampling seeds. A reply of another length than asked raises (sweep.SweepError)."""
    model = json.loads(_get(f"{base}/v1/models")[1])["data"][0]["id"]
    prompts = sw.Prompts(base, None)
    sw.request(base, None, model, sw.messages(prompts.body(sw.WARMUP_TOKENS, -1), -1, 0), 1, True)
    for ctx in contexts:
        cells = [n for n in counts if n * (ctx + output + 64) <= kv]
        if not cells:
            continue
        bodies = [prompts.body(ctx, 7919 * i + ctx) for i in range(max(cells))]
        for i, b in enumerate(bodies):
            sw.request(base, None, model, sw.messages(b, i, 0), 1, True)
        for streams in cells:
            for rep, seed in enumerate(sw.SAMPLE_SEEDS):
                msgs = [sw.messages(bodies[j], j, 0, rep) for j in range(streams)]
                for m in msgs:
                    sw.request(base, None, model, m, 1, True)
                sw.together(lambda j, msgs=msgs, seed=seed: sw.request(base, None, model, msgs[j], output, True,
                                                                       seed + j), streams)


def test_a_full_prefix_cache_keeps_long_prompts_fast_without_allocator_retries(tmp_path):
    """Two starts of the server. The first times a long prompt on the fresh engine. The second runs the speed
    charts' cells at 2,000 and 32,000 tokens from an empty cache (the order in which Mistral 5 Nano with MTP on 4
    GPUs retried allocations within three minutes: small prompt steps and decode first, then longer prompt steps),
    fills the prefix cache to 1.2 times the KV cache with prompts of half the long one (checkpoints, entries moved to
    host memory and dropped), and times a long prompt of the same length. Every request succeeds, no GPU's allocator
    retried an allocation after ready, the engine printed no GPU memory warning, and the long prompt on the full cache
    keeps FULL_CACHE_SPEED of the fresh engine's speed. A load with the long prompt first and one short run of 256
    tokens per stream count passed on the code with that defect."""
    sw = _sweep()
    (tmp_path / "fresh").mkdir()
    proc, base, log, env = _start(tmp_path / "fresh")
    try:
        info = json.loads(_get(f"{base}/info")[1])
        kv = info["kv_tokens"]
        long = min(LONG_PROMPT, info["max_model_len"] // 2, kv // 4)
        code, tokens, seconds = _chat(base, _text(1, long), 1)
        assert code == 200 and tokens >= long, f"fresh long prompt: status {code}, {tokens} tokens"
        fresh = tokens / seconds
        first = json.loads(_get(f"{base}/info")[1])["memory"]
    finally:
        _stop(proc)
        log.close()
    _assert_no_retries(first, tmp_path / "fresh" / "server.log")
    failed = []
    proc, base, log, env = _start(tmp_path)
    try:
        _chart_cells(sw, base, kv, (2000, 32000))
        sent, seed = 0, 100
        while sent < 1.2 * kv:
            code, got, _ = _chat(base, _text(seed, long // 2), 16)
            seed += 1
            if code != 200:
                failed.append((long // 2, code))
                break
            sent += got
        code, tokens, seconds = _chat(base, _text(2, long), 1)
        assert code == 200 and tokens >= long, f"long prompt on the full cache: status {code}, {tokens} tokens"
        full = tokens / seconds
        time.sleep(STATS_SECONDS)
        after = json.loads(_get(f"{base}/info")[1])["memory"]
    finally:
        _stop(proc)
        log.close()
    print(json.dumps({"long": long, "kv_tokens": kv, "fresh_tok_s": round(fresh), "full_tok_s": round(full),
                      "retries_ranks": after.get("alloc_retries_ranks"), "failed": failed[:8]}))
    assert not failed, f"fill prompts that failed (words, status): {failed[:8]}"
    _assert_no_retries(after, tmp_path / "server.log")
    assert full >= FULL_CACHE_SPEED * fresh, (f"{long:,}-word prompt on the full prefix cache {full:,.0f} tok/s, on "
                                              f"the fresh engine {fresh:,.0f} tok/s")
