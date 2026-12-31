"""Gate: --repeatable (the row-invariant mode) with LoRA adapters. In one engine start, a greedy request with an
adapter, with another adapter or with none gives the same tokens and log-probabilities alone and in a batch of 8
(all with one adapter; with two adapters; half with an adapter and half without), and a repeat of the batch gives
them again. docs/ADVANCED.md: --repeatable keeps a reply the same whatever the batch, and requests with other
adapters or none run in the same steps.
SEVENTY_TEST_LORA_REPEAT_MODEL: the model folder; SEVENTY_TEST_LORA_REPEAT_ADAPTERS: one or two adapter paths (PEFT
folders or GGUF LoRA files) separated by commas (no defaults: unset skips). SEVENTY_TEST_LORA_REPEAT_GPUS: GPUs
(default 1); SEVENTY_TEST_LORA_REPEAT_DRAFT: the drafter (a path, a repository id or "mtp"; unset: none);
SEVENTY_TEST_LORA_REPEAT_OFFLOAD: the share of experts in host memory (default 0)."""

import os
import signal
from queue import Empty

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                 reason="needs a CUDA GPU and the kernel library")]

STREAMS = 8
TOKENS = 64
QUESTIONS = ("Name three rivers in Europe.", "Write two lines about the sea.", "What is 17 times 23?",
             "Give a short recipe for tea.", "Translate 'good morning' into French.", "List four prime numbers.",
             "Describe a red bicycle.", "Why is the sky blue?")


def run_batch(eng, items) -> list[tuple[list[int], list[float]]]:
    """(tokens, log-probabilities) of each (prompt, adapter stack), all added before the first step."""
    from seventy.engine.sampling import SamplingParams

    ids, out = [], {}
    for prompt, stack in items:
        rid = eng.add_request(list(prompt), SamplingParams(max_tokens=TOKENS, ignore_eos=True, temperature=0.0,
                                                           logprobs=0, lora=stack))
        ids.append(rid)
        out[rid] = ([], [])
    while eng.has_work():
        for o in eng.step():
            out[o.id][0].extend(o.new_tokens)
            out[o.id][1].extend(lp.logprob for lp in o.new_logprobs)
    return [out[i] for i in ids]


def start(path: str, adapters: list[str], gpus: int, draft: str | None, offload: float, queue) -> None:
    """One engine start in the row-invariant mode with the adapters loaded; puts {set name: [results]} on the queue,
    or ("skip", reason) / ("error", text)."""
    from pathlib import Path

    from seventy import families
    from seventy.config import load_config
    from seventy.engine.engine import Engine, EngineConfig
    from seventy.ops import kernels

    kernels.ROW_INVARIANT = True
    try:
        cfg = load_config(Path(path))
        chat = families.of(cfg).chat(Path(path), cfg)
        prompts = [chat.prompt([{"role": "user", "content": q}], None, {}, False)[0] for q in QUESTIONS]
        names = [f"a{i}" for i in range(len(adapters))]
        try:
            eng = Engine(EngineConfig(model=str(path), max_num_seqs=STREAMS, max_model_len=4096, tensor_parallel=gpus,
                                      vision=False, draft_model=draft, expert_offload=offload,
                                      lora_modules=tuple(zip(names, adapters))))
        except ValueError as e:
            if "does not cover" in str(e) or "fit" in str(e) or "memory" in str(e):
                queue.put(("skip", str(e)))
                return
            raise
        try:
            a, b = ((names[0], 1.0),), ((names[-1], 1.0),)
            out = {"one": run_batch(eng, [(p, a) for p in prompts]),
                   "alone": [run_batch(eng, [(p, a)])[0] for p in prompts],
                   "base alone": [run_batch(eng, [(p, ())])[0] for p in prompts],
                   "half": run_batch(eng, [(p, a if i < STREAMS // 2 else ()) for i, p in enumerate(prompts)]),
                   "two": run_batch(eng, [(p, a if i % 2 else b) for i, p in enumerate(prompts)]),
                   "other alone": [run_batch(eng, [(p, b)])[0] for p in prompts]}
            out["one again"] = run_batch(eng, [(p, a) for p in prompts])
            queue.put(out)
        finally:
            eng.close()
    except Exception as e:
        queue.put(("error", f"{type(e).__name__}: {e}"))


def _group_start(*args):
    os.setpgrp()
    start(*args)


def run_start(*args, timeout: float = 3600.0):
    """start in a process group of its own (its tensor-parallel workers die with it)."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_group_start, args=(*args, queue))
    proc.start()
    try:
        result = queue.get(timeout=timeout)
    except Empty:
        result = ("error", f"no result within {timeout:.0f} s")
    proc.join(60)
    if proc.is_alive():
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.join(10)
    return result


def test_replies_with_adapters_do_not_change_with_the_batch():
    path = os.environ.get("SEVENTY_TEST_LORA_REPEAT_MODEL")
    adapters = [a for a in os.environ.get("SEVENTY_TEST_LORA_REPEAT_ADAPTERS", "").split(",") if a]
    if not path or not adapters:
        pytest.skip("set SEVENTY_TEST_LORA_REPEAT_MODEL and SEVENTY_TEST_LORA_REPEAT_ADAPTERS")
    gpus = int(os.environ.get("SEVENTY_TEST_LORA_REPEAT_GPUS", "1"))
    if torch.cuda.device_count() < gpus:
        pytest.skip(f"needs {gpus} GPUs")
    out = run_start(path, adapters, gpus, os.environ.get("SEVENTY_TEST_LORA_REPEAT_DRAFT") or None,
                    float(os.environ.get("SEVENTY_TEST_LORA_REPEAT_OFFLOAD", "0")))
    if isinstance(out, tuple):
        if out[0] == "skip":
            pytest.skip(out[1])
        pytest.fail(out[1])
    alone, base, other = out["alone"], out["base alone"], out["other alone"]
    assert all(len(t) == TOKENS for t, _ in alone + base + other)
    assert alone != base, "the adapter changed no reply: it is not applied"
    want = {"one": alone, "one again": alone, "half": alone[:STREAMS // 2] + base[STREAMS // 2:],
            "two": [alone[i] if i % 2 else other[i] for i in range(STREAMS)]}
    for name, rows in want.items():
        for i, (got, ref) in enumerate(zip(out[name], rows)):
            first = next((j for j, (x, y) in enumerate(zip(got[0], ref[0])) if x != y), None)
            assert got == ref, f"batch {name!r}, request {i}: other bits than alone (first other token: {first})"
