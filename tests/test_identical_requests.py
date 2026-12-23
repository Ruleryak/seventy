"""Row-invariant mode (SEVENTY_ROW_INVARIANT=1) with the prefix cache on: a seeded request gives the same reply
whatever runs beside it and whatever the cache holds. Start 1 sends N equal requests at once into an empty cache (no
warm-up), then the next turn of that conversation, then another question on the same document; start 2 sends the
other question first, then the next turn, then N equal requests one more per step. Every reply of the first request
must be the same, and the next turn and the other question must give the same reply in both starts. The prefill
budget is small (PREFILL_BUDGET), so the prompts cross several prefill steps. Models: SEVENTY_TEST_INKLING_MODEL,
SEVENTY_TEST_MINICPM5_MODEL, SEVENTY_TEST_QWEN35_MODEL (a Qwen3.5-family checkpoint), SEVENTY_TEST_NANO_MODEL,
SEVENTY_TEST_QWEN4_MODEL (no defaults: a missing variable skips its case; a model that the mode does not cover
skips with the engine's reason). SEVENTY_TEST_IDENTICAL_GPUS: GPUs per engine (default 1).
SEVENTY_TEST_IDENTICAL_DEFAULT_MODE=1 runs the same requests in the default mode instead (diagnosis only: the default
mode does not give this property)."""

import os
import signal
from queue import Empty

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                 reason="needs a CUDA GPU and the kernel library")]

MODELS = {"inkling": "SEVENTY_TEST_INKLING_MODEL", "minicpm5": "SEVENTY_TEST_MINICPM5_MODEL",
          "qwen35": "SEVENTY_TEST_QWEN35_MODEL", "nano": "SEVENTY_TEST_NANO_MODEL",
          "qwen4": "SEVENTY_TEST_QWEN4_MODEL"}
STREAMS = 8
TOKENS = 64
PREFILL_BUDGET = 1024
PARAMS = dict(temperature=1.0, top_k=0, seed=4321)
COLORS = ("red", "green", "blue", "yellow", "white", "black", "orange")


def document() -> str:
    """A fixed text of about 4,000 tokens."""
    return "\n".join(f"Box {i}: the {COLORS[i % 7]} box holds {i * 7 % 13} red balls and {i * 5 % 11} blue balls, "
                     f"and it stands in row {i % 9}." for i in range(160))


def prompts(path: str):
    """(chat prompt builder, the first question's messages, the other question's messages) for the model."""
    from pathlib import Path

    from seventy import families
    from seventy.config import load_config

    cfg = load_config(Path(path))
    chat = families.of(cfg).chat(Path(path), cfg)
    first = [{"role": "user", "content": document() + "\n\nWhich boxes hold the most red balls?"}]
    other = [{"role": "user", "content": document() + "\n\nIn which row is the box with the most blue balls?"}]
    return chat, first, other


def run_requests(eng, prompts_list, stagger: bool) -> list[list[int]]:
    """The reply tokens of the prompts: all added before the first step, or (stagger) one more before each step."""
    from seventy.engine.sampling import SamplingParams

    ids, pending = [], list(prompts_list)
    out: dict[str, list[int]] = {}
    while pending or eng.has_work():
        if pending and (stagger or not ids):
            batch = [pending.pop(0)] if stagger else [pending.pop(0) for _ in range(len(pending))]
            for p in batch:
                rid = eng.add_request(list(p), SamplingParams(max_tokens=TOKENS, ignore_eos=True, **PARAMS))
                ids.append(rid)
                out[rid] = []
        for o in eng.step():
            out[o.id] += o.new_tokens
    return [out[i] for i in ids]


def engine_start(path: str, gpus: int, order: int, first_reply: list[int] | None, queue) -> None:
    """One engine start in the row-invariant mode with the prefix cache on (order 1 or 2, module docstring; order 2
    builds the next turn from first_reply, start 1's reply). Puts {"first": [replies], "next": reply, "other":
    reply} on the queue, or ("skip", reason)."""
    from seventy.engine.engine import Engine, EngineConfig
    from seventy.ops import kernels

    kernels.ROW_INVARIANT = os.environ.get("SEVENTY_TEST_IDENTICAL_DEFAULT_MODE") != "1"
    try:
        chat, first, other = prompts(path)
        try:
            eng = Engine(EngineConfig(model=str(path), max_num_seqs=STREAMS, max_model_len=8192,
                                      tensor_parallel=gpus, prefill_budget=PREFILL_BUDGET, vision=False))
        except ValueError as e:
            if "does not cover" in str(e) or "fit" in str(e) or "memory" in str(e):
                queue.put(("skip", str(e)))
                return
            raise
        try:
            first_ids, _ = chat.prompt(first, None, {}, False)
            other_ids, _ = chat.prompt(other, None, {}, False)
            out = {}
            if order == 1:
                out["first"] = run_requests(eng, [first_ids] * STREAMS, stagger=False)
            else:
                out["other"] = run_requests(eng, [other_ids], stagger=False)[0]
            reply = chat.tokenizer.decode(out["first"][0] if order == 1 else first_reply)
            turn = first + [{"role": "assistant", "content": reply}, {"role": "user", "content": "And blue balls?"}]
            next_ids, _ = chat.prompt(turn, None, {}, False)
            out["next"] = run_requests(eng, [next_ids], stagger=False)[0]
            if order == 1:
                out["other"] = run_requests(eng, [other_ids], stagger=False)[0]
            else:
                out["first"] = run_requests(eng, [first_ids] * STREAMS, stagger=True)
            queue.put(out)
        finally:
            eng.close()
    except Exception as e:
        queue.put(("error", f"{type(e).__name__}: {e}"))


def _group_start(path, gpus, order, first_reply, queue):
    os.setpgrp()
    engine_start(path, gpus, order, first_reply, queue)


def run_start(path: str, gpus: int, order: int, first_reply=None, timeout: float = 3600.0):
    """engine_start in a process group of its own (its tensor-parallel workers die with it)."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_group_start, args=(path, gpus, order, first_reply, queue))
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


@pytest.mark.parametrize("model", sorted(MODELS))
def test_equal_requests_at_once_and_any_cache_state_give_the_same_reply(model):
    path = os.environ.get(MODELS[model])
    if not path:
        pytest.skip(f"set {MODELS[model]} to the {model} checkpoint")
    gpus = int(os.environ.get("SEVENTY_TEST_IDENTICAL_GPUS", "1"))
    if torch.cuda.device_count() < gpus:
        pytest.skip(f"needs {gpus} GPUs")
    one = run_start(path, gpus, 1)
    if isinstance(one, tuple):
        if one[0] == "skip":
            pytest.skip(one[1])
        pytest.fail(one[1])
    two = run_start(path, gpus, 2, one["first"][0])
    assert not (isinstance(two, tuple) and two[0] == "error"), two[1]
    ref = one["first"][0]
    assert len(ref) == TOKENS
    for start, result in ((1, one), (2, two)):
        for i, toks in enumerate(result["first"]):
            first = next((j for j, (a, b) in enumerate(zip(ref, toks)) if a != b), None)
            assert toks == ref, f"start {start} request {i + 1} differs from token {first} on"
    for key in ("next", "other"):
        first = next((j for j, (a, b) in enumerate(zip(one[key], two[key])) if a != b), None)
        assert one[key] == two[key], f"{key}: start 2 differs from token {first} on"
