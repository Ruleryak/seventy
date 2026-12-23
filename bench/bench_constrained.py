"""Per-step cost of constrained decoding (seventy.engine.constrain), in microseconds.

    python bench/bench_constrained.py --tokenizer /path/to/model/tokenizer.json --width 248320 --eos 248046 248044
        [--format qwen] [--rows 1 8]

Host side (CPU): the grammar work that a step of requests without a constraint adds (the checks of Engine._sample),
per constrained sequence the mask of one row and of a verify block (the matcher takes the drafts and gives them back)
for the grammars of a JSON schema, a forced tool call, a call with a 10-line code argument and the reasoning before
them, and the masks of a step of several sequences in verify blocks: one sequence after another, and all at the same
time (Grammars.fill, the engine's way). GPU (when there is one, and the kernel library): the masks of the steps
outside the graphs (seventy.engine.constrain.MaskStage: take, index, apply), the penalties kernel of the speculative
graphs with and without the mask rows (mask_row -1 for every row: the cost for requests without a constraint), with
the mask words in GPU memory and on the mask board (mapped host memory, as the graphs read them), and the board's wait
of a step without masks (step 0, which every speculative step runs).
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from seventy.api.grammars import ReplyFormat, constraint
from seventy.engine import constrain

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}, "score": {"type": "integer"},
                                           "tags": {"type": "array", "items": {"type": "string"}}},
          "required": ["answer", "score"]}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    "required": ["city", "days"]}}}]
WRITE = [{"type": "function", "function": {"name": "write_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
    "required": ["path", "content"]}}}]
CODE = ('def fib(n):\n    """The first n Fibonacci numbers."""\n    out = [0, 1]\n    while len(out) < n:\n'
        '        out.append(out[-1] + out[-2])\n    return out[:n]\n\n\nif __name__ == "__main__":\n    print(fib(20))')
REPLIES = {
    "qwen": {"json": ["</think>", "\n\n", '{"answer": "The capital of France is Paris.", "score": 9, "tags": ["geo"]}'],
             "call": ["</think>", "\n\n", "<tool_call>",
                      "\n<function=get_weather>\n<parameter=city>\nLyon\n</parameter>\n<parameter=days>\n3\n"
                      "</parameter>\n</function>\n", "</tool_call>"],
             "code": ["</think>", "\n\n", "<tool_call>", "\n<function=write_file>\n<parameter=path>\nfib.py\n"
                      "</parameter>\n<parameter=content>\n" + CODE + "\n</parameter>\n</function>\n", "</tool_call>"],
             "think": ["The user asks for the weather in Lyon, so I should call the tool with the city and the days. "
                       * 3]},
}


def tokens(tok, parts: list[str]) -> list[int]:
    """The token ids of reply parts (a part that is one control token by itself becomes that token)."""
    out = []
    for p in parts:
        t = tok.token_to_id(p)
        out += [t] if t is not None and len(p) > 1 and p.startswith("<") else tok.encode(p, add_special_tokens=False).ids
    return out


def us(seconds: list[float]) -> str:
    s = sorted(seconds)
    return f"median {statistics.median(s) * 1e6:7.1f} us, p90 {s[int(0.9 * (len(s) - 1))] * 1e6:7.1f} us"


def host_unconstrained(rows: int, reps: int = 20000) -> float:
    """Seconds per step of the checks that a step adds for rows without a constraint: one test of the request's
    grammar where the step takes the row, one where it keeps its tokens."""
    owners = [SimpleNamespace(grammar=None) for _ in range(rows)]
    t0 = time.perf_counter()
    for _ in range(reps):
        for r in owners:
            if r.grammar is not None:
                raise AssertionError
        for r in owners:
            if r.grammar is not None:
                raise AssertionError
    loops = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(reps):
        for r in owners:
            pass
        for r in owners:
            pass
    return (loops - (time.perf_counter() - t0)) / reps


def matcher_costs(grammars, cons, ids: list[int], block: int, cache: bool = False) -> tuple[list[float], list[float]]:
    """(seconds of one row's mask at each token of the reply, seconds of a verify block of `block` rows whose drafts
    are the next tokens of the reply). cache: with the mask cache of free-text XML values (the engine's way)."""
    c = constrain.Constrained(cons, grammars.compile(cons.grammar), grammars.eos,
                              grammars.token_bytes if cache else None)
    one = np.empty((1, grammars.words), dtype=np.int32)
    many = np.empty((block, grammars.words), dtype=np.int32)
    c.masks([], one)
    singles, blocks = [], []
    for i, t in enumerate(ids):
        t0 = time.perf_counter()
        c.masks([], one)
        singles.append(time.perf_counter() - t0)
        drafts = ids[i : i + block - 1]
        t0 = time.perf_counter()
        c.masks(drafts, many[: len(drafts) + 1])
        blocks.append(time.perf_counter() - t0)
        c.advance([t])
    return singles, blocks


def step_costs(grammars, cons, ids: list[int], start: int, sequences: int, block: int) -> tuple[list, list]:
    """(seconds per step of the masks of `sequences` sequences one after another, seconds per step with all at the
    same time): each sequence has its own matcher at its own place of the reply (from `start` on, 3 tokens apart),
    verify blocks of `block` rows whose drafts are the next tokens of the reply; one token per step."""
    serial, together = [], []
    for out_list, at_once in ((serial, False), (together, True)):
        span = len(ids) - start
        seqs, places = [], []
        for i in range(sequences):
            c = constrain.Constrained(cons, grammars.compile(cons.grammar), grammars.eos)
            places.append(start + (3 * i) % span)
            c.advance(ids[: places[-1]])
            seqs.append(c)
        out = np.empty((sequences * block, grammars.words), dtype=np.int32)
        for _ in range(span):
            jobs = [(c, ids[places[i] : places[i] + block - 1], i * block) for i, c in enumerate(seqs)]
            t0 = time.perf_counter()
            if at_once:
                grammars.fill(jobs, out)
            else:
                for c, drafts, first in jobs:
                    c.masks(drafts, out[first : first + len(drafts) + 1])
            out_list.append(time.perf_counter() - t0)
            for i, c in enumerate(seqs):
                if places[i] + 1 < len(ids):
                    c.advance([ids[places[i]]])
                    places[i] += 1
                else:
                    seqs[i] = constrain.Constrained(cons, grammars.compile(cons.grammar), grammars.eos)
                    seqs[i].advance(ids[:start])
                    places[i] = start
    return serial, together


def gpu_costs(width: int, words: int, rows_list: list[int]) -> None:
    from seventy.ops import kernels, kernels_available

    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(0)
    bits = torch.randint(-2**31, 2**31 - 1, (64, words), generator=g, dtype=torch.int64).int()
    stage = constrain.MaskStage(words)
    for rows in rows_list:
        logits = torch.randn(rows, width, device=dev)
        host = bits[:rows].numpy()
        host_times, times = [], []
        for _ in range(300):
            torch.cuda.synchronize()
            stage.take(rows, rows)[:] = host
            t0 = time.perf_counter()
            stage.take(rows, rows)
            index = np.full(rows, -1, dtype=np.int32)
            index[:] = np.arange(rows, dtype=np.int32)
            stage.apply(logits, rows, index)
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            host_times.append(t1 - t0)
            times.append(time.perf_counter() - t0)
        print(f"  masks of the steps outside the graphs (MaskStage take + index + apply), {rows} rows: host "
              f"{us(host_times)}; until the GPU is done {us(times)}")
    if not kernels_available():
        print("  kernel library not found: no penalties-kernel timing")
        return
    board = constrain.MaskBoard(64, words)
    board.rows[:] = bits.numpy()
    for b, k1 in ((1, 8), (4, 8), (16, 2)):
        rows = b * k1
        logits = torch.randn(rows, width, device=dev)
        counts = torch.zeros(b, width + 1, dtype=torch.int32, device=dev)
        prompt = torch.zeros(b, width + 1, dtype=torch.uint8, device=dev)
        slots = torch.arange(b, dtype=torch.int32, device=dev)
        tok = torch.zeros(b, k1, dtype=torch.long, device=dev)
        neutral = (torch.zeros(b, device=dev), torch.zeros(b, device=dev), torch.ones(b, device=dev))
        dbits = bits.to(dev)
        every = torch.arange(rows, dtype=torch.int32, device=dev) % 64
        cases = {"no mask input": None,
                 "mask_row -1 on every row": (dbits, torch.full((rows,), -1, dtype=torch.int32, device=dev)),
                 "a mask on every row (GPU memory)": (dbits, every),
                 "a mask on every row (mask board)": (board.bits, every)}
        for name, mask in cases.items():
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(20):
                kernels.apply_penalties(logits, counts, prompt, slots, tok, k1, 0, *neutral, mask=mask)
            start.record()
            for _ in range(500):
                kernels.apply_penalties(logits, counts, prompt, slots, tok, k1, 0, *neutral, mask=mask)
            end.record()
            torch.cuda.synchronize()
            print(f"  penalties kernel, {b} x {k1} rows, {name}: {start.elapsed_time(end) / 500 * 1e3:6.1f} us")
    want = torch.zeros(1, dtype=torch.long, device=dev)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(500):
        board.wait(want)
    end.record()
    torch.cuda.synchronize()
    print(f"  mask board wait of a step without masks (step 0): {start.elapsed_time(end) / 500 * 1e3:6.1f} us")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json of the model")
    ap.add_argument("--width", type=int, required=True, help="logits per row (the model's vocab_size)")
    ap.add_argument("--eos", type=int, nargs="+", required=True, help="end token ids")
    ap.add_argument("--format", default="qwen", choices=sorted(REPLIES))
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 8])
    args = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    print("host, requests without a constraint (the checks of Engine._sample):")
    for rows in (1, 16, 64):
        print(f"  {rows} rows: {host_unconstrained(rows) * 1e6:.2f} us per step")
    t0 = time.perf_counter()
    grammars = constrain.Grammars(Path(args.tokenizer).parent, args.tokenizer, args.width, tuple(args.eos))
    grammars.vocab.result()
    print(f"tokenizer of the matchers: built in {time.perf_counter() - t0:.2f} s (once, at the first constrained "
          "request)")
    fmt = ReplyFormat.of(args.format, tok, tuple(args.eos))
    reply = REPLIES[args.format]
    cases = {
        "json_schema content": (constraint(fmt, forced=False, single=False, json_schema=SCHEMA, tools=None,
                                           thinking=True), reply["think"] + reply["json"]),
        "forced tool call": (constraint(fmt, forced=True, single=False, json_schema=None, tools=TOOLS,
                                        thinking=True), reply["think"] + reply["call"]),
        "tool call with a 10-line code argument": (
            constraint(fmt, forced=True, single=False, json_schema=None, tools=WRITE, thinking=True),
            reply["think"] + reply["code"]),
    }
    print("host, per constrained sequence (llguidance masks, one thread):")
    for name, (cons, parts) in cases.items():
        t0 = time.perf_counter()
        grammars.compile(cons.grammar).result()
        print(f"  {name}: grammar compiled in {(time.perf_counter() - t0) * 1e3:.1f} ms (worker thread)")
        ids = tokens(tok, parts)
        think = len(tokens(tok, reply["think"]))
        for block in args.rows[1:]:
            singles, blocks = matcher_costs(grammars, cons, ids, block)
            print(f"    reasoning tokens, 1 row: {us(singles[:think])}; {block}-row verify block: "
                  f"{us(blocks[:think])}")
            print(f"    {name} tokens, 1 row: {us(singles[think:])}; {block}-row verify block: "
                  f"{us(blocks[think:])}")
            slow = sum(t > 1e-3 for t in singles[think:])
            print(f"    {name}: masks of the {len(ids) - think} tokens after the reasoning: "
                  f"{sum(singles[think:]) * 1e3:.1f} ms in all, {slow} rows over 1 ms")
            if cons.texts:
                singles, blocks = matcher_costs(grammars, cons, ids, block, cache=True)
                slow = sum(t > 1e-3 for t in singles[think:])
                print(f"    {name}, with the mask cache of free-text values: 1 row: {us(singles[think:])}; "
                      f"{block}-row verify block: {us(blocks[think:])}; {sum(singles[think:]) * 1e3:.1f} ms in all, "
                      f"{slow} rows over 1 ms")
    cons, parts = cases["forced tool call"]
    ids = tokens(tok, parts)
    think = len(tokens(tok, reply["think"]))
    block = args.rows[-1]
    print(f"host, masks of a step of sequences in {block}-row verify blocks (forced tool call tokens, "
          f"{grammars.executor_threads} executor threads):")
    for sequences in (1, 4, 8):
        serial, together = step_costs(grammars, cons, ids, think, sequences, block)
        print(f"  {sequences} sequences: one after another {us(serial)}; at the same time {us(together)}")
    if torch.cuda.is_available():
        print("GPU:")
        gpu_costs(args.width, grammars.words, args.rows)


if __name__ == "__main__":
    main()
