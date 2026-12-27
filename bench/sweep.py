"""Measure the decode and prefill speed of a running seventy server and write a results file for bench/report.py.

First the sweep sends one request that it does not count (WARMUP_TOKENS), so that the work that a server does once, at
its first request, is in no measurement. For each context length, the sweep makes one prompt per stream of the largest
cell from Python source code (the standard library of the Python that runs this script). It sends each prompt once with
max_tokens 1: this is the cold prefill (the time to the chunk whose usage count shows the one output token), and the
prompt is then in the prefix cache. Then, for each number of streams N and each run, it sends the first N prompts again
with max_tokens 1 (so that all N are in the prefix cache), then all N at the same time, and times the output tokens of
each request (ignore_eos, thinking on, and the model's own sampling settings: the request sets none, so the server takes
those of the model's generation_config.json, which /info reports). Run r of each cell asks for the task TASKS[r] on the
same code and samples with the fixed seed SAMPLE_SEEDS[r] (plus the stream's number): with sampling, the text of a run
sets how many drafts the drafter gets accepted, so runs of different text differ by several percent, and the fixed seeds
make a sweep run again (and the sweep of the next release, where the code did not change) sample the same text.
Each run records a hash of the text of its streams (texts) and the server's step counters during the run (steps: decode
rows without drafts, verify rows, draft tokens proposed and accepted, preemptions), so that two sweeps can be compared
run by run (bench/report.py --repeat).
A timed run counts only when the server's prefix-cache counters (/metrics) show that every stream reused all but the
last token of its prompt from the prefix cache on the GPUs: one hit per stream, the prompt tokens minus one per stream
reused, none of them copied back from host memory. A run that does not is not a measurement of cached prompts: the
sweep says so, discards it and runs it again with its pre-sends (CACHE_ATTEMPTS), and stops when the run misses again.
Each run records these counters (cached), and bench/report.py refuses a results file whose counters show a miss.
Per stream is the output rate of one request from its first to its last token; total is the output rate of all requests
together while all of them run. A run whose streams do not all run at the same time has no total (null in its place in
the list, so that each list has one entry per run); the sweep says so. The sweep counts tokens exactly: each request
asks for usage counts in every stream chunk (stream_options include_usage and continuous_usage_stats, as in vLLM), and
the tokens of a stream between two times are the difference of its counts. A request that ends with an error, sends
chunks without usage counts or gives another number of tokens than it asked for stops the sweep (method 4; method 3
estimated the tokens from each stream's share of the text).

    python bench/sweep.py --url http://127.0.0.1:8000 --release 1.1.0 --out bench/results/1.1.0.json

A cell needs room in the KV cache for all of its streams: streams x (context + output tokens), and a server that runs
all of its streams at the same time (max_num_seqs). The sweep does not measure a cell that needs more KV cache than
the server has (kv_tokens of /info) or more streams than max_num_seqs, nor a context length whose prompt and output
tokens do not fit in the server's context length (max_model_len of /info). A run whose streams do not all run at the
same time has no total. The results file lists each of these under "omitted" (the cell, the charts that miss it, the
reason in a sentence and a short note for the chart); bench/report.py writes them under the charts and into the
tables. The sweep then prints the list again and exits with code 3 (EXIT_OMITTED), so that a script that runs it
cannot take an incomplete grid for a complete one.

--key names the model in the results file and in the chart files. It must be one of the keys of MODELS in
bench/report.py, which gives each model its name and its place in the README.
"""

from __future__ import annotations

import argparse
import bisect
import datetime
import hashlib
import importlib.util
import json
import os
import random
import statistics
import subprocess
import sysconfig
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def report_models() -> dict:
    """MODELS of bench/report.py (in the folder of this script): every model key, in the order of the README."""
    spec = importlib.util.spec_from_file_location("bench_report", Path(__file__).resolve().parent / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    return report.MODELS


def post(url: str, path: str, body: dict, key: str | None, timeout: float = 600):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def get(url: str, path: str, key: str | None) -> dict:
    req = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


class Prompts:
    """Prompt bodies of a given token count, cut from the Python standard library sources in a seeded order."""

    def __init__(self, url: str, key: str | None):
        self.url, self.key = url, key
        root = Path(sysconfig.get_paths()["stdlib"])
        self.files = sorted(p for p in root.rglob("*.py") if 8_000 < p.stat().st_size < 300_000)
        if len(self.files) < 100:
            raise SystemExit(f"too few source files in {root}")

    def body(self, tokens: int, seed: int) -> str:
        r = random.Random(seed)
        text, need = [], tokens * 6
        while sum(len(t) for t in text) < need:
            src = r.choice(self.files).read_text(errors="replace")
            start = r.randrange(0, max(1, len(src) - 4000))
            text.append(src[start:])
        with post(self.url, "/tokenize", {"prompt": "".join(text)}, self.key) as resp:
            ids = json.load(resp)["tokens"][:tokens]
        with post(self.url, "/detokenize", {"tokens": ids}, self.key) as resp:
            return json.load(resp)["prompt"]


METHOD = 4
"""The method version that a results file records (bench/report.py compares only runs of one method). 4: method 3 with
exact token counts from the server's usage counts in every stream chunk; 3 estimated the tokens of a stream inside the
total's window from its share of the output text."""

EXIT_OMITTED = 3
"""The exit code of a sweep that wrote its results file but did not measure every cell that it was asked for."""

TOKEN_COUNT = "exact: the server's usage counts in every stream chunk (stream_options continuous_usage_stats)"

WARMUP_TOKENS = 1000
"""The prompt tokens of the request that the sweep sends before its first measured request and does not count: the
first request that a server gets also pays for work done once (the 27B model's first cold prefill sample was 3,652
tok/s against 3,999 and more after it, Qwen4's 6,425 against 8,592 and more). Its prompt is not one that the sweep
measures."""

SAMPLE_SEEDS = (1009, 2027, 3049, 4073)
"""The sampling seed of each run of a cell (methods 3 and 4: four runs of 1,024 tokens, four tasks, the model's own
sampling settings)."""


CACHE_COUNTERS = {"hits": "prefix_cache_hits_total", "hit_tokens": "prefix_cache_hit_tokens_total",
                  "host_hit_tokens": "host_cache_hit_tokens_total"}
"""The server counters (/metrics, prefix seventy:) that show which prompt tokens a run reused from the prefix cache:
requests that reused an entry, the prompt tokens they reused, and those of them copied back from host memory."""

CACHE_ATTEMPTS = 2
"""The attempts of a timed run whose prompts were not all in the prefix cache. The pre-sends of the second attempt
compute the prompt that was missing again, so a miss in it too shows that the server does not keep the prompts of the
cell (an engine defect, or a cache that cannot hold them), and the sweep stops."""


class SweepError(Exception):
    """A request that the sweep cannot count exactly: an error event, a stream without usage counts, or a reply of
    another length than asked."""


def request(url: str, key: str | None, model: str, messages: list, max_tokens: int, think: bool,
            seed: int | None = None) -> dict:
    """One streamed request. events: (arrival time, output tokens so far) at each chunk whose usage count grew; the
    server sends its usage counts in every chunk (stream_options continuous_usage_stats), so the count at a time is
    exact. first and last: the times of the first and the last output token."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True}, "ignore_eos": max_tokens > 1,
            "chat_template_kwargs": {"enable_thinking": think}}
    if seed is not None:
        body["seed"] = seed
    t0 = time.time()
    usage: dict = {}
    events: list[tuple[float, int]] = []
    digest = hashlib.sha256()
    with post(url, "/v1/chat/completions", body, key, timeout=7200) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            now = time.time()
            chunk = json.loads(line[6:])
            if chunk.get("error"):
                raise SweepError(f"the server sent an error: {chunk['error'].get('message', chunk['error'])}")
            if chunk.get("choices") and "usage" not in chunk:
                raise SweepError("the server sends no usage counts in its stream chunks (stream_options "
                                 "continuous_usage_stats); the sweep counts the tokens of each stream from them")
            usage = chunk.get("usage") or usage
            n = usage.get("completion_tokens", 0)
            if n > (events[-1][1] if events else 0):
                events.append((now, n))
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                digest.update(((delta.get("reasoning_content") or delta.get("reasoning") or "") + "\x1e"
                               + (delta.get("content") or "") + "\x1f").encode())
    n = usage.get("completion_tokens", 0)
    if not events or n != max_tokens:
        raise SweepError(f"the reply has {n} tokens; the request asked for {max_tokens} (with ignore_eos)")
    first, last = events[0][0], events[-1][0]
    return {"t0": t0, "first": first, "last": last, "out": n, "prompt": usage.get("prompt_tokens", 0),
            "ttft": first - t0, "events": events, "text": digest.hexdigest(),
            "rate": (n - events[0][1]) / (last - first) if last > first else None}


def together(send, count: int) -> list[dict]:
    """send(j) for j in range(count), all at the same time (one thread each). An exception in any request stops the
    sweep after all of them end."""
    res: list = [None] * count
    errors: list[BaseException] = []

    def one(j: int) -> None:
        try:
            res[j] = send(j)
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=one, args=(j,)) for j in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return res


STEP_COUNTERS = {"plain": "spec_plain_steps_total", "verify": "spec_verify_steps_total",
                 "drafted": "spec_draft_tokens_total", "accepted": "spec_accepted_tokens_total",
                 "preempted": "preemptions_total"}
"""The server counters (/metrics, prefix seventy:) that a run records as differences: decode rows without drafts,
verify rows, draft tokens proposed and accepted, and preemptions. Two runs of one cell with the same seeds that differ
in these (or in their text) did not compute the same thing."""


def counters(url: str, key: str | None) -> dict:
    """The STEP_COUNTERS and CACHE_COUNTERS of the server now."""
    req = urllib.request.Request(url + "/metrics", headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        found = {}
        for line in r.read().decode().splitlines():
            name, _, value = line.partition(" ")
            found[name] = value
    names = {**STEP_COUNTERS, **CACHE_COUNTERS}
    missing = [v for v in names.values() if "seventy:" + v not in found]
    if missing:
        raise SweepError(f"/metrics of the server has no {', '.join(missing)}")
    return {k: int(float(found["seventy:" + v])) for k, v in names.items()}


def cache_record(res: list[dict], before: dict, after: dict) -> dict:
    """The prefix-cache counters of a timed run (CACHE_COUNTERS, as differences) and the prompt tokens of its
    streams."""
    return {**{k: after[k] - before[k] for k in CACHE_COUNTERS}, "prompt_tokens": sum(r["prompt"] for r in res)}


def cache_miss(record: dict, streams: int) -> str | None:
    """None when the run of `streams` streams with this cache_record reused all but the last token of every prompt
    from the prefix cache on the GPUs, else what the counters show instead."""
    want = record["prompt_tokens"] - streams
    if record["hits"] == streams and record["hit_tokens"] == want and record["host_hit_tokens"] == 0:
        return None
    return (f"{record['hits']} prefix-cache hits for {streams} streams, {record['hit_tokens']:,} of {want:,} prompt "
            f"tokens reused, {record['host_hit_tokens']:,} of them from host memory")


def run_text(res: list[dict]) -> str:
    """One short hash of the text of all streams of a run, in stream order: two runs with the same hash made the same
    text."""
    return hashlib.sha256("".join(r["text"] for r in res).encode()).hexdigest()[:16]


def omission(context: int, streams: int | None, charts: list[str], why: str, note: str, partial: bool = False) -> dict:
    """One entry of "omitted": a cell (streams None: every cell of the context and its prefill), the charts that miss
    it, the reason as a sentence (README) and as a short note (chart); partial: the cell has values from fewer runs."""
    entry = {"context": context, "streams": streams, "charts": charts, "why": why, "note": note}
    if partial:
        entry["partial"] = True
    return entry


def tokens_at(events: list[tuple[float, int]], t: float) -> int:
    """The output tokens of a stream that had arrived at time t (the count of its last chunk at or before t)."""
    i = bisect.bisect_right([e[0] for e in events], t)
    return events[i - 1][1] if i else 0


def total_rate(res: list[dict]) -> float | None:
    """Output tokens per second of all streams together while every stream runs (from the first token of the last
    stream to start to the last token of the first stream to end). The tokens of a stream in that window are the
    difference of its exact usage counts at the two ends."""
    win0, win1 = max(r["first"] for r in res), min(r["last"] for r in res)
    if win1 <= win0:
        return None
    tokens = sum(tokens_at(r["events"], win1) - tokens_at(r["events"], win0) for r in res)
    return tokens / (win1 - win0)


TASKS = (
    "Explain in detail what this code does, section by section, and suggest concrete improvements.",
    "Write a design note in plain prose for a new member of the team: what this code is for, how its parts work "
    "together, and the risks to watch. Do not quote or write any code.",
    "Choose the most complex function in this code and write it again in full, with a clearer structure, type hints "
    "and complete docstrings. Give the whole function as code.",
    "Choose the most expensive operation in this code and work out its time and memory cost step by step, with the "
    "numbers for an input of one million items.",
)
"""The task of run r of a cell (TASKS[r % 4]), on the same code: explanation (prose and code), prose only, code
only, and step-by-step arithmetic. A drafter accepts more drafts on some kinds of text than on others; the four runs
average them, as the sets of several domains that measure speculative decoding do."""


def messages(body: str, stream: int, seed: int, task: int = 0) -> list:
    return [{"role": "user", "content": f"[stream {stream}, run {seed}] Here is part of a code base:\n\n{body}\n\n"
             + TASKS[task % len(TASKS)]}]


def gpus() -> str:
    try:
        names = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                               text=True, check=True).stdout.split("\n")
    except (OSError, subprocess.CalledProcessError):
        return ""
    names = [n.strip() for n in names if n.strip()]
    return f"{len(names)} x {names[0]}" if names else ""


def power_limit() -> str:
    """The power limit of the GPUs from nvidia-smi, for example "300 W", or "250 to 300 W" when they differ."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return ""
    watts = sorted({round(float(w)) for w in out if w.replace(".", "", 1).isdigit()})
    if not watts:
        return ""
    return f"{watts[0]} W" if len(watts) == 1 else f"{watts[0]} to {watts[-1]} W"


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def write(results: dict, out: Path) -> None:
    """The results file with one decode or prefill cell per line."""
    cells = {k: results.pop(k) for k in ("decode", "prefill")}
    text = json.dumps(results, indent=2)[:-2]
    for k, v in cells.items():
        text += f',\n  "{k}": [\n' + ",\n".join("    " + json.dumps(c) for c in v) + "\n  ]"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n}\n")


def main() -> None:
    models = report_models()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--contexts", default="2000,32000,100000", help="prompt tokens, comma-separated")
    ap.add_argument("--streams", default="1,4,8", help="requests at the same time, comma-separated")
    ap.add_argument("--repeats", type=int, default=len(SAMPLE_SEEDS), help="runs of each cell (each with its seed)")
    ap.add_argument("--output-tokens", type=int, default=1024)
    ap.add_argument("--think", choices=["on", "off"], default="on")
    ap.add_argument("--seed", type=int, default=0, help="change it for prompts that are not in the cache yet")
    ap.add_argument("--release", required=True)
    ap.add_argument("--key", default="27b", choices=list(models), metavar="KEY",
                    help="the model's short name in the results and chart files: " + ", ".join(models)
                    + " (a new model: add it to MODELS in bench/report.py first)")
    ap.add_argument("--name", help="name in the charts (default: the release)")
    ap.add_argument("--note", default="")
    ap.add_argument("--commit", default=None, help="default: the git commit of this folder")
    ap.add_argument("--gpus", default=None, help='for example "4 x Tesla V100-SXM2-32GB, NVLink"')
    ap.add_argument("--power-limit", default=None, help='for example "300 W" (default: from nvidia-smi)')
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    key = os.environ.get("SEVENTY_API_KEY")
    url = args.url.rstrip("/")
    think = args.think == "on"

    model = get(url, "/v1/models", key)["data"][0]["id"]
    try:
        info = get(url, "/info", key)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"the server has no /info ({e}); the sweep needs its kv_tokens, max_model_len and "
                         "max_num_seqs to know which cells fit") from e
    missing = [k for k in ("kv_tokens", "max_model_len", "max_num_seqs") if not info.get(k)]
    if missing:
        raise SystemExit(f"/info of the server has no {', '.join(missing)}; the sweep needs them to know which cells "
                         "fit")
    prompts = Prompts(url, key)
    decode, prefill, omitted = {}, {}, []
    started = None
    counts = [int(x) for x in args.streams.split(",")]
    kv, max_len, seqs = info["kv_tokens"], info["max_model_len"], info["max_num_seqs"]

    def omit(entry: dict) -> None:
        omitted.append(entry)
        print("NOT MEASURED: " + entry["why"], flush=True)

    def save() -> None:
        """Write the results measured so far, so that a sweep that stops early keeps its finished cells."""
        draft = info.get("draft_name") or ("yes" if info.get("draft") else "none")
        results = {
            "format": 1,
            "method": METHOD,
            "token_count": TOKEN_COUNT,
            "release": args.release,
            "key": args.key,
            "name": args.name or args.release,
            "note": args.note,
            "commit": commit() if args.commit is None else args.commit,
            "date": datetime.datetime.fromtimestamp(started or time.time(), datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%MZ"),
            "setup": {
                "gpus": args.gpus or gpus(),
                "power_limit": args.power_limit or power_limit(),
                "tensor_parallel": info.get("tensor_parallel"),
                "server_version": info.get("version", ""),
                "model": info.get("model_name") or Path(info.get("model", model)).name,
                "drafter": draft,
                "kv_cache": info.get("kv_dtype", ""),
                "thinking": think,
                "output_tokens": args.output_tokens,
                "sampling": info.get("sampling") or "the model's own (generation_config.json)",
                "prompt": "Python standard library source code",
            },
            "decode": [dict(context=c, streams=s, **v) for (c, s), v in sorted(decode.items())],
            "prefill": [{"context": c, "tokens_per_s": v} for c, v in sorted(prefill.items())],
        }
        if omitted:
            results["omitted"] = omitted
        write(results, args.out)

    for ctx in (int(x) for x in args.contexts.split(",")):
        if ctx + args.output_tokens + 64 > max_len:
            omit(omission(ctx, None, ["total", "stream", "prefill"],
                          f"{ctx:,} tokens of context and {args.output_tokens:,} output tokens do not fit in the "
                          f"server's context length ({max_len:,} tokens), so that context is not measured.",
                          f"longer than the server's context length ({max_len:,} tokens)"))
            continue
        need = {n: n * (ctx + args.output_tokens + 64) for n in counts}
        cells = [n for n in counts if need[n] <= kv and n <= seqs]
        for n in counts:
            if need[n] > kv:
                omit(omission(ctx, n, ["total", "stream"],
                              f"{n} streams at {ctx:,} tokens of context need more KV cache than the server has "
                              f"({need[n] / 1e6:.2f}M against {kv / 1e6:.2f}M tokens), so that cell is not "
                              "measured.",
                              f"needs {need[n] / 1e6:.2f}M KV tokens, the server has {kv / 1e6:.2f}M"))
            elif n > seqs:
                omit(omission(ctx, n, ["total", "stream"],
                              f"{n} streams at {ctx:,} tokens of context: the server runs at most {seqs} requests at "
                              "the same time (max_num_seqs), so that cell is not measured.",
                              f"the server runs at most {seqs} requests at once"))
        if not cells:
            continue
        bodies = [prompts.body(ctx, 100_000 * args.seed + 7919 * i + ctx) for i in range(max(cells))]
        msgs = [messages(b, i, args.seed) for i, b in enumerate(bodies)]
        if started is None:
            request(url, key, model, messages(prompts.body(WARMUP_TOKENS, -1 - args.seed), -1, args.seed), 1, think)
            started = time.time()
        for m in msgs:
            warm = request(url, key, model, m, 1, think)
            prefill.setdefault(ctx, []).append(round(warm["prompt"] / (warm["first"] - warm["t0"])))
        print(f"context {ctx:>7,}: cold prefill {statistics.mean(prefill.get(ctx, [0])):,.0f} tok/s", flush=True)
        save()
        for streams in cells:
            for rep in range(args.repeats):
                run_msgs = [messages(bodies[j], j, args.seed, rep) for j in range(streams)]
                base = SAMPLE_SEEDS[rep % len(SAMPLE_SEEDS)] + 100_000 * (rep // len(SAMPLE_SEEDS))
                for attempt in range(1, CACHE_ATTEMPTS + 1):
                    for m in run_msgs:
                        request(url, key, model, m, 1, think)
                    before = counters(url, key)
                    res = together(lambda j: request(url, key, model, run_msgs[j], args.output_tokens, think,
                                                     base + j), streams)
                    after = counters(url, key)
                    cached = cache_record(res, before, after)
                    miss = cache_miss(cached, streams)
                    if miss is None:
                        break
                    if attempt == CACHE_ATTEMPTS:
                        raise SweepError(f"{streams} streams at {ctx:,} tokens, run {rep + 1}: the prompts were not "
                                         f"in the prefix cache in {CACHE_ATTEMPTS} attempts ({miss})")
                    print(f"context {ctx:>7,} streams {streams} run {rep + 1}: not every prompt was in the prefix "
                          f"cache ({miss}); the run is not counted and runs again", flush=True)
                cached["discarded"] = attempt - 1
                if any(r["rate"] is None for r in res):
                    raise SweepError(f"a stream of {streams} at {ctx:,} tokens got all of its tokens in one chunk, so "
                                     "it has no rate")
                total = total_rate(res)
                cell = decode.setdefault((ctx, streams), {"per_stream": [], "total": [], "ttft_cached": [],
                                                          "texts": [], "steps": [], "cached": []})
                cell["texts"].append(run_text(res))
                cell["steps"].append({k: after[k] - before[k] for k in STEP_COUNTERS})
                cell["cached"].append(cached)
                cell["per_stream"].append(round(statistics.mean(r["rate"] for r in res), 1))
                cell["total"].append(round(total, 1) if total is not None else None)
                cell["ttft_cached"].append(round(statistics.mean(r["ttft"] for r in res), 3))
                total_text = (f"{total:6.1f} in total" if total is not None else
                              "no total (the streams did not all run together)")
                print(f"context {ctx:>7,} streams {streams} run {rep + 1}: "
                      f"{cell['per_stream'][-1]:6.1f} tok/s per stream, {total_text}, "
                      f"first token {cell['ttft_cached'][-1]:.2f} s, text {cell['texts'][-1]}, "
                      f"steps {cell['steps'][-1]}, cached {cell['cached'][-1]}", flush=True)
                save()
            short = sum(t is None for t in decode[(ctx, streams)]["total"])
            if short:
                omit(omission(ctx, streams, ["total"],
                              f"{streams} streams at {ctx:,} tokens of context: in {short} of {args.repeats} runs the "
                              "streams did not all run at the same time, so those runs have no total"
                              + (" and the cell has no total." if short == args.repeats else
                                 f"; the total is the mean of the other {args.repeats - short}."),
                              "the streams did not all run at once in any run" if short == args.repeats else
                              f"total of {args.repeats - short} of {args.repeats} runs: in the others the streams did "
                              "not all run at once", partial=short < args.repeats))
                save()

    save()
    print(args.out)
    if omitted:
        print(f"{len(omitted)} cells or context lengths were not measured (see \"omitted\" in {args.out}):",
              flush=True)
        for entry in omitted:
            print("  " + entry["why"], flush=True)
        raise SystemExit(EXIT_OMITTED)


if __name__ == "__main__":
    try:
        main()
    except SweepError as e:
        raise SystemExit(f"the sweep stopped: {e} (the results file keeps the cells measured before)") from e
