"""Speed charts and a speed sheet from benchmark results, one results file per release.

    python bench/report.py --images docs/images
    python bench/report.py --html speed-sheet.html
    python bench/report.py --markdown
    python bench/report.py --repeat bench/results/A.json bench/results/B.json

Each file in bench/results/ (or the folder that --results gives) holds the speed of one release:

    {"format": 1, "method": 2, "release": "1.0.0", "key": "27b", "name": "1.0.0", "note": "...", "commit": "079485e",
     "date": "2026-11-19T09:15Z", "setup": {...},
     "decode": [{"context": 2000, "streams": 4, "per_stream": [224.2, 154.8], "total": [896.6, 619.3],
                 "ttft_cached": [0.141, 0.134]}, ...],
     "prefill": [{"context": 2000, "tokens_per_s": [2796, 2846]}, ...]}

decode: requests of `context` prompt tokens that are already in the prefix cache, `streams` of them at the same time.
per_stream is the output tokens/s of one request (first to last token), total the output tokens/s of all requests
together while all of them run; each list has one value per run, and total has null for a run whose streams did not
all run at the same time (results files before method 4 leave such runs out, so their total lists can be shorter).
ttft_cached is the time to the first token of each run (the mean of its streams); the speed sheet shows the median of
the runs. cached (results files from bench/sweep.py with prefix-cache counters) has one record per run: the server's
prefix-cache hits, hit tokens and host hit tokens during the run and the prompt tokens of its streams. A run counts
only when every stream reused all but the last token of its prompt from the prefix cache on the GPUs: report.py stops
with an error on a results file with a record that shows another count (the sweep repeats such a run, so a file of a
complete sweep has none). Older results files have no records.
prefill: prompt tokens/s of one cold prompt.
method: how the numbers were measured. 4 is bench/sweep.py with exact token counts (the server's usage counts in every
stream chunk; token_count says so); 3 is bench/sweep.py from 1.9.3 to 2.0.1, the same runs with the tokens of each
stream inside the window of the total estimated from its share of the output text (four runs with four tasks and
fixed sampling seeds, 1,024 tokens per request, the model's own sampling settings); 2 is bench/sweep.py before (two
runs of one task, unseeded, temperature 0.6, 512 tokens). A file without it is method 1 (earlier sweeps, where total
is the sum of the per-stream rates). setup.power_limit is the power limit of the GPUs (bench/sweep.py reads it from
nvidia-smi). A release is compared only with earlier releases of the same method on the same GPUs (setup.gpus)
at the same power limit: the change, the lighter lines and the best value so far of each figure.

key names the model of a run (27b when it is missing); MODELS lists every key with the model's name, in the order of the
README speed section. omitted, when there, lists the cells that were not measured: {"context", "streams" (null: every
cell of that context and its prefill), "charts" (the charts that miss it), "why" (a sentence that says why), "note" (a
few words for the chart), "partial" (true: the cell has values from fewer runs)}; results files before method 4 have the
sentences only. Each chart names under its axis the cells that it misses. A results file can have any set of context
lengths: the context axis ends at 256K, or at the power of two above the longest context. A chart that has no measured
value is not written.

--markdown prints the README speed block of the newest release of each model, in the order of MODELS: a collapsed
section with the model, its build and drafter kind, the chart links (docs/images), and under the charts a collapsed
section with the decode and prefill tables (the mean of the runs of each cell, as the charts show it; a cell that was
not measured has no row). --images writes the README charts of the newest release of each model, light and dark, with no lines
of earlier releases. --html writes one self-contained page with every release; each release is drawn over the one before
it of the same model.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import NamedTuple

CONTEXT_MAX = 262144
METHOD = 4
"""The method of bench/sweep.py now (its METHOD); the speed sheet marks runs of earlier methods."""
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
SLOTS = 8
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#6f6e69", "grid": "#e6e6e3",
              "axis": "#c3c2b7", "zone": "#f2f4fa", "edge": "#e1e0d9",
              "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]},
    "dark": {"surface": "#0a0d18", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#9a998f", "grid": "#1d2130",
             "axis": "#3a3f4e", "zone": "#121729", "edge": "#2a2f3d",
             "series": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]},
}
THEMES["css"] = {k: (f"var(--c-{k})" if k != "series" else [f"var(--c-s{i + 1})" for i in range(SLOTS)])
                 for k in THEMES["light"]}
CHARTS = {
    "total": ("Total decode speed", "Output tokens per second of all streams together"),
    "stream": ("Decode speed per stream", "Output tokens per second that each request receives"),
    "prefill": ("Prefill speed", "Prompt tokens per second for one prompt that is not in the cache"),
}
README_IMAGES = "docs/images"


class Model(NamedTuple):
    """A model of the README speed section: its name, what kind of model it is, and its checkpoint (the results file
    records the checkpoint too; this one applies when the results file has a local folder name). The README block
    names it as title (default: name) with "(build, drafter kind)" when build is set, and its chart pictures as alt
    (default: name)."""

    name: str
    kind: str
    checkpoint: str
    build: str = ""
    title: str = ""
    alt: str = ""


MODELS = {
    "qwen4-35b-a3b": Model("Qwen4-35B-A3B", "Mixture of experts", "RadixArk/Qwen4-35B-A3B-NVFP4", "NVFP4"),
    "flash-next": Model("Qwen3.8 Flash-Next", "Mixture of experts", "nvidia/Qwen3.8-Flash-Next-FP4-Local", "NVFP4"),
    "flash-next-offload": Model("Qwen3.8 Flash-Next with 25 % of the experts in host memory", "Mixture of experts",
                                "nvidia/Qwen3.8-Flash-Next-FP4-Local",
                                title="Qwen3.8 Flash-Next, 25 % of the experts in host memory",
                                alt="Flash-Next with offload"),
    "27b": Model("Qwen3.8-27B", "Dense model", "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4", "NVFP4"),
    "mistral-5-nano": Model("Mistral 5 Nano", "Mixture of experts", "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                            "MXFP4 experts"),
    "inkling-2-mini": Model("Inkling 2 Mini", "Mixture of experts", "thinkingmachines/Inkling-2-Mini", "NVFP4"),
    "minicpm5-15b-a2.5b": Model("MiniCPM5-15B-A2.5B", "Mixture of experts", "openbmb/MiniCPM5-15B-A2.5B", "BF16"),
}
"""Every model key of the results files, in the order of the README speed section. bench/sweep.py accepts only these
keys: add a model here before its first sweep."""
RETIRED = {"27b", "flash-next-offload"}
"""Models whose charts left the README (their results files stay readable and bench/sweep.py still takes their keys):
the README speed block and its pictures leave them out."""


def load(folder: Path) -> list[dict]:
    """All results files of a folder, oldest release first (each one checked)."""
    runs = [read(p) for p in sorted(folder.glob("*.json"))]
    return sorted(runs, key=lambda r: (r["date"], _version(r.get("release", ""))))


def read(path: Path) -> dict:
    """A results file. Stops with an error when a decode run's prefix-cache record (cached) shows that a stream did not
    reuse all but the last token of its prompt from the prefix cache on the GPUs, or when a cell has records for
    only some of its runs: such a run did not measure cached prompts."""
    run = json.loads(path.read_text())
    for c in run.get("decode", []):
        records = c.get("cached")
        if records is None:
            continue
        cell = f"{c['streams']} streams at {c['context']:,} tokens"
        if len(records) != len(c.get("per_stream", [])):
            raise SystemExit(f"{path}: {cell} has {len(records)} prefix-cache records for "
                             f"{len(c.get('per_stream', []))} runs")
        for i, r in enumerate(records):
            want = r["prompt_tokens"] - c["streams"]
            if r["hits"] != c["streams"] or r["hit_tokens"] != want or r["host_hit_tokens"]:
                raise SystemExit(f"{path}: {cell}, run {i + 1}: {r['hits']} prefix-cache hits, {r['hit_tokens']:,} "
                                 f"of {want:,} prompt tokens reused, {r['host_hit_tokens']:,} from host memory; the "
                                 "run did not measure cached prompts (measure the cell again)")
    return run


def _version(release: str) -> tuple:
    """A release name as numbers for ordering (1.10.0 after 1.9.8); other names sort first."""
    parts = release.split("-")[0].split(".")
    return tuple(int(x) for x in parts) if all(x.isdigit() for x in parts) else ()


def method(run: dict) -> int:
    return int(run.get("method", 1))


def machine(run: dict) -> tuple:
    """The GPUs and their power limit: speeds compare only on the same GPUs at the same power limit."""
    s = run.get("setup", {})
    return s.get("gpus", ""), s.get("power_limit", "")


def key(run: dict) -> str:
    """The model's short name of a run (results files before 1.3.0 have none: the 27B model)."""
    return run.get("key", "27b")


def model(run: dict) -> Model:
    """The README model of a run; a key that MODELS does not list names itself."""
    return MODELS.get(key(run)) or Model(key(run), "Model", "")


def gpu_count(setup: dict) -> int | None:
    """The number of GPUs that ran the model: the tensor parallel size, else the count in setup.gpus."""
    if setup.get("tensor_parallel"):
        return int(setup["tensor_parallel"])
    head = str(setup.get("gpus", "")).split(" x ")[0].strip()
    return int(head) if head.isdigit() else None


def gpus_label(setup: dict) -> str:
    """The GPU count in words, for example "4 GPUs", or "" when the results file does not record it."""
    n = gpu_count(setup)
    return "" if n is None else ("1 GPU" if n == 1 else f"{n} GPUs")


def drafter_kind(drafter: str) -> str:
    """The kind of a drafter from the name that the results file records: MTP, DFlash2, DSpark, or "" for another."""
    low = drafter.lower()
    if low.rsplit("/", 1)[-1] == "mtp":
        return "MTP"
    return next((k for k in ("DFlash2", "DSpark") if k.lower() in low), "")


def drafter_label(setup: dict) -> str:
    """The drafter in a few words for a chart: "MTP drafter", "DSpark drafter", "no drafter" or the drafter's name."""
    drafter = str(setup.get("drafter") or "none")
    if drafter == "none":
        return "no drafter"
    if drafter == "yes":
        return "a drafter"
    kind = drafter_kind(drafter)
    return f"{kind} drafter" if kind else f"drafter {drafter.rsplit('/', 1)[-1]}"


def measured_build(run: dict) -> str:
    """The build that the numbers come from when it is not the release of the file: measured_with (a results file
    carried to a later release) or setup.server_version (the server's /info version, recorded by bench/sweep.py), else
    ""."""
    built = run.get("measured_with") or run.get("setup", {}).get("server_version") or ""
    return built if built and built != run["release"] else ""


def run_label(run: dict) -> str:
    """The words after the release in a chart: the note (else the model and its drafter), the GPU count and the
    power limit, each only once."""
    s = run.get("setup", {})
    parts = [run.get("note") or f"{model(run).name}, {drafter_label(s)}"]
    if "GPU" not in parts[0]:
        parts.append(gpus_label(s))
    power = s.get("power_limit", "")
    if power not in parts[0]:
        parts.append(power)
    return ", ".join(p for p in parts if p)


def earlier(runs: list[dict], i: int) -> list[dict]:
    """The releases before runs[i] that were measured with the same method on the same GPUs at the same power
    limit, for the same model, oldest first."""
    return [r for r in runs[:i] if method(r) == method(runs[i]) and machine(r) == machine(runs[i])
            and key(r) == key(runs[i])]


def best_points(runs: list[dict], kind: str) -> dict:
    """Best mean of each point of a chart over runs: {(series, context): (value, release name)}."""
    best = {}
    for r in runs:
        for s, pts in series(r, kind).items():
            for c, m, *_ in pts:
                if (s, c) not in best or m > best[(s, c)][0]:
                    best[(s, c)] = (m, r["name"])
    return best


OMITTED_KV = re.compile(r"(\d+) streams at ([\d,]+) tokens of context need more KV cache than .*?\(([\d.]+M) "
                        r"against ([\d.]+M) tokens\)")
OMITTED_LENGTH = re.compile(r"([\d,]+) tokens of context and [\d,]+ output tokens do not fit in the server's context "
                            r"length \(([\d,]+) tokens\)")


def omissions(run: dict) -> list[dict]:
    """The cells that a run did not measure, each as {"context", "streams", "charts", "why", "note"}. The sentences of
    results files before method 4 are read back into cells; a sentence that names no cell stays a note for every
    chart (context None)."""
    out = []
    for o in run.get("omitted", []):
        if isinstance(o, dict):
            out.append(o)
            continue
        kv, length = OMITTED_KV.match(o), OMITTED_LENGTH.match(o)
        if kv:
            out.append({"context": int(kv.group(2).replace(",", "")), "streams": int(kv.group(1)),
                        "charts": ["total", "stream"], "why": o,
                        "note": f"needs {kv.group(3)} KV tokens, the server has {kv.group(4)}"})
        elif length:
            out.append({"context": int(length.group(1).replace(",", "")), "streams": None,
                        "charts": ["total", "stream", "prefill"], "why": o,
                        "note": f"longer than the server's context length ({length.group(2)} tokens)"})
        else:
            out.append({"context": None, "streams": None, "charts": list(CHARTS), "why": o, "note": o})
    return out


def omission_notes(run: dict, kind: str) -> list[str]:
    """The lines under a chart that name the cells it misses, for example "Not measured: 8 streams at 256K (needs
    2.06M KV tokens, the server has 1.96M)"."""
    lines = []
    for o in omissions(run):
        if kind not in o["charts"]:
            continue
        if o["context"] is None:
            where = ""
        elif o["streams"] is None or kind == "prefill":
            where = f"{short_tokens(o['context'])} "
        else:
            where = f"{stream_name(o['streams'])} at {short_tokens(o['context'])} "
        head = "Fewer runs" if o.get("partial") else "Not measured"
        lines.append(f"{head}: {where}({o['note']})" if where else f"{head}: {o['note']}")
    return lines


def k_label(tokens: int) -> str:
    """Tick label in units of 1024 tokens (context windows are powers of two: 256K = 262,144, 1M = 1,048,576)."""
    if tokens == 0:
        return "0"
    return f"{tokens // 1048576}M" if tokens % 1048576 == 0 else f"{tokens // 1024}K"


def short_tokens(tokens: int) -> str:
    """A measured context length in a few characters for the README: 2K for 2,000, 1M for 1,000,000."""
    return f"{round(tokens / 1e6, 1):g}M" if tokens >= 1_000_000 else f"{round(tokens / 1000):g}K"


def measured(values: list | None) -> list:
    """The values of the runs of a cell that have one (a run with no total has null)."""
    return [v for v in values or () if v is not None]


def mean(values: list) -> float | None:
    """The mean of the runs of a cell that have a value, or None when no run has one (for example no total)."""
    values = measured(values)
    return statistics.mean(values) if values else None


def run_value(c: dict, key: str, i: int) -> float | None:
    """The value of run i of a decode cell, or None: the run has none, or the cell's list is not one entry per run (a
    results file before method 4 leaves out the runs without a total, so an index there is not a run)."""
    values = c.get(key) or []
    if len(values) != len(c.get("per_stream") or []) or i >= len(values):
        return None
    return values[i]


def figure(value: float | None, digits: int = 0) -> str:
    """A table figure with thousands separators, or an empty cell."""
    return "" if value is None else f"{value:,.{digits}f}"


def series(run: dict, kind: str) -> dict:
    """{streams: [(context, mean, low, high, runs)]}; prefill has one series under the key 0. Cells without values
    are left out."""
    out: dict[int, list] = {}
    if kind == "prefill":
        for c in run.get("prefill", []):
            v = c["tokens_per_s"]
            if v:
                out.setdefault(0, []).append((c["context"], statistics.mean(v), min(v), max(v), len(v)))
    else:
        key = "total" if kind == "total" else "per_stream"
        for c in run.get("decode", []):
            v = measured(c.get(key))
            if v:
                out.setdefault(c["streams"], []).append((c["context"], statistics.mean(v), min(v), max(v), len(v)))
    return {s: sorted(p) for s, p in sorted(out.items())}


def axis_end(*point_sets: dict) -> int:
    """The end of the context axis: 256K, or the first power of two at or above the longest context of the
    series."""
    longest = max((p[0] for pts in point_sets for ps in pts.values() for p in ps), default=0)
    end = CONTEXT_MAX
    while end < longest:
        end *= 2
    return end


def has_chart(run: dict, kind: str) -> bool:
    """Whether a run has at least one measured value for a chart."""
    return bool(series(run, kind))


def axis_top(vmax: float) -> tuple[float, float]:
    """A round step for about 5 gridlines and the first multiple of it above vmax."""
    raw = max(vmax, 1.0) / 5
    mag = 10 ** math.floor(math.log10(raw))
    step = next(f * mag for f in (1, 2, 2.5, 5, 10) if f * mag >= raw)
    return step, math.ceil(vmax * 1.04 / step) * step


def stream_name(s: int) -> str:
    return "1 stream" if s == 1 else f"{s} streams"


def text(x, y, s, pal, size=13, fill="ink2", anchor="start", weight=400, halo=False) -> str:
    """One SVG text element in the chart font; halo draws a surface outline under the glyphs."""
    extra = (f' paint-order="stroke" stroke="{pal["surface"]}" stroke-width="4" stroke-linejoin="round"'
             if halo else "")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{pal[fill]}" '
            f'text-anchor="{anchor}"{extra}>{html.escape(s)}</text>')


def chart(kind: str, run: dict, prev: dict | None, theme: str, width: int, height: int, titled: bool,
          best: dict | None = None) -> str:
    """One chart as an SVG document: the release's points and lines, the previous release as lighter lines, the
    range of the runs as a vertical bar at each point, and the context lengths that were not measured as a band."""
    pal = THEMES[theme]
    narrow = width < 520
    notes = omission_notes(run, kind)
    height += 20 * len(notes)
    cur, old = series(run, kind), series(prev, kind) if prev else {}
    values = [p[3] for pts in list(cur.values()) + list(old.values()) for p in pts]
    step, top_v = axis_top(max(values) if values else 1.0)
    end = axis_end(cur, old)
    measured = max((p[0] for pts in cur.values() for p in pts), default=0)
    labels = max((7.6 * len(stream_name(k)) + 22 for k in cur), default=0) if len(cur) > 1 else 0
    left, right, bottom = (46 if narrow else 58), 16 + (labels if measured > end * 0.8 else 0), 48 + 20 * len(notes)
    names = [stream_name(k) for k in cur] if len(cur) > 1 else []
    lighter = f"Lighter lines: {prev['name']}" if prev and not narrow else ""
    row_end = left + sum(24 + 7.4 * len(n) + 18 for n in names)
    wrap = bool(lighter) and bool(names) and row_end + 24 + 7.4 * len(lighter) > width - right
    label = run_label(run)
    built = measured_build(run)
    name = f"seventy {run['name']}" + (f" measured with {built}" if built else "") + (f" ({label})" if label else "")
    aria = f"{model(run).name}: {CHARTS[kind][0]}"
    stacked = titled and (left - 34) + 10.6 * len(CHARTS[kind][0]) + 24 + 7.0 * len(name) > width - right
    top = (104 if titled else 44) + (20 if wrap else 0) + (22 if stacked else 0)
    pw, ph = width - left - right, height - top - bottom
    leg_y = top - 22

    def px(c):
        return left + c / end * pw

    def py(v):
        return top + ph - v / top_v * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
           f'height="{height}" font-family="{FONT}" role="img" aria-label="{html.escape(aria)}">']
    out.append(f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" fill="{pal["surface"]}" '
               f'stroke="{pal["edge"]}"/>')
    if titled:
        out.append(text(left - 34 if not narrow else 16, 34, CHARTS[kind][0], pal, 19, "ink", weight=600))
        out.append(text(left - 34 if not narrow else 16, 56, CHARTS[kind][1], pal, 14, "ink2"))
        if stacked:
            out.append(text(left - 34 if not narrow else 16, 78, name, pal, 13, "muted"))
        else:
            out.append(text(width - right - 4, 34, name, pal, 13, "muted", "end"))
    if measured < end * 0.95:
        zx = px(measured) + 18
        out.append(f'<rect x="{zx:.1f}" y="{top}" width="{left + pw - zx:.1f}" height="{ph}" fill="{pal["zone"]}"/>')
        out.append(text(left + pw - 10, top + 20, "Not measured yet", pal, 13, "muted", "end"))
    v = 0.0
    while v <= top_v + 1e-9:
        y = py(v)
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" '
                   f'stroke="{pal["axis"] if v == 0 else pal["grid"]}" stroke-width="1"/>')
        out.append(text(left - 8, y + 4.5, f"{v:,.0f}", pal, 13, "muted", "end"))
        v += step
    tick = end // (4 if pw < 440 else 8)
    for c in range(0, end + 1, tick):
        anchor = "end" if c == end else ("start" if c == 0 else "middle")
        out.append(text(px(c), top + ph + 20, k_label(c), pal, 13, "muted", anchor))
    out.append(text(left + pw / 2, top + ph + 40, "Context length (tokens)", pal, 13, "muted", "middle"))
    for i, line in enumerate(notes):
        out.append(text(left - 34 if not narrow else 16, top + ph + 64 + 20 * i, line, pal, 13, "ink2"))

    keys = list(cur) or list(old)
    color = {s: pal["series"][i % SLOTS] for i, s in enumerate(keys)}
    for s, pts in old.items():
        col = color.get(s, pal["muted"])
        d = " ".join(f"{px(c):.1f},{py(m):.1f}" for c, m, *_ in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-opacity="0.38" stroke-width="1.5" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        for c, m, *_ in pts:
            out.append(f'<circle cx="{px(c):.1f}" cy="{py(m):.1f}" r="2.5" fill="{col}" fill-opacity="0.38"/>')
    hits = []
    for s, pts in cur.items():
        col = color[s]
        d = " ".join(f"{px(c):.1f},{py(m):.1f}" for c, m, *_ in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" '
                   f'stroke-linecap="round"/>')
        before = {p[0]: p[1] for p in old.get(s, [])}
        for c, m, lo, hi, n in pts:
            x, y = px(c), py(m)
            if hi - lo > 0.005 * top_v:
                out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{py(lo):.1f}" y2="{py(hi):.1f}" stroke="{col}" '
                           f'stroke-opacity="0.45" stroke-width="2" stroke-linecap="round"/>')
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="{pal["surface"]}" '
                       f'stroke-width="2"/>')
            if theme == "css":
                who = "One prompt" if kind == "prefill" else stream_name(s)
                unit = "prompt tokens/s" if kind == "prefill" else ("tok/s in total" if kind == "total" else
                                                                     "tok/s per stream")
                lines = [f"{who} at {c:,} tokens", f"{m:,.0f} {unit}"]
                if n > 1:
                    lines.append(f"{n} runs: {lo:,.0f} to {hi:,.0f}")
                if c in before and prev:
                    lines.append(f"{prev['name']}: {before[c]:,.0f} ({(m / before[c] - 1) * 100:+.0f}%)")
                if best and (s, c) in best:
                    bv, bn = best[(s, c)]
                    lines.append("Best so far" if bn == run["name"] else f"Best so far: {bv:,.0f} ({bn})")
                hits.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="13" fill="transparent" tabindex="0" '
                            f'data-tip="{html.escape("|".join(lines))}"/>')
    if len(cur) > 1:
        polys = {s: [(px(c), py(m)) for c, m, *_ in pts] for s, pts in cur.items()}
        last_x = max(px(pts[-1][0]) for pts in cur.values())

        def crossings(s, ly, x):
            """The y of each other series' line under the end label of series s at height ly (the label's box:
            from x + 13 to its end, 9 px above and below ly)."""
            x0, x1 = x + 13, x + 20 + 7.6 * len(stream_name(s))
            hit = []
            for other, pl in polys.items():
                if other == s:
                    continue
                for (xa, ya), (xb, yb) in zip(pl, pl[1:]):
                    lo, hi = max(xa, x0), min(xb, x1)
                    if lo > hi:
                        continue
                    y_lo, y_hi = (ya + (yb - ya) * (xx - xa) / (xb - xa) if xb != xa else ya for xx in (lo, hi))
                    if min(y_lo, y_hi) <= ly + 9 and max(y_lo, y_hi) >= ly - 9:
                        hit.append((y_lo + y_hi) / 2)
            return hit

        ends = sorted(((py(pts[-1][1]), px(pts[-1][0]), s) for s, pts in cur.items()), key=lambda e: e[0])
        ys = [e[0] for e in ends]
        for _ in range(50):
            for i in range(1, len(ys)):
                if ys[i] - ys[i - 1] < 17:
                    shift = (17 - (ys[i] - ys[i - 1])) / 2
                    ys[i - 1] -= shift
                    ys[i] += shift
        spans = [(x + 13, x + 20 + 7.6 * len(stream_name(s))) for _, x, s in ends]
        for i, (y, x, s) in enumerate(ends):
            # A series that ends before the others: its label must not sit on another series' line. It goes to
            # the nearest height above or below where no line crosses it and no label beside it is within 17 px
            # (the side away from the line first).
            hit = crossings(s, ys[i], x) if x < last_x - 1 else []
            if not hit:
                continue
            first = -1 if sum(hit) / len(hit) >= ys[i] else 1
            beside = [ys[k] for k in range(len(ends)) if k != i and spans[k][0] < spans[i][1]
                      and spans[i][0] < spans[k][1]]
            for d in range(2, 120, 2):
                ly = next((ys[i] + side * d for side in (first, -first)
                           if top + 8 <= ys[i] + side * d <= top + ph - 4
                           and not crossings(s, ys[i] + side * d, x)
                           and all(abs(ys[i] + side * d - b) >= 17 for b in beside)), None)
                if ly is not None:
                    ys[i] = ly
                    break
        for (y, x, s), ly in zip(ends, ys):
            lx = x + 16
            if abs(ly - y) > 2:
                out.append(f'<line x1="{x + 6:.1f}" y1="{y:.1f}" x2="{lx - 3:.1f}" y2="{ly:.1f}" '
                           f'stroke="{pal["muted"]}" stroke-width="1"/>')
            out.append(text(lx, ly + 4.5, stream_name(s), pal, 13, "ink", weight=600, halo=True))
    lx = left
    if names:
        if wrap:
            leg_y -= 20
        for s in cur:
            out.append(f'<line x1="{lx}" x2="{lx + 18}" y1="{leg_y}" y2="{leg_y}" stroke="{color[s]}" '
                       f'stroke-width="2"/><circle cx="{lx + 9}" cy="{leg_y}" r="4" fill="{color[s]}"/>')
            out.append(text(lx + 24, leg_y + 4.5, stream_name(s), pal, 13, "ink2"))
            lx += 24 + 7.4 * len(stream_name(s)) + 18
    if lighter:
        if wrap:
            lx, leg_y = left, leg_y + 20
        first = pal["series"][0]
        out.append(f'<line x1="{lx}" x2="{lx + 18}" y1="{leg_y}" y2="{leg_y}" stroke="{first}" '
                   f'stroke-opacity="0.38" stroke-width="1.5"/>')
        out.append(text(lx + 24, leg_y + 4.5, lighter, pal, 13, "ink2"))
    out += hits
    out.append("</svg>")
    return "\n".join(out)


def newest(runs: list[dict]) -> dict[str, dict]:
    """The newest run of each model (key) that is not RETIRED, in the order of MODELS; keys that MODELS does not list
    come last, in the order of their first runs."""
    out: dict[str, dict] = {}
    for r in runs:
        if key(r) not in RETIRED:
            out[key(r)] = r
    order = list(MODELS)
    return dict(sorted(out.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order)))


def write_images(runs: list[dict], folder: Path) -> list[Path]:
    """README charts of the newest release of each model, light and dark, without earlier releases:
    speed-<model>-<chart>-<theme>.svg. A chart without measured values is not written."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, run in newest(runs).items():
        for kind in CHARTS:
            if not has_chart(run, kind):
                continue
            for theme in ("light", "dark"):
                p = folder / f"speed-{k}-{kind}-{theme}.svg"
                p.write_text(chart(kind, run, None, theme, 880, 380 if kind != "prefill" else 340, True) + "\n")
                paths.append(p)
    return paths


def tables(run: dict) -> list[str]:
    """The lines of the collapsed section under the README charts of one model: the decode table (context, streams,
    tokens/s per stream and in total) and the prefill table (prompt, tokens/s, the time to read the prompt at that
    speed). Each figure is the mean of the runs of its cell, as the charts show it. A cell without a measured value
    has no row (the chart names the cells that were not measured); a table without rows is left out."""
    decode = sorted((c for c in run.get("decode", []) if measured(c.get("per_stream"))),
                    key=lambda c: (c["context"], c["streams"]))
    prefill = sorted((c["context"], mean(c["tokens_per_s"])) for c in run.get("prefill", []) if c["tokens_per_s"])
    if not decode and not prefill:
        return []
    out = ["<details>", "<summary>Measured values</summary>", ""]
    if decode:
        out += ["| Context (tokens) | Streams | Tokens/s per stream | Tokens/s in total |", "|---:|---:|---:|---:|"]
        out += [f"| {c['context']:,} | {c['streams']} | {figure(mean(c.get('per_stream')))} | "
                f"{figure(mean(c.get('total')))} |" for c in decode]
        out.append("")
    if prefill:
        out += ["| Prompt (tokens) | Prefill tokens/s | Prefill time |", "|---:|---:|---:|"]
        out += [f"| {ctx:,} | {v:,.0f} | {ctx / v:,.1f} s |" for ctx, v in prefill]
        out.append("")
    return out + ["</details>"]


def readme_block(run: dict) -> str:
    """The README speed block of one model, as the README holds it: a collapsed section whose summary names the
    model, its build and its drafter kind, with the light and dark chart of each chart kind that the run has and,
    under the charts, the collapsed section of tables. A picture's closing tag goes on a line of its own when one of
    the block's image lines would pass 120 characters."""
    k, m = key(run), model(run)
    drafter = drafter_kind(str(run.get("setup", {}).get("drafter") or "none"))
    parts = [p for p in (m.build, drafter) if p]
    summary = f"<b>{m.title or m.name}</b>" + (f" ({', '.join(parts)})" if m.build and parts else "")
    pictures = []
    for kind in CHARTS:
        if has_chart(run, kind):
            image = f"{README_IMAGES}/speed-{k}-{kind}"
            label = CHARTS[kind][0][0].lower() + CHARTS[kind][0][1:]
            pictures.append((f'<picture><source media="(prefers-color-scheme: dark)" srcset="{image}-dark.svg">',
                             f'<img alt="{html.escape(f"{m.alt or m.name}: {label}")}" src="{image}-light.svg">'))
    apart = any(len(img) + len("</picture>") > 120 for _, img in pictures)
    out = ["<details>", f"<summary>{summary}</summary>", ""]
    for source, img in pictures:
        out += [source, img, "</picture>"] if apart else [source, img + "</picture>"]
    values = tables(run)
    out += ([""] + values if values else []) + ["</details>"]
    return "\n".join(out)


def cell(run: dict | None, ctx: int, streams: int, key: str) -> float | None:
    """Mean of one decode cell, or None when the release has no such cell or the cell has no value."""
    for c in (run or {}).get("decode", []):
        if c["context"] == ctx and c["streams"] == streams:
            return mean(c.get(key))
    return None


def prefill_at(run: dict | None, ctx: int) -> float | None:
    """Mean prefill speed of one prompt length, or None when the release did not measure it."""
    for c in (run or {}).get("prefill", []):
        if c["context"] == ctx:
            return mean(c["tokens_per_s"])
    return None


def change(now: float | None, before: float | None) -> str:
    """A signed percentage with an arrow, or an empty cell."""
    if now is None or before is None:
        return ""
    d = (now / before - 1) * 100
    cls, arrow = ("up", "▲") if d >= 0.5 else (("down", "▼") if d <= -0.5 else ("flat", "●"))
    return f'<span class="{cls}">{arrow} {abs(d):.0f}%</span>'


def tag(run: dict) -> str:
    """What tells runs of one release apart: the note, else the model's name (results files without a key: none)."""
    return run.get("note") or (model(run).name if "key" in run else "")


def slug(run: dict) -> str:
    """The page anchor of a run: the release and the note, else the release and the key."""
    name = run["release"] + ("-" + (run.get("note") or run.get("key", "")) if tag(run) else "")
    return "run-" + "".join(ch if ch.isalnum() else "-" for ch in name.lower())


def best_label(value: float | None, best: tuple | None, name: str) -> str:
    """'Best so far' when this release holds the best value, else the best value and its release."""
    if value is None or best is None:
        return ""
    if best[1] == name or value >= best[0] * 0.995:
        return '<span class="best">★ best so far</span>'
    return f'<span class="was">{best[0]:,.0f}</span> <small>{html.escape(best[1])}</small>'


def run_block(run: dict, prev: dict | None, history: list[dict], latest: bool) -> str:
    """The section of the page for one release: finding, figures, charts and tables. history: the earlier releases
    of the same method (prev is the newest of them)."""
    pool = history + [run]
    b_total, b_stream, b_prefill = (best_points(pool, k) for k in ("total", "stream", "prefill"))
    dec = run.get("decode", [])
    ctxs = sorted({c["context"] for c in dec})
    totals = [(mean(c.get("total")), c) for c in dec if measured(c.get("total"))]
    best, best_cell = max(totals, key=lambda t: t[0]) if totals else (0, None)
    lo_ctx, hi_ctx = (ctxs[0], ctxs[-1]) if ctxs else (0, 0)
    one_short, one_long = cell(run, lo_ctx, 1, "per_stream"), cell(run, hi_ctx, 1, "per_stream")
    pf_ctx = max((c["context"] for c in run.get("prefill", [])), default=0)
    s = run.get("setup", {})
    vs = f"vs {html.escape(prev['name'])}" if prev else ""

    def tile(label, value, before, unit, top):
        if value is None:
            return ""
        delta = change(value, before)
        record = ""
        if top is not None and history:
            record = ('<div class="tb"><span class="best">★ best so far</span></div>'
                      if top[1] == run["name"] or value >= top[0] * 0.995 else
                      f'<div class="tb">best so far {top[0]:,.0f} ({html.escape(top[1])})</div>')
        return (f'<div class="tile"><div class="tl">{label}</div><div class="tv">{value:,.0f}<small> {unit}'
                f'</small></div><div class="td">{delta} {vs if delta else ""}</div>{record}</div>')

    tiles = [
        tile(f"One stream at {lo_ctx:,} tokens", one_short, cell(prev, lo_ctx, 1, "per_stream"), "tok/s",
             b_stream.get((1, lo_ctx))),
        tile(f"One stream at {hi_ctx:,} tokens", one_long, cell(prev, hi_ctx, 1, "per_stream"), "tok/s",
             b_stream.get((1, hi_ctx))),
        tile(f"Most in total: {stream_name(best_cell['streams'])} at {best_cell['context']:,}" if best_cell else "",
             best if best_cell else None,
             cell(prev, best_cell["context"], best_cell["streams"], "total") if best_cell else None, "tok/s",
             b_total.get((best_cell["streams"], best_cell["context"])) if best_cell else None),
        tile(f"Prefill of one {pf_ctx:,}-token prompt", prefill_at(run, pf_ctx), prefill_at(prev, pf_ctx),
             "tok/s", next(iter(v for (_, c), v in b_prefill.items() if c == pf_ctx), None)),
    ]
    rows = []
    for c in dec:
        t, p = mean(c.get("total")), mean(c.get("per_stream"))
        key = (c["streams"], c["context"])
        rows.append(f'<tr><td>{c["context"]:,}</td><td>{c["streams"]}</td><td>{figure(p)}</td>'
                    + (f'<td>{best_label(p, b_stream.get(key), run["name"])}</td>' if history else "")
                    + f'<td>{figure(t)}</td>'
                    + (f'<td>{change(t, cell(prev, c["context"], c["streams"], "total"))}</td>' if prev else "")
                    + (f'<td>{best_label(t, b_total.get(key), run["name"])}</td>' if history else "")
                    + f'<td>{statistics.median(c.get("ttft_cached") or [0]):.2f} s</td></tr>')
    prow = []
    for c in (c for c in run.get("prefill", []) if c["tokens_per_s"]):
        v = statistics.mean(c["tokens_per_s"])
        top = next(iter(x for (_, cc), x in b_prefill.items() if cc == c["context"]), None)
        prow.append(f'<tr><td>{c["context"]:,}</td><td>{v:,.0f}</td>'
                    + (f'<td>{change(v, prefill_at(prev, c["context"]))}</td>' if prev else "")
                    + (f'<td>{best_label(v, top, run["name"])}</td>' if history else "")
                    + f'<td>{c["context"] / v:.1f} s</td></tr>')

    bests = {"total": b_total, "stream": b_stream, "prefill": b_prefill}

    def fig(kind, wide):
        b = bests[kind] if history else None
        return (f'<div class="fig"><div class="w">{chart(kind, run, prev, "css", wide, 380, False, b)}</div>'
                f'<div class="n">{chart(kind, run, prev, "css", 380, 330, False, b)}</div></div>')

    title = (f"{html.escape(run['name'])} makes {one_short:,.0f} tokens/s for one stream and up to {best:,.0f} "
             f"in total" if one_short else html.escape(run["name"]))
    note = f" ({html.escape(tag(run))})" if tag(run) else ""
    chg = "<th>Change</th>" if prev else ""
    pchg = "<th>Change</th>" if prev else ""
    bst = "<th>Best so far</th>" if history else ""
    bps = "<th>Best per stream</th>" if history else ""
    btt = "<th>Best total</th>" if history else ""
    how = {4: "measured with bench/sweep.py (four runs: four tasks, fixed sampling seeds, 1,024 tokens, the model's "
              "own sampling settings; exact token counts)",
           3: "measured with bench/sweep.py (four runs: four tasks, fixed sampling seeds, 1,024 tokens, the model's "
              "own sampling settings; tokens inside the window of the total estimated from each stream's share of "
              "the text)",
           2: "measured with bench/sweep.py before 1.9.3 (two unseeded runs of 512 tokens at temperature 0.6)"}.get(
        method(run), "measured with an earlier sweep (method 1: total is the sum of the per-stream rates)")
    built = f" (the numbers of {html.escape(measured_build(run))})" if measured_build(run) else ""
    if history:
        compare = (f"Lighter lines in the charts are {html.escape(prev['name'])}. Changes and best values compare "
                   f"only with releases measured the same way ({len(history)} earlier).")
    else:
        compare = "No earlier release was measured the same way, so there is nothing to compare with yet."
    return f"""<div class="run" data-id="{slug(run)}"{'' if latest else ' hidden'}>
<section class="band head"><h1>{title}</h1>
<p class="setup">Release {html.escape(run['release'])}{note}{built}, {how}, on {html.escape(run['date'][:10])} on
{html.escape(s.get('gpus', ''))}{f" at a power limit of {html.escape(s['power_limit'])}" if s.get('power_limit') else ''}
with tensor parallel {s.get('tensor_parallel', '')}:
{html.escape(s.get('model', ''))}, drafter {html.escape(s.get('drafter', 'none'))}, {html.escape(s.get('kv_cache', ''))}
KV cache, thinking {'on' if s.get('thinking') else 'off'}, {s.get('output_tokens', '')} output tokens per request.
{compare}{''.join(' ' + html.escape(o['why']) for o in omissions(run))}</p>
<div class="tiles">{''.join(tiles)}</div></section>
<section class="band charts"><h2>Total decode speed</h2><p class="sub">Output tokens per second of all streams together.
The bar at a point is the range of the runs.</p>{fig('total', 880)}
<div class="two"><div><h2>Per stream</h2><p class="sub">Output tokens per second that each request receives.</p>
{fig('stream', 560)}</div><div><h2>Prefill</h2><p class="sub">Prompt tokens per second, one prompt that is not in the
cache.</p>{fig('prefill', 560)}</div></div></section>
<section class="band tables"><div class="two wide{' stack' if history else ''}"><div><h2>Decode</h2><div class="scroll"><table><thead><tr>
<th>Context</th><th>Streams</th><th>Per stream</th>{bps}<th>Total</th>{chg}{btt}<th>First token (cached)</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></div><div class="pf"><h2>Prefill</h2><div class="scroll"><table><thead><tr>
<th>Context</th><th>Tokens/s</th>{pchg}{bst}<th>Time</th></tr></thead><tbody>{''.join(prow)}</tbody></table></div></div>
</div></section></div>"""


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>seventy speed sheet</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@600&display=swap" rel="stylesheet">
<style>
/* VOICE work: an engine test-bench report, exact and quiet
   IDEA a dyno sheet: each release is a run drawn over the run before it
   PICTURE the total-speed curves across the whole 256K context window, unmeasured lengths shaded
   COLOUR white ground, black ink, cobalt strip, three validated series colours; night #0a0d18
   TYPE Space Grotesk 600 for titles, Inter for text and figures
   LAYOUT cobalt strip with the run picker, finding and four figures, main chart full width, two charts, tables */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0a0d18);--ink:light-dark(#0b0b0b,#f0efec);--ink2:light-dark(#52514e,#c3c2b7);--strip:light-dark(#1240e0,#1b3fc4);--pale:light-dark(#eef2ff,#11162a);--rule:light-dark(#e1e0d9,#2a2f3d);--up:light-dark(#006300,#0ca30c);--down:light-dark(#b42323,#e66767);
--c-surface:var(--bg);--c-ink:var(--ink);--c-ink2:var(--ink2);--c-muted:light-dark(#6f6e69,#9a998f);--c-grid:light-dark(#e6e6e3,#1d2130);--c-axis:light-dark(#c3c2b7,#3a3f4e);--c-zone:light-dark(#f2f4fa,#121729);--c-edge:transparent;
--c-s1:light-dark(#2a78d6,#3987e5);--c-s2:light-dark(#eb6834,#d95926);--c-s3:light-dark(#1baf7a,#199e70);--c-s4:light-dark(#eda100,#c98500);--c-s5:light-dark(#e87ba4,#d55181);--c-s6:light-dark(#008300,#0ca30c);--c-s7:light-dark(#6250d6,#9085e9);--c-s8:light-dark(#e34948,#e66767)}
:root[data-theme=light]{color-scheme:light}
:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
h1,h2{font-family:"Space Grotesk",Inter,system-ui,sans-serif;font-weight:600;letter-spacing:-.02em;margin:0}
h1{font-size:clamp(28px,4vw,42px);line-height:1.08;text-wrap:balance;max-width:24em}
h2{font-size:20px;line-height:1.2}
.band{padding:clamp(20px,3vw,40px) max(5vw,16px)}
.strip{background:var(--strip);color:#fff;padding:14px max(5vw,16px);display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center;justify-content:space-between}
.strip b{font-family:"Space Grotesk",Inter,sans-serif;font-size:20px;letter-spacing:-.01em}
.strip{position:relative;z-index:2}
@media(min-width:900px){.strip{position:sticky;top:0}}
.pick{display:flex;flex-wrap:wrap;gap:6px}
.pick button{font:600 14px Inter,sans-serif;color:#fff;background:transparent;border:1px solid rgba(255,255,255,.55);border-radius:8px;min-height:44px;padding:0 14px;cursor:pointer}
.pick button[aria-pressed=true]{background:#fff;color:#1240e0;border-color:#fff}
.pick button:focus-visible{outline:3px solid #fff;outline-offset:2px}
.head{padding-bottom:8px}
.setup{color:var(--ink2);max-width:62em;margin:12px 0 20px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,13em),1fr));gap:1px;background:var(--rule);border:1px solid var(--rule);border-radius:10px;overflow:hidden}
.tile{background:var(--bg);padding:14px 16px}
.tl{color:var(--ink2);font-size:14px}
.tv{font-size:clamp(28px,3.4vw,36px);font-weight:600;line-height:1.2;white-space:nowrap}
.tv small{font-size:14px;font-weight:400;color:var(--ink2)}
.td{font-size:14px;color:var(--ink2);min-height:1.5em}
.tb{font-size:13px;color:var(--ink2);margin-top:2px}
.best{color:var(--up);font-weight:600;white-space:nowrap}.was{font-variant-numeric:tabular-nums}
td small{color:var(--ink2);font-size:12px;white-space:nowrap}
.pick .m1{display:block;font-weight:400;font-size:11px;line-height:1.1;opacity:.85}
.up{color:var(--up);font-weight:600;white-space:nowrap}.down{color:var(--down);font-weight:600;white-space:nowrap}.flat{color:var(--ink2);white-space:nowrap}
.sub{color:var(--ink2);margin:4px 0 10px;font-size:15px}
.charts h2{margin-top:8px}
.fig{max-width:880px}
.fig svg{display:block;width:100%;height:auto}
.two .fig{max-width:560px}
.fig .n{display:none}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:24px 40px;margin-top:28px}
.tables{background:var(--pale)}
.tables .two{margin-top:0}
@media(min-width:900px){.two.wide{grid-template-columns:minmax(0,3fr) minmax(0,2fr)}.two.wide.stack{grid-template-columns:minmax(0,1fr)}.stack .pf{max-width:720px}}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:var(--bg);border-radius:8px}
th,td{padding:8px 12px;text-align:right;border-bottom:1px solid var(--rule);white-space:nowrap}
th{font-weight:600;font-size:14px;color:var(--ink2)}
th:first-child,td:first-child{text-align:left}
.scroll{overflow-x:auto;margin-top:10px}
.how{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,22em),1fr));gap:8px 40px}
.how p,.how li{color:var(--ink2);max-width:40em}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--pale);padding:12px 14px;border-radius:8px;font-size:14px}
code{overflow-wrap:anywhere}
#tip{position:fixed;z-index:9;pointer-events:none;background:var(--ink);color:var(--bg);font-size:14px;line-height:1.45;padding:8px 10px;border-radius:8px;max-width:280px}
[data-tip]{cursor:default;outline:none}
[data-tip]:focus-visible{stroke:var(--ink);stroke-width:2}
@media(max-width:600px){.fig .w{display:none}.fig .n{display:block}.fig,.two .fig{max-width:100%}table{font-size:13px}th,td{padding:6px 6px}}
</style></head><body>
<header class="strip"><b>seventy speed sheet</b><nav class="pick" aria-label="Release">__PICK__</nav></header>
<main>__RUNS__
<section class="band how"><div><h2>How the speed is measured</h2>
<p>Each decode test sends requests whose prompt is already in the prefix cache, so the test measures only the
generation of tokens. Per stream is the output rate of one request from its first to its last token. Total is the output
rate of all requests together while all of them run (results made before bench/sweep.py add up the per-stream rates
instead, which gives more when the streams start far apart). When a cell runs more than one time, the bar at a point shows the range of the
runs. First token (cached) is the median of the runs.</p>
<p>A release is compared only with earlier releases that were measured the same way. Change is against the release
before it; best so far is the highest value of all those releases, so a gain after a larger loss still shows the
gap to the best.</p>
<p>The prefill test sends one prompt that is not in the cache and measures the time to its first token.</p></div>
<div><h2>Add a release</h2><p>Measure a running server into a results file in <code>bench/results/</code>, then make
the charts and this page again:</p><pre><code>python bench/sweep.py --release 1.1.0 --out bench/results/1.1.0.json
python bench/report.py --images docs/images --html speed-sheet.html</code></pre>
<p>Each release is drawn over the release before it. The format is in the docstring of <code>bench/report.py</code>.</p></div></section>
</main><div id="tip" hidden></div>
<script>
{
const runs=[...document.querySelectorAll('.run')];
const btns=[...document.querySelectorAll('.pick button')];
const show=id=>{const r=runs.find(x=>x.dataset.id===id)||runs[0];runs.forEach(x=>x.hidden=x!==r);btns.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.run===r.dataset.id)))};
btns.forEach(b=>b.addEventListener('click',()=>{location.hash=b.dataset.run;show(b.dataset.run)}));
window.addEventListener('hashchange',()=>show(location.hash.slice(1)));
show(location.hash.slice(1)||runs[0].dataset.id);
const tip=document.getElementById('tip');
const fill=t=>{tip.replaceChildren(...t.dataset.tip.split('|').map((l,i)=>{const e=document.createElement(i?'div':'b');e.textContent=l;return e}));tip.hidden=false};
const place=(x,y)=>{tip.style.left=Math.max(8,Math.min(x+14,innerWidth-tip.offsetWidth-8))+'px';tip.style.top=Math.min(y+14,innerHeight-tip.offsetHeight-8)+'px'};
document.addEventListener('pointerover',e=>{const t=e.target.closest('[data-tip]');if(t){fill(t);place(e.clientX,e.clientY)}else tip.hidden=true});
document.addEventListener('pointermove',e=>{if(!tip.hidden)place(e.clientX,e.clientY)});
document.addEventListener('focusin',e=>{const t=e.target.closest('[data-tip]');if(t){fill(t);const r=t.getBoundingClientRect();place(r.right,r.top)}else tip.hidden=true});
}
</script></body></html>
"""


def repeat(a: dict, b: dict) -> list[str]:
    """Two sweeps of the same cells compared run by run (for example the same build measured twice): the ratio of
    each run's per-stream and total speed, and whether the run made the same text (results files of method 4 record a
    hash of each run's text and its step counters). A run with the same text measures only the timing; a run with
    other text also measures other drafts. Totals are compared run by run where both runs have one (run_value: a
    results file before method 4 has no place for a run without a total, so its totals are not compared)."""
    lines, spread = [], {"same text": [], "other text": [], "text not recorded": []}
    other = {(c["context"], c["streams"]): c for c in b.get("decode", [])}
    for c in a.get("decode", []):
        d = other.get((c["context"], c["streams"]))
        if not d:
            continue
        for i, (p, q) in enumerate(zip(c.get("per_stream", []), d.get("per_stream", []))):
            ta, tb = (c.get("texts") or [])[i:i + 1], (d.get("texts") or [])[i:i + 1]
            kind = "text not recorded" if not (ta and tb) else ("same text" if ta == tb else "other text")
            tot, s, t = "", run_value(c, "total", i), run_value(d, "total", i)
            if s is not None and t is not None:
                tot = f", total {s:,.1f} / {t:,.1f} = {s / t:.3f}"
            steps = ""
            if i < len(c.get("steps", [])) and i < len(d.get("steps", [])):
                steps = f", steps {c['steps'][i]} / {d['steps'][i]}"
            spread[kind].append(abs(p / q - 1))
            lines.append(f"{c['context']:>7,} x {c['streams']} run {i + 1}: per stream {p:,.1f} / {q:,.1f} = "
                         f"{p / q:.3f}{tot}, {kind}{steps}")
    for kind, values in spread.items():
        if values:
            lines.append(f"{kind}: {len(values)} runs, per-stream speed differs by at most {max(values) * 100:.1f} %")
    return lines


def write_html(runs: list[dict], path: Path) -> None:
    """One page with every release, newest first in the picker; each release is drawn over the one before it."""
    blocks, pick = [], []
    names = [r["name"] for r in runs]
    for i in range(len(runs) - 1, -1, -1):
        run, history = runs[i], earlier(runs, i)
        blocks.append(run_block(run, history[-1] if history else None, history, i == len(runs) - 1))
        label = "" if method(run) == METHOD else '<small class="m1">old method</small>'
        if names.count(run["name"]) > 1 and tag(run):
            label += f'<small class="m1">{html.escape(tag(run))}</small>'
        pick.append(f'<button type="button" data-run="{slug(run)}" aria-pressed="false">'
                    f'{html.escape(run["name"])}{label}</button>')
    path.write_text(PAGE.replace("__PICK__", "".join(pick)).replace("__RUNS__", "\n".join(blocks)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--images", type=Path, help="folder for the README charts")
    ap.add_argument("--html", type=Path, help="file for the speed sheet")
    ap.add_argument("--markdown", action="store_true",
                    help="print the README speed block of the newest release of each model")
    ap.add_argument("--repeat", nargs=2, type=Path, metavar=("A", "B"),
                    help="compare two results files of the same cells run by run (speed ratio, same text or not)")
    args = ap.parse_args()
    if args.repeat:
        print("\n".join(repeat(*(read(p) for p in args.repeat))))
        return
    runs = load(args.results)
    if not runs:
        raise SystemExit(f"no results files in {args.results}")
    if args.images:
        for p in write_images(runs, args.images):
            print(p, file=sys.stderr)
    if args.markdown:
        print("\n\n".join(readme_block(run) for run in newest(runs).values()))
    if args.html:
        write_html(runs, args.html)
        print(args.html, file=sys.stderr)


if __name__ == "__main__":
    main()
