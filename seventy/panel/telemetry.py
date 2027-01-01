"""Live readings and history for the dashboard. No PyTorch.

Every 2 seconds: the GPUs (NVML), the host (CPU, RAM) and, when the engine is ready, its /metrics. Counters
become rates against the previous reading; time-to-first-token quantiles come from the histogram's change over the
interval. One hour of 2-second samples stays in memory; 10-second averages go to SQLite (history.sqlite in the panel
home) and stay 30 days, so the history survives restarts of the panel and of the engine.

The totals are the engine's counters of the last reading, and the energy of the engine's GPUs (NVML's energy
counter, from the first reading of the engine run): since the engine started or, after a reset, since the reset. A
reset also starts the history again: the dashboard gets no sample from before it. The history before the reset stays
in SQLite until the 30 days end. A reset of the totals applies to the engine run it was made in; the next engine run
counts from zero again.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

from . import hardware
from .store import Problems

INTERVAL = 2.0
FAILS_REPORTED = 3
"""Failures in a row of one part of a reading (Telemetry._part) after which the panel's problems list it: a single
failed /metrics read of a busy engine shows only as "not read" in its tile."""
KEEP_S = 3600
STORE_EVERY = 5
RETENTION_S = 30 * 86400
SAME_RUN_S = 10.0
RETRY_BURST = 10
RETRY_WINDOW_S = 600.0
"""An engine whose allocator retried RETRY_BURST allocations or more in the last RETRY_WINDOW_S seconds has a problem
entry (alloc_retries): each retry stops the GPU for a moment, so a burst costs time; a few retries over a long run do
not (the count stays in the readings)."""
TOTALS = (("generated", "generation_tokens_total"), ("computed", "prompt_tokens_total"),
          ("cached", "prefix_cache_hit_tokens_total"), ("host", "host_cache_hit_tokens_total"),
          ("requests", "requests_total"), ("finished", "requests_finished_total"),
          ("aborted", "requests_aborted_total"), ("verify_rows", "spec_verify_steps_total"),
          ("accepted", "spec_accepted_tokens_total"))


def parse_metrics(text: str) -> tuple[dict[str, float], dict[str, list[tuple[float, float]]]]:
    """Prometheus text to (plain values by name, histogram buckets by name: [(le, cumulative count)])."""
    values: dict[str, float] = {}
    buckets: dict[str, list[tuple[float, float]]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, value = line.rpartition(" ")
        try:
            v = float(value)
        except ValueError:
            continue
        if name.endswith("}") and "_bucket{" in name:
            base = name[: name.index("_bucket{")]
            le = name[name.index('le="') + 4 : name.rindex('"')]
            buckets.setdefault(base, []).append((float("inf") if le == "+Inf" else float(le), v))
        else:
            values[name.split("{")[0]] = v
    return values, buckets


def quantile(prev: list[tuple[float, float]] | None, cur: list[tuple[float, float]], q: float) -> float | None:
    """The q quantile of the observations between two cumulative histogram readings (linear within a bucket)."""
    before = dict(prev or [])
    delta = [(le, c - before.get(le, 0.0)) for le, c in cur]
    total = delta[-1][1] if delta else 0.0
    if total <= 0:
        return None
    target = q * total
    lower_le, lower_c = 0.0, 0.0
    for le, c in delta:
        if c >= target:
            if le == float("inf"):
                return lower_le
            span = c - lower_c
            return lower_le + (le - lower_le) * ((target - lower_c) / span if span > 0 else 1.0)
        lower_le, lower_c = le, c
    return lower_le


class Telemetry:
    def __init__(self, home: Path, engine_url, engine_pid=lambda: None, engine_gpus=lambda: None,
                 problems: Problems | None = None):
        """engine_url, engine_pid and engine_gpus give the URL of the ready engine, the process id of the engine (its
        process session) and its GPU ids, or None (engine_gpus: None for all GPUs). problems: where the readings and
        the history that fail are reported (a new Problems without)."""
        self.home = Path(home)
        self.problems = problems if problems is not None else Problems()
        self.engine_url = engine_url
        self.engine_pid = engine_pid
        self.engine_gpus = engine_gpus
        self.samples: deque[dict] = deque(maxlen=int(KEEP_S / INTERVAL))
        self.lock = threading.Lock()
        self.db_path = self.home / "history.sqlite"
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS samples (t REAL PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value REAL NOT NULL)")
            row = db.execute("SELECT value FROM meta WHERE key = 'history_from'").fetchone()
        self.history_from = row[0] if row else 0.0
        self._prev_metrics: tuple[float, dict, dict] | None = None
        self._retries: deque[tuple[float, float]] = deque()
        self._mark: dict | None = None
        self._energy: float | None = None
        self._run_energy: tuple[float, float | None, float] | None = None
        self._prev_cpu: tuple[int, int] | None = None
        self._pending: list[dict] = []
        self._history_failed: float | None = None
        self._fails: dict[str, int] = {}
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="telemetry")

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=10)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _cpu(self) -> float | None:
        try:
            parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
            vals = [int(x) for x in parts]
        except (OSError, ValueError, IndexError):
            return None
        idle, total = vals[3] + (vals[4] if len(vals) > 4 else 0), sum(vals)
        prev, self._prev_cpu = self._prev_cpu, (idle, total)
        if prev is None or total == prev[1]:
            return None
        return 100.0 * (1.0 - (idle - prev[0]) / (total - prev[1]))

    def _engine(self, now: float) -> dict | None:
        url = self.engine_url()
        if not url:
            self._prev_metrics = None
            self._retries.clear()
            return None
        with urllib.request.urlopen(url + "/metrics", timeout=2) as r:
            values, buckets = parse_metrics(r.read().decode())
        prev, self._prev_metrics = self._prev_metrics, (now, values, buckets)
        g = lambda k: values.get(f"seventy:{k}", 0.0)
        out = {"running": g("num_requests_running"), "waiting": g("num_requests_waiting"),
               "kv_usage": g("kv_cache_usage"), "kv_tokens": g("kv_cache_tokens"), "step_ms": g("step_time_ms"),
               "requests": g("requests_total"), "preemptions": g("preemptions_total"),
               "alloc_retries": g("gpu_alloc_retries_total")}
        self._retries.append((now, out["alloc_retries"]))
        while self._retries and self._retries[0][0] < now - RETRY_WINDOW_S:
            self._retries.popleft()
        burst = out["alloc_retries"] - self._retries[0][1]
        if prev is None:
            burst = out["alloc_retries"] if g("uptime_seconds") <= RETRY_WINDOW_S else 0
        if burst >= RETRY_BURST:
            self.problems.add("alloc_retries", f"the engine's GPU memory allocator retried {int(burst)} allocations in "
                                               "the last 10 minutes: steps needed more memory than the activation "
                                               "reserve holds, and each retry stops the GPU for a moment")
        else:
            self.problems.clear("alloc_retries")
        if prev is not None and now > prev[0] and g("uptime_seconds") >= prev[1].get("seventy:uptime_seconds", 0):
            dt = now - prev[0]
            d = lambda k: max(0.0, g(k) - prev[1].get(f"seventy:{k}", 0.0))
            out["gen_tps"] = d("generation_tokens_total") / dt
            out["prompt_tps"] = d("prompt_tokens_total") / dt
            out["finished_ps"] = d("requests_finished_total") / dt
            drafted, accepted = d("spec_draft_tokens_total"), d("spec_accepted_tokens_total")
            out["accept_rate"] = accepted / drafted if drafted else None
            rows = d("spec_verify_steps_total")
            out["tokens_per_step"] = (accepted + rows) / rows if rows else None
            hit, computed = d("prefix_cache_hit_tokens_total"), d("prompt_tokens_total")
            out["cache_hit"] = hit / (hit + computed) if hit + computed else None
            name = "seventy:time_to_first_token_seconds"
            if name in buckets:
                out["ttft_p50"] = quantile(prev[2].get(name), buckets[name], 0.5)
                out["ttft_p95"] = quantile(prev[2].get(name), buckets[name], 0.95)
        return out

    def _part(self, key: str, what: str, read, sample: dict):
        """read() for the reading `what`; on a failure None and the error in sample["errors"][key] (the dashboard
        shows "not read"). From the FAILS_REPORTED-th failure in a row the panel's problems list it too, until a
        reading works again."""
        try:
            value = read()
        except Exception as e:
            text = f"{type(e).__name__}: {e}"
            sample.setdefault("errors", {})[key] = text
            self._fails[key] = self._fails.get(key, 0) + 1
            if self._fails[key] >= FAILS_REPORTED:
                self.problems.add(f"reading:{key}", f"the panel cannot read {what} ({text}); the dashboard shows it "
                                  "as not read")
            return None
        self._fails.pop(key, None)
        self.problems.clear(f"reading:{key}")
        return value

    def read(self) -> dict:
        """One reading of the machine and the engine. A part that cannot be read is None (not 0), with its error in
        "errors" (ram_used, gpus, engine, seventy_ram)."""
        now = time.time()
        sample: dict = {"t": now, "cpu": self._cpu()}
        sample["ram_used"] = self._part("ram_used", "the memory in use (/proc/meminfo)", hardware.ram_used, sample)
        gpus = self._part("gpus", "the GPU readings (NVML)", hardware.sample, sample)
        sample["gpus"] = [vars(g) for g in gpus] if gpus is not None else None
        sample["engine"] = self._part("engine", "the engine's /metrics", lambda: self._engine(now), sample)
        sample["seventy_ram"] = self._part("seventy_ram", "the memory in use by seventy",
                                           lambda: hardware.seventy_memory(self.engine_pid()), sample)
        self._track_energy(sample)
        return sample

    def _track_energy(self, sample: dict) -> None:
        """Keep the energy counter of the engine's GPUs: now, and at the first reading of the engine run."""
        cur = self._prev_metrics
        if "engine" in sample.get("errors", {}):
            return
        if sample.get("engine") is None or cur is None:
            self._energy = None
            return
        ids = self.engine_gpus()
        rows = [g for g in sample.get("gpus") or [] if ids is None or g.get("id") in ids]
        joules = sum(g["energy"] for g in rows) if rows and all(g.get("energy") is not None for g in rows) else None
        started = cur[0] - cur[1].get("seventy:uptime_seconds", 0.0)
        if self._run_energy is None or abs(self._run_energy[0] - started) >= SAME_RUN_S:
            self._run_energy = (started, joules, cur[0])
        self._energy = joules

    def _loop(self) -> None:
        last_prune = 0.0
        while not self._stop.is_set():
            started = time.time()
            self.step(started, last_prune)
            if started - last_prune > 3600:
                last_prune = started
            self._stop.wait(max(0.1, INTERVAL - (time.time() - started)))

    def step(self, now: float, last_prune: float = 0.0) -> None:
        """One turn of the loop: a reading, and every STORE_EVERY readings their mean in the history (old rows go
        once an hour). A failure is reported in the panel's problems ("reading" for the reading, "history" with the
        time since when the history is not stored) and cleared when the next turn works."""
        try:
            s = self.read()
        except Exception as e:
            self.problems.add("reading", f"the panel cannot read the machine ({type(e).__name__}: {e}); the dashboard "
                              "does not change")
            return
        self.problems.clear("reading")
        with self.lock:
            self.samples.append(s)
        self._pending.append(s)
        try:
            if len(self._pending) >= STORE_EVERY:
                self._store(self._pending)
                self._pending = []
            if now - last_prune > 3600:
                with self._db() as db:
                    db.execute("DELETE FROM samples WHERE t < ?", (now - RETENTION_S,))
        except Exception as e:
            if self._history_failed is None:
                self._history_failed = self._pending[0]["t"]
            self._pending = self._pending[-STORE_EVERY:]
            since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._history_failed))
            self.problems.add("history", f"the dashboard history is not stored since {since} ({type(e).__name__}: "
                              f"{e}); the last {KEEP_S // 60:.0f} minutes stay in memory")
            return
        if self._history_failed is not None:
            self._history_failed = None
            self.problems.clear("history")

    @staticmethod
    def _mean(samples: list[dict]) -> dict:
        def avg(values):
            vals = [v for v in values if isinstance(v, (int, float))]
            return sum(vals) / len(vals) if vals else None

        def most(values):
            vals = [v for v in values if isinstance(v, (int, float))]
            return max(vals) if vals else None

        out = {"t": samples[-1]["t"], "cpu": avg(s.get("cpu") for s in samples),
               "ram_used": avg(s.get("ram_used") for s in samples),
               "seventy_ram": avg(s.get("seventy_ram") for s in samples)}
        n_gpu = max((len(s.get("gpus") or []) for s in samples), default=0)
        out["gpus"] = []
        for i in range(n_gpu):
            rows = [s["gpus"][i] for s in samples if len(s.get("gpus") or []) > i]
            out["gpus"].append({k: avg(r.get(k) for r in rows) for k in rows[0]} if rows else {})
        engines = [s["engine"] for s in samples if s.get("engine")]
        if engines:
            keys = set().union(*engines)
            out["engine"] = {k: (most(e.get(k) for e in engines) if k in ("ttft_p95",) else
                                 avg(e.get(k) for e in engines)) for k in keys}
        else:
            out["engine"] = None
        return out

    def _store(self, samples: list[dict]) -> None:
        row = self._mean(samples)
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO samples (t, data) VALUES (?, ?)", (row["t"], json.dumps(row)))

    def _counts(self) -> tuple[float, float, dict] | None:
        """(time of the last reading, engine start, counters of TOTALS and "energy" since the engine run started), or
        None when no engine is ready. "energy" is in joules from the first reading of the run, or None where the GPUs
        have no energy counter."""
        cur, run, energy = self._prev_metrics, self._run_energy, self._energy
        if cur is None:
            return None
        t, values, _ = cur
        counts = {key: values.get(f"seventy:{name}", 0.0) for key, name in TOTALS}
        started = t - values.get("seventy:uptime_seconds", 0.0)
        same_run = run is not None and abs(run[0] - started) < SAME_RUN_S
        counts["energy"] = energy - run[1] if same_run and energy is not None and run[1] is not None else None
        return t, started, counts

    def totals(self) -> dict | None:
        """The counters of TOTALS and "energy" at the last reading ("t"), from "since": the last reset of this engine
        run, else the engine start. The energy counts from "energy_from": the reset, else the first reading of the
        run. None when no engine is ready."""
        cur, mark, run = self._counts(), self._mark, self._run_energy
        if cur is None:
            return None
        t, started, counts = cur
        if mark is not None and abs(mark["started"] - started) < SAME_RUN_S:
            base = mark["counts"]
            since = {k: None if counts[k] is None or base.get(k) is None else max(0.0, counts[k] - base[k])
                     for k in counts}
            return {"t": t, "since": mark["t"], "energy_from": mark["t"], "totals": since}
        energy_from = run[2] if run is not None and abs(run[0] - started) < SAME_RUN_S else None
        return {"t": t, "since": started, "energy_from": energy_from, "totals": counts}

    def reset(self) -> dict | None:
        """Start the totals and the history again from the last reading. Returns the totals (None when no engine is
        ready)."""
        cur = self._counts()
        if cur is not None:
            self._mark = {"t": cur[0], "started": cur[1], "counts": cur[2]}
        with self.lock:
            last = self.samples[-1]["t"] if self.samples else time.time()
        self.history_from = cur[0] if cur is not None else last
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('history_from', ?)", (self.history_from,))
        return self.totals()

    def history(self, seconds: float, points: int = 600) -> list[dict]:
        """Samples of the last `seconds`, thinned to about `points`: the means of time buckets of seconds / points
        each, counted from the epoch, so that a bucket that is complete keeps its value from one call to the next
        (buckets counted from the start of the range would all move a little at each call, and the charts with them).
        Nothing from before the last reset."""
        now = time.time()
        since = max(now - seconds, self.history_from)
        if since >= now - KEEP_S:
            with self.lock:
                rows = [s for s in self.samples if s["t"] >= since]
        else:
            with self._db() as db:
                rows = [json.loads(d) for (d,) in db.execute("SELECT data FROM samples WHERE t >= ? ORDER BY t",
                                                             (since,))]
        if len(rows) <= points:
            return rows
        width = seconds / points
        buckets: dict[int, list[dict]] = {}
        for r in rows:
            buckets.setdefault(int(r["t"] // width), []).append(r)
        return [self._mean(b) for _, b in sorted(buckets.items())]
