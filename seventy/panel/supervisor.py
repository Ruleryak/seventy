"""Starts, watches and stops the engine process. No PyTorch.

States: cold (no engine), starting, ready (GET /health answers), stopping, crashed. The engine runs as
`python -m seventy engine ...` in its own process session, from its run folder (runs/<time>/ under the panel home,
which also holds its settings and log). Startup progress comes from the engine's "seventy-stage:" log lines.

Stop: SIGINT to the API process, which stops the engine process, which stops the tensor-parallel workers (they
ignore SIGINT, so all ranks tear down together); SIGKILL to the whole process session after 60 seconds.

A crash is an exit nobody asked for, or 8 failed health checks in a row once ready. The supervisor then writes a
report (settings, exit code, the end of the log, GPU readings) and, when automatic restart is on, starts again
with the last settings that reached ready: at most 3 times in 10 minutes.

The last settings that reached ready are in last_good.json, without the engine's API key: the key of those settings
is in the file api_key (mode 0600, as the panel's ui_token), so that a restart after a crash or at the panel's start
uses it. A last_good.json of 2.0.1 with the key in it moves the key to api_key when it is read.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from ..config import ENGINE_SAMPLING_KEYS, SAMPLING_KEYS
from . import hardware, store

STAGES = ("process", "workers", "weights", "drafter", "cache", "graphs", "server", "ready")


def engine_host(host: str) -> str:
    """The address that an engine of the setting host (Listen on) listens on: host, except a loopback address in a
    container (hardware.in_container), which becomes 0.0.0.0. Docker and Podman forward a published port (docker run
    -p 127.0.0.1:8000:8000) to the container's network address, never to its loopback address: there the publish
    flags decide who reaches the API."""
    return "0.0.0.0" if hardware.is_loopback(host) and hardware.in_container() else host


@dataclass
class Settings:
    model: str
    gpus: list[int]
    draft_model: str | None = None
    mtp_tokens: int | None = None
    mtp_experts: str = "model"
    gguf_int8: bool = False
    dense_q8: bool = False
    nano_fp8: bool = False
    mxfp8_rows: bool = False
    repeatable: bool = False
    exact_drafts: bool = False
    ngram_table: str = "auto"
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    gpu_memory_utilization: float = 1.0
    gpu_memory: float | None = None
    prefill_budget: int = 8192
    kv_cache_dtype: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    api_key: str | None = None
    served_model_name: str | None = None
    thinking: bool = True
    preserve_thinking: bool = True
    max_image_pixels: int | None = None
    max_images_per_request: int = 20
    max_videos_per_request: int = 1
    cuda_graphs: bool = True
    prefix_cache: bool = True
    vision: bool = True
    vision_precision: str = "fp16"
    expert_offload: float = 0.0
    expert_profile: str | None = None
    expert_compute: str = "gpu"
    expert_cache: str = "auto"
    expert_cache_copy: str = "both"
    expert_disk: float = 0.0
    expert_prefetch: int = 0
    yarn_factor: float | None = None
    activation_reserve: float | None = None
    cache_entries: int = 0
    host_cache_gib: float | None = None
    max_tokens_default: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = None
    penalty_window: int | None = None
    thinking_budget: int | None = None
    chat_template_kwargs: dict | None = None
    reasoning_effort: str | None = None
    loop_adapter: str | None = None
    loop_passes: int = 1
    lora_modules: list[str] = field(default_factory=list)
    lora_memory: float | None = None

    @staticmethod
    def from_dict(raw: dict, strict: bool = False, extra: tuple[str, ...] = ()) -> "Settings":
        """Settings from a dict. strict (a request of the panel's page or of a client): a key that is not a setting
        and not one of extra (the request's own keys) raises ValueError with its name, so a misspelled or newer
        setting never starts with the default. Without strict (saved settings of an older version) such keys are
        left out."""
        known = {f for f in Settings.__dataclass_fields__}
        unknown = sorted(k for k in raw if k not in known and k not in extra)
        if strict and unknown:
            raise ValueError(f"unknown settings: {', '.join(unknown)}")
        s = Settings(**{k: v for k, v in raw.items() if k in known})
        s.gpus = [int(g) for g in s.gpus]
        return s

    def public(self) -> dict:
        d = asdict(self)
        d["api_key"] = "set" if self.api_key else None
        return d

    def command(self) -> list[str]:
        cmd = [sys.executable, "-m", "seventy", "engine", "--model", self.model,
               "--gpus", ",".join(map(str, self.gpus)), "--host", engine_host(self.host), "--port", str(self.port),
               "--gpu-memory-utilization", str(self.gpu_memory_utilization),
               "--prefill-budget", str(self.prefill_budget),
               "--max-images-per-request", str(self.max_images_per_request),
               "--max-videos-per-request", str(self.max_videos_per_request)]
        if self.kv_cache_dtype is not None:
            cmd += ["--kv-cache-dtype", self.kv_cache_dtype]
        if self.max_num_seqs is not None:
            cmd += ["--max-num-seqs", str(self.max_num_seqs)]
        if self.gpu_memory:
            cmd += ["--gpu-memory", f"{self.gpu_memory:.4f}"]
        if self.max_model_len:
            cmd += ["--max-model-len", str(self.max_model_len)]
        if self.draft_model:
            cmd += ["--draft-model", self.draft_model]
        if self.draft_model == "mtp" and self.mtp_tokens:
            cmd += ["--mtp-tokens", str(self.mtp_tokens)]
        if self.draft_model == "mtp" and self.mtp_experts != "model":
            cmd += ["--mtp-experts", self.mtp_experts]
        if self.gguf_int8:
            cmd += ["--gguf-int8"]
        if self.dense_q8:
            cmd += ["--dense-q8"]
        if self.nano_fp8:
            cmd += ["--nano-fp8"]
        if self.mxfp8_rows:
            cmd += ["--mxfp8-rows"]
        if self.repeatable:
            cmd += ["--repeatable"]
        if self.exact_drafts:
            cmd += ["--exact-drafts"]
        if self.ngram_table != "auto":
            cmd += ["--ngram-table", self.ngram_table]
        if self.served_model_name:
            cmd += ["--served-model-name", self.served_model_name]
        kwargs = dict(self.chat_template_kwargs or {})
        kwargs["preserve_thinking"] = self.preserve_thinking
        if not self.thinking:
            kwargs["enable_thinking"] = False
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if kwargs:
            cmd += ["--default-chat-template-kwargs", json.dumps(kwargs)]
        if self.yarn_factor and self.yarn_factor > 1:
            cmd += ["--yarn-factor", f"{self.yarn_factor:g}"]
        if self.loop_adapter and self.loop_passes > 1:
            cmd += ["--loop-adapter", self.loop_adapter, "--loop-passes", str(self.loop_passes)]
        if self.lora_modules:
            from ..hub import adapter_name

            cmd += ["--lora-modules", *(f"{adapter_name(p, p)}={p}" for p in self.lora_modules)]
        if self.lora_memory is not None:
            cmd += ["--lora-memory", repr(float(self.lora_memory))]
        if self.activation_reserve is not None:
            cmd += ["--activation-reserve", f"{self.activation_reserve:g}"]
        if self.cache_entries:
            cmd += ["--cache-entries", str(self.cache_entries)]
        if self.prefix_cache and self.host_cache_gib is not None:
            cmd += ["--host-cache-gib", f"{self.host_cache_gib:g}"]
        if self.max_tokens_default:
            cmd += ["--max-tokens-default", str(self.max_tokens_default)]
        for key in SAMPLING_KEYS:
            if getattr(self, key) is not None:
                cmd += ["--" + key.replace("_", "-"), f"{getattr(self, key):g}"]
        for key in ENGINE_SAMPLING_KEYS:
            if getattr(self, key):
                cmd += ["--" + key.replace("_", "-"), str(int(getattr(self, key)))]
        if self.max_image_pixels:
            cmd += ["--max-image-pixels", str(self.max_image_pixels)]
        if not self.cuda_graphs:
            cmd.append("--no-cuda-graphs")
        if not self.prefix_cache:
            cmd.append("--no-prefix-cache")
        if not self.vision:
            cmd.append("--no-vision")
        elif self.vision_precision != "fp16":
            cmd += ["--vision-precision", self.vision_precision]
        if self.expert_offload > 0:
            cmd += ["--expert-offload", f"{self.expert_offload:g}"]
        if self.expert_profile:
            cmd += ["--expert-profile", self.expert_profile]
        if self.expert_offload > 0 and self.expert_compute == "cpu":
            cmd += ["--expert-compute", "cpu"]
            if self.expert_cache != "auto":
                cmd += ["--expert-cache", self.expert_cache]
            if self.expert_cache_copy != "both" and self.expert_cache != "off":
                cmd += ["--expert-cache-copy", self.expert_cache_copy]
        if self.expert_offload > 0 and self.expert_disk > 0:
            cmd += ["--expert-disk", f"{self.expert_disk:g}"]
        if self.expert_offload > 0 and self.expert_prefetch:
            cmd += ["--expert-prefetch", str(self.expert_prefetch)]
        return cmd

    def environment(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items()
               if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME", "CUDA_VISIBLE_DEVICES")}
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, self.gpus))
        env["PYTHONUNBUFFERED"] = "1"
        env.pop("SEVENTY_API_KEY", None)
        if self.api_key:
            env["SEVENTY_API_KEY"] = self.api_key
        return env

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{host}:{self.port}"


@dataclass
class Status:
    state: str = "cold"
    stage: str | None = None
    detail: str = ""
    run: str | None = None
    started: float | None = None
    ready_at: float | None = None
    pid: int | None = None
    exit_code: int | None = None
    settings: dict | None = None
    restarts: list[float] = field(default_factory=list)
    last_report: str | None = None


class Supervisor:
    def __init__(self, home: Path, gpu_snapshot=None, problems: store.Problems | None = None):
        self.home = Path(home)
        self.problems = problems
        (self.home / "runs").mkdir(parents=True, exist_ok=True)
        (self.home / "reports").mkdir(parents=True, exist_ok=True)
        self.status = Status()
        self.settings: Settings | None = None
        self.proc: subprocess.Popen | None = None
        self.lock = threading.RLock()
        self.auto_restart = True
        self.gpu_snapshot = gpu_snapshot
        self._stop_requested = False
        self._watcher: threading.Thread | None = None

    @property
    def last_good_file(self) -> Path:
        return self.home / "last_good.json"

    @property
    def key_file(self) -> Path:
        """The API key of the last good settings (mode 0600), or no file when they have none."""
        return self.home / "api_key"

    def last_good(self) -> Settings | None:
        """The last settings that reached ready, with their API key from key_file (a key that a 2.0.1 last_good.json
        holds moves to key_file first). A last_good.json that cannot be read or holds no settings is kept aside and
        reported (store.read_json, store.keep_aside)."""
        raw = store.read_json(self.last_good_file, None, self.problems)
        if raw is None:
            return None
        try:
            s = Settings.from_dict(raw)
        except (ValueError, TypeError, AttributeError) as e:
            store.keep_aside(self.last_good_file, e, self.problems)
            return None
        if raw.get("api_key"):
            self._save_good(s)
        try:
            s.api_key = self.key_file.read_text().strip() or None
        except FileNotFoundError:
            s.api_key = None
        except OSError as e:
            if self.problems is not None:
                self.problems.add("file:api_key", f"{self.key_file} cannot be read ({e}); the panel does not use the "
                                  "last good settings without their API key")
            return None
        return s

    def _save_good(self, settings: Settings) -> None:
        """Write settings as the last good settings: last_good.json without the API key, the key in key_file."""
        if settings.api_key:
            store.write_text(self.key_file, settings.api_key, mode=0o600)
        else:
            self.key_file.unlink(missing_ok=True)
        store.write_json(self.last_good_file, {**asdict(settings), "api_key": None}, indent=None)

    def move_model(self, old: str, new: str) -> None:
        """Make the last good settings and the settings of the last start (which Restart uses) use the folder new
        where they use the model or drafter folder old (an update that moved the model to a new snapshot folder; the
        in-use guard keeps an update from a model that an engine uses)."""
        same = lambda x: bool(x) and x != "mtp" and os.path.realpath(x) == os.path.realpath(old)
        with self.lock:
            last = self.settings
            if last is not None and (same(last.model) or same(last.draft_model)):
                self.settings = replace(last, model=new if same(last.model) else last.model,
                                        draft_model=new if same(last.draft_model) else last.draft_model)
        good = self.last_good()
        if good is None:
            return
        if same(good.model) or same(good.draft_model):
            good.model = new if same(good.model) else good.model
            good.draft_model = new if same(good.draft_model) else good.draft_model
            self._save_good(good)

    def log_path(self) -> Path | None:
        return self.home / "runs" / self.status.run / "engine.log" if self.status.run else None

    def start(self, settings: Settings) -> None:
        with self.lock:
            if self.status.state in ("starting", "ready", "stopping"):
                raise RuntimeError(f"the engine is {self.status.state}; stop it first")
            self._launch(settings)

    def _launch(self, settings: Settings) -> None:
        run = time.strftime("%Y%m%d-%H%M%S")
        folder = self.home / "runs" / run
        n = 1
        while folder.exists():
            folder = self.home / "runs" / f"{run}-{n}"
            n += 1
        folder.mkdir(parents=True)
        (folder / "settings.json").write_text(json.dumps(settings.public(), indent=2))
        log = open(folder / "engine.log", "ab", buffering=0)
        self.proc = subprocess.Popen(settings.command(), cwd=folder, env=settings.environment(), stdout=log,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        log.close()
        self.settings = settings
        self._stop_requested = False
        restarts = self.status.restarts
        self.status = Status(state="starting", stage="process", detail="starting the engine process",
                             run=folder.name, started=time.time(), pid=self.proc.pid, settings=settings.public(),
                             restarts=restarts, last_report=self.status.last_report)
        self._watcher = threading.Thread(target=self._watch, args=(self.proc, folder), daemon=True)
        self._watcher.start()

    def stop(self, timeout: float = 60.0) -> None:
        with self.lock:
            proc = self.proc
            if proc is None or proc.poll() is not None:
                self.status.state = "cold"
                return
            self._stop_requested = True
            self.status.state, self.status.detail = "stopping", "stopping the engine"
        try:
            proc.send_signal(signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            pass
        self._kill_session(proc)
        proc.wait(10)
        with self.lock:
            self.status.state, self.status.exit_code, self.status.detail = "cold", proc.returncode, "stopped"
            self.proc = None

    @staticmethod
    def _kill_session(proc: subprocess.Popen) -> None:
        """SIGKILL every process left in the engine's session (workers keep GPU memory otherwise)."""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                os.killpg(proc.pid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.5)

    def _health(self, url: str) -> bool:
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def _watch(self, proc: subprocess.Popen, folder: Path) -> None:
        log = folder / "engine.log"
        offset = 0
        failures = 0
        settings = self.settings
        while True:
            code = proc.poll()
            offset = self._follow(log, offset)
            if code is not None:
                with self.lock:
                    if self.proc is not proc or self._stop_requested:
                        return
                    self.status.exit_code = code
                self._kill_session(proc)
                self._crash(folder, f"the engine exited with code {code}")
                return
            if self.status.state in ("starting", "ready"):
                if self._health(settings.url):
                    failures = 0
                    if self.status.state == "starting":
                        self._save_good(settings)
                        with self.lock:
                            self.status.state, self.status.stage = "ready", "ready"
                            self.status.ready_at, self.status.detail = time.time(), "serving"
                elif self.status.state == "ready":
                    failures += 1
                    if failures >= 8:
                        self._kill_session(proc)
                        proc.wait(30)
                        with self.lock:
                            self.status.exit_code = proc.returncode
                        self._crash(folder, "the engine stopped answering /health")
                        return
            time.sleep(2.0)

    def _follow(self, log: Path, offset: int) -> int:
        """Read the engine log from offset for the start stages; the new offset. A log that is not there yet gives
        nothing; one that cannot be read is a problem of the panel (the stages then stay where they are)."""
        try:
            with open(log, "rb") as f:
                f.seek(offset)
                data = f.read()
        except FileNotFoundError:
            return offset
        except OSError as e:
            if self.problems is not None:
                self.problems.add("engine-log", f"the panel cannot read the engine log {log} ({e}); the start "
                                  "stages are not shown")
            return offset
        if not data:
            return offset
        text = data.decode(errors="replace")
        end = text.rfind("\n")
        if end < 0:
            return offset
        for line in text[: end + 1].splitlines():
            if "seventy-stage:" in line:
                stage, _, detail = line.split("seventy-stage:", 1)[1].strip().partition(" ")
                if stage in STAGES:
                    with self.lock:
                        if self.status.state == "starting":
                            self.status.stage, self.status.detail = stage, detail.strip()
        return offset + len(text[: end + 1].encode())

    def _crash(self, folder: Path, reason: str) -> None:
        tail = ""
        try:
            tail = "\n".join((folder / "engine.log").read_text(errors="replace").splitlines()[-200:])
        except OSError:
            pass
        report = {"time": time.time(), "run": folder.name, "reason": reason, "exit_code": self.status.exit_code,
                  "stage": self.status.stage, "settings": self.status.settings, "log_tail": tail}
        if self.gpu_snapshot is not None:
            try:
                report["gpus"] = self.gpu_snapshot()
            except Exception as e:
                report["gpus"] = f"unavailable: {e}"
        name = f"{folder.name}.json"
        (self.home / "reports" / name).write_text(json.dumps(report, indent=2))
        with self.lock:
            self.status.state, self.status.detail, self.status.last_report = "crashed", reason, name
            self.proc = None
            now = time.time()
            self.status.restarts = [t for t in self.status.restarts if now - t < 600]
            good = self.last_good()
            again = self.auto_restart and good is not None and len(self.status.restarts) < 3
            if again:
                self.status.restarts.append(now)
        if again:
            time.sleep(5.0)
            with self.lock:
                if self.status.state == "crashed":
                    self._launch(good)

    def start_failed(self, settings: Settings, error: BaseException) -> None:
        """Record a start that failed before the engine process ran (the automatic start of the last good settings
        when the panel starts): an error report with the traceback, and the status "crashed" with the reason, as a
        crash of the engine process (_crash)."""
        import traceback

        reason = f"the engine did not start: {type(error).__name__}: {error}"
        name = time.strftime("start-%Y%m%d-%H%M%S") + ".json"
        report = {"time": time.time(), "run": None, "reason": reason, "exit_code": None, "stage": None,
                  "settings": settings.public(),
                  "log_tail": "".join(traceback.format_exception(type(error), error, error.__traceback__))}
        (self.home / "reports" / name).write_text(json.dumps(report, indent=2))
        with self.lock:
            self.status.state, self.status.detail, self.status.last_report = "crashed", reason, name

    def reports(self) -> list[dict]:
        """The newest 50 error reports (name, time, reason, stage); a report file that cannot be read is listed with
        its error ("error") instead of left out."""
        out = []
        for f in sorted((self.home / "reports").glob("*.json"), reverse=True)[:50]:
            try:
                r = json.loads(f.read_text())
                out.append({"name": f.name, "time": r.get("time"), "reason": r.get("reason"), "stage": r.get("stage")})
            except (OSError, ValueError, AttributeError) as e:
                out.append({"name": f.name, "time": f.stat().st_mtime if f.exists() else None, "reason": None,
                            "stage": None, "error": f"the report cannot be read ({type(e).__name__}: {e})"})
        return out

    def report(self, name: str) -> dict | None:
        """The error report name; None when there is none; {"name", "error"} when its file cannot be read."""
        f = self.home / "reports" / Path(name).name
        try:
            return json.loads(f.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            return {"name": f.name, "error": f"the report cannot be read ({type(e).__name__}: {e})"}

    def log_tail(self, lines: int = 400) -> str:
        p = self.log_path()
        if p is None or not p.is_file():
            return ""
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 512 * 1024))
            text = f.read().decode(errors="replace")
        return "\n".join(text.splitlines()[-lines:])
