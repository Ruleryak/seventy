"""The control panel's HTTP interface and web UI. No PyTorch.

The panel home (default $XDG_STATE_HOME/seventy, else ~/.local/state/seventy) holds the settings, run folders,
error reports, measured profiles and the dashboard history. With require_token (seventy panel --require-token),
every /api/ request needs the UI token (header X-Seventy-Token or ?token=), which the panel prints in its URL at
start and keeps in ui_token in the home.

Requests from other web sites (access_problem, always on, with or without the token): the panel answers only
requests whose Host header is a name that no web site can point at it (host_allowed: an IP address, a name without
a dot, a name of a local-network domain such as myhost.local, the machine's host name or the listen address), so that
a web page cannot reach it through DNS rebinding. A POST, PUT, PATCH or DELETE request whose Origin header (or else
Referer header) names another origin than the Host it reached gets 403, so that a web page cannot stop, restart or
change the panel with a simple cross-site request. The panel's own page sends the same origin, at whatever address
it was opened, and clients without a browser send neither header.

On SIGINT or SIGTERM (Ctrl+C, systemctl stop) the panel answers the open requests for at most 10 seconds, then
stops the engine and waits for all its processes (seventy.panel.supervisor), then exits. Thus a service manager
that signals only the panel process (systemd KillMode=mixed) gets a clean stop of the engine.
"""

from __future__ import annotations

import asyncio
import dataclasses
import ipaddress
import json
import os
import secrets
import socket
import threading
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from .. import __version__, inuse
from ..hub import default_home
from . import fitcache, guided, hardware, models, planner, removal, store, updates
from .supervisor import Settings, Supervisor
from .telemetry import Telemetry

WEBUI = Path(__file__).parent / "webui"
BUSY = ("starting", "ready", "stopping")
CHECK_REUSE = 900.0
"""Seconds for which a Download uses the result of an earlier check of the same repository."""
SCAN_REUSE = 300.0
"""Seconds for which the plans, the Guided choices and the catalog use the last scan of the model folders (a
removal, a change of the added folders and GET /api/models make a new one)."""
PLAN_REUSE = 15.0
"""Seconds for which the same plan request (or Guided profile) gets the answer of the last one, while the stored
probes and profiles stay the same: the Start page asks again at each click."""
HUB_REQUESTS = 2
"""Hub checks and searches that run at the same time at most (the others wait)."""
REQUEST_KEYS = ("guided", "probe", "ladder", "check_id", "lora_room")
"""Keys of POST /api/plan, /api/start and /api/probe bodies that are not settings: the Guided state that the Start
page saves with the last settings, whether a plan may start a probe, the stream counts of the Ladder, the id of a
check's progress, the model's adapters on this machine that size Adapter memory without adapters of the start
(planner.lora_plan room)."""
HUB_URL = "https://huggingface.co"
"""The public Hugging Face Hub: the address of the download source "huggingface"."""
DOWNLOAD_SOURCES = ("huggingface", "custom")
"""The download sources of the Settings page: the public Hub, or a custom mirror at the address hf_endpoint."""
PREFS_KEYS = ("hf_endpoint", "download_source", "model_dirs", "instance_name", "autostart", "auto_restart",
              "last_settings", "gpu_size", "check_headers")
"""The panel settings that POST /api/prefs changes (Prefs.DEFAULTS)."""
WILDCARD_HOSTS = ("0.0.0.0", "::", "")
"""Listen addresses that take every address of the machine."""
LOCAL_DOMAINS = ("localhost", "local", "lan", "internal", "localdomain", "home", "home.arpa")
"""Domains of names that only a local network resolves (mDNS, home routers, special-use names): no web site can
point such a name at the panel, so host_allowed takes them (myhost.local, myhost.lan)."""
CHANGING_METHODS = ("POST", "PUT", "PATCH", "DELETE")
"""HTTP methods of requests that change something: the panel refuses them from other web sites."""


def _host_name(header: str) -> str:
    """The host of a Host header value (without the port; IPv6 without brackets), in lower case."""
    h = header.strip().lower()
    if h.startswith("["):
        return h[1:h.find("]")] if "]" in h else h[1:]
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def host_allowed(header: str, bound: str) -> bool:
    """Whether a request with Host header value header reaches the panel (listening on bound) by a name that no web
    site can point at it (DNS rebinding): an IP address, a name without a dot (myhost), a name in LOCAL_DOMAINS
    (localhost, myhost.local), the machine's host name or full name, or the listen address itself."""
    name = _host_name(header).rstrip(".")
    if not name:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    if "." not in name or any(name == d or name.endswith("." + d) for d in LOCAL_DOMAINS):
        return True
    own = socket.gethostname().lower()
    return name in {own, socket.getfqdn().lower(), bound.strip("[]").lower()}


def same_site(value: str, header: str) -> bool:
    """Whether the Origin or Referer header value value (a URL) names the scheme http or https and the host and port
    of the Host header value header: the panel's own page."""
    u = urlsplit(value.strip())
    return u.scheme in ("http", "https") and bool(u.netloc) and u.netloc.lower() == header.strip().lower()


def access_problem(method: str, headers, bound: str) -> str | None:
    """Why the panel refuses a request (method, headers: its headers) from another web site, or None: a Host that
    host_allowed refuses, or a request of CHANGING_METHODS whose Origin (else Referer) is another origin than the
    Host ("null" included)."""
    host = headers.get("host") or ""
    if not host_allowed(host, bound):
        name = _host_name(host) or "a request without a Host header"
        return (f"this panel answers requests to this machine's addresses and names only, not to {name}; open it "
                "at the machine's IP address or host name")
    if method.upper() in CHANGING_METHODS:
        origin = headers.get("origin")
        if origin is not None:
            if not same_site(origin, host):
                return "the panel refuses changes from another web site"
        elif headers.get("referer") and not same_site(headers.get("referer"), host):
            return "the panel refuses changes from another web site"
    return None


def normal_address(address: str) -> str:
    """A saved mirror address with its scheme: seventy 2.0.1 saved an address without http:// or https:// (for
    example 198.51.100.7:8080), which the Settings page then refused at every save; such an address gets http://."""
    a = str(address or "").strip()
    return a if not a or "://" in a else "http://" + a


class Prefs:
    DEFAULTS = {"hf_endpoint": "", "download_source": None, "model_dirs": [], "instance_name": "", "autostart": True,
                "auto_restart": True, "last_settings": None, "gpu_size": None, "check_headers": True}

    def __init__(self, home: Path, problems: store.Problems | None = None):
        self.path = home / "prefs.json"
        self.problems = problems
        self.damaged = False
        self.lock = threading.Lock()

    def load(self) -> dict:
        """The saved settings over DEFAULTS; a mirror address of 2.0.1 without a scheme gets one (normal_address).
        A prefs.json that cannot be read or holds no settings is kept aside and reported (store.read_json), and
        damaged becomes True: the panel then makes no automatic start, whose choice that file held."""
        try:
            data = json.loads(self.path.read_text())
            if not isinstance(data, dict):
                raise ValueError("the file holds no settings")
        except FileNotFoundError:
            data = {}
        except (OSError, ValueError) as e:
            store.keep_aside(self.path, e, self.problems)
            self.damaged = True
            data = {}
        out = {**self.DEFAULTS, **data}
        out["hf_endpoint"] = normal_address(out["hf_endpoint"])
        return out

    def update(self, **changes) -> dict:
        with self.lock:
            data = self.load()
            data.update({k: v for k, v in changes.items() if k in self.DEFAULTS})
            store.write_json(self.path, data)
            return data


def download_source(p: dict) -> tuple[str, str]:
    """(source, address) of the panel settings p: the download source (one of DOWNLOAD_SOURCES) and the address of
    the custom mirror (the saved hf_endpoint, else the HF_ENDPOINT variable, else ""). Settings of 1.10 and 2.0 have
    no download_source: a saved hf_endpoint or a set HF_ENDPOINT then gives "custom", as these versions used it."""
    address = p.get("hf_endpoint") or os.environ.get("HF_ENDPOINT") or ""
    source = p.get("download_source")
    if source not in DOWNLOAD_SOURCES:
        source = "custom" if address else "huggingface"
    return source, address


def download_endpoint(p: dict) -> str:
    """The address that Hub checks, searches and downloads use with the panel settings p: the custom mirror's
    address, or HUB_URL (also when HF_ENDPOINT is set and the settings choose Hugging Face)."""
    source, address = download_source(p)
    return address if source == "custom" and address else HUB_URL


def host_columns(details: dict, ram_available: int) -> None:
    """Adds the host-memory column of the Models page (planner.host_fit) to a check's details: "host" of the checked
    model from its rows, and of each GGUF variant (also the GGUF files of a mixed repository) from the variant's rows.
    Rows that the check did not plan give no host value."""
    if details.get("rows"):
        details["host"] = planner.host_fit(details["rows"], ram_available)
    for v in [*(details.get("variants") or ()), *((details.get("gguf") or {}).get("variants") or ())]:
        if v.get("rows"):
            v["host"] = planner.host_fit(v["rows"], ram_available)


def prefs_view(p: dict) -> dict:
    """The panel settings p as the Settings page shows them: download_source and hf_endpoint from download_source."""
    source, address = download_source(p)
    return {**p, "download_source": source, "hf_endpoint": address}


def checked_source(body: dict, p: dict) -> None:
    """Raises HTTPException 400 when body (a change of the settings p) chooses a download source that is not one of
    DOWNLOAD_SOURCES, or a custom mirror without an http or https address. With Hugging Face, the address (which
    the page keeps for the custom mirror) is not checked."""
    if "download_source" not in body and "hf_endpoint" not in body:
        return
    source = body.get("download_source", p.get("download_source"))
    if source is not None and source not in DOWNLOAD_SOURCES:
        raise HTTPException(400, f"the download source must be one of {', '.join(DOWNLOAD_SOURCES)}")
    address = str(body.get("hf_endpoint", p.get("hf_endpoint")) or "").strip()
    if source == "custom" and not address:
        raise HTTPException(400, "enter the address of the custom mirror")
    if source == "custom" and (not address.startswith(("http://", "https://")) or " " in address):
        raise HTTPException(400, "the address of the mirror starts with http:// or https://")


def move_saved_model(prefs: Prefs, sup: Supervisor, old: str, new: str) -> None:
    """The saved start settings (prefs) and the last good settings (sup) that use the model or drafter folder old
    use the folder new: an update moved the model to a new snapshot folder."""
    same = lambda x: bool(x) and x != "mtp" and os.path.realpath(x) == os.path.realpath(old)
    saved = prefs.load()["last_settings"]
    if isinstance(saved, dict) and (same(saved.get("model")) or same(saved.get("draft_model"))):
        prefs.update(last_settings={**saved, **{k: new for k in ("model", "draft_model") if same(saved.get(k))}})
    sup.move_model(old, new)


def create_app(host: str = "127.0.0.1", home: Path | None = None, require_token: bool = False,
               gpu_memory: float | None = None) -> FastAPI:
    """The panel. gpu_memory (seventy panel --gpu-memory; else the GPU size of the Settings page, the setting
    gpu_size): every GPU counts as a GPU of at most this many GiB (the size that NVML reports): the plans, the Models
    page and every engine start, which gets the size less the memory that CUDA does not show (planner.CUDA_HIDDEN) as
    its --gpu-memory. ValueError when that leaves no memory (planner.engine_gpu_memory)."""
    home = Path(home or default_home())
    fixed_cap = int(gpu_memory * 2**30) if gpu_memory is not None else None
    if fixed_cap is not None:
        planner.engine_gpu_memory(fixed_cap)
    home.mkdir(parents=True, exist_ok=True)
    home.chmod(0o700)
    token, need_token = "", require_token
    if need_token:
        token_file = home / "ui_token"
        if not token_file.is_file():
            token_file.write_text(secrets.token_urlsafe(24))
            token_file.chmod(0o600)
        token = token_file.read_text().strip()
    problems = store.Problems()
    prefs = Prefs(home, problems)
    sup = Supervisor(home, gpu_snapshot=lambda: [vars(g) for g in hardware.sample()], problems=problems)
    sup.auto_restart = bool(prefs.load()["auto_restart"])
    profiles = planner.Profiles(home, problems)

    def memory_cap() -> int | None:
        """The GPU memory size in bytes as NVML reports it: seventy panel --gpu-memory, else the saved GPU size of
        the Settings page (gpu_size, GiB), else None (each GPU's own size)."""
        if fixed_cap is not None:
            return fixed_cap
        size = prefs.load().get("gpu_size")
        return int(size * 2**30) if size else None

    probes = planner.Probes(home, problems)
    fits = fitcache.FitCache(home)
    downloads = models.Downloads(home / "models")
    engine_info: dict = {}
    engine_adapters: list[dict] = []
    """The adapters of the engine that runs (its GET /lora-adapters: id, name, path), read every 2 s while it is
    ready and after each load or unload from the panel."""

    def engine_url() -> str | None:
        return sup.settings.url if sup.status.state == "ready" and sup.settings else None

    def engine_call(path: str, body: dict | None = None, timeout: float | None = 5.0):
        """The JSON or text reply of the engine's API at path (POST with body), with the start's API key; timeout None
        waits for the answer (a load can capture the adapter graphs again, an unload waits for the requests that use
        the adapter). HTTPException 400 with the engine's reason when it refuses, 409 when no engine is ready."""
        url = engine_url()
        if url is None:
            raise HTTPException(409, "no engine is ready")
        req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        if sup.settings.api_key:
            req.add_header("Authorization", f"Bearer {sup.settings.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            try:
                reason = json.loads(e.read())["error"]["message"]
            except (ValueError, KeyError, TypeError):
                reason = f"HTTP {e.code}"
            raise HTTPException(400, reason)
        try:
            return json.loads(raw)
        except ValueError:
            return raw.decode(errors="replace")

    def read_adapters() -> None:
        """engine_adapters from the engine that runs (empty without one)."""
        try:
            got = engine_call("/lora-adapters") if engine_url() else []
        except (HTTPException, OSError, ValueError):
            return
        engine_adapters[:] = got if isinstance(got, list) else []

    def machine() -> hardware.Inventory:
        """hardware.inventory with the process session of the panel's engine, whose GPU memory a new start frees (the
        engine leads its own session: supervisor)."""
        if sup.status.state != "cold" and sup.status.pid:
            return hardware.inventory(engine_session=sup.status.pid, memory_cap=memory_cap())
        return hardware.inventory(memory_cap=memory_cap())

    tele = Telemetry(home, engine_url, engine_pid=lambda: sup.status.pid if sup.status.state != "cold" else None,
                     engine_gpus=lambda: list(sup.settings.gpus) if sup.settings else None, problems=problems)

    watch_stop = threading.Event()

    def watch_ready() -> None:
        seen = None
        while not watch_stop.wait(2.0):
            st = sup.status
            if st.state == "ready":
                read_adapters()
            else:
                engine_adapters.clear()
            if st.state == "ready" and st.run != seen and sup.settings:
                try:
                    req = urllib.request.Request(sup.settings.url + "/info")
                    if sup.settings.api_key:
                        req.add_header("Authorization", f"Bearer {sup.settings.api_key}")
                    with urllib.request.urlopen(req, timeout=5) as r:
                        info = json.load(r)
                    engine_info.clear()
                    engine_info.update(info)
                    inv = machine()
                    entry = planner.profile_entry(sup.settings, info, inv)
                    if entry is not None:
                        profiles.put(sup.settings, planner.gpu_memory(inv, sup.settings.gpus), entry)
                    seen = st.run
                    problems.clear("measure")
                except Exception as e:
                    problems.add("measure", f"the panel cannot read or store what the engine measured at its start "
                                 f"({type(e).__name__}: {e}); the plans of these settings stay estimates")
            elif st.state != "ready":
                seen = None if st.state in ("cold", "crashed") else seen

    def installed_rows(m: models.ModelInfo, inv: hardware.Inventory) -> list[dict]:
        """The GPU columns of an installed model with its default drafter (planner.count_plans), computed once and
        kept on disk (fitcache) until the model's files or its default drafter change."""
        draft = m.details.get("default_drafter")
        key = f"{fitcache.machine_key(inv)}|{draft}"
        got = fits.installed_get(m.path, key)
        if got is None:
            got = {"rows": planner.count_plans(m.path, draft, inv, profiles, probes)}
            fits.installed_put(m.path, key, got)
        return got["rows"]

    @asynccontextmanager
    async def lifespan(app):
        tele.start()
        watch_stop.clear()
        watcher = threading.Thread(target=watch_ready, daemon=True, name="ready-watch")
        watcher.start()
        p = prefs.load()
        good = sup.last_good()
        if prefs.damaged and good is not None:
            problems.add("autostart", "no automatic start: the panel settings file was damaged, so the choice of "
                         "automatic starts is not known; check the Settings page and start the engine")
        elif p["autostart"] and good is not None:
            try:
                sup.start(capped(good))
            except Exception as e:
                sup.start_failed(good, e)
                problems.add("autostart", f"the automatic start of the last good settings failed ({type(e).__name__}: "
                             f"{e}); start the engine from the Start page")
        yield
        watch_stop.set()
        tele.stop()
        await asyncio.to_thread(sup.stop)
        await asyncio.to_thread(watcher.join, 10.0)

    app = FastAPI(lifespan=lifespan, title="seventy panel", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def auth(request: Request, call_next):
        refused = access_problem(request.method, request.headers, host)
        if refused:
            return JSONResponse({"error": refused}, status_code=403)
        if need_token and request.url.path.startswith("/api/"):
            got = request.headers.get("x-seventy-token") or request.query_params.get("token")
            if not got or not secrets.compare_digest(got, token):
                return JSONResponse({"error": "UI token required"}, status_code=401)
        return await call_next(request)

    def capped(s: Settings) -> Settings:
        """s with the engine's --gpu-memory of the panel's GPU memory size (none without one): the size less the
        memory that CUDA does not show, so that the engine has the memory of the plan."""
        cap = memory_cap()
        s.gpu_memory = planner.engine_gpu_memory(cap) if cap is not None else None
        return s

    def settings_from(body: dict) -> Settings:
        """The Settings of a request body; 400 for a key that is neither a setting nor one of REQUEST_KEYS."""
        try:
            s = Settings.from_dict(body, strict=True, extra=REQUEST_KEYS)
        except (TypeError, ValueError) as e:
            raise HTTPException(400, f"bad settings: {e}")
        if not s.model or not s.gpus:
            raise HTTPException(400, "choose a model and at least one GPU")
        return capped(s)

    @app.get("/")
    async def index():
        return FileResponse(WEBUI / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/static/{name}")
    async def static(name: str):
        f = WEBUI / Path(name).name
        if not f.is_file():
            raise HTTPException(404)
        return FileResponse(f, headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    async def state():
        st = sup.status
        p = prefs.load()
        good = sup.last_good()
        return {"status": vars(st), "version": __version__, "instance_name": p["instance_name"],
                "auto_restart": sup.auto_restart, "autostart": p["autostart"],
                "last_good": good.public() if good else None, "last_settings": p["last_settings"],
                "engine": dict(engine_info) if st.state == "ready" else None, "token_required": need_token,
                "adapters": list(engine_adapters) if st.state == "ready" else [],
                "network": not hardware.is_loopback(host), "problems": problems.items(),
                "hf_endpoint_env": os.environ.get("HF_ENDPOINT") or None,
                "download_source": download_source(p)[0], "download_endpoint": download_endpoint(p)}

    @app.get("/api/inventory")
    async def inventory():
        return (await asyncio.to_thread(machine)).to_dict()

    last_scan: dict = {}

    def scan_models() -> list[models.ModelInfo]:
        """models.scan of the added folders and the panel's own model folder, with this machine's GPUs (the
        smallest GPU's memory and the GPU count, for the GPU counts that hold each model)."""
        gpus = machine().gpus
        dirs = prefs.load()["model_dirs"] + [str(home / "models")]
        found = models.scan(dirs, hardware.usable_memory(gpus), len(gpus))
        last_scan.update(time=time.monotonic(), dirs=dirs, found=found)
        return found

    def recent_scan() -> list[models.ModelInfo]:
        """The last scan when it is less than SCAN_REUSE seconds old and of the same folders, else a new scan."""
        dirs = prefs.load()["model_dirs"] + [str(home / "models")]
        if last_scan and last_scan["dirs"] == dirs and time.monotonic() - last_scan["time"] < SCAN_REUSE:
            return last_scan["found"]
        return scan_models()

    @app.get("/api/models")
    async def model_list():
        found = await asyncio.to_thread(scan_models)
        return [{**vars(m), "source": updates.source_repo(m.path)} for m in found]

    @app.get("/api/catalog")
    async def catalog(rows: bool = True):
        """The recommended builds (models.recommended) with their GPU columns from the shipped facts; rows false:
        without the columns (the Start page reads the entries only: the loop adapters and the first model)."""
        found = await asyncio.to_thread(recent_scan)
        if not rows:
            return {"tabs": list(models.CATALOG_TABS),
                    "entries": await asyncio.to_thread(models.recommended, found, downloads.gguf_dir)}
        inv = await asyncio.to_thread(machine)
        gpus = inv.gpus
        return {"tabs": list(models.CATALOG_TABS),
                "entries": await asyncio.to_thread(models.recommended, found, downloads.gguf_dir,
                                                   hardware.usable_memory(gpus), len(gpus),
                                                   inv.ram_available, fits.recommended(fitcache.machine_key(inv)))}

    @app.post("/api/catalog/refresh")
    async def refresh_catalog():
        """The Refresh of the Settings page (the user's click; nothing else runs it): for each recommended build,
        the revision of its repository on the download source; a build whose revision is not the one of its rows
        (the last Refresh, else CATALOG_ROWS) gets the rows of its file headers (models.check_remote without the
        shipped rows), kept in fitcache until the next Refresh. Returns the builds checked and the ones refreshed."""
        endpoint, hf_token = hub_access({})
        inv = await asyncio.to_thread(machine)
        mkey = fitcache.machine_key(inv)
        drafters = [m for m in await asyncio.to_thread(recent_scan) if m.kind == "drafter" and m.ok]
        shipped = models.shipped_rows().get("revisions", {})

        def run() -> dict:
            from huggingface_hub import HfApi

            api = HfApi(endpoint=endpoint or None, token=hf_token or None)
            done, failed = [], []
            for r in models.RECOMMENDED:
                try:
                    sha = api.model_info(r["repo"]).sha
                    if sha == (fits.recommended_revision(r["key"]) or shipped.get(r["key"])):
                        continue
                    info = models.check_remote(r["repo"], None, endpoint, hf_token, hardware.usable_memory(inv.gpus),
                                               len(inv.gpus), None, r["variant"], drafters, inv, use_catalog=False)
                    rows = info.details.get("rows") if not r["variant"] else next(
                        (v.get("rows") for v in info.details.get("variants") or () if v["name"] == r["variant"]), None)
                    if rows:
                        fits.recommended_put(r["key"], sha, mkey, rows)
                        done.append(r["key"])
                except Exception as e:
                    failed.append(f"{r['key']}: {models.hub_error(e)}")
            return {"checked": len(models.RECOMMENDED), "refreshed": done, "failed": failed}

        async with hub_gate:
            return await asyncio.to_thread(run)

    @app.post("/api/models/plans")
    async def model_plans(body: dict):
        paths = [str(x) for x in body.get("paths") or []][:64]
        found = {m.path: m for m in await asyncio.to_thread(recent_scan)}
        inv = await asyncio.to_thread(machine)
        out = {}
        for path in paths:
            m = found.get(path)
            if m is None or m.kind != "target":
                out[path] = {"error": "this folder is not a model of the Models page"}
            elif not m.ok:
                out[path] = {"rows": [{"gpus": n, "state": "no", "note": m.reasons[0] if m.reasons else "not ready"}
                                      for n in range(1, min(8, len(inv.gpus)) + 1)]}
            else:
                draft = m.details.get("default_drafter")
                rows = await asyncio.to_thread(installed_rows, m, inv)
                error = next((r["drafter_error"] for r in rows if r.get("drafter_error")), None)
                out[path] = {"draft_model": None if error else draft, "drafter_error": error, "rows": rows,
                             "host": planner.host_fit(rows, inv.ram_available)}
        return out

    @app.post("/api/guided")
    async def guided_choices(body: dict):
        profile = body.get("profile") or {}
        found = {m.path: m for m in await asyncio.to_thread(recent_scan)}
        m = found.get(str(profile.get("model", "")))
        if m is None or m.kind != "target" or not m.ok:
            raise HTTPException(400, "choose a model of this machine that seventy can serve")
        inv = await asyncio.to_thread(machine)
        profile = guided.normalize({**profile, "model": m.path}, m.details, inv, lambda: installed_rows(m, inv))
        return await asyncio.to_thread(kept_answer, "guided", profile,
                                       lambda: guided.choices(profile, m.details, inv, profiles, probes))

    @app.post("/api/probe/status")
    async def probe_status(body: dict):
        """The state of the measurement of the weights for these settings ("running", "measured", "failed: why" or
        "none"), with no plan: the Start page asks it while a measurement runs and plans once when it ends."""
        s = settings_from(body)
        return {"probe": probes.status(s.model, len(s.gpus), planner.weight_options(s))}

    @app.post("/api/probe")
    async def start_probe(body: dict):
        """Measure the weights of a model for a GPU count with a probe on a chosen GPU that no other process uses
        (a user's click; plans of the Start page start none). A probe that failed runs again."""
        s = settings_from(body)
        if sup.status.state in BUSY:
            raise HTTPException(409, "an engine runs; the probe waits until it stops")
        busy = await asyncio.to_thread(hardware.busy_gpus)
        if isinstance(busy, str):
            return {"probe": f"failed: {busy}, so it cannot tell which GPU is free"}
        free = next((g for g in s.gpus if g not in busy), None)
        if free is None:
            return {"probe": "waiting"}
        probes.run(s.model, len(s.gpus), free, planner.weight_options(s), retry=True)
        return {"probe": "running"}

    def model_users() -> list[tuple[str, str]]:
        """The models and drafters in use, with the reason that a removal shows."""
        out = []
        running = sup.settings if sup.status.state in BUSY else None
        if running is not None:
            out += [(running.model, "the engine that runs now uses this model; stop the engine first"),
                    (running.draft_model, "the engine that runs now uses this drafter; stop the engine first")]
        why = ("the saved start settings use this {} (the panel starts them again after a crash and when it starts); "
               "start the engine with another model first")
        good = sup.last_good()
        for saved in (prefs.load()["last_settings"], vars(good) if good else None):
            if saved:
                out += [(saved.get("model"), why.format("model")), (saved.get("draft_model"), why.format("drafter"))]
        return out

    def engine_users() -> list[tuple[str, str]]:
        """The model and drafter of the engine that runs now, with the reason that an update shows."""
        running = sup.settings if sup.status.state in BUSY else None
        if running is None:
            return []
        return [(running.model, "the engine that runs now uses this model; stop the engine first"),
                (running.draft_model, "the engine that runs now uses this drafter; stop the engine first")]

    def moved(old: str, new: str) -> None:
        """An update moved a model to a new snapshot folder (move_saved_model); the next scan lists the new one."""
        move_saved_model(prefs, sup, old, new)
        last_scan.clear()

    downloads.moved = moved
    downloads.blocked = lambda path: removal.in_use(path, engine_users())

    def listed_model(path: str) -> models.ModelInfo:
        """The model or drafter of the last scan at path; HTTPException 404 for another path."""
        found = next((m for m in recent_scan() if m.path == path), None)
        if found is None:
            raise HTTPException(404, "the Models page does not list a model at this path")
        return found

    def update_blocked(path: str, result: dict | None = None) -> str | None:
        """Why an update of the model at path cannot run now: the engine that runs uses it, a download of one of its
        repositories runs, or the in-use guard refuses (inuse.update_refusal: an engine of another process uses
        files of a repository that the update changes, or another update of it runs)."""
        why = removal.in_use(path, engine_users())
        if why:
            return why
        repos = {r["repo"] for r in (result or {}).get("repos", [])}
        for d in downloads.list():
            mine = (d.get("update") or {}).get("path") == path
            if d["state"] in ("queued", "running") and (d["repo"] in repos or mine):
                return f"a download of {d['repo']} runs"
        return inuse.update_refusal([r["repo"] for r in (result or {}).get("repos", []) if r["changed"] or r["added"]])

    def start_blocked(s: Settings) -> str | None:
        """Why the engine cannot start with the settings s now: an update of its model, drafter or loop adapter
        waits in the queue or runs (in this panel, or in another process: inuse.update_runs)."""
        paths = [s.model, s.draft_model, s.loop_adapter]
        for d in downloads.list():
            u = d.get("update")
            if u and d["state"] in ("queued", "running") and removal.in_use(u["path"], [(x, "same") for x in paths]):
                return (f"an update of {d['repo']} {'waits in the queue' if d['state'] == 'queued' else 'runs'}; "
                        f"start the engine after it ends")
        return inuse.update_runs(paths)

    async def update_check(body: dict) -> dict:
        """updates.check of body["path"] through the download source; HTTPException for a folder of no known
        source (400) and for a source that does not answer (502)."""
        path = str(body.get("path", ""))
        await asyncio.to_thread(listed_model, path)
        endpoint, hf_token = hub_access(body)
        try:
            async with hub_gate:
                result = await asyncio.to_thread(updates.check, path, endpoint, hf_token)
        except updates.NoSource as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(502, f"the update check failed: {models.hub_error(e)}")
        result["endpoint"] = endpoint
        result["blocked"] = update_blocked(path, result)
        return result

    @app.post("/api/models/check-updates")
    async def model_check_updates(body: dict):
        return await update_check(body)

    @app.post("/api/models/update")
    async def model_update(body: dict):
        result = await update_check(body)
        if result["state"] == "current":
            return {"state": "current", "check": result}
        if result["state"] == "incomplete":
            raise HTTPException(409, f"the folder lacks files that it names ({', '.join(result['missing'][:3])}); "
                                     f"download the model again")
        if result["blocked"]:
            raise HTTPException(409, result["blocked"])
        endpoint, hf_token = hub_access(body)
        dirs = prefs.load()["model_dirs"] + [str(home / "models")]
        d = downloads.start_update(result["path"], result, endpoint, hf_token, dirs)
        return {"state": "started", "check": result, "download": d.to_dict()}

    def removal_args() -> tuple:
        """removal.plan's arguments after the path: the panel's model folder, the added folders, the models in use and
        the repositories that the queued and running downloads use (a GGUF download's base model, MTP and vision
        projector repositories too)."""
        running = []
        for d in downloads.list():
            if d["state"] in ("queued", "running"):
                g = d.get("gguf") or {}
                running += [d["repo"], g.get("base")] + [(g.get(k) or {}).get("repo") for k in ("mtp", "mmproj")]
        return home / "models", prefs.load()["model_dirs"], model_users(), [r for r in running if r]

    @app.post("/api/models/remove-plan")
    async def model_remove_plan(body: dict):
        return await asyncio.to_thread(removal.plan, str(body.get("path", "")), *removal_args())

    @app.post("/api/models/remove")
    async def model_remove(body: dict):
        try:
            out = await asyncio.to_thread(removal.execute, str(body.get("path", "")), str(body.get("action", "")),
                                          *removal_args())
        except PermissionError as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        if "model_dirs" in out:
            prefs.update(model_dirs=out["model_dirs"])
        last_scan.clear()
        out["disk_free"] = (await asyncio.to_thread(machine)).disk_free
        return out

    @app.get("/api/hub/search")
    async def hub_search(q: str = "", sort: str = "downloads", limit: int = models.SEARCH_LIMIT, public: bool = False):
        """Search through the download endpoint, or the public Hub (public, for metadata only). A source that does
        not answer the search (a mirror) gives error and unsupported, never an exception and never a retry."""
        endpoint, hf_token = hub_access({})
        if public:
            endpoint = HUB_URL
        try:
            async with hub_gate:
                results = await asyncio.to_thread(models.hub_search, q, endpoint, hf_token, limit, sort)
        except json.JSONDecodeError as e:
            return {"endpoint": endpoint, "results": [], "unsupported": True, "public": endpoint == HUB_URL,
                    "error": "this download source does not support search", "detail": models.hub_error(e)}
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            unsupported = models.search_unsupported(e)
            return {"endpoint": endpoint, "results": [], "unsupported": unsupported, "public": endpoint == HUB_URL,
                    "error": "this download source does not support search" if unsupported else models.hub_error(e),
                    "detail": models.hub_error(e)}
        return {"endpoint": endpoint, "results": results, "public": endpoint == HUB_URL}

    @app.post("/api/models/check-folder")
    async def model_check_folder(body: dict):
        """models.check_folder with the GPU columns of each model that seventy can serve: planner.count_plans with
        its default drafter, the rows that the Installed tab shows once the folder is added."""
        inv = await asyncio.to_thread(machine)
        found = await asyncio.to_thread(recent_scan)
        plans = lambda path, draft: planner.count_plans(path, draft, inv, profiles, probes)
        return await asyncio.to_thread(models.check_folder, str(body.get("path", "")),
                                       hardware.usable_memory(inv.gpus), len(inv.gpus),
                                       prefs.load()["model_dirs"] + [str(home / "models")], found, plans)

    @app.post("/api/expert_profile")
    async def expert_profile_check(body: dict):
        return await asyncio.to_thread(models.check_expert_profile, str(body.get("path", "")),
                                       str(body.get("model", "")))

    @app.post("/api/models/check")
    async def model_check(body: dict):
        gpus = (await asyncio.to_thread(machine)).gpus
        return vars(await asyncio.to_thread(models.check, str(body.get("path", "")),
                                            hardware.usable_memory(gpus), len(gpus)))

    def hub_access(body: dict) -> tuple[str | None, str | None]:
        return (body.get("endpoint") or download_endpoint(prefs.load()),
                body.get("token") or os.environ.get("HF_TOKEN"))

    checking: dict[str, dict] = {}
    checked: dict[tuple, tuple[float, models.ModelInfo]] = {}
    hub_gate = asyncio.Semaphore(HUB_REQUESTS)

    async def remote_check(body: dict, reuse: bool = False, only: str | None = None) -> models.ModelInfo:
        """models.check_remote of body["repo"]. Its progress is in checking[body["check_id"]] while it runs. A full
        check is kept for CHECK_REUSE seconds; reuse: give the kept check if there is one, unless only names a GGUF
        variant whose header the kept check did not read (a full check reads the headers of every variant that
        seventy can read). only: if no kept check is given, check only this GGUF variant, with the header of its files
        (such a check is not kept). The GPU columns are the plans of the files' headers (models.header_rows) with the
        drafter that the Start page would pick among this machine's drafters (the last scan). With the setting
        check_headers off, a check without only reads no header (no inventory goes to models.check_remote), and
        details["header_reads"] tells the page so. A full check is kept on disk too (fitcache, by repository, revision,
        check_headers and this machine's GPUs): the same check within fitcache.HUB_DAYS days gives it with no request
        to the Hub (details["cached"]: the time of the check), its host-memory column compared with the free host
        memory of now."""
        endpoint, hf_token = hub_access(body)
        repo, revision = str(body.get("repo", "")).strip(), body.get("revision") or None
        heads = only is not None or bool(prefs.load().get("check_headers", True))
        key = (repo, revision, endpoint, hf_token, heads)
        kept = checked.get(key)
        if reuse and kept and time.monotonic() - kept[0] < CHECK_REUSE:
            listed = next((v for v in (kept[1].details or {}).get("variants") or () if v["name"] == only), None)
            if listed is None or "arch" in listed:
                return kept[1]
        inv = await asyncio.to_thread(machine)
        disk_key = json.dumps([repo, revision or "main", heads, fitcache.machine_key(inv)])
        if only is None:
            hit = await asyncio.to_thread(fits.hub_get, disk_key)
            if hit is not None:
                info = models.ModelInfo(**hit)
                if heads:
                    host_columns(info.details, inv.ram_available)
                return info
        gpu_bytes = hardware.usable_memory(inv.gpus)
        drafters = [m for m in await asyncio.to_thread(recent_scan) if m.kind == "drafter" and m.ok]
        cid = str(body.get("check_id") or "")[:64]

        def tell(step: str, done: int, total: int) -> None:
            if cid:
                checking[cid] = {"step": step, "done": done, "total": total}

        try:
            async with hub_gate:
                info = await asyncio.to_thread(models.check_remote, repo, revision, endpoint, hf_token, gpu_bytes,
                                               len(inv.gpus), tell, only, drafters, inv if heads else None)
        except json.JSONDecodeError as e:
            raise HTTPException(502, f"the repository cannot be checked: {models.hub_error(e)}")
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise HTTPException(502, f"the repository cannot be checked: {models.hub_error(e)}")
        finally:
            checking.pop(cid, None)
        info.details["header_reads"] = heads
        if heads:
            host_columns(info.details, inv.ram_available)
        if only is None:
            checked[key] = (time.monotonic(), info)
            info.details["cached"] = time.time()
            await asyncio.to_thread(fits.hub_put, disk_key, dataclasses.asdict(info))
            info.details.pop("cached")
        return info

    @app.post("/api/models/check-remote")
    async def model_check_remote(body: dict):
        return vars(await remote_check(body))

    @app.get("/api/models/check-progress")
    async def model_check_progress(id: str = ""):
        return checking.get(id) or {}

    answers: dict[str, tuple[float, dict]] = {}

    def stores_version() -> tuple:
        """What a kept plan depends on besides its request: the stored profiles and probes, the running probes and
        the GPU memory size."""
        files = [home / "profiles.json", home / "probes.json"]
        return tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in files) + (len(probes.running), memory_cap())

    def kept_answer(kind: str, body: dict, make):
        """make() once per request body for PLAN_REUSE seconds (no new answer while nothing it depends on changes)."""
        key = json.dumps([kind, body, stores_version()], sort_keys=True, default=str)
        hit = answers.get(key)
        if hit and time.monotonic() - hit[0] < PLAN_REUSE:
            return hit[1]
        got = make()
        if len(answers) > 512:
            answers.clear()
        answers[key] = (time.monotonic(), got)
        return got

    def ladder_of(s: Settings, inv, steps: list[int]) -> dict:
        """The KV cache tokens of the settings with each stream count of steps (None: no start), for the Ladder."""
        out = {}
        for n in steps[:12]:
            entries = s.cache_entries // max(1, s.max_num_seqs) * n if s.cache_entries else 0
            q = planner.plan(dataclasses.replace(s, max_num_seqs=n, cache_entries=entries), inv, profiles, probes)
            out[str(n)] = q.get("kv_tokens") if q.get("ok") and not q.get("errors") else None
        return out

    @app.post("/api/plan")
    async def make_plan(body: dict):
        """The plan of the settings in body; with "ladder": [stream counts], also the KV cache tokens of each count.
        "probe": false starts no probe (a click on the Start page never starts one; POST /api/probe does)."""
        s = settings_from(body)
        inv = await asyncio.to_thread(machine)
        steps = [int(n) for n in body.get("ladder") or [] if 0 < int(n) <= 256]

        def make():
            out = planner.plan(s, inv, profiles, probes)
            if not s.lora_modules and body.get("lora_room"):
                out["lora"] = planner.lora_plan(s, room=[str(x) for x in body["lora_room"]])
            if steps and out.get("ok") and not out.get("errors"):
                out["ladder"] = ladder_of(dataclasses.replace(s, max_num_seqs=out["streams"]), inv, steps)
            return out

        p = dict(await asyncio.to_thread(kept_answer, "plan", {k: v for k, v in body.items() if k != "probe"}, make))
        if body.get("probe") is False:
            return p
        if p.get("probe") == "none" and s.gpus and not p.get("measured") and sup.status.state not in BUSY:
            busy = await asyncio.to_thread(hardware.busy_gpus)
            free = None if isinstance(busy, str) else next((g for g in s.gpus if g not in busy), None)
            if isinstance(busy, str):
                p["probe"] = f"failed: {busy}, so it cannot tell which GPU is free"
            elif free is None:
                p["probe"] = "waiting"
            else:
                probes.run(s.model, len(s.gpus), free, planner.weight_options(s))
                p["probe"] = "running"
        return p

    @app.post("/api/lora/load")
    async def lora_load(body: dict):
        """Load the adapter at body["path"] (a PEFT folder or a GGUF LoRA file on this machine) into the engine that
        runs, under the name that a start gives it (hub.adapter_name): the engine's POST /v1/load_lora_adapter."""
        from ..hub import adapter_name

        path = str(body.get("path") or "")
        if not path:
            raise HTTPException(400, "give the path of an adapter")
        name = adapter_name(path, path)
        await asyncio.to_thread(engine_call, "/v1/load_lora_adapter", {"lora_name": name, "lora_path": path}, None)
        await asyncio.to_thread(read_adapters)
        return {"name": name, "adapters": list(engine_adapters)}

    @app.post("/api/lora/unload")
    async def lora_unload(body: dict):
        """Unload the adapter body["name"] from the engine that runs (its POST /v1/unload_lora_adapter): the requests
        that use it finish first."""
        name = str(body.get("name") or "")
        if not name:
            raise HTTPException(400, "give the name of an adapter")
        await asyncio.to_thread(engine_call, "/v1/unload_lora_adapter", {"lora_name": name}, None)
        await asyncio.to_thread(read_adapters)
        return {"name": name, "adapters": list(engine_adapters)}

    @app.post("/api/start")
    async def start(body: dict):
        s = settings_from(body)
        why = await asyncio.to_thread(start_blocked, s)
        if why:
            raise HTTPException(409, why)
        inv = await asyncio.to_thread(machine)
        for _ in range(1200):
            if not probes.running:
                break
            await asyncio.sleep(0.5)
        p = await asyncio.to_thread(planner.plan, s, inv, profiles, probes)
        if p["errors"]:
            raise HTTPException(400, " ".join(p["errors"]))
        try:
            await asyncio.to_thread(sup.start, s)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        public = dict(body)
        public.pop("api_key", None)
        prefs.update(last_settings=public)
        return {"ok": True, "plan": p}

    @app.post("/api/stop")
    async def stop():
        await asyncio.to_thread(sup.stop)
        return {"ok": True}

    @app.post("/api/restart")
    async def restart():
        s = sup.settings or sup.last_good()
        if s is None:
            raise HTTPException(400, "nothing to restart")
        why = await asyncio.to_thread(start_blocked, s)
        if why:
            raise HTTPException(409, why)
        await asyncio.to_thread(sup.stop)
        await asyncio.to_thread(sup.start, capped(s))
        return {"ok": True}

    @app.post("/api/prefs")
    async def set_prefs(body: dict):
        """Change the panel settings of PREFS_KEYS. A new added folder must pass models.checked_model_dirs (the full
        path of an existing folder, not the root, home or a system folder); another key, or a value of the wrong
        type, gets 400."""
        unknown = sorted(k for k in body if k not in PREFS_KEYS)
        if unknown:
            raise HTTPException(400, f"these settings cannot change here: {', '.join(unknown)}")
        for key in ("autostart", "auto_restart", "check_headers"):
            if key in body and not isinstance(body[key], bool):
                raise HTTPException(400, f"{key} is true or false")
        for key in ("instance_name", "hf_endpoint", "download_source"):
            if key in body and body[key] is not None and not isinstance(body[key], str):
                raise HTTPException(400, f"{key} is a text")
        if body.get("last_settings") is not None and not isinstance(body["last_settings"], dict):
            raise HTTPException(400, "last_settings is an object of start settings")
        if body.get("gpu_size") is not None:
            size = body["gpu_size"]
            if fixed_cap is not None:
                raise HTTPException(400, f"the panel runs with --gpu-memory {gpu_memory:g}, which sets the GPU size")
            if isinstance(size, bool) or not isinstance(size, (int, float)):
                raise HTTPException(400, "gpu_size is a GPU memory size in GiB")
            try:
                planner.engine_gpu_memory(int(size * 2**30))
            except ValueError as e:
                raise HTTPException(400, str(e).replace("--gpu-memory", "the GPU size"))
        saved = prefs.load()
        checked_source(body, saved)
        if "hf_endpoint" in body:
            body = {**body, "hf_endpoint": str(body["hf_endpoint"] or "").strip()}
        if "model_dirs" in body:
            try:
                body = {**body, "model_dirs": models.checked_model_dirs(body["model_dirs"], saved["model_dirs"])}
            except ValueError as e:
                raise HTTPException(400, str(e))
        data = prefs.update(**body)
        sup.auto_restart = bool(data["auto_restart"])
        return {**prefs_view(data), "gpu_size_fixed": gpu_memory}

    @app.get("/api/prefs")
    async def get_prefs():
        """The panel settings (prefs_view) and gpu_size_fixed: the GPU size of seventy panel --gpu-memory (None
        without it), which the Settings page cannot change."""
        return {**prefs_view(prefs.load()), "gpu_size_fixed": gpu_memory}

    @app.post("/api/problems/dismiss")
    async def dismiss_problem(body: dict):
        """Remove a problem of the panel (GET /api/state "problems") from the list after the user read it."""
        key = body.get("key")
        if not isinstance(key, str) or not any(p["key"] == key for p in problems.items()):
            raise HTTPException(404, "no such problem")
        problems.clear(key)
        return {"problems": problems.items()}

    @app.post("/api/api_key")
    async def new_api_key():
        return {"api_key": "sk-" + secrets.token_urlsafe(24)}

    @app.get("/api/totals")
    async def totals():
        return tele.totals()

    @app.post("/api/totals/reset")
    async def reset_totals():
        return await asyncio.to_thread(tele.reset)

    @app.get("/api/history")
    async def history(seconds: float = 900, points: int = 600):
        seconds = max(60.0, min(seconds, 30 * 86400))
        return await asyncio.to_thread(tele.history, seconds, max(50, min(points, 2000)))

    @app.get("/api/log")
    async def log(lines: int = 400):
        return PlainTextResponse(await asyncio.to_thread(sup.log_tail, max(10, min(lines, 5000))))

    @app.get("/api/reports")
    async def reports():
        return await asyncio.to_thread(sup.reports)

    @app.get("/api/reports/{name}")
    async def report(name: str):
        r = await asyncio.to_thread(sup.report, name)
        if r is None:
            raise HTTPException(404)
        return r

    @app.get("/api/downloads")
    async def download_list():
        return downloads.list()

    @app.post("/api/downloads")
    async def download(body: dict):
        if body.get("lora"):
            endpoint, hf_token = hub_access(body)
            try:
                file = {"lora_file": str(body["file"])} if body.get("file") else {}
                return downloads.start(str(body.get("repo", "")), body.get("revision") or None, endpoint, hf_token,
                                       lora=True, **file).to_dict()
            except ValueError as e:
                raise HTTPException(422, str(e))
        if body.get("adapter"):
            repo = str(body.get("repo", ""))
            if repo not in {r["repo"] for r in models.RECOMMENDED_ADAPTERS}:
                raise HTTPException(422, f"{repo} is not a loop adapter of the Models page")
            endpoint, hf_token = hub_access(body)
            return downloads.start(repo, None, endpoint, hf_token, adapter=True).to_dict()
        info = None
        if not body.get("force") or body.get("variant"):
            info = await remote_check(body, reuse=True, only=body.get("variant") or None)
            if not info.ok and not body.get("force"):
                raise HTTPException(422, f"seventy cannot serve {info.name}: " + "; ".join(info.reasons))
        else:
            endpoint, hf_token = hub_access(body)
            try:
                gguf_repo = await asyncio.to_thread(models.remote_is_gguf, str(body.get("repo", "")),
                                                    body.get("revision") or None, endpoint, hf_token)
            except models.hub_errors() as e:
                raise HTTPException(502, f"the file list of {body.get('repo')} cannot be read, so the download does "
                                         f"not start: {models.hub_error(e)}")
            if gguf_repo:
                raise HTTPException(422, f"{body.get('repo')} is a GGUF repository: give the variant to download "
                                         f"(Check on the Models page lists them)")
        gguf = None
        if info is not None and info.kind == "gguf":
            d = info.details
            variant = next((v for v in d["variants"] if v["name"] == body.get("variant")), None)
            if variant is None:
                names = ", ".join(v["name"] for v in d["variants"] if not v["reasons"])
                raise HTTPException(422, f"{info.name} is a GGUF repository with {len(d['variants'])} variants "
                                         f"({names}): give the variant to download (Check on the Models page lists "
                                         f"them)")
            if variant["reasons"]:
                raise HTTPException(422, f"variant {variant['name']}: " + "; ".join(variant["reasons"]))
            mtp = d.get("mtp_file") if body.get("mtp") and not variant.get("mtp") else None
            table = None
            if variant.get("tables"):
                pick = body.get("table") or variant["table"]
                table = next((t for t in variant["tables"] if t["file"] == pick), None)
                if table is None:
                    raise HTTPException(422, f"variant {variant['name']}: {pick} is not one of its n-gram tables ("
                                             + ", ".join(t["file"] for t in variant["tables"]) + ")")
            gguf = {"variant": variant["name"], "files": variant["files"], "base": d["base_model"], "mtp": mtp,
                    "mmproj": d.get("mmproj_file"),
                    "table": {"file": table["file"], "as": table["as"]} if table else None}
        endpoint, hf_token = hub_access(body)
        try:
            d = downloads.start(str(body.get("repo", "")), body.get("revision") or None, endpoint, hf_token,
                                gguf=gguf)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return d.to_dict()

    app.state.token = token
    app.state.need_token = need_token
    app.state.supervisor = sup
    app.state.telemetry = tele
    return app


def run(host: str, port: int, home: Path | None = None, require_token: bool = False,
        gpu_memory: float | None = None) -> None:
    import uvicorn

    app = create_app(host, home, require_token, gpu_memory)
    query = f"?token={app.state.token}" if app.state.need_token else ""
    print(f"seventy panel {__version__}: {panel_address(host, port, query)}", flush=True)
    if app.state.need_token:
        print("seventy panel: every request needs the UI token, which is in the URL above", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=10)


def panel_address(host: str, port: int, query: str = "") -> str:
    """What the panel prints at start: the URL to open. On one address, that address. On every address
    (WILDCARD_HOSTS): in a container, the way to the published port (the container's own address does not open from
    the machine or the network); else the machine's network address (_lan_address), or when it is not known, the
    loopback URL for this machine and the form of the URL for others."""
    if host not in WILDCARD_HOSTS:
        shown = f"[{host}]" if ":" in host and not host.startswith("[") else host
        return f"http://{shown}:{port}/{query}"
    if hardware.in_container():
        return (f"listening on port {port} in a container: open the port that `docker run -p` publishes for it; "
                f"with -p {port}:{port}, http://127.0.0.1:{port}/{query} on the machine that runs the container, or "
                f"http://ADDRESS:{port}/{query} with that machine's address from other computers")
    lan = _lan_address()
    if lan is None:
        return (f"http://127.0.0.1:{port}/{query} on this machine; the network address of this machine is not known: "
                f"from other computers open http://ADDRESS:{port}/{query} with its address")
    return f"http://{lan}:{port}/{query}"


def _lan_address() -> str | None:
    """The machine's address on the network that a packet to the outside leaves from (no packet is sent), or None
    when there is no such route."""
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
    except OSError:
        return None
