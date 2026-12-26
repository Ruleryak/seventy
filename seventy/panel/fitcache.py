"""The fit results of the Models page, kept on disk in the panel's home folder (fit-cache/). The panel computes a fit
only when a page asks for it, and keeps the result:

- hub.json: the result of each Hub check (Check of a repository), by repository, revision, the Header Reads setting
  and this machine's GPUs. A second Check within HUB_DAYS days gives the kept result with no request to the Hub; an
  older result goes, and the next Check reads the headers again.
- installed.json: the GPU columns of each installed model, by its folder and this machine's GPUs, with the stamp of
  its files (files_stamp). A result stays until the files of the folder change (an update or a new download).
- recommended.json: the GPU columns of the recommended builds that the user refreshed (Refresh on the Settings page),
  with the revision that they were read from. They stay until the next Refresh."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

HUB_DAYS = 7
"""The days that the result of a Hub check stays."""


def machine_key(inv) -> str:
    """The GPUs of this machine as the fits see them: the GPU count and the memory that the Models page sizes the rows
    with (hardware.usable_memory)."""
    from .hardware import usable_memory

    return f"{len(inv.gpus)}x{usable_memory(inv.gpus)}"


def files_stamp(path: str) -> list:
    """The name, size and change time of each file of a model folder (links followed): it changes when a download
    or an update changes the files."""
    out = []
    root = Path(path)
    for p in sorted(root.rglob("*")):
        try:
            st = p.stat()
        except OSError:
            continue
        if p.is_file():
            out.append([str(p.relative_to(root)), st.st_size, st.st_mtime_ns])
    return out


class FitCache:
    """The three files of fit results in home/fit-cache. Reads and writes hold one lock; a file that cannot be read
    counts as empty (its results are computed again)."""

    def __init__(self, home: Path):
        self.root = Path(home) / "fit-cache"
        self.lock = threading.Lock()

    def _read(self, name: str) -> dict:
        try:
            data = json.loads((self.root / name).read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, name: str, data: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f".{name}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.root / name)

    def hub_get(self, key: str, now: float | None = None) -> dict | None:
        """The kept result of a Hub check (vars of models.ModelInfo), or None. Results older than HUB_DAYS go."""
        now = time.time() if now is None else now
        with self.lock:
            data = self._read("hub.json")
            fresh = {k: v for k, v in data.items() if now - v.get("time", 0) < HUB_DAYS * 86400}
            if len(fresh) != len(data):
                self._write("hub.json", fresh)
            hit = fresh.get(key)
        return hit["info"] if hit else None

    def hub_put(self, key: str, info: dict, now: float | None = None) -> None:
        with self.lock:
            data = self._read("hub.json")
            data[key] = {"time": time.time() if now is None else now, "info": info}
            self._write("hub.json", data)

    def installed_get(self, path: str, machine: str) -> dict | None:
        """The kept GPU columns of an installed model, or None when there are none or its files changed."""
        with self.lock:
            hit = self._read("installed.json").get(f"{machine}|{path}")
        if hit is None or hit.get("stamp") != files_stamp(path):
            return None
        return hit["result"]

    def installed_put(self, path: str, machine: str, result: dict) -> None:
        stamp = files_stamp(path)
        with self.lock:
            data = self._read("installed.json")
            data[f"{machine}|{path}"] = {"stamp": stamp, "result": result}
            self._write("installed.json", data)

    def recommended(self, machine: str) -> dict:
        """{build key: rows} of the refreshed recommended builds for this machine's GPUs."""
        with self.lock:
            data = self._read("recommended.json")
        return {k: v["rows"][machine] for k, v in data.items() if machine in (v.get("rows") or {})}

    def recommended_revision(self, key: str) -> str | None:
        with self.lock:
            return (self._read("recommended.json").get(key) or {}).get("revision")

    def recommended_put(self, key: str, revision: str, machine: str, rows: list) -> None:
        with self.lock:
            data = self._read("recommended.json")
            data[key] = {"revision": revision, "rows": {machine: rows}}
            self._write("recommended.json", data)
