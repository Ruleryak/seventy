"""The JSON files of the panel home and the panel's own problems.

write_json replaces a file in one step (a temporary file in the same folder, flushed to the disk, then os.replace), so
that a crash or a full disk during a write leaves the earlier file as it was. read_json reads a file that is not there
as the default; a file that cannot be read or is not valid JSON is kept aside under a new name (NAME.damaged-TIME),
so that the next write does not replace what it held, and Problems records it.

Problems is the list of the panel's own failures that the dashboard shows (GET /api/state "problems"): a damaged
file, a failed automatic start, a history that is not stored. Each problem has a key; a new text for the same key
replaces the earlier one. The first report of a key also goes to the panel's output (its log)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path


class Problems:
    """The panel's own problems, one per key, in the order of their first report."""

    def __init__(self) -> None:
        self._items: dict[str, dict] = {}
        self._lock = threading.Lock()

    def add(self, key: str, text: str) -> None:
        """Record problem key with text (the newest text of a key wins); the first report of a key is printed."""
        with self._lock:
            first = key not in self._items
            self._items[key] = {"key": key, "text": text, "t": self._items.get(key, {}).get("t", time.time())}
        if first:
            print(f"seventy panel: {text}", file=sys.stderr, flush=True)

    def clear(self, key: str) -> None:
        """Remove problem key (its cause is gone)."""
        with self._lock:
            self._items.pop(key, None)

    def items(self) -> list[dict]:
        """The problems as {"key", "text", "t"} (t: the time of the first report)."""
        with self._lock:
            return [dict(v) for v in self._items.values()]


def write_json(path: Path, data, indent: int | None = 1, mode: int | None = None) -> None:
    """Write data as JSON to path in one step (see the module). mode: the file's permission bits (else those of the
    file it replaces, or 0644 for a new file)."""
    write_text(path, json.dumps(data, indent=indent), mode)


def write_text(path: Path, text: str, mode: int | None = None) -> None:
    """Write text to path in one step (see the module); mode as for write_json."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if mode is None:
            try:
                mode = path.stat().st_mode & 0o7777
            except FileNotFoundError:
                mode = 0o644
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json(path: Path, default, problems: Problems | None = None):
    """The JSON value in path; default when the file is not there. A file that cannot be read or is not valid JSON
    is kept aside (keep_aside) and default is returned."""
    path = Path(path)
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default
    except (OSError, ValueError) as e:
        keep_aside(path, e, problems)
        return default


def keep_aside(path: Path, error: Exception, problems: Problems | None = None) -> Path | None:
    """Rename the damaged file path to NAME.damaged-TIME in its folder and record the problem; the new name, or None
    when the rename failed too (the problem then says so)."""
    path = Path(path)
    aside = path.with_name(f"{path.name}.damaged-{time.strftime('%Y%m%d-%H%M%S')}")
    try:
        os.replace(path, aside)
    except OSError as e:
        text = f"{path} cannot be read ({error}) and cannot be kept aside ({e}); the panel uses defaults for it"
        aside = None
    else:
        text = f"{path.name} could not be read ({error}); the panel kept it as {aside} and uses defaults for it"
    if problems is not None:
        problems.add(f"file:{path.name}", text)
    else:
        print(f"seventy panel: {text}", file=sys.stderr, flush=True)
    return aside
