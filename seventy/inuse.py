"""The in-use guard between engines and updates of installed models. No PyTorch.

One guard serves the panel's Start and Update, an update that waits in the panel's queue, `seventy update-model
--fetch` and `seventy engine`. Each repository of the Hugging Face cache has two lock files in the lock folder of the
cache (.locks/models--OWNER--NAME/, beside the lock files of huggingface_hub):

- USE_LOCK: an engine holds it shared for its whole life, for each repository whose files its model, drafter and
  loop adapter use (repo_dirs). An update holds it exclusive from its start to its end, for each repository whose
  files it changes. So an update refuses a model that an engine uses, and an engine refuses a model while an update
  of it runs;
- UPDATE_LOCK: an update holds it exclusive too, so that a refusal names its cause (another update or an engine),
  and so that the panel's Start can refuse a model while its update runs without a lock of its own.

These are flock locks: the system releases them when the process ends, also after a crash. When the process cannot
make the lock file (a cache that it cannot write), the guard does not apply to that repository: an update cannot
change such a cache either.
"""

from __future__ import annotations

import errno
import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

from .hub import hub_cache

USE_LOCK = "seventy-use.lock"
UPDATE_LOCK = "seventy-update.lock"


class InUse(RuntimeError):
    """The guard refuses: an engine uses files of the repository, or an update of it runs."""


def repo_id(repo_dir: Path) -> str:
    """OWNER/NAME of a cache repository folder models--OWNER--NAME."""
    return repo_dir.name[len("models--"):].replace("--", "/")


def repo_dir(repo: str, cache: Path | None = None) -> Path:
    """The cache folder of repository OWNER/NAME."""
    return (cache or hub_cache()) / ("models--" + repo.replace("/", "--"))


def repo_dirs(paths, cache: Path | None = None) -> list[Path]:
    """The cache repositories (models--OWNER--NAME folders) whose files the model folders or files at paths use: the
    repository of a path in the cache, and the repositories that the links of a folder point into. Paths that are
    empty or "mtp" (the model's own MTP layer) count for nothing. Reads no model file."""
    cache = cache or hub_cache()
    try:
        root = cache.resolve()
    except OSError:
        return []
    out: set[Path] = set()

    def add(target: str) -> None:
        try:
            parts = Path(target).relative_to(root).parts
        except ValueError:
            return
        if parts and parts[0].startswith("models--"):
            out.add(cache / parts[0])

    for raw in paths:
        if not raw or raw == "mtp":
            continue
        p = Path(raw).expanduser()
        add(os.path.realpath(p))
        if p.is_dir():
            for f in p.rglob("*"):
                if f.is_symlink():
                    add(os.path.realpath(f))
    return sorted(out)


def _open(repo: Path, name: str) -> int | None:
    """The lock file name of the cache repository folder repo, open; None when the process cannot make or open it."""
    folder = repo.parent / ".locks" / repo.name
    try:
        folder.mkdir(parents=True, exist_ok=True)
        return os.open(folder / name, os.O_RDWR | os.O_CREAT, 0o666)
    except OSError:
        try:
            return os.open(folder / name, os.O_RDONLY)
        except OSError:
            return None


def _take(fd: int, mode: int) -> bool:
    """Take the flock lock mode on fd without a wait: False when another open file holds a lock that excludes it.
    A file system that has no flock locks counts as free."""
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        return True
    except OSError as e:
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
            return False
        return True


def release(held: list[int]) -> None:
    """Close the lock files of hold_engine (the system releases their locks)."""
    while held:
        os.close(held.pop())


def hold_engine(paths, cache: Path | None = None) -> list[int]:
    """Take USE_LOCK shared for each repository that the model folders or files at paths use (repo_dirs), and keep
    it: returns the open lock files, which the engine keeps open for its life. Raises InUse when an update of one of
    these repositories runs."""
    held: list[int] = []
    for repo in repo_dirs(paths, cache):
        fd = _open(repo, USE_LOCK)
        if fd is None:
            continue
        if not _take(fd, fcntl.LOCK_SH):
            os.close(fd)
            release(held)
            raise InUse(f"an update of {repo_id(repo)} runs; start the engine after it ends")
        held.append(fd)
    return held


@contextmanager
def hold_update(repos, cache: Path | None = None):
    """Hold UPDATE_LOCK and USE_LOCK exclusive for each repository OWNER/NAME of repos while the block runs. Raises
    InUse when another update of one of them runs or an engine uses files of one of them."""
    held: list[int] = []
    try:
        for repo in sorted(set(repos)):
            folder = repo_dir(repo, cache)
            for name, why in ((UPDATE_LOCK, f"another update of {repo} runs"),
                              (USE_LOCK, f"an engine uses files of {repo}; stop the engine first")):
                fd = _open(folder, name)
                if fd is None:
                    continue
                if not _take(fd, fcntl.LOCK_EX):
                    os.close(fd)
                    raise InUse(why)
                held.append(fd)
        yield
    finally:
        release(held)


def _probe(repo: Path, name: str, mode: int) -> bool:
    """Whether the lock mode on the lock file name of repo is free now; takes no lock (the probe's lock ends with the
    close)."""
    fd = _open(repo, name)
    if fd is None:
        return True
    try:
        return _take(fd, mode)
    finally:
        os.close(fd)


def update_runs(paths, cache: Path | None = None) -> str | None:
    """Why an engine cannot start with the model folders or files at paths now: an update of a repository that they
    use runs; else None. Takes no lock."""
    for repo in repo_dirs(paths, cache):
        if not _probe(repo, UPDATE_LOCK, fcntl.LOCK_SH):
            return f"an update of {repo_id(repo)} runs; start the engine after it ends"
    return None


def update_refusal(repos, cache: Path | None = None) -> str | None:
    """Why an update of the repositories OWNER/NAME of repos cannot start now: another update of one of them runs,
    or an engine uses files of one of them; else None. Takes no lock."""
    for repo in sorted(set(repos)):
        folder = repo_dir(repo, cache)
        if not _probe(folder, UPDATE_LOCK, fcntl.LOCK_EX):
            return f"another update of {repo} runs"
        if not _probe(folder, USE_LOCK, fcntl.LOCK_EX):
            return f"an engine uses files of {repo}; stop the engine first"
    return None
