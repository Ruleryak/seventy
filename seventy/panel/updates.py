"""Updates of an installed model: "Check for updates" on the Installed tab of the Models page and the command
`seventy update-model`. No PyTorch.

The check knows the source of two kinds of model folders:

- a snapshot of the Hugging Face cache (models--OWNER--NAME/snapshots/REVISION): its repository and revision;
- a GGUF folder that the panel made (models.GGUF_SOURCE): its links point to files of the cache: files of the GGUF
  repository and of other repositories (the base model's configuration and tokenizer, an MTP file, a vision
  projector).

The cache names each file by its hash (the sha256 of a file in Git LFS, the Git blob id of the other files), so the
check knows the hash of each file without a read of the file. A folder that the user added has no known source.

check asks the download source (the Hub or a mirror) for the newest revision of each repository and the hashes of
its files: one model_info call for each repository, and one more for the revision of a snapshot, to know whether
the snapshot holds every file of that revision. It reads no model file. Each file of the folder is "same" (the same
hash), "changed" (another hash) or "gone" (not in the newest revision). A file is "added" when the newest revision
has it, the snapshot's revision did not, and the snapshot holds every file of its revision (a download of the whole
repository); a GGUF folder holds one variant, so it gets no added files. When the download source does not give the
file list of the snapshot's revision (a revision that a force push removed, a mirror without revision lookups), the
files of the folder stand for that list, so every file of the newest revision that the folder lacks is added; the
check then says so in the repository's note. A folder that lacks files that it names (models.incomplete_files: an
interrupted download) is "incomplete", never "current", and gets no update.

fetch downloads the changed and added files and nothing else, into the staging folder of each repository
(models--OWNER--NAME/STAGING, beside blobs and snapshots, so that a rename moves its files). It checks the size and
the hash of each file against the check. Only when every file of every repository passes does the folder change:

- a snapshot: the new snapshot folder is made in the staging folder (links to the blobs that the cache has and to
  the new blobs; a gone file keeps its old blob) and must lack no file (models.incomplete_files: a file that its new
  index names and the folder does not have is fetched too, from the newest revision). One rename then makes it the
  snapshot of the newest revision (snapshots/REVISION). The old revision then leaves the cache with the blobs that
  only it uses (huggingface_hub's delete strategy), unless a model folder of the Models page links to one of these
  blobs: then the old revision stays;
- a panel GGUF folder: each link of a changed file points to the new file (each link changes in one step). An old
  blob that no model folder of the Models page links to and that no snapshot that the Models page lists
  (models.is_checkpoint) uses leaves the cache, with the entries of old revisions that point to it.

A failed fetch removes the staging folder and changes nothing else: the old folder stays on the Models page, and the
update can run again. A gone file stays as it is.

fetch holds the in-use guard (seventy.inuse.hold_update) of the repositories that it changes from its start to its
end: it refuses a model that an engine uses, and an engine refuses the model while the update runs.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
from pathlib import Path

from .. import inuse
from .models import GGUF_SOURCE, gguf_source, hub_cache, hub_error, incomplete_files, is_checkpoint

STAGING = ".seventy-update"
"""The folder of a cache repository where an update downloads its files and makes its new snapshot folder; it exists
only while an update of the repository runs."""


class NoSource(ValueError):
    """The panel does not know the Hub repository of the folder."""


def _repo_id(repo_dir_name: str) -> str:
    return repo_dir_name[len("models--"):].replace("--", "/")


def _repo_dir(cache: Path, repo: str) -> Path:
    return cache / ("models--" + repo.replace("/", "--"))


def _blob_of(link: Path, cache: Path) -> tuple[str, str] | None:
    """(repository, hash) of a link that points to a blob of the cache, else None."""
    target = Path(os.path.realpath(link))
    try:
        parts = target.relative_to(cache.resolve()).parts
    except ValueError:
        return None
    if len(parts) == 3 and parts[0].startswith("models--") and parts[1] == "blobs":
        return _repo_id(parts[0]), parts[2]
    return None


def _snapshot_of(path: Path, cache: Path) -> tuple[str, str] | None:
    """(repository, revision) of a snapshot folder of the cache, else None."""
    try:
        parts = path.resolve().relative_to(cache.resolve()).parts
    except ValueError:
        return None
    if len(parts) == 3 and parts[0].startswith("models--") and parts[1] == "snapshots":
        return _repo_id(parts[0]), parts[2]
    return None


def _entries(repo_dir: Path) -> list[tuple[str, str, Path]]:
    """(revision, repository path, entry) of every file of every snapshot of a cache repository."""
    out = []
    snaps = repo_dir / "snapshots"
    for snap in sorted(snaps.iterdir()) if snaps.is_dir() else ():
        for f in snap.rglob("*"):
            if f.is_symlink() or f.is_file():
                out.append((snap.name, str(f.relative_to(snap)), f))
    return out


def source(path: str | Path, cache: Path | None = None) -> dict | None:
    """The source of a model folder, or None when the panel does not know it. kind: "snapshot" or "gguf"; repos:
    {repository: {"revisions": [the cache revisions of the files], "files": {repository path: hash},
    "links": {repository path: [the folder's links to it, relative]}}}; unknown: the folder's files of no known
    source (a GGUF folder's files that are no links into the cache)."""
    p = Path(path)
    cache = cache or hub_cache()
    snap = _snapshot_of(p, cache)
    if snap is not None:
        repo, rev = snap
        files, unknown = {}, []
        for f in sorted(p.resolve().rglob("*")):
            rel = str(f.relative_to(p.resolve()))
            hit = _blob_of(f, cache) if f.is_symlink() else None
            if hit is not None and hit[0] == repo:
                files[rel] = hit[1]
            elif f.is_file():
                unknown.append(rel)
        return {"kind": "snapshot", "path": str(p), "repos": {repo: {"revisions": [rev], "files": files,
                                                                      "links": {}}}, "unknown": unknown}
    if not (p / GGUF_SOURCE).is_file() or gguf_source(p) is None:
        return None
    repos: dict[str, dict] = {}
    unknown = []
    by_repo: dict[str, list[tuple[str, str, Path]]] = {}
    for link in sorted(p.rglob("*")):
        if link.name == GGUF_SOURCE or not (link.is_symlink() or link.is_file()):
            continue
        rel = str(link.relative_to(p))
        hit = _blob_of(link, cache) if link.is_symlink() else None
        if hit is None:
            unknown.append(rel)
            continue
        repo, blob = hit
        if repo not in by_repo:
            by_repo[repo] = _entries(_repo_dir(cache, repo))
        found = [(rev, name, e) for rev, name, e in by_repo[repo] if Path(os.path.realpath(e)).name == blob]
        if not found:
            unknown.append(rel)
            continue
        snaps = _repo_dir(cache, repo) / "snapshots"
        found.sort(key=lambda x: (Path(x[1]).name != link.name, -(snaps / x[0]).stat().st_mtime))
        rev, name, _ = found[0]
        r = repos.setdefault(repo, {"revisions": [], "files": {}, "links": {}})
        if rev not in r["revisions"]:
            r["revisions"].append(rev)
        r["files"][name] = blob
        r["links"].setdefault(name, []).append(rel)
    return {"kind": "gguf", "path": str(p), "repos": repos, "unknown": unknown}


def _hub_files(info) -> dict[str, tuple[str | None, int]]:
    """{repository path: (hash, bytes)} of a model_info with the file metadata: the sha256 of a file in Git LFS,
    else the Git blob id."""
    out = {}
    for s in info.siblings or []:
        lfs = getattr(s, "lfs", None)
        sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        out[s.rfilename] = (sha or getattr(s, "blob_id", None), int(s.size or (lfs or {}).get("size", 0) or 0))
    return out


def _item(name: str, hub: dict) -> dict:
    """A file to fetch: {"file", "bytes", "hash"} from the newest revision's file metadata hub (_hub_files)."""
    return {"file": name, "bytes": hub[name][1], "hash": hub[name][0]}


def check(path: str | Path, endpoint: str | None = None, token: str | None = None,
          cache: Path | None = None) -> dict:
    """Compare a model folder with the newest revision of its repositories (see the module text). Raises NoSource
    when the panel does not know the folder's source. Returns {"path", "kind", "state": "current", "update" or
    "incomplete", "repos": [{"repo", "local": [revisions], "hub": revision, "whole", "same", "changed": [{"file",
    "bytes", "hash"}], "added": [...], "gone": [file names], "note": why the files of the folder stand for the file
    list of its revision, or None}], "files": changed and added files, "bytes": their bytes, "missing": the files
    that the folder names and does not have, "unknown"}."""
    from huggingface_hub import HfApi

    src = source(path, cache)
    if src is None or not src["repos"]:
        raise NoSource("the panel does not know the Hub repository of this folder: it checks folders of the Hugging "
                       "Face cache and GGUF folders that it made")
    missing = incomplete_files(Path(path))
    api = HfApi(endpoint=endpoint or None, token=token or None)
    out = []
    for repo, local in src["repos"].items():
        info = api.model_info(repo, files_metadata=True)
        hub = _hub_files(info)
        sha = getattr(info, "sha", None)
        changed, gone, same = [], [], 0
        for name, blob in sorted(local["files"].items()):
            if name not in hub:
                gone.append(name)
            elif hub[name][0] != blob:
                changed.append(_item(name, hub))
            else:
                same += 1
        whole, added, note = False, [], None
        if src["kind"] == "snapshot" and sha not in local["revisions"]:
            rev = local["revisions"][0]
            try:
                old = {s.rfilename for s in api.model_info(repo, revision=rev).siblings or []}
            except Exception as e:
                old = set(local["files"])
                note = (f"the download source does not give the file list of revision {rev[:7]} ({hub_error(e)}), so "
                        f"the files of this folder stand for it: every file of the newest revision that the folder "
                        f"does not have is added")
            whole = old == set(local["files"])
            if whole:
                added = [_item(n, hub) for n in sorted(hub) if n not in old]
        out.append({"repo": repo, "local": list(local["revisions"]), "hub": sha, "whole": whole, "same": same,
                    "changed": changed, "added": added, "gone": gone, "note": note})
    files = sum(len(r["changed"]) + len(r["added"]) for r in out)
    state = "incomplete" if missing else "update" if files else "current"
    return {"path": str(path), "kind": src["kind"], "state": state, "repos": out, "files": files,
            "bytes": sum(f["bytes"] for r in out for f in r["changed"] + r["added"]), "missing": missing,
            "unknown": src["unknown"]}


def file_hash(path: Path, like: str) -> str:
    """The hash of a file in the form of the hash like: the sha256 (64 hex digits: a file in Git LFS) or the Git
    blob id (40 hex digits: the sha1 of "blob SIZE\\0" and the content)."""
    if len(like) == 40:
        h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    else:
        h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(got: Path, f: dict, repo: str) -> None:
    """Raise ValueError unless the downloaded file got has the size and the hash of f (an item of the check)."""
    if not f.get("hash"):
        raise ValueError(f"the download source gives no hash of {repo}/{f['file']}, so the update cannot check it")
    size = got.stat().st_size
    if f.get("bytes") and size != f["bytes"]:
        raise ValueError(f"{repo}/{f['file']}: the download has {size} bytes, the download source lists {f['bytes']}")
    if file_hash(got, f["hash"]) != f["hash"]:
        raise ValueError(f"{repo}/{f['file']}: the hash of the download is not the hash that the download source "
                         f"lists ({f['hash'][:12]})")


def _link(pointer: Path, blob: Path, relative: bool = True) -> None:
    """A link from pointer to blob (relative, as huggingface_hub makes snapshot entries, or absolute, as the panel
    makes the links of a GGUF folder). An existing pointer changes in one step (a rename over it)."""
    pointer.parent.mkdir(parents=True, exist_ok=True)
    tmp = pointer.with_name(f".{pointer.name}.{os.getpid()}.new")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    tmp.symlink_to(os.path.relpath(blob, pointer.parent) if relative else os.path.realpath(blob))
    os.replace(tmp, pointer)


def _folder_links(dirs) -> set[Path]:
    """The resolved targets of the links in the model folders that the Models page lists from dirs (the panel's
    own model folder and the added folders: each folder and the folders in it, one level, as models.scan)."""
    out: set[Path] = set()
    for d in dirs or ():
        base = Path(d).expanduser()
        if not base.is_dir():
            continue
        for folder in [base, *(c for c in base.iterdir() if c.is_dir())]:
            for f in folder.iterdir():
                if f.is_symlink():
                    out.add(Path(os.path.realpath(f)))
                elif f.is_dir() and folder != base:
                    out.update(Path(os.path.realpath(x)) for x in f.rglob("*") if x.is_symlink())
    return out


def stage_dir(cache: Path, repo: str) -> Path:
    """The staging folder of an update of repository OWNER/NAME (STAGING)."""
    return _repo_dir(cache, repo) / STAGING


def _clear(folder: Path) -> None:
    """Remove a staging folder (STAGING) of the cache and everything in it."""
    if folder.name != STAGING or not folder.is_dir() or folder.is_symlink():
        return
    for root, dirs, files in os.walk(folder, topdown=False):
        for name in files:
            os.unlink(os.path.join(root, name))
        for name in dirs:
            d = os.path.join(root, name)
            os.unlink(d) if os.path.islink(d) else os.rmdir(d)
    folder.rmdir()


def _download(cache: Path, r: dict, items: list[dict], endpoint, token) -> dict[str, Path]:
    """Download items (of the check r) at the newest revision into the staging folder of r's repository, check each
    one (_verify) and move it into the cache's blobs as huggingface_hub names it (by its hash). Returns {repository
    path: blob}. A blob that the cache already has stays as it is."""
    from huggingface_hub import hf_hub_download

    repo, sha = r["repo"], r["hub"]
    blobs = _repo_dir(cache, repo) / "blobs"
    got = {}
    for f in items:
        staged = Path(os.path.realpath(hf_hub_download(repo, f["file"], revision=sha,
                                                       cache_dir=stage_dir(cache, repo) / "cache",
                                                       endpoint=endpoint or None, token=token or None)))
        _verify(staged, f, repo)
        blob = blobs / f["hash"]
        if not blob.is_file():
            blobs.mkdir(parents=True, exist_ok=True)
            os.replace(staged, blob)
        got[f["file"]] = blob
    return got


def _renameat2_exchange(a: Path, b: Path) -> bool:
    """Swap the folders a and b in one step (Linux renameat2 with RENAME_EXCHANGE); False where the system or the
    file system does not have it."""
    try:
        fn = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return False
    at_cwd, exchange = -100, 2
    if fn(at_cwd, os.fsencode(a), at_cwd, os.fsencode(b), exchange) == 0:
        return True
    code = ctypes.get_errno()
    if code in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        return False
    raise OSError(code, os.strerror(code), str(b))


def _publish(staged: Path, target: Path) -> None:
    """Make the staged snapshot folder the snapshot folder target in one step: a rename. When target exists (a
    folder of an interrupted download of that revision), the entries of target that staged does not have move into
    staged first, the two folders swap in one step (two renames where the system cannot swap), and the old folder
    goes."""
    if not target.exists():
        os.rename(staged, target)
        return
    for f in sorted(target.rglob("*")):
        rel = f.relative_to(target)
        if (f.is_symlink() or f.is_file()) and not ((staged / rel).is_symlink() or (staged / rel).exists()):
            if f.is_symlink() and f.exists():
                _link(staged / rel, Path(os.path.realpath(f)))
            elif not f.is_symlink():
                (staged / rel).parent.mkdir(parents=True, exist_ok=True)
                os.rename(f, staged / rel)
    if not _renameat2_exchange(staged, target):
        aside = staged.with_name(staged.name + ".old")
        os.rename(target, aside)
        os.rename(staged, target)
        staged = aside
    for root, dirs, files in os.walk(staged, topdown=False):
        for name in files:
            os.unlink(os.path.join(root, name))
        for name in dirs:
            d = os.path.join(root, name)
            os.unlink(d) if os.path.islink(d) else os.rmdir(d)
    staged.rmdir()


def _snapshot(cache: Path, r: dict, local: dict, got: dict, endpoint, token) -> Path:
    """Make the new snapshot folder of the check r in the staging folder: the files of the old folder (same and gone
    files with their blobs) and the fetched files got. A file that the new folder names and does not have
    (models.incomplete_files) is fetched from the newest revision too; raises ValueError when the newest revision
    does not have it. Returns the folder."""
    from huggingface_hub import HfApi

    repo_dir = _repo_dir(cache, r["repo"])
    staged = stage_dir(cache, r["repo"]) / r["hub"]
    entries = {name: repo_dir / "blobs" / blob for name, blob in local["files"].items()}
    entries.update(got)
    for name, blob in entries.items():
        _link(staged / name, blob)
    lacking = incomplete_files(staged)
    if lacking:
        hub = _hub_files(HfApi(endpoint=endpoint or None, token=token or None).model_info(
            r["repo"], revision=r["hub"], files_metadata=True))
        absent = [n for n in lacking if n not in hub]
        if absent:
            raise ValueError(f"the new revision {r['hub'][:7]} of {r['repo']} names files that it does not have: "
                             f"{', '.join(absent[:5])}")
        for name, blob in _download(cache, r, [_item(n, hub) for n in lacking], endpoint, token).items():
            _link(staged / name, blob)
            got[name] = blob
        lacking = incomplete_files(staged)
        if lacking:
            raise ValueError(f"the new snapshot of {r['repo']} lacks {', '.join(lacking[:5])}")
    return staged


def fetch(path: str | Path, result: dict, endpoint: str | None = None, token: str | None = None,
          link_dirs=(), cache: Path | None = None, blocked=None) -> dict:
    """Download the changed and added files of result (a check of path) and bring the folder to the new revision
    (see the module text). link_dirs: the folders whose model folders' links keep old blobs in the cache (the
    panel's own model folder and the added folders). blocked: a function that gives why the folder must not change
    now (the panel's engine that starts), or None; it runs once the guard is held and again before the folder
    changes. Raises inuse.InUse when the guard refuses. Returns {"path": the model folder after the update (a new
    snapshot folder for a snapshot), "fetched": the repository paths, "removed": the old blobs that left the cache,
    "kept": why the old revision stays, or None}."""
    cache = cache or hub_cache()
    p = Path(path)
    if result.get("missing"):
        raise ValueError(f"the folder lacks files that it names ({', '.join(result['missing'][:3])}): download the "
                         f"model again")
    src = source(p, cache)
    if src is None:
        raise NoSource("the panel does not know the Hub repository of this folder")
    work = [r for r in result["repos"] if r["changed"] or r["added"]]
    for r in work:
        if not r["hub"]:
            raise ValueError(f"the download source does not give the revision of {r['repo']}")
    fetched, removed, kept = [], [], None
    new_path = p
    with inuse.hold_update([r["repo"] for r in work], cache):
        why = blocked() if blocked else None
        if why:
            raise inuse.InUse(why)
        try:
            got, staged = {}, {}
            for r in work:
                _clear(stage_dir(cache, r["repo"]))
                got[r["repo"]] = _download(cache, r, r["changed"] + r["added"], endpoint, token)
                if src["kind"] == "snapshot":
                    staged[r["repo"]] = _snapshot(cache, r, src["repos"][r["repo"]], got[r["repo"]], endpoint, token)
            why = blocked() if blocked else None
            if why:
                raise inuse.InUse(why)
            for r in work:
                repo, sha = r["repo"], r["hub"]
                repo_dir = _repo_dir(cache, repo)
                local = src["repos"][repo]
                fetched += list(got[repo])
                if src["kind"] == "snapshot":
                    new_path = repo_dir / "snapshots" / sha
                    new_path.parent.mkdir(parents=True, exist_ok=True)
                    _publish(staged[repo], new_path)
                    _write_ref(repo_dir, local["revisions"], sha)
                    kept, gone_blobs = _drop_revision(cache, repo_dir, local["revisions"][0], link_dirs)
                    removed += gone_blobs
                else:
                    old = {repo_dir / "blobs" / local["files"][name] for name in got[repo] if name in local["files"]}
                    for name, blob in got[repo].items():
                        _link(repo_dir / "snapshots" / sha / name, blob)
                        for rel in local["links"].get(name, []):
                            _link(p / rel, blob, relative=False)
                    _write_ref(repo_dir, local["revisions"], sha)
                    removed += _drop_blobs(cache, repo_dir, old - set(got[repo].values()), link_dirs)
        finally:
            for r in work:
                _clear(stage_dir(cache, r["repo"]))
    return {"path": str(new_path), "fetched": fetched, "removed": [str(b) for b in removed], "kept": kept}


def _write_ref(repo_dir: Path, old_revisions: list[str], sha: str) -> None:
    """Point refs/main to sha when it named one of the old revisions or does not exist (as a download of main
    does)."""
    ref = repo_dir / "refs" / "main"
    try:
        now = ref.read_text().strip()
    except OSError:
        now = None
    if now is None or now in old_revisions:
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(sha)


def _drop_revision(cache: Path, repo_dir: Path, revision: str, link_dirs) -> tuple[str | None, list]:
    """Remove an old revision of a cache repository with huggingface_hub's delete strategy, unless a panel folder
    links to one of the blobs that it would delete or it would touch another repository. Returns (why the revision
    stays or None, the deleted blobs)."""
    from huggingface_hub import scan_cache_dir

    info = next((x for x in scan_cache_dir(cache).repos if Path(x.repo_path).resolve() == repo_dir.resolve()), None)
    if info is None or revision not in {x.commit_hash for x in info.revisions}:
        return None, []
    strategy = scan_cache_dir(cache).delete_revisions(revision)
    paths = [*strategy.blobs, *strategy.refs, *strategy.repos, *strategy.snapshots]
    if not all(Path(x).resolve() == repo_dir.resolve() or repo_dir.resolve() in Path(x).resolve().parents
               for x in paths):
        return "the old revision shares a commit with another repository of the Hugging Face cache", []
    if {Path(b).resolve() for b in strategy.blobs} & _folder_links(link_dirs):
        return "a model folder of the Models page links to files of the old revision, so it stays in the cache", []
    blobs = sorted(Path(b) for b in strategy.blobs)
    strategy.execute()
    return None, blobs


def _drop_blobs(cache: Path, repo_dir: Path, blobs: set[Path], link_dirs) -> list[Path]:
    """Delete the old blobs that no model folder of link_dirs links to and no listed snapshot (models.is_checkpoint)
    uses, with the snapshot entries that point to them; remove the snapshot folders that are left empty."""
    used = _folder_links(link_dirs)
    entries = _entries(repo_dir)
    out = []
    for blob in sorted(b.resolve() for b in blobs):
        if blob in used or not blob.is_file():
            continue
        pointing = [e for _, _, e in entries if Path(os.path.realpath(e)) == blob]
        snaps = {repo_dir / "snapshots" / Path(e).relative_to(repo_dir / "snapshots").parts[0] for e in pointing}
        if any(is_checkpoint(s) for s in snaps):
            continue
        for e in pointing:
            e.unlink(missing_ok=True)
        blob.unlink(missing_ok=True)
        out.append(blob)
    for snap in (repo_dir / "snapshots").iterdir() if (repo_dir / "snapshots").is_dir() else ():
        for d in sorted((x for x in snap.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
            if not any(d.iterdir()):
                d.rmdir()
        if not any(snap.iterdir()):
            snap.rmdir()
    return out


def source_repo(path: str | Path, cache: Path | None = None) -> str | None:
    """The repository of a model folder whose source the panel knows, without a Hub request or a read of a model
    file: the repository of a cache snapshot, the GGUF repository of a panel GGUF folder (its GGUF_SOURCE file);
    else None."""
    p = Path(path)
    snap = _snapshot_of(p, cache or hub_cache())
    if snap is not None:
        return snap[0]
    src = gguf_source(p)
    return src[0] if src else None
