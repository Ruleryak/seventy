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
repository); a GGUF folder holds one variant, so it gets no added files.

fetch downloads the changed and added files and nothing else:

- a snapshot: the newest revision becomes a snapshot of the cache whose other files are links to the blobs that the
  cache already has. The old revision then leaves the cache with the blobs that only it uses (huggingface_hub's
  delete strategy), unless a model folder of the Models page links to one of these blobs: then the old revision
  stays;
- a panel GGUF folder: each link of a changed file points to the new file. An old blob that no model folder of the
  Models page links to and that no snapshot that the Models page lists (models.is_checkpoint) uses leaves the
  cache, with the entries of old revisions that point to it.

A gone file stays as it is.
"""

from __future__ import annotations

import os
from pathlib import Path

from .models import GGUF_SOURCE, gguf_source, hub_cache, is_checkpoint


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


def check(path: str | Path, endpoint: str | None = None, token: str | None = None,
          cache: Path | None = None) -> dict:
    """Compare a model folder with the newest revision of its repositories (see the module text). Raises NoSource
    when the panel does not know the folder's source. Returns {"path", "kind", "state": "current" or "update",
    "repos": [{"repo", "local": [revisions], "hub": revision, "whole", "same", "changed": [{"file", "bytes"}],
    "added": [...], "gone": [file names]}], "files": changed and added files, "bytes": their bytes, "unknown"}."""
    from huggingface_hub import HfApi

    src = source(path, cache)
    if src is None or not src["repos"]:
        raise NoSource("the panel does not know the Hub repository of this folder: it checks folders of the Hugging "
                       "Face cache and GGUF folders that it made")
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
                changed.append({"file": name, "bytes": hub[name][1]})
            else:
                same += 1
        whole = False
        added = []
        if src["kind"] == "snapshot" and sha not in local["revisions"]:
            try:
                old = {s.rfilename for s in api.model_info(repo, revision=local["revisions"][0]).siblings or []}
            except Exception:
                old = None
            whole = old is not None and old == set(local["files"])
            if whole:
                added = [{"file": n, "bytes": hub[n][1]} for n in sorted(hub) if n not in old]
        out.append({"repo": repo, "local": list(local["revisions"]), "hub": sha, "whole": whole, "same": same,
                    "changed": changed, "added": added, "gone": gone})
    files = sum(len(r["changed"]) + len(r["added"]) for r in out)
    return {"path": str(path), "kind": src["kind"], "state": "update" if files else "current", "repos": out,
            "files": files, "bytes": sum(f["bytes"] for r in out for f in r["changed"] + r["added"]),
            "unknown": src["unknown"]}


def _link(pointer: Path, blob: Path) -> None:
    """A relative link from a snapshot entry to its blob, as huggingface_hub makes it."""
    pointer.parent.mkdir(parents=True, exist_ok=True)
    if pointer.is_symlink() or pointer.exists():
        pointer.unlink()
    pointer.symlink_to(os.path.relpath(blob, pointer.parent))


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


def fetch(path: str | Path, result: dict, endpoint: str | None = None, token: str | None = None,
          link_dirs=(), cache: Path | None = None) -> dict:
    """Download the changed and added files of result (a check of path) and bring the folder to the new revision
    (see the module text). link_dirs: the folders whose model folders' links keep old blobs in the cache (the
    panel's own model folder and the added folders). Returns {"path": the model folder after the update (a new
    snapshot folder for a snapshot), "fetched": the repository paths, "removed": the old blobs that left the cache,
    "kept": why the old revision stays, or None}."""
    from huggingface_hub import hf_hub_download

    cache = cache or hub_cache()
    p = Path(path)
    src = source(p, cache)
    if src is None:
        raise NoSource("the panel does not know the Hub repository of this folder")
    fetched, removed, kept = [], [], None
    new_path = p
    for r in result["repos"]:
        repo, sha = r["repo"], r["hub"]
        todo = [f["file"] for f in r["changed"] + r["added"]]
        if not todo:
            continue
        if not sha:
            raise ValueError(f"the download source does not give the revision of {repo}")
        repo_dir = _repo_dir(cache, repo)
        local = src["repos"][repo]
        got = {}
        for name in todo:
            got[name] = Path(os.path.realpath(hf_hub_download(repo, name, revision=sha, endpoint=endpoint or None,
                                                              token=token or None)))
            fetched.append(name)
        if src["kind"] == "snapshot":
            snap = repo_dir / "snapshots" / sha
            for name, blob in local["files"].items():
                if name not in got and name not in r["gone"]:
                    _link(snap / name, repo_dir / "blobs" / blob)
            _write_ref(repo_dir, local["revisions"], sha)
            new_path = snap
            kept, gone_blobs = _drop_revision(cache, repo_dir, local["revisions"][0], link_dirs)
            removed += gone_blobs
        else:
            old = {name: repo_dir / "blobs" / local["files"][name] for name in got}
            for name, blob in got.items():
                for rel in local["links"].get(name, []):
                    _link(p / rel, blob)
            _write_ref(repo_dir, local["revisions"], sha)
            removed += _drop_blobs(cache, repo_dir, set(old.values()) - set(got.values()), link_dirs)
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
