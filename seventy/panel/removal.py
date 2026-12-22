"""Removing a model from this machine (the Installed tab of the Models page). No PyTorch.

plan tells, before anything changes, what a removal does: which files go, how much disk it frees, and why it is
refused when it is. execute does it. Three kinds of folders:

- A snapshot in the Hugging Face cache: the whole repository leaves the cache through huggingface_hub
  (scan_cache_dir, delete_revisions), so that the cache stays consistent and blobs that other revisions share are
  counted once.
- A GGUF model folder that the panel made (models.GGUF_SOURCE): its folder of links goes, and so do the files of
  its GGUF repository in the Hugging Face cache that no other folder of the panel links to. Files of other
  repositories (the base model's configuration and tokenizer, an MTP file of another repository) stay.
- A model folder that the user added, or a model folder in one (one level, as models.scan lists them): "unlist"
  takes the added folder off the page and deletes nothing; "delete" deletes a model folder in an added folder
  (links in it are removed, their targets stay). An added folder itself, a folder above an added folder, the
  panel's own model folder, the Hugging Face cache and models.folder_refusal's folders are never deleted, and
  neither is a folder that does not hold a model by the rule of the Models page (models.is_checkpoint).

A removal is refused while the model or drafter is in use: by the engine that runs, by the saved start settings
(which the panel starts again after a crash or when it starts), or by a download that runs.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from .models import GGUF_SOURCE, folder_refusal, gguf_source, hub_cache, is_checkpoint


def _size(path: Path) -> int:
    """The bytes of the regular files under path (links are not followed)."""
    if path.is_symlink() or path.is_file():
        return 0 if path.is_symlink() else path.stat().st_size
    total = 0
    for root, dirs, files in os.walk(path):
        for name in files:
            f = Path(root) / name
            if not f.is_symlink():
                total += f.stat().st_size
    return total


def _cache_repo_dir(path: Path, cache: Path) -> Path | None:
    """The models--ORG--NAME folder of the Hugging Face cache that holds path, or None."""
    try:
        rel = path.resolve().relative_to(cache.resolve())
    except ValueError:
        return None
    return cache.resolve() / rel.parts[0] if rel.parts and rel.parts[0].startswith("models--") else None


def _repo_id(repo_dir: Path) -> str:
    return repo_dir.name[len("models--"):].replace("--", "/")


def _links(folder: Path) -> dict[str, Path]:
    """The links of a panel GGUF folder: name -> resolved target."""
    out = {}
    for f in folder.rglob("*"):
        if f.is_symlink():
            out[str(f.relative_to(folder))] = Path(os.path.realpath(f))
    return out


def _snapshot_entries(repo_dir: Path) -> list[tuple[Path, Path]]:
    """(snapshot entry, resolved blob) of every file of every revision of a cache repository."""
    out = []
    snaps = repo_dir / "snapshots"
    for f in snaps.rglob("*") if snaps.is_dir() else ():
        if f.is_symlink() or f.is_file():
            out.append((f, Path(os.path.realpath(f))))
    return out


def in_use(path: str, users: list[tuple[str, str]]) -> str | None:
    """Why the model or drafter at path cannot go, from users ((model or drafter path, the reason)): the reason of
    the first user whose path is the same folder or a folder of the same cache repository; None when nobody uses
    it."""
    target = Path(path).resolve()
    cache = hub_cache()
    repo = _cache_repo_dir(target, cache)
    for used, who in users:
        if not used or used == "mtp":
            continue
        u = Path(used).resolve()
        if u == target or (repo is not None and _cache_repo_dir(u, cache) == repo):
            return who
    return None


def plan(path: str, panel_models: Path, added: list[str], users: list[tuple[str, str]] = (),
         downloading: list[str] = ()) -> dict:
    """What a removal of the model or drafter folder at path does (added: the added folders; one that
    models.folder_refusal refuses, saved by an earlier version, does not count). kind: "cache", "gguf" or "folder";
    actions: the removals offered ("delete" and, for a folder of an added folder, "unlist"); bytes: the disk space
    that delete frees; delete: the paths that delete removes; keep: what stays (files that other models use);
    unlist: the added folder that unlist takes off the page and the number of models in it; delete_blocked (kind
    "folder"): why delete is not offered, or None; blocked: why nothing may be removed now, or None."""
    p = Path(path)
    out = {"path": str(p), "kind": None, "actions": [], "bytes": 0, "delete": [], "keep": [], "unlist": None,
           "blocked": None, "delete_blocked": None, "repo": None, "revisions": []}
    added = [d for d in added if not folder_refusal(d)]
    if not p.is_dir():
        out["blocked"] = "there is no model folder at this path"
        return out
    cache = hub_cache()
    repo_dir = _cache_repo_dir(p, cache)
    if repo_dir is not None:
        from huggingface_hub import scan_cache_dir

        info = next((r for r in scan_cache_dir(cache).repos if Path(r.repo_path).resolve() == repo_dir), None)
        if info is None:
            out["blocked"] = "the Hugging Face cache does not list this repository"
            return out
        hashes = [r.commit_hash for r in info.revisions]
        strategy = scan_cache_dir(cache).delete_revisions(*hashes)
        out.update(kind="cache", repo=info.repo_id, revisions=sorted(hashes), bytes=strategy.expected_freed_size,
                   delete=[str(repo_dir)], actions=["delete"])
        if not _inside(strategy, repo_dir):
            out["blocked"] = ("another repository of the Hugging Face cache has a revision of the same commit; remove "
                              "this one with the hf cache command")
        elif _holds_added(repo_dir, added):
            out["blocked"] = ("a folder added on the Models page is in this repository of the Hugging Face cache; "
                              "remove that folder from the list first")
    elif (p / GGUF_SOURCE).is_file() and p.resolve().parent == panel_models.resolve():
        source = gguf_source(p)
        repo = source[0] if source else None
        doomed, keep = _gguf_doomed(p, panel_models, cache, repo)
        out.update(kind="gguf", repo=repo, actions=["delete"], delete=[str(p)] + [str(b) for b in doomed["blobs"]],
                   bytes=_size(p) + sum(b.stat().st_size for b in doomed["blobs"]), keep=keep)
        if _holds_added(p, added):
            out["blocked"] = "this folder is a folder added on the Models page; remove it from the list first"
    else:
        roots = [(d, Path(d).expanduser().resolve()) for d in added]
        own = next((d for d, r in roots if p.resolve() == r), None)
        parent = next((d for d, r in roots if p.parent.resolve() == r and not is_checkpoint(r)), None)
        if own is None and parent is None:
            inside = any(r in p.resolve().parents for _, r in roots)
            out["blocked"] = (
                "the Models page does not list this folder: it lists the model folders of an added folder and of the "
                "folders in it, one level deep" if inside else
                "this folder is neither in the Hugging Face cache nor in a folder added on the Models page")
            return out
        if not is_checkpoint(p):
            out["blocked"] = ("this folder holds no model (config.json, or a configuration that a model family reads); "
                              "the panel removes model folders only")
            return out
        folder = own if own is not None else parent
        out.update(kind="folder", actions=["unlist"],
                   unlist={"folder": folder, "models": _count_models(Path(folder).expanduser())})
        out["delete_blocked"] = _delete_refusal(p, own is not None, added, panel_models, cache)
        if out["delete_blocked"] is None:
            out.update(actions=["delete", "unlist"], bytes=_size(p), delete=[str(p)])
            links = sum(1 for f in p.rglob("*") if f.is_symlink())
            if links:
                out["keep"].append(f"the targets of {links} link{'s' if links > 1 else ''} in the folder")
    why = in_use(str(p), users)
    if why:
        out["blocked"] = why
    if out["repo"] and out["repo"] in downloading:
        out["blocked"] = f"a download of {out['repo']} runs"
    return out


def _holds_added(folder: Path, added: list[str]) -> bool:
    """Whether folder is an added folder or a folder above one."""
    target = folder.resolve()
    return any(target == r or target in r.parents for r in (Path(d).expanduser().resolve() for d in added))


def _delete_refusal(p: Path, own: bool, added: list[str], panel_models: Path, cache: Path) -> str | None:
    """Why delete is not offered for the model folder p of an added folder (own: p is the added folder itself), or
    None."""
    target = p.resolve()
    if own:
        return ("this is a folder that you added; the panel does not delete added folders: remove it from the list, "
                "then delete it outside the panel")
    if p.is_symlink():
        return "this model folder is a link; delete its target outside the panel"
    if _holds_added(p, added):
        return "another added folder is in this folder"
    for kept in (panel_models, cache):
        k = kept.resolve()
        if target == k or target in k.parents:
            return "this folder holds the panel's models or the Hugging Face cache"
    return folder_refusal(target)


def _inside(strategy, repo_dir: Path) -> bool:
    """Whether every path that a huggingface_hub delete strategy removes is inside repo_dir."""
    paths = [*strategy.blobs, *strategy.refs, *strategy.repos, *strategy.snapshots]
    return all(Path(x).resolve() == repo_dir or repo_dir in Path(x).resolve().parents for x in paths)


def _count_models(folder: Path) -> int:
    if is_checkpoint(folder):
        return 1
    return sum(1 for c in folder.iterdir() if c.is_dir() and is_checkpoint(c)) if folder.is_dir() else 0


def _gguf_doomed(folder: Path, panel_models: Path, cache: Path, repo: str | None) -> tuple[dict, list[str]]:
    """The cache blobs of a panel GGUF folder's own repository that go with it (none that another panel folder links
    to, none that a file outside the folder's links points to), and the list of what stays."""
    mine = _links(folder)
    others: set[Path] = set()
    for f in panel_models.iterdir() if panel_models.is_dir() else ():
        if f.is_dir() and f.resolve() != folder.resolve():
            others.update(_links(f).values())
    repo_dir = cache.resolve() / ("models--" + repo.replace("/", "--")) if repo else None
    blobs, keep = [], []
    entries = _snapshot_entries(repo_dir) if repo_dir is not None and repo_dir.is_dir() else []
    names = {Path(n).name for n in mine}
    kept_repos: dict[str, int] = {}
    for name, target in mine.items():
        if repo_dir is None or repo_dir not in target.parents:
            r = _cache_repo_dir(target, cache)
            label = _repo_id(r) if r is not None else str(target.parent)
            kept_repos[label] = kept_repos.get(label, 0) + 1
            continue
        if target in others:
            keep.append(f"{name} (another folder of the panel links to it)")
            continue
        pointing = [e for e, b in entries if b == target]
        if any(e.name not in names for e in pointing):
            keep.append(f"{name} (another file of {repo} is the same blob)")
            continue
        if target.is_file() and target not in blobs:
            blobs.append(target)
    for label, n in kept_repos.items():
        keep.append(f"{n} file{'s' if n > 1 else ''} of {label}")
    return {"blobs": blobs, "entries": [e for e, b in entries if b in blobs], "repo_dir": repo_dir}, keep


def execute(path: str, action: str, panel_models: Path, added: list[str], users: list[tuple[str, str]] = (),
            downloading: list[str] = ()) -> dict:
    """Do the removal that plan describes (action "delete" or "unlist"). Returns the plan with "done" and, for
    unlist, "model_dirs": the added folders that stay. Raises PermissionError when the removal is blocked and
    ValueError when the action is not offered."""
    out = plan(path, panel_models, added, users, downloading)
    if out["blocked"]:
        raise PermissionError(out["blocked"])
    if action not in out["actions"]:
        raise ValueError(f"this folder offers {' or '.join(out['actions']) or 'no removal'}, not {action}")
    p = Path(path)
    if action == "unlist":
        folder = out["unlist"]["folder"]
        out["model_dirs"] = [d for d in added if d != folder]
    elif out["kind"] == "cache":
        from huggingface_hub import scan_cache_dir

        strategy = scan_cache_dir(hub_cache()).delete_revisions(*out["revisions"])
        if not _inside(strategy, Path(out["delete"][0])):
            raise PermissionError("the removal would touch another repository of the Hugging Face cache")
        strategy.execute()
    elif out["kind"] == "gguf":
        doomed, _ = _gguf_doomed(p, panel_models, hub_cache(), out["repo"])
        shutil.rmtree(p)
        for entry in doomed["entries"]:
            entry.unlink(missing_ok=True)
        for blob in doomed["blobs"]:
            blob.unlink(missing_ok=True)
        repo_dir = doomed["repo_dir"]
        if repo_dir is not None and repo_dir.is_dir() and not _snapshot_entries(repo_dir):
            shutil.rmtree(repo_dir)
    else:
        shutil.rmtree(p)
    out["done"] = True
    return out
