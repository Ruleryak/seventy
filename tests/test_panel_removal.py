"""Removing a model on the Installed tab (seventy/panel/removal.py): a repository of the Hugging Face cache (through
huggingface_hub, blobs that revisions share counted once), a GGUF folder that the panel made (its own files go, files
that other folders use stay), an added folder (unlist or delete), and the refusals while a model is in use."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from seventy.panel import hardware, removal

REV1, REV2, REV3 = "a" * 40, "b" * 40, "c" * 40
LOCAL = "http://127.0.0.1:8270"
"""The base URL of the panel test clients: the panel without a token answers requests to this machine only."""


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache."""
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


def cache_repo(cache: Path, repo: str, revisions: dict[str, dict[str, bytes]]) -> Path:
    """A repository in the Hugging Face cache layout: one blob per content, snapshot files linked to the blobs."""
    d = cache / ("models--" + repo.replace("/", "--"))
    (d / "blobs").mkdir(parents=True)
    (d / "refs").mkdir()
    for rev, files in revisions.items():
        snap = d / "snapshots" / rev
        snap.mkdir(parents=True)
        for name, data in files.items():
            blob = d / "blobs" / hashlib.sha256(data).hexdigest()
            if not blob.exists():
                blob.write_bytes(data)
            (snap / name).symlink_to(os.path.relpath(blob, snap))
    (d / "refs" / "main").write_text(list(revisions)[-1])
    return d


def test_a_cache_repository_goes_whole_and_the_other_repository_stays(cache, tmp_path):
    """The plan of a snapshot counts every revision of its repository and a blob that two revisions share once;
    the removal deletes that repository only, also when another repository has a revision of the same commit."""
    config = json.dumps({"architectures": ["X"]}).encode()
    a = cache_repo(cache, "org/a", {REV1: {"config.json": config, "w.safetensors": b"A" * 1000},
                                    REV2: {"config.json": config, "w.safetensors": b"B" * 2000}})
    b = cache_repo(cache, "org/b", {REV3: {"config.json": config, "w.safetensors": b"C" * 500}})
    snap = a / "snapshots" / REV2
    p = removal.plan(str(snap), tmp_path / "models", [])
    assert p["kind"] == "cache" and p["repo"] == "org/a" and p["revisions"] == [REV1, REV2]
    assert p["bytes"] == len(config) + 1000 + 2000 and p["actions"] == ["delete"] and not p["blocked"]
    removal.execute(str(snap), "delete", tmp_path / "models", [])
    assert not a.exists()
    assert (b / "snapshots" / REV3 / "w.safetensors").read_bytes() == b"C" * 500
    c = cache_repo(cache, "org/c", {REV3: {"config.json": b"{}"}})
    plan = removal.plan(str(c / "snapshots" / REV3), tmp_path / "models", [])
    if not plan["blocked"]:
        removal.execute(str(c / "snapshots" / REV3), "delete", tmp_path / "models", [])
    assert (b / "snapshots" / REV3 / "w.safetensors").read_bytes() == b"C" * 500


def test_a_model_in_use_or_in_a_download_is_not_removed(cache, tmp_path):
    """Another revision of the same repository in use blocks the removal with its reason; so does a download of the
    repository; nothing is deleted."""
    a = cache_repo(cache, "org/a", {REV1: {"config.json": b"{}"}, REV2: {"config.json": b"{}", "w": b"x"}})
    users = [(str(a / "snapshots" / REV1), "the saved start settings use this model")]
    p = removal.plan(str(a / "snapshots" / REV2), tmp_path, [], users)
    assert p["blocked"] == "the saved start settings use this model"
    with pytest.raises(PermissionError):
        removal.execute(str(a / "snapshots" / REV2), "delete", tmp_path, [], users)
    assert removal.plan(str(a / "snapshots" / REV2), tmp_path, [], [], ["org/a"])["blocked"].startswith("a download")
    assert a.exists()
    assert removal.in_use(str(a / "snapshots" / REV2), [("mtp", "x"), (None, "y")]) is None


def gguf_folder(panel: Path, name: str, links: dict[str, Path], source: str) -> Path:
    f = panel / name
    f.mkdir(parents=True)
    (f / ".seventy-source").write_text(source)
    for n, target in links.items():
        (f / n).symlink_to(target.resolve())
    return f


def test_a_gguf_folder_takes_only_its_own_files(cache, tmp_path):
    """Deleting a GGUF variant removes its link folder, its variant file in the cache and that file's snapshot
    entry; the projector file and the base model's files that the other variant links to stay. Deleting the last
    variant removes the GGUF repository and the base model's files (a part of the GGUF builds only)."""
    files = {"m-Q4.gguf": b"4" * 400, "m-Q8.gguf": b"8" * 800, "mmproj-F16.gguf": b"p" * 50}
    g = cache_repo(cache, "org/m-GGUF", {REV1: files})
    base = cache_repo(cache, "org/m", {REV1: {"config.json": b"{}", "tokenizer.json": b"[]"}})
    panel = tmp_path / "models"
    gs, bs = g / "snapshots" / REV1, base / "snapshots" / REV1
    shared = {"mmproj-F16.gguf": gs / "mmproj-F16.gguf", "config.json": bs / "config.json",
              "tokenizer.json": bs / "tokenizer.json"}
    q4 = gguf_folder(panel, "m-GGUF-Q4", {"m-Q4.gguf": gs / "m-Q4.gguf", **shared}, "org/m-GGUF\nQ4\n")
    q8 = gguf_folder(panel, "m-GGUF-Q8", {"m-Q8.gguf": gs / "m-Q8.gguf", **shared}, "org/m-GGUF\nQ8\n")
    p = removal.plan(str(q4), panel, [])
    assert p["kind"] == "gguf" and p["repo"] == "org/m-GGUF" and p["bytes"] == len("org/m-GGUF\nQ4\n") + 400
    assert any("mmproj" in k for k in p["keep"])
    assert "2 files of org/m (another model folder links to them)" in p["keep"]
    removal.execute(str(q4), "delete", panel, [])
    assert not q4.exists() and not (g / "snapshots" / REV1 / "m-Q4.gguf").exists()
    assert (q8 / "mmproj-F16.gguf").read_bytes() == b"p" * 50 and (q8 / "m-Q8.gguf").read_bytes() == b"8" * 800
    assert (q8 / "config.json").read_bytes() == b"{}"
    removal.execute(str(q8), "delete", panel, [])
    assert not g.exists() and not base.exists()


def test_an_added_folder_can_leave_the_list_or_be_deleted(cache, tmp_path):
    """unlist takes the added folder off the page and deletes nothing; delete removes the model folder only."""
    shelf = tmp_path / "shelf"
    for name in ("one", "two"):
        (shelf / name).mkdir(parents=True)
        (shelf / name / "config.json").write_text("{}")
        (shelf / name / "w.safetensors").write_bytes(b"w" * 100)
    p = removal.plan(str(shelf / "one"), tmp_path / "models", [str(shelf)])
    assert p["kind"] == "folder" and set(p["actions"]) == {"delete", "unlist"} and p["bytes"] == 102
    assert p["unlist"] == {"folder": str(shelf), "models": 2}
    out = removal.execute(str(shelf / "one"), "unlist", tmp_path / "models", [str(shelf)])
    assert out["model_dirs"] == [] and (shelf / "one").exists()
    removal.execute(str(shelf / "one"), "delete", tmp_path / "models", [str(shelf)])
    assert not (shelf / "one").exists() and (shelf / "two").exists()
    assert removal.plan(str(tmp_path / "elsewhere"), tmp_path, [])["blocked"]
    with pytest.raises(ValueError):
        removal.execute(str(shelf / "two"), "wipe", tmp_path / "models", [str(shelf)])


def test_the_remove_api_refuses_a_model_of_the_saved_settings(cache, tmp_path, monkeypatch):
    """POST /api/models/remove answers 409 with the reason while the saved start settings use the model, and
    removes it once they do not; the plan endpoint says the same before."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from test_panel_families import fake_inventory

    a = cache_repo(cache, "org/a", {REV1: {"config.json": b"{}", "w.safetensors": b"x" * 10}})
    path = str(a / "snapshots" / REV1)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    home = tmp_path / "home"
    with TestClient(panel.create_app("127.0.0.1", home), base_url=LOCAL) as c:
        c.post("/api/prefs", json={"last_settings": {"model": path, "gpus": [0]}})
        assert "saved start settings" in c.post("/api/models/remove-plan", json={"path": path}).json()["blocked"]
        r = c.post("/api/models/remove", json={"path": path, "action": "delete"})
        assert r.status_code == 409 and "saved start settings" in r.json()["detail"] and a.exists()
        c.post("/api/prefs", json={"last_settings": None})
        r = c.post("/api/models/remove", json={"path": path, "action": "delete"})
        assert r.status_code == 200 and r.json()["done"] and "disk_free" in r.json() and not a.exists()


def shelf_with(tmp_path: Path, *names: str) -> Path:
    """An added folder with a model folder (config.json and a weight file) per name."""
    shelf = tmp_path / "shelf"
    for name in names:
        (shelf / name).mkdir(parents=True)
        (shelf / name / "config.json").write_text("{}")
        (shelf / name / "w.safetensors").write_bytes(b"w" * 100)
    shelf.mkdir(exist_ok=True)
    return shelf


def test_only_model_folders_of_an_added_folder_can_be_deleted(cache, tmp_path):
    """Delete is offered for a model folder that the Models page lists in an added folder, and refused (nothing is
    deleted) for a folder without a model, a model two levels deep, the added folder itself (unlist only), a folder
    that holds another added folder, and a link to a folder elsewhere (unlist only)."""
    shelf = shelf_with(tmp_path, "one")
    models = tmp_path / "models"
    (shelf / "notes").mkdir()
    (shelf / "notes" / "keep.txt").write_text("mine")
    p = removal.plan(str(shelf / "notes"), models, [str(shelf)])
    assert p["blocked"] and "holds no model" in p["blocked"] and p["actions"] == []
    with pytest.raises(PermissionError):
        removal.execute(str(shelf / "notes"), "delete", models, [str(shelf)])
    (shelf / "notes" / "deep").mkdir()
    (shelf / "notes" / "deep" / "config.json").write_text("{}")
    p = removal.plan(str(shelf / "notes" / "deep"), models, [str(shelf)])
    assert "does not list this folder" in p["blocked"]
    with pytest.raises(PermissionError):
        removal.execute(str(shelf / "notes" / "deep"), "delete", models, [str(shelf)])
    assert (shelf / "notes" / "keep.txt").read_text() == "mine" and (shelf / "notes" / "deep").is_dir()
    alone = shelf / "one"
    p = removal.plan(str(alone), models, [str(alone)])
    assert p["actions"] == ["unlist"] and "added" in p["delete_blocked"] and p["delete"] == []
    with pytest.raises(ValueError):
        removal.execute(str(alone), "delete", models, [str(alone)])
    assert alone.is_dir()
    assert removal.execute(str(alone), "unlist", models, [str(alone)])["model_dirs"] == []
    inner = shelf / "one" / "sub"
    inner.mkdir()
    p = removal.plan(str(shelf / "one"), models, [str(shelf), str(inner)])
    assert p["actions"] == ["unlist"] and "another added folder" in p["delete_blocked"]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "config.json").write_text("{}")
    (shelf / "link").symlink_to(elsewhere)
    p = removal.plan(str(shelf / "link"), models, [str(shelf)])
    assert p["actions"] == ["unlist"] and "link" in p["delete_blocked"]
    with pytest.raises(ValueError):
        removal.execute(str(shelf / "link"), "delete", models, [str(shelf)])
    assert (elsewhere / "config.json").is_file() and (shelf / "one").is_dir()


def test_the_api_refuses_to_add_or_delete_folders_that_are_not_models(cache, tmp_path, monkeypatch):
    """An attack: POST /api/prefs with the home folder (or /, a system folder, a relative or missing path) as an added
    folder gets 400 and changes nothing, so POST /api/models/remove of a folder in it finds no added folder (409) and
    deletes nothing. A real model folder in a valid added folder is still deleted."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from test_panel_families import fake_inventory

    user = tmp_path / "user"
    work = user / "vllm"
    work.mkdir(parents=True)
    (work / "precious.txt").write_text("keep")
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    shelf = shelf_with(user / "models", "one")
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        for bad in ([str(user)], [str(user.parent)], ["/"], ["/etc"], ["/usr/share"], ["models"], [str(user / "no")],
                    [str(work / "precious.txt")], str(user), [1], ["~"]):
            r = c.post("/api/prefs", json={"model_dirs": bad})
            assert r.status_code == 400, bad
        assert c.get("/api/prefs").json()["model_dirs"] == []
        r = c.post("/api/models/remove", json={"path": str(work), "action": "delete"})
        assert r.status_code == 409 and "neither" in r.json()["detail"]
        assert (work / "precious.txt").read_text() == "keep"
        assert c.post("/api/prefs", json={"model_dirs": [str(shelf)]}).json()["model_dirs"] == [str(shelf)]
        r = c.post("/api/models/remove", json={"path": str(shelf), "action": "delete"})
        assert r.status_code == 409 and "holds no model" in r.json()["detail"] and shelf.is_dir()
        assert c.post("/api/models/remove-plan", json={"path": str(shelf / "one")}).json()["actions"] == ["delete",
                                                                                                         "unlist"]
        r = c.post("/api/models/remove", json={"path": str(shelf / "one"), "action": "delete"})
        assert r.status_code == 200 and not (shelf / "one").exists() and shelf.is_dir()
        assert c.get("/api/prefs").json()["model_dirs"] == [str(shelf)]
    (tmp_path / "home" / "prefs.json").write_text(json.dumps({"model_dirs": [str(tmp_path / "unmounted")]}))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        kept = [str(tmp_path / "unmounted"), str(shelf)]
        assert c.post("/api/prefs", json={"model_dirs": kept}).json()["model_dirs"] == kept
        assert c.post("/api/prefs", json={"model_dirs": [str(shelf)]}).json()["model_dirs"] == [str(shelf)]


def test_a_folder_check_refuses_the_root_home_and_system_folders(cache, tmp_path, monkeypatch):
    """Find and import > folder: the root, the home folder, a folder above it and system folders say why they
    cannot be added (state "system", no Add); a folder in the home folder can be added."""
    from seventy.panel import models

    user = tmp_path / "user"
    (user / "models").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(user))
    for path in ("/", str(user), str(user.parent), "/etc", "/usr/lib", "/var"):
        got = models.check_folder(path)
        assert got["state"] == "system" and got["reasons"] and not got["models"], path
    assert models.check_folder(str(user / "models"))["state"] == "empty"
    assert models.folder_refusal("/var/lib/models") is None and models.folder_refusal("/srv/models") is None
