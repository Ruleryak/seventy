"""The update check of installed models (seventy.panel.updates, the Installed tab's "Check for updates" and its
API): the source of a cache snapshot and of a panel GGUF folder, the comparison with the Hub's hashes without a read
of a model file, the fetch of the changed files only, the old files that leave the cache, and the saved start
settings that follow a model to its new snapshot folder.

The Hugging Face cache is a folder of the test with the layout of huggingface_hub (blobs named by their hash,
snapshot entries as relative links). The Hub is a stand-in: no request leaves the machine."""

import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from seventy.panel import models, updates
from seventy.panel.models import GGUF_SOURCE

LOCAL = "http://127.0.0.1:8270"
"""The base URL of the panel test clients."""

OLD, NEW = "a" * 40, "b" * 40
"""The revision that the cache holds and the newest revision of the stand-in Hub."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Hub:
    """A stand-in Hub: {repo: {revision: {path: bytes}}}, the newest revision of each repository, and every call.
    fail: file names whose download raises OSError; serve: {file name: bytes} that a download gives instead of the
    listed file (a source that gives a wrong file); lost: revisions whose file list the Hub no longer gives."""

    def __init__(self, repos: dict, main: dict):
        self.repos, self.main, self.calls = repos, main, []
        self.fail, self.serve, self.lost = set(), {}, set()

    def files(self, repo, revision=None):
        return self.repos[repo][revision or self.main[repo]]


class Sibling:
    def __init__(self, name: str, data: bytes):
        self.rfilename, self.size, self.blob_id = name, len(data), digest(data)
        self.lfs = {"sha256": digest(data), "size": len(data)} if name.endswith((".safetensors", ".gguf")) else None


def stand_in(monkeypatch, hub: Hub, cache: Path) -> None:
    """Replace HfApi and hf_hub_download of huggingface_hub with the stand-in Hub; the download writes the blob and
    the snapshot link as huggingface_hub does."""
    import huggingface_hub

    class Api:
        def __init__(self, endpoint=None, token=None):
            self.endpoint = endpoint

        def model_info(self, repo, revision=None, files_metadata=False):
            hub.calls.append(("model_info", repo, revision, self.endpoint))
            if revision in hub.lost:
                raise OSError(f"404: revision {revision} not found")
            files = hub.files(repo, revision)
            return type("I", (), {"sha": revision or hub.main[repo],
                                  "siblings": [Sibling(n, d) for n, d in sorted(files.items())]})()

    def download(repo, filename, revision=None, endpoint=None, token=None, cache_dir=None):
        hub.calls.append(("download", repo, filename, revision, endpoint))
        hub.seen = [*getattr(hub, "seen", []), sorted(str(x.relative_to(cache)) for x in cache.glob("*/snapshots/*"))]
        if getattr(hub, "during", None):
            hub.during(filename)
        if filename in hub.fail:
            raise OSError(f"the connection broke while {filename} downloaded")
        data = hub.serve.get(filename, hub.files(repo, revision)[filename])
        root = Path(cache_dir or cache) / ("models--" + repo.replace("/", "--"))
        blob = root / "blobs" / digest(data)
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(data)
        pointer = root / "snapshots" / revision / filename
        pointer.parent.mkdir(parents=True, exist_ok=True)
        if pointer.is_symlink():
            pointer.unlink()
        pointer.symlink_to(os.path.relpath(blob, pointer.parent))
        return str(pointer)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)


def put(cache: Path, repo: str, revision: str, files: dict, main: bool = True) -> Path:
    """A snapshot of repo at revision in the cache with files {path: bytes}; returns its folder."""
    root = cache / ("models--" + repo.replace("/", "--"))
    snap = root / "snapshots" / revision
    for name, data in files.items():
        blob = root / "blobs" / digest(data)
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(data)
        pointer = snap / name
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.symlink_to(os.path.relpath(blob, pointer.parent))
    if main:
        (root / "refs").mkdir(parents=True, exist_ok=True)
        (root / "refs" / "main").write_text(revision)
    return snap


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


REPO = "owner/model"
CONFIG = json.dumps({"architectures": ["X"]}).encode()
OLD_FILES = {"config.json": CONFIG, "model-1.safetensors": b"one" * 10, "model-2.safetensors": b"two" * 10}
NEW_FILES = {**OLD_FILES, "model-2.safetensors": b"TWO" * 10, "README.md": b"new card"}


def test_a_snapshot_fetches_only_the_changed_and_added_files(cache, monkeypatch):
    """A whole snapshot of an older revision: the check finds the changed shard and the added file by their
    hashes, the fetch downloads these two only, links the unchanged files to the blobs that the cache has, moves
    refs/main and removes the old revision with the blob that only it used."""
    snap = put(cache, REPO, OLD, OLD_FILES)
    hub = Hub({REPO: {OLD: OLD_FILES, NEW: NEW_FILES}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    result = updates.check(snap)
    r = result["repos"][0]
    assert result["kind"] == "snapshot" and result["state"] == "update"
    assert (r["local"], r["hub"], r["whole"], r["same"]) == ([OLD], NEW, True, 2)
    assert [f["file"] for f in r["changed"]] == ["model-2.safetensors"]
    assert [f["file"] for f in r["added"]] == ["README.md"]
    assert result["bytes"] == len(NEW_FILES["model-2.safetensors"]) + len(NEW_FILES["README.md"])
    assert not [c for c in hub.calls if c[0] == "download"]
    out = updates.fetch(snap, result, cache=cache)
    assert sorted(c[2] for c in hub.calls if c[0] == "download") == ["README.md", "model-2.safetensors"]
    new = cache / "models--owner--model" / "snapshots" / NEW
    assert out["path"] == str(new) and out["kept"] is None
    assert {str(f.relative_to(new)): f.read_bytes() for f in new.rglob("*") if f.is_file()} == NEW_FILES
    assert all((new / n).is_symlink() for n in NEW_FILES)
    assert (cache / "models--owner--model" / "refs" / "main").read_text() == NEW
    assert not snap.exists()
    blobs = {b.name for b in (cache / "models--owner--model" / "blobs").iterdir()}
    assert blobs == {digest(d) for d in NEW_FILES.values()}
    assert [Path(b).name for b in out["removed"]] == [digest(OLD_FILES["model-2.safetensors"])]


def test_the_check_reads_no_model_file_and_an_up_to_date_model_is_current(cache, monkeypatch):
    """The check compares the hashes that the cache names its blobs with: it works with every blob unreadable, and
    a snapshot of the newest revision is current after one model_info call."""
    snap = put(cache, REPO, NEW, NEW_FILES)
    hub = Hub({REPO: {NEW: NEW_FILES}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    blobs = list((cache / "models--owner--model" / "blobs").iterdir())
    for b in blobs:
        b.chmod(0)
    try:
        result = updates.check(snap)
    finally:
        for b in blobs:
            b.chmod(0o644)
    assert result["state"] == "current" and result["files"] == 0 and result["bytes"] == 0
    assert result["repos"][0]["same"] == len(NEW_FILES)
    assert hub.calls == [("model_info", REPO, None, None)]


def test_a_part_of_a_repository_gets_no_added_files(cache, monkeypatch):
    """A snapshot that holds some files of its revision (a download of chosen files): the check compares these
    files only and adds no file of the newest revision."""
    snap = put(cache, REPO, OLD, {"model-2.safetensors": OLD_FILES["model-2.safetensors"]})
    hub = Hub({REPO: {OLD: OLD_FILES, NEW: NEW_FILES}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    r = updates.check(snap)["repos"][0]
    assert not r["whole"] and r["added"] == [] and [f["file"] for f in r["changed"]] == ["model-2.safetensors"]


def test_a_file_that_the_newest_revision_does_not_have_is_gone_and_kept(cache, monkeypatch):
    """A file of the snapshot that the newest revision deleted is "gone": not fetched, and kept, as the check, the
    panel and the command say: the new snapshot holds it with its old blob, which stays in the cache when the old
    revision goes."""
    snap = put(cache, REPO, OLD, OLD_FILES)
    newest = {k: v for k, v in NEW_FILES.items() if k != "model-1.safetensors"}
    hub = Hub({REPO: {OLD: OLD_FILES, NEW: newest}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    result = updates.check(snap)
    assert result["repos"][0]["gone"] == ["model-1.safetensors"]
    out = updates.fetch(snap, result, cache=cache)
    assert "model-1.safetensors" not in [c[2] for c in hub.calls if c[0] == "download"]
    assert (Path(out["path"]) / "model-1.safetensors").read_bytes() == OLD_FILES["model-1.safetensors"]
    assert not snap.exists()


def resharded(cache):
    """A whole snapshot of one weight file at OLD; the newest revision NEW splits it into two shards with an
    index: the file is gone, the index and the shards are added."""
    one = {"config.json": CONFIG, "model.safetensors": b"w" * 40}
    index = json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                       "b": "model-00002-of-00002.safetensors"}}).encode()
    two = {"config.json": CONFIG, "model.safetensors.index.json": index,
           "model-00001-of-00002.safetensors": b"w" * 20, "model-00002-of-00002.safetensors": b"W" * 20}
    return put(cache, REPO, OLD, one), one, two


def test_without_the_old_file_list_the_files_of_the_folder_and_the_new_list_count(cache, monkeypatch):
    """The download source no longer gives the file list of the snapshot's revision (a force push removed it): the
    files of the folder stand for that list, so the shards of a new layout are added and fetched, the check says
    so, and the gone single file stays. The folder that results lacks no file."""
    snap, one, two = resharded(cache)
    hub = Hub({REPO: {OLD: one, NEW: two}}, {REPO: NEW})
    hub.lost.add(OLD)
    stand_in(monkeypatch, hub, cache)
    result = updates.check(snap)
    r = result["repos"][0]
    assert r["whole"] and "does not give the file list of revision" in r["note"]
    assert [f["file"] for f in r["added"]] == sorted(n for n in two if n != "config.json")
    assert r["gone"] == ["model.safetensors"] and result["state"] == "update"
    out = updates.fetch(snap, result, cache=cache)
    new = Path(out["path"])
    assert {n: (new / n).read_bytes() for n in two} == two
    assert (new / "model.safetensors").read_bytes() == one["model.safetensors"]
    assert models.incomplete_files(new) == []


def test_an_update_fetches_the_files_that_the_new_index_names(cache, monkeypatch):
    """A snapshot of chosen files (so no added files): when the newest revision's changed index names a shard that
    the folder does not have, the update fetches it before the new snapshot shows, so that it never makes a folder
    that lacks files."""
    index = lambda *names: json.dumps({"weight_map": {n[0]: n for n in names}}).encode()
    old = {"config.json": CONFIG, "model.safetensors.index.json": index("a.safetensors", "b.safetensors"),
           "a.safetensors": b"a" * 20, "b.safetensors": b"b" * 20}
    new = {**old, "model.safetensors.index.json": index("a.safetensors", "b.safetensors", "c.safetensors"),
           "c.safetensors": b"c" * 20, "README.md": b"card"}
    snap = put(cache, REPO, OLD, old)
    hub = Hub({REPO: {OLD: {**old, "README.md": b"old card"}, NEW: new}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    result = updates.check(snap)
    r = result["repos"][0]
    assert not r["whole"] and r["added"] == [] and [f["file"] for f in r["changed"]] == ["model.safetensors.index.json"]
    out = updates.fetch(snap, result, cache=cache)
    folder = Path(out["path"])
    assert (folder / "c.safetensors").read_bytes() == b"c" * 20
    assert sorted(out["fetched"]) == ["c.safetensors", "model.safetensors.index.json"]
    assert models.incomplete_files(folder) == []


def test_a_failed_update_leaves_the_old_snapshot_listed_and_can_run_again(cache, monkeypatch, capsys):
    """A download that fails after the first file: no snapshot of the new revision shows at any time (each file
    goes to the staging folder), refs/main and the old snapshot stay, the staging folder goes, the Models page and
    `seventy update-model` still find the old snapshot, and the same update then runs."""
    from seventy.__main__ import main

    files = {**OLD_FILES, "model-3.safetensors": b"three" * 4}
    snap = put(cache, REPO, OLD, files)
    newest = {**files, "model-2.safetensors": b"TWO" * 10, "model-3.safetensors": b"THREE" * 4, "README.md": b"x"}
    hub = Hub({REPO: {OLD: files, NEW: newest}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    root = cache / "models--owner--model"
    result = updates.check(snap)
    hub.fail.add("model-3.safetensors")
    with pytest.raises(OSError):
        updates.fetch(snap, result, cache=cache)
    assert sorted(x.name for x in (root / "snapshots").iterdir()) == [OLD]
    assert all(seen == [f"models--owner--model/snapshots/{OLD}"] for seen in hub.seen)
    assert (root / "refs" / "main").read_text() == OLD and not (root / updates.STAGING).exists()
    assert {n: (snap / n).read_bytes() for n in files} == files
    assert models.cache_snapshot(root) == snap
    assert main(["update-model", REPO]) == 0
    assert str(snap) in capsys.readouterr().out and updates.check(snap)["state"] == "update"
    hub.fail.clear()
    out = updates.fetch(snap, updates.check(snap), cache=cache)
    new = Path(out["path"])
    assert new == root / "snapshots" / NEW and {n: (new / n).read_bytes() for n in newest} == newest


def test_an_update_checks_each_file_before_the_folder_changes(cache, monkeypatch):
    """A download source that gives another file than the one it lists (a stale mirror): the hash check refuses
    it, and nothing of the new revision shows."""
    snap = put(cache, REPO, OLD, OLD_FILES)
    hub = Hub({REPO: {OLD: OLD_FILES, NEW: NEW_FILES}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    result = updates.check(snap)
    hub.serve["model-2.safetensors"] = b"stale" * 6
    with pytest.raises(ValueError, match="hash"):
        updates.fetch(snap, result, cache=cache)
    root = cache / "models--owner--model"
    assert sorted(x.name for x in (root / "snapshots").iterdir()) == [OLD]
    assert not (root / updates.STAGING).exists()


def test_a_folder_that_an_interrupted_download_left_is_incomplete_and_hides_nothing(cache, monkeypatch, capsys):
    """A newer snapshot folder that lacks shards (an interrupted download of the newest revision): the Models page
    and `seventy update-model OWNER/NAME` take the older whole snapshot; a check of the partial folder says
    "incomplete" (never "up to date") and an update of it refuses. The update of the whole one replaces the partial
    folder in one step."""
    from seventy.__main__ import main

    files = {**OLD_FILES, "model-00001-of-00002.safetensors": b"s1" * 5, "model-00002-of-00002.safetensors": b"s2" * 5}
    snap = put(cache, REPO, OLD, files)
    newest = {**files, "model-00002-of-00002.safetensors": b"S2" * 5}
    part = put(cache, REPO, NEW, {"README.md": b"x", "config.json": CONFIG,
                                  "model-00002-of-00002.safetensors": newest["model-00002-of-00002.safetensors"]},
               main=False)
    os.utime(part, (time.time() + 60, time.time() + 60))
    hub = Hub({REPO: {OLD: files, NEW: {**newest, "README.md": b"x"}}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    root = cache / "models--owner--model"
    assert models.cache_snapshot(root) == snap
    assert models.incomplete_files(part) == ["model-00001-of-00002.safetensors"]
    check = updates.check(part)
    assert check["state"] == "incomplete" and check["missing"] == ["model-00001-of-00002.safetensors"]
    with pytest.raises(ValueError, match="lacks files"):
        updates.fetch(part, check, cache=cache)
    assert main(["update-model", str(part)]) == 1
    assert "incomplete" in capsys.readouterr().out
    assert main(["update-model", REPO]) == 0
    text = capsys.readouterr().out
    assert str(snap) in text and "up to date" not in text
    out = updates.fetch(snap, updates.check(snap), cache=cache)
    new = Path(out["path"])
    assert new == part and models.incomplete_files(new) == [] and (new / "README.md").read_bytes() == b"x"
    assert {n: (new / n).read_bytes() for n in newest} == newest


def gguf_folder(tmp_path: Path, cache: Path, name: str, links: dict) -> Path:
    """A GGUF folder as the panel makes it: GGUF_SOURCE and links {name: cache file}."""
    folder = tmp_path / "home" / "models" / name
    folder.mkdir(parents=True)
    (folder / GGUF_SOURCE).write_text("owner/model-GGUF\nQ4_K_M\n")
    for n, target in links.items():
        (folder / n).symlink_to(Path(os.path.realpath(target)))
    return folder


GGUF = "owner/model-GGUF"
BASE = "owner/base"
G_OLD = {"Q4_K_M/m-00001-of-00002.gguf": b"g1" * 9, "Q4_K_M/m-00002-of-00002.gguf": b"g2" * 9,
         "MTP/mtp-Q8_0.gguf": b"mtp-old" * 3, "Q8_0/m-Q8_0.gguf": b"q8" * 9}
G_NEW = {**G_OLD, "Q4_K_M/m-00001-of-00002.gguf": b"G1" * 9, "MTP/mtp-Q8_0.gguf": b"mtp-new" * 3}


def test_a_gguf_folder_points_its_changed_links_to_the_new_files(cache, tmp_path, monkeypatch):
    """A GGUF folder of the panel: the check follows each link to its repository (GGUF files, the base model's
    configuration) and compares the hashes; the fetch downloads the two changed files, points their links to the new
    blobs, and removes the old blobs that no other folder links to with their snapshot entries."""
    gsnap = put(cache, GGUF, OLD, G_OLD)
    bsnap = put(cache, BASE, OLD, {"config.json": CONFIG})
    folder = gguf_folder(tmp_path, cache, "model-Q4_K_M", {
        "m-00001-of-00002.gguf": gsnap / "Q4_K_M/m-00001-of-00002.gguf",
        "m-00002-of-00002.gguf": gsnap / "Q4_K_M/m-00002-of-00002.gguf",
        "mtp-Q8_0.gguf": gsnap / "MTP/mtp-Q8_0.gguf", "config.json": bsnap / "config.json"})
    other = gguf_folder(tmp_path, cache, "model-Q4_K_M-copy", {"mtp-Q8_0.gguf": gsnap / "MTP/mtp-Q8_0.gguf"})
    hub = Hub({GGUF: {OLD: G_OLD, NEW: G_NEW}, BASE: {OLD: {"config.json": CONFIG}}}, {GGUF: NEW, BASE: OLD})
    stand_in(monkeypatch, hub, cache)
    result = updates.check(folder)
    by = {r["repo"]: r for r in result["repos"]}
    assert result["kind"] == "gguf" and result["state"] == "update"
    assert sorted(f["file"] for f in by[GGUF]["changed"]) == ["MTP/mtp-Q8_0.gguf", "Q4_K_M/m-00001-of-00002.gguf"]
    assert by[GGUF]["added"] == [] and not by[GGUF]["whole"] and by[GGUF]["same"] == 1
    assert by[BASE]["changed"] == [] and by[BASE]["same"] == 1
    out = updates.fetch(folder, result, link_dirs=[str(tmp_path / "home" / "models")], cache=cache)
    assert out["path"] == str(folder)
    assert sorted(c[2] for c in hub.calls if c[0] == "download") == ["MTP/mtp-Q8_0.gguf",
                                                                       "Q4_K_M/m-00001-of-00002.gguf"]
    assert (folder / "m-00001-of-00002.gguf").read_bytes() == G_NEW["Q4_K_M/m-00001-of-00002.gguf"]
    assert (folder / "mtp-Q8_0.gguf").read_bytes() == G_NEW["MTP/mtp-Q8_0.gguf"]
    assert (folder / "m-00002-of-00002.gguf").read_bytes() == G_OLD["Q4_K_M/m-00002-of-00002.gguf"]
    blobs = {b.name for b in (cache / "models--owner--model-GGUF" / "blobs").iterdir()}
    assert digest(G_OLD["Q4_K_M/m-00001-of-00002.gguf"]) not in blobs
    assert digest(G_OLD["MTP/mtp-Q8_0.gguf"]) in blobs
    assert (other / "mtp-Q8_0.gguf").read_bytes() == G_OLD["MTP/mtp-Q8_0.gguf"]
    assert not (gsnap / "Q4_K_M/m-00001-of-00002.gguf").is_symlink()
    assert (gsnap / "Q8_0/m-Q8_0.gguf").is_file()
    assert [Path(b).name for b in out["removed"]] == [digest(G_OLD["Q4_K_M/m-00001-of-00002.gguf"])]
    assert updates.check(folder)["state"] == "current"


def test_an_old_revision_that_a_listed_folder_links_to_stays(cache, tmp_path, monkeypatch):
    """A snapshot update whose old revision has a blob that a GGUF folder links to (the base model's configuration
    of the GGUF folder) keeps the old revision, and says why."""
    new_config = json.dumps({"architectures": ["Y"]}).encode()
    snap = put(cache, REPO, OLD, OLD_FILES)
    gguf_folder(tmp_path, cache, "model-Q4_K_M", {"config.json": snap / "config.json"})
    hub = Hub({REPO: {OLD: OLD_FILES, NEW: {**OLD_FILES, "config.json": new_config}}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    out = updates.fetch(snap, updates.check(snap), link_dirs=[str(tmp_path / "home" / "models")], cache=cache)
    assert "links to files of the old revision" in out["kept"] and snap.is_dir() and out["removed"] == []
    assert (Path(out["path"]) / "config.json").read_bytes() == new_config


def test_a_folder_without_a_known_source_is_refused(tmp_path, cache):
    """A folder that the user added (no cache snapshot, no GGUF_SOURCE) has no known repository."""
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "config.json").write_bytes(CONFIG)
    assert updates.source_repo(folder) is None
    with pytest.raises(updates.NoSource):
        updates.check(folder)


def test_the_panel_checks_and_updates_a_model_and_its_saved_settings_follow(cache, tmp_path, monkeypatch):
    """The panel API: /api/models gives each model's source repository; check-updates gives the check; update
    fetches the changed file in a download, and the saved start settings and the last good settings that used the old
    snapshot folder use the new one. The update is refused while the engine that runs uses the model."""
    from fastapi.testclient import TestClient
    from test_panel_families import fake_inventory

    from seventy.panel import app as panel
    from seventy.panel import hardware
    from seventy.panel.supervisor import Settings

    snap = put(cache, REPO, OLD, OLD_FILES)
    hub = Hub({REPO: {OLD: OLD_FILES, NEW: NEW_FILES}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    home = tmp_path / "home"
    app = panel.create_app("127.0.0.1", home)
    with TestClient(app, base_url=LOCAL) as c:
        listed = c.get("/api/models").json()
        assert [(m["path"], m["source"]) for m in listed] == [(str(snap), REPO)]
        assert hub.calls == []
        c.post("/api/prefs", json={"last_settings": {"model": str(snap), "draft_model": "mtp"}})
        app.state.supervisor._save_good(Settings(model=str(snap), gpus=[0]))
        sup = app.state.supervisor
        sup.settings, sup.status.state = Settings(model=str(snap), gpus=[0]), "ready"
        check = c.post("/api/models/check-updates", json={"path": str(snap)}).json()
        assert check["state"] == "update" and check["files"] == 2 and "engine" in check["blocked"]
        assert c.post("/api/models/update", json={"path": str(snap)}).status_code == 409
        sup.settings, sup.status.state = None, "cold"
        r = c.post("/api/models/update", json={"path": str(snap)}).json()
        assert r["state"] == "started" and r["download"]["update"]["path"] == str(snap)
        for _ in range(100):
            d = next(x for x in c.get("/api/downloads").json() if x["id"] == r["download"]["id"])
            if d["state"] in ("done", "failed"):
                break
            time.sleep(0.05)
        new = str(cache / "models--owner--model" / "snapshots" / NEW)
        assert d["state"] == "done" and d["path"] == new and d["update"]["fetched"] == 2, d
        assert c.get("/api/prefs").json()["last_settings"] == {"model": new, "draft_model": "mtp"}
        assert sup.last_good().model == new
        assert [m["path"] for m in c.get("/api/models").json()] == [new]
        assert c.post("/api/models/check-updates", json={"path": new}).json()["state"] == "current"
        assert c.post("/api/models/check-updates", json={"path": str(tmp_path)}).status_code == 404


def test_the_update_model_command_checks_and_fetches(cache, tmp_path, monkeypatch, capsys):
    """seventy update-model: a model ID gives its newest cache snapshot; without --fetch it lists the files and
    downloads nothing; with --fetch it downloads them and the panel's saved start settings follow the model."""
    from seventy.__main__ import main
    from seventy.panel.app import Prefs

    snap = put(cache, REPO, OLD, OLD_FILES)
    hub = Hub({REPO: {OLD: OLD_FILES, NEW: NEW_FILES}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    home = tmp_path / "home"
    home.mkdir()
    Prefs(home).update(last_settings={"model": str(snap)})
    assert main(["update-model", REPO, "--home", str(home)]) == 0
    text = capsys.readouterr().out
    assert "model-2.safetensors" in text and "README.md" in text and "2 files to fetch" in text
    assert not [c for c in hub.calls if c[0] == "download"]
    assert main(["update-model", str(snap), "--fetch", "--home", str(home)]) == 0
    new = str(cache / "models--owner--model" / "snapshots" / NEW)
    assert new in capsys.readouterr().out
    assert Prefs(home).load()["last_settings"] == {"model": new}
    assert main(["update-model", REPO, "--home", str(home)]) == 0
    assert "up to date" in capsys.readouterr().out
    assert main(["update-model", str(tmp_path), "--home", str(home)]) == 1


def test_an_update_refuses_a_model_that_an_engine_uses(cache, tmp_path, monkeypatch, capsys):
    """The in-use guard: while an engine holds the model (seventy engine holds it for its life), the update of
    `seventy update-model --fetch` refuses it before a file changes, and runs once the engine has stopped."""
    from seventy import inuse
    from seventy.__main__ import main

    snap = put(cache, REPO, OLD, OLD_FILES)
    hub = Hub({REPO: {OLD: OLD_FILES, NEW: NEW_FILES}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    home = tmp_path / "home"
    home.mkdir()
    held = inuse.hold_engine([str(snap)])
    try:
        assert inuse.update_refusal([REPO]) == f"an engine uses files of {REPO}; stop the engine first"
        assert main(["update-model", str(snap), "--fetch", "--home", str(home)]) == 1
        assert "an engine uses files of owner/model" in capsys.readouterr().out
        with pytest.raises(inuse.InUse):
            updates.fetch(snap, updates.check(snap), cache=cache)
        assert not [c for c in hub.calls if c[0] == "download"]
        assert sorted(x.name for x in (cache / "models--owner--model" / "snapshots").iterdir()) == [OLD]
    finally:
        inuse.release(held)
    assert main(["update-model", str(snap), "--fetch", "--home", str(home)]) == 0
    assert not snap.exists()


def test_an_engine_and_the_start_page_refuse_a_model_while_its_update_runs(cache, tmp_path, monkeypatch, capsys):
    """While an update downloads: Start and Restart of the panel refuse the model (409), seventy engine refuses it,
    and an engine that the panel starts with it anyway (an automatic start) makes the update fail before the folder
    changes; the old snapshot stays."""
    import threading

    from fastapi.testclient import TestClient
    from test_panel_families import fake_inventory

    import seventy.__main__ as cli
    from seventy import inuse
    from seventy.panel import app as panel
    from seventy.panel import hardware
    from seventy.panel.supervisor import Settings

    snap = put(cache, REPO, OLD, OLD_FILES)
    hub = Hub({REPO: {OLD: OLD_FILES, NEW: NEW_FILES}}, {REPO: NEW})
    stand_in(monkeypatch, hub, cache)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    monkeypatch.setattr(cli, "_gpu_problems", lambda tp: [])
    gate, inside = threading.Event(), threading.Event()

    def during(name):
        if not inside.is_set():
            inside.set()
            gate.wait(20)

    hub.during = during
    app = panel.create_app("127.0.0.1", tmp_path / "home")
    sup = app.state.supervisor
    started = []
    monkeypatch.setattr(sup, "start", lambda s: started.append(s))
    with TestClient(app, base_url=LOCAL) as c:
        assert [m["path"] for m in c.get("/api/models").json()] == [str(snap)]
        r = c.post("/api/models/update", json={"path": str(snap)}).json()
        assert r["state"] == "started" and inside.wait(20)
        start = c.post("/api/start", json={"model": str(snap), "gpus": [0]})
        assert start.status_code == 409 and "an update of owner/model runs" in start.json()["detail"]
        sup.settings = Settings(model=str(snap), gpus=[0])
        restart = c.post("/api/restart")
        assert restart.status_code == 409 and "update" in restart.json()["detail"] and started == []
        assert inuse.update_runs([str(snap)]) == "an update of owner/model runs; start the engine after it ends"
        with pytest.raises(inuse.InUse):
            inuse.hold_engine([str(snap)])
        capsys.readouterr()
        assert cli.main(["engine", "--model", str(snap)]) == 1
        assert "seventy: an update of owner/model runs" in capsys.readouterr().err
        sup.status.state = "starting"
        gate.set()
        for _ in range(200):
            d = next(x for x in c.get("/api/downloads").json() if x["id"] == r["download"]["id"])
            if d["state"] in ("done", "failed"):
                break
            time.sleep(0.05)
        assert d["state"] == "failed" and "the engine that runs now uses this model" in d["error"], d
        assert sorted(x.name for x in (cache / "models--owner--model" / "snapshots").iterdir()) == [OLD]
        assert (cache / "models--owner--model" / "refs" / "main").read_text() == OLD
        sup.status.state = "cold"
    assert inuse.update_runs([str(snap)]) is None


def test_an_update_moves_the_saved_settings_before_it_reads_done(tmp_path, monkeypatch):
    """An update that moves a model to a new snapshot folder calls Downloads.moved (the saved settings follow) before
    its state reads "done": a client that polls the download and then reads the saved settings never sees the old
    folder after done. moved here is slow, so the order shows on every run."""
    import threading

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    old, new = str(tmp_path / "old"), str(tmp_path / "new")
    monkeypatch.setattr(updates, "fetch", lambda path, result, endpoint, token, link_dirs, blocked=None: {
        "path": new, "fetched": ["a"], "removed": [], "kept": 0})
    seen = []
    moved_done = threading.Event()

    def moved(a, b):
        time.sleep(0.5)
        seen.append((a, b))
        moved_done.set()

    downloads = models.Downloads()
    downloads.moved = moved
    result = {"repos": [{"repo": "owner/model", "changed": True, "added": False}], "files": 1, "bytes": 1}
    d = downloads.start_update(old, result)
    end = time.time() + 10
    while d.state not in ("done", "failed") and time.time() < end:
        time.sleep(0.01)
    assert d.state == "done", d.error
    assert moved_done.is_set() and seen == [(old, new)]
