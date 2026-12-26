"""The files that a GGUF download puts into the Hugging Face cache for its GGUF folder from other repositories (the base
model's configuration and tokenizer): a part of the GGUF build (models.part_of), never a model of its own on the
Models page; the removal of a build takes them with the last build that links to them, the removal of a base model
that is installed on its own keeps the files that builds link to, and the removal of a part alone is refused.

The cache is a folder of the test in the layout of huggingface_hub; the GGUF folders come from models.gguf_link, as
the panel's Download makes them. No request leaves the machine."""

import json
from pathlib import Path

import pytest
from test_panel_removal import REV1, cache_repo
from test_panel_updates import Hub, digest, put, stand_in

from seventy.panel import hardware, models, removal, updates

LOCAL = "http://127.0.0.1:8270"
"""The base URL of the panel test clients."""
CONFIG = json.dumps({"architectures": ["X"]}).encode()
BASE_FILES = {"config.json": CONFIG, "tokenizer.json": b"[]" * 50}
"""The base model files that a GGUF download takes (models.GGUF_BASE_FILES)."""
GGUF_FILES = {"m-Q4.gguf": b"4" * 400, "m-Q8.gguf": b"8" * 800}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache."""
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


def builds(cache: Path, tmp_path: Path, base_files: dict = BASE_FILES, variants=("Q4", "Q8")):
    """The GGUF repository org/m-GGUF, the base model org/m with base_files, and a panel GGUF folder per variant that
    links to its GGUF file and to the base model's configuration and tokenizer. Returns (panel models folder, GGUF
    repository folder, base repository folder, {variant: GGUF folder})."""
    g = cache_repo(cache, "org/m-GGUF", {REV1: GGUF_FILES})
    base = cache_repo(cache, "org/m", {REV1: base_files})
    panel = tmp_path / "home" / "models"
    gs, bs = g / "snapshots" / REV1, base / "snapshots" / REV1
    folders = {v: models.gguf_link(panel, "org/m-GGUF", v, {f"m-{v}.gguf": gs / f"m-{v}.gguf",
                                                             "config.json": bs / "config.json",
                                                             "tokenizer.json": bs / "tokenizer.json"})
               for v in variants}
    return panel, g, base, folders


def source_bytes(variant: str) -> int:
    return len(f"org/m-GGUF\n{variant}\n")


def test_the_base_files_of_a_gguf_build_are_a_part_of_the_build_not_a_model(cache, tmp_path):
    """The scan lists the GGUF folder and not the base model's folder of configuration and tokenizer files; the
    folder's parts name that repository with its two files and their bytes. The Recommended entry of the base
    model stays not installed."""
    panel, _, base, f = builds(cache, tmp_path, variants=("Q4",))
    found = models.scan([str(panel)])
    assert [m.path for m in found] == [str(f["Q4"])]
    assert found[0].parts == [{"repo": "org/m", "files": 2, "bytes": len(CONFIG) + 100, "own": False, "shared": 0}]
    assert not any("models--org--m" in m.path for m in found)


def test_the_recommended_base_model_is_not_installed_by_a_gguf_download(cache, tmp_path):
    """A catalog GGUF build whose base model is a catalog model too: after the GGUF download, the Recommended entry
    of the base model is not installed (the cache holds its configuration and tokenizer only), and the GGUF build's
    entry is."""
    entry = next(r for r in models.RECOMMENDED if r["variant"] and r.get("base")
                 and any(x["repo"] == r["base"] and not x["variant"] for x in models.RECOMMENDED))
    g = cache_repo(cache, entry["repo"], {REV1: {"m.gguf": b"g" * 100}})
    base = cache_repo(cache, entry["base"], {REV1: BASE_FILES})
    panel = tmp_path / "home" / "models"
    folder = models.gguf_link(panel, entry["repo"], entry["variant"], {
        "m.gguf": g / "snapshots" / REV1 / "m.gguf", "config.json": base / "snapshots" / REV1 / "config.json",
        "tokenizer.json": base / "snapshots" / REV1 / "tokenizer.json"})
    rows = models.recommended(models.scan([str(panel)]), panel)
    assert [(r["repo"], r["variant"]) for r in rows if r["installed"]] == [(entry["repo"], entry["variant"])]
    assert next(r for r in rows if r["repo"] == entry["base"] and not r["variant"])["path"] is None
    assert next(r for r in rows if r["installed"])["path"] == str(folder)


def test_two_builds_share_one_base_and_the_last_removal_takes_it(cache, tmp_path):
    """Two GGUF builds of one base model: the base folder is a part of both (shared). A removal of the base folder
    alone is refused with the names of both builds. The removal of the first build keeps the base files that the
    other build links to; the removal of the last build takes the base model's repository too, and counts its
    bytes (its files and its ref). A download that uses the base model's repository, or saved settings that use a
    folder of it, block the removal that would take it."""
    panel, g, base, f = builds(cache, tmp_path)
    found = models.scan([str(panel)])
    assert sorted(m.path for m in found) == sorted(str(x) for x in f.values())
    assert all(m.parts[0]["shared"] == 1 and not m.parts[0]["own"] for m in found)
    bsnap = str(base / "snapshots" / REV1)
    p = removal.plan(bsnap, panel, [])
    assert p["blocked"] == ("2 model folders use the files of this folder (they link to them: m-GGUF-Q4, m-GGUF-Q8); "
                            "remove these models, and the files go with the last one") and p["actions"] == []
    with pytest.raises(PermissionError):
        removal.execute(bsnap, "delete", panel, [])
    p = removal.plan(str(f["Q4"]), panel, [])
    assert "2 files of org/m (another model folder links to them)" in p["keep"]
    assert p["bytes"] == source_bytes("Q4") + 400 and str(base.resolve()) not in p["delete"]
    assert not removal.plan(str(f["Q4"]), panel, [], [], ["org/m"])["blocked"]
    removal.execute(str(f["Q4"]), "delete", panel, [])
    assert (f["Q8"] / "config.json").read_bytes() == CONFIG and (f["Q8"] / "tokenizer.json").read_bytes() == b"[]" * 50
    p = removal.plan(bsnap, panel, [])
    assert p["blocked"] == ("the GGUF build m-GGUF-Q8 uses the files of this folder (it links to them); remove that "
                            "model, and these files go with it")
    assert removal.plan(str(f["Q8"]), panel, [], [], ["org/m"])["blocked"] == "a download of org/m runs"
    saved = [(bsnap, "the saved start settings use this drafter")]
    assert removal.plan(str(f["Q8"]), panel, [], saved)["blocked"] == "the saved start settings use this drafter"
    p = removal.plan(str(f["Q8"]), panel, [])
    assert p["bytes"] == source_bytes("Q8") + 800 + len(CONFIG) + 100 + len(REV1)
    assert str(base.resolve()) in p["delete"] and p["keep"] == []
    removal.execute(str(f["Q8"]), "delete", panel, [])
    assert not base.exists() and not g.exists() and models.scan([str(panel)]) == []


def test_a_base_model_installed_on_its_own_keeps_the_files_that_builds_link_to(cache, tmp_path):
    """The base model is installed with its weights too: the scan lists it as a model of its own and the GGUF
    folder's part says so (own). The removal of the build keeps every base file. The removal of the base model
    deletes its weights and keeps the files that the build links to; the base folder is then a part of the build.
    The removal of the build then takes it."""
    panel, _, base, f = builds(cache, tmp_path, {**BASE_FILES, "model.safetensors": b"w" * 1000}, ("Q4",))
    bsnap = base / "snapshots" / REV1
    found = {m.path: m for m in models.scan([str(panel)])}
    assert set(found) == {str(f["Q4"]), str(bsnap)}
    assert found[str(f["Q4"])].parts == [{"repo": "org/m", "files": 2, "bytes": len(CONFIG) + 100, "own": True,
                                          "shared": 0}]
    p = removal.plan(str(f["Q4"]), panel, [])
    assert p["keep"] == ["2 files of org/m (it holds a model of its own)"] and str(base.resolve()) not in p["delete"]
    p = removal.plan(str(bsnap), panel, [])
    assert p["kind"] == "cache" and p["actions"] == ["delete"] and p["bytes"] == 1000 and not p["blocked"]
    assert p["keep"] == ["2 files of this model that the GGUF build m-GGUF-Q4 links to"]
    removal.execute(str(bsnap), "delete", panel, [])
    assert not (bsnap / "model.safetensors").exists() and not (base / "blobs" / digest(b"w" * 1000)).exists()
    assert (f["Q4"] / "config.json").read_bytes() == CONFIG and (f["Q4"] / "tokenizer.json").is_file()
    assert [m.path for m in models.scan([str(panel)])] == [str(f["Q4"])]
    removal.execute(str(f["Q4"]), "delete", panel, [])
    assert not base.exists()


def test_the_panel_lists_no_base_folder_and_refuses_its_removal(cache, tmp_path, monkeypatch):
    """/api/models lists the GGUF build only, with its parts; the plan and the removal of the base folder answer
    with the reason (409 for the removal) and delete nothing. A running GGUF download of another build of the same
    base model blocks the removal of the build that would take the base files."""
    from fastapi.testclient import TestClient
    from test_panel_families import fake_inventory

    from seventy.panel import app as panel_app

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    panel, _, base, f = builds(cache, tmp_path, variants=("Q4",))
    bsnap = str(base / "snapshots" / REV1)
    with TestClient(panel_app.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        listed = c.get("/api/models").json()
        assert [(m["path"], [p["repo"] for p in m["parts"]]) for m in listed] == [(str(f["Q4"]), ["org/m"])]
        assert "the GGUF build m-GGUF-Q4 uses the files" in c.post("/api/models/remove-plan",
                                                                   json={"path": bsnap}).json()["blocked"]
        r = c.post("/api/models/remove", json={"path": bsnap, "action": "delete"})
        assert r.status_code == 409 and "m-GGUF-Q4" in r.json()["detail"] and (base / "snapshots" / REV1).is_dir()
        running = [{"repo": "org/m-GGUF", "state": "running", "update": None,
                    "gguf": {"variant": "Q8", "base": "org/m", "mtp": None, "mmproj": None}}]
        monkeypatch.setattr(models.Downloads, "list", lambda self: running)
        plan = c.post("/api/models/remove-plan", json={"path": str(f["Q4"])}).json()
        assert plan["blocked"] == "a download of org/m-GGUF runs"
        running[0]["repo"] = "other/m-GGUF"
        plan = c.post("/api/models/remove-plan", json={"path": str(f["Q4"])}).json()
        assert plan["blocked"] == "a download of org/m runs"


def test_an_update_of_a_build_drops_the_old_base_file_that_nothing_uses(cache, tmp_path, monkeypatch):
    """An update of a GGUF build whose base model changed a file: the link points to the new file, and the old file
    leaves the cache, as the base folder is a part of the build (no model of its own on the Models page). When the
    base model is installed on its own, its old file stays (its snapshot uses it)."""
    for own in (False, True):
        root = tmp_path / ("own" if own else "part")
        cache_dir = root / "hub"
        monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
        new_config = json.dumps({"architectures": ["Y"]}).encode()
        old_base = {**BASE_FILES, **({"model.safetensors": b"w" * 30} if own else {})}
        gsnap = put(cache_dir, "org/m-GGUF", REV1, {"m-Q4.gguf": b"4" * 40})
        bsnap = put(cache_dir, "org/m", REV1, old_base)
        folder = models.gguf_link(root / "models", "org/m-GGUF", "Q4", {
            "m-Q4.gguf": gsnap / "m-Q4.gguf", "config.json": bsnap / "config.json",
            "tokenizer.json": bsnap / "tokenizer.json"})
        new_rev = "d" * 40
        hub = Hub({"org/m-GGUF": {REV1: {"m-Q4.gguf": b"4" * 40}},
                   "org/m": {REV1: old_base, new_rev: {**old_base, "config.json": new_config}}},
                  {"org/m-GGUF": REV1, "org/m": new_rev})
        stand_in(monkeypatch, hub, cache_dir)
        result = updates.check(folder)
        out = updates.fetch(folder, result, link_dirs=[str(root / "models")], cache=cache_dir)
        assert (folder / "config.json").read_bytes() == new_config
        old_blob = cache_dir / "models--org--m" / "blobs" / digest(CONFIG)
        assert old_blob.exists() is own, own
        assert [Path(b).name for b in out["removed"]] == ([] if own else [digest(CONFIG)])
        assert (folder / "tokenizer.json").read_bytes() == b"[]" * 50
