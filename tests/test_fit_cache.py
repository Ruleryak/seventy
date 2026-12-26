"""The fit results of the Models page are kept, and the user starts every check: a Hub check is kept on disk for
seven days, the GPU columns of an installed model are computed once (also across panel restarts) until its files
change, the Recommended tab reads the rows that ship with seventy, Refresh of the Settings page runs only on its
click, and the panel does no fit work at its start."""

import json
import threading
import time

import pytest
from test_hub_fit import RangeFile, qwen_files
from test_panel_families import MINICPM5, V100_CUDA, fake_inventory, skeleton
from test_panel_models_page import LOCAL, hub_config

from seventy.panel import fitcache, guided, hardware, models, planner


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache for the scan."""
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


def _app(tmp_path):
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    return TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL)


def _hub(monkeypatch) -> dict:
    """A mocked Hub with one safetensors repository; counts its requests (info: model_info, open: weight files)."""
    import huggingface_hub

    weights = qwen_files()
    index = {"weight_map": {n: f for f, (h, _) in weights.items()
                            for n in json.loads(h[8:]) if n != "__metadata__"}}
    small = {"config.json": json.dumps(hub_config()), "model.safetensors.index.json": json.dumps(index)}
    sizes = {**{n: len(t) for n, t in small.items()}, "tokenizer.json": 11 << 20,
             **{n: size for n, (_, size) in weights.items()}}
    calls = {"info": 0, "open": 0}

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            calls["info"] += 1
            return type("I", (), {"siblings": [type("S", (), {"rfilename": k, "size": v})() for k, v in sizes.items()],
                                  "card_data": None, "sha": "a" * 40})()

    class Fs:
        def __init__(self, endpoint=None, token=None, **kw):
            pass

        def read_text(self, path):
            return small[path.split("/", 2)[2]]

        def open(self, path, mode="rb", **kw):
            name = path.split("/", 2)[2]
            calls["open"] += 1
            return RangeFile(weights[name][0], weights[name][1], [])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    return calls


def test_a_second_check_comes_from_the_disk_with_no_hub_request(monkeypatch, tmp_path, cache):
    """The second Check of a repository, also after a restart of the panel, gives the kept result with no request to
    the Hub: no model_info, no header read."""
    calls = _hub(monkeypatch)
    with _app(tmp_path) as c:
        first = c.post("/api/models/check-remote", json={"repo": "o/qwen"}).json()
    assert calls["info"] >= 1 and calls["open"] >= 2 and first["details"]["rows"]
    calls.update(info=0, open=0)
    with _app(tmp_path) as c:
        t0 = time.monotonic()
        second = c.post("/api/models/check-remote", json={"repo": "o/qwen"}).json()
        took = time.monotonic() - t0
    assert calls == {"info": 0, "open": 0} and took < 1.0
    assert second["details"]["rows"] == first["details"]["rows"] and second["details"]["cached"] > 0


def test_a_kept_check_goes_after_seven_days(tmp_path):
    """A kept Hub check stays for fitcache.HUB_DAYS days and then goes, so the next Check reads the headers again."""
    fits = fitcache.FitCache(tmp_path)
    t0 = 1_000_000.0
    fits.hub_put("k", {"name": "o/qwen"}, now=t0)
    assert fits.hub_get("k", now=t0 + 7 * 86400 - 1) == {"name": "o/qwen"}
    assert fits.hub_get("k", now=t0 + 7 * 86400 + 1) is None
    assert fits.hub_get("k", now=t0 + 1) is None


def test_installed_fit_is_computed_once_and_again_after_its_files_change(monkeypatch, tmp_path, cache):
    """The GPU columns of an installed model are computed once and kept on disk: a second request and a panel
    restart compute nothing; a change of the model's files (an update) computes them again, once."""
    folder = skeleton(MINICPM5, cache)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    real, counted = planner.count_plans, []
    monkeypatch.setattr(planner, "count_plans", lambda *a, **k: counted.append(a[0]) or real(*a, **k))
    with _app(tmp_path) as c:
        path = next(m["path"] for m in c.get("/api/models").json() if m["name"] == MINICPM5)
        one = c.post("/api/models/plans", json={"paths": [path]}).json()[path]
        assert c.post("/api/models/plans", json={"paths": [path]}).json()[path]["rows"] == one["rows"]
    with _app(tmp_path) as c:
        c.get("/api/models")
        assert c.post("/api/models/plans", json={"paths": [path]}).json()[path]["rows"] == one["rows"]
    assert counted == [path]
    (folder / "generation_config.json").write_text('{"temperature": 0.5}')
    with _app(tmp_path) as c:
        c.get("/api/models")
        c.post("/api/models/plans", json={"paths": [path]})
        c.post("/api/models/plans", json={"paths": [path]})
    assert counted == [path, path]


def test_recommended_rows_come_from_the_shipped_data(monkeypatch):
    """The Recommended tab's rows of a V100 32 GB machine are the shipped rows: no computation (catalog_rows) and no
    request; the shipped rows are those of build_catalog_rows, and a count's row does not depend on the GPU count."""
    import huggingface_hub

    def refuse(*a, **k):
        raise AssertionError("a computation or a request for a shipped row")

    shipped = models.shipped_rows()
    want = models.build_catalog_rows(shipped["revisions"])
    assert json.loads(json.dumps(want)) == shipped
    assert set(shipped["revisions"]) == {r["key"] for r in models.RECOMMENDED}
    monkeypatch.setattr(models, "catalog_rows", refuse)
    monkeypatch.setattr(huggingface_hub, "HfApi", refuse)
    got = {e["key"]: e for e in models.recommended([], None, V100_CUDA, 4, 100 << 30)}
    for r in models.RECOMMENDED:
        assert got[r["key"]]["rows"] == shipped["classes"][str(V100_CUDA)][r["key"]][:4], r["key"]
    monkeypatch.undo()
    entry = next(r for r in models.RECOMMENDED if r["key"] == "27b")
    assert models.catalog_rows(entry, V100_CUDA, 3) == shipped["classes"][str(V100_CUDA)]["27b"][:3]


def test_refresh_runs_only_on_its_click(monkeypatch, tmp_path, cache):
    """The panel's start and the Recommended tab make no request for the recommended builds; Refresh asks for the
    revision of each one and reads the headers only of a build whose revision changed, and the Recommended tab then
    shows that build's new rows, also after a restart."""
    import huggingface_hub

    asked = []
    shipped = models.shipped_rows()["revisions"]

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            asked.append(repo)
            key = next(r["key"] for r in models.RECOMMENDED if r["repo"] == repo)
            return type("I", (), {"sha": "b" * 40 if key == "27b" else shipped[key]})()

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    new = [{"gpus": n, "state": "yes", "tokens": 1000 * n} for n in range(1, 5)]
    checked = []

    def check(repo, *a, **k):
        checked.append((repo, k.get("use_catalog")))
        return models.ModelInfo(repo, repo, "target", True, 1, [], {"rows": new})

    monkeypatch.setattr(models, "check_remote", check)
    with _app(tmp_path) as c:
        c.get("/api/catalog")
        assert asked == []
        r = c.post("/api/catalog/refresh").json()
        assert r["refreshed"] == ["27b"] and not r["failed"]
    assert len(asked) == len(models.RECOMMENDED)
    assert checked == [("QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4", False)]
    with _app(tmp_path) as c:
        rows = next(e for e in c.get("/api/catalog").json()["entries"] if e["key"] == "27b")["rows"]
    assert rows == new


def test_the_panel_does_no_fit_work_at_its_start(monkeypatch, tmp_path, cache):
    """At its start the panel plans nothing in the background: no count_plans, no Guided choices, no thread for it."""
    skeleton(MINICPM5, cache)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    work = []
    monkeypatch.setattr(planner, "count_plans", lambda *a, **k: work.append("plans") or [])
    monkeypatch.setattr(guided, "choices", lambda *a, **k: work.append("guided") or {})
    with _app(tmp_path):
        time.sleep(1.0)
        names = {t.name for t in threading.enumerate()}
    assert work == [] and "plan-warm" not in names
