"""Model names on the command line: folders, Hugging Face model IDs and the served model name."""

import pytest

from seventy import hub


@pytest.fixture(autouse=True)
def hub_files(monkeypatch):
    """The Hub's file list of every repository (no network): files["owner/name"], else a safetensors checkpoint."""
    import huggingface_hub

    files: dict[str, list[str]] = {}

    class Api:
        def __init__(self, **kw):
            pass

        def list_repo_files(self, repo, **kw):
            return files.get(repo, ["config.json", "model.safetensors"])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    return files


def test_is_model_id():
    cases = [
        ("QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4", True),
        ("incoai/Qwen3.8-27B-DFlash2", True),
        ("owner/name_1.0", True),
        ("name-only", False),
        ("/abs/path", False),
        ("./models/x", False),
        ("a/b/c", False),
        ("~/models", False),
        ("owner/na..me", False),
        ("owner/na--me", False),
        ("owner/", False),
        ("owner/name with space", False),
    ]
    assert [hub.is_model_id(name) for name, _ in cases] == [ok for _, ok in cases]


def test_resolve_keeps_a_folder_and_does_not_call_the_hub(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("called the Hub"))
    folder = tmp_path / "owner" / "name"
    folder.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert hub.resolve(str(folder)) == str(folder)
    assert hub.resolve("owner/name") == "owner/name"


def test_resolve_gets_a_model_id_from_snapshot_download(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    snap = tmp_path / "hub" / "models--owner--name" / "snapshots" / "abc123"
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **k: calls.append(repo) or str(snap))
    monkeypatch.chdir(tmp_path)
    assert hub.resolve("owner/name") == str(snap)
    assert calls == ["owner/name"]


def test_resolve_errors(tmp_path, monkeypatch):
    import huggingface_hub

    def fail(repo, **k):
        raise OSError("offline and not in the cache")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(hub.ModelNotFound, match="drafter owner/name.*offline"):
        hub.resolve("owner/name", "drafter")
    with pytest.raises(hub.ModelNotFound, match="not a folder"):
        hub.resolve(str(tmp_path / "missing"))


def test_served_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    snap = tmp_path / "hub" / "models--QUASAR-QAT--Qwen3.8-27B-QUASAR-NVFP4" / "snapshots" / "0123abcd"
    assert hub.served_name(str(snap), str(snap)) == "Qwen3.8-27B-QUASAR-NVFP4"
    assert hub.served_name("QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4", str(snap)) == "Qwen3.8-27B-QUASAR-NVFP4"
    assert hub.served_name("owner/name", str(tmp_path / "elsewhere")) == "name"
    local = tmp_path / "models" / "qwen-27b"
    assert hub.served_name(str(local) + "/", str(local) + "/") == "qwen-27b"


def test_a_gguf_repository_is_refused_before_any_download(tmp_path, monkeypatch, hub_files):
    """A model ID of GGUF files with several model variants would download all of them, and one without the base
    model's config.json could not start: both are refused with the variants and the way to get one, before any
    download. A GGUF drafter repository and a safetensors repository download as before. When the Hub's file list
    cannot be read, a cached snapshot is used (offline), else both errors are reported."""
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **k: calls.append((repo, k)) or "/snap")
    monkeypatch.chdir(tmp_path)
    hub_files["unsloth/big-GGUF"] = ["README.md", "Big-UD-Q4_K_XL.gguf", "Big-Q8_0-00001-of-00002.gguf",
                                     "Big-Q8_0-00002-of-00002.gguf", "mmproj-F16.gguf", "mtp-Q8_0.gguf"]
    with pytest.raises(hub.ModelNotFound, match=r"holds 2 GGUF models \(Q4_K_XL, Q8_0\).*one model per folder"):
        hub.resolve("unsloth/big-GGUF")
    hub_files["owner/one-GGUF"] = ["One-Q4_K_M.gguf", "README.md"]
    with pytest.raises(hub.ModelNotFound, match="without the base model's config.json"):
        hub.resolve("owner/one-GGUF")
    assert calls == []
    hub_files["owner/drafter-GGUF"] = ["Model-DSpark.gguf"]
    hub_files["owner/with-config-GGUF"] = ["config.json", "tokenizer.json", "One-Q4_K_M.gguf"]
    assert hub.resolve("owner/drafter-GGUF", "drafter") == "/snap" and hub.resolve("owner/with-config-GGUF") == "/snap"
    assert hub.resolve("owner/name") == "/snap" and [c[0] for c in calls] == ["owner/drafter-GGUF",
                                                                           "owner/with-config-GGUF", "owner/name"]

    class Offline:
        def __init__(self, **kw):
            pass

        def list_repo_files(self, repo, **kw):
            raise ConnectionError("no network")

    monkeypatch.setattr(huggingface_hub, "HfApi", Offline)
    calls.clear()
    assert hub.resolve("owner/name") == "/snap" and calls == [("owner/name", {"local_files_only": True})]

    def nothing(repo, **k):
        raise FileNotFoundError("not in the cache")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", nothing)
    with pytest.raises(hub.ModelNotFound, match="its file list: ConnectionError: no network; the cache: "
                                                "FileNotFoundError: not in the cache"):
        hub.resolve("owner/name")


def test_a_gguf_folder_with_two_models_is_refused(tmp_path):
    """A GGUF folder with the files of two models (not the parts of one split model) is refused with their names;
    the engine never takes the first one. A split model, its MTP file and the vision projector are one model."""
    from test_gguf import write_gguf

    from seventy import gguf

    one = tmp_path / "one"
    one.mkdir()
    for k in (1, 2):
        write_gguf(one / f"M-Q8_0-0000{k}-of-00002.gguf", {"general.architecture": "qwen35", "split.count": 2},
                   [(f"blk.{k}.ffn_up.weight", (32, 32), "F32", bytes(32 * 32 * 4))])
    write_gguf(one / "mmproj-F16.gguf", {"general.architecture": "clip"}, [("v.w", (32, 32), "F32", bytes(4096))])
    assert len(gguf.model_files(one)[0]) == 2
    write_gguf(one / "Other-Q4_K_M.gguf", {"general.architecture": "qwen35"},
               [("blk.0.ffn_up.weight", (32, 32), "F32", bytes(32 * 32 * 4))])
    with pytest.raises(ValueError, match=r"holds 2 GGUF models \(M-Q8_0, Other-Q4_K_M\)"):
        gguf.model_files(one)
