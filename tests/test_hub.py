"""Model names on the command line: folders, Hugging Face model IDs and the served model name."""

from pathlib import Path

import pytest

from seventy import hub


@pytest.fixture(autouse=True)
def hub_files(monkeypatch, tmp_path):
    """The Hub's file list of every repository (no network): files["owner/name"], else a safetensors checkpoint. The
    panel home (the GGUF model folders) is in tmp_path."""
    import huggingface_hub

    monkeypatch.setenv("SEVENTY_HOME", str(tmp_path / "home"))
    files: dict[str, list[str]] = {}

    class Api:
        def __init__(self, **kw):
            pass

        def list_repo_files(self, repo, **kw):
            return files.get(repo, ["config.json", "model.safetensors"])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    return files


@pytest.mark.parametrize("name, ok", [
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
])
def test_is_model_id(name, ok):
    assert hub.is_model_id(name) is ok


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
    """A model ID of GGUF files with several model variants would download all of them: it is refused with the
    variants and the name to give (owner/name:VARIANT), before any download. (A model ID with one variant gets the
    model folder of that variant: test_a_gguf_variant_becomes_one_model_folder.) A GGUF drafter repository and a
    safetensors repository download as before. When the Hub's file list cannot be read, a cached snapshot is used
    (offline), else both errors are reported."""
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **k: calls.append((repo, k)) or "/snap")
    monkeypatch.chdir(tmp_path)
    hub_files["unsloth/big-GGUF"] = ["README.md", "Big-UD-Q4_K_XL.gguf", "Big-Q8_0-00001-of-00002.gguf",
                                     "Big-Q8_0-00002-of-00002.gguf", "mmproj-F16.gguf", "mtp-Q8_0.gguf"]
    with pytest.raises(hub.ModelNotFound, match=r"holds 2 GGUF models \(Q4_K_XL, Q8_0\).*one model per folder: "
                                                r"give one of them as unsloth/big-GGUF:VARIANT, for example "
                                                r"--model unsloth/big-GGUF:Q4_K_XL"):
        hub.resolve("unsloth/big-GGUF")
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


def test_the_hub_check_the_download_and_the_engine_agree_on_a_projector_named_after_the_model(gguf_hub):
    """A repository whose projector files are named after the model (Model-mmproj-BF16.gguf, Model-mmproj-Q8_0.gguf):
    the Hub check lists the model files only as variants (a projector is no variant to give) and takes the BF16
    projector; a variant's download holds the model file and that projector; in the folder that it makes, the engine
    and the panel's folder check read one model with that projector as its vision tower."""
    import json

    from test_config import small_config
    from test_gguf import PROJECTOR_HEADER

    from seventy import gguf
    from seventy.panel import models as pm

    raw = small_config()
    raw["text_config"].update(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128)
    raw["text_config"]["rope_parameters"]["mrope_section"] = [11, 11, 10]
    gguf_hub.repos["owner/Big"] = {"files": dict(BASE, **{"config.json": json.dumps(raw)})}
    qwen = {"general.architecture": "qwen4exp"}
    files = {"README.md": "", "Tern-27B-Q2_0.gguf": qwen, "Tern-27B-Q2_0-mtp.gguf": qwen,
             "Tern-27B-PQ2_0-mtp.gguf": qwen, "Tern-27B-mmproj-BF16.gguf": PROJECTOR_HEADER,
             "Tern-27B-mmproj-Q8_0.gguf": PROJECTOR_HEADER}
    gguf_hub.repos["owner/Tern-GGUF"] = {"base": ["owner/Big"], "arch": "qwen4exp", "files": files}
    assert sorted(pm.gguf_variants(files)) == ["PQ2_0-mtp", "Q2_0", "Q2_0-mtp"]
    folder = Path(hub.resolve("owner/Tern-GGUF:Q2_0-mtp"))
    assert ("file", "owner/Tern-GGUF", "Tern-27B-mmproj-BF16.gguf") in gguf_hub.calls
    assert sorted(p.name for p in folder.glob("*.gguf")) == ["Tern-27B-Q2_0-mtp.gguf", "Tern-27B-mmproj-BF16.gguf"]
    assert [f.name for f in gguf.model_files(folder)[0]] == ["Tern-27B-Q2_0-mtp.gguf"]
    assert gguf.vision_file(folder).name == "Tern-27B-mmproj-BF16.gguf"
    info = pm.check(folder)
    assert not [r for r in info.reasons if "GGUF models" in r], info.reasons
    assert info.details["weights"] == "gguf" and info.details["vision"] is True
    with pytest.raises(hub.ModelNotFound, match=r"has no GGUF model 'BF16'"):
        hub.resolve("owner/Tern-GGUF:BF16")


def test_gguf_name():
    """A GGUF model on the Hub: owner/name:VARIANT, owner/name/SUBFOLDER or owner/name/PATH.gguf; other names are not
    GGUF names."""
    cases = [
        ("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL")),
        ("unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/", ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL")),
        ("owner/name/sub/Model-Q3_K_M.gguf", ("owner/name", "sub/Model-Q3_K_M.gguf")),
        ("owner/name:sub/Model-Q3_K_M.gguf", ("owner/name", "sub/Model-Q3_K_M.gguf")),
        ("owner/name", None), ("owner/name:", None), ("owner/name: Q8_0", None), ("owner/name:../Q8_0", None),
        ("owner/name//Q8_0", None), ("./models:Q8_0", None), ("/abs/path/x", None), ("owner/na--me:Q8_0", None),
    ]
    assert [hub.gguf_name(name) for name, _ in cases] == [want for _, want in cases]


@pytest.fixture
def gguf_hub(tmp_path, monkeypatch):
    """A Hub of GGUF repositories without network: repos[repo] = {"files": {path: GGUF metadata (dict) or text},
    "base": the model card's base model, "arch": the Hub's GGUF architecture}. snapshot_download and hf_hub_download
    write the files into tmp_path/cache (a GGUF file with its metadata) and are recorded in "calls"; a read of a file
    through HfFileSystem (a range read of a model file) fails the test. A repository with config.json gives the
    configuration of test_panel.hub_config."""
    import types

    import huggingface_hub
    from test_gguf import write_gguf
    from test_panel import hub_config

    from seventy.panel import models

    repos: dict[str, dict] = {}
    calls: list[tuple] = []
    cache = tmp_path / "cache"

    def repo_of(repo):
        if repo not in repos:
            raise FileNotFoundError(f"404 {repo}")
        return repos[repo]

    class Api:
        def __init__(self, **kw):
            pass

        def list_repo_files(self, repo, **kw):
            return list(repo_of(repo)["files"])

        def model_info(self, repo, **kw):
            r = repo_of(repo)
            return types.SimpleNamespace(
                siblings=[types.SimpleNamespace(rfilename=f, size=1000) for f in r["files"]], sha="abc",
                card_data=types.SimpleNamespace(base_model=r.get("base")),
                gguf={"architecture": r["arch"]} if r.get("arch") else None)

    def write(repo, f):
        target = cache / repo / f
        target.parent.mkdir(parents=True, exist_ok=True)
        content = repo_of(repo)["files"][f]
        if isinstance(content, dict):
            write_gguf(target, content, [("blk.0.ffn_up.weight", (32, 32), "F32", bytes(32 * 32 * 4))])
        else:
            target.write_text(content)
        return target

    def snapshot_download(repo, allow_patterns=None, local_files_only=False, **kw):
        calls.append(("snapshot", repo, tuple(allow_patterns or ()), local_files_only))
        if local_files_only:
            raise FileNotFoundError("not in the cache")
        for f in allow_patterns or repo_of(repo)["files"]:
            write(repo, f)
        return str(cache / repo)

    def hf_hub_download(repo, f, **kw):
        calls.append(("file", repo, f))
        return str(write(repo, f))

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            raise AssertionError(f"read {path} (remote_base_config is replaced)")

        def open(self, path, *a, **kw):
            raise AssertionError(f"read the model file {path} before its download")

    def base_config(fs, repo, endpoint=None, token=None):
        if "config.json" not in repo_of(repo)["files"]:
            raise FileNotFoundError(f"{repo}/config.json")
        return hub_config()

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(models, "remote_base_config", base_config)
    monkeypatch.chdir(tmp_path)
    return types.SimpleNamespace(repos=repos, calls=calls, home=tmp_path / "home")


BASE = {"config.json": "{}", "tokenizer.json": "{}", "generation_config.json": "{}", "vocab.json": "{}",
        "model-00001-of-00002.safetensors": ""}


def test_a_gguf_variant_becomes_one_model_folder(gguf_hub):
    """--model owner/name:VARIANT (or owner/name/SUBFOLDER, owner/name/FILE.gguf, any case) downloads that variant
    only, with the base model's configuration and tokenizer and the repository's vision projector file, and links them
    into one model folder of the panel home (the folder that the panel's Download makes). No model file is read before
    its download. A second start downloads nothing new into another folder; without the Hub the folder made before is
    used. An unknown or ambiguous name is refused with the variants. A model ID with one variant gets that variant;
    without a base model with a config.json it is refused before any download."""
    from seventy.panel.models import GGUF_SOURCE

    qwen = {"general.architecture": "qwen35"}
    gguf_hub.repos["owner/Big"] = {"files": BASE}
    gguf_hub.repos["unsloth/Big-GGUF"] = {"base": ["owner/Big"], "arch": "qwen35", "files": {
        "README.md": "", "UD-Q4_K_XL/Big-UD-Q4_K_XL-00001-of-00002.gguf": dict(qwen, **{"split.count": 2}),
        "UD-Q4_K_XL/Big-UD-Q4_K_XL-00002-of-00002.gguf": dict(qwen, **{"split.count": 2}),
        "Big-UD-Q3_K_XL.gguf": qwen, "Big-Q8_0.gguf": qwen, "mmproj-BF16.gguf": {"general.architecture": "clip"},
        "mmproj-F16.gguf": {"general.architecture": "clip"},
        "MTP/mtp-Big-Q8_0.gguf": {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1}}}
    models_dir = gguf_hub.home / "models"
    folder = hub.resolve("unsloth/Big-GGUF:UD-Q4_K_XL")
    assert folder == str(models_dir / "Big-GGUF-UD-Q4_K_XL")
    shards = ("UD-Q4_K_XL/Big-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL/Big-UD-Q4_K_XL-00002-of-00002.gguf")
    assert gguf_hub.calls == [("snapshot", "unsloth/Big-GGUF", shards, False),
                              ("file", "owner/Big", "config.json"), ("file", "owner/Big", "tokenizer.json"),
                              ("file", "owner/Big", "generation_config.json"),
                              ("file", "unsloth/Big-GGUF", "mmproj-F16.gguf")]
    names = sorted(p.name for p in (models_dir / "Big-GGUF-UD-Q4_K_XL").iterdir())
    assert names == sorted([GGUF_SOURCE, "Big-UD-Q4_K_XL-00001-of-00002.gguf", "Big-UD-Q4_K_XL-00002-of-00002.gguf",
                            "config.json", "tokenizer.json", "generation_config.json", "mmproj-F16.gguf"])
    for name in ("unsloth/Big-GGUF/UD-Q4_K_XL", "unsloth/Big-GGUF:ud-q4_k_xl",
                 "unsloth/Big-GGUF/UD-Q4_K_XL/Big-UD-Q4_K_XL-00002-of-00002.gguf"):
        assert hub.resolve(name) == folder
    assert hub.resolve("unsloth/Big-GGUF/Big-Q8_0.gguf") == str(models_dir / "Big-GGUF-Q8_0")
    gguf_hub.calls.clear()
    assert hub.resolve("unsloth/Big-GGUF:UD-Q3_K_XL", vision=False) == str(models_dir / "Big-GGUF-Q3_K_XL")
    assert [c for c in gguf_hub.calls if "mmproj" in str(c)] == []
    with pytest.raises(hub.ModelNotFound, match=r"has no GGUF model 'Q2_K' \(its variants: Q3_K_XL, Q8_0, "
                                                r"UD-Q4_K_XL\)"):
        hub.resolve("unsloth/Big-GGUF:Q2_K")
    gguf_hub.repos["owner/Two-GGUF"] = {"base": "owner/Big", "files": {"a/M-Q4_K_M.gguf": qwen,
                                                                       "b/M-Q4_K_M.gguf": qwen}}
    with pytest.raises(hub.ModelNotFound, match=r"'Q4_K_M' names 2 GGUF models of owner/Two-GGUF \(a/Q4_K_M, "
                                                r"b/Q4_K_M\)"):
        hub.resolve("owner/Two-GGUF:Q4_K_M")
    with pytest.raises(hub.ModelNotFound, match="not a folder; as a GGUF model on the Hub: cannot get the model "
                                                "models/qwen:x"):
        hub.resolve("models/qwen/x")

    gguf_hub.repos["owner/One-GGUF"] = {"base": "owner/Big", "files": {"One-Q4_K_M.gguf": qwen, "README.md": ""}}
    assert hub.resolve("owner/One-GGUF") == str(models_dir / "One-GGUF-Q4_K_M")
    gguf_hub.repos["owner/Lone-GGUF"] = {"files": {"Lone-Q4_K_M.gguf": qwen, "README.md": ""}}
    gguf_hub.calls.clear()
    with pytest.raises(hub.ModelNotFound, match="seventy cannot serve owner/Lone-GGUF:Q4_K_M: the model card names "
                                                "no base model with a config.json"):
        hub.resolve("owner/Lone-GGUF")
    assert gguf_hub.calls == []

    gguf_hub.repos.clear()
    assert hub.resolve("unsloth/Big-GGUF:UD-Q4_K_XL") == folder
    assert hub.resolve("unsloth/Big-GGUF/Big-UD-Q3_K_XL.gguf") == str(models_dir / "Big-GGUF-Q3_K_XL")
    assert hub.resolve("owner/One-GGUF") == str(models_dir / "One-GGUF-Q4_K_M")
    with pytest.raises(hub.ModelNotFound, match=r"cannot get the model unsloth/Big-GGUF:BF16 from the Hugging Face "
                                                r"Hub \(FileNotFoundError: 404 unsloth/Big-GGUF\), and .*models has no "
                                                r"model folder of it"):
        hub.resolve("unsloth/Big-GGUF:BF16")


def test_a_build_with_a_shared_ngram_table_becomes_one_model_folder(gguf_hub):
    """ISTA-DASLab's layout: each build is file 1 of 2 of its split model, and file 2 (the n-gram table, the same for
    every build) is in ngram/. --model owner/name:VARIANT downloads the build and the largest table and links the table
    as the build's NAME-00002-of-00002.gguf (their README's layout): the engine reads one model of two files there."""
    from seventy import gguf

    qwen = {"general.architecture": "qwen4exp", "split.count": 2, "split.no": 0, "split.tensors.count": 2}
    table = {"split.count": 2, "split.no": 1, "split.tensors.count": 2}
    gguf_hub.repos["owner/Big"] = {"files": BASE}
    gguf_hub.repos["ista/Big-GGUF"] = {"base": "owner/Big", "arch": "qwen4exp", "files": {
        "Big-Q4_K_S-00001-of-00002.gguf": qwen, "Big-IQ2_S-00001-of-00002.gguf": qwen,
        "ngram/Big-ngram-BF16.gguf": table, "ngram/Big-ngram-Q8_0.gguf": table, "README.md": ""}}
    folder = Path(hub.resolve("ista/Big-GGUF:Q4_K_S", vision=False))
    assert folder == gguf_hub.home / "models" / "Big-GGUF-Q4_K_S"
    assert ("snapshot", "ista/Big-GGUF", ("Big-Q4_K_S-00001-of-00002.gguf", "ngram/Big-ngram-BF16.gguf"),
            False) in gguf_hub.calls
    second = folder / "Big-Q4_K_S-00002-of-00002.gguf"
    assert second.is_symlink() and second.resolve().name == "Big-ngram-BF16.gguf"
    main, mtp = gguf.model_files(folder)
    assert [f.name for f in main] == ["Big-Q4_K_S-00001-of-00002.gguf", "Big-Q4_K_S-00002-of-00002.gguf"]
    assert mtp == []
    with pytest.raises(hub.ModelNotFound, match="has no GGUF model 'BF16'"):
        hub.resolve("ista/Big-GGUF:BF16")


def test_a_mixed_repository_gives_its_safetensors_model_or_a_named_gguf_build(gguf_hub, monkeypatch):
    """A repository with a safetensors model (config.json at its top) and GGUF builds beside it: --model owner/name
    gives the safetensors model without the GGUF files; a named GGUF variant (owner/name:VARIANT or the path of its
    file) gives the model folder of that GGUF build, with the repository's own configuration and tokenizer."""
    import huggingface_hub

    qwen = {"general.architecture": "qwen35"}
    gguf_hub.repos["owner/Mixed"] = {"files": {**BASE, "model-00002-of-00002.safetensors": "",
                                               "gguf/Mixed-Q4_K_M.gguf": qwen, "gguf/Mixed-Q8_0.gguf": qwen,
                                               "mmproj-BF16.gguf": {"general.architecture": "clip"}}}
    fixture_snapshot = huggingface_hub.snapshot_download
    whole = []

    def snapshot_download(repo, allow_patterns=None, ignore_patterns=None, **kw):
        if allow_patterns is None:
            whole.append((repo, ignore_patterns))
            return "/snap"
        return fixture_snapshot(repo, allow_patterns=allow_patterns, **kw)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    assert hub.resolve("owner/Mixed") == "/snap" and whole == [("owner/Mixed", ["*.gguf"])]
    folder = Path(hub.resolve("owner/Mixed:Q4_K_M"))
    assert sorted(p.name for p in folder.glob("*.gguf")) == ["Mixed-Q4_K_M.gguf", "mmproj-BF16.gguf"]
    assert (folder / "config.json").exists() and (folder / "tokenizer.json").exists()
    assert hub.resolve("owner/Mixed/gguf/Mixed-Q4_K_M.gguf") == str(folder)
    assert ("snapshot", "owner/Mixed", ("gguf/Mixed-Q4_K_M.gguf",), False) in gguf_hub.calls
    assert whole == [("owner/Mixed", ["*.gguf"])]


def test_a_gguf_variant_takes_an_mtp_file_only_when_it_has_no_mtp_layer(gguf_hub):
    """With --draft-model mtp, a variant without llama.cpp's nextn layer gets the repository's MTP file; a variant of
    a nemochonk or qwen4exp model without one in its repository gets the MTP file of ggml-org's GGUF repository of the
    base model (AtomicChat's Nano builds); a variant with the layer in its model file gets none. Without
    --draft-model mtp no MTP file is downloaded."""
    gguf_hub.repos["owner/Big"] = {"files": BASE}
    mtp = {"general.architecture": "qwen35", "qwen35.nextn_predict_layers": 1}
    gguf_hub.repos["unsloth/Big-GGUF"] = {"base": "owner/Big", "files": {
        "Big-Q8_0.gguf": {"general.architecture": "qwen35"}, "Big-Q6_K.gguf": mtp,
        "MTP/mtp-Big-BF16.gguf": mtp, "MTP/mtp-Big-Q8_0.gguf": mtp}}
    folder = hub.resolve("unsloth/Big-GGUF:Q8_0", draft_mtp=True)
    assert ("file", "unsloth/Big-GGUF", "MTP/mtp-Big-Q8_0.gguf") in gguf_hub.calls
    assert (gguf_hub.home / "models" / "Big-GGUF-Q8_0" / "mtp-Big-Q8_0.gguf").is_file()
    from seventy.config import has_mtp

    assert has_mtp(folder)
    gguf_hub.calls.clear()
    hub.resolve("unsloth/Big-GGUF:Q6_K", draft_mtp=True)
    assert [c for c in gguf_hub.calls if "mtp" in str(c)] == []

    gguf_hub.repos["mistralai/Nano"] = {"files": BASE}
    nano = {"general.architecture": "nemochonk"}
    gguf_hub.repos["AtomicChat/Nano-GGUF"] = {"base": ["mistralai/Nano"], "arch": "nemochonk", "files": {
        "Nano-Q3_K_M/Nano-Q3_K_M.gguf": nano, "mmproj-Nano-BF16.gguf": {"general.architecture": "clip"}}}
    gguf_hub.repos["ggml-org/Nano-GGUF"] = {"files": {
        "Nano-MXFP4.gguf": nano, "mtp-Nano-BF16.gguf": dict(nano, **{"nemochonk.nextn_predict_layers": 1}),
        "mtp-Nano-Q8_0.gguf": dict(nano, **{"nemochonk.nextn_predict_layers": 1})}}
    gguf_hub.calls.clear()
    folder = hub.resolve("AtomicChat/Nano-GGUF:Q3_K_M")
    assert folder == str(gguf_hub.home / "models" / "Nano-GGUF-Nano-Q3_K_M")
    assert [c for c in gguf_hub.calls if "mtp" in str(c)] == []
    assert hub.resolve("AtomicChat/Nano-GGUF:Q3_K_M", draft_mtp=True) == folder
    assert gguf_hub.calls[-1] == ("file", "ggml-org/Nano-GGUF", "mtp-Nano-Q8_0.gguf")
    assert has_mtp(folder)


def test_a_gguf_drafter_repository_is_not_a_model(gguf_hub):
    """A GGUF repository with a drafter file and no model variant, named with a variant, is refused (it is a
    --draft-model); a repository without GGUF files with a variant too."""
    gguf_hub.repos["owner/Big"] = {"files": BASE}
    gguf_hub.repos["owner/Big-DSpark-GGUF"] = {"base": "owner/Big", "files": {"Big-DSpark-Q8_0.gguf": {
        "general.architecture": "qwen3_dspark"}}}
    with pytest.raises(hub.ModelNotFound, match="holds a GGUF drafter, not a model"):
        hub.resolve("owner/Big-DSpark-GGUF:Q8_0")
    with pytest.raises(hub.ModelNotFound, match="owner/Big has no GGUF files"):
        hub.resolve("owner/Big:Q8_0")


def test_the_panel_home_defaults_to_the_state_folder_of_the_user(monkeypatch, tmp_path):
    """Without SEVENTY_HOME, the panel home is $XDG_STATE_HOME/seventy, else ~/.local/state/seventy."""
    monkeypatch.delenv("SEVENTY_HOME", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert hub.default_home() == tmp_path / ".local" / "state" / "seventy"
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    assert hub.default_home() == tmp_path / "state" / "seventy"
    monkeypatch.setenv("SEVENTY_HOME", str(tmp_path / "own"))
    assert hub.default_home() == tmp_path / "own"
