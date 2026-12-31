"""LoRA adapters from the command line and the API: --lora-modules (names, paths, the header check), the request
fields (vLLM's model name, llama.cpp's lora list) and the listing endpoints. No model files and no GPU."""

import json

import pytest
from safetensors.torch import save_file

from fields_app import EOS, ids, make_app
from seventy import __main__ as cli
from seventy.api.server import lora_request
from test_expert_disk_plan import minicpm5_q4km  # noqa: F401
from test_lora import QWEN, rnd

ADAPTERS = ["tone", "law"]
CHAT = {"messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.parametrize("body,stack,named", [
    ({}, (), None),
    ({"model": "m"}, (), None),
    ({"model": "law"}, (("law", 1.0),), "law"),
    ({"lora": []}, (), None),
    ({"lora": [{"id": 1, "scale": 0.5}]}, (("law", 0.5),), None),
    ({"lora": [{"name": "tone", "scale": 2}, {"id": 1, "scale": -1.0}]}, (("tone", 2.0), ("law", -1.0)), None),
    ({"lora": [{"id": 0}, {"name": "law", "scale": 1.0}]}, (("law", 1.0),), None),
    ({"lora": [{"id": 0, "name": "tone", "scale": 1.0}]}, (("tone", 1.0),), None),
])
def test_request_stacks(body, stack, named):
    """The model field names an adapter (scale 1) or not (the base model); the lora list gives a stack by id or name,
    a missing scale is 0 (llama.cpp), and [] is the default stack (empty)."""
    assert lora_request(body, ADAPTERS) == (stack, named)


@pytest.mark.parametrize("body,adapters,words", [
    ({"lora": [{"id": 2, "scale": 1.0}]}, ADAPTERS, "no adapter has the id 2 (loaded: 0 = tone, 1 = law)"),
    ({"lora": [{"name": "art", "scale": 1.0}]}, ADAPTERS, "no adapter has the name 'art'"),
    ({"lora": [{"id": True, "scale": 1.0}]}, ADAPTERS, "no adapter has the id True"),
    ({"lora": [{"id": 0, "name": "law"}]}, ADAPTERS, "the id 0 is the adapter tone, not law"),
    ({"lora": [{"id": 0, "scale": 1}, {"name": "tone", "scale": 1}]}, ADAPTERS, "tone is in the list twice"),
    ({"lora": [{"scale": 1.0}]}, ADAPTERS, "needs an id or a name"),
    ({"lora": [{"id": 0, "scale": "1"}]}, ADAPTERS, "scale must be a number"),
    ({"lora": {"id": 0}}, ADAPTERS, "must be a list"),
    ({"model": "tone", "lora": []}, ADAPTERS, "names the adapter tone already"),
    ({"lora": [{"id": 0, "scale": 1.0}]}, [], "this server has no LoRA adapters"),
    ({"lora": [{"id": i, "scale": 1.0} for i in range(9)]}, [f"a{i}" for i in range(9)], "at most 8 adapters"),
])
def test_request_refusals_name_the_reason(body, adapters, words):
    with pytest.raises(ValueError, match="^lora") as e:
        lora_request(body, adapters)
    assert words in str(e.value)


@pytest.fixture
def app(tmp_path, monkeypatch):
    client, engine = make_app(tmp_path, monkeypatch, lora_modules=(("tone", "/path/to/tone"), ("law", "/path/to/law")))
    with client:
        engine.reply = ids("c d") + [EOS]
        yield client, engine


def test_models_and_adapter_lists(app):
    """/v1/models has a card for each adapter (vLLM: root = path, parent = the served model); GET /lora-adapters has
    llama.cpp's form with the name; POST /lora-adapters (global scales) is refused with the reason."""
    client, _ = app
    cards = client.get("/v1/models").json()["data"]
    assert [c["id"] for c in cards] == ["m", "tone", "law"]
    assert cards[2] == {"id": "law", "object": "model", "created": 0, "owned_by": "seventy", "root": "/path/to/law",
                        "parent": "m", "max_model_len": 256}
    assert client.get("/lora-adapters").json() == [
        {"id": 0, "name": "tone", "path": "/path/to/tone", "scale": 0.0, "task_name": "", "prompt_prefix": ""},
        {"id": 1, "name": "law", "path": "/path/to/law", "scale": 0.0, "task_name": "", "prompt_prefix": ""}]
    r = client.post("/lora-adapters", json=[{"id": 0, "scale": 1.0}])
    assert r.status_code == 400 and "lora field" in r.json()["error"]["message"]


def test_requests_carry_their_stack_and_the_reply_names_the_adapter(app):
    client, engine = app
    r = client.post("/v1/chat/completions", json={**CHAT, "model": "law"})
    assert r.status_code == 200 and r.json()["model"] == "law" and engine.params[-1].lora == (("law", 1.0),)
    r = client.post("/v1/completions", json={"prompt": "a b", "model": "m", "lora": [{"id": 0, "scale": 0.5}]})
    assert r.status_code == 200 and r.json()["model"] == "m" and engine.params[-1].lora == (("tone", 0.5),)
    lines = client.post("/v1/chat/completions", json={**CHAT, "model": "tone", "stream": True}).text.splitlines()
    chunks = [json.loads(x[6:]) for x in lines if x.startswith("data: {")]
    assert chunks and all(c["model"] == "tone" for c in chunks)
    r = client.post("/v1/chat/completions", json={**CHAT, "model": "anything"})
    assert r.status_code == 200 and r.json()["model"] == "m" and engine.params[-1].lora == ()
    n = len(engine.params)
    r = client.post("/v1/chat/completions", json={**CHAT, "lora": [{"id": 5, "scale": 1.0}]})
    assert r.status_code == 400 and "id 5" in r.json()["error"]["message"] and len(engine.params) == n



def test_adapters_load_and_unload_while_the_engine_runs(app, monkeypatch):
    """vLLM's POST /v1/load_lora_adapter and /v1/unload_lora_adapter (their fields, replies and refusals): a loaded
    adapter gets the next id and is listed and usable at once; the engine's refusal (a load that does not fit) is
    HTTP 400 with its reason and changes nothing; an unloaded adapter's id stays free, requests that name it run the
    base model or are refused; load_inplace unloads and loads again; the global scales stay refused."""
    from seventy import hub, lora

    client, engine = app
    monkeypatch.setattr(hub, "resolve_lora", lambda spec: spec)
    monkeypatch.setattr(lora, "plan", lambda path, family, raw: None)
    r = client.post("/v1/load_lora_adapter", json={"lora_name": "art", "lora_path": "/path/to/art"})
    assert r.status_code == 200 and r.text == "Success: LoRA adapter 'art' added successfully."
    assert engine.lora_calls[-1] == ("lora_load", "art", "/path/to/art")
    assert [c["id"] for c in client.get("/v1/models").json()["data"]] == ["m", "tone", "law", "art"]
    assert client.get("/lora-adapters").json()[2]["id"] == 2
    r = client.post("/v1/completions", json={"prompt": "a b", "lora": [{"id": 2, "scale": 0.5}]})
    assert r.status_code == 200 and engine.params[-1].lora == (("art", 0.5),)
    r = client.post("/v1/load_lora_adapter", json={"lora_name": "art", "lora_path": "/path/to/art"})
    assert r.status_code == 400 and "has already been loaded" in r.json()["error"]["message"]
    r = client.post("/v1/load_lora_adapter", json={"lora_name": "art"})
    assert r.status_code == 400 and r.json()["error"]["message"] == "Both 'lora_name' and 'lora_path' must be provided."
    engine.lora_reasons["lora_load"] = "adapter big: the adapter needs 900.0 MiB of GPU memory on each GPU"
    r = client.post("/v1/load_lora_adapter", json={"lora_name": "big", "lora_path": "/path/to/big"})
    assert r.status_code == 400 and "needs 900.0 MiB" in r.json()["error"]["message"]
    assert [a["name"] for a in client.get("/lora-adapters").json()] == ["tone", "law", "art"]
    del engine.lora_reasons["lora_load"]
    r = client.post("/v1/unload_lora_adapter", json={"lora_name": "law"})
    assert r.status_code == 200 and r.text == "Success: LoRA adapter 'law' removed successfully."
    assert engine.lora_calls[-1] == ("lora_unload", "law")
    assert [(a["id"], a["name"]) for a in client.get("/lora-adapters").json()] == [(0, "tone"), (2, "art")]
    r = client.post("/v1/chat/completions", json={**CHAT, "lora": [{"id": 1, "scale": 1.0}]})
    assert r.status_code == 400
    assert "no adapter has the id 1 (loaded: 0 = tone, 2 = art)" in r.json()["error"]["message"]
    r = client.post("/v1/chat/completions", json={**CHAT, "model": "law"})
    assert r.status_code == 200 and r.json()["model"] == "m" and engine.params[-1].lora == ()
    r = client.post("/v1/unload_lora_adapter", json={"lora_name": "law"})
    assert r.status_code == 404 and r.json()["error"]["message"] == "The lora adapter 'law' cannot be found."
    r = client.post("/v1/unload_lora_adapter", json={})
    assert r.status_code == 400 and "'lora_name' needs to be provided" in r.json()["error"]["message"]
    r = client.post("/v1/load_lora_adapter", json={"lora_name": "tone", "lora_path": "/path/to/tone2",
                                                   "load_inplace": True})
    assert r.status_code == 200 and engine.lora_calls[-2:] == [("lora_unload", "tone"),
                                                               ("lora_load", "tone", "/path/to/tone2")]
    assert [(a["id"], a["name"], a["path"]) for a in client.get("/lora-adapters").json()] == [
        (2, "art", "/path/to/art"), (3, "tone", "/path/to/tone2")]
    r = client.post("/v1/load_lora_adapter", json={"lora_name": "m", "lora_path": "/path/to/m"})
    assert r.status_code == 400 and "served model's name" in r.json()["error"]["message"]
    assert client.post("/lora-adapters", json=[{"id": 0, "scale": 1.0}]).status_code == 400


def test_request_ids_of_unloaded_adapters_are_refused():
    """lora_request with an unloaded adapter's id (None in the list): the id is refused, the others keep theirs, and
    a model field of None names no adapter."""
    adapters = ["tone", None, "law"]
    assert lora_request({"lora": [{"id": 2, "scale": 1.0}]}, adapters) == ((("law", 1.0),), None)
    assert lora_request({"model": None}, adapters) == ((), None)
    with pytest.raises(ValueError, match="no adapter has the id 1"):
        lora_request({"lora": [{"id": 1, "scale": 1.0}]}, adapters)
    with pytest.raises(ValueError, match="this server has no LoRA adapters"):
        lora_request({"lora": [{"id": 0, "scale": 1.0}]}, [None])

def adapter_folder(path, q_rows=24):
    """A PEFT adapter on layer 3's q_proj of the QWEN stand-in model (16 inputs, q_rows outputs)."""
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "peft_type": "LORA"}))
    save_file({"base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": rnd(4, 16),
               "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": rnd(q_rows, 4)},
              str(path / "adapter_model.safetensors"))
    return path


def test_command_line_adapters(tmp_path):
    """--lora-modules takes NAME=PATH, PATH (the folder name) and vLLM's JSON items; it refuses a name twice, the
    served model's name, a path that is no adapter and an adapter for a model of no family."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(QWEN))
    a, b = adapter_folder(tmp_path / "tone"), adapter_folder(tmp_path / "law")
    got, problem = cli._lora_modules([f"x={a}", str(b), json.dumps({"name": "y", "path": str(a)})], str(model), "m")
    assert problem is None and got == (("x", str(a)), ("law", str(b)), ("y", str(a)))
    assert cli._lora_modules(None, str(model), "m") == (None, None)
    assert "a name of its own" in cli._lora_modules([f"x={a}", f"x={b}"], str(model), "m")[1]
    assert "served model's name" in cli._lora_modules([f"m={a}"], str(model), "m")[1]
    assert "not a LoRA adapter" in cli._lora_modules([str(model)], str(model), "m")[1]
    assert "not a file or folder" in cli._lora_modules(["no such thing"], str(model), "m")[1]
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "peft_type": "LORA"}))
    save_file({"base_model.model.model.layers.3.self_attn.unknown.lora_A.weight": rnd(4, 16),
               "base_model.model.model.layers.3.self_attn.unknown.lora_B.weight": rnd(8, 4)},
              str(bad / "adapter_model.safetensors"))
    problem = cli._lora_modules([f"z={bad}"], str(model), "m")[1]
    assert problem.startswith("adapter z: ") and "unknown" in problem
    other = tmp_path / "gpt2"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2"}))
    assert "do not run with" in cli._lora_modules([f"x={a}"], str(other), "m")[1]


def test_panel_settings_memory_and_scan(tmp_path, monkeypatch):
    """The panel's adapters: the start command names each one as requests will (the folder or repository name), the
    measured profile of a start with adapters is its own, the plan's estimate adds their GPU bytes (B ranks rounded up
    to 4) and the tables, a refused adapter is a plan error, and the scan lists an adapter folder with the models
    that it fits (hidden size and layers)."""
    from types import SimpleNamespace

    from seventy import families, memory
    from seventy.panel import models, planner
    from seventy.panel.supervisor import Settings

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(QWEN))
    a = adapter_folder(tmp_path / "tone")
    cmd = Settings(model=str(model), gpus=[0], lora_modules=[str(a)]).command()
    assert cmd[cmd.index("--lora-modules") + 1] == f"tone={a}"
    assert "--lora-modules" not in Settings(model=str(model), gpus=[0]).command()
    assert planner.profile_key(Settings(model=str(model), gpus=[0], kv_cache_dtype="fp16", lora_modules=[str(a)]), 1) \
        != planner.profile_key(Settings(model=str(model), gpus=[0], kv_cache_dtype="fp16"), 1)
    assert memory.lora_adapter_bytes(str(model), [str(a)]) == memory.LORA_TABLE_BYTES + 2 * (4 * 16 + 24 * 4)
    assert memory.lora_adapter_bytes(str(model), []) == 0 and memory.lora_problems(str(model), [str(a)]) == []
    assert "cannot run with this model" in memory.lora_problems(str(model), [str(model)])[0]
    info = models.lora_info(a, "org/tone")
    assert (info.kind, info.ok, info.details["name"], info.details["rank"]) == ("lora", True, "tone", 4)
    monkeypatch.setattr(models.families, "of", lambda cfg: families.named("qwen"))
    fits = SimpleNamespace(text=SimpleNamespace(hidden_size=16, num_layers=4))
    assert models.lora_misfit(fits, str(model), str(a)) is None
    assert "another size" in models.lora_misfit(SimpleNamespace(text=SimpleNamespace(hidden_size=32, num_layers=4)),
                                                str(model), str(a))
    assert "has 2 layers" in models.lora_misfit(SimpleNamespace(text=SimpleNamespace(hidden_size=16, num_layers=2)),
                                                str(model), str(a))


def test_panel_scan_lists_gguf_lora_files(tmp_path, monkeypatch):
    """The scan lists each GGUF LoRA file of a cache repository (general.type "adapter") as an adapter entry whose path
    is the file and whose name is the file's stem, as --lora-modules names it; a merged model file and a split model
    file beside it are no entries. Remove and the update check work on the folder that holds the file."""
    import hashlib

    import numpy as np

    from seventy.panel import models, removal, updates
    from seventy.panel.supervisor import Settings
    from test_lora import write_gguf

    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    meta = {"general.architecture": "qwen4exp", "general.type": "adapter", "adapter.type": "lora",
            "adapter.lora.alpha": 8.0, "general.base_model.0.repo_url": "https://huggingface.co/org/base"}
    tensors = {"blk.3.attn_q.weight.lora_a": rnd(4, 16).numpy(), "blk.3.attn_q.weight.lora_b": rnd(24, 4).numpy()}
    files = {}
    for name, m in (("tone-F16.gguf", meta), ("tone-Q8_0.gguf", {**meta, "general.type": "model"}),
                    ("tone-00001-of-00002.gguf", meta)):
        write_gguf(tmp_path / name, m, tensors if m is meta else {"x": np.zeros((4, 4), np.float32)})
        files[name] = (tmp_path / name).read_bytes()
    repo = root / "models--org--tone-GGUF"
    snap = repo / "snapshots" / "r1"
    snap.mkdir(parents=True)
    (repo / "blobs").mkdir()
    for name, data in files.items():
        blob = repo / "blobs" / hashlib.sha256(data).hexdigest()
        blob.write_bytes(data)
        (snap / name).symlink_to(blob)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("r1")
    found = [m for m in models.scan() if m.kind == "lora"]
    assert [(m.path, m.name, m.ok, m.details["name"], m.details["base"]) for m in found] == [
        (str(snap / "tone-F16.gguf"), "org/tone-GGUF", True, "tone-F16", "https://huggingface.co/org/base")]
    assert models.entry_folder(found[0].path) == snap and models.entry_folder(snap) == snap
    plan = removal.plan(found[0].path, tmp_path / "models", [])
    assert (plan["kind"], plan["repo"], plan["delete"], plan["blocked"]) == ("cache", "org/tone-GGUF", [str(repo)], None)
    assert updates.source_repo(found[0].path) == "org/tone-GGUF"
    cmd = Settings(model=str(tmp_path), gpus=[0], lora_modules=[found[0].path]).command()
    assert cmd[cmd.index("--lora-modules") + 1] == f"tone-F16={found[0].path}"


def test_models_page_checks_and_downloads_an_adapter_repository(tmp_path, monkeypatch):
    """A Hub check of a repository with adapter_config.json and adapter_model.safetensors (and no config.json) is the
    check of a LoRA adapter from its configuration, with seventy's refusals; its Download fetches those two files
    only, as --lora-modules OWNER/NAME does (an adapter repository can also hold large merged models)."""
    from types import SimpleNamespace

    import huggingface_hub
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel import hardware, models
    from test_panel import LOCAL, fake_inventory

    siblings = [SimpleNamespace(rfilename=n, size=s) for n, s in (("adapter_config.json", 300),
                                                                   ("adapter_model.safetensors", 4000),
                                                                   ("merged-Q4_K_M.gguf", 9 << 30))]
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info",
                        lambda self, *a, **k: SimpleNamespace(siblings=siblings, sha="abc", card_data=None))
    conf = {"r": 16, "lora_alpha": 32, "peft_type": "LORA", "base_model_name_or_path": "org/base"}
    monkeypatch.setattr(huggingface_hub.HfFileSystem, "read_text", lambda self, path, **k: json.dumps(conf))
    c = models.check_remote("org/tone")
    assert (c.kind, c.ok, c.size, c.details["base"], c.details["rank"], c.details["name"]) == (
        "lora", True, 4300, "org/base", 16, "tone")
    conf["use_dora"] = True
    bad = models.check_remote("org/tone")
    assert not bad.ok and "DoRA" in bad.reasons[0]
    got = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **k: got.update(k) or str(tmp_path))
    d = models.Download("i", "org/tone", None, None)
    models.Downloads()._run(d, None, lora=True)
    assert (d.state, d.total, got["allow_patterns"]) == ("done", 4300, ["adapter_config.json",
                                                                       "adapter_model.safetensors"])
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    started = []
    monkeypatch.setattr(models.Downloads, "start", lambda self, *a, **k: started.append((a, k)) or
                        models.Download("i", a[0], None, None))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as client:
        assert client.post("/api/downloads", json={"repo": "org/tone", "lora": True}).status_code == 200
    assert started[0][0][0] == "org/tone" and started[0][1] == {"lora": True}


def test_adapter_memory_from_the_command_line_and_the_panel(tmp_path, monkeypatch, capsys):
    """--lora-memory (Adapter memory in the panel): the engine takes it in GiB and refuses it at 0; without adapters it
    keeps room for adapters that load while the engine runs. The panel passes the exact value, the plan keeps the
    whole chosen size in its numbers and in its profile key, gives the sizes for the page (without adapters of the
    start: of the model's adapters on this machine), and refuses a size below the largest adapter; the runtime keeps
    the budget less the adapters in GPU memory out of the KV cache."""
    from seventy import memory
    from seventy.panel import planner
    from seventy.panel.supervisor import Settings
    from test_lora import _runtime

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(QWEN))
    a, b = adapter_folder(tmp_path / "tone"), adapter_folder(tmp_path / "law")
    one = 2 * (4 * 16 + 24 * 4)
    got = []
    monkeypatch.setattr(cli, "cmd_engine", lambda args: got.append(args) or 0)
    assert cli.main(["engine", "--model", str(model), "--lora-modules", str(a), "--lora-memory", "0.25"]) == 0
    assert got[0].lora_memory == 0.25
    monkeypatch.undo()
    for extra in ([], ["--lora-modules", str(a)]):
        args = cli.build_parser().parse_args(["engine", "--model", str(model), *extra, "--lora-memory", "0"])
        assert cli.cmd_engine(args) == 1 and "--lora-memory is a size in GiB above 0" in capsys.readouterr().err
    s = Settings(model=str(model), gpus=[0], lora_modules=[str(a), str(b)], lora_memory=one * 1.5 / 2**30)
    cmd = s.command()
    assert float(cmd[cmd.index("--lora-memory") + 1]) == s.lora_memory
    room = Settings(model=str(model), gpus=[0], lora_memory=0.5)
    cmd = room.command()
    assert "--lora-modules" not in cmd and float(cmd[cmd.index("--lora-memory") + 1]) == 0.5
    assert memory.lora_adapter_bytes(str(model), [str(a), str(b)], int(one * 1.5)) == memory.LORA_TABLE_BYTES + \
        int(one * 1.5)
    assert memory.lora_adapter_bytes(str(model), [str(a), str(b)], 1 << 30) == memory.LORA_TABLE_BYTES + (1 << 30)
    assert memory.lora_adapter_bytes(str(model), [], 1 << 29) == memory.LORA_TABLE_BYTES + (1 << 29)
    assert memory.lora_adapter_bytes(str(model), [], None) == 0
    assert planner.lora_plan(s) == {"all": 2 * one, "largest": one, "kept": int(one * 1.5)}
    assert planner.lora_plan(room) is None and planner.lora_plan(room, room=[str(a), str(b)]) == \
        {"all": 2 * one, "largest": one, "kept": 1 << 29}
    assert planner.lora_memory_problems(room) == [] and planner.profile_key(room, 1) != \
        planner.profile_key(Settings(model=str(model), gpus=[0]), 1)
    auto = Settings(model=str(model), gpus=[0], lora_modules=[str(a), str(b)])
    assert planner.lora_plan(auto)["kept"] == 2 * one and planner.profile_key(auto, 1) != planner.profile_key(s, 1)
    assert planner.lora_memory_problems(s) == [] and planner.lora_memory_problems(auto) == []
    small = Settings(model=str(model), gpus=[0], lora_modules=[str(a)], lora_memory=(one - 1) / 2**30)
    assert "more than the Adapter memory" in planner.lora_memory_problems(small)[0]
    rt = _runtime(150, {"a": 100, "b": 100})
    rt.adapters["b"].on_gpu = False
    assert rt.spare() == 50
    rt.budget = 400
    assert rt.spare() == 300
    assert memory.lora_host_bytes(str(model), [str(a), str(b)], int(one * 1.5), 2) == 2 * 2 * one
    assert memory.lora_host_bytes(str(model), [str(a), str(b)], None, 2) == 0
    assert memory.HostMemory(1, 2, 4, 8).total == 15 and memory.HostMemory(1, 2, 4).total == 7


def test_adapter_memory_field_takes_sizes_only_from_a_plan_of_the_picked_adapters():
    """The Start page's Adapter memory field shows sizes (the automatic size, the slider's range) only from a plan
    made for the adapters picked now, in any order (or, with none picked, for the model's adapters on this machine);
    a plan of other adapters (the answer to an earlier change) or no plan gives none, so the field waits for the plan
    instead of setting a size from other adapters; the field is drawn again when a plan brings other sizes, not when
    only the size kept changes (a slider drag)."""
    import re
    import shutil
    import subprocess
    from pathlib import Path

    from seventy.panel import planner

    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    rule = "".join(re.search(rf"function {f}\(.*?\n\}}\n|function {f}\(.*?\}}\n", js, re.S).group(0)
                   for f in ("loraPlanOf", "loraPlanKey"))
    lora = {"all": 300, "largest": 200, "kept": 300}
    cases = [({"picked": ["/a", "/b"]}, {"lora": lora}, {"lora_modules": ["/b", "/a"], "lora_room": []}),
             ({"picked": ["/a", "/b"]}, {"lora": lora}, {"lora_modules": ["/a"], "lora_room": []}),
             ({"picked": ["/a"]}, None, None),
             ({"picked": ["/a"]}, {"errors": ["x"]}, {"lora_modules": ["/a"], "lora_room": []}),
             ({"picked": [], "room": ["/a", "/b"]}, {"lora": lora}, {"lora_modules": [], "lora_room": ["/b", "/a"]}),
             ({"picked": [], "room": ["/a", "/b"]}, {"lora": lora}, {"lora_modules": [], "lora_room": ["/a"]})]
    stubs = "const pickedAdapters = (s) => s.picked; const loraRoom = (s) => s.room || [];\n"
    calls = stubs + "".join(f"out.push(loraPlanOf({json.dumps(p)}, {json.dumps(plan)}, "
                            f"{json.dumps(json.dumps(body)) if body else 'null'}));\n" for p, plan, body in cases)
    keys = (f"out.push(loraPlanKey({json.dumps(lora)}) === loraPlanKey({json.dumps({**lora, 'kept': 250})}), "
            "loraPlanKey(null));\n")
    got = json.loads(subprocess.run([node, "-e", rule + "const out = [];\n" + calls + keys
                                     + "console.log(JSON.stringify(out));\n"],
                                    capture_output=True, text=True, check=True).stdout)
    assert got == [lora, None, None, None, lora, None, True, ""]


def test_the_start_counts_the_adapter_copies_in_host_memory(minicpm5_q4km, monkeypatch):
    """With --lora-memory every adapter keeps a pinned copy in host memory: the start's host-memory check counts them
    (memory.lora_host_bytes, whole for each GPU) and refuses a start whose copies do not fit the free host memory,
    with the option's name; without --lora-memory it counts none."""
    from types import SimpleNamespace

    import torch

    from seventy import memory
    from seventy.engine import engine

    folder, cfg = minicpm5_q4km
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory=32 << 30))
    monkeypatch.setattr(memory, "available_host_memory", lambda: 1 << 30)
    monkeypatch.setattr(memory, "lora_sizes", lambda model, adapters: [3 << 29 for _ in adapters])
    start = SimpleNamespace(model=str(folder), draft_model=None, expert_offload=0.0, vision=True,
                            lora_modules=(("x", "/path/to/adapter"),), lora_memory_gib=2.0)
    with pytest.raises(RuntimeError, match="--lora-memory keeps a copy of every LoRA adapter in host memory, 1.5 GiB"):
        engine._check_weights_fit(start, [0], cfg)
    engine._check_weights_fit(SimpleNamespace(**{**vars(start), "lora_memory_gib": None}), [0], cfg)


def test_models_page_checks_and_downloads_gguf_lora_files(tmp_path, monkeypatch):
    """A Hub check of a repository of GGUF LoRA files (llama.cpp's -LoRA.gguf names, no config.json, no model variant)
    is the check of each file from its header (kind "lora", format "gguf"): rank and base of a good file, the
    reasons of a file that is not a LoRA adapter; Download fetches the one file that the request names, and the
    command line takes the repository's one GGUF LoRA file, or OWNER/NAME:FILE."""
    from types import SimpleNamespace

    import huggingface_hub
    from fastapi.testclient import TestClient

    from seventy import gguf, hub
    from seventy.panel import app as panel
    from seventy.panel import hardware, models
    from test_lora import write_gguf
    from test_panel import LOCAL, fake_inventory

    meta = {"general.architecture": "qwen4exp", "general.type": "adapter", "adapter.type": "lora",
            "adapter.lora.alpha": 8.0, "general.base_model.0.repo_url": "https://huggingface.co/org/base"}
    tensors = {"blk.3.attn_q.weight.lora_a": rnd(4, 16).numpy(), "blk.3.attn_q.weight.lora_b": rnd(24, 4).numpy()}
    heads = {}
    for name, m in (("tone-F16-LoRA.gguf", meta), ("tone-ia3-LoRA.gguf", {**meta, "adapter.type": "ia3"})):
        write_gguf(tmp_path / name, m, tensors)
        heads[name] = gguf.read_header((tmp_path / name).read_bytes(), strings=False)
    files = {"tone-F16-LoRA.gguf": 900, "tone-ia3-LoRA.gguf": 800, "README.md": 10}
    siblings = [SimpleNamespace(rfilename=n, size=s) for n, s in files.items()]
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info",
                        lambda self, *a, **k: SimpleNamespace(siblings=siblings, sha="abc", card_data=None))
    monkeypatch.setattr(models, "_remote_header", lambda fs, path: heads[path.split("/")[-1]])
    assert models.is_gguf_lora_files(files) and not models.is_gguf_lora_files({**files, "tone-Q4_K_M.gguf": 9})
    c = models.check_remote("org/tone-GGUF")
    d = c.details
    assert (c.kind, c.ok, c.size, d["format"], d["file"], d["rank"], d["base"]) == (
        "lora", True, 900, "gguf", "tone-F16-LoRA.gguf", 4, "https://huggingface.co/org/base")
    bad = next(f for f in d["files"] if f["file"] == "tone-ia3-LoRA.gguf")
    assert bad["reasons"] == ["the adapter is of type 'ia3', and only LoRA adapters run"]
    got = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **k: got.update(k) or str(tmp_path))
    dl = models.Download("i", "org/tone-GGUF", None, None, file="tone-F16-LoRA.gguf")
    models.Downloads()._run(dl, None, lora=True)
    assert (dl.state, dl.total, got["allow_patterns"]) == ("done", 900, ["tone-F16-LoRA.gguf"])
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    started = []
    monkeypatch.setattr(models.Downloads, "start", lambda self, *a, **k: started.append((a, k)) or
                        models.Download("i", a[0], None, None))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as client:
        assert client.post("/api/downloads", json={"repo": "org/tone-GGUF", "lora": True,
                                                   "file": "tone-F16-LoRA.gguf"}).status_code == 200
    assert started[0][1] == {"lora": True, "lora_file": "tone-F16-LoRA.gguf"}
    fetched = []
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo, f, **k: None)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, f, **k: fetched.append((repo, f)) or str(tmp_path / f))
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda self, repo, **k: ["tone-F16-LoRA.gguf"])
    assert hub.resolve_lora("org/tone-GGUF") == str(tmp_path / "tone-F16-LoRA.gguf")
    assert hub.resolve_lora("org/tone-GGUF:tone-ia3-LoRA.gguf") == str(tmp_path / "tone-ia3-LoRA.gguf")
    assert fetched == [("org/tone-GGUF", "tone-F16-LoRA.gguf"), ("org/tone-GGUF", "tone-ia3-LoRA.gguf")]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda self, repo, **k: list(files))
    with pytest.raises(hub.ModelNotFound, match="holds 2 GGUF LoRA files"):
        hub.resolve_lora("org/tone-GGUF")


def test_panel_loads_and_unloads_adapters_on_the_running_engine(tmp_path, monkeypatch):
    """The panel's POST /api/lora/load and /api/lora/unload call the engine's POST /v1/load_lora_adapter (with the
    name that a start gives the adapter) and /v1/unload_lora_adapter, read its adapters again for /api/state, and give
    the engine's refusal as HTTP 400 with its reason; without a ready engine they answer 409."""
    import io
    import urllib.error

    from fastapi.testclient import TestClient
    from test_panel_families import fake_inventory

    from seventy.panel import app as panel
    from seventy.panel import hardware
    from seventy.panel.supervisor import Settings

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    loaded, calls = [], []

    def urlopen(req, timeout=None):
        url, body = req.full_url, json.loads(req.data) if req.data else None
        calls.append((url.split("/", 3)[3], body, timeout))
        if url.endswith("/v1/load_lora_adapter"):
            if body["lora_name"] == "big":
                raise urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(json.dumps(
                    {"error": {"message": "adapter big: the adapter needs 900.0 MiB"}}).encode()))
            loaded.append((body["lora_name"], body["lora_path"]))
            return io.BytesIO(b"Success: LoRA adapter 'tone' added successfully.")
        if url.endswith("/v1/unload_lora_adapter"):
            loaded[:] = [x for x in loaded if x[0] != body["lora_name"]]
            return io.BytesIO(b"Success")
        return io.BytesIO(json.dumps([{"id": i, "name": n, "path": p} for i, (n, p) in enumerate(loaded)]).encode())

    monkeypatch.setattr(panel.urllib.request, "urlopen", urlopen)
    app = panel.create_app("127.0.0.1", tmp_path / "home")
    with TestClient(app, base_url="http://127.0.0.1") as c:
        assert c.post("/api/lora/load", json={"path": "/path/to/tone"}).status_code == 409
        sup = app.state.supervisor
        sup.settings, sup.status.state = Settings(model="/path/to/model", gpus=[0]), "ready"
        r = c.post("/api/lora/load", json={"path": "/path/to/tone"})
        assert r.status_code == 200 and r.json()["name"] == "tone"
        assert calls[0][:2] == ("v1/load_lora_adapter", {"lora_name": "tone", "lora_path": "/path/to/tone"})
        assert calls[0][2] is None and c.get("/api/state").json()["adapters"] == [
            {"id": 0, "name": "tone", "path": "/path/to/tone"}]
        r = c.post("/api/lora/load", json={"path": "/path/to/big"})
        assert r.status_code == 400 and "needs 900.0 MiB" in r.json()["detail"]
        r = c.post("/api/lora/unload", json={"name": "tone"})
        assert r.status_code == 200 and r.json()["adapters"] == []
        sup.settings, sup.status.state = None, "cold"
