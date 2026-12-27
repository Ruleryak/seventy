"""The Hub check reads the headers of a repository's weight files by range requests and plans them as the Installed
tab plans the downloaded files."""

import io
import json
import struct

import pytest
from test_panel_families import V100_CUDA, fake_inventory
from test_panel_models_page import LOCAL, hub_config

from seventy import gguf
from seventy.panel import hub_fit, models, planner


class RangeFile(io.RawIOBase):
    """A Hub file of size bytes whose first bytes are head (the rest reads as zeros); reads: (offset, bytes) of each
    read, as range requests."""

    def __init__(self, head: bytes, size: int, reads: list):
        self.head, self.size, self.pos, self.reads = head, size, 0, reads

    def seek(self, pos, whence=0):
        self.pos = pos
        return pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        self.reads.append((self.pos, n))
        out = self.head[self.pos:self.pos + n]
        self.pos += n
        return out + bytes(n - len(out))


def safetensors_head(tensors: dict) -> tuple[bytes, int]:
    """(the header bytes, the file size) of a safetensors file of tensors (name: (dtype, shape)), BF16 values."""
    meta, at = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = 2
        for d in shape:
            n *= d
        meta[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + n]}
        at += n
    text = json.dumps(meta).encode()
    return struct.pack("<Q", len(text)) + text, 8 + len(text) + at


def qwen_files() -> dict:
    """The weight files of hub_config's model (4 layers, hidden 1024, vocabulary 4096) scaled up by a wide MLP so that
    the model needs more than one GPU: {name: (header bytes, size)}."""
    a, b = {}, {}
    a["model.language_model.embed_tokens.weight"] = ("BF16", (4096, 1024))
    a["lm_head.weight"] = ("BF16", (4096, 1024))
    for i in range(4):
        part = a if i < 2 else b
        for w in ("gate_proj", "up_proj"):
            part[f"model.language_model.layers.{i}.mlp.{w}.weight"] = ("BF16", (1_500_000, 1024))
        part[f"model.language_model.layers.{i}.mlp.down_proj.weight"] = ("BF16", (1024, 1_500_000))
    return {"model-00001-of-00002.safetensors": safetensors_head(a), "model-00002-of-00002.safetensors":
            safetensors_head(b)}


def test_hub_check_plans_the_headers_from_the_hub_as_the_installed_tab(monkeypatch, tmp_path):
    """With a mirror as the download source, the check reads the safetensors headers from the Hub with range
    requests (only the header bytes of each file, nothing through the mirror) and its rows are the rows of
    planner.count_plans of the same files on this machine: real numbers, no "unknown"."""
    import huggingface_hub

    weights = qwen_files()
    index = {"weight_map": {n: f for f, (h, _) in weights.items()
                            for n in json.loads(h[8:]) if n != "__metadata__"}}
    small = {"config.json": json.dumps(hub_config()), "model.safetensors.index.json": json.dumps(index)}
    sizes = {**{n: len(t) for n, t in small.items()}, "tokenizer.json": 11 << 20,
             **{n: size for n, (_, size) in weights.items()}}
    reads: dict[str, list] = {}
    opened: list[tuple[str, str]] = []

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            return type("I", (), {"siblings": [type("S", (), {"rfilename": k, "size": v})() for k, v in sizes.items()],
                                  "card_data": None, "sha": "a" * 40})()

    class Fs:
        def __init__(self, endpoint=None, token=None, **kw):
            self.endpoint = endpoint

        def read_text(self, path):
            return small[path.split("/", 2)[2]]

        def open(self, path, mode="rb", **kw):
            name = path.split("/", 2)[2]
            opened.append((self.endpoint, name))
            return RangeFile(weights[name][0], weights[name][1], reads.setdefault(name, []))

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    inv = fake_inventory()
    info = models.check_remote("o/qwen", endpoint="http://mirror.example:8080", gpu_bytes=V100_CUDA, gpu_count=4,
                               inv=inv)
    assert opened and all(e == hub_fit.HUB_URL for e, _ in opened)
    for name, (head, size) in weights.items():
        assert sum(n for _, n in reads[name]) <= max(len(head), hub_fit.FIRST_READ) < size
    local = tmp_path / "qwen"
    local.mkdir()
    for name, text in small.items():
        (local / name).write_text(text)
    (local / "tokenizer.json").write_text("{}")
    for name, (head, size) in weights.items():
        with open(local / name, "wb") as f:
            f.write(head)
            f.truncate(size)
    rows = info.details["rows"]
    assert {r["state"] for r in rows} <= {"yes", "tight", "ram", "no", "split"} and rows[0]["state"] == "no"
    assert any(r["state"] == "yes" for r in rows)
    expect = planner.count_plans(str(local), None, inv)
    assert [(r["gpus"], r["state"], r.get("tokens")) for r in rows] == \
        [(r["gpus"], r["state"], r.get("tokens")) for r in expect]
    assert 0 < info.details["header_bytes"] < 4 << 20


def gguf_head(tokens: int, n_tensors: int = 4) -> tuple[bytes, int]:
    """(the header bytes, the file size) of a GGUF file with a tokenizer of tokens strings (and a token type array)
    and n_tensors F16 tensors of 1024 x 1024."""
    text = lambda v: struct.pack("<Q", len(v.encode())) + v.encode()
    kv = [text("general.architecture") + struct.pack("<I", 8) + text("qwen35"),
          text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, tokens)
          + b"".join(text(f"tok{i:06d}") for i in range(tokens)),
          text("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, tokens) + bytes(4 * tokens),
          text("general.alignment") + struct.pack("<II", 4, 32)]
    head = struct.pack("<4sIQQ", b"GGUF", 3, n_tensors, len(kv)) + b"".join(kv)
    for i in range(n_tensors):
        head += text(f"blk.{i}.ffn_up.weight") + struct.pack("<IQQ", 2, 1024, 1024) + struct.pack("<IQ", 1, i << 21)
    head += bytes(-len(head) % 32)
    return head, len(head) + n_tensors * (2 << 20)


def test_a_gguf_header_read_stays_within_the_byte_cap(monkeypatch, tmp_path):
    """A GGUF header read asks for at most HEADER_CAP bytes of a file and stops when the header ends; a header that
    is longer than the cap is not read. A second file with the same tokenizer skips its string array (far fewer
    bytes) and its sparse copy reads like the file itself."""
    monkeypatch.setattr(hub_fit, "HEADER_CAP", 1 << 20)
    head, size = gguf_head(40000)
    reads: list = []
    (meta, tensors, segs, fillers, refs), used = hub_fit.read_gguf(lambda p: RangeFile(head, size, reads), "a", size)
    assert used == sum(n for _, n in reads) <= hub_fit.HEADER_CAP and used < size
    assert (meta["general.architecture"], tensors) == ("qwen35", gguf.read_header(head, strings=False)[1])
    again: list = []
    (_, tensors2, segs2, fillers2, _), used2 = hub_fit.read_gguf(lambda p: RangeFile(head, size, again), "b", size,
                                                                  refs)
    assert tensors2 == tensors and fillers2 and used2 < 40000 * 17 // 2
    hub_fit.write_sparse(tmp_path / "b.gguf", size, segs2, fillers2)
    assert gguf.header(tmp_path / "b.gguf").tensors == gguf.header(_whole(tmp_path / "a.gguf", head, size)).tensors
    big, big_size = gguf_head(100000)
    capped: list = []
    with pytest.raises(hub_fit.HeaderCap):
        hub_fit.read_gguf(lambda p: RangeFile(big, big_size, capped), "c", big_size)
    assert sum(n for _, n in capped) <= hub_fit.HEADER_CAP < len(big)


def _whole(path, head: bytes, size: int):
    """The GGUF file of head with zeros as its data."""
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(size)
    return path


def test_the_check_reads_no_header_with_the_setting_off(monkeypatch, tmp_path):
    """The Settings page's switch check_headers (on by default) decides whether a Check reads the headers of the weight
    files: off, the check of a mocked Hub repository opens no weight file and says header_reads false; on, it reads
    the headers and gives the GPU columns and the host-memory column (planner.host_fit of its rows)."""
    import huggingface_hub
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel import hardware

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    weights = qwen_files()
    index = {"weight_map": {n: f for f, (h, _) in weights.items()
                            for n in json.loads(h[8:]) if n != "__metadata__"}}
    small = {"config.json": json.dumps(hub_config()), "model.safetensors.index.json": json.dumps(index)}
    sizes = {**{n: len(t) for n, t in small.items()}, "tokenizer.json": 11 << 20,
             **{n: size for n, (_, size) in weights.items()}}
    opened: list[str] = []

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            return type("I", (), {"siblings": [type("S", (), {"rfilename": k, "size": v})() for k, v in sizes.items()],
                                  "card_data": None, "sha": "a" * 40})()

    class Fs:
        def __init__(self, endpoint=None, token=None, **kw):
            pass

        def read_text(self, path):
            return small[path.split("/", 2)[2]]

        def open(self, path, mode="rb", **kw):
            name = path.split("/", 2)[2]
            opened.append(name)
            return RangeFile(weights[name][0], weights[name][1], [])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        assert c.get("/api/prefs").json()["check_headers"] is True
        assert c.post("/api/prefs", json={"check_headers": "no"}).status_code == 400
        assert c.post("/api/prefs", json={"check_headers": False}).json()["check_headers"] is False
        off = c.post("/api/models/check-remote", json={"repo": "o/qwen"}).json()
        assert off["details"]["header_reads"] is False and "header_bytes" not in off["details"]
        assert not [n for n in opened if n.endswith(".safetensors")]
        c.post("/api/prefs", json={"check_headers": True})
        on = c.post("/api/models/check-remote", json={"repo": "o/qwen"}).json()
        assert on["details"]["header_reads"] is True and on["details"]["header_bytes"] > 0
        host = on["details"]["host"]
        assert host["least"] > 0 and {r["gpus"] for r in host["rows"]} <= {r["gpus"] for r in on["details"]["rows"]}
        assert "host" not in off["details"]
        assert set(weights) <= set(opened)
