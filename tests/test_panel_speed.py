"""The Start page gets its plans at once: the planner reads the counts of a checkpoint's file headers once per state
of the files (seventy.folder_cache), counts in one pass what it counted in several, and gives the same plans as when
it counted every term again for each plan; the panel plans its models once at its start.

The model-free tests use a header-only checkpoint of a mixture-of-experts model (48 layers of 256 experts, 37,000
tensor names). SEVENTY_TEST_CATALOG_DIR (a folder with one folder per catalog build, its drafters beside them; header
skeletons are enough) runs the same checks on the catalog builds."""

import json
import os
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from test_config import small_config
from test_gguf import write_gguf
from test_panel import fake_inventory

from seventy import gguf, memory
from seventy.families import qwen
from seventy.panel import guided, hardware, models, planner

LOCAL = "http://127.0.0.1:8270"

PAGE_SECONDS = 1.0
"""The most time that the plans of every GPU count and the Guided choices of a model may take together once the
panel has read the model's files: a page answer within a second keeps the flow of a click (the Start page asks for
both at each visit). Measured with a load of about 30 busy processes on a 32-core host: 0.18 s for the checkpoint
of moe_folder, at most 0.98 s for the catalog builds (Mistral 5 Nano GGUF MXFP4 with the GPU memory of another
program held), 0.51 s for Qwen3.8 Flash-Next FP4; before the cache, 63 s and 1,300 s."""


def moe_folder(folder: Path, layers: int = 48, experts: int = 256, inter: int = 768) -> Path:
    """A header-only checkpoint of a Qwen3.5 mixture-of-experts model (BF16, the experts of each layer as tensors of
    their own, as Hugging Face checkpoints store them; 54 GiB in the header, a hole as data) with a tokenizer.json:
    the many tensor names of a large MoE checkpoint, which the plans count."""
    raw = small_config()
    raw["architectures"] = ["Qwen3_5MoeForCausalLM"]
    raw["text_config"].update(
        model_type="qwen3_5_moe_text", hidden_size=1024, num_hidden_layers=layers, head_dim=256,
        num_attention_heads=8, num_key_value_heads=2,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (layers // 4), num_experts=experts,
        num_experts_per_tok=8, moe_intermediate_size=inter, shared_expert_intermediate_size=inter, vocab_size=32768,
        linear_key_head_dim=128, linear_num_key_heads=4, linear_num_value_heads=8, linear_value_head_dim=128,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                         "mrope_section": [11, 11, 10], "mrope_interleaved": True})
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(raw))
    (folder / "tokenizer.json").write_text("{}")
    header, offset = {}, 0

    def add(name: str, shape: list[int]) -> None:
        nonlocal offset
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + 2 * int(np.prod(shape))]}
        offset += 2 * int(np.prod(shape))

    add("model.embed_tokens.weight", [32768, 1024])
    add("lm_head.weight", [32768, 1024])
    for i in range(layers):
        p = f"model.layers.{i}.mlp."
        add(p + "gate.weight", [experts, 1024])
        for e in range(experts):
            add(f"{p}experts.{e}.gate_proj.weight", [inter, 1024])
            add(f"{p}experts.{e}.up_proj.weight", [inter, 1024])
            add(f"{p}experts.{e}.down_proj.weight", [1024, inter])
        add(p + "shared_expert.gate_proj.weight", [inter, 1024])
        add(p + "shared_expert.up_proj.weight", [inter, 1024])
        add(p + "shared_expert.down_proj.weight", [1024, inter])
    text = json.dumps(header).encode()
    with open(folder / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        f.truncate(8 + len(text) + offset)
    return folder


def page_answers(m: models.ModelInfo, inv) -> tuple[list[dict], dict]:
    """(the rows of POST /api/models/plans, the Guided choices of POST /api/guided with the default profile) of m."""
    rows = planner.count_plans(m.path, m.details.get("default_drafter"), inv)
    profile = guided.normalize({"model": m.path}, m.details, inv, lambda: rows)
    return rows, guided.choices(profile, m.details, inv)


def counted_one_by_one(monkeypatch) -> None:
    """The counts as before the single-pass counts: counted_parts as one counted_bytes for each part, _selected as
    _tensor_bytes and _header_meta, each with its own pass over the tensor names."""
    def parts(path, keeps, near=None, vision=True):
        return {part: memory.counted_bytes(path, keep, vision=vision) for part, keep in keeps.items()}

    monkeypatch.setattr(memory, "counted_parts", parts)
    monkeypatch.setattr(memory, "_selected", lambda path, keep: (memory._tensor_bytes(path, keep),
                                                                  memory._header_meta(path, keep)))


def test_the_plans_of_a_large_moe_read_its_headers_once_and_take_milliseconds(tmp_path, monkeypatch):
    """After the first plans of a model, the plans of every GPU count and the Guided choices (the two requests of
    the Start page) read no file header again, and take less than PAGE_SECONDS together. Before folder_cache, each
    of the plans read every tensor name of the files again: 7 s for the plans and 55 s for the Guided choices of
    this checkpoint."""
    folder = moe_folder(tmp_path / "moe")
    inv = fake_inventory()
    m = models.check(folder, 32 << 30, 4)
    assert m.ok and m.kind == "target"
    first = planner.count_plans(m.path, None, inv)
    assert [r["state"] for r in first] == ["ram", "yes", "yes", "yes"]
    reads = []
    real = memory.shard_header
    monkeypatch.setattr(memory, "shard_header", lambda f, reader=None: reads.append(f) or real(f, reader))
    t = time.monotonic()
    again = planner.count_plans(m.path, None, inv)
    assert again == first and reads == []
    rows, choices = page_answers(m, inv)
    took = time.monotonic() - t
    assert reads == [] and rows == first and choices["plan"]["ok"]
    assert took < PAGE_SECONDS


def test_the_single_pass_counts_give_the_bytes_of_the_counts_one_by_one(tmp_path):
    """counted_parts (the eleven split parts of the Qwen weight terms in one pass, SPLIT_ANY first) and _selected
    (_tensor_bytes and _header_meta in one pass) give what counted_bytes, _tensor_bytes and _header_meta give, for
    every part; and so routed_expert_bytes, vision_bytes and mtp_layer_bytes do too."""
    from seventy.folder_cache import clear_folder_caches

    folder = moe_folder(tmp_path / "moe", layers=8, experts=16)
    keeps = {part: (lambda n, rx=rx: rx.search(n) is not None) for part, rx in qwen.SPLIT_PARTS.items()}
    one = {part: memory.counted_bytes(folder, keep) for part, keep in keeps.items()}
    assert memory.counted_parts(folder, keeps, near=lambda n: qwen.SPLIT_ANY.search(n) is not None) == one
    assert one["shared"] > 0 and one["vocab"] > 0
    routed = lambda n: memory.ROUTED_EXPERT.search(n) is not None
    total, meta = memory._selected(folder, routed)
    assert (total, meta) == (memory._tensor_bytes(folder, routed), memory._header_meta(folder, routed)) and total
    clear_folder_caches()
    assert memory.routed_expert_bytes(folder) == total + memory.csf_growth_of(meta)


def test_cached_plans_are_the_plans_that_count_every_term_again(tmp_path, monkeypatch):
    """The rows of every GPU count and the Guided choices with the kept counts are those of a planner that counts
    every term from the files with the passes of the counts one by one (counted_one_by_one), also with the GPU
    memory that another program holds (every count searches a share of experts in host memory)."""
    from seventy.folder_cache import clear_folder_caches

    folder = moe_folder(tmp_path / "moe", layers=16, experts=64, inter=3072)
    m = models.check(folder, 32 << 30, 4)
    for held in (0, 20 << 30):
        inv = fake_inventory()
        for g in inv.gpus:
            g.memory_held = held
        clear_folder_caches()
        page_answers(m, inv)
        new = page_answers(m, inv)
        with monkeypatch.context() as patch:
            counted_one_by_one(patch)
            real = planner._plan
            patch.setattr(planner, "_plan", lambda *a, **k: (clear_folder_caches(), real(*a, **k))[1])
            old = page_answers(m, inv)
        assert new == old
    assert any(r["state"] == "ram" for r in new[0])


def test_the_cached_gguf_header_leaves_out_only_the_tokenizer_arrays(tmp_path):
    """gguf.header skips the strings of the tokenizer.ggml. arrays (it never kept them): its metadata and tensors
    are those of the full read, other string arrays (general.tags) and single strings stay."""
    path = tmp_path / "m.gguf"
    write_gguf(path, {"general.architecture": "llama", "general.tags": ["a", "b"], "tokenizer.ggml.model": "gpt2",
                      "tokenizer.ggml.tokens": [f"t{i}" for i in range(500)], "tokenizer.ggml.merges": ["t0 t1"],
                      "llama.block_count": 1},
               [("token_embd.weight", (32, 4), "F16", bytes(256))])
    full = gguf.GGUFFile(path)
    want = {k: v for k, v in full.metadata.items()
            if not (k.startswith("tokenizer.ggml.") and isinstance(v, (list, np.ndarray)))}
    got = gguf.header(path)
    assert got.metadata == want and got.metadata["general.tags"] == ["a", "b"]
    assert got.metadata["tokenizer.ggml.model"] == "gpt2" and "tokenizer.ggml.tokens" not in got.metadata
    assert got.tensors == tuple((n, t.dims, t.type, t.data.nbytes) for n, t in full.tensors.items())
    assert gguf.GGUFFile(path, tokenizer=False).metadata["tokenizer.ggml.tokens"] is None


def test_the_panel_plans_a_model_once_and_the_start_page_reads_the_catalog_without_columns(tmp_path, monkeypatch):
    """The panel plans nothing at its start; the first POST /api/models/plans of a model plans it and keeps the rows
    on disk (fitcache), so after a restart the request reads no file header beyond the scan of the folders.
    GET /api/catalog?rows=0 (the Start page) gives the entries without their GPU columns, GET /api/catalog (the
    Models page) with them."""
    from fastapi.testclient import TestClient

    from seventy.folder_cache import clear_folder_caches
    from seventy.panel import app as panel

    clear_folder_caches()
    home = tmp_path / "home"
    folder = moe_folder(home / "models" / "moe", layers=16, experts=64)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    with TestClient(panel.create_app("127.0.0.1", home), base_url=LOCAL) as c:
        assert not any(t.name == "plan-warm" for t in threading.enumerate())
        first = c.post("/api/models/plans", json={"paths": [str(folder)]}).json()[str(folder)]["rows"]
    clear_folder_caches()
    reads = []
    real = memory.shard_header
    with TestClient(panel.create_app("127.0.0.1", home), base_url=LOCAL) as c:
        c.get("/api/models")
        monkeypatch.setattr(memory, "shard_header", lambda f, reader=None: reads.append(f) or real(f, reader))
        rows = c.post("/api/models/plans", json={"paths": [str(folder)]}).json()[str(folder)]["rows"]
        assert reads == [] and rows == first and [r["gpus"] for r in rows] == [1, 2, 3, 4]
        bare = c.get("/api/catalog?rows=0").json()["entries"]
        full = c.get("/api/catalog").json()["entries"]
    assert all(e["rows"] is None for e in bare) and any(e["rows"] for e in full)
    assert [e["key"] for e in bare] == [e["key"] for e in full]


CATALOG = os.environ.get("SEVENTY_TEST_CATALOG_DIR")


@pytest.mark.skipif(not CATALOG, reason="SEVENTY_TEST_CATALOG_DIR is not set (a folder with the catalog builds)")
def test_every_catalog_build_plans_as_before_and_within_the_page_time(monkeypatch):
    """For each catalog build of SEVENTY_TEST_CATALOG_DIR (its default drafter from the same folder), on four V100s
    of 32 GB, free and with 29 GiB of each GPU held by another program: the rows of every GPU count and the Guided
    choices equal those of a planner that counts every term with the passes one by one (counted_one_by_one), each
    count read again for the first plan of the build; once read, both requests take less than PAGE_SECONDS."""
    from seventy.folder_cache import clear_folder_caches

    found = models.scan([CATALOG], 32 << 30, 4)
    builds = [m for m in found if m.kind == "target"]
    assert builds and all(m.ok for m in builds), [(m.path, m.reasons) for m in builds if not m.ok]
    slow = {}
    for held in (0, 29 << 30):
        inv = fake_inventory()
        for g in inv.gpus:
            g.memory_held = held
        for m in builds:
            clear_folder_caches()
            with monkeypatch.context() as patch:
                counted_one_by_one(patch)
                old = page_answers(m, inv)
            clear_folder_caches()
            page_answers(m, inv)
            t = time.monotonic()
            assert page_answers(m, inv) == old, m.path
            took = time.monotonic() - t
            if took >= PAGE_SECONDS:
                slow[(Path(m.path).name, held)] = round(took, 2)
    assert not slow
