"""The early GGUF layout of Inkling 2 Mini (general.architecture inkling2), as the converter of llama.cpp pull request
32695 writes it (https://github.com/ggml-org/llama.cpp/pull/32695, head 6196d98, MIT License: conversion/inkling2.py,
gguf-py/gguf/tensor_mapping.py), on tiny random files (CPU). That layout counts one GGUF block per layer visit in the
metadata (block_count 8 for 4 layers with a core of 2 layers and 3 passes), stores the message controllers under the
checkpoint's module names (loop_attn_*, loop_k_*, loop_v_*, loop_mlp_*) and the two cross-pass query tensors as the
checkpoint holds them (loop_res_query: the query and MLP rows of each core layer; loop_kv_res_query: its key and value
rows). The merged inkling2_loop layout holds the same checkpoint tensors in other names (loop_*_ctrl_*, one
loop_msg_query [4, H] per core layer). Checked: the reader gives the same checkpoint tensors for both layouts, the
messages and gates of seventy's loop match a NumPy port of the graph of that pull request (src/models/inkling2.cpp:
mix, control and the message rows of the looped core), an inkling2 file without a looped core is refused by the
engine's check, the reader and the Hub check alike, and every GGUF architecture that the Hub check accepts is one that
its family's reader reads."""

import json

import numpy as np
import pytest
import torch

from seventy import families, gguf
from seventy.gguf_inkling2 import Inkling2GGUFCheckpoint
from test_gguf import write_gguf

H, RANK, START, END, PASSES, LAYERS = 8, 4, 1, 3, 3, 4
CORE = END - START
VISITS = LAYERS + (PASSES - 1) * CORE
MODULES = ("attn", "k", "v", "mlp")
LOOP_NAMES = {"attn": "q", "k": "k", "v": "v", "mlp": "ffn"}
EPS = 1e-6
PREFIX = "model.llm."


def _weights(seed: int = 0) -> dict:
    """Random checkpoint values of the loop tensors in the checkpoint's shapes (FP32)."""
    g = torch.Generator().manual_seed(seed)
    out = {"queries": torch.randn(2 * CORE, H, generator=g), "kv_queries": torch.randn(2 * CORE, H, generator=g),
           "norm": torch.randn(H, generator=g)}
    for i in range(START, END):
        for m in MODULES:
            out[(i, m, "down")] = torch.randn(RANK, 2 * H, generator=g) * 0.3
            out[(i, m, "gain")] = torch.randn(H, RANK, generator=g) * 0.3
            out[(i, m, "forget")] = torch.randn(H, RANK, generator=g) * 0.3
    return out


def _f32(name: str, t: torch.Tensor) -> tuple:
    """A GGUF F32 tensor of a checkpoint tensor: the dims fastest first, the values in the checkpoint's order."""
    return name, tuple(reversed(t.shape)), "F32", t.contiguous().numpy().astype(np.float32).tobytes()


def write_early(folder, w: dict, meta: dict | None = None) -> None:
    """A tiny GGUF file of the early inkling2 layout (module docstring) of the checkpoint values w."""
    folder.mkdir(exist_ok=True)
    tensors = [_f32("loop_res_query.weight", w["queries"]), _f32("loop_kv_res_query.weight", w["kv_queries"])]
    for i in range(LAYERS):
        tensors.append(_f32(f"blk.{i}.attn_norm.weight", w["norm"] + i))
    for i in range(START, END):
        tensors += [_f32(f"blk.{i}.loop_{m}_{part}.weight", w[(i, m, part)]) for m in MODULES
                    for part in ("down", "gain", "forget")]
    a = "inkling2."
    head = {"general.architecture": "inkling2", a + "block_count": VISITS, a + "num_loops": PASSES,
            a + "loop.core_start": START, a + "loop.core_end": END, a + "loop.gate_rank": RANK}
    write_gguf(folder / "Inkling-2-Mini-Q4_K_M.gguf", meta if meta is not None else head, tensors)


def write_loop(folder, w: dict) -> None:
    """The same values in llama.cpp's merged inkling2_loop layout: one loop_msg_query [4, H] per core layer (query,
    key, value and MLP queries), the controllers as loop_{q,k,v,ffn}_ctrl_*."""
    folder.mkdir(exist_ok=True)
    tensors = [_f32(f"blk.{i}.attn_norm.weight", w["norm"] + i) for i in range(LAYERS)]
    q, kv = w["queries"], w["kv_queries"]
    for i in range(START, END):
        j = i - START
        tensors.append(_f32(f"blk.{i}.loop_msg_query.weight", torch.stack((q[2 * j], kv[2 * j], kv[2 * j + 1],
                                                                           q[2 * j + 1]))))
        tensors += [_f32(f"blk.{i}.loop_{LOOP_NAMES[m]}_ctrl_{part}.weight", w[(i, m, part)]) for m in MODULES
                    for part in ("down", "gain", "forget")]
    a = "inkling2_loop."
    write_gguf(folder / "Inkling-2-Mini-Q4_1.gguf",
               {"general.architecture": "inkling2_loop", a + "block_count": LAYERS, a + "loop.start": START,
                a + "loop.end": END, a + "loop.count": PASSES, a + "loop.gate_rank": RANK}, tensors)


def test_the_early_layout_reads_as_the_same_checkpoint_as_the_loop_layout(tmp_path):
    """Both layouts of the same values give the same checkpoint tensors under the same names, and the early file's
    model has its 4 layers, not its 8 layer visits."""
    w = _weights()
    write_early(tmp_path / "early", w)
    write_loop(tmp_path / "loop", w)
    early, loop = Inkling2GGUFCheckpoint(tmp_path / "early"), Inkling2GGUFCheckpoint(tmp_path / "loop")
    assert early.layers == loop.layers == LAYERS
    assert set(early.names_map) == set(loop.names_map)
    for name in loop.names_map:
        assert torch.equal(early.tensor(name), loop.tensor(name)), name
    assert torch.equal(early.tensor(PREFIX + "middle_cycle_cross_pass_queries"), w["queries"])
    assert torch.equal(early.tensor(PREFIX + "middle_cycle_cross_pass_kv_queries"), w["kv_queries"])
    for i in range(START, END):
        for m in MODULES:
            for part in ("down", "gain", "forget"):
                assert torch.equal(early.tensor(f"{PREFIX}layers.{i}.controllers.{m}.{part}_weight"), w[(i, m, part)])


def _rms(x: np.ndarray) -> np.ndarray:
    """ggml_rms_norm over the fastest axis (eps 1e-6, as the pull request's graph calls it)."""
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)


def _reference_mix(blocks: list, cur: np.ndarray, query: np.ndarray) -> np.ndarray:
    """llama_model_inkling2::graph::mix: [T, Q, H] for the queries [Q, H] (rows of a GGUF tensor) over the RMS-normed
    blocks and cur (each [T, H])."""
    states = cur[:, None]
    for block in blocks:
        states = np.concatenate([block[:, None], states], axis=1)
    states = _rms(states)
    scores = np.einsum("tsh,qh->tqs", states, query) / np.sqrt(H)
    scores = np.exp(scores - scores.max(-1, keepdims=True))
    scores /= scores.sum(-1, keepdims=True)
    return np.einsum("tqs,tsh->tqh", scores, states)


def _reference_control(cur: np.ndarray, message: np.ndarray, down, gain, forget) -> np.ndarray:
    """llama_model_inkling2::graph::control: (1 - tanh(F h)) cur + tanh(G h) message, h = D [rms(cur); rms(message)].
    down, gain, forget: the GGUF tensors as arrays [ne1, ne0] (ggml_mul_mat sums over ne0)."""
    h = np.concatenate([_rms(cur), _rms(message)], axis=-1) @ down.T
    return (1 - np.tanh(h @ forget.T)) * cur + np.tanh(h @ gain.T) * message


def _gguf_array(t) -> np.ndarray:
    """An F32 GGUF tensor's values as an array [ne1, ne0]."""
    return np.frombuffer(bytes(t.data), dtype=np.float32).reshape(tuple(reversed(t.dims))).astype(np.float64)


def test_the_loop_messages_and_gates_match_the_reference_graph(tmp_path):
    """For each core layer of a later pass: the four messages (rows 2i and 2i + 1 of loop_res_query for the query and
    the MLP, of loop_kv_res_query for the key and the value) mixed over the previous pass's blocks, and the controllers
    loop_{attn,k,v,mlp}_* that merge them into the inputs, as the graph of the pull request computes them from the
    file's tensors; seventy's loop (model.inkling2.message_queries, mix and MessageGate on the reader's checkpoint
    tensors) gives the same values."""
    from seventy.gguf import GGUFFile
    from seventy.model.inkling2 import BlockStates, MessageGate, message_queries, mix

    w = _weights(1)
    write_early(tmp_path / "early", w)
    ckpt = Inkling2GGUFCheckpoint(tmp_path / "early")
    raw = GGUFFile(tmp_path / "early" / "Inkling-2-Mini-Q4_K_M.gguf").tensors
    rng = np.random.default_rng(2)
    tokens = 5
    bank = [rng.standard_normal((tokens, H)) for _ in range(3)]
    cur = rng.standard_normal((tokens, H))
    inputs = rng.standard_normal((4, tokens, H))
    blocks = BlockStates()
    for b in bank:
        blocks.push(torch.from_numpy(b).float())
    ours = mix(blocks, torch.from_numpy(cur).float(), message_queries(ckpt, CORE).view(-1, H)).view(tokens, CORE, 4, H)
    res, kv = _gguf_array(raw["loop_res_query.weight"]), _gguf_array(raw["loop_kv_res_query.weight"])
    for i in range(START, END):
        row = 2 * (i - START)
        m_attn = _reference_mix(bank, cur, res[row : row + 2])
        m_kv = _reference_mix(bank, cur, kv[row : row + 2])
        messages = (m_attn[:, 0], m_kv[:, 0], m_kv[:, 1], m_attn[:, 1])
        for j, m in enumerate(MODULES):
            torch.testing.assert_close(ours[:, i - START, j], torch.from_numpy(messages[j]).float(), rtol=1e-5,
                                       atol=1e-6)
            parts = [_gguf_array(raw[f"blk.{i}.loop_{m}_{p}.weight"]) for p in ("down", "gain", "forget")]
            want = _reference_control(inputs[j], messages[j], *parts)
            gate = MessageGate(ckpt, f"{PREFIX}layers.{i}.controllers.{m}", EPS, "cpu")
            got = gate(torch.from_numpy(inputs[j]).float(), torch.from_numpy(messages[j]).float())
            torch.testing.assert_close(got, torch.from_numpy(want).float(), rtol=1e-5, atol=1e-6)


def _inkling_folder(folder, meta: dict) -> None:
    """A GGUF folder with Inkling 2 Mini's config.json and a one-tensor model file of this metadata."""
    from test_config_keys import inkling_raw

    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text(json.dumps(inkling_raw()))
    write_gguf(folder / "Inkling-2-Mini-Q4_K_M.gguf", meta,
               [("blk.0.attn_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes())])


def _hub_reasons(meta: dict) -> list[str]:
    from seventy.panel.models import gguf_header_reasons

    return gguf_header_reasons(meta)


def test_an_inkling2_file_without_a_looped_core_is_refused_alike(tmp_path):
    """llama.cpp's inkling2 architecture without the keys of a looped core (an Inkling 2 model without the loop of
    Inkling 2 Mini) or with a core that the visits do not hold: the engine's check before loading (load_config), the
    reader and the Hub check refuse it with the same reason; the early layout of Inkling 2 Mini passes all three."""
    from seventy.config import UnsupportedModel, load_config

    a = "inkling2."
    good = {"general.architecture": "inkling2", a + "block_count": 48, a + "num_loops": 3, a + "loop.core_start": 6,
            a + "loop.core_end": 18}
    bad = ({"general.architecture": "inkling2", a + "block_count": 24},
           {**good, a + "block_count": 40}, {**good, a + "num_loops": 1}, {**good, a + "loop.core_start": 18})
    for k, meta in enumerate(bad):
        folder = tmp_path / f"bad{k}"
        _inkling_folder(folder, meta)
        with pytest.raises(UnsupportedModel) as info:
            load_config(folder)
        reason = info.value.reasons[0]
        assert "inkling2" in reason and "loop" in reason
        assert _hub_reasons(meta) == [reason]
        with pytest.raises(ValueError, match="loop"):
            Inkling2GGUFCheckpoint(folder)
    _inkling_folder(tmp_path / "good", good)
    assert load_config(tmp_path / "good").text.family == "inkling2"
    assert _hub_reasons(good) == []


def test_a_gguf_file_of_an_architecture_that_the_family_does_not_read_is_refused_alike(tmp_path):
    """A Qwen GGUF file in a folder with Inkling 2 Mini's config.json: refused before loading, with the architectures
    that seventy reads for Inkling 2 models."""
    from seventy.config import UnsupportedModel

    _inkling_folder(tmp_path, {"general.architecture": "qwen35"})
    with pytest.raises(UnsupportedModel, match="'qwen35' is not one that seventy reads for Inkling 2 models "
                                               r"\(inkling2_loop, inkling2\)"):
        from seventy.config import load_config

        load_config(tmp_path)


def _minimal_meta(arch: str) -> dict:
    """The header keys that the Hub check needs to accept a file of arch (the looped core of the early inkling2
    layout)."""
    if arch != "inkling2":
        return {"general.architecture": arch}
    a = "inkling2."
    return {"general.architecture": arch, a + "block_count": 48, a + "num_loops": 3, a + "loop.core_start": 6,
            a + "loop.core_end": 18}


@pytest.mark.parametrize("arch", sorted(gguf.ARCHITECTURES))
def test_every_gguf_architecture_that_the_hub_check_accepts_is_read_by_its_family(tmp_path, arch):
    """The Hub check accepts a GGUF header of each architecture of gguf.ARCHITECTURES, and the reader of the family of
    that architecture (Family.gguf_checkpoint, the engine's loader) does not refuse the architecture: a one-tensor file
    stops it later (missing keys or tensors), never at the architecture."""
    meta = _minimal_meta(arch)
    assert _hub_reasons(meta) == []
    family = families.for_architecture(gguf.ARCHITECTURES[arch])
    assert family is not None and arch in family.gguf_architectures
    write_gguf(tmp_path / "model.gguf", meta, [("blk.0.attn_norm.weight", (4,), "F32",
                                                np.ones(4, np.float32).tobytes())])
    try:
        family.gguf_checkpoint(tmp_path)
    except Exception as e:
        assert "GGUF architecture" not in str(e) and "looped core" not in str(e), str(e)


def _variant_check(monkeypatch, header: bytes, only: str | None):
    """check_gguf_remote of a GGUF repository of two variants (Q4_K_M, Q8_0) whose Hub listing names the inkling2_loop
    architecture, with Inkling 2 Mini's config.json as its base model; every header read gives header."""
    import io

    import huggingface_hub
    from test_config_keys import inkling_raw

    from seventy.panel import models

    config = json.dumps(inkling_raw())
    fs = type("Fs", (), {"read_text": lambda self, path: config,
                         "open": lambda self, path, mode="rb", block_size=0: io.BytesIO(header)})
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **kw: fs())
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kw: type("Api", (), {"model_info": lambda *a, **k: None})())
    info = type("I", (), {"card_data": type("C", (), {"base_model": "o/base"})(),
                          "gguf": {"architecture": "inkling2_loop"}})()
    files = {"m-Q4_K_M.gguf": 100, "m-Q8_0.gguf": 200}
    return models.check_gguf_remote("o/m-GGUF", info, files, None, None, None, only=only)


def test_the_hub_check_of_a_named_variant_refuses_what_that_variant_cannot_load(monkeypatch, tmp_path):
    """check_remote with only (the panel's Download, the header check of one build): the variant's own reasons make
    the check refuse, also when the Hub's listing of the repository names an architecture that seventy reads (the
    other variant, whose header the check does not read); the early inkling2 layout of Inkling 2 Mini is accepted."""
    cases = ((_minimal_meta("inkling2"), True), ({"general.architecture": "inkling2"}, False),
             ({"general.architecture": "gpt2"}, False))
    for k, (meta, ok) in enumerate(cases):
        f = tmp_path / f"m{k}.gguf"
        write_gguf(f, meta, [("blk.0.attn_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes())])
        got = _variant_check(monkeypatch, f.read_bytes(), "Q4_K_M")
        asked = next(v for v in got.details["variants"] if v["name"] == "Q4_K_M")
        assert got.ok is ok and (asked["reasons"] == []) is ok, (meta, got.reasons, asked["reasons"])
        assert got.reasons == [f"variant Q4_K_M: {r}" for r in asked["reasons"]]
    listed = _variant_check(monkeypatch, b"", None)
    assert listed.ok and all(v["reasons"] == [] for v in listed.details["variants"])
