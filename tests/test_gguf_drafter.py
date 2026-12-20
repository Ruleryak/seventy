"""GGUF DSpark drafters (seventy/gguf_drafter.py): a small Qwen3DSparkModel drafter written as a safetensors checkpoint
and as llama.cpp's GGUF file of it (dflash architecture, the converter's names, target layers + 1, the mask token
with the tokenizer, BF16) reads back with the same configuration and the same tensors; the DSpark loader, the memory
model and the panel's folder check take the GGUF folder as the safetensors one. The GGUF drafter of Inkling 2 (a
Markov head with a recurrent state) is refused with the reason. With SEVENTY_TEST_DSPARK_GGUF (a folder with
openbmb's MiniCPM5-15B-A2.5B-DSpark.gguf) and openbmb/MiniCPM5-15B-A2.5B-DSpark in the Hugging Face cache, the real
files are compared too."""

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from seventy import memory
from seventy.checkpoint import Checkpoint
from seventy.gguf_drafter import TOP, gguf_name
from seventy.model.dspark import DSparkConfig, is_dspark
from seventy.panel import models

HIDDEN, HEADS, KV, HEAD_DIM, INTER, LAYERS, VOCAB, RANK = 64, 4, 2, 16, 128, 2, 96, 8
CONFIG = {
    "architectures": ["Qwen3DSparkModel"], "hidden_size": HIDDEN, "num_attention_heads": HEADS,
    "num_key_value_heads": KV, "head_dim": HEAD_DIM, "intermediate_size": INTER, "num_hidden_layers": LAYERS,
    "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"},
    "max_position_embeddings": 4096, "layer_types": ["full_attention"] * LAYERS, "block_size": 3,
    "target_layer_ids": [0, 2], "mask_token_id": 5, "markov_head_type": "vanilla", "markov_rank": RANK,
    "vocab_size": VOCAB, "draft_vocab_size": VOCAB, "enable_confidence_head": True, "sample_from_anchor": True,
}
KEYS = ("architectures", "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
        "num_hidden_layers", "rms_norm_eps", "rope_parameters", "block_size", "target_layer_ids", "mask_token_id",
        "markov_rank", "vocab_size", "enable_confidence_head", "sample_from_anchor")


def _tensors() -> dict[str, torch.Tensor]:
    """The drafter's tensors under the safetensors names (BF16 weights, FP32 confidence bias)."""
    g = torch.Generator().manual_seed(7)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.1).to(torch.bfloat16)
    t = {"fc.weight": r(HIDDEN, 2 * HIDDEN), "hidden_norm.weight": r(HIDDEN), "norm.weight": r(HIDDEN),
         "markov_head.markov_w1.weight": r(VOCAB, RANK), "markov_head.markov_w2.weight": r(VOCAB, RANK),
         "confidence_head.proj.weight": r(1, HIDDEN + RANK), "confidence_head.proj.bias": r(1)}
    for i in range(LAYERS):
        p = f"layers.{i}."
        t.update({p + "self_attn.q_proj.weight": r(HEADS * HEAD_DIM, HIDDEN),
                  p + "self_attn.k_proj.weight": r(KV * HEAD_DIM, HIDDEN),
                  p + "self_attn.v_proj.weight": r(KV * HEAD_DIM, HIDDEN),
                  p + "self_attn.o_proj.weight": r(HIDDEN, HEADS * HEAD_DIM),
                  p + "self_attn.q_norm.weight": r(HEAD_DIM), p + "self_attn.k_norm.weight": r(HEAD_DIM),
                  p + "input_layernorm.weight": r(HIDDEN), p + "post_attention_layernorm.weight": r(HIDDEN),
                  p + "mlp.gate_proj.weight": r(INTER, HIDDEN), p + "mlp.up_proj.weight": r(INTER, HIDDEN),
                  p + "mlp.down_proj.weight": r(HIDDEN, INTER)})
    return t


def _value(v) -> bytes:
    """A GGUF metadata value: type id and bytes (bool, uint32, float32, string, array of int32)."""
    if isinstance(v, bool):
        return struct.pack("<IB", 7, v)
    if isinstance(v, int):
        return struct.pack("<II", 4, v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    if isinstance(v, str):
        b = v.encode()
        return struct.pack("<IQ", 8, len(b)) + b
    return struct.pack("<IIQ", 9, 5, len(v)) + b"".join(struct.pack("<i", x) for x in v)


def _write_gguf(path: Path, meta: dict, tensors: dict[str, torch.Tensor]) -> None:
    """A GGUF v3 file of BF16 (or F32) tensors under GGUF names, dims fastest first."""
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta))
    for k, v in meta.items():
        head += struct.pack("<Q", len(k)) + k.encode() + _value(v)
    blobs, offset = [], 0
    for name, t in tensors.items():
        raw = t.contiguous().view(torch.int16).numpy().tobytes() if t.dtype == torch.bfloat16 else \
            t.float().numpy().tobytes()
        kind = 30 if t.dtype == torch.bfloat16 else 0
        dims = tuple(reversed(t.shape))
        head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
        head += b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", kind, offset)
        blobs.append(raw + b"\0" * (-len(raw) % 32))
        offset += len(blobs[-1])
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + b"".join(blobs))


def _meta(**extra) -> dict:
    """The dflash metadata that llama.cpp's converter writes for CONFIG."""
    a = "dflash."
    return {"general.architecture": "dflash", a + "block_count": LAYERS, a + "context_length": 4096,
            a + "embedding_length": HIDDEN, a + "feed_forward_length": INTER, a + "attention.head_count": HEADS,
            a + "attention.head_count_kv": KV, a + "rope.freq_base": 5000000.0,
            a + "attention.layer_norm_rms_epsilon": 1e-06, a + "attention.key_length": HEAD_DIM,
            a + "attention.value_length": HEAD_DIM, a + "block_size": 3, a + "target_layers": [1, 3],
            a + "sample_from_anchor": True, a + "has_confidence_head": True, "tokenizer.ggml.mask_token_id": 5,
            **extra}


@pytest.fixture
def drafters(tmp_path):
    """(safetensors drafter folder, GGUF drafter folder) of the same weights."""
    tensors = _tensors()
    st = tmp_path / "st"
    st.mkdir()
    (st / "config.json").write_text(json.dumps(CONFIG))
    save_file(tensors, str(st / "model.safetensors"))
    gg = tmp_path / "gguf"
    gg.mkdir()
    _write_gguf(gg / "Tiny-DSpark.gguf", _meta(), {gguf_name(n): t for n, t in tensors.items()})
    return st, gg


def test_a_gguf_dspark_drafter_reads_as_its_safetensors_checkpoint(drafters):
    st, gg = drafters
    raw = memory.drafter_config(gg)
    assert {k: raw[k] for k in KEYS} == {k: CONFIG[k] for k in KEYS}
    assert is_dspark(gg) and DSparkConfig.load(gg) == DSparkConfig.load(st)
    with Checkpoint(gg) as g, Checkpoint(st) as s:
        assert sorted(g.names()) == sorted(s.names())
        for name in s.names():
            assert torch.equal(g.tensor(name), s.tensor(name).float()), name
        assert "confidence_head.proj.weight" in g
        assert torch.equal(g.dense_part("layers.1.self_attn.q_proj.weight", rows=(16, 48)),
                           s.dense_part("layers.1.self_attn.q_proj.weight", rows=(16, 48)).float())
    values = sum(t.numel() for t in _tensors().values())
    assert memory.checkpoint_bytes(gg) == 2 * values
    assert memory.DrafterShape.from_checkpoint(gg) == memory.DrafterShape.from_checkpoint(st)


def test_the_panel_checks_a_gguf_drafter_folder_as_a_drafter(drafters):
    st, gg = drafters
    a, b = models.check(gg), models.check(st)
    assert a.kind == b.kind == "drafter" and a.ok and b.ok
    keys = ("method", "block_size", "drafts", "target_layers", "layers", "hidden")
    assert {k: a.details[k] for k in keys} == {k: b.details[k] for k in keys}
    assert a.details["method"] == "DSpark" and a.details["target_layers"] == [0, 2]


def test_the_gguf_drafter_of_inkling_is_refused_with_the_reason(tmp_path):
    """unsloth's dspark-Inkling-2-Mini-*.gguf (a Markov head with a recurrent state, has_markov_context): not read;
    the reason names the checkpoint's own drafter."""
    tensors = {"markov_w1.weight": torch.zeros(VOCAB, RANK, dtype=torch.bfloat16),
               "joint_proj.weight": torch.zeros(RANK, 2 * HIDDEN, dtype=torch.bfloat16)}
    _write_gguf(tmp_path / "dspark-Inkling-2-Mini-BF16.gguf", _meta(**{"dflash.has_markov_context": True}), tensors)
    reasons = memory.drafter_problems(None, tmp_path)
    assert len(reasons) == 1 and "mtp" in reasons[0]
    assert not is_dspark(tmp_path)


def test_names_of_the_converter():
    """The GGUF names of llama.cpp's converter (gguf-py tensor_mapping: model.hidden_norm -> enc.output_norm, the
    Markov head and the confidence head) and of a layer."""
    assert TOP["hidden_norm.weight"] == "enc.output_norm.weight" and TOP["norm.weight"] == "output_norm.weight"
    assert gguf_name("layers.3.self_attn.o_proj.weight") == "blk.3.attn_output.weight"
    assert gguf_name("layers.0.post_attention_layernorm.weight") == "blk.0.ffn_norm.weight"
    with pytest.raises(KeyError):
        gguf_name("lm_head.weight")


def test_openbmb_dspark_gguf_equals_its_safetensors_drafter():
    """openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF (BF16) against openbmb/MiniCPM5-15B-A2.5B-DSpark: the same config
    values and every tensor equal (needs both on this machine)."""
    folder = os.environ.get("SEVENTY_TEST_DSPARK_GGUF")
    if not folder:
        pytest.skip("set SEVENTY_TEST_DSPARK_GGUF to a folder with MiniCPM5-15B-A2.5B-DSpark.gguf")
    try:
        from huggingface_hub import snapshot_download

        st = Path(snapshot_download("openbmb/MiniCPM5-15B-A2.5B-DSpark", local_files_only=True))
    except Exception:
        pytest.skip("openbmb/MiniCPM5-15B-A2.5B-DSpark is not in the Hugging Face cache")
    raw, want = memory.drafter_config(folder), json.loads((st / "config.json").read_text())
    assert {k: raw[k] for k in KEYS if k in want} == {k: want[k] for k in KEYS if k in want}
    with Checkpoint(folder) as g, Checkpoint(st) as s:
        assert sorted(g.names()) == sorted(s.names())
        for name in s.names():
            assert torch.equal(g.tensor(name), s.tensor(name).float()), name
