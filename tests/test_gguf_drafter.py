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
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError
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
    with pytest.raises(ValueError, match="--draft-model mtp"):
        is_dspark(tmp_path)


@pytest.mark.parametrize("drafter", ["inkling", "dspark"])
def test_a_gguf_model_folder_without_config_json_says_so_with_a_drafter_beside_the_model(tmp_path, monkeypatch,
                                                                                         capsys, drafter):
    """A GGUF model folder without config.json, with a GGUF drafter file beside the model file (unsloth's
    dspark-Inkling-2-Mini-*.gguf, or a DSpark drafter): load_config and `seventy engine` say that the folder has no
    config.json and that a GGUF folder needs the base model's config.json, not the drafter's problem, and the drafter's
    configuration does not become the model's. The drafter's own folder still reads as the drafter."""
    import seventy.__main__ as cli
    from seventy import families
    from seventy.config import UnsupportedModel, load_config

    folder = tmp_path / "model"
    folder.mkdir()
    r = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)
    _write_gguf(folder / "Inkling-2-Mini-UD-Q4_K_XL.gguf", {"general.architecture": "inkling2_loop"},
                {"token_embd.weight": r(64, 32), "output_norm.weight": r(32).float()})
    if drafter == "inkling":
        _write_gguf(folder / "dspark-Inkling-2-Mini-Q8_0.gguf", _meta(**{"dflash.has_markov_context": True}),
                    {"markov_w1.weight": r(VOCAB, RANK), "joint_proj.weight": r(RANK, 2 * HIDDEN)})
    else:
        _write_gguf(folder / "Tiny-DSpark.gguf", _meta(), {gguf_name(n): t for n, t in _tensors().items()})
    assert families.folder_config(folder) is None
    with pytest.raises(UnsupportedModel) as e:
        load_config(folder)
    assert e.value.reasons == [f"no config.json in {folder} (a GGUF folder also needs the base model's config.json "
                               f"and tokenizer.json: --model OWNER/NAME:VARIANT, or Download on the panel's Models "
                               f"page, makes the folder of a GGUF model on the Hugging Face Hub with them)"]
    monkeypatch.setattr(cli, "_gpu_problems", lambda tp: [])
    assert cli.main(["engine", "--model", str(folder)]) == 1
    out = capsys.readouterr().out
    assert "no config.json in" in out and "loop adapter" not in out and "drafter" not in out
    alone = tmp_path / "drafter"
    alone.mkdir()
    name = next(f.name for f in folder.glob("*.gguf") if "Inkling-2-Mini-UD" not in f.name)
    (alone / name).symlink_to(folder / name)
    if drafter == "inkling":
        with pytest.raises(ValueError, match="--draft-model mtp"):
            families.folder_config(alone)
    else:
        assert families.folder_config(alone)["architectures"] == ["Qwen3DSparkModel"]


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
    except LocalEntryNotFoundError:
        pytest.skip("openbmb/MiniCPM5-15B-A2.5B-DSpark is not in the Hugging Face cache")
    raw, want = memory.drafter_config(folder), json.loads((st / "config.json").read_text())
    assert {k: raw[k] for k in KEYS if k in want} == {k: want[k] for k in KEYS if k in want}
    with Checkpoint(folder) as g, Checkpoint(st) as s:
        assert sorted(g.names()) == sorted(s.names())
        for name in s.names():
            assert torch.equal(g.tensor(name), s.tensor(name).float()), name


def test_the_inkling_dspark_gguf_reads_as_mtp_safetensors(tmp_path):
    """unsloth's dspark-Inkling-2-Mini-*.gguf as llama.cpp's converter writes it (conversion/inkling2.py: the layer
    names, ctx_mix and markov_ctx_mix as the softmax rows of fuse_weight, the mask embedding copied to each mask
    row, markov_w1 cut to the unpadded vocabulary, the head times hidden_out folded into markov_w2): InklingDraftGGUF
    gives the tensors of mtp.safetensors, alpha = softmax(fuse_weight) and the fold. Beside an Inkling 2 model it is
    the model's own drafter (--draft-model mtp), and the memory model counts it."""
    from seventy.families import named
    from seventy.gguf_drafter import INKLING_LAYER, INKLING_TOP, InklingDraftGGUF, markov_context_file

    g = torch.Generator().manual_seed(3)
    hidden, rank, vocab, unpadded, layers, feats = 32, 8, 48, 40, 2, 3
    r = lambda *s: (torch.randn(*s, generator=g) * 0.1).to(torch.bfloat16)
    mtp = {"norm.weight": r(hidden), "mask_embed": r(hidden), "fuse_weight": r(layers + 1, feats),
           "markov_head.dflare_norm.weight": r(hidden), "markov_head.markov_w1.weight": r(vocab, rank),
           "markov_head.rnn_proj.weight": r(3 * rank, 2 * rank + 2 * hidden),
           "markov_head.rnn_proj.bias": r(3 * rank), "markov_head.hidden_out.weight": r(hidden, rank),
           "markov_head.hidden_out.bias": r(hidden)}
    for i in range(layers):
        for k in INKLING_LAYER:
            mtp[f"layers.{i}.{k}"] = r(hidden) if "norm" in k else r(hidden, hidden)
    head = r(vocab, hidden).double()
    out = {INKLING_TOP[n]: mtp[n] for n in INKLING_TOP}
    out["markov_w1.weight"] = mtp["markov_head.markov_w1.weight"][:unpadded]
    out["mask_embd.weight"] = mtp["mask_embed"].float().unsqueeze(0).expand(4, -1).contiguous()
    alpha = torch.softmax(mtp["fuse_weight"].float(), dim=-1)
    for i in range(layers):
        out[f"blk.{i}.ctx_mix.weight"] = alpha[i].contiguous()
        for k, v in INKLING_LAYER.items():
            out[f"blk.{i}.{v}"] = mtp[f"layers.{i}.{k}"]
    out["markov_ctx_mix.weight"] = alpha[-1].contiguous()
    fold_w = (head[:unpadded] @ mtp["markov_head.hidden_out.weight"].double()).float()
    fold_b = (head[:unpadded] @ mtp["markov_head.hidden_out.bias"].double()).float()
    out["markov_w2.weight"], out["markov_w2.bias"] = fold_w, fold_b
    meta = _meta(**{"dflash.has_markov_context": True, "dflash.block_count": layers})
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Inkling2LoopForConditionalGeneration"],
                                                      "mtp_config": {"num_hidden_layers": layers}}))
    _write_gguf(tmp_path / "dspark-Inkling-2-Mini-BF16.gguf", meta, out)
    assert markov_context_file(tmp_path).name == "dspark-Inkling-2-Mini-BF16.gguf"
    src = InklingDraftGGUF(tmp_path)
    for name, want in mtp.items():
        if name in ("fuse_weight", "markov_head.hidden_out.weight", "markov_head.hidden_out.bias"):
            continue
        want = want[:unpadded] if name == "markov_head.markov_w1.weight" else want
        assert torch.equal(src.tensor(name), want.float()), name
    assert torch.equal(src.alpha(), alpha)
    w, b = src.fold()
    assert torch.equal(w, fold_w) and torch.equal(b, fold_b)
    assert named("inkling2").folder_has_mtp(tmp_path)
    from seventy.config import has_mtp

    assert has_mtp(tmp_path)
    values = sum(t.numel() for t in out.values())
    assert memory.own_drafter_bytes(tmp_path) == 2 * values


def test_the_inkling_dspark_gguf_in_unsloths_layout_reads_as_mtp_safetensors(tmp_path):
    """unsloth's own layout of the Inkling 2 DSpark drafter (dspark/dspark-Inkling-2-Mini-BF16.gguf: fuse_weight,
    hidden_out and the padded markov_w1 as they are, F32 for the vectors, no has_markov_context key): it is found
    beside the model, every tensor of mtp.safetensors reads back equal, alpha is softmax(fuse_weight), and the
    drafter folds hidden_out with the target's head itself (folded is False)."""
    from seventy.families import named
    from seventy.gguf_drafter import UNSLOTH_LAYER, UNSLOTH_TOP, InklingDraftGGUF, markov_context_file

    g = torch.Generator().manual_seed(5)
    hidden, rank, vocab, layers, feats = 32, 8, 48, 2, 3
    r = lambda *s: (torch.randn(*s, generator=g) * 0.1).to(torch.bfloat16)
    mtp = {"norm.weight": r(hidden), "mask_embed": r(hidden), "fuse_weight": r(layers + 1, feats),
           "markov_head.dflare_norm.weight": r(hidden), "markov_head.markov_w1.weight": r(vocab, rank),
           "markov_head.rnn_proj.weight": r(3 * rank, 2 * rank + 2 * hidden),
           "markov_head.rnn_proj.bias": r(3 * rank), "markov_head.hidden_out.weight": r(hidden, rank),
           "markov_head.hidden_out.bias": r(hidden)}
    for i in range(layers):
        for k in UNSLOTH_LAYER:
            mtp[f"layers.{i}.{k}"] = r(hidden) if "norm" in k else r(hidden, hidden)
    out = {UNSLOTH_TOP[n]: (t.float() if t.dim() == 1 or n == "fuse_weight" else t) for n, t in mtp.items()
           if n in UNSLOTH_TOP}
    for i in range(layers):
        for k, v in UNSLOTH_LAYER.items():
            t = mtp[f"layers.{i}.{k}"]
            out[f"blk.{i}.{v}"] = t.float() if t.dim() == 1 else t
    meta = _meta(**{"dflash.block_count": layers})
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Inkling2LoopForConditionalGeneration"],
                                                      "mtp_config": {"num_hidden_layers": layers}}))
    _write_gguf(tmp_path / "dspark-Inkling-2-Mini-BF16.gguf", meta, out)
    assert markov_context_file(tmp_path).name == "dspark-Inkling-2-Mini-BF16.gguf"
    src = InklingDraftGGUF(tmp_path)
    assert not src.folded
    for name, want in mtp.items():
        assert torch.equal(src.tensor(name), want.float()), name
    assert torch.equal(src.alpha(), torch.softmax(mtp["fuse_weight"].float(), dim=-1))
    with pytest.raises(ValueError, match="hidden_out"):
        src.fold()
    assert named("inkling2").folder_has_mtp(tmp_path)
    file = tmp_path / "dspark-Inkling-2-Mini-BF16.gguf"
    assert markov_context_file(file) == file
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Inkling2LoopForConditionalGeneration"],
                                                      "mtp_config": {"num_hidden_layers": layers,
                                                                     "markov_rank": rank}}))
    cfg = types.SimpleNamespace(text=types.SimpleNamespace(vocab_size=vocab))
    assert named("inkling2").own_drafter_growth(cfg, tmp_path) == vocab * rank * 2 + vocab * 4


def test_a_gguf_folder_with_mtp_safetensors_is_a_gguf_model_with_that_drafter(tmp_path):
    """A GGUF model folder with Inkling 2's DSpark drafter in mtp.safetensors beside the GGUF file (the file of the
    Hugging Face checkpoint): the folder is a GGUF model (config.is_gguf_folder; the memory model counts the GGUF file
    and not mtp.safetensors as the model), and mtp.safetensors is its own drafter (has_mtp, own_drafter_bytes), also
    when a DSpark GGUF file is beside it (the drafter reads mtp.safetensors first). A folder with other safetensors
    files stays a safetensors checkpoint."""
    from seventy.config import has_mtp, is_gguf_folder

    g = torch.Generator().manual_seed(9)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.1).to(torch.bfloat16)
    config = {"architectures": ["Inkling2LoopForConditionalGeneration"], "mtp_config": {"num_hidden_layers": 2}}
    folders = {}
    for name in ("plain", "with_mtp"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config))
        _write_gguf(folder / "Inkling-2-Mini-Q8_0.gguf", {"general.architecture": "inkling2_loop"},
                    {"token_embd.weight": r(64, 32), "output_norm.weight": r(32).float()})
        folders[name] = folder
    folder = folders["with_mtp"]
    save_file({"norm.weight": r(32), "mask_embed": r(32)}, str(folder / "mtp.safetensors"))
    size = (folder / "mtp.safetensors").stat().st_size
    assert is_gguf_folder(folder) and is_gguf_folder(folders["plain"])
    assert memory.checkpoint_bytes(folder) == memory.checkpoint_bytes(folders["plain"]) > 0
    assert has_mtp(folder) and not has_mtp(folders["plain"])
    assert memory.own_drafter_bytes(folder) == size
    assert memory.own_drafter_bytes(folders["plain"]) == 0
    _write_gguf(folder / "dspark-Inkling-2-Mini-BF16.gguf", _meta(**{"dflash.has_markov_context": True}),
                {"token_embd.weight": r(8, 32)})
    assert memory.own_drafter_bytes(folder) == size
    save_file({"model.norm.weight": r(32)}, str(folder / "model.safetensors"))
    assert not is_gguf_folder(folder)


def _inkling_dspark_files():
    """(the Inkling 2 Mini snapshot with mtp.safetensors, the folder of SEVENTY_TEST_INKLING_DSPARK_GGUF with
    unsloth's dspark-Inkling-2-Mini-BF16.gguf), or a skip when the variable is not set (a failure when its folder
    does not hold the file)."""
    folder = os.environ.get("SEVENTY_TEST_INKLING_DSPARK_GGUF")
    if not folder:
        pytest.skip("set SEVENTY_TEST_INKLING_DSPARK_GGUF to the folder of dspark-Inkling-2-Mini-BF16.gguf")
    if not (Path(folder) / "dspark-Inkling-2-Mini-BF16.gguf").is_file():
        pytest.fail(f"SEVENTY_TEST_INKLING_DSPARK_GGUF={folder} has no dspark-Inkling-2-Mini-BF16.gguf: set the folder "
                    "that holds the file (the dspark folder of a download of unsloth/Inkling-2-Mini-GGUF)")
    try:
        from huggingface_hub import snapshot_download

        base = Path(snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True,
                                      allow_patterns=["config.json", "mtp.safetensors"]))
    except LocalEntryNotFoundError:
        pytest.skip("thinkingmachines/Inkling-2-Mini is not in the Hugging Face cache")
    if not (base / "mtp.safetensors").is_file():
        pytest.skip("mtp.safetensors of thinkingmachines/Inkling-2-Mini is not in the Hugging Face cache")
    return base, Path(folder)


def test_unsloths_bf16_inkling_dspark_gguf_equals_mtp_safetensors():
    """unsloth's dspark/dspark-Inkling-2-Mini-BF16.gguf against mtp.safetensors of thinkingmachines/Inkling-2-Mini:
    every tensor equal (the 54 of the file) and the same alpha."""
    from safetensors import safe_open

    from seventy.gguf_drafter import InklingDraftGGUF

    base, folder = _inkling_dspark_files()
    src = InklingDraftGGUF(folder)
    assert not src.folded
    with safe_open(base / "mtp.safetensors", "pt") as f:
        names = list(f.keys())
        for name in names:
            assert torch.equal(src.tensor(name), f.get_tensor(name).float()), name
        assert torch.equal(src.alpha(), torch.softmax(f.get_tensor("fuse_weight").float(), dim=-1))
    assert len(names) == len(src.file.tensors) == 54


@pytest.mark.gpu
def test_the_inkling_drafter_from_unsloths_bf16_gguf_has_the_weights_of_mtp_safetensors(tmp_path):
    """The Inkling 2 DSpark drafter built from mtp.safetensors and from unsloth's BF16 GGUF file beside the same
    target head: every weight on the GPU equal, the folded Markov head included, so the drafts are the same."""
    from types import SimpleNamespace

    from seventy.model.inkling2_dspark import Inkling2Drafter

    base, folder = _inkling_dspark_files()
    (tmp_path / "config.json").write_text((base / "config.json").read_text())
    (tmp_path / "dspark-Inkling-2-Mini-BF16.gguf").symlink_to(folder / "dspark-Inkling-2-Mini-BF16.gguf")
    rows = 201024
    g = torch.Generator(device="cuda").manual_seed(11)
    head = (torch.randn(rows, 2304, generator=g, device="cuda") * 0.02).half()
    target = SimpleNamespace(lm_head=head, lm_head_packed=None, vocab_parts=[(0, rows)])
    a = Inkling2Drafter(base, target, "cuda", num_slots=0)
    b = Inkling2Drafter(tmp_path, target, "cuda", num_slots=0)
    for name in ("norm", "mask_embed", "alpha", "markov_norm", "w1", "rnn_step", "rnn_ctx", "rnn_bias", "fold_w",
                 "fold_b"):
        x, y = getattr(a, name), getattr(b, name)
        x, y = (x.weight, y.weight) if hasattr(x, "weight") else (x, y)
        assert torch.equal(x, y), name
    for la, lb in zip(a.layers, b.layers):
        for key, value in vars(la).items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, getattr(lb, key)), key
