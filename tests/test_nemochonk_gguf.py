"""llama.cpp GGUF files of Mistral 5 Nano read like the checkpoint (seventy/gguf_nemochonk.py): the MXFP4 repacking,
the block pattern from the metadata, and, with ggml-org's GGUF files (SEVENTY_TEST_NANO_GGUF: a folder or the MTP
file) and the checkpoint in the Hugging Face cache, the tensors against the checkpoint's."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from seventy.gguf import dequantize
from seventy.gguf_nemochonk import NemoChonkGGUF, logit, pattern_of, unpack_mxfp4
from seventy.model.nemochonk import mxfp4_dequantize

NANO_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
GGUF_REPO = "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"


def gguf_dir() -> Path:
    """The folder of ggml-org's Nano GGUF files: SEVENTY_TEST_NANO_GGUF_DIR, else their snapshot in the Hugging Face
    cache (a folder that does not exist when neither has them)."""
    if os.environ.get("SEVENTY_TEST_NANO_GGUF_DIR"):
        return Path(os.environ["SEVENTY_TEST_NANO_GGUF_DIR"])
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(GGUF_REPO, local_files_only=True))
    except Exception:
        return Path(GGUF_REPO)


def test_mxfp4_repacking_keeps_the_values():
    g = np.random.default_rng(0)
    rows, values = 6, 96
    blocks = g.integers(0, 256, size=(rows, values // 32, 17), dtype=np.uint8)
    blocks[:, :, 0] = g.integers(110, 140, size=(rows, values // 32), dtype=np.uint8)
    raw = blocks.reshape(rows, -1)
    codes, scales = unpack_mxfp4(raw, values)
    assert codes.shape == (rows, values // 2) and scales.shape == (rows, values // 32)
    want = dequantize(raw, "MXFP4")
    got = mxfp4_dequantize(torch.from_numpy(codes), torch.from_numpy(scales), torch.float32).numpy()
    assert np.array_equal(got, want)


def test_pattern_from_the_metadata():
    a = "nemochonk."
    meta = {a + "block_count": 5, a + "nextn_predict_layers": 1,
            a + "attention.head_count_kv": np.array([0, 1, 0, 0, 1]),
            a + "feed_forward_length": np.array([12, 0, 0, 0, 0]),
            a + "expert_feed_forward_length": np.array([0, 4, 4, 0, 4])}
    assert pattern_of(meta) == "M-*EMEM"


def test_logit_inverts_the_stored_values():
    x = np.array([-3.0, 0.0, 2.5], dtype=np.float32)
    s = 1 / (1 + np.exp(-x))
    assert np.allclose(logit(s), x, atol=1e-5)
    assert np.isinf(logit(np.array([0.0, 1.0]))).all()


def _gguf_source() -> NemoChonkGGUF:
    path = os.environ.get("SEVENTY_TEST_NANO_GGUF")
    if not path:
        mtp = sorted(gguf_dir().glob("mtp-*.gguf")) if gguf_dir().is_dir() else []
        path = str(mtp[0]) if mtp else None
    if path is None or not Path(path).exists():
        pytest.skip(f"no Nano GGUF (set SEVENTY_TEST_NANO_GGUF or SEVENTY_TEST_NANO_GGUF_DIR, or download {GGUF_REPO})")
    if path.endswith(".gguf"):
        from seventy.gguf import GGUFFile

        f = GGUFFile(path)
        g = NemoChonkGGUF.__new__(NemoChonkGGUF)
        g.path = Path(path)
        g._setup(f.metadata, g.path)
        g._add(f.tensors, "mtp:", len(g.blocks), mtp_only=True)
        return g
    return NemoChonkGGUF(path)


@pytest.mark.model
def test_tensors_match_the_checkpoint(monkeypatch):
    from huggingface_hub import snapshot_download

    from seventy.checkpoint import Checkpoint

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    g = _gguf_source()
    try:
        ck = Checkpoint(snapshot_download(NANO_REPO, local_files_only=True))
    except Exception:
        pytest.skip(f"{NANO_REPO} is not in the Hugging Face cache")
    names = [n for n in g.names() if ".experts." not in n]
    names += [n for n in g.names() if ".experts.7." in n or ".experts.300." in n]
    assert len(names) > 20
    for n in names:
        a, b = g.tensor(n), ck.tensor(n)
        assert a.shape == b.shape, n
        if ".experts." in n:
            assert torch.equal(a, b.view(torch.uint8)), n
            continue
        kind = g.raw[g.names_map[n][0]].type
        rel = float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))
        assert rel <= (6e-3 if kind == "Q8_0" else 1e-2), (n, kind, rel)


def _gguf_folder(tmp_path) -> Path:
    """A GGUF folder of ggml-org's files (gguf_dir) with the checkpoint's params.json and tekken.json."""
    from huggingface_hub import snapshot_download

    source = gguf_dir()
    files = sorted(source.glob("*.gguf")) if source.is_dir() else []
    if not any(not f.name.startswith("mtp") for f in files):
        pytest.skip(f"no Nano GGUF model file in {source} (set SEVENTY_TEST_NANO_GGUF_DIR)")
    try:
        snap = Path(snapshot_download(NANO_REPO, local_files_only=True))
    except Exception:
        pytest.skip(f"{NANO_REPO} is not in the Hugging Face cache")
    for f in files:
        (tmp_path / f.name).symlink_to(f)
    for name in ("params.json", "tekken.json"):
        (tmp_path / name).symlink_to(snap / name)
    return tmp_path


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.model
def test_first_blocks_from_gguf_follow_the_checkpoint(tmp_path):
    """The first blocks of the model loaded from the GGUF file (Q8_0 projections in their blocks, MXFP4 experts) and
    from the checkpoint (FP8 block-32 projections), both on one GPU in FP16: logits within 3 % of their largest
    value, the same token where the checkpoint's two best logits are clearly apart."""
    from huggingface_hub import snapshot_download

    from seventy.checkpoint import Checkpoint
    from seventy.config import load_config
    from seventy.engine.cache import ModelCache
    from seventy.engine.step import SequenceChunk, StepInput
    from seventy.model.nemochonk import NemoChonkTextModel

    folder = _gguf_folder(tmp_path)
    blocks = int(os.environ.get("SEVENTY_TEST_NANO_BLOCKS", "4"))
    prompt = [1, 1784, 6233, 1394, 1032, 1050, 1395, 1032, 1052, 1046, 1531, 5765, 13573, 1307, 1278, 1838, 1307]
    dev = torch.device("cuda")
    out = []
    for source in ("gguf", "checkpoint"):
        path = folder if source == "gguf" else Path(snapshot_download(NANO_REPO, local_files_only=True))
        cfg = load_config(path)
        ckpt = NemoChonkGGUF(folder) if source == "gguf" else Checkpoint(path)
        with ckpt:
            model = NemoChonkTextModel(cfg, ckpt, dev, torch.float16, layers=blocks)
        cache = ModelCache(cfg.text, num_blocks=4, block_size=16, num_slots=2, dtype=torch.float16, device=dev)
        step = StepInput.build([SequenceChunk(prompt, 0, [1, 2], 1, logits="all")], 16, dev)
        out.append(model.forward(step, cache)[0].float().cpu())
        del model, cache
        torch.cuda.empty_cache()
    got, want = out
    diff, scale = (got - want).abs().max().item(), want.abs().max().item()
    print(f"\nGGUF vs checkpoint, {blocks} blocks: max |logit diff| {diff:.3f} of {scale:.1f}")
    assert diff < 0.03 * max(scale, 1.0)
    top2 = want.topk(2, dim=-1).values
    clear = (top2[:, 0] - top2[:, 1]) > 2 * diff
    assert torch.equal(got.argmax(-1)[clear], want.argmax(-1)[clear])


@pytest.mark.model
def test_params_from_the_gguf_metadata(tmp_path):
    """params_from_gguf gives the NanoConfig of the checkpoint's params.json, but for what GGUF files do not hold:
    the FP8 block size and the vision encoder's image token."""
    import dataclasses
    import json

    from seventy.families.nemochonk import parse_params
    from seventy.gguf_nemochonk import params_from_gguf

    folder = _gguf_folder(tmp_path)
    params = params_from_gguf(folder)
    problems: list[str] = []
    got = parse_params(params, problems)
    want = parse_params(json.loads((folder / "params.json").read_text()), problems)
    assert not problems
    drop = {"fp8_block": 0, "image_token_id": None}
    assert dataclasses.replace(got, **drop) == dataclasses.replace(want, **drop)
    for key in ("dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "vocab_size",
                "max_position_embeddings"):
        assert params[key] == json.loads((folder / "params.json").read_text())[key], key


@pytest.mark.model
def test_stacked_experts_equal_the_expert_tensors():
    g = _gguf_source()
    stem = next(iter(g.experts_map)).rsplit(".experts.", 1)[0]
    for proj in ("w1", "w2"):
        stack = g.mxfp4_experts(stem, proj, 5, 9)
        for i, e in enumerate(range(5, 9)):
            assert torch.equal(stack.packed[i], g.tensor(f"{stem}.experts.{e}.{proj}.weight"))
            assert torch.equal(stack.scales[i], g.tensor(f"{stem}.experts.{e}.{proj}.weight_scale"))


def test_the_panel_recommends_the_gguf_build(tmp_path):
    """The family registers llama.cpp's nemochonk architecture, so the panel lists ggml-org's MXFP4 build."""
    from seventy import gguf
    from seventy.panel import models

    assert gguf.ARCHITECTURES["nemochonk"] == "NemoChonkForCausalLM"
    keys = [r["key"] for r in models.recommended([], tmp_path)]
    assert "nano" in keys and "nano-mxfp4" in keys


def test_q8_0_blocks_keep_their_values():
    """GGUF Q8_0 rows (FP16 scale, then 32 int8 values per block) become an fmt 1 block weight with the same values
    (latent_moe.gguf_q8_weight), and from_q8 equals from_q8_blocks of its own blocks."""
    import types

    import torch

    from seventy.model.latent_moe import gguf_q8_weight
    from seventy.ops.latent_moe import Fp8BlockWeight

    g = np.random.default_rng(0)
    rows, k = 40, 128
    q = g.integers(-127, 128, (rows, k // 32, 32)).astype(np.int8)
    d = (g.random((rows, k // 32)) * 0.01 + 1e-4).astype(np.float16)
    data = np.concatenate([d[..., None].view(np.uint8), q.view(np.uint8)], axis=-1).reshape(rows, -1)

    def part(module, rows=None, cols=None):
        r0, r1 = rows or (0, 40)
        c0, c1 = cols or (0, k)
        return data[r0:r1, c0 // 32 * 34 : c1 // 32 * 34], "Q8_0", c1 - c0

    ckpt = types.SimpleNamespace(gguf_type=lambda module: "Q8_0", gguf_part=part)
    weight = gguf_q8_weight(ckpt, [("a", (0, 24)), ("b", (24, 40))], None, "cpu")
    want = (torch.from_numpy(q.astype(np.float32)) * torch.from_numpy(d.astype(np.float32))[..., None]).half().float()
    assert torch.equal(weight.dequantize(), want.reshape(rows, k))
    assert gguf_q8_weight(ckpt, [("a", None)], (0, 96), "cpu") is None
    w = torch.from_numpy(g.standard_normal((33, 128)).astype(np.float32)) * 0.05
    a = Fp8BlockWeight.from_q8(w)
    blocks = w.view(33, 4, 32)
    scale = blocks.abs().amax(-1, keepdim=True) / 127.0
    b = Fp8BlockWeight.from_q8_blocks((blocks / scale).round().to(torch.int8).view(33, 128), scale.squeeze(-1).half())
    assert torch.equal(a.wpk, b.wpk) and torch.equal(a.wex, b.wex) and torch.equal(a.col_scale, b.col_scale)
