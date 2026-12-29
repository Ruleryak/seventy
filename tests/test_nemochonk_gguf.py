"""llama.cpp GGUF files of Mistral 5 Nano read like the checkpoint (seventy/gguf_nemochonk.py): the MXFP4 repacking,
the block pattern from the metadata, and, with ggml-org's GGUF files (SEVENTY_TEST_NANO_GGUF: a folder or the MTP
file) and the checkpoint in the Hugging Face cache, the tensors against the checkpoint's."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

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
    except LocalEntryNotFoundError:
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_mxfp4_unpacking_in_torch_equals_numpy(device):
    """unpack_mxfp4_torch (the loader's unpacking on the GPU) gives the bytes of unpack_mxfp4."""
    from seventy.gguf_nemochonk import unpack_mxfp4_torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    raw = np.random.default_rng(1).integers(0, 256, size=(12, 4 * 17), dtype=np.uint8)
    want = unpack_mxfp4(raw, 128)
    got = unpack_mxfp4_torch(torch.from_numpy(raw).to(device), 128)
    for a, b in zip(got, want):
        assert np.array_equal(a.cpu().numpy(), b)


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
        g.plain = False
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
    except LocalEntryNotFoundError:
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

    from seventy.gguf import model_files

    source = gguf_dir()
    files = sorted(source.glob("*.gguf")) if source.is_dir() else []
    if not files or not model_files(source)[0]:
        pytest.skip(f"no Nano GGUF model file in {source} (set SEVENTY_TEST_NANO_GGUF_DIR)")
    try:
        snap = Path(snapshot_download(NANO_REPO, local_files_only=True))
    except LocalEntryNotFoundError:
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
    assert {"nano", "nano-mxfp4", "nano-ud-q3", "nano-ud-iq2"} <= set(keys)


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


def _tiny_nano(folder: Path, kinds: dict[str, str], split: bool, seed: int = 0) -> dict:
    """A one-block nemochonk GGUF model (pattern "ME": a GDP mixer and a latent MoE) with random routed experts of
    the GGUF types kinds ("w1", "w2"), in two files (-00001-of-00002, -00002-of-00002) when split. Returns the expert
    blocks by projection (uint8 [experts, rows, bytes per row])."""
    from seventy import gguf
    from test_gguf import random_blocks, write_gguf

    a = "nemochonk."
    experts, latent, hidden = 4, 256, 512
    meta = {"general.architecture": "nemochonk", a + "block_count": 1, a + "attention.head_count_kv": 0,
            a + "feed_forward_length": 0, a + "expert_feed_forward_length": hidden, a + "ssm.group_count": 2,
            a + "ssm.state_size": 8, a + "ssm.inner_size": 16, a + "ssm.time_step_rank": 2}
    tensors, blocks = [], {}
    for i, (proj, name, (n, k)) in enumerate((("w1", "ffn_up_exps", (hidden, latent)),
                                              ("w2", "ffn_down_exps", (latent, hidden)))):
        kind = kinds[proj]
        values, _ = gguf.BLOCKS[kind]
        raw = random_blocks(kind, experts * n * (k // values), seed + i).reshape(experts, n, -1)
        blocks[proj] = raw
        tensors.append((f"blk.0.{name}.weight", (k, n, experts), kind, raw.tobytes()))
    tensors.append(("blk.0.ssm_norm.weight", (16,), "F32", np.ones(16, np.float32).tobytes()))
    folder.mkdir(parents=True, exist_ok=True)
    if split:
        write_gguf(folder / "nano-00001-of-00002.gguf", {**meta, "split.count": 2}, tensors[:1])
        write_gguf(folder / "nano-00002-of-00002.gguf", {"split.count": 2}, tensors[1:])
    else:
        write_gguf(folder / "nano.gguf", meta, tensors)
    return blocks


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("kinds", [("IQ2_XXS", "IQ1_S"), ("MXFP4", "IQ3_S"), ("Q4_K", "Q6_K")])
def test_requantized_experts_keep_their_blocks(tmp_path, split, kinds):
    """The routed experts of a requantized build (a GGUF type per projection), also from a split model, come out of
    gguf_experts as stored, per expert range, and they load as GGUF experts (gguf_expert_kinds)."""
    from seventy import gguf
    from seventy.model.latent_moe import gguf_expert_kinds

    want = dict(zip(("w1", "w2"), kinds))
    blocks = _tiny_nano(tmp_path / "m", want, split)
    g = NemoChonkGGUF(tmp_path / "m")
    for proj, kind in want.items():
        assert g.expert_kind("layers.0", proj) == kind
        rows, got_kind, k = g.gguf_experts("layers.0", proj, 1, 3)
        assert got_kind == kind and k == (256 if proj == "w1" else 512)
        assert np.array_equal(rows, blocks[proj][1:3])
        dense = gguf.dequantize(rows[1], kind).reshape(rows.shape[1], k)
        assert np.array_equal(dense, gguf.dequantize(blocks[proj][2], kind).reshape(-1, k))
    assert gguf_expert_kinds(g, "layers.0") == want


def test_mxfp4_experts_stay_on_the_mxfp4_path(tmp_path):
    from seventy.model.latent_moe import gguf_expert_kinds

    _tiny_nano(tmp_path / "m", {"w1": "MXFP4", "w2": "MXFP4"}, split=True)
    g = NemoChonkGGUF(tmp_path / "m")
    assert gguf_expert_kinds(g, "layers.0") is None
    stack = g.mxfp4_experts("layers.0", "w1", 0, 4)
    assert tuple(stack.packed.shape) == (4, 512, 128) and tuple(stack.scales.shape) == (4, 512, 8)
    if torch.cuda.is_available():
        on_gpu = g.mxfp4_experts("layers.0", "w1", 1, 3, device="cuda")
        assert on_gpu.packed.is_cuda and torch.equal(on_gpu.packed.cpu(), stack.packed[1:3])
        assert torch.equal(on_gpu.scales.cpu(), stack.scales[1:3])


def test_cpu_layer_with_gguf_experts_matches_reference():
    """On the CPU the GGUF experts stay in their blocks and the layer runs its FP32 reference with the dequantized
    weights (LatentMoE._dense_expert)."""
    from seventy.model import latent_moe as lm
    from seventy.parallel import Parallel
    from test_latent_moe_gguf import SPEC, _inputs, _layer

    t, ckpt = _layer({"w1": "IQ2_XS", "w2": "Q3_K"}, 21)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cpu")
    assert layer.gguf is not None and not layer.gguf_exact
    r, f = _inputs(5, 1)
    got = layer(r.float(), f.float())
    want = lm.reference(SPEC, lambda n: t[f"layers.0.{n}"], r, f, shared_fp8=False, expert_weight=ckpt.dense)
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-4 * want.abs().max().item())


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.model
def test_first_blocks_of_a_requantized_build_follow_the_fp32_reference():
    """The first blocks of a requantized GGUF build (SEVENTY_TEST_NANO_UD_DIR: a folder with the model file of, for
    example, unsloth's UD-IQ2_XXS, params.json and tekken.json) on one GPU in FP16 (experts on the exact GGUF kernel,
    the projections and the output head in their GGUF blocks) against the FP32 reference of the same dequantized
    values (tests/nemochonk_reference.py over the GGUF folder): logits within 2 % of their largest value, the same
    token where the reference's two best logits are clearly apart."""
    import nemochonk_reference as ref

    from seventy.config import load_config
    from seventy.engine.cache import ModelCache
    from seventy.engine.step import SequenceChunk, StepInput
    from seventy.model.nemochonk import NemoChonkTextModel

    folder = Path(os.environ.get("SEVENTY_TEST_NANO_UD_DIR", "/nonexistent"))
    if not folder.is_dir():
        pytest.skip("set SEVENTY_TEST_NANO_UD_DIR to a folder of a requantized Nano GGUF build")
    blocks = int(os.environ.get("SEVENTY_TEST_NANO_BLOCKS", "6"))
    prompt = [1, 1784, 6233, 1394, 1032, 1050, 1395, 1032, 1052, 1046, 1531, 5765, 13573, 1307, 1278, 1838, 1307]
    dev = torch.device("cuda")
    cfg = load_config(folder)
    with NemoChonkGGUF(folder) as ckpt:
        kinds = {ckpt.expert_kind(f"layers.{b.mixer_sublayer}", p) for b in ckpt.blocks[:blocks] if b.ffn == "E"
                 for p in ("w1", "w2")}
        model = NemoChonkTextModel(cfg, ckpt, dev, torch.float16, layers=blocks)
    cache = ModelCache(cfg.text, num_blocks=4, block_size=16, num_slots=2, dtype=torch.float16, device=dev)
    step = StepInput.build([SequenceChunk(prompt, 0, [1, 2], 1, logits="all")], 16, dev)
    got = model.forward(step, cache)[0].float().cpu()
    del model, cache
    torch.cuda.empty_cache()
    oracle = ref.NemoChonkReference(folder, ref.Options(fp8_weights=False, threads=max(1, os.cpu_count() // 2)),
                                    blocks=blocks)
    want, _ = oracle.forward(prompt, ref.SequenceCache())
    diff, scale = (got - want).abs().max().item(), want.abs().max().item()
    print(f"\n{folder.name}, {blocks} blocks, expert types {sorted(kinds)}: max |logit diff| {diff:.4f} of {scale:.1f};"
          f" argmax agree {(got.argmax(-1) == want.argmax(-1)).float().mean().item():.3f}")
    assert diff < 0.02 * max(scale, 1.0)
    top2 = want.topk(2, dim=-1).values
    clear = (top2[:, 0] - top2[:, 1]) > 2 * diff
    assert torch.equal(got.argmax(-1)[clear], want.argmax(-1)[clear])


UD_REPO = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"


def _ud_files() -> dict[str, Path]:
    """unsloth's Nano GGUF files on disk by repository path: the ones in the folder SEVENTY_TEST_NANO_UD_FILES
    (none without it)."""
    if not os.environ.get("SEVENTY_TEST_NANO_UD_FILES"):
        return {}
    folder = Path(os.environ["SEVENTY_TEST_NANO_UD_FILES"])
    names = ["NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf",
             "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "mmproj-BF16.gguf"]
    return {n: folder / n for n in names if (folder / n).is_file()}


@pytest.mark.model
@pytest.mark.parametrize("variant", ["IQ2_XXS", "Q3_K_XL"])
def test_the_panel_check_accepts_the_requantized_builds(monkeypatch, variant):
    """The panel's GGUF check of unsloth's repository (the headers of the real files, no network) lists the variants,
    accepts the one to download (nemochonk architecture, every block format read, its size on the GPUs), and picks
    the repository's MTP file and vision projector."""
    import io

    import huggingface_hub
    from huggingface_hub import snapshot_download

    from seventy.panel import models

    if not os.environ.get("SEVENTY_TEST_NANO_UD_FILES"):
        pytest.skip(f"set SEVENTY_TEST_NANO_UD_FILES to a folder with unsloth's Nano GGUF files ({UD_REPO})")
    files = _ud_files()
    if len(files) < 4:
        pytest.skip(f"SEVENTY_TEST_NANO_UD_FILES does not hold the 4 files of {UD_REPO}; found {sorted(files)}")
    try:
        snap = Path(snapshot_download(NANO_REPO, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"{NANO_REPO} is not in the Hugging Face cache")

    class Fs:
        def read_text(self, path):
            repo, name = path.rsplit("/", 1)
            if repo == NANO_REPO and name in ("params.json", "tekken.json"):
                return (snap / name).read_text()
            raise FileNotFoundError(path)

        def open(self, path, mode="rb", block_size=0):
            return open(files[path.split("/", 2)[2]], "rb")

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo):
            names = ["params.json", "tekken.json", "consolidated.safetensors.index.json"] if repo == NANO_REPO else []
            return type("Info", (), {"siblings": [type("S", (), {"rfilename": n})() for n in names],
                                     "card_data": None})()

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **kw: Fs())
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    sizes = {n: p.stat().st_size for n, p in files.items()}
    info = type("I", (), {"card_data": None})()
    checked = models.check_gguf_remote(UD_REPO, info, sizes, None, None, None, gpu_bytes=32 << 30, gpu_count=4,
                                       only=variant)
    d = checked.details
    by = {v["name"]: v for v in d["variants"]}
    assert set(by) == {"IQ2_XXS", "Q3_K_XL"} and checked.ok, checked.reasons
    v = by[variant]
    assert v["arch"] == "nemochonk" and not v["reasons"] and 0.9 * v["size"] < v["gpu_bytes"] < 1.1 * v["size"]
    assert d["base_model"] == NANO_REPO and d["mtp_file"]["file"].startswith("mtp-")
    assert d["mmproj_file"]["file"] == "mmproj-BF16.gguf"


def test_a_dwarfstar_mistral5_file_reads_under_the_checkpoints_names(tmp_path):
    """A small GGUF file in DwarfStar's mistral5 layout (antirez/mistral-5-nano-gguf), pattern "M-*E": block 0 is the
    GDP mixer of sublayer 0, block 1 the dense FFN of sublayer 1, block 2 the attention of sublayer 2 with the MoE
    of its "E", and mtp.* the MTP layer. Every tensor comes back under the checkpoint's name as stored: the logits,
    A_log and the GDP rows without the nemochonk conversions, the experts in their GGUF blocks."""
    from seventy import gguf
    from test_gguf import random_blocks, write_gguf

    a = "mistral5."
    meta = {"general.architecture": "mistral5", a + "hybrid_layer_pattern": "M-*E", a + "gdp.qk_head_count": 2,
            a + "gdp.num_householder": 3, a + "gdp.qk_head_dim": 8, a + "gdp.v_head_dim": 8}
    rng = np.random.default_rng(4)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)
    small = {"blk.0.attn_read.weight": f32(3), "blk.0.attn_retain.weight": f32(3), "blk.0.gdp_a_log.weight": f32(2),
             "blk.1.ffn_write.weight": f32(3), "blk.2.moe_sc_read.weight": f32(3), "output_wide_read.weight": f32(3),
             "mtp.enorm.weight": f32(32), "mtp.ffn_norm.weight": f32(32)}
    tensors = [(n, tuple(reversed(v.shape)), "F32", v.tobytes()) for n, v in small.items()]
    q8 = {"blk.0.gdp_k.weight": 48, "blk.1.ffn_up.weight": 64, "blk.2.attn_q.weight": 32, "mtp.attn_q.weight": 32}
    blocks = {n: random_blocks("Q8_0", rows, i) for i, (n, rows) in enumerate(q8.items())}
    tensors += [(n, (32, q8[n]), "Q8_0", b.tobytes()) for n, b in blocks.items()]
    experts = random_blocks("IQ2_XXS", 4 * 64 * 1, 9).reshape(4, 64, -1)
    tensors.append(("blk.2.ffn_up_exps.weight", (256, 64, 4), "IQ2_XXS", experts.tobytes()))
    write_gguf(tmp_path / "Nano-Q8_0-IQ2_XXS.gguf", meta, tensors)
    g = NemoChonkGGUF(tmp_path)
    names = {"blk.0.attn_read.weight": "layers.0.attention_connection.reader.read_logit",
             "blk.0.attn_retain.weight": "layers.0.attention_connection.writer.discount.retention_logit",
             "blk.0.gdp_a_log.weight": "layers.0.attention.decay.A_log",
             "blk.1.ffn_write.weight": "layers.1.ffn_connection.writer.write_logit",
             "blk.2.moe_sc_read.weight": "layers.2.shortcut_moe_reader.read_logit",
             "output_wide_read.weight": "wide_residual_readout.read_logit", "mtp.enorm.weight": "mtp_norm_e.weight",
             "mtp.ffn_norm.weight": "mtp_layers.0.ffn_norm.weight"}
    for raw, name in names.items():
        assert np.array_equal(g.tensor(name).numpy(), small[raw]), name
    q8_names = {"blk.0.gdp_k.weight": "layers.0.attention.wk", "blk.1.ffn_up.weight": "layers.1.ffn.ffn.w1",
                "blk.2.attn_q.weight": "layers.2.attention.wq", "mtp.attn_q.weight": "mtp_layers.0.attention.wq"}
    for raw, module in q8_names.items():
        data, kind, cols = g.gguf_part(module)
        assert kind == "Q8_0" and cols == 32 and np.array_equal(data, blocks[raw])
        want = gguf.dequantize(blocks[raw], "Q8_0").reshape(-1, 32)
        assert np.array_equal(g.tensor(module + ".weight").numpy(), want)
    assert g.expert_kind("layers.2", "w1") == "IQ2_XXS"
    assert np.array_equal(g.gguf_experts("layers.2", "w1", 1, 3)[0], experts[1:3])


def test_antirez_mistral5_file_against_the_checkpoint():
    """antirez's DwarfStar file (SEVENTY_TEST_NANO_M5_DIR: a folder with NemoChonk-Nano-95B-A7B-Preview-*.gguf of
    antirez/mistral-5-nano-gguf) against the checkpoint in the Hugging Face cache: every name exists there with its
    shape, the F32 tensors are equal, the Q8_0 projections of the first blocks are within the Q8_0 error, and the
    params from the metadata equal params.json."""
    import json

    from seventy.checkpoint import Checkpoint
    from seventy.gguf import header, model_files
    from seventy.gguf_nemochonk import m5_params, vocabulary_size

    folder = Path(os.environ.get("SEVENTY_TEST_NANO_M5_DIR", "/nonexistent"))
    if not folder.is_dir():
        pytest.skip("set SEVENTY_TEST_NANO_M5_DIR to a folder with antirez's mistral5 GGUF file")
    try:
        from huggingface_hub import snapshot_download

        ck_dir = Path(snapshot_download(NANO_REPO, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip("the Nano checkpoint is not in the Hugging Face cache")
    g, ck = NemoChonkGGUF(folder), Checkpoint(ck_dir)
    have = set(ck.names())
    for name, (raw, _) in g.names_map.items():
        if name.startswith("vision"):
            continue
        assert name in have, name
        t = g.raw[raw]
        if t.type == "F32":
            assert np.array_equal(g.tensor(name).numpy(), ck.tensor(name).float().numpy()), name
        elif name.startswith(("layers.0.", "layers.5.")):
            a, b = g.tensor(name).numpy(), ck.tensor(name).float().numpy()
            assert a.shape == b.shape and np.abs(a - b).max() < 0.01 * np.abs(b).max(), name
    assert len(g.experts_map) == 2 * (g.pattern.count("E") + 1)
    files = model_files(folder)[0]
    got = m5_params(header(files[0]).metadata, vocabulary_size(files, None))
    want = json.loads((ck_dir / "params.json").read_text())
    for key in ("dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "norm_eps", "vocab_size",
                "max_position_embeddings", "hybrid_layer_pattern", "squared_relu_tanh_clamp_scale"):
        assert got[key] == want[key], key
    for section in ("gdp", "moe"):
        assert {k: want[section][k] for k in got[section]} == got[section], section
