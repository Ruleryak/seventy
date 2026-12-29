"""Mistral 5 Nano images: the token grid, the resize and the transparency rule against mistral_common itself (the
reference extra pins it) and against tests/nano_vision_reference.py, the prompt spans of the chat encoding, and
seventy's Pixtral tower on the GPU against the FP32 CPU reference."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

import nano_vision_reference as ref
from seventy import multimodal as mm

IMAGE = os.environ.get("SEVENTY_TEST_IMAGE")
"""An image file for the GPU test (a synthetic image without it)."""


MISTRAL_COMMON = "2.0.0rc1"
"""The mistral_common release whose image rules seventy and tests/nano_vision_reference.py port (the reference
extra pins it)."""


def mistral_common_image():
    """mistral_common's image module. Skips without mistral_common; fails with another release than MISTRAL_COMMON
    (its rules can differ)."""
    mc = pytest.importorskip("mistral_common", reason=f"needs the reference extra (mistral_common {MISTRAL_COMMON})")
    if mc.__version__ != MISTRAL_COMMON:
        pytest.fail(f"mistral_common {mc.__version__} is installed; the reference extra pins {MISTRAL_COMMON}")
    from mistral_common.tokens.tokenizers import image

    return image


def synthetic_image(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([127 + 120 * np.sin(x / 23.0), 127 + 120 * np.cos(y / 17.0), (x + y) % 256], axis=-1)
    return np.clip(base + rng.normal(0, 18, base.shape), 0, 255).astype(np.uint8)


def checkpoint_path() -> Path | None:
    """The Nano checkpoint: SEVENTY_TEST_NANO_MODEL, else the Hugging Face cache, else None."""
    if os.environ.get("SEVENTY_TEST_NANO_MODEL"):
        return Path(os.environ["SEVENTY_TEST_NANO_MODEL"])
    try:
        from nemochonk_reference import snapshot

        path = snapshot()
    except LocalEntryNotFoundError:
        return None
    return path if (path / "params.json").is_file() else None


def test_the_checkpoint_comes_from_the_variable_of_the_other_nano_tests(tmp_path, monkeypatch):
    """SEVENTY_TEST_NANO_MODEL names the checkpoint of these tests, as of the other tests of Mistral 5 Nano."""
    monkeypatch.setenv("SEVENTY_TEST_NANO_MODEL", str(tmp_path))
    assert checkpoint_path() == tmp_path


@pytest.mark.parametrize("w, h", [(640, 488), (1, 1), (28, 28), (29, 57), (1540, 1540), (1541, 300), (5969, 2955),
                                  (100, 9000), (2082, 1481)])
def test_grid_matches_mistral_common(w, h):
    """The token grid of seventy and of the reference port equal mistral_common's ImageEncoder."""
    from PIL import Image

    image = mistral_common_image()
    encoder = image.ImageEncoder(image.ImageConfig(image_patch_size=14, max_image_size=1540, spatial_merge_size=2),
                                 image.SpecialImageIDs(img=10, img_break=12, img_end=13))
    want = encoder._image_to_num_tokens(Image.new("RGB", (w, h)))
    assert mm.PixtralSettings().grid(w, h) == want
    assert ref.token_grid(w, h, ref.VisionArgs()) == want


SIZES = [(2000, 1000), (1000, 1000), (1008, 1008), (1001, 999), (640, 488), (5969, 2955), (100, 9000), (9000, 100),
         (1540, 1540), (3000, 7), (28, 28), (1, 1)]


@pytest.mark.parametrize("max_pixels", [None, 1_000_000, 4_194_304, 500_000, 100_000, 784, 100])
def test_pixel_limit_and_largest_grid(max_pixels):
    """The token grid of an image, rounded up to whole 28 x 28 tokens, has at most max_pixels pixels (one token at
    least), and largest() has at least the tokens of any image's grid (the memory probe). Without the limit, the
    grid is mistral_common's and the largest is 55 x 55 tokens."""
    s = mm.PixtralSettings(max_pixels=max_pixels)
    most = s.largest()[0] * s.largest()[1]
    for w, h in SIZES:
        cols, rows = s.grid(w, h)
        assert cols * rows <= most and max(cols, rows) <= 55, (w, h)
        if max_pixels is None:
            assert (cols, rows) == ref.token_grid(w, h, ref.VisionArgs())
        else:
            assert cols * rows * 28 * 28 <= max(max_pixels, 28 * 28), (w, h, cols, rows)
            if (cols, rows) != ref.token_grid(w, h, ref.VisionArgs()):
                c2, r2 = ref.token_grid(w, h, ref.VisionArgs())
                assert c2 * r2 * 28 * 28 > max_pixels, (w, h)
    if max_pixels is None:
        assert s.largest() == (55, 55)
    else:
        assert most >= s.max_tokens() == max(1, min(55 * 55, max_pixels // 784))
    assert mm.PixtralSettings(max_pixels=1_000_000).grid(2000, 1000) == (50, 25)


@pytest.mark.parametrize("h, w", [(233, 901), (488, 640), (1600, 1700)])
def test_resize_matches_mistral_common(h, w):
    """seventy's resized image, normalized as the tower does, and the reference port's image equal mistral_common's
    transform_image bit for bit (the same OpenCV area resize and float32 steps)."""
    from PIL import Image

    image = mistral_common_image()
    img = synthetic_image(h, w)
    args = ref.VisionArgs()
    cols, rows = ref.token_grid(w, h, args)
    want = image.transform_image(Image.fromarray(img), (cols * 28, rows * 28))
    ours = mm.prepare_pixtral_image(img, mm.PixtralSettings())
    assert ours.grid == (1, rows * 2, cols * 2)
    assert ours.pixels.dtype == np.float32 and ours.pixels.shape == (rows * 28, cols * 28, 3)
    normalized = np.divide(ours.pixels, np.float32(255.0), dtype=np.float32)
    normalized -= np.asarray(ref.DATASET_MEAN, np.float32)
    normalized /= np.asarray(ref.DATASET_STD, np.float32)
    assert np.array_equal(normalized.transpose(2, 0, 1), want)
    assert np.array_equal(ref.preprocess(img, args), want)


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P", "L"])
def test_transparency_matches_mistral_common(mode):
    """An image with transparency (or another mode) decodes to the RGB pixels of mistral_common's _convert_to_rgb
    (transparency over white), in the server (multimodal.decode_image) and in the reference port (load_rgb)."""
    import io

    from PIL import Image

    image = mistral_common_image()
    rgba = np.random.default_rng(1).integers(0, 256, (48, 72, 4), dtype=np.uint8)
    made = {"RGBA": lambda: Image.fromarray(rgba, "RGBA"), "LA": lambda: Image.fromarray(rgba[..., 2:], "LA"),
            "P": lambda: Image.fromarray(rgba, "RGBA").convert("P"), "L": lambda: Image.fromarray(rgba[..., 0], "L")}
    im = made[mode]()
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    want = np.asarray(image._convert_to_rgb(Image.open(io.BytesIO(buf.getvalue()))), dtype=np.uint8)
    assert np.array_equal(mm.decode_image(buf.getvalue()), want)
    assert np.array_equal(ref.load_rgb(io.BytesIO(buf.getvalue())), want)


def test_images_turn_upright_by_their_exif_orientation():
    """The server turns an image upright by its EXIF orientation tag before the resize (multimodal.decode_image, for
    every model); Mistral's reference processor (mistral_common) does not (docs/ADVANCED.md, Images)."""
    import io

    from PIL import Image

    rgb = synthetic_image(20, 40)
    plain, tagged = io.BytesIO(), io.BytesIO()
    Image.fromarray(rgb).save(plain, "PNG")
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(rgb).save(tagged, "PNG", exif=exif.tobytes())
    assert np.array_equal(mm.decode_image(plain.getvalue()), rgb)
    assert np.array_equal(mm.decode_image(tagged.getvalue()), np.rot90(rgb, -1))


def test_spans_follow_the_chat_encoding():
    path = checkpoint_path()
    if path is None:
        pytest.skip("the Nano checkpoint is not in the cache")
    from seventy.api.mistral_chat import Encoder
    from seventy.api.tekken import Tekken

    enc = Encoder(Tekken(path / "tekken.json"))
    s = mm.PixtralSettings()
    images = [mm.prepare_pixtral_image(synthetic_image(h, w, i), s) for i, (h, w) in enumerate([(100, 200), (60, 30)])]
    sizes = [(img.pixels.shape[1], img.pixels.shape[0]) for img in images]
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Compare"},
                                         {"type": "image_url", "image_url": {"url": "x"}},
                                         {"type": "image_url", "image_url": {"url": "y"}}]}]
    ids = enc.encode(msgs, image_sizes=sizes)
    info = mm.pixtral_spans(ids, images, enc.img, enc.img_break, 2)
    assert info.spans[0][1] == 4 * (8 + 1) - 1 and info.spans[1][1] == 3 * (2 + 1) - 1
    for off, n in info.spans:
        assert ids[off] == enc.img and ids[off + n - 1] == enc.img and ids[off + n] == enc.img_end
    assert info.delta == 0 and info.positions.shape == (3, len(ids))
    with pytest.raises(mm.ImageError):
        mm.pixtral_spans(ids, images[:1], enc.img, enc.img_break, 2)


def test_config_has_the_vision_tower():
    path = checkpoint_path()
    if path is None:
        pytest.skip("the Nano checkpoint is not in the cache")
    from seventy.config import load_config

    v = load_config(path).vision
    assert (v.depth, v.hidden_size, v.num_heads, v.patch_size, v.max_image_size) == (30, 2048, 16, 14, 1540)
    assert (v.break_token_id, v.end_token_id, v.out_hidden_size) == (12, 13, 3072)


def _tower_and_reference(depth: int | None, fp32: bool = False, device: str = "cuda", rgb: np.ndarray | None = None):
    """(seventy's tower embeddings, the FP32 reference's, columns, rows) of the test image (or rgb), with the first
    depth encoder blocks (None: all); fp32: the tower's FP32 path (the family's tower with precision fp32, as
    --vision-precision fp32 loads it)."""
    import dataclasses

    from seventy.checkpoint import Checkpoint
    from seventy.config import load_config
    from seventy.families import of
    from seventy.parallel import SINGLE

    path = checkpoint_path()
    if path is None or (device == "cuda" and not torch.cuda.is_available()):
        pytest.skip("needs the Nano checkpoint" + (" and a GPU" if device == "cuda" else ""))
    torch.set_num_threads(16)
    weights = ref.VisionWeights.load(path)
    if depth is not None:
        weights.args = dataclasses.replace(weights.args, num_hidden_layers=depth)
    if rgb is None:
        rgb = ref.load_rgb(IMAGE) if IMAGE else synthetic_image(488, 640)
    cols, rows = ref.token_grid(rgb.shape[1], rgb.shape[0], weights.args)
    want = ref.with_breaks(ref.encode(weights, ref.preprocess(rgb, weights.args)), rows, cols, weights.break_row)
    del weights
    cfg = load_config(path)
    if depth is not None:
        cfg = dataclasses.replace(cfg, vision=dataclasses.replace(cfg.vision, depth=depth))
    with Checkpoint(path) as ckpt:
        tower = of(cfg).vision_tower(cfg, ckpt, device, SINGLE, "fp32" if fp32 else "fp16")
    assert tower.fp32 == fp32
    img = mm.prepare_pixtral_image(rgb, mm.PixtralSettings())
    got = tower.encode(torch.from_numpy(img.pixels)).float().cpu()
    assert got.shape == want.shape == (rows * (cols + 1) - 1, 3072)
    return got, want, cols, rows


def _compare(got: torch.Tensor, want: torch.Tensor) -> tuple[float, torch.Tensor]:
    err = ((got - want).norm() / want.norm()).item()
    return err, torch.nn.functional.cosine_similarity(got, want, dim=-1)


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.slow
def test_first_blocks_match_reference():
    """The first 4 encoder blocks, the merger and the adapter: within 0.5 % of the FP32 reference, cosine above
    0.9999 in every row; the [IMG_BREAK] rows equal the token embedding."""
    got, want, cols, rows = _tower_and_reference(4)
    err, cos = _compare(got, want)
    assert err < 5e-3 and cos.min().item() > 0.9999, (err, cos.min().item())
    breaks = got[cols :: cols + 1]
    assert breaks.shape[0] == rows - 1 and torch.allclose(breaks, want[cols :: cols + 1], rtol=1e-3, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.slow
def test_tower_matches_reference():
    """All 30 blocks with FP16 GEMM inputs (the default): the last two blocks (attention logits of 119 to 526)
    multiply the rounding of their input by 3 to 11, so a few rows drift. Within 5 % of the FP32 reference, 99 % of
    the rows above cosine 0.98. The reference server's BF16 path is further away (on the newspaper photo of
    llama.cpp's tools/mtmd/test-1.jpeg: 17.6 % and a 1st percentile cosine of 0.74; this tower: 3.1 % and 0.989).
    The FP32 path (--vision-precision fp32) has no such drift: test_fp32_tower_matches_reference."""
    got, want, _, _ = _tower_and_reference(None)
    err, cos = _compare(got, want)
    assert err < 5e-2 and cos.quantile(0.01).item() > 0.98, (err, cos.quantile(0.01).item())


@pytest.mark.model
def test_fp32_tower_matches_reference_on_the_cpu():
    """The tower's FP32 path (--vision-precision fp32) with all 30 blocks on the CPU, a 112 x 84 image: within 0.1 % of
    the FP32 reference, cosine above 0.99999 in every row (the output is FP16)."""
    got, want, _, _ = _tower_and_reference(None, fp32=True, device="cpu", rgb=synthetic_image(84, 112, 3))
    err, cos = _compare(got, want)
    assert err < 1e-3 and cos.min().item() > 0.99999, (err, cos.min().item())


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.slow
def test_fp32_tower_matches_reference():
    """The tower's FP32 path with all 30 blocks on the GPU: within 0.1 % of the FP32 reference, cosine above 0.99999
    in every row."""
    got, want, _, _ = _tower_and_reference(None, fp32=True)
    err, cos = _compare(got, want)
    assert err < 1e-3 and cos.min().item() > 0.99999, (err, cos.min().item())


@pytest.mark.gpu
@pytest.mark.model
def test_gguf_projector_follows_the_checkpoint(tmp_path):
    """ggml-org's Q8_0 projector file (mmproj-*.gguf) in a Nano GGUF folder (with a model file: seventy.gguf.model_files;
    a folder of the projector and the MTP file only is no model folder): the vision_encoder settings of its metadata
    equal params.json's, every tower tensor is there under the checkpoint's name, each within Q8_0 rounding of the
    checkpoint's (half a step of 1/127 of its block's largest value, plus the FP16 rounding of the step: at most
    4.4e-3 of the tensor's largest value; 6e-3 is checked), and the [IMG_BREAK] row is the checkpoint's embedding
    row."""
    from test_nemochonk_gguf import gguf_dir

    from seventy.checkpoint import Checkpoint
    from seventy.gguf import model_files
    from seventy.gguf_nemochonk import IMG_BREAK_ROW, NemoChonkGGUF, vision_params

    path = checkpoint_path()
    source = gguf_dir()
    files = sorted(source.glob("*.gguf")) if source.is_dir() else []
    main = model_files(source)[0] if files else []
    if path is None or not main or not any(f.name.startswith("mmproj") for f in files):
        pytest.skip("needs the Nano checkpoint and ggml-org's GGUF folder with its model file and its projector file")
    for f in files:
        (tmp_path / f.name).symlink_to(f)
    params = json.loads((path / "params.json").read_text())
    ours = vision_params(tmp_path, tmp_path / main[0].name)
    for key, value in params["vision_encoder"].items():
        assert ours.get(key, value) == value, key
    with NemoChonkGGUF(tmp_path) as g, Checkpoint(path) as ckpt:
        want = sorted(n for n in ckpt.names() if n.startswith(ref.PREFIXES))
        assert sorted(n for p in ref.PREFIXES for n in g.names(p) if n != IMG_BREAK_ROW) == want
        for name in want:
            a, b = g.tensor(name).float(), ckpt.tensor(name).float()
            assert a.shape == b.shape, name
            assert float((a - b).abs().max() / b.abs().max()) <= 6e-3, name
        assert torch.equal(g.tensor(IMG_BREAK_ROW).float(), ckpt.rows("tok_embeddings.weight", 12, 13)[0].float())


def _png_url(h: int, w: int) -> str:
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(synthetic_image(h, w)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_server_sends_the_image_grid(tmp_path, monkeypatch):
    """The HTTP API with the Mistral chat handling and a stand-in engine: an image request reaches the engine with the
    image's token grid and its span; a video and a server without the tower are refused."""
    import types

    from fastapi.testclient import TestClient
    from huggingface_hub import try_to_load_from_cache

    from seventy.api import mistral_chat, server
    from seventy.config import VisionConfig
    from seventy.engine.engine import EngineConfig, RequestOutput

    tekken = os.environ.get("SEVENTY_TEST_TEKKEN") or try_to_load_from_cache(
        "mistralai/NemoChonk-Nano-95B-A7B-Preview", "tekken.json")
    if not isinstance(tekken, str):
        pytest.skip("tekken.json of Nano not found (set SEVENTY_TEST_TEKKEN)")
    (tmp_path / "tekken.json").symlink_to(Path(tekken))
    vision = VisionConfig(depth=30, hidden_size=2048, intermediate_size=6144, num_heads=16, in_channels=3,
                          patch_size=14, temporal_patch_size=1, spatial_merge_size=2, out_hidden_size=3072,
                          num_position_embeddings=0, hidden_act="silu", norm_eps=1e-5, max_image_size=1540,
                          break_token_id=12, end_token_id=13)
    cfg = types.SimpleNamespace(image_token_id=10, video_token_id=None, vision_start_token_id=None,
                                vision_end_token_id=None, vision=vision,
                                text=types.SimpleNamespace(vocab_size=131072, eos_token_ids=(2,)))
    family = types.SimpleNamespace(chat=mistral_chat.chat_setup, sampling_defaults={})
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda path: {})
    seen = []

    class StandIn:
        def __init__(self, config):
            self.info, self.stats, self.dead = {"vision": True}, {}, None

        async def start(self):
            pass

        async def shutdown(self):
            pass

        async def abort(self, rid):
            pass

        async def generate(self, prompt, params, rid, images=None, arrival=None):
            seen.append((prompt, images))
            yield RequestOutput(rid, [2], True, "stop", prompt_tokens=len(prompt), output_tokens=1)

    monkeypatch.setattr(server, "EngineClient", StandIn)
    config = server.ServerConfig(engine=EngineConfig(model=str(tmp_path), max_model_len=32768),
                                 served_model_name="nano")
    content = [{"type": "text", "text": "What is this?"},
               {"type": "image_url", "image_url": {"url": _png_url(60, 100)}}]
    with TestClient(server.create_app(config)) as client:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}]})
        assert r.status_code == 200, r.text
        prompt, images = seen[-1]
        off, n = images.spans[0]
        assert n == 3 * (4 + 1) - 1 and prompt[off : off + 5] == [10, 10, 10, 10, 12] and prompt[off + n] == 13
        assert images.images[0].pixels.shape == (84, 112, 3) and images.images[0].grid == (1, 6, 8)
        video = [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": video}]})
        assert r.status_code == 400 and "videos" in r.json()["error"]["message"]
    text_only = types.SimpleNamespace(**{**vars(cfg), "vision": None})
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: text_only)
    with TestClient(server.create_app(config)) as client:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}]})
        assert r.status_code == 400 and "images" in r.json()["error"]["message"]
