"""Inkling 2 images: the token grid and the limits (seventy.multimodal.InklingSettings), the transparency checkerboard
and the prompt's image tokens against transformers, the HTTP API with a stand-in engine, and seventy's Inkling tower
on the GPU against the FP32 CPU reference (tests/inkling_vision_reference.py)."""

import base64
import io
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

import inkling_vision_reference as ref
from seventy import multimodal as mm

IMAGE = os.environ.get("SEVENTY_TEST_IMAGE")
"""An image file for the GPU tests (a synthetic image without it)."""


def synthetic_image(h: int, w: int, seed: int = 0, alpha: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([127 + 120 * np.sin(x / 23.0), 127 + 120 * np.cos(y / 17.0), (x + y) % 256], axis=-1)
    if alpha:
        base = np.concatenate([base, ((x * 7 + y * 3) % 256)[..., None]], axis=-1)
    return np.clip(base + rng.normal(0, 18, base.shape), 0, 255).astype(np.uint8)


def png_bytes(pixels: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return buf.getvalue()


def data_url(pixels: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(pixels)).decode()


def checkpoint_path(files: bool = True) -> Path | None:
    """The Inkling 2 Mini folder: SEVENTY_TEST_INKLING_MODEL, else the Hugging Face cache, else None. files: the
    weights too (not only the json and template files)."""
    if os.environ.get("SEVENTY_TEST_INKLING_MODEL"):
        return Path(os.environ["SEVENTY_TEST_INKLING_MODEL"])
    try:
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True,
                                      allow_patterns=None if files else ["*.json", "*.jinja"]))
    except LocalEntryNotFoundError:
        return None
    return path if (path / "config.json").is_file() else None


@pytest.mark.parametrize("w, h, cols, rows", [(640, 488, 16, 13), (1, 1, 1, 1), (40, 40, 1, 1), (41, 40, 2, 1),
                                              (2082, 1481, 53, 38), (4096, 4096, 103, 103), (4096, 10, 103, 1)])
def test_grid_without_resize(w, h, cols, rows):
    """Images within the limits keep their size: one token per 40 x 40 pixel tile, rounded up (the reference
    processor's rule)."""
    s = mm.InklingSettings()
    assert s.size(w, h) == (w, h) and s.grid(w, h) == (cols, rows) == ref.token_grid(w, h, ref.VisionArgs())


@pytest.mark.parametrize("w, h, limit", [(8192, 6000, None), (5000, 100, None), (3000, 3000, 1 << 20),
                                         (41, 39, 1600), (9000, 41, 40000), (1000, 1000, 1)])
def test_large_images_scale_down(w, h, limit):
    """Above the longest side (4096) or the pixel limit, the image is scaled down with its aspect ratio kept, to at
    most max_tokens() tokens."""
    s = mm.InklingSettings(max_pixels=limit)
    nw, nh = s.size(w, h)
    assert max(nw, nh) <= 4096 and s.tokens(nw, nh) <= s.max_tokens()
    assert abs(nw / w - nh / h) <= 1 / w + 1 / h
    assert s.tokens(nw, nh) >= 0.8 * s.max_tokens() or max(nw, nh) >= 4000 or s.max_tokens() < 4
    cols, rows = s.grid(w, h)
    lw, lh = s.largest()
    assert cols * rows <= s.max_tokens() <= (lw // 40) * (lh // 40)


def test_checkerboard_matches_reference(tmp_path):
    """Transparent pixels go over the reference processor's grey checkerboard, opaque images stay as they are."""
    rgba = synthetic_image(37, 53, alpha=True)
    (tmp_path / "a.png").write_bytes(png_bytes(rgba))
    got = mm.decode_image(png_bytes(rgba), "checkerboard")
    assert np.array_equal(got, ref.load_rgb(tmp_path / "a.png"))
    assert not np.array_equal(got, mm.decode_image(png_bytes(rgba)))
    rgb = synthetic_image(30, 20)
    assert np.array_equal(mm.decode_image(png_bytes(rgb), "checkerboard"), rgb)


def test_expand_plain():
    """Each image token becomes the image's tokens; positions are the token index."""
    images = [mm.ImageInput(np.zeros((40, 120, 3), np.uint8), (1, 2, 6), "a"),
              mm.ImageInput(np.zeros((80, 40, 3), np.uint8), (1, 4, 2), "b")]
    ids, info = mm.expand_plain([1, 9, 2, 9, 3], images, 9, 2)
    assert ids == [1, 9, 9, 9, 2, 9, 9, 3] and info.spans == [(1, 3), (5, 2)] and info.delta == 0
    assert np.array_equal(info.positions, np.broadcast_to(np.arange(8), (3, 8)))
    with pytest.raises(mm.ImageError):
        mm.expand_plain([9, 9], images[:1], 9, 2)


def test_config_has_the_vision_tower():
    path = checkpoint_path(files=False)
    if path is None:
        pytest.skip("thinkingmachines/Inkling-2-Mini is not in the Hugging Face cache")
    from seventy.config import load_config

    cfg = load_config(path)
    v = cfg.vision
    assert (v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.patch_size, v.spatial_merge_size) == \
        (23, 1024, 4096, 16, 20, 2)
    assert (v.out_hidden_size, v.num_position_embeddings, v.norm_eps, v.max_image_size) == (2304, 1024, 1e-5, 4096)
    assert cfg.image_token_id == 200054


def test_prompt_tokens_match_transformers():
    """The prompt of a request with two images (one transparent) equals the token ids of transformers' processor
    (Inkling2Processor.apply_chat_template), and the spans cover its image tokens."""
    transformers = pytest.importorskip("transformers")
    path = checkpoint_path(files=False)
    if path is None or not (path / "processor_config.json").is_file():
        pytest.skip("thinkingmachines/Inkling-2-Mini is not in the Hugging Face cache")
    from PIL import Image

    from seventy.api.inkling2_chat import prompt_encoder
    from seventy.config import load_config

    cfg = load_config(path)
    first, second = synthetic_image(90, 130), synthetic_image(45, 41, seed=1, alpha=True)
    hf_messages = [{"role": "user", "content": [{"type": "text", "text": "Compare"},
                                                {"type": "image", "image": Image.fromarray(first)},
                                                {"type": "image", "image": Image.fromarray(second)}]}]
    processor = transformers.AutoProcessor.from_pretrained(path)
    want = processor.apply_chat_template(hf_messages, tokenize=True, return_dict=True, return_tensors="pt")
    messages = [{"role": "user", "content": [{"type": "text", "text": "Compare"},
                                             {"type": "image_url", "image_url": {"url": data_url(first)}},
                                             {"type": "image_url", "image_url": {"url": data_url(second)}}]}]
    _, _, images = prompt_encoder(path, cfg.vision, cfg.image_token_id)
    ids, thinking, info = images(messages, None, {}, [data_url(first), data_url(second)], None)
    assert ids == want["input_ids"][0].tolist() and thinking
    assert info.spans[0][1] == 4 * 3 and info.spans[1][1] == 2 * 2
    assert [img.grid for img in info.images] == [(1, 6, 8), (1, 4, 4)]
    for off, n in info.spans:
        assert ids[off : off + n] == [200054] * n and ids[off - 1] != 200054 and ids[off + n] != 200054
    assert np.array_equal(info.images[1].pixels, mm.checkerboard(second))


def test_server_sends_the_image_tokens(tmp_path, monkeypatch):
    """The HTTP API with the Inkling chat handling and a stand-in engine: an image request reaches the engine with
    one token per tile and its span; a video is refused."""
    import types

    from fastapi.testclient import TestClient

    from seventy.api import server
    from seventy.engine.engine import EngineConfig, RequestOutput
    from seventy.families.inkling2 import Inkling2Family

    path = checkpoint_path(files=False)
    if path is None:
        pytest.skip("thinkingmachines/Inkling-2-Mini is not in the Hugging Face cache")
    from seventy.config import load_config

    cfg = load_config(path)
    family = types.SimpleNamespace(chat=Inkling2Family().chat, sampling_defaults={})
    monkeypatch.setattr(server, "load_config", lambda p, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda p: {})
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
            yield RequestOutput(rid, [200006], True, "stop", prompt_tokens=len(prompt), output_tokens=1)

    monkeypatch.setattr(server, "EngineClient", StandIn)
    config = server.ServerConfig(engine=EngineConfig(model=str(path), max_model_len=32768), served_model_name="ink")
    content = [{"type": "text", "text": "What is this?"},
               {"type": "image_url", "image_url": {"url": data_url(synthetic_image(60, 100))}}]
    with TestClient(server.create_app(config)) as client:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}]})
        assert r.status_code == 200, r.text
        prompt, images = seen[-1]
        off, n = images.spans[0]
        assert n == 2 * 3 and prompt[off : off + n] == [200054] * n
        assert images.images[0].pixels.shape == (60, 100, 3) and images.images[0].grid == (1, 4, 6)
        video = [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": video}]})
        assert r.status_code == 400 and "videos" in r.json()["error"]["message"]


def _tower_and_reference(depth: int | None, rgb: np.ndarray | None = None):
    """(seventy's tower embeddings, the FP32 reference's) of the test image, with the first depth encoder blocks
    (None: all), and the tower."""
    import dataclasses

    from seventy.checkpoint import Checkpoint
    from seventy.config import load_config
    from seventy.families import of
    from seventy.parallel import SINGLE

    path = checkpoint_path()
    if path is None or not torch.cuda.is_available():
        pytest.skip("needs the Inkling 2 Mini checkpoint and a GPU")
    torch.set_num_threads(16)
    weights = ref.VisionWeights.load(path)
    if depth is not None:
        weights.args = dataclasses.replace(weights.args, num_hidden_layers=depth)
    if rgb is None:
        rgb = ref.load_rgb(IMAGE) if IMAGE else synthetic_image(488, 650)
    cols, rows = ref.token_grid(rgb.shape[1], rgb.shape[0], weights.args)
    with torch.no_grad():
        want = ref.encode(weights, ref.preprocess(rgb, weights.args), rows, cols)
    del weights
    cfg = load_config(path)
    if depth is not None:
        cfg = dataclasses.replace(cfg, vision=dataclasses.replace(cfg.vision, depth=depth))
    with Checkpoint(path) as ckpt:
        tower = of(cfg).vision_tower(cfg, ckpt, "cuda", SINGLE)
    img = mm.prepare_inkling_image(rgb, mm.InklingSettings())
    got = tower.encode(torch.from_numpy(img.pixels)).float().cpu()
    assert got.shape == want.shape == (rows * cols, 2304) and img.tokens(2) == rows * cols
    return got, want, tower


def _compare(got: torch.Tensor, want: torch.Tensor) -> tuple[float, torch.Tensor]:
    err = ((got - want).norm() / want.norm()).item()
    return err, torch.nn.functional.cosine_similarity(got, want, dim=-1)


@pytest.mark.gpu
@pytest.mark.model
def test_first_blocks_match_reference():
    """The first 4 encoder blocks and the projector on an image with partial tiles (padding at the right and the
    bottom): within 0.5 % of the FP32 reference, cosine above 0.9999 in every row."""
    got, want, _ = _tower_and_reference(4)
    err, cos = _compare(got, want)
    assert err < 5e-3 and cos.min().item() > 0.9999, (err, cos.min().item())


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.slow
def test_tower_matches_reference():
    """All 23 blocks: within 1 % of the FP32 reference, cosine above 0.999 in every row."""
    got, want, _ = _tower_and_reference(None)
    err, cos = _compare(got, want)
    assert err < 1e-2 and cos.min().item() > 0.999, (err, cos.min().item())


def test_gguf_projector_names():
    """The projector file's tensor names map to the checkpoint's; an unknown tensor is an error."""
    from seventy.gguf_inkling2 import vision_names

    names = vision_names(["v.blk.3.ls1.weight", "v.blk.3.attn_q.bias", "v.blk.0.ffn_down.weight", "mm.2.weight",
                          "v.patch_embd.weight", "v.class_embd"])
    assert names == {"model.visual.backbone.layers.3.ls_1.gamma": "v.blk.3.ls1.weight",
                     "model.visual.backbone.layers.3.self_attn.q_proj.bias": "v.blk.3.attn_q.bias",
                     "model.visual.backbone.layers.0.mlp.c_proj.weight": "v.blk.0.ffn_down.weight",
                     "model.visual.proj_out.weight": "mm.2.weight",
                     "model.visual.backbone.embeddings.patch_embedding.weight": "v.patch_embd.weight",
                     "model.visual.backbone.embeddings.class_embedding": "v.class_embd"}
    with pytest.raises(ValueError):
        vision_names(["v.blk.0.attn_qkv.weight"])


@pytest.mark.model
def test_gguf_projector_equals_the_checkpoint(tmp_path):
    """A GGUF folder with a BF16 inkling2v projector file (mmproj-*.gguf, SEVENTY_TEST_INKLING_GGUF): the config has
    the checkpoint's vision tower, every tower tensor is there under the checkpoint's name with the checkpoint's
    values (the patch embedding's convolution layout undone); without the projector file the model takes text only."""
    from seventy.checkpoint import Checkpoint
    from seventy.config import load_config

    gguf = os.environ.get("SEVENTY_TEST_INKLING_GGUF")
    path = checkpoint_path()
    if not gguf or path is None or not list(Path(gguf).glob("mmproj*.gguf")):
        pytest.skip("SEVENTY_TEST_INKLING_GGUF (a folder with an mmproj file) and the checkpoint are needed")
    assert load_config(Path(gguf)).vision == load_config(path).vision
    with Checkpoint(Path(gguf)) as g, Checkpoint(path) as ckpt:
        want = sorted(ckpt.names("model.visual."))
        assert sorted(g.names("model.visual.")) == want and len(want) == 422
        for name in want:
            a, b = g.tensor(name).float(), ckpt.tensor(name).float()
            assert a.shape == b.shape and torch.equal(a, b), name
    for f in Path(gguf).iterdir():
        if not f.name.startswith("mmproj"):
            (tmp_path / f.name).symlink_to(f.resolve())
    assert load_config(tmp_path).vision is None


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("size", [2, 3, 4])
def test_tensor_parallel_tower_equals_one_rank(size):
    """The tower split over size ranks (heads, MLP and projector columns; 6, 5 and 5 of the 16 heads on 3 ranks; the
    ranks run in threads on one GPU and the all-reduce is a sum of their partial tensors) gives the embeddings of the
    whole tower. The threads run inside the tower's own SDPA backend setting: the setting is global, and threads that
    set and restore it in turn could leave the other backends off for the tests after this one."""
    import threading

    from seventy.checkpoint import Checkpoint
    from seventy.config import load_config
    from seventy.families import of
    from seventy.parallel import SINGLE, Parallel

    path = checkpoint_path()
    if path is None or not torch.cuda.is_available():
        pytest.skip("needs the Inkling 2 Mini checkpoint and a GPU")
    cfg = load_config(path)
    image = torch.from_numpy(synthetic_image(130, 250))
    with Checkpoint(path) as ckpt:
        whole = of(cfg).vision_tower(cfg, ckpt, "cuda", SINGLE)
        want = whole.encode(image).float()
        del whole
        ranks = [of(cfg).vision_tower(cfg, ckpt, "cuda", Parallel(r, size)) for r in range(size)]
    slots = [None] * size
    barrier = threading.Barrier(size, timeout=300)

    def reducer(rank):
        def reduce(x):
            torch.cuda.synchronize()
            slots[rank] = x.clone()
            barrier.wait()
            total = sum(slots)
            torch.cuda.synchronize()
            barrier.wait()
            x.copy_(total)
            return x
        return reduce

    outputs = [None] * size

    def run(rank):
        ranks[rank]._reduce = reducer(rank)
        outputs[rank] = ranks[rank].encode(image).float()

    from torch.nn.attention import SDPBackend, sdpa_kernel

    threads = [threading.Thread(target=run, args=(r,)) for r in range(size)]
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    for got in outputs:
        err = ((got - want).norm() / want.norm()).item()
        assert got.shape == want.shape and err < 2e-3, err


@pytest.mark.gpu
@pytest.mark.model
def test_the_largest_image_stays_within_the_reserve_of_the_probe_images():
    """The engine reserves the tower's peak memory for the largest image from the family's two probe images
    (Engine._vision_peak: the line through their peaks, at the largest image's pixels). The fused blocks keep one
    block's q, k and v at a time, so the peak of the largest image (4096 x 4096 pixels) stays within 5 % of that line;
    with the next block's q, k and v made before the last ones were free, it was 0.76 GiB against a line at 0.60."""
    from seventy.checkpoint import Checkpoint
    from seventy.config import load_config
    from seventy.families import of
    from seventy.parallel import SINGLE

    path = checkpoint_path()
    if path is None or not torch.cuda.is_available():
        pytest.skip("needs the Inkling 2 Mini checkpoint and a GPU")
    cfg = load_config(path)
    with Checkpoint(path) as ckpt:
        tower = of(cfg).vision_tower(cfg, ckpt, "cuda", SINGLE)
    probes, largest = of(cfg).vision_probes(cfg, path, None)
    side = mm.InklingSettings().max_image_size

    def peak(pixels: np.ndarray) -> int:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = tower.encode(torch.from_numpy(pixels))
        torch.cuda.synchronize()
        del out
        return torch.cuda.max_memory_allocated() - before

    assert len(probes) == 2 and side == 4096
    (x1, y1), (x2, y2) = ((p.shape[0] * p.shape[1], peak(p)) for p in probes)
    line = y1 + (y2 - y1) / (x2 - x1) * (largest - x1)
    got = peak(np.zeros((side, side, 3), dtype=np.uint8))
    assert got < 1.05 * line, (got / 2**30, line / 2**30)


def test_the_ported_image_rules_credit_transformers():
    """seventy/multimodal.py credits transformers (Apache-2.0) and its files for the image rules of Inkling 2, and the
    row of transformers in the credits of README.md names the module (the README is in a source tree only)."""
    assert "transformers (Apache-2.0)" in mm.__doc__
    assert "models/inkling2/image_processing_inkling2.py" in mm.__doc__
    readme = Path(__file__).resolve().parents[1] / "README.md"
    if not readme.is_file():
        pytest.skip("no README.md beside the tests")
    row = next(line for line in readme.read_text().splitlines() if line.startswith("| [transformers]"))
    assert "`seventy/multimodal.py`" in row
