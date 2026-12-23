"""Images and videos in prompts: loading, resizing, prompt expansion and multimodal rotary positions, by the
rules of the Qwen3.8 models; and the image rules of Pixtral towers (Mistral 5 Nano: PixtralSettings).

Resize (the checkpoint's preprocessor_config.json): both sides become multiples of patch_size x merge_size (32),
the area stays within [shortest_edge, longest_edge] pixels and the aspect ratio stays as close as possible. The
uint8 image is resized with antialiased bicubic interpolation on the CPU, the same operation the reference
processor's torchvision backend runs.

Videos (video_preprocessor_config.json): frames are decoded with OpenCV and sampled uniformly at fps (default 2)
frames per second, at least min_frames and at most max_frames; all frames share one resize, whose area limit
covers all frames together; an odd last frame is repeated. Each pair of frames is one group: the vision tower
encodes it like an image whose two temporal patch frames differ, and the prompt gets "<t seconds>" (the middle of
the pair, one decimal) before the group's vision start token.

Prompt: the chat template writes one image pad token per image, and vision start, video pad, vision end per
video. Each image pad becomes tokens(grid) pad tokens, one per 2 x 2 block of patches; a video's three tokens
become, per group, the timestamp tokens, vision start, the group's pad tokens and vision end. The vision tower's
embeddings replace the pad tokens.

Pixtral (mistral_common's rules): the image is scaled into max_image_size (1540) pixels a side and gets one token per
28 x 28 pixels, rounded up; the float32 image is resized to the token grid with OpenCV's area interpolation (no
rounding to uint8). The chat encoding writes the grid: rows of [IMG] tokens, each row ended by [IMG_BREAK], the
last by [IMG_END]. One span per image covers the grid from the first [IMG] to the last (the [IMG_BREAK] rows too);
the tower gives the [IMG_BREAK] embedding for those rows. Positions stay plain (Nano has no rotary positions).

Inkling 2 (the reference processor's rules: InklingSettings): no resize. One token per 40 x 40 pixel tile, rounded up;
the tower pads the image itself. Transparency goes over a grey checkerboard. Images above the server's limits
(longest side, tokens) are scaled down with the antialiased bicubic resize. The chat template writes one image token
per image; it becomes one token per tile (expand_plain). Positions stay plain (Inkling has no rotary positions).
The tiles, the checkerboard and the image tokens are ported from Hugging Face transformers (Apache-2.0):
models/inkling2/image_processing_inkling2.py (Inkling2ImageProcessor) and models/inkling2/processing_inkling2.py
(Inkling2Processor).

Positions (three axes, temporal / height / width): text tokens count up on all axes. The tokens of an image get
(P, P + row, P + col) over its merged grid, where P is the next text position; the text after the image continues
at P + max(rows, cols). Every token after the last image therefore has position index + delta, the same on all
axes.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_VIDEO_BYTES = 512 * 1024 * 1024


class ImageError(ValueError):
    pass


@dataclass(frozen=True)
class ImageSettings:
    patch_size: int = 16
    merge_size: int = 2
    temporal_patch_size: int = 2
    min_pixels: int = 65536
    max_pixels: int = 16777216

    @staticmethod
    def from_model(path: str | Path) -> "ImageSettings":
        f = Path(path) / "preprocessor_config.json"
        if not f.is_file():
            return ImageSettings()
        raw = json.loads(f.read_text())
        size = raw.get("size") or {}
        return ImageSettings(
            patch_size=int(raw.get("patch_size", 16)),
            merge_size=int(raw.get("merge_size", 2)),
            temporal_patch_size=int(raw.get("temporal_patch_size", 2)),
            min_pixels=int(size.get("shortest_edge", raw.get("min_pixels", 65536))),
            max_pixels=int(size.get("longest_edge", raw.get("max_pixels", 16777216))),
        )

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size


@dataclass(frozen=True)
class VideoSettings:
    patch_size: int = 16
    merge_size: int = 2
    temporal_patch_size: int = 2
    min_pixels: int = 4096
    max_pixels: int = 25165824
    fps: float = 2.0
    min_frames: int = 4
    max_frames: int = 768

    @staticmethod
    def from_model(path: str | Path) -> "VideoSettings":
        f = Path(path) / "video_preprocessor_config.json"
        if not f.is_file():
            return VideoSettings()
        raw = json.loads(f.read_text())
        size = raw.get("size") or {}
        return VideoSettings(
            patch_size=int(raw.get("patch_size", 16)),
            merge_size=int(raw.get("merge_size", 2)),
            temporal_patch_size=int(raw.get("temporal_patch_size", 2)),
            min_pixels=int(size.get("shortest_edge", 4096)),
            max_pixels=int(size.get("longest_edge", 25165824)),
            fps=float(raw.get("fps", 2.0)),
            min_frames=int(raw.get("min_frames", 4)),
            max_frames=int(raw.get("max_frames", 768)),
        )

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size


@dataclass
class ImageInput:
    """A resized image or video frame pair: uint8 pixels [H, W, 3] (image) or [2, H, W, 3] (the two frames of a
    video group), its grid (1, h, w) in patches and a digest of the pixels."""

    pixels: np.ndarray
    grid: tuple[int, int, int]
    digest: str

    def tokens(self, merge: int) -> int:
        t, h, w = self.grid
        return t * h * w // (merge * merge)


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    if min(height, width) <= 0:
        raise ImageError("the image is empty")
    if max(height, width) / min(height, width) > 200:
        raise ImageError("the image aspect ratio must be smaller than 200")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def video_smart_resize(frames: int, height: int, width: int, temporal: int, factor: int, min_pixels: int,
                       max_pixels: int) -> tuple[int, int]:
    if frames < temporal:
        raise ImageError(f"the video has {frames} frames; at least {temporal} are needed")
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise ImageError("the video aspect ratio must be smaller than 200")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    t = round(frames / temporal) * temporal
    if t * h * w > max_pixels:
        beta = math.sqrt(frames * height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif t * h * w < min_pixels:
        beta = math.sqrt(min_pixels / (frames * height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def fetch(url: str, limit: int = MAX_IMAGE_BYTES) -> bytes:
    """The bytes of a data: (base64) or http(s): URL, at most limit bytes."""
    if url.startswith("data:"):
        head, _, data = url.partition(",")
        if ";base64" not in head:
            raise ImageError("data URLs must be base64")
        try:
            raw = base64.b64decode(data, validate=False)
        except (binascii.Error, ValueError) as e:
            raise ImageError(f"bad base64 image data: {e}") from e
    elif url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": "seventy"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read(limit + 1)
        except OSError as e:
            raise ImageError(f"cannot fetch the image: {e}") from e
    else:
        raise ImageError("image and video URLs must be data: or http(s): URLs")
    if len(raw) > limit:
        raise ImageError(f"the file is larger than {limit // 2**20} MiB")
    return raw


CHECKERBOARD = (204, 153, 8)
"""The background of transparent images for Inkling 2: grey squares of 8 x 8 pixels, 204 and 153 (the reference
processor's)."""


def checkerboard(rgba: np.ndarray) -> np.ndarray:
    """uint8 RGBA [H, W, 4] to RGB [H, W, 3] over CHECKERBOARD, with the reference processor's integer rounding."""
    light, dark, square = CHECKERBOARD
    h, w = rgba.shape[:2]
    cells = np.arange(h)[:, None] // square + np.arange(w)[None, :] // square
    background = np.where(cells % 2 == 0, light, dark).astype(np.int32)[..., None]
    x = rgba.astype(np.int32)
    alpha = x[..., 3:4]
    return ((x[..., :3] * alpha + background * (255 - alpha) + 127) // 255).astype(np.uint8)


def decode_image(raw: bytes, background: str = "white") -> np.ndarray:
    """Encoded image bytes to uint8 RGB [H, W, 3]: EXIF orientation applied, transparency over white, or over
    CHECKERBOARD with background "checkerboard" (Inkling 2)."""
    from PIL import Image, ImageOps

    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception as e:
        raise ImageError(f"cannot decode the image: {e}") from e
    im = ImageOps.exif_transpose(im)
    if background == "checkerboard":
        if im.has_transparency_data:
            return checkerboard(np.array(im.convert("RGBA"), dtype=np.uint8))
        return np.array(im.convert("RGB"), dtype=np.uint8)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        base = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(base, im)
    return np.array(im.convert("RGB"), dtype=np.uint8)


def _resize_to(pixels: np.ndarray, h: int, w: int) -> np.ndarray:
    """uint8 [..., H, W, 3] to [..., h, w, 3], antialiased bicubic (the reference processor's operation)."""
    if pixels.shape[-3:-1] == (h, w):
        return np.ascontiguousarray(pixels)
    lead = pixels.shape[:-3]
    t = torch.from_numpy(np.ascontiguousarray(pixels)).reshape(-1, *pixels.shape[-3:]).permute(0, 3, 1, 2)
    out = torch.nn.functional.interpolate(t, size=(h, w), mode="bicubic", antialias=True, align_corners=False)
    return out.permute(0, 2, 3, 1).contiguous().numpy().reshape(*lead, h, w, 3)


def resize(pixels: np.ndarray, settings: ImageSettings) -> np.ndarray:
    height, width = pixels.shape[:2]
    h, w = smart_resize(height, width, settings.factor, settings.min_pixels, settings.max_pixels)
    return _resize_to(pixels, h, w)


def prepare_image(pixels: np.ndarray, settings: ImageSettings) -> ImageInput:
    out = resize(pixels, settings)
    p = settings.patch_size
    digest = hashlib.sha256(np.asarray(out.shape, dtype=np.int64).tobytes() + out.tobytes()).hexdigest()
    return ImageInput(out, (1, out.shape[0] // p, out.shape[1] // p), digest)


def load_image(url: str, settings: ImageSettings) -> ImageInput:
    return prepare_image(decode_image(fetch(url)), settings)


@dataclass(frozen=True)
class PixtralSettings:
    """The image rules of a Pixtral tower (Mistral 5 Nano): patch_size x merge_size pixels per image token and the
    longest side (max_image_size). max_pixels: an optional limit of the image area (the server's --max-image-pixels):
    the token grid, rounded up to whole tokens, has at most max_pixels pixels (at least one token)."""

    patch_size: int = 14
    merge_size: int = 2
    max_image_size: int = 1540
    max_pixels: int | None = None

    @property
    def unit(self) -> int:
        """Pixels per image token along each side."""
        return self.patch_size * self.merge_size

    def max_tokens(self) -> int:
        """The most tokens of one image (families.nemochonk.pixtral_max_tokens)."""
        from .families.nemochonk import pixtral_max_tokens

        return pixtral_max_tokens(self.unit, self.max_image_size, self.max_pixels)

    def _scaled(self, width: int, height: int, ratio: float) -> tuple[int, int]:
        if ratio > 1:
            width, height = max(round(width / ratio), 1), max(round(height / ratio), 1)
        return (width - 1) // self.unit + 1, (height - 1) // self.unit + 1

    def grid(self, width: int, height: int) -> tuple[int, int]:
        """(columns, rows) of image tokens of an image of width x height pixels: the image scaled into max_image_size,
        one token per unit x unit pixels, rounded up (mistral_common's rule). With max_pixels, a grid of more than
        max_tokens() tokens comes from the image scaled down further (aspect ratio kept) until it has at most that
        many."""
        if min(width, height) <= 0:
            raise ImageError("the image is empty")
        ratio = max(height / self.max_image_size, width / self.max_image_size)
        cols, rows = self._scaled(width, height, ratio)
        limit = self.max_tokens()
        if cols * rows <= limit:
            return cols, rows
        ratio = max(ratio, math.sqrt(width * height / (limit * self.unit * self.unit)))
        while True:
            cols, rows = self._scaled(width, height, ratio)
            if cols * rows <= limit:
                return cols, rows
            ratio *= max(1.01, math.sqrt(cols * rows / limit))

    def largest(self) -> tuple[int, int]:
        """(columns, rows) of a nearly square grid of max_tokens() tokens or a few more, at most max_image_size per
        side: the most tokens that an image of any aspect ratio gets (a probe of the tower's memory;
        families.nemochonk.pixtral_largest)."""
        from .families.nemochonk import pixtral_largest

        return pixtral_largest(self.unit, self.max_image_size, self.max_pixels)


def prepare_pixtral_image(pixels: np.ndarray, settings: PixtralSettings) -> ImageInput:
    """uint8 RGB [H, W, 3] to a Pixtral tower's input: the float32 image (0 to 255) resized to the token grid with
    OpenCV's area interpolation, as mistral_common does; the grid in patches."""
    import cv2

    cols, rows = settings.grid(pixels.shape[1], pixels.shape[0])
    u = settings.unit
    out = cv2.resize(pixels.astype(np.float32), (cols * u, rows * u), interpolation=cv2.INTER_AREA)
    out = np.ascontiguousarray(out.reshape(rows * u, cols * u, 3))
    digest = hashlib.sha256(np.asarray(out.shape, dtype=np.int64).tobytes() + out.tobytes()).hexdigest()
    m = settings.merge_size
    return ImageInput(out, (1, rows * m, cols * m), digest)


def pixtral_spans(ids: list[int], images: list[ImageInput], image_token: int, break_token: int,
                  merge: int) -> PromptImages:
    """The images of a prompt with Pixtral token grids (each a run of [IMG] rows separated by [IMG_BREAK]): one span
    per image from its first [IMG] to its last, plain positions (index on all axes, delta 0)."""
    spans: list[tuple[int, int]] = []
    it = iter(images)
    i, n = 0, len(ids)
    while i < n:
        if ids[i] != image_token:
            i += 1
            continue
        img = next(it, None)
        if img is None:
            raise ImageError("the prompt has more image grids than images")
        _, h, w = img.grid
        rows, cols = h // merge, w // merge
        count = rows * (cols + 1) - 1
        want = ([image_token] * cols + [break_token]) * rows
        if ids[i : i + count] != want[:count]:
            raise ImageError("an image's token grid does not match its size")
        spans.append((i, count))
        i += count
    if next(it, None) is not None:
        raise ImageError("the prompt has fewer image grids than images")
    positions = np.broadcast_to(np.arange(n, dtype=np.int64), (3, n)).copy()
    return PromptImages(list(images), spans, positions, 0)


@dataclass(frozen=True)
class InklingSettings:
    """The image rules of Inkling 2: one token per tile x tile pixels, rounded up; no resize below the limits.
    max_image_size: the longest side in pixels (the model card's 4096). max_pixels: an optional limit of the padded
    image area (the server's --max-image-pixels), which caps the tokens at max_pixels // tile^2."""

    tile: int = 40
    max_image_size: int = 4096
    max_pixels: int | None = None

    def max_tokens(self) -> int:
        """The most tokens of one image (families.inkling2.image_token_limit, the rule that the panel's estimate
        shares)."""
        from .families.inkling2 import image_token_limit

        return image_token_limit(self.tile, self.max_image_size, self.max_pixels)

    def tokens(self, width: int, height: int) -> int:
        """Tokens of an image of width x height pixels, without a resize."""
        return -(-width // self.tile) * -(-height // self.tile)

    def size(self, width: int, height: int) -> tuple[int, int]:
        """(width, height) of the image the tower takes: the image itself, or the image scaled down (aspect ratio
        kept) until its longest side is at most max_image_size and its tokens at most max_tokens()."""
        if min(width, height) <= 0:
            raise ImageError("the image is empty")
        limit = self.max_tokens()
        scale = min(1.0, self.max_image_size / max(width, height),
                    math.sqrt(limit * self.tile * self.tile / (width * height)))
        while True:
            w, h = max(1, math.floor(width * scale)), max(1, math.floor(height * scale))
            if self.tokens(w, h) <= limit and max(w, h) <= self.max_image_size:
                return w, h
            scale *= min(0.99, math.sqrt(limit / self.tokens(w, h)))

    def grid(self, width: int, height: int) -> tuple[int, int]:
        """(columns, rows) of image tokens of an image of width x height pixels (after size())."""
        w, h = self.size(width, height)
        return -(-w // self.tile), -(-h // self.tile)

    def largest(self) -> tuple[int, int]:
        """(width, height) in pixels of a nearly square image of whole tiles with max_tokens() tokens or a few more
        (a probe of the tower's memory; families.inkling2.largest_image_size)."""
        from .families.inkling2 import largest_image_size

        return largest_image_size(self.tile, self.max_image_size, self.max_pixels)


def prepare_inkling_image(pixels: np.ndarray, settings: InklingSettings, merge: int = 2) -> ImageInput:
    """uint8 RGB [H, W, 3] to an Inkling 2 tower's input: the image itself (not padded; the tower pads), scaled down
    with the antialiased bicubic resize only above the limits; the grid in patches (merge x merge per token)."""
    height, width = pixels.shape[:2]
    w, h = settings.size(width, height)
    out = _resize_to(pixels, h, w)
    digest = hashlib.sha256(np.asarray(out.shape, dtype=np.int64).tobytes() + out.tobytes()).hexdigest()
    cols, rows = -(-w // settings.tile), -(-h // settings.tile)
    return ImageInput(out, (1, rows * merge, cols * merge), digest)


def expand_plain(ids: list[int], images: list[ImageInput], image_token: int, merge: int) -> tuple[list[int],
                                                                                                    PromptImages]:
    """Expand each image token of a prompt (one per image, in order) to the image's tokens; plain positions (index on
    all axes, delta 0), for models without rotary positions (Inkling 2)."""
    out: list[int] = []
    spans: list[tuple[int, int]] = []
    it = iter(images)
    for t in ids:
        if t != image_token:
            out.append(t)
            continue
        img = next(it, None)
        if img is None:
            raise ImageError("the prompt has more image tokens than images")
        spans.append((len(out), img.tokens(merge)))
        out += [image_token] * img.tokens(merge)
    if next(it, None) is not None:
        raise ImageError("the prompt has fewer image tokens than images")
    n = len(out)
    positions = np.broadcast_to(np.arange(n, dtype=np.int64), (3, n)).copy()
    return out, PromptImages(list(images), spans, positions, 0)


def sample_indices(total: int, fps: float, settings: VideoSettings) -> list[int]:
    """Frame indices sampled at settings.fps from a video of total frames at fps."""
    n = int(total / (fps if fps > 0 else 24.0) * settings.fps)
    n = min(max(n, settings.min_frames), settings.max_frames, total)
    return np.linspace(0, total - 1, n).round().astype(int).tolist()


def decode_video(raw: bytes, settings: VideoSettings) -> tuple[np.ndarray, list[int], float]:
    """Encoded video bytes to the sampled RGB frames [n, H, W, 3], their indices and the video's frame rate."""
    import cv2
    import cv2.videoio_registry as registry

    backend = next((b for b in registry.getStreamBufferedBackends() if registry.hasBackend(b)), None)
    if backend is None:
        raise ImageError("OpenCV has no stream-buffered video backend")
    stream = io.BytesIO(raw)
    cap = cv2.VideoCapture(stream, backend, [])
    try:
        if not cap.isOpened():
            raise ImageError("cannot decode the video")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if total <= 0:
            raise ImageError("the video has no frames")
        wanted = sample_indices(total, fps, settings)
        targets = set(wanted)
        frames, got = [], []
        for idx in range(max(wanted) + 1):
            if not cap.grab():
                continue
            if idx in targets:
                ok, frame = cap.retrieve()
                if ok and frame is not None and frame.size:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    for _ in range(wanted.count(idx)):
                        frames.append(rgb)
                        got.append(idx)
    finally:
        cap.release()
        stream.close()
    if len(frames) < 1:
        raise ImageError("no video frame could be decoded")
    return np.stack(frames), got, fps if fps > 0 else 24.0


@dataclass
class Media:
    """One image (one group) or one video (one group per pair of frames, with the pair's timestamp)."""

    kind: str
    groups: list[ImageInput]
    timestamps: list[float] | None = None


def prepare_video(frames: np.ndarray, indices: list[int], fps: float, settings: VideoSettings) -> Media:
    """Sampled frames [n, H, W, 3] to frame-pair groups; timestamps in seconds."""
    tp = settings.temporal_patch_size
    n, height, width = frames.shape[:3]
    h, w = video_smart_resize(max(n, tp), height, width, tp, settings.factor, settings.min_pixels, settings.max_pixels)
    frames = _resize_to(frames, h, w)
    idx = list(indices)
    if n % tp:
        pad = tp - n % tp
        frames = np.concatenate([frames, np.repeat(frames[-1:], pad, axis=0)])
        idx += [idx[-1]] * pad
    seconds = [i / fps for i in idx]
    p = settings.patch_size
    groups, stamps = [], []
    for g in range(0, len(frames), tp):
        pair = np.ascontiguousarray(frames[g : g + tp])
        digest = hashlib.sha256(np.asarray(pair.shape, dtype=np.int64).tobytes() + pair.tobytes()).hexdigest()
        groups.append(ImageInput(pair, (1, h // p, w // p), digest))
        stamps.append((seconds[g] + seconds[g + tp - 1]) / 2)
    return Media("video", groups, stamps)


def load_video(url: str, settings: VideoSettings) -> Media:
    frames, indices, fps = decode_video(fetch(url, MAX_VIDEO_BYTES), settings)
    return prepare_video(frames, indices, fps, settings)


def media_urls(messages: list[dict]) -> list[tuple[str, str]]:
    """(kind, URL) of the images and videos of chat messages, in the order the chat template renders them."""
    out = []
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind in ("video_url", "video", "input_video") or "video_url" in item or "video" in item:
                ref, what = item.get("video_url", item.get("video")), "video"
            elif kind in ("image_url", "image", "input_image") or "image_url" in item or "image" in item:
                ref, what = item.get("image_url", item.get("image")), "image"
            else:
                continue
            url = ref.get("url") if isinstance(ref, dict) else ref
            if not isinstance(url, str) or not url:
                raise ImageError(f"an {what} item has no URL")
            out.append((what, url))
    return out


def template_messages(messages: list[dict]) -> list[dict]:
    """Messages with each image or video content part replaced by {"type": "image"} or {"type": "video"}, the form
    the chat template expects (the media themselves go to the engine separately)."""
    out = []
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if not isinstance(content, list):
            out.append(m)
            continue
        parts = []
        for item in content:
            if isinstance(item, dict):
                kind = item.get("type")
                if kind in ("video_url", "video", "input_video") or "video_url" in item or "video" in item:
                    item = {"type": "video"}
                elif kind in ("image_url", "image", "input_image") or "image_url" in item or "image" in item:
                    item = {"type": "image"}
            parts.append(item)
        out.append({**m, "content": parts})
    return out


def image_urls(messages: list[dict]) -> list[str]:
    """Image URLs of chat messages, in template order (videos raise ImageError)."""
    items = media_urls(messages)
    if any(kind == "video" for kind, _ in items):
        raise ImageError("video input is not supported here")
    return [url for _, url in items]


@dataclass(frozen=True)
class MediaTokens:
    image: int
    video: int
    vision_start: int
    vision_end: int


@dataclass
class PromptImages:
    """The images of an expanded prompt: spans[i] = (offset, count) of image i's tokens."""

    images: list[ImageInput]
    spans: list[tuple[int, int]]
    positions: np.ndarray
    delta: int

    def cache_key(self, ids: list[int]) -> list[int]:
        """The prompt with every image's tokens replaced by a negative number derived from the image digest, so the
        prefix cache matches images by content."""
        key = list(ids)
        for img, (off, n) in zip(self.images, self.spans):
            tag = -1 - int(img.digest[:15], 16)
            key[off : off + n] = [tag] * n
        return key


def expand_prompt(ids: list[int], images: list[ImageInput], image_token: int,
                  merge: int) -> tuple[list[int], PromptImages]:
    """expand() for a prompt with images only."""
    return expand(ids, [Media("image", [img]) for img in images], MediaTokens(image_token, -1, -1, -1), merge)


def expand(ids: list[int], media: list[Media], tokens: MediaTokens, merge: int,
           encode=None) -> tuple[list[int], PromptImages]:
    """Expand the template's image and video placeholders (see the module notes); compute the rotary positions.
    encode: text to token ids, for video timestamps."""
    out: list[int] = []
    spans: list[tuple[int, int]] = []
    groups: list[ImageInput] = []
    it = iter(media)
    i = 0
    n = len(ids)
    while i < n:
        t = ids[i]
        if t == tokens.image:
            item = next(it, None)
            if item is None or item.kind != "image":
                raise ImageError("the prompt's image and video placeholders do not match the content items")
            img = item.groups[0]
            spans.append((len(out), img.tokens(merge)))
            groups.append(img)
            out += [tokens.image] * img.tokens(merge)
            i += 1
        elif t == tokens.vision_start and ids[i + 1 : i + 3] == [tokens.video, tokens.vision_end]:
            item = next(it, None)
            if item is None or item.kind != "video":
                raise ImageError("the prompt's image and video placeholders do not match the content items")
            if encode is None:
                raise ImageError("video timestamps need the tokenizer")
            for g, stamp in zip(item.groups, item.timestamps):
                out += encode(f"<{stamp:.1f} seconds>")
                out.append(tokens.vision_start)
                spans.append((len(out), g.tokens(merge)))
                groups.append(g)
                out += [tokens.video] * g.tokens(merge)
                out.append(tokens.vision_end)
            i += 3
        else:
            if t == tokens.video:
                raise ImageError("a video pad token outside a vision start / end pair")
            out.append(t)
            i += 1
    if next(it, None) is not None:
        raise ImageError("the prompt has fewer image and video placeholders than content items")
    positions, delta = rope_positions(len(out), spans, [g.grid for g in groups], merge)
    return out, PromptImages(groups, spans, positions, delta)


def rope_positions(n: int, spans: list[tuple[int, int]], grids: list[tuple[int, int, int]],
                   merge: int) -> tuple[np.ndarray, int]:
    """Rotary positions [3, n] (int64) of a prompt with images at spans, and the delta of the tokens after it."""
    pos = np.empty((3, n), dtype=np.int64)
    cur = 0
    i = 0
    for (off, count), (t, h, w) in zip(spans, grids):
        pos[:, i:off] = cur + np.arange(off - i)
        cur += off - i
        lh, lw = h // merge, w // merge
        if t * lh * lw != count:
            raise ImageError("an image span does not match its grid")
        tt, hh, ww = np.meshgrid(np.arange(t), np.arange(lh), np.arange(lw), indexing="ij")
        pos[0, off : off + count] = cur + tt.reshape(-1)
        pos[1, off : off + count] = cur + hh.reshape(-1)
        pos[2, off : off + count] = cur + ww.reshape(-1)
        cur += max(lh, lw)
        i = off + count
    pos[:, i:] = cur + np.arange(n - i)
    delta = int(pos.max()) + 1 - n if n else 0
    return pos, delta
