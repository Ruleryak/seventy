"""FP32 CPU reference of the vision encoder and projector of Inkling 2 (thinkingmachines/Inkling-2-Mini): an image to
the LLM input embeddings of its image tokens.

The steps:
  1. preprocess: no resize. Transparency goes over a checkerboard of 8 x 8 pixel squares (grey 204 and 153). The
     image is padded at the right and at the bottom to whole 40 x 40 pixel tiles with the value -1 (on the 0 to 255
     scale), then x / 127.5 - 1. One tile gives one image token: rows x cols tokens in raster order.
  2. encode: each tile is 2 x 2 patches of 20 x 20 pixels (block-major patch order); the patch embedding (a Linear of
     each patch's (row, col, channel) values, no bias); the learned 32 x 32 position table, resampled bilinearly
     (half-pixel centers, edges clamped) to the patch grid, added; a class token (class embedding plus its position
     embedding) in front; LayerNorm (ln_pre); 23 pre-norm blocks (LayerNorm, attention over all rows with the 2D
     rotary embedding of interleaved channel pairs: width angles on the first half of the pairs, height angles on
     the second, patch positions from 1, the class token at 0; layer scale ls_1; LayerNorm, MLP with exact GELU;
     layer scale ls_2); the class token dropped; the 4 patches of a tile concatenated; proj_out(gelu(proj_in(x))),
     no biases.

It reads only the vision tensors (model.visual.*, about 1.3 GB in FP32). It is the oracle for seventy's Inkling tower
(seventy/model/inkling_vision.py).

The math is ported from Hugging Face transformers 5.24 (Apache-2.0): models/inkling2/modeling_inkling2.py
(Inkling2VisionEmbeddings, Inkling2VisionRotaryEmbedding, rotate_pairwise, Inkling2VisionAttention,
Inkling2VisionEncoderLayer, Inkling2VisionMerger, Inkling2VisionModel) and models/inkling2/image_processing_inkling2.py
(Inkling2ImageProcessor); the position resample follows vision_utils.get_vision_interpolation_indices_and_weights.

Command line: python tests/inkling_vision_reference.py IMAGE OUT.pt [CHECKPOINT] saves the preprocessed tiles and the
embeddings.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PREFIX = "model.visual."
TILE_PAD = -1.0
CHECKER = (204, 153, 8)


@dataclass
class VisionArgs:
    """The vision_config settings of config.json."""

    hidden_size: int = 1024
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    patch_size: int = 20
    spatial_merge_size: int = 2
    posemb_grid_size: int = 32
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    image_token_id: int = 200054

    @staticmethod
    def from_config(raw: dict) -> "VisionArgs":
        """The settings of a config.json dictionary."""
        v = raw["vision_config"]
        return VisionArgs(hidden_size=int(v["hidden_size"]), num_hidden_layers=int(v["num_hidden_layers"]),
                          num_attention_heads=int(v["num_attention_heads"]), patch_size=int(v["native_patch_size"]),
                          spatial_merge_size=int(v["adapter_merge_size"]),
                          posemb_grid_size=int(v["posemb_grid_size"]), layer_norm_eps=float(v["layer_norm_eps"]),
                          image_token_id=int(raw.get("image_token_id", 200054)))

    @property
    def tile(self) -> int:
        """Pixels per image token along each side."""
        return self.patch_size * self.spatial_merge_size


def token_grid(width: int, height: int, args: VisionArgs) -> tuple[int, int]:
    """(columns, rows) of image tokens: whole tiles, rounded up."""
    return -(-width // args.tile), -(-height // args.tile)


def checkerboard(rgba: np.ndarray) -> np.ndarray:
    """uint8 RGBA [H, W, 4] to RGB [H, W, 3] over the checkerboard, with the reference's integer rounding."""
    light, dark, square = CHECKER
    h, w = rgba.shape[:2]
    rows = np.arange(h)[:, None] // square
    cols = np.arange(w)[None, :] // square
    background = np.where((rows + cols) % 2 == 0, light, dark).astype(np.int32)[..., None]
    x = rgba.astype(np.int32)
    alpha = x[..., 3:4]
    return ((x[..., :3] * alpha + background * (255 - alpha) + 127) // 255).astype(np.uint8)


def load_rgb(path: str | Path) -> np.ndarray:
    """An image file to uint8 RGB [H, W, 3]: transparency over the checkerboard."""
    from PIL import Image

    im = Image.open(path)
    im.load()
    if im.has_transparency_data:
        return checkerboard(np.array(im.convert("RGBA"), dtype=np.uint8))
    return np.array(im.convert("RGB"), dtype=np.uint8)


def preprocess(rgb: np.ndarray, args: VisionArgs) -> np.ndarray:
    """uint8 RGB [H, W, 3] to the tiles: float32 [rows * cols, tile, tile, 3] in [-1, 1] (the padding a little
    below -1), one per image token in raster order."""
    h, w = rgb.shape[:2]
    cols, rows = token_grid(w, h, args)
    t = args.tile
    padded = np.full((rows * t, cols * t, 3), TILE_PAD, dtype=np.float32)
    padded[:h, :w] = rgb.astype(np.float32)
    x = (padded * np.float32(1 / 255) - np.float32(0.5)) / np.float32(0.5)
    return np.ascontiguousarray(x.reshape(rows, t, cols, t, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, t, t, 3))


@dataclass
class VisionWeights:
    """The vision tensors of a checkpoint folder in FP32, under their checkpoint names without model.visual."""

    args: VisionArgs
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)

    @staticmethod
    def load(folder: str | Path) -> "VisionWeights":
        """Read config.json and the vision tensors of the safetensors files."""
        from safetensors import safe_open

        folder = Path(folder)
        args = VisionArgs.from_config(json.loads((folder / "config.json").read_text()))
        index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        files = sorted({f for name, f in index.items() if name.startswith(PREFIX)})
        tensors = {}
        for name in files:
            with safe_open(folder / name, "pt") as f:
                for key in f.keys():
                    if key.startswith(PREFIX):
                        tensors[key[len(PREFIX):]] = f.get_tensor(key).float()
        return VisionWeights(args, tensors)

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensors[name]


def position_grid(table: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The learned position table [side * side, dim] resampled to h x w patches: FP32 [h, w, dim]."""
    side = int(round(table.shape[0] ** 0.5))
    grid = table.view(side, side, -1).permute(2, 0, 1)[None]
    out = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)
    return out[0].permute(1, 2, 0)


def rotary_angles(rows: torch.Tensor, cols: torch.Tensor, head_dim: int, theta: float) -> torch.Tensor:
    """Angles [n, head_dim // 2] of the channel pairs: the first half of the pairs turn with the column, the second
    half with the row."""
    spatial = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, spatial, 2, dtype=torch.float64) / spatial))
    return torch.cat([cols[:, None].double() * inv_freq, rows[:, None].double() * inv_freq], dim=-1).float()


def rotate_pairs(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """x [n, heads, head_dim] with each interleaved channel pair (2i, 2i + 1) turned by angles[:, i]."""
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    c, s = angles.cos()[:, None], angles.sin()[:, None]
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)


def _track(stats: dict | None, name: str, t: torch.Tensor) -> None:
    if stats is not None:
        stats[name] = max(stats.get(name, 0.0), float(t.abs().max()))


def encode(weights: VisionWeights, tiles: np.ndarray | torch.Tensor, rows: int, cols: int,
           stats: dict | None = None) -> torch.Tensor:
    """Tiles [rows * cols, tile, tile, 3] (preprocess) to FP32 embeddings [rows * cols, text hidden size], in raster
    order. stats: the largest magnitudes of the residual stream, the MLP hidden values and the projector's hidden
    values."""
    a = weights.args
    p, m, d = a.patch_size, a.spatial_merge_size, a.hidden_size
    heads = a.num_attention_heads
    hd = d // heads
    x = torch.as_tensor(tiles, dtype=torch.float32)
    patches = x.reshape(-1, m, p, m, p, 3).transpose(2, 3).reshape(-1, p * p * 3)
    h, w = rows * m, cols * m
    emb = patches @ weights["backbone.embeddings.patch_embedding.weight"].T
    pos = position_grid(weights["backbone.embeddings.position_embedding"], h, w)
    pos = pos.reshape(rows, m, cols, m, d).transpose(1, 2).reshape(h * w, d)
    cls = weights["backbone.embeddings.class_embedding"] + weights["backbone.embeddings.cls_position_embedding"]
    x = torch.cat([cls[None], emb + pos])
    x = F.layer_norm(x, (d,), weights["backbone.ln_pre.weight"], weights["backbone.ln_pre.bias"], a.layer_norm_eps)
    r = torch.arange(h)[:, None].expand(h, w).reshape(rows, m, cols, m).transpose(1, 2).reshape(-1)
    c = torch.arange(w)[None, :].expand(h, w).reshape(rows, m, cols, m).transpose(1, 2).reshape(-1)
    angles = rotary_angles(torch.cat([torch.zeros(1), r + 1.0]), torch.cat([torch.zeros(1), c + 1.0]), hd,
                           a.rope_theta)
    n = x.shape[0]
    for i in range(a.num_hidden_layers):
        q_ = f"backbone.layers.{i}."
        y = F.layer_norm(x, (d,), weights[q_ + "ln_1.weight"], weights[q_ + "ln_1.bias"], a.layer_norm_eps)
        q, k, v = (F.linear(y, weights[f"{q_}self_attn.{s}_proj.weight"], weights[f"{q_}self_attn.{s}_proj.bias"])
                   .view(n, heads, hd) for s in ("q", "k", "v"))
        q, k = rotate_pairs(q, angles), rotate_pairs(k, angles)
        o = torch.empty(n, heads, hd)
        for j in range(heads):
            o[:, j] = F.scaled_dot_product_attention(q[None, :, j], k[None, :, j], v[None, :, j])[0]
        o = F.linear(o.reshape(n, d), weights[q_ + "self_attn.out_proj.weight"],
                     weights[q_ + "self_attn.out_proj.bias"])
        x = x + weights[q_ + "ls_1.gamma"] * o
        _track(stats, "residual", x)
        y = F.layer_norm(x, (d,), weights[q_ + "ln_2.weight"], weights[q_ + "ln_2.bias"], a.layer_norm_eps)
        y = F.gelu(F.linear(y, weights[q_ + "mlp.c_fc.weight"], weights[q_ + "mlp.c_fc.bias"]))
        _track(stats, "mlp_hidden", y)
        y = F.linear(y, weights[q_ + "mlp.c_proj.weight"], weights[q_ + "mlp.c_proj.bias"])
        x = x + weights[q_ + "ls_2.gamma"] * y
        _track(stats, "residual", x)
    merged = x[1:].reshape(-1, m * m * d)
    y = F.gelu(merged @ weights["proj_in.weight"].T)
    _track(stats, "projector_hidden", y)
    return y @ weights["proj_out.weight"].T


def main(argv: list[str]) -> None:
    """Command line: IMAGE OUT.pt [CHECKPOINT]."""
    from huggingface_hub import snapshot_download

    image, out = argv[0], argv[1]
    folder = argv[2] if len(argv) > 2 else snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    torch.set_num_threads(16)
    weights = VisionWeights.load(folder)
    rgb = load_rgb(image)
    cols, rows = token_grid(rgb.shape[1], rgb.shape[0], weights.args)
    tiles = preprocess(rgb, weights.args)
    stats: dict = {}
    with torch.no_grad():
        emb = encode(weights, tiles, rows, cols, stats)
    torch.save({"rgb": torch.from_numpy(rgb), "tiles": torch.from_numpy(tiles), "grid": (rows, cols),
                "embeddings": emb, "stats": stats}, out)
    print(f"{image}: {cols} x {rows} tokens, embeddings {tuple(emb.shape)}, stats {stats}")


if __name__ == "__main__":
    main(sys.argv[1:])
