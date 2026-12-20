"""FP32 CPU reference of the vision encoder and projector of Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview):
an image to the LLM input embeddings of its [IMG] tokens.

The steps:
  1. preprocess: the token grid of mistral_common (the image scaled into max_image_size, one token per 28 x 28
     pixels, rounded up), the resize of the float32 RGB image to the grid (OpenCV, area interpolation), then
     x / 255 and the CLIP mean and standard deviation;
  2. encode: the patch convolution (14 x 14, no bias), RMSNorm (ln_pre), 30 pre-norm blocks (RMSNorm, attention
     with the 2D rotary embedding of complex pairs, RMSNorm, SwiGLU), RMSNorm (pre_mm_projector_norm), the 2 x 2
     patch merger (F.unfold order), and the adapter w_out(gelu_tanh(w_in(x))).

It reads only the vision tensors (consolidated shard 3, about 6.6 GB in FP32). It is the oracle for seventy's
Pixtral tower (seventy/model/pixtral.py).

The math is ported from Mistral's vLLM fork (Apache-2.0): vllm/model_executor/models/pixtral.py
(precompute_freqs_cis_2d, _apply_rotary_emb_vit_complex, Attention, TransformerBlock, VisionTransformer, PatchMerger,
get_sub_grids, VisionLanguageAdapter) and vllm/models/mistral/mistral_large5/nvidia/model.py (the GELU tanh
approximation, the projector norm's epsilon); the preprocessing from mistral_common 2.0.0rc1 (Apache-2.0):
mistral_common/tokens/tokenizers/image.py (ImageEncoder._image_to_num_tokens, transform_image, normalize).

Command line: python tests/nano_vision_reference.py IMAGE OUT.pt [CHECKPOINT] saves the preprocessed image and the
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

DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
DATASET_STD = (0.26862954, 0.26130258, 0.27577711)
PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")


@dataclass
class VisionArgs:
    """The vision_encoder settings of params.json."""

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    patch_size: int = 14
    spatial_merge_size: int = 2
    max_image_size: int = 1540
    rope_theta: float = 10000.0
    image_token_id: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13
    gelu_tanh: bool = True
    norm_eps: float = 1e-5

    @staticmethod
    def from_params(params: dict) -> "VisionArgs":
        """The settings of a params.json dictionary."""
        v = params["vision_encoder"]
        return VisionArgs(
            hidden_size=int(v["hidden_size"]), intermediate_size=int(v["intermediate_size"]),
            num_hidden_layers=int(v["num_hidden_layers"]), num_attention_heads=int(v["num_attention_heads"]),
            patch_size=int(v["patch_size"]), spatial_merge_size=int(v.get("spatial_merge_size", 1)),
            max_image_size=int(v.get("max_image_size", v.get("image_size"))), rope_theta=float(v["rope_theta"]),
            image_token_id=int(v["image_token_id"]), image_break_token_id=int(v["image_break_token_id"]),
            image_end_token_id=int(v["image_end_token_id"]),
            gelu_tanh=bool(v.get("projector_gelu_tanh_approximate", False)), norm_eps=float(params["norm_eps"]))


def token_grid(width: int, height: int, args: VisionArgs) -> tuple[int, int]:
    """(columns, rows) of [IMG] tokens of an image of width x height pixels (mistral_common)."""
    ratio = max(height / args.max_image_size, width / args.max_image_size)
    if ratio > 1:
        width = max(round(width / ratio), 1)
        height = max(round(height / ratio), 1)
    unit = args.patch_size * args.spatial_merge_size
    return (width - 1) // unit + 1, (height - 1) // unit + 1


def preprocess(rgb: np.ndarray, args: VisionArgs) -> np.ndarray:
    """uint8 RGB [H, W, 3] to the normalized float32 image [3, rows * 28, cols * 28] (mistral_common)."""
    import cv2

    cols, rows = token_grid(rgb.shape[1], rgb.shape[0], args)
    unit = args.patch_size * args.spatial_merge_size
    image = cv2.resize(rgb.astype(np.float32), (cols * unit, rows * unit), interpolation=cv2.INTER_AREA)
    image = np.divide(image, np.float32(255.0), dtype=np.float32)
    image -= np.asarray(DATASET_MEAN, dtype=np.float32)
    image /= np.asarray(DATASET_STD, dtype=np.float32)
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def load_rgb(path: str | Path) -> np.ndarray:
    """An image file as uint8 RGB [H, W, 3]: transparency over white (mistral_common's _convert_to_rgb)."""
    from PIL import Image

    image = Image.open(path)
    if image.mode != "RGB":
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "WHITE")
        white.paste(image, (0, 0), image)
        image = white.convert("RGB")
    return np.asarray(image, dtype=np.uint8)


@dataclass
class VisionWeights:
    """The vision tensors in FP32, by their consolidated names, and the [IMG_BREAK] row of tok_embeddings."""

    args: VisionArgs
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    break_row: torch.Tensor | None = None

    @staticmethod
    def load(path: str | Path) -> "VisionWeights":
        """Read the vision tensors of a checkpoint folder (params.json and consolidated-*.safetensors)."""
        from safetensors import safe_open

        path = Path(path)
        args = VisionArgs.from_params(json.loads((path / "params.json").read_text()))
        index = json.loads((path / "consolidated.safetensors.index.json").read_text())["weight_map"]
        out = VisionWeights(args)
        wanted = [n for n in index if n.startswith(PREFIXES)] + ["tok_embeddings.weight"]
        for file in sorted({index[n] for n in wanted}):
            with safe_open(str(path / file), "pt") as handle:
                for name in wanted:
                    if index[name] != file:
                        continue
                    if name == "tok_embeddings.weight":
                        out.break_row = handle.get_slice(name)[args.image_break_token_id].float()
                    else:
                        out.tensors[name] = handle.get_tensor(name).float()
        return out


def precompute_freqs_cis_2d(dim: int, height: int, width: int, theta: float) -> torch.Tensor:
    """Complex rotations [height, width, dim // 2]: the height angles on the even base frequencies, the width angles
    on the odd ones (vLLM's pixtral.py)."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h = torch.arange(height, device=freqs.device)
    w = torch.arange(width, device=freqs.device)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat([freqs_h[:, None, :].repeat(1, width, 1), freqs_w[None, :, :].repeat(height, 1, 1)], dim=-1)
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d)


def apply_rotary(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q and k [1, n, heads, head_dim] rotated by freqs_cis [n, head_dim // 2] (complex pairs of adjacent values)."""
    freqs = freqs_cis[None, :, None, :]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    return torch.view_as_real(xq_ * freqs).flatten(3), torch.view_as_real(xk_ * freqs).flatten(3)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """w * x / sqrt(mean(x^2) + eps)."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def get_sub_grids(x: torch.Tensor, h: int, w: int, merge: int) -> torch.Tensor:
    """One image's patches [h * w, d] to [d, merge, merge, blocks] by F.unfold (vLLM's pixtral.py)."""
    d = x.shape[-1]
    grid = x.view(h, w, d).permute(2, 0, 1)[None]
    sub = F.unfold(grid, kernel_size=merge, stride=merge)
    return sub.view(1, d, merge, merge, -1)[0]


def _track(stats: dict | None, name: str, t: torch.Tensor) -> None:
    if stats is not None:
        stats[name] = max(stats.get(name, 0.0), t.abs().max().item())


@torch.inference_mode()
def encode(weights: VisionWeights, image: np.ndarray | torch.Tensor, stats: dict | None = None) -> torch.Tensor:
    """The normalized image [3, H, W] to the embeddings of its [IMG] tokens [rows * cols, dim] (FP32, raster order of
    the token grid). stats: if given, collects the largest magnitude at each point where seventy's tower rounds to
    FP16."""
    a, t = weights.args, weights.tensors
    image = torch.as_tensor(image, dtype=torch.float32)
    p, m, d = a.patch_size, a.spatial_merge_size, a.hidden_size
    hd = d // a.num_attention_heads
    h, w = image.shape[1] // p, image.shape[2] // p
    x = F.conv2d(image[None], t["vision_encoder.patch_conv.weight"], stride=p)[0]
    x = x.flatten(1).T.contiguous()
    x = rms_norm(x, t["vision_encoder.ln_pre.weight"], 1e-5)[None]
    freqs = precompute_freqs_cis_2d(hd, a.max_image_size // p, a.max_image_size // p, a.rope_theta)
    rows, cols = np.indices((h, w)).reshape(2, -1)
    freqs = freqs[torch.from_numpy(rows), torch.from_numpy(cols)]
    for i in range(a.num_hidden_layers):
        pre = f"vision_encoder.transformer.layers.{i}."
        hn = rms_norm(x, t[pre + "attention_norm.weight"], 1e-5)
        _track(stats, "attention input", hn)
        q = (hn @ t[pre + "attention.wq.weight"].T).view(1, -1, a.num_attention_heads, hd)
        k = (hn @ t[pre + "attention.wk.weight"].T).view(1, -1, a.num_attention_heads, hd)
        v = (hn @ t[pre + "attention.wv.weight"].T).view(1, -1, a.num_attention_heads, hd)
        _track(stats, "v", v)
        q, k = apply_rotary(q, k, freqs)
        _track(stats, "q", q)
        _track(stats, "k", k)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        o = o.transpose(1, 2).reshape(1, -1, d)
        _track(stats, "attention output", o)
        x = x + o @ t[pre + "attention.wo.weight"].T
        hn = rms_norm(x, t[pre + "ffn_norm.weight"], 1e-5)
        _track(stats, "MLP input", hn)
        gate, up = hn @ t[pre + "feed_forward.w1.weight"].T, hn @ t[pre + "feed_forward.w3.weight"].T
        _track(stats, "MLP gate", gate)
        _track(stats, "MLP up", up)
        gated = F.silu(gate) * up
        _track(stats, "MLP hidden", gated)
        _track(stats, f"MLP hidden {i}", gated)
        x = x + gated @ t[pre + "feed_forward.w2.weight"].T
        _track(stats, "residual", x)
    x = rms_norm(x[0], t["pre_mm_projector_norm.weight"], a.norm_eps)
    _track(stats, "merger input", x)
    grid = get_sub_grids(x, h, w, m)
    merged = grid.reshape(-1, grid.shape[-1]).T @ t["patch_merger.merging_layer.weight"].T
    _track(stats, "adapter input", merged)
    hidden = F.gelu(merged @ t["vision_language_adapter.w_in.weight"].T, approximate="tanh" if a.gelu_tanh else "none")
    _track(stats, "adapter hidden", hidden)
    return hidden @ t["vision_language_adapter.w_out.weight"].T


def with_breaks(embeddings: torch.Tensor, rows: int, cols: int, break_row: torch.Tensor) -> torch.Tensor:
    """The embeddings of an image's whole token span: each row of cols [IMG] embeddings followed by the [IMG_BREAK]
    embedding, except the last row ([rows * (cols + 1) - 1, dim])."""
    grid = embeddings.view(rows, cols, -1)
    breaks = break_row.to(embeddings.dtype).expand(rows, 1, -1)
    return torch.cat([grid, breaks], dim=1).reshape(rows * (cols + 1), -1)[:-1]


def main(argv: list[str]) -> None:
    """Save the preprocessed image, the grid and the embeddings of an image file (see the module notes)."""
    from nemochonk_reference import snapshot

    image_file, out_file = argv[0], argv[1]
    path = Path(argv[2]) if len(argv) > 2 else snapshot()
    torch.set_num_threads(16)
    weights = VisionWeights.load(path)
    rgb = load_rgb(image_file)
    pixels = preprocess(rgb, weights.args)
    cols, rows = token_grid(rgb.shape[1], rgb.shape[0], weights.args)
    stats: dict = {}
    embeddings = encode(weights, pixels, stats)
    torch.save({"rgb": torch.from_numpy(rgb.copy()), "pixels": torch.from_numpy(pixels), "cols": cols, "rows": rows,
                "embeddings": embeddings, "break_row": weights.break_row, "stats": stats}, out_file)
    print(json.dumps({"image": image_file, "cols": cols, "rows": rows, "shape": list(embeddings.shape),
                      "rms": embeddings.pow(2).mean().sqrt().item(), "largest": stats}))


if __name__ == "__main__":
    main(sys.argv[1:])
