"""The vision tower of Mistral 5 Nano: a Pixtral encoder, a 2 x 2 patch merger and an adapter. It turns an image into
the LLM input embeddings of the image's token span: one row per 2 x 2 block of 14 x 14 pixel patches, and the
[IMG_BREAK] token's embedding after each row of blocks except the last.

For an image of h x w patches (resized in seventy.multimodal.prepare_pixtral_image):
  1. pixels are scaled to [0, 1], normalized with the CLIP mean and standard deviation, and cut into patches in
     block-major order (the 4 patches of each 2 x 2 block are consecutive rows; blocks in raster order);
  2. the patch convolution as a linear map of each patch's (channel, row, column) values, then RMSNorm (ln_pre);
  3. 30 pre-norm blocks: RMSNorm, attention over all patches of the image (not causal) with a 2D rotary embedding,
     RMSNorm, SwiGLU MLP;
  4. RMSNorm (pre_mm_projector_norm), the 4 patches of a block concatenated and merged by a linear map, then the
     adapter w_out(gelu_tanh(w_in(x))).

Rotary embedding: patch (row r, column c) turns the pairs (2i, 2i + 1) of each query and key head by the angles
r * f[0::2] (the first 32 pairs) and c * f[1::2] (the last 32 pairs), f = theta ^ (-(0, 2, ..., 126) / 128). The
loader reorders the query and key rows of each head to (even values, odd values), so the turn is a rotation of the
two halves; dot products do not change.

Numerics: FP16 weights and GEMM inputs. The residual stream is FP32: it reaches about 3e5 in an outlier channel.
The GEMMs that add to it give FP32 output. The SwiGLU product reaches about 5.6e4 in the last block, close to the
FP16 limit: it is formed in FP32, each row with values above 2^14 is divided by a power of two before the FP16 down
projection, and the FP32 output is multiplied back. Attention runs on seventy.ops.dense_attention (FP16 operands,
FP32 accumulation) when the kernel library has it, else on PyTorch's memory-efficient SDPA kernel. With the kernel
library, the rotary embedding of q and k and the move of q, k, v to head-major rows take one launch
(seventy.ops.vit_fused.rope_qkv, the same bits).

The last two blocks amplify any rounding of their input (attention logits up to about 500), so the FP16 tower is
1.7 to 3.2 % off the FP32 reference on photos and charts, while it is within 0.3 % after 28 blocks; no single
rounding point or block causes it, and an unlimited FP16 exponent range does not reduce it (precision, not range).
With fp32 (the engine option --vision-precision fp32) the tower keeps the weights as stored (16-bit values as they
are, other types such as a GGUF projector's Q8_0 as FP32 values) and computes every product, norm and the attention
(PyTorch SDPA) in FP32: within 0.02 % of the reference (the FP16 output rounding).

Memory: the FP32 residual stream, q, k, v and the attention output cover the whole image; the row-wise work runs on
CHUNK rows at a time (seventy.model.vision.CHUNK).

Tensor parallel: heads and MLP columns are split over the ranks (wq, wk, wv, w1 and w3 by output rows; wo and w2 by
input columns), partial sums are all-reduced in FP32. The patch convolution, the merger and the adapter are small
(about 70 MB) and every rank holds them whole, so every rank ends with the same embeddings.

The math follows Mistral's vLLM fork (Apache-2.0): vllm/model_executor/models/pixtral.py (VisionTransformer,
precompute_freqs_cis_2d, PatchMerger, VisionLanguageAdapter) and vllm/models/mistral/mistral_large5/nvidia/model.py
(the GELU tanh approximation); tests/nano_vision_reference.py is the FP32 reference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..checkpoint import Checkpoint
from ..config import VisionConfig
from ..ops import dense_attention, vit_fused
from ..parallel import SINGLE, Parallel, all_reduce_sum
from ..upload import to_device
from .vision import CHUNK, LoraShard, _f16, _f32, block_major, lora_terms

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
SWIGLU_LIMIT = 2.0 ** 14
"""Rows of the SwiGLU product with values above this are scaled down by a power of two before the FP16 GEMM."""


def pair_order(head_dim: int) -> torch.Tensor:
    """The row order of a query or key head that puts the even values first, then the odd ones."""
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm of FP32 rows to FP16: w * x / sqrt(mean(x^2) + eps)."""
    return F.rms_norm(x, (x.shape[-1],), weight, eps).half()


def _stored(t: torch.Tensor, device) -> torch.Tensor:
    """t on device in its own dtype when it is 16-bit (exact), else FP32."""
    return to_device(t if t.dtype in (torch.float16, torch.bfloat16) else t.float(), device)


class PixtralBlock:
    """One encoder block's weights on this rank."""

    def __init__(self, ckpt: Checkpoint, p: str, cfg: VisionConfig, par: Parallel, device, fp32: bool = False):
        d, heads = cfg.hidden_size, cfg.num_heads
        hd = d // heads
        h0, h1 = par.span(heads)
        i0, i1 = par.span(cfg.intermediate_size, 8 if cfg.intermediate_size % 8 == 0 else 1)
        order = pair_order(hd)

        def heads_of(name: str, reorder: bool) -> torch.Tensor:
            w = ckpt.tensor(f"{p}.attention.{name}.weight").view(heads, hd, d)[h0:h1]
            return (w[:, order] if reorder else w).reshape(-1, d)

        self.heads, self.head_dim, self.dim, self.columns = h1 - h0, hd, d, i1 - i0
        q_rows = torch.cat([h * hd + order for h in range(h0, h1)])
        nq = (h1 - h0) * hd
        self.lora_shards = {"attention.wq": (q_rows, None, "qkv", 0), "attention.wk": (q_rows, None, "qkv", nq),
                            "attention.wv": (torch.arange(h0 * hd, h1 * hd), None, "qkv", 2 * nq),
                            "attention.wo": (None, (h0 * hd, h1 * hd), "wo", 0),
                            "feed_forward.w1": (torch.arange(i0, i1), None, "w13", 0),
                            "feed_forward.w3": (torch.arange(i0, i1), None, "w13", i1 - i0),
                            "feed_forward.w2": (None, (i0, i1), "w2", 0)}
        """This rank's part of each projection for LoRA terms (PixtralTower.lora_modules): (output rows of the whole
        weight in the order of the fused product, input columns, product, first column there)."""
        conv = _stored if fp32 else _f16
        self.qkv_w = conv(torch.cat([heads_of("wq", True), heads_of("wk", True), heads_of("wv", False)]), device)
        self.wo = conv(ckpt.tensor(f"{p}.attention.wo.weight")[:, h0 * hd : h1 * hd], device)
        self.w13 = conv(torch.cat([ckpt.tensor(f"{p}.feed_forward.w1.weight")[i0:i1],
                                   ckpt.tensor(f"{p}.feed_forward.w3.weight")[i0:i1]]), device)
        self.w2 = conv(ckpt.tensor(f"{p}.feed_forward.w2.weight")[:, i0:i1], device)
        self.attention_norm = _f32(ckpt.tensor(f"{p}.attention_norm.weight"), device)
        self.ffn_norm = _f32(ckpt.tensor(f"{p}.ffn_norm.weight"), device)


class PixtralTower:
    """Mistral 5 Nano's vision tower on one rank (module notes). break_row: the [IMG_BREAK] token's embedding
    [hidden] (None: the output holds the image rows only). fp32: the FP32 tower (module notes), else FP16 GEMM
    inputs."""

    def __init__(self, cfg: VisionConfig, ckpt: Checkpoint, device: torch.device | str, par: Parallel = SINGLE,
                 break_row: torch.Tensor | None = None, fp32: bool = False):
        if cfg.hidden_size % cfg.num_heads or (cfg.hidden_size // cfg.num_heads) % 4:
            raise ValueError("vision head size must be a multiple of 4")
        self.cfg, self.par, self.device = cfg, par, torch.device(device)
        self.fp32 = fp32
        dev = self.device
        self.eps = cfg.norm_eps
        self.blocks = [PixtralBlock(ckpt, f"vision_encoder.transformer.layers.{i}", cfg, par, dev, self.fp32)
                       for i in range(cfg.depth)]
        conv = _stored if self.fp32 else _f16
        w = ckpt.tensor("vision_encoder.patch_conv.weight")
        self.patch_w = conv(w.reshape(w.shape[0], -1), dev)
        self.ln_pre = _f32(ckpt.tensor("vision_encoder.ln_pre.weight"), dev)
        self.projector_norm = _f32(ckpt.tensor("pre_mm_projector_norm.weight"), dev)
        m, d = cfg.spatial_merge_size, cfg.hidden_size
        merge = ckpt.tensor("patch_merger.merging_layer.weight")
        self.merge_w = conv(merge.view(merge.shape[0], d, m * m).transpose(1, 2).reshape(merge.shape[0], -1), dev)
        self.w_in = conv(ckpt.tensor("vision_language_adapter.w_in.weight"), dev)
        self.w_out = conv(ckpt.tensor("vision_language_adapter.w_out.weight"), dev)
        self.break_row = None if break_row is None else _f16(break_row.reshape(-1), dev)
        hd = d // cfg.num_heads
        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device=dev) / hd))
        self.row_freqs, self.col_freqs = freqs[0::2], freqs[1::2]
        self.mean = torch.tensor(MEAN, dtype=torch.float32, device=dev)
        self.std = torch.tensor(STD, dtype=torch.float32, device=dev)

    def lora_modules(self) -> dict[str, LoraShard]:
        """The projections that LoRA adapters' vision terms take ({Mistral-format name: LoraShard}): q, k, v (one
        product, the query and key rows in the loader's order), o, w1 and w3 (one product), w2 of each block, the
        patch merger (its input columns in the order of merge_w) and the adapter's w_in and w_out."""
        out = {f"vision_encoder.transformer.layers.{i}.{name}": LoraShard(rows, cols, f"{product}{i}", at)
               for i, blk in enumerate(self.blocks) for name, (rows, cols, product, at) in blk.lora_shards.items()}
        m, d = self.cfg.spatial_merge_size, self.cfg.hidden_size
        order = torch.arange(d * m * m).view(d, m * m).T.reshape(-1)
        return out | {"patch_merger.merging_layer": LoraShard(None, order, "merge"),
                      "vision_language_adapter.w_in": LoraShard(None, None, "w_in"),
                      "vision_language_adapter.w_out": LoraShard(None, None, "w_out")}

    def span_tokens(self, rows: int, cols: int) -> int:
        """Tokens of the span of an image of rows x cols blocks (with the [IMG_BREAK] rows when the tower has one)."""
        return rows * cols + (rows - 1 if self.break_row is not None else 0)

    def _rotary(self, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotary cos, sin [h * w, head_dim] (FP32), block-major."""
        dev, m = self.device, self.cfg.spatial_merge_size
        hp = torch.arange(h, device=dev)[:, None].expand(h, w)
        wp = torch.arange(w, device=dev)[None, :].expand(h, w)
        hw = block_major(torch.stack([hp, wp], dim=-1), h, w, m).float()
        ang = torch.cat([hw[:, :1] * self.row_freqs, hw[:, 1:] * self.col_freqs], dim=-1)
        ang = torch.cat([ang, ang], dim=-1)
        return ang.cos(), ang.sin()

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.par.size > 1:
            all_reduce_sum(x)
        return x

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        half = xf.shape[-1] // 2
        rot = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
        return (xf * cos[:, None] + rot * sin[:, None]).half()

    def _down(self, blk: PixtralBlock, gate_up: torch.Tensor, lora: dict | None = None, name: str = "") -> torch.Tensor:
        """The down projection (FP32 [rows, dim], this rank's partial sum) of the SwiGLU of gate_up [rows, 2 * columns]
        (FP16): the product in FP32, each row with values above SWIGLU_LIMIT divided by a power of two before the FP16
        GEMM, and the output multiplied back; plus the LoRA terms of lora on the product name (of the FP32 SwiGLU)."""
        c = blk.columns
        product = F.silu(gate_up[:, :c].float(), inplace=True).mul_(gate_up[:, c:])
        terms = (lora_terms(lora, name, product, torch.zeros(product.shape[0], blk.dim, device=product.device))
                 if lora and name in lora else None)
        low, high = torch.aminmax(product, dim=1, keepdim=True)
        scale = torch.exp2(torch.ceil(torch.log2((torch.maximum(-low, high) / SWIGLU_LIMIT).clamp_min(1.0))))
        out = torch.mm(product.div_(scale).half(), blk.w2.T, out_dtype=torch.float32) * scale
        return out if terms is None else out + terms

    def _block32(self, blk: PixtralBlock, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                 lora: dict | None = None, i: int = 0) -> torch.Tensor:
        """One encoder block (block i) on x (FP32 [n, dim], updated in place), all in FP32, with the LoRA terms of
        lora (lora_terms)."""
        n, hd, d = x.shape[0], blk.head_dim, x.shape[1]
        q, k, v = (torch.empty(1, blk.heads, n, hd, dtype=torch.float32, device=x.device) for _ in range(3))
        half = hd // 2

        def rotate(t, a, b):
            rot = torch.cat([-t[..., half:], t[..., :half]], dim=-1)
            return t * cos[a:b, None] + rot * sin[a:b, None]

        w = blk.qkv_w.float()
        for a in range(0, n, CHUNK):
            b = min(n, a + CHUNK)
            hn = F.rms_norm(x[a:b], (d,), blk.attention_norm, self.eps)
            qkv = lora_terms(lora, f"qkv{i}", hn, hn @ w.T).view(b - a, 3, blk.heads, hd)
            q[0, :, a:b] = rotate(qkv[:, 0], a, b).transpose(0, 1)
            k[0, :, a:b] = rotate(qkv[:, 1], a, b).transpose(0, 1)
            v[0, :, a:b] = qkv[:, 2].transpose(0, 1)
        del w
        qkv = None
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            o = F.scaled_dot_product_attention(q, k, v)
        del q, k, v
        wo, w13, w2 = blk.wo.float(), blk.w13.float(), blk.w2.float()
        c = blk.columns
        for a in range(0, n, CHUNK):
            b = min(n, a + CHUNK)
            xa = x[a:b]
            oa = o[0, :, a:b].transpose(0, 1).reshape(b - a, blk.heads * hd)
            xa += self._reduce(lora_terms(lora, f"wo{i}", oa, oa @ wo.T))
            hn = F.rms_norm(xa, (d,), blk.ffn_norm, self.eps)
            gate_up = lora_terms(lora, f"w13{i}", hn, hn @ w13.T)
            prod = F.silu(gate_up[:, :c]) * gate_up[:, c:]
            xa += self._reduce(lora_terms(lora, f"w2{i}", prod, prod @ w2.T))
        return x

    def _block(self, blk: PixtralBlock, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, lora: dict | None = None,
               i: int = 0) -> torch.Tensor:
        """One encoder block (block i) on x (FP32 [n, dim], updated in place), with the LoRA terms of lora
        (lora_terms)."""
        if self.fp32:
            return self._block32(blk, x, cos, sin, lora, i)
        n, hd = x.shape[0], blk.head_dim
        q, k, v = (torch.empty(1, blk.heads, n, hd, dtype=torch.float16, device=x.device) for _ in range(3))
        fused = vit_fused.enabled(x)
        for a in range(0, n, CHUNK):
            b = min(n, a + CHUNK)
            hn = rms_norm(x[a:b], blk.attention_norm, self.eps)
            qkv = lora_terms(lora, f"qkv{i}", hn, F.linear(hn, blk.qkv_w)).view(b - a, 3, blk.heads, hd)
            if fused:
                vit_fused.rope_qkv(qkv, cos[a:b], sin[a:b], q, k, v, a)
                continue
            q[0, :, a:b] = self._rotate(qkv[:, 0], cos[a:b], sin[a:b]).transpose(0, 1)
            k[0, :, a:b] = self._rotate(qkv[:, 1], cos[a:b], sin[a:b]).transpose(0, 1)
            v[0, :, a:b] = qkv[:, 2].transpose(0, 1)
        qkv = None
        if dense_attention.fits(q):
            o = dense_attention.attention(q, k, v)
        else:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                o = F.scaled_dot_product_attention(q, k, v)
        del q, k, v
        for a in range(0, n, CHUNK):
            b = min(n, a + CHUNK)
            xa = x[a:b]
            oa = o[0, :, a:b].transpose(0, 1).reshape(b - a, blk.heads * hd)
            xa += self._reduce(lora_terms(lora, f"wo{i}", oa, torch.mm(oa, blk.wo.T, out_dtype=torch.float32)))
            hn = rms_norm(xa, blk.ffn_norm, self.eps)
            gate_up = lora_terms(lora, f"w13{i}", hn, F.linear(hn, blk.w13))
            xa += self._reduce(self._down(blk, gate_up, lora, f"w2{i}"))
        return x

    def _patches(self, image: torch.Tensor, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        """Normalized patches [h * w, 3 * patch * patch] (dtype) of image rows (FP32 [H, W, 3], 0 to 255),
        block-major, each patch's (channel, row, column) values flattened."""
        p, m = self.cfg.patch_size, self.cfg.spatial_merge_size
        hh, ww = image.shape[0] // p, image.shape[1] // p
        x = ((image / 255.0 - self.mean) / self.std).permute(2, 0, 1)
        x = x.reshape(3, hh // m, m, p, ww // m, m, p).permute(1, 4, 2, 5, 0, 3, 6)
        return x.reshape(hh * ww, 3 * p * p).to(dtype)

    @torch.inference_mode()
    def encode(self, image: torch.Tensor, lora: dict | None = None) -> torch.Tensor:
        """An image [H, W, 3] (uint8, or float32 from 0 to 255; sides multiples of 28, already resized) to FP16
        embeddings [span_tokens(rows, cols), out_hidden_size] in prompt order. lora: the LoRA terms of the request's
        adapters (seventy.model.vision.lora_terms), or None."""
        c = self.cfg
        p, m = c.patch_size, c.spatial_merge_size
        if image.dim() != 3 or image.shape[-1] != 3 or image.dtype not in (torch.uint8, torch.float32):
            raise ValueError("the image must be uint8 or float32 [height, width, 3]")
        if image.shape[0] % (p * m) or image.shape[1] % (p * m):
            raise ValueError(f"image sides must be multiples of {p * m}")
        image = image.to(self.device, non_blocking=True).float()
        h, w = image.shape[0] // p, image.shape[1] // p
        x = torch.empty(h * w, c.hidden_size, dtype=torch.float32, device=self.device)
        band = max(m, CHUNK // w // m * m)
        for a in range(0, h, band):
            b = min(h, a + band)
            xa = x[a * w : b * w]
            if self.fp32:
                xa.copy_(self._patches(image[a * p : b * p], torch.float32) @ self.patch_w.float().T)
            else:
                xa.copy_(torch.mm(self._patches(image[a * p : b * p]), self.patch_w.T, out_dtype=torch.float32))
            xa.copy_(F.rms_norm(xa, (c.hidden_size,), self.ln_pre, self.eps))
        del image
        cos, sin = self._rotary(h, w)
        for i, blk in enumerate(self.blocks):
            x = self._block(blk, x, cos, sin, lora, i)
        del cos, sin
        rows, cols = h // m, w // m
        width = cols + 1 if self.break_row is not None else cols
        out = torch.empty(rows * width, c.out_hidden_size, dtype=torch.float16, device=self.device)
        grid = out.view(rows, width, c.out_hidden_size)
        if self.break_row is not None:
            grid[:, cols] = self.break_row
        step = max(1, CHUNK // (m * m) // cols) * cols
        for a in range(0, rows * cols, step):
            b = min(rows * cols, a + step)
            if self.fp32:
                y = F.rms_norm(x[a * m * m : b * m * m], (c.hidden_size,), self.projector_norm, self.eps)
                y = y.view(b - a, -1)
                weights = (self.merge_w.float(), self.w_in.float(), self.w_out.float())
            else:
                y = rms_norm(x[a * m * m : b * m * m], self.projector_norm, self.eps).view(b - a, -1)
                weights = (self.merge_w, self.w_in, self.w_out)
            y = lora_terms(lora, "merge", y, F.linear(y, weights[0]))
            y = F.gelu(lora_terms(lora, "w_in", y, F.linear(y, weights[1])), approximate="tanh")
            y = lora_terms(lora, "w_out", y, F.linear(y, weights[2]))
            grid[a // cols : b // cols, :cols] = y.view(-1, cols, c.out_hidden_size)
        return out[: self.span_tokens(rows, cols)]
