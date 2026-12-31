"""The vision tower of Inkling 2 models (thinkingmachines/Inkling-2-Mini): a ViT with a class token and a 2 x 2 patch
merger. It turns an image into the LLM input embeddings of its image tokens: one row per 40 x 40 pixel tile, in
raster order.

For an image of H x W pixels (not resized: seventy.multimodal.prepare_inkling_image only scales down images above the
server's limits):
  1. the image is padded at the right and at the bottom to whole tiles with -1 on the 0 to 255 scale, then mapped
     to x / 127.5 - 1, and cut into 20 x 20 pixel patches in block-major order (the 4 patches of a tile are
     consecutive rows; tiles in raster order);
  2. the patch embedding is a linear map (no bias) of each patch's (row, column, channel) values; the learned
     32 x 32 position table, resampled bilinearly (half-pixel centers, edges clamped) to the patch grid, is added;
     the class token (class embedding plus its position embedding) is the last row; LayerNorm (ln_pre);
  3. 23 pre-norm blocks: LayerNorm, attention over all rows (not causal) with a 2D rotary embedding, layer scale,
     LayerNorm, MLP (exact GELU), layer scale;
  4. the class token is dropped, the 4 patches of a tile are concatenated, and proj_out(gelu(proj_in(x))) (no biases)
     gives the LLM width.

Rotary embedding: a patch at (row r, column c) has the position (r + 1, c + 1), the class token (0, 0). The pairs
(2i, 2i + 1) of each query and key head turn by c * f[i] for the first half of the pairs and by r * f[i - 16] for the
second half, f = theta ^ (-(0, 2, ..., 30) / 32). The loader reorders the query and key rows of each head to (even
values, odd values), so the turn is a rotation of the two halves; dot products do not change. The class token is the
last row instead of the first: attention does not depend on the row order.

Numerics: FP16 weights and GEMM inputs. The layer scales are folded into the out_proj and c_proj weights and biases.
The residual stream is FP32 (it stays below about 50; the MLP hidden values below about 50 too): the GEMMs that add
to it give FP32 output. Attention runs on seventy.ops.dense_attention (FP16 operands, FP32 accumulation) when the
kernel library has it, else on PyTorch's memory-efficient SDPA kernel. With the kernel library, the residual adds, the
biases and the LayerNorm after them take one launch, and so do the rotary embedding of q and k and the move of q, k, v
to head-major rows (seventy.ops.vit_fused); each chunk's MLP of a block runs on with the next block's LayerNorm and
q, k, v.

Memory: the FP32 residual stream, q, k, v and the attention output cover the whole image; the row-wise work runs on
CHUNK rows at a time (seventy.model.vision.CHUNK).

Tensor parallel: heads, MLP columns and the projector's hidden columns are split over the ranks (q, k, v, c_fc and
proj_in by output rows; out_proj, c_proj and proj_out by input columns); partial sums are all-reduced in FP32, then
the biases are added once, so every rank ends with the same embeddings.

The math follows Hugging Face transformers 5.24 (Apache-2.0): models/inkling2/modeling_inkling2.py
(Inkling2VisionModel and its parts) and models/inkling2/image_processing_inkling2.py; tests/inkling_vision_reference.py
is the FP32 reference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..checkpoint import Checkpoint
from ..config import VisionConfig
from ..ops import dense_attention, vit_fused
from ..parallel import SINGLE, Parallel, all_reduce_sum
from .vision import CHUNK, LoraShard, _f16, _f32, block_major, lora_terms

PREFIX = "model.visual."
PAD_VALUE = -1.0
"""The value of the padding pixels on the 0 to 255 scale (the reference processor's fill value)."""


def pair_order(head_dim: int) -> torch.Tensor:
    """The row order of a query or key head that puts the even values first, then the odd ones."""
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])


class InklingVisionBlock:
    """One encoder block's weights on this rank, with the layer scales folded into out_proj and c_proj."""

    def __init__(self, ckpt: Checkpoint, p: str, cfg: VisionConfig, par: Parallel, device):
        d, heads = cfg.hidden_size, cfg.num_heads
        hd = d // heads
        h0, h1 = par.span(heads)
        i0, i1 = par.span(cfg.intermediate_size, 8 if cfg.intermediate_size % 8 == 0 else 1)
        order = pair_order(hd)

        def heads_of(name: str, part: str, reorder: bool) -> torch.Tensor:
            t = ckpt.tensor(f"{p}.self_attn.{name}.{part}").float()
            t = t.view(heads, hd, -1)[h0:h1]
            return (t[:, order] if reorder else t).reshape(-1, *t.shape[2:]).squeeze(-1)

        self.heads, self.head_dim, self.dim = h1 - h0, hd, d
        q_rows = torch.cat([h * hd + order for h in range(h0, h1)])
        nq = (h1 - h0) * hd
        names = (("q_proj", True), ("k_proj", True), ("v_proj", False))
        self.qkv_w = _f16(torch.cat([heads_of(n, "weight", r) for n, r in names]), device)
        self.qkv_b = _f16(torch.cat([heads_of(n, "bias", r) for n, r in names]), device)
        ls1 = ckpt.tensor(f"{p}.ls_1.gamma").float()
        ls2 = ckpt.tensor(f"{p}.ls_2.gamma").float()
        self.out_w = _f16(ls1[:, None] * ckpt.tensor(f"{p}.self_attn.out_proj.weight").float()[:, h0 * hd : h1 * hd],
                          device)
        self.out_b = _f32(ls1 * ckpt.tensor(f"{p}.self_attn.out_proj.bias").float(), device)
        self.fc1_w = _f16(ckpt.tensor(f"{p}.mlp.c_fc.weight")[i0:i1], device)
        self.fc1_b = _f16(ckpt.tensor(f"{p}.mlp.c_fc.bias")[i0:i1], device)
        self.fc2_w = _f16(ls2[:, None] * ckpt.tensor(f"{p}.mlp.c_proj.weight").float()[:, i0:i1], device)
        self.fc2_b = _f32(ls2 * ckpt.tensor(f"{p}.mlp.c_proj.bias").float(), device)
        self.lora_shards = {"self_attn.q_proj": (q_rows, None, "qkv", 0, None),
                            "self_attn.k_proj": (q_rows, None, "qkv", nq, None),
                            "self_attn.v_proj": (torch.arange(h0 * hd, h1 * hd), None, "qkv", 2 * nq, None),
                            "self_attn.out_proj": (None, (h0 * hd, h1 * hd), "out", 0, ls1),
                            "mlp.c_fc": (torch.arange(i0, i1), None, "fc1", 0, None),
                            "mlp.c_proj": (None, (i0, i1), "fc2", 0, ls2)}
        """This rank's part of each projection for LoRA terms (InklingVisionTower.lora_modules): (output rows of the
        whole weight in the product's order, input columns, product, first column there, the folded layer scale)."""
        self.norm1 = (_f32(ckpt.tensor(f"{p}.ln_1.weight"), device), _f32(ckpt.tensor(f"{p}.ln_1.bias"), device))
        self.norm2 = (_f32(ckpt.tensor(f"{p}.ln_2.weight"), device), _f32(ckpt.tensor(f"{p}.ln_2.bias"), device))


class InklingVisionTower:
    """Inkling 2's vision tower on one rank (module notes)."""

    def __init__(self, cfg: VisionConfig, ckpt: Checkpoint, device: torch.device | str, par: Parallel = SINGLE,
                 prefix: str = PREFIX):
        if cfg.hidden_size % cfg.num_heads or (cfg.hidden_size // cfg.num_heads) % 4:
            raise ValueError("vision head size must be a multiple of 4")
        self.cfg, self.par, self.device = cfg, par, torch.device(device)
        dev = self.device
        self.eps = cfg.norm_eps
        b = f"{prefix}backbone."
        self.blocks = [InklingVisionBlock(ckpt, f"{b}layers.{i}", cfg, par, dev) for i in range(cfg.depth)]
        self.patch_w = _f16(ckpt.tensor(f"{b}embeddings.patch_embedding.weight"), dev)
        self.side = int(round(cfg.num_position_embeddings ** 0.5))
        if self.side * self.side != cfg.num_position_embeddings:
            raise ValueError("the vision position table is not square")
        self.pos_table = _f32(ckpt.tensor(f"{b}embeddings.position_embedding"), dev).view(self.side, self.side, -1)
        self.cls_row = _f32(ckpt.tensor(f"{b}embeddings.class_embedding").float()
                            + ckpt.tensor(f"{b}embeddings.cls_position_embedding").float(), dev)
        self.ln_pre = (_f32(ckpt.tensor(f"{b}ln_pre.weight"), dev), _f32(ckpt.tensor(f"{b}ln_pre.bias"), dev))
        proj_in = ckpt.tensor(f"{prefix}proj_in.weight")
        j0, j1 = par.span(proj_in.shape[0], 8 if proj_in.shape[0] % 8 == 0 else 1)
        self.proj_in = _f16(proj_in[j0:j1], dev)
        self.proj_out = _f16(ckpt.tensor(f"{prefix}proj_out.weight")[:, j0:j1], dev)
        self.proj_shards = {"proj_in": LoraShard(torch.arange(j0, j1), None, "proj_in"),
                            "proj_out": LoraShard(None, (j0, j1), "proj_out")}
        self.lora = None
        """The LoRA terms of the image that encode runs now (lora_terms), or None."""
        axis = cfg.hidden_size // cfg.num_heads // 2
        self.inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, axis, 2, dtype=torch.float32, device=dev) / axis))

    @property
    def tile(self) -> int:
        """Pixels per image token along each side."""
        return self.cfg.patch_size * self.cfg.spatial_merge_size

    def grid(self, height: int, width: int) -> tuple[int, int]:
        """(rows, columns) of image tokens of an image of height x width pixels: whole tiles, rounded up."""
        t = self.tile
        return -(-height // t), -(-width // t)

    def _taps(self, size: int) -> tuple:
        """The bilinear taps over the table side for size output positions (half-pixel centers, edges clamped)."""
        idx = torch.arange(size, dtype=torch.float32, device=self.device)
        src = ((idx + 0.5) * (self.side / size) - 0.5).clamp_min(0.0)
        lo = torch.floor(src)
        frac = src - lo
        lo = lo.long().clamp_max(self.side - 1)
        return lo, (lo + 1).clamp_max(self.side - 1), 1.0 - frac, frac

    def _positions(self, rows: torch.Tensor, cols: tuple, a: int, b: int, w: int) -> torch.Tensor:
        """The resampled position table [(b - a) * w, dim] (FP32) of the patch rows a .. b, block-major. rows: the
        table resampled over all patch rows [h, side, dim]; cols: the column taps."""
        c0, c1, cw0, cw1 = cols
        band = rows[a:b]
        grid = cw0[None, :, None] * band[:, c0] + cw1[None, :, None] * band[:, c1]
        return block_major(grid, b - a, w, self.cfg.spatial_merge_size)

    def _rotary(self, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotary cos, sin [h * w + 1, head_dim] (FP32): the patches block-major from position (1, 1), then the class
        token at (0, 0)."""
        dev, m = self.device, self.cfg.spatial_merge_size
        hp = torch.arange(1, h + 1, device=dev)[:, None].expand(h, w)
        wp = torch.arange(1, w + 1, device=dev)[None, :].expand(h, w)
        hw = block_major(torch.stack([hp, wp], dim=-1), h, w, m).float()
        hw = torch.cat([hw, hw.new_zeros(1, 2)])
        ang = torch.cat([hw[:, 1:] * self.inv_freq, hw[:, :1] * self.inv_freq], dim=-1)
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

    def lora_modules(self) -> dict[str, LoraShard]:
        """The projections that LoRA adapters' vision terms take ({name: LoraShard}): q, k, v (one product, the query
        and key rows in the loader's order), out_proj and c_proj (with their layer scales), c_fc of each block, and
        proj_in and proj_out."""
        out = {f"visual.backbone.layers.{i}.{name}": LoraShard(rows, cols, f"{product}{i}", at, scale)
               for i, blk in enumerate(self.blocks)
               for name, (rows, cols, product, at, scale) in blk.lora_shards.items()}
        return out | {f"visual.{name}": shard for name, shard in self.proj_shards.items()}

    def _terms(self, product: str, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """y plus the LoRA terms of the image that runs now (self.lora) on product (lora_terms)."""
        return lora_terms(self.lora, product, x, y) if self.lora else y

    def _block(self, blk: InklingVisionBlock, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """One encoder block on x (FP32 [n, dim], updated in place). The row-wise parts run on CHUNK rows at a time."""
        n, hd = x.shape[0], blk.head_dim
        i = self.blocks.index(blk) if self.lora else 0
        q, k, v = (torch.empty(1, blk.heads, n, hd, dtype=torch.float16, device=x.device) for _ in range(3))
        for a in range(0, n, CHUNK):
            b = min(n, a + CHUNK)
            h = F.layer_norm(x[a:b], (blk.dim,), blk.norm1[0], blk.norm1[1], self.eps).half()
            qkv = self._terms(f"qkv{i}", h, F.linear(h, blk.qkv_w, blk.qkv_b)).view(b - a, 3, blk.heads, hd)
            q[0, :, a:b] = self._rotate(qkv[:, 0], cos[a:b], sin[a:b]).transpose(0, 1)
            k[0, :, a:b] = self._rotate(qkv[:, 1], cos[a:b], sin[a:b]).transpose(0, 1)
            v[0, :, a:b] = qkv[:, 2].transpose(0, 1)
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
            xa += self._reduce(self._terms(f"out{i}", oa, torch.mm(oa, blk.out_w.T, out_dtype=torch.float32)))
            xa += blk.out_b
            h = F.layer_norm(xa, (blk.dim,), blk.norm2[0], blk.norm2[1], self.eps).half()
            h = F.gelu(self._terms(f"fc1{i}", h, F.linear(h, blk.fc1_w, blk.fc1_b)))
            xa += self._reduce(self._terms(f"fc2{i}", h, torch.mm(h, blk.fc2_w.T, out_dtype=torch.float32)))
            xa += blk.fc2_b
        return x

    def _qkv_fused(self, blk: InklingVisionBlock, h: torch.Tensor, a: int, cos: torch.Tensor, sin: torch.Tensor,
                   qkv: tuple) -> None:
        """The q, k, v rows a .. a + len(h) of blk from its normalized FP16 input h (vit_fused.rope_qkv)."""
        rows = h.shape[0]
        product = f"qkv{self.blocks.index(blk)}" if self.lora else ""
        fused = self._terms(product, h, F.linear(h, blk.qkv_w, blk.qkv_b)).view(rows, 3, blk.heads, blk.head_dim)
        vit_fused.rope_qkv(fused, cos[a : a + rows], sin[a : a + rows], *qkv, a)

    def _blocks_fused(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """All encoder blocks on x (FP32 [n, dim], updated in place) with the fused element-wise kernels
        (seventy.ops.vit_fused): each chunk's MLP of one block runs on with the next block's LayerNorm, q, k and v,
        so the residual adds, the biases and the LayerNorm after them take one pass over the rows. A block's q, k and
        v are released after its attention, before the next block's are allocated: the peak holds one set of them
        and the attention output."""
        n, eps = x.shape[0], self.eps

        def heads_of(blk: InklingVisionBlock) -> tuple:
            return tuple(torch.empty(1, blk.heads, n, blk.head_dim, dtype=torch.float16, device=x.device)
                         for _ in range(3))

        first = self.blocks[0]
        qkv = heads_of(first)
        for a in range(0, n, CHUNK):
            b = min(n, a + CHUNK)
            self._qkv_fused(first, vit_fused.residual_ln(x[a:b], None, None, first.norm1, eps), a, cos, sin, qkv)
        for i, blk in enumerate(self.blocks):
            nxt = self.blocks[i + 1] if i + 1 < len(self.blocks) else None
            q, k, v = qkv
            del qkv
            if dense_attention.fits(q):
                o = dense_attention.attention(q, k, v)
            else:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                    o = F.scaled_dot_product_attention(q, k, v)
            del q, k, v
            qkv = heads_of(nxt) if nxt is not None else None
            for a in range(0, n, CHUNK):
                b = min(n, a + CHUNK)
                xa = x[a:b]
                oa = o[0, :, a:b].transpose(0, 1).reshape(b - a, blk.heads * blk.head_dim)
                y = self._reduce(self._terms(f"out{i}", oa, torch.mm(oa, blk.out_w.T, out_dtype=torch.float32)))
                h = vit_fused.residual_ln(xa, y, blk.out_b, blk.norm2, eps)
                h = F.gelu(self._terms(f"fc1{i}", h, F.linear(h, blk.fc1_w, blk.fc1_b)))
                y = self._reduce(self._terms(f"fc2{i}", h, torch.mm(h, blk.fc2_w.T, out_dtype=torch.float32)))
                h = vit_fused.residual_ln(xa, y, blk.fc2_b, nxt.norm1 if nxt is not None else None, eps)
                if nxt is not None:
                    self._qkv_fused(nxt, h, a, cos, sin, qkv)
            del o
        return x

    def _patches(self, image: torch.Tensor, top: int, rows: int, width: int) -> torch.Tensor:
        """FP16 patches [rows * width / patch^2, patch * patch * 3] of the padded image rows top .. top + rows (image:
        uint8 [H, W, 3] on the GPU; width: the padded width), block-major, each patch's (row, column, channel)
        values, x / 127.5 - 1 with the padding at -1 on the 0 to 255 scale."""
        p, m = self.cfg.patch_size, self.cfg.spatial_merge_size
        band = torch.full((rows, width, 3), PAD_VALUE, dtype=torch.float32, device=self.device)
        real = image[top : top + rows]
        band[: real.shape[0], : real.shape[1]] = real
        band = band.mul_(1.0 / 255.0).sub_(0.5).div_(0.5)
        hh, ww = rows // p, width // p
        band = band.view(hh // m, m, p, ww // m, m, p, 3).permute(0, 3, 1, 4, 2, 5, 6)
        return band.reshape(hh * ww, p * p * 3).half()

    @torch.inference_mode()
    def encode(self, image: torch.Tensor, lora: dict | None = None) -> torch.Tensor:
        """An image (uint8 [H, W, 3], any size, not padded) to FP16 embeddings [rows * cols, out_hidden_size] in
        raster order of its 40 x 40 pixel tiles. The patch embedding and the merger run on bands of about CHUNK
        patches (whole tiles), so only the FP32 residual stream x grows with the whole image. lora: the LoRA terms of
        the request's adapters (seventy.model.vision.lora_terms), or None."""
        self.lora = lora
        try:
            return self._encode(image)
        finally:
            self.lora = None

    def _encode(self, image: torch.Tensor) -> torch.Tensor:
        """encode with the terms of self.lora."""
        c = self.cfg
        p, m, d = c.patch_size, c.spatial_merge_size, c.hidden_size
        if image.dtype != torch.uint8 or image.dim() != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 1:
            raise ValueError("the image must be uint8 [height, width, 3]")
        image = image.to(self.device, non_blocking=True)
        rows, cols = self.grid(image.shape[0], image.shape[1])
        h, w = rows * m, cols * m
        n = h * w
        x = torch.empty(n + 1, d, dtype=torch.float32, device=self.device)
        row_table = self._taps(h)
        r0, r1, rw0, rw1 = row_table
        table_rows = rw0[:, None, None] * self.pos_table[r0] + rw1[:, None, None] * self.pos_table[r1]
        col_taps = self._taps(w)
        band = max(m, CHUNK // w // m * m)
        for a in range(0, h, band):
            b = min(h, a + band)
            xa = x[a * w : b * w]
            patches = self._patches(image, a * p, (b - a) * p, w * p)
            torch.mm(patches, self.patch_w.T, out_dtype=torch.float32, out=xa)
            xa += self._positions(table_rows, col_taps, a, b, w)
        del table_rows, image, patches, row_table, r0, r1, rw0, rw1, col_taps
        x[n] = self.cls_row
        for a in range(0, n + 1, CHUNK):
            b = min(n + 1, a + CHUNK)
            x[a:b] = F.layer_norm(x[a:b], (d,), self.ln_pre[0], self.ln_pre[1], self.eps)
        cos, sin = self._rotary(h, w)
        if vit_fused.enabled(x):
            x = self._blocks_fused(x, cos, sin)
        else:
            for blk in self.blocks:
                x = self._block(blk, x, cos, sin)
        del cos, sin
        tokens = rows * cols
        out = torch.empty(tokens, c.out_hidden_size, dtype=torch.float16, device=self.device)
        step = max(1, CHUNK // (m * m))
        for a in range(0, tokens, step):
            b = min(tokens, a + step)
            y = x[a * m * m : b * m * m].half().view(b - a, m * m * d)
            y = F.gelu(self._terms("proj_in", y, F.linear(y, self.proj_in)))
            out[a:b] = self._reduce(self._terms("proj_out", y, torch.mm(y, self.proj_out.T, out_dtype=torch.float32)))
        return out
