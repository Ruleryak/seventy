"""DSpark drafter (Qwen3DSparkModel checkpoints, for example openbmb/MiniCPM5-15B-A2.5B-DSpark): a block of drafts in
one parallel pass, then a sequential Markov head that makes each draft depend on the one before it. It shares the
target's embeddings and LM head. The method is DeepSeek's DSpark (arXiv 2607.05147); the layout follows the
reference code of DeepSpec (github.com/deepseek-ai/DeepSpec, MIT, deepspec/modeling/dspark/qwen3/modeling.py,
markov_head.py and eval/dspark/draft_ops.py).

Context: as with DFlash2 (seventy/model/dflash2.py). For every token the target has processed, the target's residual
streams after its target layers are concatenated, projected by fc and normalized (hidden_norm). The key and value
projections of each drafter layer turn that into the layer's keys (normalized, rotated at the token's position) and
values. They live in a ring of R positions per state slot. The checkpoint's layers attend to the whole context; the
ring keeps the last W positions (W: memory.dspark_window(), default 4096), so the drafter sees the last W tokens.

Block: N query rows [anchor, mask x (N - 1)] at positions P .. P + N - 1 (N: block_size of the checkpoint). The
anchor is the newest token (sampled by the target, not yet processed by it); the masks are the embedding of
mask_token_id. Every row predicts the token after it, so row i gives draft i at position P + i + 1, and the verify
step checks N + 1 rows (cfg.block). Each layer is a Qwen3 decoder layer: RMS norm, attention (q and k RMS norm per
head, RoPE) over the context in the window and the whole block, with no causal mask in the block, RMS norm, SwiGLU
MLP. A final RMS norm and the target's LM head give the base logits U_i.

Markov head (vanilla, rank r): draft i is drawn from softmax((U_i + B_i) / T), B_i(v) = W2[v] . W1[x_{i-1}], where
x_{-1} is the anchor and x_{i-1} the draft at i - 1. Here the draw is over the top C tokens of U_i (C: top_k), as
vLLM's dspark_draft_topk does (kernels.dspark_walk: every edge score of a step in parallel, then the walk).
The restricted distribution is the draft probability q of rejection sampling, so the target's output distribution
is unchanged.

Confidence head: c_i = sigmoid(w . [h_i; W1[x_{i-1}]] + b) estimates the chance that draft i is accepted when draft
i - 1 is. propose() returns it with the drafts (Draft.confidence); the speculative graphs use it to choose how many
drafts the next step verifies (seventy/engine/spec_graphs.py).

Numerics and tensor parallel: as DFlash2. The residual stream stays in FP32, the tensor cores see FP16 inputs with
FP32 outputs, and the layer weights and fc are FP8 E4M3 with one scale per output row (SEVENTY_DRAFTER_FP8=0 keeps
them FP16). The candidates come from a copy of the target's LM head shard: FP8 by default, NVFP4 or the target's own
head with SEVENTY_DSPARK_HEAD=nvfp4 or fp16. The layers split by heads and the MLP by its inner size.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..checkpoint import Checkpoint
from ..memory import dspark_window
from ..ops import reference as R
from ..parallel import MLP_ALIGN, SINGLE, Parallel
from ..upload import to_device
from .dflash2 import Draft, Drafter, walk_on_kernel
from .layers import _to_dtype

ARCHITECTURES = ("Qwen3DSparkModel",)
TOP_K = 32


def is_dspark(path: str | Path) -> bool:
    """Whether the folder holds a DSpark drafter checkpoint (config.json with a DSpark architecture, or a DSpark GGUF
    file: seventy/gguf_drafter.py)."""
    from ..memory import drafter_config

    try:
        raw = drafter_config(path)
    except (OSError, ValueError, KeyError) as e:
        raise ValueError(f"the drafter configuration of {path} cannot be read ({type(e).__name__}: {e})") from None
    return any(a in ARCHITECTURES for a in raw.get("architectures") or [])


@dataclass(frozen=True)
class DSparkConfig:
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    layers: int
    eps: float
    rope_theta: float
    window: int
    query: int
    mask_token: int
    markov_rank: int
    top_k: int
    target_layers: tuple[int, ...]
    vocab: int
    confidence: bool

    @staticmethod
    def load(path: str | Path) -> "DSparkConfig":
        from ..memory import drafter_config

        raw = drafter_config(path)
        if not any(a in ARCHITECTURES for a in raw.get("architectures") or []):
            raise ValueError(f"{path} is not a DSpark drafter (architectures {raw.get('architectures')})")
        if str(raw.get("markov_head_type", "vanilla")).lower() != "vanilla":
            raise ValueError(f"{path}: only the vanilla Markov head is supported, not {raw['markov_head_type']}")
        if int(raw.get("markov_rank", 0)) <= 0:
            raise ValueError(f"{path} has no Markov head (markov_rank {raw.get('markov_rank')})")
        if not raw.get("sample_from_anchor", True):
            raise ValueError(f"{path}: only the anchor-first block layout is supported")
        if any(t != "full_attention" for t in raw.get("layer_types") or []):
            raise ValueError(f"{path}: only full-attention drafter layers are supported")
        if (raw.get("draft_vocab_size") or raw["vocab_size"]) != raw["vocab_size"]:
            raise ValueError(f"{path}: a reduced draft vocabulary is not supported")
        rope = raw.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"{path}: only the default rotary embedding is supported")
        window = dspark_window()
        top_k = int(os.environ.get("SEVENTY_DSPARK_TOP_K", TOP_K))
        return DSparkConfig(
            hidden=raw["hidden_size"], heads=raw["num_attention_heads"], kv_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"],
            intermediate=raw["intermediate_size"], layers=raw["num_hidden_layers"], eps=raw["rms_norm_eps"],
            rope_theta=float(rope.get("rope_theta", raw.get("rope_theta", 1e6))), window=window,
            query=int(raw["block_size"]), mask_token=int(raw["mask_token_id"]),
            markov_rank=int(raw["markov_rank"]), top_k=top_k,
            target_layers=tuple(int(x) for x in raw["target_layer_ids"]), vocab=int(raw["vocab_size"]),
            confidence=bool(raw.get("enable_confidence_head", False)),
        )

    @property
    def block(self) -> int:
        """Rows of a verify step: the anchor and the query drafts."""
        return self.query + 1

    @property
    def ring(self) -> int:
        return -(-(self.window + self.query) // 16) * 16


class DSparkLayer:
    def __init__(self, cfg: DSparkConfig, ckpt: Checkpoint, i: int, par: Parallel, dtype, device):
        p = f"layers.{i}"
        d = cfg.head_dim
        split = par.heads(cfg.heads, cfg.kv_heads).narrow()
        (h0, h1), (k0, k1), (o0, o1) = split.heads, split.kv, split.own
        self.heads, self.kv = h1 - h0, k1 - k0
        self.own = split.local_own if split.partial else None

        def w(name, rows=None, cols=None):
            return to_device(_to_dtype(ckpt.dense_part(f"{p}.{name}.weight", rows=rows, cols=cols), dtype), device)

        self.q = w("self_attn.q_proj", rows=(h0 * d, h1 * d))
        rows = (k0 * d, k1 * d)
        self.kv_w = torch.cat((w("self_attn.k_proj", rows=rows), w("self_attn.v_proj", rows=rows)))
        self.o = w("self_attn.o_proj", cols=(o0 * d, o1 * d))
        i0, i1 = par.span(cfg.intermediate, MLP_ALIGN)
        self.gate_up = torch.cat((w("mlp.gate_proj", rows=(i0, i1)), w("mlp.up_proj", rows=(i0, i1))))
        self.down = w("mlp.down_proj", cols=(i0, i1))
        norm = lambda name: ckpt.tensor(f"{p}.{name}.weight").float().to(device)
        self.input_norm, self.post_norm = norm("input_layernorm"), norm("post_attention_layernorm")
        self.q_norm, self.k_norm = norm("self_attn.q_norm"), norm("self_attn.k_norm")


class DSparkDrafter:
    """The DSpark drafter with the interface of the DFlash2 Drafter (write_context, propose, draft and the per-slot
    rings), so the engine and the speculative CUDA graphs run it the same way."""

    method = "DSpark"
    """The drafter method that /info reports (draft_method)."""

    def __init__(self, path: str | Path, target, device, dtype=torch.float16, par: Parallel = SINGLE,
                 num_slots: int = 1):
        self.cfg = cfg = DSparkConfig.load(path)
        self.target, self.par, self.device, self.dtype = target, par, torch.device(device), dtype
        if getattr(target.cfg, "exp", None) is not None:
            target.tap = True
        self.fp8 = (self.device.type == "cuda" and dtype == torch.float16
                    and os.environ.get("SEVENTY_DRAFTER_FP8", "1") != "0")
        with Checkpoint(path) as ckpt:
            fc = ckpt.tensor("fc.weight")
            f0, f1 = par.span(fc.shape[1], 64) if fc.shape[1] % 64 == 0 else (0, fc.shape[1])
            if par.size == 1 or (f1 - f0) % 64 or os.environ.get("SEVENTY_DRAFTER_FC_SPLIT", "1") == "0":
                f0, f1 = 0, fc.shape[1]
            self.fc_cols = (f0, f1)
            self.fc = to_device(_to_dtype(fc[:, f0:f1].contiguous(), dtype), device)
            del fc
            self.hidden_norm = ckpt.tensor("hidden_norm.weight").float().to(device)
            self.norm = ckpt.tensor("norm.weight").float().to(device)
            self.layers = [DSparkLayer(cfg, ckpt, i, par, dtype, device) for i in range(cfg.layers)]
            self.w1 = to_device(_to_dtype(ckpt.tensor("markov_head.markov_w1.weight"), dtype), device)
            self.w2 = to_device(_to_dtype(ckpt.tensor("markov_head.markov_w2.weight"), dtype), device)
            self.conf_w = self.conf_b = None
            if cfg.confidence and "confidence_head.proj.weight" in ckpt:
                self.conf_w = ckpt.tensor("confidence_head.proj.weight").float().reshape(-1).to(device)
                self.conf_b = ckpt.tensor("confidence_head.proj.bias").float().reshape(-1).to(device)
        if self.w1.shape[0] < target.cfg.vocab_size or self.w2.shape[0] < target.cfg.vocab_size:
            raise ValueError(f"{path}: the Markov head has {self.w1.shape[0]} rows, the target's vocabulary "
                             f"{target.cfg.vocab_size}")
        self.kv_all = torch.cat([layer.kv_w for layer in self.layers])
        self.cand_head = None
        self.fused = (self.device.type == "cuda" and dtype == torch.float16 and cfg.head_dim == 128
                      and os.environ.get("SEVENTY_DRAFTER_FUSED", "1") != "0")
        if self.device.type == "cuda" and dtype == torch.float16:
            self._pack_weights()
        self.k_ring = self.v_ring = None
        if num_slots:
            self.allocate(num_slots)
        half = cfg.head_dim // 2
        self.inv_freq = (1.0 / (cfg.rope_theta ** (torch.arange(0, half, dtype=torch.float64) * 2 / cfg.head_dim))
                         ).float().to(device)

    def _pack_weights(self) -> None:
        """Pack the weights for the small-batch GEMM: FP8 with self.fp8, else FP16; q, k and v in one weight with
        the fused kernels; an FP8 copy of the target's LM head shard for the candidates."""
        from ..ops.kernels import DenseWeight, DenseWeightFP8

        pack = DenseWeightFP8 if self.fp8 else DenseWeight
        for layer in self.layers:
            if self.fused:
                layer.q_cols = layer.q.shape[0]
                layer.qkv = pack(torch.cat((layer.q, layer.kv_w)))
                layer.q = layer.kv_w = None
            for name in ("q", "kv_w", "o", "gate_up", "down"):
                if getattr(layer, name) is not None:
                    setattr(layer, name, pack(getattr(layer, name)))
        self.fc, self.kv_all = pack(self.fc), pack(self.kv_all)
        self.cand_head = self._candidate_head(os.environ.get("SEVENTY_DSPARK_HEAD", "fp8" if self.fp8 else "fp16"))
        torch.cuda.empty_cache()

    def _candidate_head(self, kind: str):
        """The copy of the target's LM head shard that picks the candidates: "fp8" (FP8 E4M3, one scale per row),
        "nvfp4" (the target's NVFP4 head, or an NVFP4 copy of its FP16 head) or "fp16" (None: the target's head)."""
        from ..nvfp4 import GemmWeight
        from ..ops.kernels import DenseWeight, DenseWeightFP8

        head = self.target.lm_head_packed
        if kind == "nvfp4" and isinstance(head, GemmWeight):
            return head
        if kind == "nvfp4" and isinstance(head, DenseWeight):
            from .mtp import _nvfp4_head

            return _nvfp4_head(head)
        if kind == "fp8" and isinstance(head, DenseWeight):
            return DenseWeightFP8.from_dense(head)
        if kind not in ("fp8", "nvfp4", "fp16"):
            raise ValueError(f"SEVENTY_DSPARK_HEAD is fp8, nvfp4 or fp16, not {kind!r}")
        return None

    def ring_bytes_per_slot(self) -> int:
        cfg = self.cfg
        return 2 * cfg.layers * cfg.ring * self.layers[0].kv * cfg.head_dim * torch.finfo(self.dtype).bits // 8

    def allocate(self, num_slots: int) -> None:
        """The context rings for num_slots state slots (plus the scratch slot)."""
        cfg = self.cfg
        shape = (cfg.layers, num_slots + 1, cfg.ring, self.layers[0].kv, cfg.head_dim)
        self.k_ring = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.v_ring = torch.zeros(shape, dtype=self.dtype, device=self.device)

    def release_slots(self) -> None:
        """Free the context rings (before the KV cache is made again at another size)."""
        self.k_ring = self.v_ring = None

    def slot_tensors(self) -> list[tuple[torch.Tensor, int]]:
        """(tensor, dimension of the slot index) of the per-slot context rings (ModelCache.slot_tensors)."""
        return [(self.k_ring, 1), (self.v_ring, 1)]

    def copy_slot(self, src: int, dst: int) -> None:
        self.k_ring[:, dst].copy_(self.k_ring[:, src])
        self.v_ring[:, dst].copy_(self.v_ring[:, src])

    def _rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ang = positions.float()[:, None] * self.inv_freq
        return torch.cos(ang), torch.sin(ang)

    def _norm(self, x, weight, residual=None):
        """RMS norm in FP32; returns (normalized FP16, new FP32 residual or None)."""
        if self.fused:
            from ..ops import kernels

            return kernels.drafter_norm(x, weight, self.cfg.eps, residual)
        s = x.float() if residual is None else residual + x.float()
        out = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + self.cfg.eps) * weight
        return out.to(self.dtype), (None if residual is None else s)

    _mm = staticmethod(Drafter._mm)
    _mm_scaled = Drafter._mm_scaled
    _owned = Drafter._owned

    def _candidates(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Global top-k (base logits, token ids) of the target's LM head (or its candidate copy) for rows of h."""
        k = self.cfg.top_k
        if self.cand_head is not None:
            logits = self.target.head(h, self.cand_head)
        elif self.target.lm_head_packed is not None:
            logits = self.target.head(h)
        else:
            logits = h.float() @ self.target.lm_head.float().T
        if not logits.is_cuda or k > 64 or logits.dtype != torch.float32:
            values, ids = torch.topk(logits.float(), k, dim=-1)
            ids = ids + self.target.vocab_span[0]
            if self.par.size > 1:
                vs, ks = self.par.all_gather(values), self.par.all_gather(ids)
                values, sel = torch.topk(torch.cat(vs, -1), k, dim=-1)
                ids = torch.cat(ks, -1).gather(-1, sel)
            return values, ids
        from ..ops import kernels

        values, ids = kernels.topk(logits.contiguous(), k, id_offset=self.target.vocab_span[0])
        if self.par.size > 1:
            parts = self.par.all_gather(torch.cat((values, ids.view(torch.float32)), dim=-1))
            values, ids = kernels.topk(torch.cat([p[:, :k] for p in parts], dim=-1), k,
                                       ids=torch.cat([p[:, k:].view(torch.int32) for p in parts], dim=-1))
        return values, ids.long()

    def write_context(self, features: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor) -> None:
        """features: [N, layers * hidden] (the target's residual stream after its target layers, concatenated);
        positions and slots: [N]. Writes the keys and values of every drafter layer to the ring."""
        if features.shape[0] == 0:
            return
        cfg = self.cfg
        f0, f1 = self.fc_cols
        if f1 - f0 == features.shape[1]:
            proj = self._mm(features.to(self.dtype), self.fc)
        else:
            proj = self.par.all_reduce(self._mm(features[:, f0:f1].to(self.dtype).contiguous(), self.fc))
        ctx = self._norm(proj, self.hidden_norm)[0]
        kv = self.layers[0].kv
        d = cfg.head_dim
        if self.fused:
            from ..ops import kernels

            flat = self._mm(ctx, self.kv_all)
            width = 2 * kv * d
            for li, layer in enumerate(self.layers):
                kernels.drafter_qk(None, flat[:, li * width : (li + 1) * width], None, layer.k_norm, positions, slots,
                                   self.inv_freq, self.k_ring[li], self.v_ring[li], 0, kv, cfg.eps)
            return
        allkv = self._mm(ctx, self.kv_all).view(-1, cfg.layers, 2, kv, d)
        cos, sin = self._rope(positions)
        idx = positions % cfg.ring
        for li, layer in enumerate(self.layers):
            k = self._norm(allkv[:, li, 0].reshape(-1, d), layer.k_norm)[0].view(-1, kv, d)
            self.k_ring[li, slots, idx] = R.apply_rotary(k, cos, sin)
            self.v_ring[li, slots, idx] = allkv[:, li, 1].to(self.dtype)

    def _attention(self, layer: DSparkLayer, li: int, h: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor,
                   starts: torch.Tensor) -> torch.Tensor:
        """Attention of the block rows h [B * N, hidden] over the context in the window and the whole block."""
        cfg = self.cfg
        b = slots.numel()
        n, d = cfg.query, cfg.head_dim
        if self.fused:
            from ..ops import kernels

            qkv = self._mm(h, layer.qkv)
            q16 = kernels.drafter_qk(qkv[:, : layer.q_cols], qkv[:, layer.q_cols :], layer.q_norm, layer.k_norm,
                                     positions, slots.repeat_interleave(n), self.inv_freq, self.k_ring[li],
                                     self.v_ring[li], layer.heads, layer.kv, cfg.eps)
            o = kernels.drafter_attention(q16, self.k_ring[li], self.v_ring[li], slots, starts, n, cfg.window,
                                          1.0 / math.sqrt(d))
            return self.par.all_reduce(self._mm(self._owned(layer, o), layer.o))
        q = self._mm(h, layer.q).view(-1, layer.heads, d)
        kv = self._mm(h, layer.kv_w).view(-1, 2, layer.kv, d)
        q = self._norm(q.reshape(-1, d), layer.q_norm)[0].view(-1, layer.heads, d)
        k = self._norm(kv[:, 0].reshape(-1, d), layer.k_norm)[0].view(-1, layer.kv, d)
        cos, sin = self._rope(positions)
        q, k = R.apply_rotary(q, cos, sin), R.apply_rotary(k, cos, sin)
        ring_slots = slots.repeat_interleave(n)
        self.k_ring[li, ring_slots, positions % cfg.ring] = k
        self.v_ring[li, ring_slots, positions % cfg.ring] = kv[:, 1].to(self.dtype)
        keys = self.k_ring[li, slots].float()
        vals = self.v_ring[li, slots].float()
        ring = torch.arange(cfg.ring, device=h.device)
        last = starts[:, None] + n - 1
        kpos = last - ((last - ring[None, :]) % cfg.ring)
        qpos = positions.view(b, n)
        visible = (kpos[:, None, :] >= 0) & (kpos[:, None, :] >= qpos[:, :, None] - (cfg.window - 1))
        rep = layer.heads // layer.kv
        qq = q.float().view(b, n, layer.kv, rep, d)
        scores = torch.einsum("btgrd,bsgd->bgrts", qq, keys) / math.sqrt(d)
        scores = scores.masked_fill(~visible[:, None, None], float("-inf"))
        o = torch.einsum("bgrts,bsgd->btgrd", torch.softmax(scores, dim=-1), vals)
        o = o.reshape(b * n, layer.heads * d)
        return self.par.all_reduce(self._mm_scaled(self._owned(layer, o), layer.o))

    def hidden(self, anchors: torch.Tensor, starts: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Final hidden states [B * N, hidden] of the blocks [anchor, mask ...] at positions start .. start + N - 1.
        Row i of a block predicts the token at start + i + 1."""
        cfg = self.cfg
        b, n = anchors.numel(), cfg.query
        ids = torch.full((b, n), cfg.mask_token, dtype=torch.long, device=anchors.device)
        ids[:, 0] = anchors
        positions = (starts[:, None] + torch.arange(n, device=anchors.device)).reshape(-1)
        x = self.target.embed_tokens(ids.reshape(-1)).float()
        residual = None
        for li, layer in enumerate(self.layers):
            if residual is None:
                h, residual = self._norm(x, layer.input_norm)[0], x
            else:
                h, residual = self._norm(x, layer.input_norm, residual)
            a = self._attention(layer, li, h, positions, slots, starts)
            h, residual = self._norm(a, layer.post_norm, residual)
            gu = self._mm(h, layer.gate_up)
            if self.fused:
                from ..ops import kernels

                p16, sc = kernels.silu_mul_scale(gu)
                m = self._mm(p16, layer.down, row_scale=sc)
            else:
                gate, up = gu.chunk(2, dim=-1)
                m = self._mm_scaled(F.silu(gate) * up, layer.down)
            x = self.par.all_reduce(m)
        return self._norm(x, self.norm, residual)[0]

    def walk(self, anchors: torch.Tensor, values: torch.Tensor, ids: torch.Tensor, temps: torch.Tensor,
             gumbel: torch.Tensor | None) -> Draft:
        """The Markov chain over the candidates on the device. values, ids: [B, N, C] the base logits of the top C
        tokens of each row and their ids; gumbel: [B, N, C] noise (or None: greedy)."""
        b, n, kk = ids.shape
        rank = self.w1.shape[1]
        if ids.is_cuda and walk_on_kernel("DSpark", kk, self.w1.dtype, rank, 2, 256):
            from ..ops import kernels

            tokens, probs = kernels.dspark_walk(anchors, values, ids, self.w1, self.w2, temps, gumbel)
            return Draft(tokens=tokens, probs=probs, candidates=ids)
        rows = torch.arange(b, device=ids.device)
        greedy = temps == 0
        safe_t = torch.where(greedy, torch.ones_like(temps), temps)
        prev = anchors.view(b).long()
        tokens, probs = [], []
        for step in range(n):
            bias = torch.einsum("br,bcr->bc", self.w1[prev].float(), self.w2[ids[:, step]].float())
            scaled = (values[:, step].float() + bias) / safe_t[:, None]
            noisy = scaled if gumbel is None else torch.where(greedy[:, None], scaled, scaled + gumbel[:, step])
            choice = noisy.argmax(-1)
            p = torch.where(greedy[:, None], F.one_hot(choice, kk).float(), torch.softmax(scaled, dim=-1))
            prev = ids[rows, step, choice]
            tokens.append(prev)
            probs.append(p)
        return Draft(tokens=torch.stack(tokens, 1), probs=torch.stack(probs, 1), candidates=ids)

    def propose(self, anchors: torch.Tensor, starts: torch.Tensor, slots: torch.Tensor, temps: torch.Tensor,
                gumbel: torch.Tensor | None) -> Draft:
        """N drafts of each sequence on the device (CUDA-graph safe): the block pass from the anchor at position
        start, the candidates and the Markov walk. gumbel: [B, N, C] noise for the sampled rows, a function of the
        candidate ids [B, N, C] that gives it (seventy.engine.noise.draft_noise), or None."""
        b, n = anchors.numel(), self.cfg.query
        h = self.hidden(anchors, starts, slots)
        values, ids = self._candidates(h)
        ids = ids.view(b, n, -1)
        d = self.walk(anchors, values.view(b, n, -1), ids, temps, gumbel(ids) if callable(gumbel) else gumbel)
        if self.conf_w is not None:
            prev = torch.cat((anchors.view(b, 1).long(), d.tokens[:, :-1]), dim=1)
            d.confidence = self.confidence(h, prev).view(b, n)
        return d

    def draft(self, anchors: torch.Tensor, starts: torch.Tensor, slots: torch.Tensor, temperatures: list[float],
              generators: list) -> Draft:
        """N drafts per sequence outside the CUDA graphs: sampled rows draw their Gumbel noise from their request's
        generator."""
        b, n, kk = anchors.numel(), self.cfg.query, self.cfg.top_k
        temps = torch.tensor([max(t, 0.0) for t in temperatures], dtype=torch.float32, device=anchors.device)
        gumbel = None
        if any(t > 0 for t in temperatures):
            noise = torch.zeros(b, n, kk)
            for i, t in enumerate(temperatures):
                if t > 0:
                    u = torch.rand(n, kk, generator=generators[i]).clamp(1e-20, 1.0)
                    noise[i] = -torch.log(-torch.log(u))
            gumbel = noise.to(anchors.device)
        return self.propose(anchors, starts, slots, temps, gumbel)

    def confidence(self, h: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor | None:
        """The confidence head: sigmoid(w . [h; W1[prev]] + b) for rows h [rows, hidden] and the token before each
        row's draft (the anchor, then the drafts), or None without the head."""
        if self.conf_w is None:
            return None
        hidden = self.cfg.hidden
        logit = h.float() @ self.conf_w[:hidden] + self.w1[prev_tokens.reshape(-1)].float() @ self.conf_w[hidden:]
        return torch.sigmoid(logit + self.conf_b)
