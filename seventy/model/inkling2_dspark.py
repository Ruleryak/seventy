"""The DSpark drafter of Inkling 2 models: mtp.safetensors beside the model (mtp_config in config.json), for example
in thinkingmachines/Inkling-2-Mini, or llama.cpp's GGUF file of it beside a GGUF model (unsloth's
dspark-Inkling-2-Mini-*.gguf, seventy/gguf_drafter.py InklingDraftGGUF: the same weights; in the mainline layout the
folded Markov head comes from the file, computed with the original model's head, and in unsloth's layout the drafter
folds hidden_out with the target's head, as from mtp.safetensors). Ported from Mistral's vLLM fork (Apache-2.0,
vllm/models/inkling2/nvidia/dspark.py, vllm/models/inkling2/speculator.py and nvidia/ops/dspark.py); the method is
DeepSeek's DSpark (arXiv 2607.05147).

Target features: for every token that the target processes, the partial block sums at the inputs of the layer visits
5, 23 and 41 and the final-normed hidden state (target_layer_ids 5, 23, 41, 48; Inkling2TextModel.forward captures
them). Drafter layer l reads the mix RMSNorm(sum_j alpha_lj F_j) with alpha_l = softmax(fuse_weight[l]) and the
layer's dflare_norm weight; its context projections turn the mix into keys (k_norm_ctx per head, then RoPE at the
token's position) and values, kept in a ring of positions per state slot. The last row of fuse_weight mixes the
features of the newest processed token into f_rnn, the context of the Markov head.

Draft pass: a block of `block` rows [anchor, mask x (block - 1)] at positions P .. P + block - 1: the anchor's row is
the target's normed embedding, the masks are mask_embed. Each of the 3 layers is a decoder layer: RMS norm; q, k and v
of the block rows (q_norm and k_norm per head, RoPE); every block row attends to the context keys before the block
(the local layers 0 and 2 see the last `window` positions) and to all block rows; output projection; residual; RMS
norm; SwiGLU MLP; residual. The final RMS norm and the target's output head give the base logits U_i of the mask rows
i = 1 .. block - 1, which predict the tokens at their own positions.

Markov head (rnn_hidden, rank r): with the state s (zero at the start) and x_0 the anchor, step i computes
raw = rnn_proj [s; W1[x_{i-1}]; h_i; f_rnn] + b, s = sigmoid(raw_g) s + (1 - sigmoid(raw_g)) tanh(raw_c) and the bias
B_i = head(hidden_out(tanh(raw_o))). Draft i is drawn from softmax(softcap(U_i + B_i) / T). Here the draw is over the
top_k tokens of softcap(U_i + B_i) over the whole vocabulary (CANDIDATES markov; the restricted softmax is the draft
probability q of rejection sampling, so the output distribution is unchanged); the bias of a token is its row of head x
hidden_out (folded at load) times the latent.

Rings: one per drafter layer, of `ring` positions per slot (position p at row p % ring); the local layers read the
last `window` positions, the global layer 1 the last ring - block positions (GLOBAL_WINDOW 4,096 by default; the
verify step keeps the output exact with any window). Mistral's vLLM fork lets the global layer read the whole context.
Teacher-forced on real target features (Inkling 2 Mini, greedy replies of 256 tokens to prompts of 18,030 and 45,530
tokens, 120 anchors each, 7 drafts), the whole context gives 5.43 and 4.53 accepted drafts per verify step, the last
4,104 positions 5.25 and 4.67 (the difference changes sign), and a whole-context ring takes 4 KiB per position
and slot. The Markov head context f_rnn of each processed position goes to a ring of F_RING positions
per slot; a draft from the anchor at position P reads the one of position P - 1 (the newest accepted token, also
after a verify step whose later rows were rejected).

Tensor parallel: every rank runs the whole drafter on the same inputs. The base logits come from each rank's part of
the target head; an all-gather of each part's top_k candidates gives the same top_k on every rank, and the folded
Markov head (fold_w, fold_b) covers the whole vocabulary on every rank.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..parallel import SINGLE, Parallel
from ..upload import to_device
from .dflash2 import Draft
from .layers import _to_dtype

MTP_FILE = "mtp.safetensors"
TOP_K = 32
GLOBAL_WINDOW = int(os.environ.get("SEVENTY_INKLING_DRAFT_WINDOW", "4096"))
"""Context positions that the drafter's global layer reads (its ring)."""
CANDIDATES = os.environ.get("SEVENTY_DSPARK_CANDIDATES", "markov")
"""The draft candidates of each Markov step: markov (default), the top_k tokens of softcap(U_i + B_i) over the whole
vocabulary (the reference's draft distribution, cut to its top_k); base, the top_k tokens of the base logits U_i (each
gets its bias B_i: a token that B_i lifts from outside them is never drafted). One GPU, Inkling 2 Mini, 7 drafts, every
step verifies, 20 GSM8K problems at temperature 1 (the method of the incoai/Inkling-2-Mini-DFlash2 card): 3.51
tokens per verify step with markov (the card's DSpark number: 3.52), 2.92 with base."""
F_RING = 128
"""Positions of the Markov head context f_rnn kept per state slot (row p % F_RING): more than the rows of a verify
step, so that the newest accepted position is there when the drafts start."""


@dataclass(frozen=True)
class Inkling2DraftConfig:
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    layers: int
    eps: float
    rope_theta: float
    local_layers: tuple[int, ...]
    local_window: int
    pass_rows: int
    markov_rank: int
    target_layers: tuple[int, ...]
    softcap: float
    top_k: int
    ring: int
    drafts: int = 0
    """Drafts per step (the engine verifies drafts + 1 rows); 0: block - 1, all that one pass gives."""

    @staticmethod
    def load(path: str | Path, drafts: int = 0) -> "Inkling2DraftConfig":
        raw = json.loads((Path(path) / "config.json").read_text())
        m = raw.get("mtp_config")
        if not m:
            raise ValueError(f"{path} has no mtp_config")
        from ..config import RequiredKeys

        need = RequiredKeys(m, f"{path}: config.json mtp_config")
        head = m.get("markov_head_type")
        if head is None:
            need.missing.append("markov_head_type")
        elif head != "rnn_hidden":
            raise ValueError(f"{path}: only the rnn_hidden Markov head is supported, not {head}")
        text = raw.get("text_config", raw)
        if "final_logit_softcapping" not in text:
            need.missing.append("final_logit_softcapping (text_config)")
        block = need("block_size")
        window = need("sliding_window_size")
        cfg = Inkling2DraftConfig(
            hidden=need("hidden_size"), heads=need("num_attention_heads"), kv_heads=need("num_key_value_heads"),
            head_dim=need("head_dim"), intermediate=need("intermediate_size"),
            layers=need("num_hidden_layers"), eps=need("rms_norm_eps", kind=float),
            rope_theta=need("rope_theta", kind=float),
            local_layers=need("local_layer_ids", kind=lambda v: tuple(int(i) for i in v)),
            local_window=window, pass_rows=block,
            markov_rank=need("markov_rank"),
            target_layers=need("target_layer_ids", kind=lambda v: tuple(int(i) for i in v)),
            softcap=float(text.get("final_logit_softcapping") or 0.0),
            top_k=int(os.environ.get("SEVENTY_DSPARK_TOP_K", TOP_K)),
            ring=-(-(max(GLOBAL_WINDOW, window) + block) // 16) * 16,
            drafts=max(0, min(int(drafts), block - 1)))
        need.check()
        return cfg

    @property
    def block(self) -> int:
        """Rows of a verify step: the anchor and the drafts (the engine's name)."""
        return (self.drafts or self.pass_rows - 1) + 1

    @property
    def window(self) -> int:
        """Context positions before the anchor that the engine writes to the rings (the longest any layer reads)."""
        return self.ring - self.pass_rows


def _rms(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return y * weight if weight is not None else y


class DraftLayer:
    """The weights of one drafter layer (ckpt: an object with tensor(name), the mtp.safetensors file)."""

    def __init__(self, cfg: Inkling2DraftConfig, ckpt, i: int, dtype, device):
        p = f"layers.{i}"

        def w(name):
            return to_device(_to_dtype(ckpt.tensor(f"{p}.{name}.weight"), dtype), device)

        def norm(name):
            return ckpt.tensor(f"{p}.{name}.weight").float().to(device)

        self.local = i in cfg.local_layers
        self.qkv = torch.cat((w("self_attn.q_proj"), w("self_attn.k_proj"), w("self_attn.v_proj")))
        self.kv_ctx = torch.cat((w("self_attn.k_proj_ctx"), w("self_attn.v_proj_ctx")))
        self.o = w("self_attn.o_proj")
        self.gate_up = torch.cat((w("mlp.gate_proj"), w("mlp.up_proj")))
        self.down = w("mlp.down_proj")
        self.input_norm, self.post_norm = norm("input_layernorm"), norm("post_attention_layernorm")
        self.dflare_norm = norm("dflare_norm")
        self.q_norm, self.k_norm = norm("self_attn.q_norm"), norm("self_attn.k_norm")
        self.k_norm_ctx = norm("self_attn.k_norm_ctx")


class Inkling2Drafter:
    """The DSpark drafter (module docstring), with the interface of seventy/model/dflash2.py's Drafter for the
    engine: write_context, draft, the per-slot rings."""

    method = "DSpark"
    """The drafter method that /info reports (draft_method)."""

    def __init__(self, path: str | Path, target, device, dtype=torch.float16, par: Parallel = SINGLE,
                 num_slots: int = 1, drafts: int = 0):
        self.cfg = cfg = Inkling2DraftConfig.load(path, drafts)
        self.target, self.par, self.device, self.dtype = target, par, torch.device(device), dtype
        file = Path(path) / MTP_FILE
        if file.is_file():
            from safetensors import safe_open

            class _File:
                def __init__(self, handle):
                    self.handle = handle

                def tensor(self, name):
                    return self.handle.get_tensor(name)

            with safe_open(file, framework="pt") as handle:
                src = _File(handle)
                self._load(src, torch.softmax(src.tensor("fuse_weight").float(), dim=-1))
                hidden_out = src.tensor("markov_head.hidden_out.weight").double()
                hidden_bias = src.tensor("markov_head.hidden_out.bias").double()
            self.fold_w, self.fold_b = self._fold(hidden_out, hidden_bias)
        else:
            from ..gguf_drafter import InklingDraftGGUF

            src = InklingDraftGGUF(path)
            self._load(src, src.alpha())
            if src.folded:
                self.fold_w, self.fold_b = self._gguf_fold(*src.fold())
            else:
                self.fold_w, self.fold_b = self._fold(src.tensor("markov_head.hidden_out.weight").double(),
                                                      src.tensor("markov_head.hidden_out.bias").double())
        half = cfg.head_dim // 2
        self.inv_freq = (1.0 / (cfg.rope_theta ** (torch.arange(0, half, dtype=torch.float64) * 2 / cfg.head_dim))
                         ).float().to(device)
        self.k_ring = self.v_ring = self.f_rnn = None
        if num_slots:
            self.allocate(num_slots)

    def _load(self, src, alpha: torch.Tensor) -> None:
        """The drafter's weights from src (tensor() under the names of mtp.safetensors); alpha:
        softmax(fuse_weight)."""
        cfg, dtype, device = self.cfg, self.dtype, self.device
        self.layers = [DraftLayer(cfg, src, i, dtype, device) for i in range(cfg.layers)]
        self.norm = src.tensor("norm.weight").float().to(device)
        self.mask_embed = src.tensor("mask_embed").float().to(device)
        self.alpha = alpha.to(device)
        self.markov_norm = src.tensor("markov_head.dflare_norm.weight").float().to(device)
        self.w1 = to_device(_to_dtype(src.tensor("markov_head.markov_w1.weight"), dtype), device)
        rnn = src.tensor("markov_head.rnn_proj.weight").float()
        r = cfg.markov_rank
        self.rnn_step = rnn[:, : 2 * r].to(device)
        self.rnn_ctx = to_device(_to_dtype(rnn[:, 2 * r :], dtype), device)
        self.rnn_bias = src.tensor("markov_head.rnn_proj.bias").float().to(device)

    def _gguf_fold(self, w: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """fold_w and fold_b from the folded tensors of a GGUF drafter (gguf_drafter.InklingDraftGGUF.fold: the
        unpadded vocabulary), with zero rows for the padded tokens of the target head (never candidates)."""
        rows = sum(stop - start for start, stop in self.target.vocab_parts)
        fold_w = torch.zeros(rows, w.shape[1], dtype=self.dtype, device=self.device)
        fold_b = torch.zeros(rows, dtype=torch.float32, device=self.device)
        fold_w[: w.shape[0]] = w.to(self.device, self.dtype)
        fold_b[: b.shape[0]] = b.to(self.device)
        return fold_w, fold_b

    def _fold(self, hidden_out: torch.Tensor, hidden_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The target's output head times hidden_out ([vocabulary, r], in the model dtype) and times its bias (FP32
        [vocabulary]): the Markov bias of token v is fold_w[v] . latent + fold_b[v]."""
        head = self.target.lm_head
        if head is None:
            from ..ops.kernels import dense_unpack

            head = dense_unpack(self.target.lm_head_packed)
        w = torch.empty(head.shape[0], hidden_out.shape[1], dtype=self.dtype, device=self.device)
        b = torch.empty(head.shape[0], dtype=torch.float32, device=self.device)
        proj = hidden_out.to(self.device)
        bias = hidden_bias.to(self.device)
        for s in range(0, head.shape[0], 8192):
            rows = head[s : s + 8192].double()
            w[s : s + 8192] = (rows @ proj).to(self.dtype)
            b[s : s + 8192] = (rows @ bias).float()
        if self.par.size > 1:
            w, b = self._gather_vocab(w), self._gather_vocab(b)
        return w, b

    def ring_bytes_per_slot(self) -> int:
        cfg = self.cfg
        rings = 2 * cfg.layers * cfg.ring * cfg.kv_heads * cfg.head_dim * torch.finfo(self.dtype).bits // 8
        return rings + 4 * F_RING * cfg.hidden

    def allocate(self, num_slots: int) -> None:
        """The context rings and the Markov head contexts for num_slots state slots (plus the scratch slot)."""
        cfg = self.cfg
        shape = (cfg.layers, num_slots + 1, cfg.ring, cfg.kv_heads, cfg.head_dim)
        self.k_ring = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.v_ring = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.f_rnn = torch.zeros(num_slots + 1, F_RING, cfg.hidden, dtype=torch.float32, device=self.device)

    def release_slots(self) -> None:
        self.k_ring = self.v_ring = self.f_rnn = None

    def slot_tensors(self) -> list[tuple[torch.Tensor, int]]:
        """(tensor, dimension of the slot index) of the per-slot data (ModelCache.slot_tensors)."""
        return [(self.k_ring, 1), (self.v_ring, 1), (self.f_rnn, 0)]

    def copy_slot(self, src: int, dst: int) -> None:
        self.k_ring[:, dst].copy_(self.k_ring[:, src])
        self.v_ring[:, dst].copy_(self.v_ring[:, src])
        self.f_rnn[dst].copy_(self.f_rnn[src])

    def table_margin(self, block_size: int) -> int:
        return 0

    def _rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotary embedding (rotate-half) of x FP32 [n, heads, head_dim] at positions [n]."""
        ang = positions.float()[:, None] * self.inv_freq
        cos, sin = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    def _mm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x @ w^T with FP32 output (FP16 tensor cores on the GPU)."""
        if x.is_cuda:
            return torch.mm(x.to(w.dtype), w.T, out_dtype=torch.float32)
        return x.float() @ w.float().T

    def _mix(self, features: torch.Tensor, row: int, weight: torch.Tensor) -> torch.Tensor:
        """RMSNorm(sum_j alpha[row, j] F_j) with weight, FP32 [n, hidden], of the target features [n, taps x hidden]."""
        f = features.float().view(features.shape[0], -1, self.cfg.hidden)
        return _rms(torch.einsum("nth,t->nh", f, self.alpha[row]), weight, self.cfg.eps)

    def write_context(self, features: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor) -> None:
        """features: [N, taps x hidden] (the target features of N processed tokens); positions and slots: [N]. Writes
        the keys and values of every drafter layer and the Markov head context of every row to the rings (no host
        synchronization). The rows of a slot are consecutive positions (at most the ring's, Engine._context); of the
        Markov head contexts, only the newest F_RING positions of each slot go to their rows: an older position
        would share a row with a newer one in the same write, and a write with repeated rows keeps any of the values
        (the others go to the scratch slot)."""
        if features.shape[0] == 0:
            return
        cfg = self.cfg
        d, kv = cfg.head_dim, cfg.kv_heads
        rows = positions % cfg.ring
        for li, layer in enumerate(self.layers):
            c = self._mix(features, li, layer.dflare_norm)
            if self._kernels():
                from ..ops import kernels

                kernels.drafter_qk(None, self._mm(c, layer.kv_ctx), None, layer.k_norm_ctx, positions, slots,
                                   self.inv_freq, self.k_ring[li], self.v_ring[li], 0, kv, cfg.eps)
                continue
            k, v = self._mm(c, layer.kv_ctx).split(kv * d, dim=-1)
            k = self._rope(_rms(k.view(-1, kv, d), layer.k_norm_ctx, cfg.eps), positions)
            self.k_ring[li, slots, rows] = k.to(self.dtype)
            self.v_ring[li, slots, rows] = v.view(-1, kv, d).to(self.dtype)
        scratch = self.f_rnn.shape[0] - 1
        newest = torch.full((scratch + 1,), -1, dtype=positions.dtype, device=positions.device)
        newest.scatter_reduce_(0, slots, positions, reduce="amax")
        dst = torch.where(positions > newest[slots] - F_RING, slots, torch.full_like(slots, scratch))
        self.f_rnn[dst, positions % F_RING] = self._mix(features, cfg.layers, self.markov_norm)

    def hidden(self, anchors: torch.Tensor, starts: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """The final normed hidden states FP32 [B, block, hidden] of the blocks [anchor, mask ...] at positions
        start .. start + block - 1."""
        cfg = self.cfg
        b, blk, d, h, kv = anchors.numel(), cfg.pass_rows, cfg.head_dim, cfg.heads, cfg.kv_heads
        dev = anchors.device
        x = self.mask_embed.expand(b, blk, -1).clone()
        x[:, 0] = self.target.embed_tokens(anchors.reshape(-1)).float()
        x = x.view(b * blk, -1)
        positions = (starts[:, None] + torch.arange(blk, device=dev)).reshape(-1)
        residual = x
        for li, layer in enumerate(self.layers):
            hn = _rms(residual, layer.input_norm, cfg.eps)
            if self._kernels():
                residual = residual + self._mm(self._block_attention(li, layer, hn, positions, starts, slots), layer.o)
                hn = _rms(residual, layer.post_norm, cfg.eps)
                gate, up = self._mm(hn, layer.gate_up).chunk(2, dim=-1)
                residual = residual + self._mm(F.silu(gate) * up, layer.down)
                continue
            q, k, v = self._mm(hn, layer.qkv).split((h * d, kv * d, kv * d), dim=-1)
            q = self._rope(_rms(q.view(-1, h, d), layer.q_norm, cfg.eps), positions).view(b, blk, h, d)
            k = self._rope(_rms(k.view(-1, kv, d), layer.k_norm, cfg.eps), positions).view(b, blk, kv, d)
            v = v.view(b, blk, kv, d)
            window = cfg.local_window if layer.local else cfg.ring - blk
            ctx = torch.arange(window, device=dev)
            ctx_pos = starts[:, None] - window + ctx
            ring_rows = ctx_pos % cfg.ring
            kc = self.k_ring[li][slots[:, None], ring_rows].float()
            vc = self.v_ring[li][slots[:, None], ring_rows].float()
            keys = torch.cat((kc, k), dim=1).repeat_interleave(h // kv, dim=2)
            vals = torch.cat((vc, v), dim=1).repeat_interleave(h // kv, dim=2)
            valid = torch.cat((ctx_pos >= 0, torch.ones(b, blk, dtype=torch.bool, device=dev)), dim=1)
            scores = torch.einsum("bqhd,bkhd->bhqk", q, keys) * d ** -0.5
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
            o = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(scores, dim=-1), vals).reshape(b * blk, h * d)
            residual = residual + self._mm(o, layer.o)
            hn = _rms(residual, layer.post_norm, cfg.eps)
            gate, up = self._mm(hn, layer.gate_up).chunk(2, dim=-1)
            residual = residual + self._mm(F.silu(gate) * up, layer.down)
        return _rms(residual, self.norm, cfg.eps).view(b, blk, -1)

    def _kernels(self) -> bool:
        """Whether the rings and the block attention run on the DFlash2 drafter kernels (FP16 on the GPU, head size
        128)."""
        return self.k_ring is not None and self.k_ring.is_cuda and self.dtype == torch.float16 and \
            self.cfg.head_dim == 128

    def _block_attention(self, li: int, layer, hn: torch.Tensor, positions: torch.Tensor, starts: torch.Tensor,
                         slots: torch.Tensor) -> torch.Tensor:
        """The attention of a drafter layer for the blocks on the DFlash2 drafter kernels (FP16 [B x block, heads x
        head size]): kernels.drafter_qk norms and rotates q and k and writes the block's keys and values to the ring
        at their positions (the target's context overwrites them when it reads those tokens), and
        kernels.drafter_attention (per_block) lets every block row read the window positions before the block and
        the whole block, as the PyTorch path and the block decode attention of Mistral's vLLM fork."""
        from ..ops import kernels

        cfg = self.cfg
        blk, d, h, kv = cfg.pass_rows, cfg.head_dim, cfg.heads, cfg.kv_heads
        qkv = self._mm(hn, layer.qkv)
        q16 = kernels.drafter_qk(qkv[:, : h * d], qkv[:, h * d :], layer.q_norm, layer.k_norm, positions,
                                 slots.repeat_interleave(blk), self.inv_freq, self.k_ring[li], self.v_ring[li], h, kv,
                                 cfg.eps)
        window = cfg.local_window if layer.local else cfg.ring - blk
        return kernels.drafter_attention(q16, self.k_ring[li], self.v_ring[li], slots, starts, blk, window, d ** -0.5,
                                         per_block=True)

    def _gather_vocab(self, part: torch.Tensor) -> torch.Tensor:
        """The rows of every rank's vocabulary part (target.vocab_parts, in rank order) as one tensor on every rank:
        the parts are padded to the largest one for the all-gather."""
        parts = self.target.vocab_parts
        size = max(stop - start for start, stop in parts)
        padded = torch.zeros(size, *part.shape[1:], dtype=part.dtype, device=part.device)
        padded[: part.shape[0]] = part
        pieces = self.par.all_gather(padded)
        return torch.cat([piece[: stop - start] for piece, (start, stop) in zip(pieces, parts)])

    def _base_top(self, h: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The top k (FP32 logits before the softcap, token ids) of the target head over the unpadded vocabulary, for
        hidden rows h. With tensor parallel, each rank takes the top k of its vocabulary part, and the top k of all
        ranks' candidates follow (the same on every rank)."""
        logits, start = self._base_logits(h)
        return self._top_parts(logits, k, start)

    def _base_logits(self, h: torch.Tensor) -> tuple[torch.Tensor, int]:
        """The logits of the target head over the rank's unpadded vocabulary part for hidden rows h, and the part's
        first token id."""
        start, stop = self.target.vocab_span
        cut = max(0, min(stop, self.target.ic.unpadded_vocab_size) - start)
        if self.target.lm_head_packed is not None:
            return self.target.head(h.to(self.dtype))[:, :cut], start
        return h.float() @ self.target.lm_head[:cut].float().T, start

    def _top_parts(self, scores: torch.Tensor, k: int, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The top k (values, token ids) of the scores of the rank's vocabulary part (first id start), the same on
        every rank: each rank's top k, all-gathered, and their top k."""
        values, ids = torch.topk(scores, k, dim=-1)
        ids = ids + start
        if self.par.size > 1:
            vs, ks = self.par.all_gather(values.contiguous()), self.par.all_gather(ids.contiguous())
            values, sel = torch.topk(torch.cat(vs, -1), k, dim=-1)
            ids = torch.cat(ks, -1).gather(-1, sel)
        return values, ids

    def _cap(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / self.cfg.softcap) * self.cfg.softcap if self.cfg.softcap else x

    def propose(self, anchors: torch.Tensor, starts: torch.Tensor, slots: torch.Tensor, temps: torch.Tensor,
                gumbel: torch.Tensor | None) -> Draft:
        """draft() without host synchronization (the speculative CUDA graphs): temperatures as a device tensor, and
        the Gumbel noise [B, block - 1, top_k] of the sampled rows, a function gumbel(ids, first) of the candidate ids
        [B, m, top_k] of the drafts first .. first + m - 1 that gives it (seventy.engine.noise.draft_noise; the Markov
        candidates are known one draft at a time), or None (all greedy)."""
        return self._draft(anchors, starts, slots, temps.float(), None, gumbel)

    def draft(self, anchors: torch.Tensor, starts: torch.Tensor, slots: torch.Tensor, temperatures: list[float],
              generators: list) -> Draft:
        """block - 1 drafts per sequence with their draft probabilities over the candidates. starts: the anchor's
        position; temperatures 0: greedy; generators draw the sampled rows."""
        temps = torch.tensor([max(t, 0.0) for t in temperatures], device=anchors.device)
        return self._draft(anchors, starts, slots, temps, generators, None)

    def _draft(self, anchors: torch.Tensor, starts: torch.Tensor, slots: torch.Tensor, temps: torch.Tensor,
               generators: list | None, gumbel: torch.Tensor | None) -> Draft:
        cfg = self.cfg
        b, n, kk, r = anchors.numel(), cfg.block - 1, cfg.top_k, cfg.markov_rank
        dev = anchors.device
        h = self.hidden(anchors.reshape(-1), starts.reshape(-1), slots.reshape(-1))[:, 1 : n + 1]
        flat = h.reshape(b * n, -1)
        markov = CANDIDATES == "markov"
        if markov:
            base, start = self._base_logits(flat)
            base = base.float().view(b, n, -1)
            part_w = self.fold_w[start : start + base.shape[-1]]
            part_b = self.fold_b[start : start + base.shape[-1]]
            ids = torch.empty(b, n, kk, dtype=torch.long, device=dev)
        else:
            values, ids = self._base_top(flat, kk)
            values, ids = values.view(b, n, kk), ids.view(b, n, kk)
            fold_w = self.fold_w[ids].float()
            fold_b = self.fold_b[ids]
        f = self.f_rnn[slots.reshape(-1).long(), (starts.reshape(-1) - 1) % F_RING]
        ctx = self._mm(torch.cat((flat, f.repeat_interleave(n, dim=0)), dim=-1), self.rnn_ctx).view(b, n, -1)
        ctx = ctx + self.rnn_bias
        greedy = temps <= 0
        safe_t = torch.where(greedy, torch.ones_like(temps), temps)
        state = torch.zeros(b, r, dtype=torch.float32, device=dev)
        prev = anchors.reshape(-1).long()
        tokens = torch.empty(b, n, dtype=torch.long, device=dev)
        probs = torch.empty(b, n, kk, dtype=torch.float32, device=dev)
        rows = torch.arange(b, device=dev)
        for i in range(n):
            raw = ctx[:, i] + torch.cat((state, self.w1[prev].float()), dim=-1) @ self.rnn_step.T
            gate, cand, out = raw.split(r, dim=-1)
            gate = torch.sigmoid(gate)
            state = gate * state + (1 - gate) * torch.tanh(cand)
            latent = torch.tanh(out)
            if markov:
                whole = self._cap(base[:, i] + self._mm(latent, part_w) + part_b)
                scores, ids[:, i] = self._top_parts(whole, kk, start)
            else:
                scores = self._cap(values[:, i] + torch.einsum("bkr,br->bk", fold_w[:, i], latent) + fold_b[:, i])
            scaled = scores / safe_t[:, None]
            p = torch.softmax(scaled, dim=-1)
            choice = scores.argmax(-1)
            if gumbel is not None:
                noise = gumbel(ids[:, i : i + 1], i)[:, 0] if callable(gumbel) else gumbel[:, i]
                choice = torch.where(greedy, choice, (scaled + noise).argmax(-1))
            elif generators is not None:
                for j in torch.nonzero(~greedy).flatten().tolist():
                    choice[j] = torch.multinomial(p[j].cpu(), 1, generator=generators[j])[0]
            probs[:, i] = torch.where(greedy[:, None], F.one_hot(choice, kk).float(), p)
            prev = ids[rows, i, choice]
            tokens[:, i] = prev
        return Draft(tokens=tokens, probs=probs, candidates=ids)
