"""The text model of MiniCPM5 MoE (openbmb/MiniCPM5-15B-A2.5B, model_type minicpm5_moe).

Each layer: RMS norm, gated grouped-query attention, RMS norm, MLP, each with a residual add. The attention's query
projection (q_proj, q_gate_proj in transformers) gives per head a query and a gate of head_dim values each; the
query and the key take RoPE on the whole head (rotate-half pairs, no query or key norm); the attention output is
multiplied by sigmoid(gate) before o_proj. The MLP is dense in the layers of MiniCPM5Config.dense_layers, else a
mixture of experts (SigmoidMoE) with an ungated shared expert. The RMS norm weights have no offset.

Ported from transformers (Apache-2.0), src/transformers/models/minicpm5_moe/modeling_minicpm5_moe.py
(MiniCPM5MoeAttention, MiniCPM5MoeTopkRouter, MiniCPM5MoeMoE, MiniCPM5MoeDecoderLayer), checked against llama.cpp
(MIT), src/models/minicpm5-moe.cpp.

Tensor parallel: query heads, KV heads and o_proj input columns split as in seventy/model/qwen3_5.py; the dense MLP
and the shared expert split their columns; the routed experts split by expert (seventy/model/moe.py).
"""

from __future__ import annotations

import math
import os

import torch

from .. import ops
from ..checkpoint import Checkpoint
from ..config import TextConfig
from ..engine.cache import ModelCache
from ..engine.step import StepInput
from ..ops import attention_hd, kernels
from ..parallel import Parallel
from ..upload import to_device
from .layers import Linear, Source
from .moe import SMALL_TOKENS, MoE
from .qwen3_5 import MLP, Qwen35TextModel, _norm_weight

from ..ops.latent_moe import moe_route_sigmoid as ROUTE_KERNEL
from ..ops.latent_moe import moe_route_sigmoid_plan as ROUTE_PLAN_KERNEL

ROUTE_PLAN_PAIRS = 4096
"""Most pairs (tokens x picks) of a step whose route and plan run in one launch (moe_route_sigmoid_plan)."""

PACK_DENSE = os.environ.get("SEVENTY_MINICPM5_PACK_DENSE", "1") == "1"
"""Keep the dense FP16 weights of BF16 and FP16 checkpoints packed for the dense GEMM kernel (decode batches) instead
of cuBLAS, as GGUF checkpoints do (Linear, pack_dense); SEVENTY_MINICPM5_PACK_DENSE=0 keeps cuBLAS."""

SHARED_GATE_LOGIT = 100.0
"""The gate logit of an ungated shared expert for moe_finish: sigmoid(100) is 1.0 in FP32 (exp(-100) is below half
an ulp of 1)."""


def _present(ckpt: Checkpoint, *modules: str) -> str:
    """The first of the module names whose weight is in the checkpoint (else the last)."""
    for m in modules:
        if f"{m}.weight" in ckpt:
            return m
    return modules[-1]


class GatedAttention:
    """Gated grouped-query attention with RoPE on the whole head and no query or key norm (module docstring); without
    a gate when the config says so (MiniCPM5Config.gated_attention, the dense Llama models)."""

    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense):
        d = cfg.head_dim
        split = par.heads(cfg.num_heads, cfg.num_kv_heads).narrow()
        (h0, h1), (k0, k1), (o0, o1) = split.heads, split.kv, split.own
        self.heads, self.kv_heads, self.head_dim = h1 - h0, k1 - k0, d
        self.own = split.local_own if split.partial else None
        self.gated = cfg.family_config.gated_attention
        q = _present(ckpt, f"{p}.q_gate_proj", f"{p}.q_proj")
        w = 2 * d if self.gated else d
        self.qkv = Linear(ckpt, [Source(q, ((w * h0, w * h1),)), Source(f"{p}.k_proj", ((d * k0, d * k1),)),
                                 Source(f"{p}.v_proj", ((d * k0, d * k1),))], dtype, device, keep_dense=keep_dense)
        self.o_proj = Linear(ckpt, [Source(f"{p}.o_proj")], dtype, device, cols=(d * o0, d * o1),
                             keep_dense=keep_dense)
        self.scale = 1.0 / math.sqrt(d)
        self.rope_scale = 1.0
        self.inv_freq = None

    def __call__(self, x, step: StepInput, cache: ModelCache, layer: int, rope, slots):
        """The attention output of x [T, hidden] (this rank's partial sum of o_proj)."""
        t, d = x.shape[0], self.head_dim
        qkv = self.qkv(x)
        ks, vs = cache.k_scale.get(layer), cache.v_scale.get(layer)
        if qkv.is_cuda and attention_hd.fits(d):
            q = attention_hd.prep(qkv, step.positions, self.inv_freq, step.kv_slots_t, cache.k[layer], cache.v[layer],
                                  self.heads, self.kv_heads, ks, vs, rope_scale=self.rope_scale, gated=self.gated)
            o = attention_hd.attend(q, qkv, cache.k[layer], cache.v[layer], step, self.scale, ks, vs, self.gated)
            return self.o_proj(self._owned(o))
        if rope is None:
            cos, sin = ops.rotary_cos_sin(step.positions, self.inv_freq, (self.inv_freq.numel(), 0, 0))
            rope = (cos * self.rope_scale, sin * self.rope_scale)
            slots = ops.kv_slots(step.query_start, step.context_lens, step.block_tables, step.block_size)
        w = (2 if self.gated else 1) * d * self.heads
        qg = qkv[:, :w].view(t, self.heads, w // (d * self.heads), d)
        q = qg[:, :, 0].contiguous()
        k = qkv[:, w : w + d * self.kv_heads].reshape(t, self.kv_heads, d)
        v = qkv[:, w + d * self.kv_heads :].reshape(t, self.kv_heads, d)
        cos, sin = rope
        q = ops.apply_rotary(q, cos, sin)
        k = ops.apply_rotary(k, cos, sin)
        ops.write_kv(cache.k[layer], cache.v[layer], k, v, slots, ks, vs)
        o = ops.paged_attention(q, cache.k[layer], cache.v[layer], step.query_start, step.context_lens,
                                step.block_tables, self.scale, ks, vs)
        o = o.reshape(t, self.heads * d)
        if self.gated:
            o = ops.sigmoid_gate(o, qg[:, :, 1].reshape(t, self.heads * d))
        return self.o_proj(self._owned(o))

    def _owned(self, o: torch.Tensor) -> torch.Tensor:
        """The output columns of this rank's own query heads (all computed heads when the heads split evenly)."""
        if self.own is None:
            return o
        d = self.head_dim
        return o.view(o.shape[0], -1)[:, self.own[0] * d : self.own[1] * d].contiguous()


class SigmoidMoE(MoE):
    """The MiniCPM5 mixture of experts: MoE with the router of MiniCPM5MoeTopkRouter and an ungated shared expert
    (shared_experts). Router: scores = sigmoid(logits) in FP32; the top k of scores + e_score_correction_bias (within
    the topk_group best of n_group groups, a group scored by its two best); weights = the picked scores, divided by
    their sum (norm_topk_prob), times routed_scaling_factor."""

    SHARED = "shared_experts"

    def _load_router(self, ckpt: Checkpoint, p: str, device) -> None:
        self.router = to_device(ckpt.tensor(f"{p}.gate.weight").float(), device)
        self.bias = to_device(ckpt.tensor(f"{p}.gate.e_score_correction_bias").float(), device)
        self.shared_gate = None
        self.sub = self.cfg.family_config
        self.plan_counter = torch.zeros(1, dtype=torch.int32, device=device)

    def use_fp16_gates(self) -> bool:
        """Keep the router (FP32 [E, H]) as FP16 times 2^e when that is exact (BF16 weights whose range fits), for
        one dense product with FP32 sums up to SMALL_TOKENS tokens. Returns whether it is."""
        from ..ops.kernels import DenseWeight

        top = self.router.abs().max().item()
        e = math.floor(math.log2(32768.0 / top)) if top > 0 else 0
        scaled = self.router * 2.0**e
        if not torch.equal(scaled.half().float(), scaled):
            return False
        self.gates = DenseWeight(scaled.half())
        self.gate_scale = 2.0**-e
        self.gate_rows = torch.full((SMALL_TOKENS,), self.gate_scale, device=scaled.device)
        self.router = scaled.half()
        torch.cuda.empty_cache()
        return True

    def set_router(self, weight: torch.Tensor) -> None:
        raise ValueError("loop adapters do not change MiniCPM5 routers")

    def _gate(self, t: int, device) -> torch.Tensor:
        """The shared expert's gate logit for t tokens: SHARED_GATE_LOGIT for every token (stride 0)."""
        g = getattr(self, "_gate_logit", None)
        if g is None or g.device != torch.device(device):
            g = self._gate_logit = torch.full((1,), SHARED_GATE_LOGIT, dtype=torch.float32, device=device)
        return g.expand(t)

    def _router_logits(self, x: torch.Tensor) -> torch.Tensor:
        if self.gates is not None and x.shape[0] <= SMALL_TOKENS:
            return kernels.dense_gemm(x, self.gates, row_scale=self.gate_rows[: x.shape[0]])
        if self.router.dtype == torch.float16 and x.dtype == torch.float16 and x.is_cuda:
            return torch.mm(x, self.router.T, out_dtype=torch.float32) * self.gate_scale
        return x.float() @ self.router.float().T

    def _logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self._router_logits(x)
        self._router_term(x, logits)
        return logits, self._gate(x.shape[0], x.device)

    def _route_logits(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(expert ids int32 [tokens, k], weights FP32 [tokens, k]) of router logits FP32 [tokens, >= E] (class
        docstring), with PyTorch operations that a CUDA graph captures."""
        n, k = self.cfg.num_experts, self.top_k
        if logits.is_cuda and self.sub.n_group == 1:
            return ROUTE_KERNEL(logits, k, self.bias, self.sub.routed_scaling_factor, renorm=self.cfg.norm_topk_prob,
                                eps=1e-20, experts=n)
        scores = torch.sigmoid(logits[:, :n].float())
        choice = scores + self.bias
        groups = self.sub.n_group
        if groups > 1:
            per = choice.view(-1, groups, n // groups)
            best = per.topk(2, dim=-1)[0].sum(dim=-1)
            keep = torch.zeros_like(best).scatter_(1, best.topk(self.sub.topk_group, dim=-1)[1], 1.0)
            choice = choice.masked_fill(keep.repeat_interleave(n // groups, dim=1) == 0, float("-inf"))
        ids = torch.topk(choice, k, dim=-1, sorted=False)[1]
        weights = scores.gather(1, ids)
        if self.cfg.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return ids.int(), weights * self.sub.routed_scaling_factor

    def _route_plan(self, logits: torch.Tensor, per: int) -> tuple:
        """(ids int32 [tokens * k], weights FP32 [tokens, k], the plan with slots of per pairs): the router and the
        plan in one launch (moe_route_sigmoid_plan) for up to ROUTE_PLAN_PAIRS pairs and slots of up to 8 pairs."""
        k, n = self.top_k, self.cfg.num_experts
        if (logits.is_cuda and self.sub.n_group == 1 and per <= 8 and logits.shape[0] * k <= ROUTE_PLAN_PAIRS
                and self.disk_layer is None):
            return ROUTE_PLAN_KERNEL(logits, k, self.bias, self.sub.routed_scaling_factor, self.e0, self.e1, per,
                                     self.plan_counter, renorm=self.cfg.norm_topk_prob, eps=1e-20, experts=n,
                                     cache=self.cache)
        ids, weights = self._route_logits(logits)
        ids = ids.reshape(-1)
        self._stage_disk(ids)
        return ids, weights, kernels.moe_plan(ids, self.e0, self.e1, per, cache=self.cache)

    def _predict_score(self, logits: torch.Tensor) -> torch.Tensor:
        """The values whose top k are this layer's picks: sigmoid of the logits plus the correction bias."""
        return torch.sigmoid(logits) + self.bias

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(expert ids [tokens, k], weights FP32 [tokens, k]) of each token."""
        logits = self._router_logits(x)
        self._router_term(x, logits)
        return self._route_logits(logits)

    def _shared(self, x: torch.Tensor) -> torch.Tensor:
        return self.shared_down(ops.silu_mul(self.shared_gate_up(x))).float()


class MiniCPM5Layer:
    """One MiniCPM5 layer: GatedAttention, and a dense MLP or a SigmoidMoE."""

    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, index: int, par: Parallel, dtype, device, keep_dense):
        p = f"{ckpt.text_prefix}layers.{index}"
        self.kind = "full_attention"
        self.mixer = GatedAttention(cfg, ckpt, f"{p}.self_attn", par, dtype, device, keep_dense)
        if index in cfg.family_config.dense_layers:
            self.mlp = MLP(cfg, ckpt, f"{p}.mlp", par, dtype, device, keep_dense)
        else:
            self.mlp = SigmoidMoE(cfg, ckpt, f"{p}.mlp", par, dtype, device, keep_dense)
        self.input_norm = _norm_weight(ckpt, f"{p}.input_layernorm.weight", device, 0.0)
        self.post_norm = _norm_weight(ckpt, f"{p}.post_attention_layernorm.weight", device, 0.0)


class MiniCPM5TextModel(Qwen35TextModel):
    """The MiniCPM5 MoE text model: Qwen35TextModel's embedding, steps, logits and sampling with MiniCPM5Layer
    layers and RMS norm weights without an offset."""

    NORM_OFFSET = 0.0

    def make_layer(self, cfg: TextConfig, ckpt: Checkpoint, index: int, par: Parallel, dtype, device, keep_dense):
        if PACK_DENSE and torch.device(device).type == "cuda" and dtype == torch.float16:
            ckpt.pack_dense = True
        return MiniCPM5Layer(cfg, ckpt, index, par, dtype, device, keep_dense)
