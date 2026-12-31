"""The Inkling 2 text model (`Inkling2LoopForConditionalGeneration`, model_type `inkling2_loop`, for example
thinkingmachines/Inkling-2-Mini).

Ported from the transformers implementation (Apache-2.0, src/transformers/models/inkling2_loop/
modeling_inkling2_loop.py and the checkpoint conversion in core_model_loading.py and conversion_mapping.py) and from
llama.cpp (MIT License, src/models/inkling2.cpp and src/models/inkling2-loop.cpp).

The model, for each token:

- The embedding, then an RMS norm with a weight.
- 24 layers in blocks of 6. The residual stream of a block is the sum of the outputs of its layers. The first layer of
  each block starts a new sum; the sum of the block before joins the list of block states (the embedding is the first
  block state). The input of each attention and each MLP is not the stream: it is an attention over the block states
  and the current partial sum (the "block attention residual"): the states are RMS-normed without a weight, scored
  against a learned query (scale 1 / sqrt(hidden)), and the softmax mixes the normed states.
- Layers 6 to 17 (the loop core) run 3 times. Each pass after the first starts again from the stream and the block
  states after layer 5. It receives messages from the pass before: per core layer, four learned queries (query, key,
  value and MLP input) attend over the block states that the earlier pass added after its first core block, and over
  its output. A message gate mixes each message into its input: (1 - tanh(F u)) x + tanh(G u) m, with
  u = D [rmsnorm(x); rmsnorm(m)] (D: rank 64).
- Attention without rotary positions. 20 local layers (a window of 1,024 tokens) and 4 global layers (5, 11, 17, 23).
  Queries: a learned per-channel scale, then the L2 norm of each head clipped to 22.627. Keys: a short causal
  convolution (4 taps, with a residual, divided by sqrt(5)), then the L2 clip. Values: the same convolution, then an
  RMS norm without a weight. The global layers have separate RMS norms for the query, key and value inputs, the block
  residual gives them three inputs, and their convolution taps add per-token taps (a projection of the input, shared
  by the channels of a KV head; divided by sqrt(9)). A relative position bias: per head, 16 relative states (scaled,
  L2-clipped to 8) times a learned [16, 1024] table gives a bias for each backward distance below 1,024. One sink
  logit per query and head (a projection of the input) takes part in the softmax with a zero value. The global layers
  multiply the queries and the relative states by tau = 1 + 0.1 log(max((position + 1) / 8192, 1)). The output is
  gated by sigmoid of a projection of the input, then projected, then passes a short convolution over the hidden size.
- A mixture of 128 experts, top 8, no shared expert: the router scores are sigmoid(logits); the top 8 of
  scores + bias are picked, and their scores, divided by their sum, times 8, weight them. Each expert computes
  4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25) of its gate g and up u projections, then its down projection. The MLP
  output also passes a short convolution.
- After the last layer, a block attention residual with the output query, an RMS norm, the output head (200,058 rows of
  the padded 201,024) and a softcap 30 tanh(logits / 30).

Weights: the experts of layers 0 to 19 are NVFP4 (two E2M1 values per byte, the even value in the low nibble, one FP8
E4M3 scale per 16 values and one FP32 factor amax / outer_scale_denominator per expert); those of layers 20 to 23 are
MXFP8 (E4M3 with one power-of-two scale per 32 values), kept as FP16. The gate and up rows of w13 alternate (gate row
2 i, up row 2 i + 1). Everything else is BF16 (FP16 here), or FP32 (the attention residual queries, the router bias).

Numerics: the block states and the stream are FP32; the inputs of the projections are FP16; norms, softmaxes, clips,
gates and convolutions compute in FP32.

The state of a sequence (seventy/families/inkling2.py, the cache layout): for each of the 48 layer visits, the KV cache
(the global visits: the whole context, paged; the local visits: a ring per state slot) and the last 3 inputs of its 4
short convolutions (keys, values, attention output, MLP output).
"""

from __future__ import annotations

import math

import torch

from .. import ops
from ..checkpoint import Checkpoint
from ..config import ModelConfig
from ..engine.cache import ModelCache
from ..engine.step import StepInput
from ..families.inkling2 import Inkling2Config, tp_problems
from ..ops.reference import quantize_int8
from ..parallel import SINGLE, VOCAB_ALIGN, Parallel
from ..upload import to_device
from .layers import LORA_HOOK, Linear, Source, _to_dtype
from .qwen3_5 import Qwen35TextModel


PREFIX = "model.llm."
QUERY_CHUNK = 256
"""Query rows per block of the PyTorch attention path."""
MIX_EPS = 1e-6
GRAPH_ENTRY_ROWS = 4 * 48 * 256
"""Rows of the pinned pool of convolution commit entries for CUDA graphs: the 4 convolutions of 48 visits for 256
speculative graphs."""


def rms(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    """RMS norm of the last dimension in FP32, times weight when given."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return y * weight if weight is not None else y


def l2_clip(x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None) -> torch.Tensor:
    """x (times scale) with the L2 norm of the last dimension clipped to threshold, in FP32 (transformers'
    Inkling2LoopL2Clip: x * min(1, threshold / (|x| + 1e-6)))."""
    xf = x.float() if scale is None else x.float() * scale
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return xf * (threshold / (norm + 1e-6)).clamp(max=1.0)


def log_scale(positions: torch.Tensor, floor: int, alpha: float) -> torch.Tensor:
    """tau = 1 + alpha log(max((position + 1) / floor, 1)) of each position, FP32."""
    return 1.0 + alpha * torch.log(((positions + 1).float() / floor).clamp(min=1.0))


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """cap tanh(x / cap)."""
    return torch.tanh(x / cap) * cap


class BlockStates:
    """The block states of a forward pass: each block's sum (FP32 [T, H]) and its RMS-normed copy."""

    def __init__(self, raw: list | None = None, normed: list | None = None):
        self.raw = list(raw or [])
        self.normed = list(normed or [])

    def push(self, x: torch.Tensor) -> None:
        self.raw.append(x)
        self.normed.append(rms(x, MIX_EPS))

    def copy(self) -> "BlockStates":
        return BlockStates(self.raw, self.normed)

    def __len__(self) -> int:
        return len(self.raw)

    def tail(self, start: int) -> "BlockStates":
        return BlockStates(self.raw[start:], self.normed[start:])


def mix(blocks: BlockStates, cur: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """The block attention residual: FP32 [T, Q, H] for the queries FP32 [Q, H] over the normed block states and cur
    (FP32 [T, H]): softmax(normed . query / sqrt(H)) over the states, times the normed states."""
    states = torch.stack(blocks.normed + [rms(cur, MIX_EPS)], dim=1)
    scores = torch.einsum("tsh,qh->tqs", states, query) * states.shape[-1] ** -0.5
    return torch.einsum("tqs,tsh->tqh", torch.softmax(scores, dim=-1), states)


def message_queries(ckpt: Checkpoint, core: int) -> torch.Tensor:
    """The cross-pass message queries of the loop core, FP32 [core, 4, H] in the order of the messages (query, key,
    value, MLP): rows 2i and 2i + 1 of the checkpoint's middle_cycle_cross_pass_queries are core layer i's query and
    MLP queries, those of middle_cycle_cross_pass_kv_queries its key and value queries."""
    qs = ckpt.tensor(f"{PREFIX}middle_cycle_cross_pass_queries").float().view(core, 2, -1)
    kvs = ckpt.tensor(f"{PREFIX}middle_cycle_cross_pass_kv_queries").float().view(core, 2, -1)
    return torch.stack((qs[:, 0], kvs[:, 0], kvs[:, 1], qs[:, 1]), dim=1).contiguous()


def _groups(weights: tuple) -> list:
    """ops.NORM_HOOK.norm_groups(weights) in a LoRA step whose adapters hold norm copies, else []."""
    return ops.NORM_HOOK.norm_groups(tuple(weights)) if ops.NORM_HOOK is not None else []


def _rows(blocks: torch.Tensor | None, rows: torch.Tensor) -> torch.Tensor | None:
    """The rows of the block states blocks [S, T, H] (None: none)."""
    return None if blocks is None else blocks.index_select(1, rows)


class MessageGate:
    """(1 - tanh(F u)) x + tanh(G u) m with u = D [rmsnorm(x); rmsnorm(m)], all FP32."""

    def __init__(self, ckpt: Checkpoint, p: str, eps: float, device):
        self.down = to_device(ckpt.tensor(f"{p}.down_weight").float(), device)
        self.forget = to_device(ckpt.tensor(f"{p}.forget_weight").float(), device)
        self.gain = to_device(ckpt.tensor(f"{p}.gain_weight").float(), device)
        self.eps = eps

    def __call__(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        u = torch.cat((rms(x, self.eps), rms(m, self.eps)), dim=-1) @ self.down.T
        return (1 - torch.tanh(u @ self.forget.T)) * x.float() + torch.tanh(u @ self.gain.T) * m.float()


class ShortConv:
    """A causal depthwise convolution of `taps` taps with a residual: (sum over lags of w[c, lag] x[t - lag] + x[t]) /
    sqrt(taps + 1). Weights in lag order (lag 0 is the token itself), FP32 [C, taps]. With per-token taps (the global
    layers' keys and values) the token's taps d[t, head, lag] add to the weights of the channels of each head, and the
    divisor is sqrt(2 taps + 1)."""

    def __init__(self, weight_by_lag: torch.Tensor, dynamic_heads: int = 0):
        self.w = weight_by_lag
        self.channels, self.taps = weight_by_lag.shape
        self.dynamic_heads = dynamic_heads
        self.div = math.sqrt((2 if dynamic_heads else 1) * self.taps + 1)

    def __call__(self, x: torch.Tensor, history: torch.Tensor, dyn: torch.Tensor | None = None) -> torch.Tensor:
        """FP32 [n, C] of x [n, C] after history FP32 [taps - 1, C] (the inputs before x, oldest first)."""
        n = x.shape[0]
        ext = torch.cat((history.float(), x.float()), dim=0)
        lags = self.taps - 1
        out = torch.zeros(n, self.channels, dtype=torch.float32, device=x.device)
        for lag in range(self.taps):
            window = ext[lags - lag : lags - lag + n]
            w = self.w[:, lag]
            if dyn is not None:
                w = w + dyn[:, :, lag].float().repeat_interleave(self.channels // self.dynamic_heads, dim=1)
            out += window * w
        return (out + x.float()) / self.div


def _conv_weight(ckpt: Checkpoint, name: str, device) -> torch.Tensor:
    """A static convolution weight of the checkpoint ([C, 1, taps], tap taps - 1 on the token itself) in lag order,
    FP32 [C, taps]."""
    return to_device(ckpt.tensor(name).float().squeeze(1).flip(-1).contiguous(), device)


def _norm(ckpt: Checkpoint, name: str, device) -> torch.Tensor:
    return to_device(ckpt.tensor(name).float(), device)


class Inkling2Attention:
    """The attention of one layer (shared by its visits): the projections, the clips, the relative position bias, the
    sinks and the output gate. The attention itself runs on the cache of the visit. Tensor parallel: the rank keeps
    the KV heads and computes the query heads of split.head_split (on 3 GPUs the 8 KV heads of Inkling 2 Mini split
    3, 3 and 2, each with its 3 query heads); o_proj takes the columns of its own query heads. The q side (queries,
    gates, relative states, sinks) has an even number of rows, as the prep kernel reads its rows in pairs: with an odd
    count (9 query heads on 3 GPUs) the last sink row repeats once, and splits drops it."""

    def __init__(self, cfg: Inkling2Config, ckpt: Checkpoint, i: int, dtype, device, keep_dense: bool,
                 par: Parallel = SINGLE):
        p = f"{PREFIX}layers.{i}.attn"
        self.cfg = cfg
        self.local = cfg.is_local(i)
        hq, hkv, self.d = cfg.heads(i)
        self.r = cfg.d_rel
        self.extent = cfg.window if self.local else cfg.rel_extent
        split = par.heads(hq, hkv)
        (h0, h1), (k0, k1), (o0, o1) = split.heads, split.kv, split.own
        self.hq, self.hkv = h1 - h0, k1 - k0
        self.own = split.local_own if split.partial else None
        d, r = self.d, self.r
        pad = self.hq * (2 * d + r + 1) % 2
        sink_rows = ((h0, h1),) + (((h1 - 1, h1),) if pad else ())
        self.q_side = Linear(ckpt, [Source(f"{p}.wq_du", ((h0 * d, h1 * d),)),
                                    Source(f"{p}.gate_attn", ((h0 * d, h1 * d),)),
                                    Source(f"{p}.wr_du", ((h0 * r, h1 * r),)),
                                    Source(f"{p}.attn_sink_proj", sink_rows)], dtype, device, keep_dense=keep_dense)
        taps = cfg.conv_kernel
        for m in ("k", "v"):
            name = f"{p}.{m}_sconv.weight_proj"
            if not self.local and f"{name}.weight" not in ckpt:
                ckpt.add_alias(f"{name}.weight", name)
        rows = ((k0 * d, k1 * d),)
        dyn = [] if self.local else [Source(f"{p}.k_sconv.weight_proj", ((k0 * taps, k1 * taps),))]
        self.k_side = Linear(ckpt, [Source(f"{p}.wk_dv", rows)] + dyn, dtype, device, keep_dense=keep_dense)
        dyn = [] if self.local else [Source(f"{p}.v_sconv.weight_proj", ((k0 * taps, k1 * taps),))]
        self.v_side = Linear(ckpt, [Source(f"{p}.wv_dv", rows)] + dyn, dtype, device, keep_dense=keep_dense)
        self.o_proj = Linear(ckpt, [Source(f"{p}.wo_ud")], dtype, device, cols=(o0 * d, o1 * d),
                             keep_dense=keep_dense)
        self.q_scale = _norm(ckpt, f"{p}.q_l2_clip.scale", device)[h0:h1].contiguous()
        self.rel_scale = _norm(ckpt, f"{p}.rel_l2_clip.scale", device)[h0:h1].contiguous()
        self.rel_proj = _norm(ckpt, f"{p}.rel_logits_proj.proj", device)
        kv = self.hkv * self.d
        c0, c1 = k0 * d, k1 * d
        if self.local:
            self.k_conv = ShortConv(_conv_weight(ckpt, f"{p}.k_sconv.weight", device)[c0:c1].contiguous())
            self.v_conv = ShortConv(_conv_weight(ckpt, f"{p}.v_sconv.weight", device)[c0:c1].contiguous())
        else:
            static = [to_device(ckpt.tensor(f"{p}.{m}_sconv.static_w").float().T[c0:c1].contiguous(), device)
                      for m in ("k", "v")]
            self.k_conv = ShortConv(static[0], dynamic_heads=self.hkv)
            self.v_conv = ShortConv(static[1], dynamic_heads=self.hkv)
        self.proj_t = self.rel_proj.T.contiguous()
        self.q_rows = self.hq * self.d
        self.splits = (self.q_rows, self.q_rows, self.hq * self.r, self.hq) + ((1,) if pad else ())
        self.kv = kv
        self.dtype = dtype
        self.fused = None
        self._fuse()

    def _fuse(self) -> None:
        """With packed weights (the GPU path), one weight holds the k, v and q sides, each from a 32-row tile on, so
        that a step projects its three inputs in one launch (project); each side's Linear reads its part."""
        from ..ops.kernels import DenseWeight, dense_unpack

        sides = (self.k_side, self.v_side, self.q_side)
        if not all(isinstance(side.packed, DenseWeight) for side in sides):
            return
        dense = [dense_unpack(side.packed) for side in sides]
        rows = [-(-d.shape[0] // 32) * 32 for d in dense]
        full = torch.zeros(sum(rows), dense[0].shape[1], dtype=dense[0].dtype, device=dense[0].device)
        starts = [0, rows[0], rows[0] + rows[1]]
        for d, start in zip(dense, starts):
            full[start : start + d.shape[0]] = d
        self.fused = DenseWeight(full)
        del full, dense
        for side, start, n in zip(sides, starts, rows):
            side.packed = self.fused.tiles(start // 32, (start + n) // 32, side.out_features)
        self.fused_starts = starts
        self.fused_ends = (starts[1] // 32, starts[2] // 32)

    def project(self, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor):
        """The q side, k side and v side outputs (FP16, row-strided views for a fused weight) of their normed inputs:
        one launch over the fused weight for steps of up to 64 rows (kernels.dense_gemm_seg), then the LoRA terms of
        the step's adapters on each side (LORA_HOOK, as Linear.__call__ adds them), else one product per side."""
        if self.fused is not None and 0 < xq.shape[0] <= 64:
            from ..ops.kernels import dense_gemm_seg

            y = dense_gemm_seg((xk, xv, xq), self.fused, self.fused_ends)
            k0, v0, q0 = self.fused_starts
            out = (y[:, q0 : q0 + self.q_side.out_features], y[:, k0 : k0 + self.k_side.out_features],
                   y[:, v0 : v0 + self.v_side.out_features])
            runtime = LORA_HOOK.runtime
            if runtime is not None:
                for side, x, part in zip((self.q_side, self.k_side, self.v_side), (xq, xk, xv), out):
                    site = runtime.begin(side, x)
                    if site is not None:
                        runtime.finish(site, part)
            return out
        return self.q_side(xq), self.k_side(xk), self.v_side(xv)

    def owned(self, o: torch.Tensor) -> torch.Tensor:
        """The output columns [T, own heads x head size] of this rank's own query heads, which o_proj takes (all
        computed heads when each rank keeps whole groups of query heads, as split.head_split gives for Inkling 2 Mini
        on 1 to 4 GPUs)."""
        if self.own is None:
            return o
        return o.view(o.shape[0], -1)[:, self.own[0] * self.d : self.own[1] * self.d].contiguous()

    def qkv(self, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor):
        """The projections of the normed inputs (FP16): (q and rel before the clips, gate, sinks, k, k taps, v, v
        taps)."""
        q, gate, rel, sinks = self.q_side(xq).split(self.splits, dim=-1)[:4]
        k = self.k_side(xk)
        v = self.v_side(xv)
        k, kt = (k, None) if self.local else (k[:, : self.kv], k[:, self.kv :])
        v, vt = (v, None) if self.local else (v[:, : self.kv], v[:, self.kv :])
        return q, rel, gate, sinks, k, kt, v, vt


class Inkling2Layer:
    """One physical layer: the block attention residual queries, the norms, the attention, the MoE, the two output
    convolutions and (core layers) the four message gates."""

    def __init__(self, cfg: Inkling2Config, ckpt: Checkpoint, i: int, dtype, device, keep_dense: bool,
                 par: Parallel = SINGLE):
        from .moe import Inkling2MoE

        p = f"{PREFIX}layers.{i}"
        self.index = i
        self.cfg = cfg
        self.local = cfg.is_local(i)
        self.boundary = i % cfg.block_layers == 0
        self.attn_query = None
        if i > 0:
            q = ckpt.tensor(f"{PREFIX}attn_res.attn_queries.{i - 1}").float()
            self.attn_query = to_device(q.reshape(-1, cfg.hidden_size), device)
        self.mlp_query = to_device(ckpt.tensor(f"{PREFIX}attn_res.mlp_queries.{i}").float().reshape(1, -1), device)
        if self.local:
            norm = _norm(ckpt, f"{p}.attn_norm.weight", device)
            self.in_norms = (norm, norm, norm)
        else:
            self.in_norms = tuple(_norm(ckpt, f"{p}.{m}_input_norm.weight", device) for m in "qkv")
        self.mlp_norm = _norm(ckpt, f"{p}.mlp_norm.weight", device)
        self.attn = Inkling2Attention(cfg, ckpt, i, dtype, device, keep_dense, par)
        self.attn_conv = ShortConv(_conv_weight(ckpt, f"{p}.attn_sconv.weight", device))
        self.mlp_conv = ShortConv(_conv_weight(ckpt, f"{p}.mlp_sconv.weight", device))
        visits = cfg.loop_passes if cfg.loop_start <= i < cfg.loop_end else 1
        self.mlp = Inkling2MoE(cfg, ckpt, f"{p}.mlp", dtype, device, keep_dense, par, visits=visits)
        self.gates = None
        if cfg.loop_passes > 1 and cfg.loop_start <= i < cfg.loop_end:
            self.gates = tuple(MessageGate(ckpt, f"{p}.controllers.{m}", cfg.rms_norm_eps, device)
                               for m in ("attn", "k", "v", "mlp"))
            self.gate_down = torch.stack([g.down for g in self.gates])
            self.gate_fg = torch.stack([torch.cat((g.forget, g.gain)) for g in self.gates])
            self.gate_down16 = self.gate_down.bfloat16()
            self.gate_fg16 = torch.stack([torch.stack((g.forget, g.gain)) for g in self.gates]).bfloat16()
            self.gate_norms = torch.stack(self.in_norms + (self.mlp_norm,))
        self.attn_norms = torch.stack(self.in_norms[:1] if self.local else self.in_norms)


def attention_torch(q: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor, kpos: torch.Tensor, qpos: torch.Tensor,
                    rel: torch.Tensor, rel_proj: torch.Tensor, sinks: torch.Tensor, window: int | None) -> torch.Tensor:
    """The attention of one sequence, FP32 math: q [n, Hq, D], keys and values [L, Hkv, D] at positions kpos, query
    positions qpos [n], relative states rel FP32 [n, Hq, R], rel_proj FP32 [R, E], sinks FP32 [n, Hq]. A key at
    distance d = qpos - kpos is visible for 0 <= d (and d < window when given); it gets the bias rel . rel_proj[:, d]
    for d < E. Returns FP32 [n, Hq, D]."""
    n, hq, dim = q.shape
    hkv = kk.shape[1]
    rep = hq // hkv
    extent = rel_proj.shape[1]
    kf = kk.float().repeat_interleave(rep, dim=1)
    vf = vv.float().repeat_interleave(rep, dim=1)
    out = torch.empty(n, hq, dim, dtype=torch.float32, device=q.device)
    for c0 in range(0, n, QUERY_CHUNK):
        c1 = min(n, c0 + QUERY_CHUNK)
        d = qpos[c0:c1, None] - kpos[None, :]
        visible = d >= 0
        if window is not None:
            visible &= d < window
        scores = torch.einsum("chd,lhd->chl", q[c0:c1].float(), kf) * dim ** -0.5
        table = torch.einsum("chr,re->che", rel[c0:c1], rel_proj)
        index = d.clamp(0, extent - 1)[:, None, :].expand(-1, hq, -1)
        bias = table.gather(-1, index).masked_fill(((d < 0) | (d >= extent))[:, None, :], 0.0)
        scores = (scores + bias).masked_fill(~visible[:, None, :], float("-inf"))
        logits = torch.cat((scores, sinks[c0:c1, :, None].float()), dim=-1)
        probs = torch.softmax(logits, dim=-1)[..., :-1]
        out[c0:c1] = torch.einsum("chl,lhd->chd", probs, vf)
    return out


def _read_kv(t: torch.Tensor, scale: torch.Tensor | None, index) -> torch.Tensor:
    """Rows of a KV cache tensor as FP32 (INT8 rows times their scales)."""
    rows = t[index]
    if scale is None:
        return rows.float()
    return rows.float() * scale[index][..., None]


def _write_kv(t: torch.Tensor, scale: torch.Tensor | None, index, x: torch.Tensor) -> None:
    """Store rows x [n, heads, dim] in a KV cache tensor (INT8 with one FP32 scale per row and head, as the engine's
    KV format, or the tensor's dtype)."""
    if scale is None:
        t[index] = x.to(t.dtype)
        return
    q, sc = quantize_int8(x)
    t[index] = q
    scale[index] = sc


def _seq_keys(cache: ModelCache, ci: int, local: bool, step: StepInput, b: int, k: torch.Tensor, v: torch.Tensor,
              window: int):
    """The keys and values (FP32 [L, Hkv, D]) that sequence b's queries can see in cache index ci, with their positions,
    after the step's keys and values are written: a global visit's paged cache holds the whole context; a local visit's
    ring (row p % rows) holds the last positions, and the queries see the ring's last window - 1 positions before the
    step and the step's own keys."""
    s, e = step.query_start[b], step.query_start[b + 1]
    ctx = step.context_lens[b]
    group = cache.kv_groups["local" if local else "global"]
    j = group.index[ci]
    kt, vt = group.k[j], group.v[j]
    ks = group.k_scale[j] if group.k_scale is not None else None
    vs = group.v_scale[j] if group.v_scale is not None else None
    new = torch.arange(ctx, ctx + e - s, device=k.device)
    if local:
        slot = step.state_slots[b]
        rows = kt.shape[1]
        old = torch.arange(max(0, ctx - window + 1), ctx, device=k.device)
        at = (slot, old % rows)
        kk = torch.cat((_read_kv(kt, ks, at), k[s:e].float()))
        vv = torch.cat((_read_kv(vt, vs, at), v[s:e].float()))
        keep = slice(max(0, e - s - rows), e - s)
        put = (slot, new[keep] % rows)
        _write_kv(kt, ks, put, k[s:e][keep])
        _write_kv(vt, vs, put, v[s:e][keep])
        return kk, vv, torch.cat((old, new))
    bs = kt.shape[1]
    table = step.block_tables[b].long()
    _write_kv(kt, ks, (table[new // bs], new % bs), k[s:e])
    _write_kv(vt, vs, (table[new // bs], new % bs), v[s:e])
    every = torch.arange(ctx + e - s, device=k.device)
    at = (table[every // bs], every % bs)
    return _read_kv(kt, ks, at), _read_kv(vt, vs, at), every


class Inkling2TextModel(Qwen35TextModel):
    """The text model on one GPU (FP16), or on the CPU (FP32, the reference tests). layers: build only the first
    layers (tests and the probe). The output head and the sampling helpers are those of Qwen35TextModel; local_logits
    adds the softcap."""

    LORA_EMBED = "embed"
    LORA_HEAD = "unembed"

    def __init__(self, cfg: ModelConfig, ckpt: Checkpoint, device, dtype: torch.dtype = torch.float16,
                 par: Parallel = SINGLE, layers: int | None = None, keep_dense: bool = False):
        t = cfg.text
        ic: Inkling2Config = t.family_config
        self.cfg, self.ic, self.par, self.dtype, self.device = t, ic, par, dtype, torch.device(device)
        problems = tp_problems(t.family_config, par.size)
        if problems:
            raise ValueError("; ".join(problems))
        self.vocab_span = par.span(t.vocab_size, VOCAB_ALIGN)
        self.vocab_parts = [Parallel(r, par.size).span(t.vocab_size, VOCAB_ALIGN) for r in range(par.size)]
        self.lora_sites(t.hidden_size, t.vocab_size)
        self.vision = None
        self.loop = None
        self.gdn = []
        n = ic.num_layers if layers is None else layers
        self.visits = ic.visits(n)
        self.fast = self.device.type == "cuda" and dtype == torch.float16
        """Run the GPU path (the kernels of seventy/ops/inkling_model.py and seventy/ops/inkling.py); False: the
        PyTorch path (tests)."""
        self._entry_used = 0
        if self.fast:
            ckpt.pack_dense = True
            from .. import pinned

            self._entry_pool = pinned.empty((GRAPH_ENTRY_ROWS, 4), torch.int64)
        self.embed = to_device(_to_dtype(ckpt.tensor(f"{PREFIX}embed.weight"), dtype), device)
        self.embed_gguf = None
        self.embed_norm = _norm(ckpt, f"{PREFIX}embed_norm.weight", device)
        self.layers = [Inkling2Layer(ic, ckpt, i, dtype, device, keep_dense, par) for i in range(n)]
        from .moe import link_prefill_stage

        self.prefill_stage = link_prefill_stage([layer.mlp for layer in self.layers], [i for i, _ in self.visits])
        self.final_query = to_device(ckpt.tensor(f"{PREFIX}attn_res.output_query").float().reshape(1, -1), device)
        self.final_norm = _norm(ckpt, f"{PREFIX}norm.weight", device)
        core = ic.loop_end - ic.loop_start
        self.message_queries = None
        if ic.loop_passes > 1 and n > ic.loop_start:
            self.message_queries = to_device(message_queries(ckpt, core), device)
        self.lm_head = to_device(_to_dtype(ckpt.linear_part(f"{PREFIX}unembed", rows=self.vocab_span), dtype), device)
        self.lm_head_packed = None
        if self.device.type == "cuda" and dtype == torch.float16:
            from ..ops.kernels import DenseWeight
            from .layers import DENSE_Q8

            q8 = Linear.dense_q8(self.lm_head) if DENSE_Q8 else None
            self.lm_head_packed = q8 if q8 is not None else DenseWeight(self.lm_head)
            self.lm_head = None
            torch.cuda.empty_cache()

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        """The normed embeddings, FP32 [T, H]. The GPU path norms each row on its own (ops.inkling_model.rms), so
        that a row gets the same bits in a step of any number of rows."""
        return self._embed_norm(self.embed[ids])

    def _embed_norm(self, raw: torch.Tensor) -> torch.Tensor:
        """embed_tokens of the table rows raw."""
        eps = self.ic.rms_norm_eps
        if self.fast:
            from ..ops import inkling_model as ik

            def norm(x, w):
                return ik.rms(x.float(), f32=(eps, w))[0]
        else:
            def norm(x, w):
                return rms(x, eps, w)
        out = norm(raw, self.embed_norm)
        for rows, (w,) in _groups((self.embed_norm,)):
            out[rows] = norm(raw.index_select(0, rows), w)
        return out

    def lora_norms(self) -> dict[str, tuple[torch.Tensor, float]]:
        """The norms whose whole copies LoRA adapters can hold (Qwen35TextModel.lora_norms): the embedding norm, the
        attention input norms (attn_norm of a local layer, q/k/v_input_norm of a global one) and mlp_norm of each
        layer, also inside the message gates of looped layers (_gates_copies), and the final norm."""
        out = {"embed_norm": (self.embed_norm, 0.0), "norm": (self.final_norm, 0.0)}
        for i, layer in enumerate(self.layers):
            if layer.local:
                out[f"layers.{i}.attn_norm"] = (layer.in_norms[0], 0.0)
            else:
                for m, w in zip("qkv", layer.in_norms):
                    out[f"layers.{i}.{m}_input_norm"] = (w, 0.0)
            out[f"layers.{i}.mlp_norm"] = (layer.mlp_norm, 0.0)
        return out

    def step_inputs(self, step: StepInput) -> torch.Tensor:
        """The input rows of a step, FP32 [T, H]: the normed token embeddings (with the LoRA terms of the step's
        adapters on the embedding before the norm, as the reference adds them to the table rows), with the vision
        tower's embeddings (step.embeds) in place of the image tokens' rows (they skip the embedding norm, as in the
        reference)."""
        rows = self._embed_norm(self.lora_embedding(step.token_ids, self.embed[step.token_ids]))
        for start, image in step.embeds.items():
            rows[start : start + image.shape[0]] = image.to(rows.dtype)
        return rows

    def local_logits(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's FP32 logits [rows, vocabulary shard] with the softcap. The vocabulary is the checkpoint's
        padded one (vocab_size, a multiple of 64 that splits over the GPUs); the padding rows past
        unpadded_vocab_size, which no token has, get -inf."""
        out = super().local_logits(x.to(self.dtype))
        cap = self.ic.logit_softcap
        out = softcap(out, cap) if cap else out
        v0, v1 = self.vocab_span
        cut = self.ic.unpadded_vocab_size
        if v1 > cut:
            out[:, max(0, cut - v0) :] = float("-inf")
        return out

    @torch.inference_mode()
    def forward(self, step: StepInput, cache: ModelCache, capture: tuple[int, ...] = (), stash: dict | None = None,
                top: int = 0) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run one step. Returns the logits of step.logit_rows (or with top, head_top of them) and the captured visit
        inputs (FP32 [T, H], the partial block sum at the input of a visit, by visit index in the order of the forward
        pass; len(visits) captures the final-normed rows, in FP32 too): the features of the DSpark drafter."""
        if self.fast:
            return self._forward_fast(step, cache, capture, stash, top)
        ic = self.ic
        cur = self.step_inputs(step)
        blocks = BlockStates()
        tau = log_scale(step.positions[0], ic.log_floor, ic.log_alpha)
        captured = {}
        prelude = prelude_blocks = messages = None
        for v, (i, p) in enumerate(self.visits):
            if i == ic.loop_start and p == 0:
                prelude, prelude_blocks = cur, blocks.copy()
            elif i == ic.loop_start:
                bank = blocks.tail(len(prelude_blocks) + 1)
                core = self.message_queries.shape[0]
                messages = mix(bank, cur, self.message_queries.view(-1, ic.hidden_size)).view(-1, core, 4,
                                                                                             ic.hidden_size)
                cur, blocks = prelude, prelude_blocks.copy()
            if v in capture:
                captured[v] = cur
            msg = messages[:, i - ic.loop_start] if p > 0 else None
            cur = self._layer(self.layers[i], ic.cache_index(i, p), cur, blocks, msg, step, cache, tau, stash)
        mixed = mix(blocks, cur, self.final_query)[:, 0]
        x = rms(mixed, ic.rms_norm_eps, self.final_norm).to(self.dtype)
        for rows_c, (w,) in _groups((self.final_norm,)):
            x[rows_c] = rms(mixed.index_select(0, rows_c), ic.rms_norm_eps, w).to(self.dtype)
        if len(self.visits) in capture:
            captured[len(self.visits)] = x.float()
        rows = x[step.logit_rows]
        with self.head_rows():
            if top:
                return self.head_top(rows, top), captured
            return self.logits(rows, host=step.all_logits), captured

    def _forward_fast(self, step: StepInput, cache: ModelCache, capture: tuple[int, ...], stash: dict | None,
                      top: int) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """forward on the GPU with the kernels of seventy/ops/inkling_model.py: the normed block states in one buffer
        (FP32 [5, T, H]), the block attention residuals fused with the input norms, the message gates of all inputs of
        a visit in one call."""
        from ..ops import inkling_model as ik

        ic = self.ic
        cur = self.step_inputs(step)
        t, h = cur.shape
        blocks = torch.empty(ic.num_layers // ic.block_layers + 1, t, h, dtype=torch.float32, device=cur.device)
        n = 0
        tau = log_scale(step.positions[0], ic.log_floor, ic.log_alpha)
        captured = {}
        prelude = bank = None
        prelude_n = 0
        for v, (i, p) in enumerate(self.visits):
            if i == ic.loop_start and p == 0:
                prelude, prelude_n = cur, n
            elif i == ic.loop_start:
                kept = blocks[prelude_n + 1 : n].clone() if n > prelude_n + 1 else None
                bank = (kept, cur)
                cur, n = prelude, prelude_n
            if v in capture:
                captured[v] = cur
            msg = None
            if p > 0:
                msg = ik.mix(bank[0], bank[1], self.message_queries[i - ic.loop_start], query_major=True)[0]
            cur, n = self._layer_fast(self.layers[i], ic.cache_index(i, p), cur, blocks, n, msg, step, cache, tau,
                                      stash)
        x = ik.mix(blocks[:n] if n else None, cur, self.final_query, self.final_norm, mixed=False,
                   norm_eps=ic.rms_norm_eps)[1][:, 0]
        for rows_c, (w,) in _groups((self.final_norm,)):
            x[rows_c] = ik.mix(_rows(blocks[:n] if n else None, rows_c), cur.index_select(0, rows_c),
                               self.final_query, w, mixed=False, norm_eps=ic.rms_norm_eps)[1][:, 0]
        if len(self.visits) in capture:
            captured[len(self.visits)] = x.float()
        rows = x[step.logit_rows]
        with self.head_rows():
            if top:
                return self.head_top(rows, top), captured
            return self.logits(rows, host=step.all_logits), captured

    def _gates(self, layer: Inkling2Layer, which: slice, x: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        """Message gates `which` (of query, key, value, MLP) of x and msg (FP32 [G, T, H]): FP16 [G, T, H], normed with
        the inputs' norm weights; steps of up to FUSED_GATE_TOKENS tokens in two launches with BF16 weights."""
        from ..ops import inkling_model as ik

        from ..ops import kernels

        eps = self.ic.rms_norm_eps
        fused = ik.ROW_INVARIANT_GATE_TOKENS if kernels.ROW_INVARIANT else ik.FUSED_GATE_TOKENS
        if x.shape[1] <= fused:
            return ik.gates_fused(x, msg, layer.gate_down16[which], layer.gate_fg16[which], layer.gate_norms[which],
                                  eps)
        return ik.message_gates(x, msg, layer.gate_down[which], layer.gate_fg[which], layer.gate_norms[which], eps)

    def _gates_copies(self, layer: Inkling2Layer, which: slice, x: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        """_gates, and in a LoRA step whose adapters hold copies of the inputs' norms (ops.NORM_HOOK.norm_groups) the
        rows of each such mix from _gates on those rows with the mix's norm weights."""
        out = self._gates(layer, which, x, msg)
        groups = _groups(layer.in_norms + (layer.mlp_norm,))
        if not groups:
            return out
        saved = layer.gate_norms
        try:
            for rows, eff in groups:
                layer.gate_norms = torch.stack(eff)
                out[:, rows] = self._gates(layer, which, x.index_select(1, rows), msg.index_select(1, rows))
        finally:
            layer.gate_norms = saved
        return out

    def _attend_fast(self, layer: Inkling2Layer, ci: int, inputs: list, step: StepInput, cache: ModelCache,
                     stash) -> torch.Tensor:
        """The attention of a visit on the kernels of seventy/ops/inkling.py: the gated output FP16 [T, heads x head
        size]. Decode and verify steps (at most 16 new tokens per sequence) attend directly; longer steps attend in
        groups of 16 tokens, and a local visit's keys of the step go to chunk caches first, then to its ring."""
        from ..ops import attention_hd
        from ..ops import inkling as ka

        ic, a = self.ic, layer.attn
        qs, k, v = a.project(inputs[0], inputs[1], inputs[2])
        q_raw, gate, r_raw, sink = qs.split(a.splits, dim=-1)[:4]
        k_in, k_taps = (k, None) if a.local else (k[:, : a.kv], k[:, a.kv :])
        v_in, v_taps = (v, None) if a.local else (v[:, : a.kv], v[:, a.kv :])
        group = cache.kv_groups["local" if a.local else "global"]
        j = group.index[ci]
        kc, vc = group.k[j], group.v[j]
        ks, vs = (group.k_scale[j], group.v_scale[j]) if group.k_scale is not None else (None, None)
        conv_k, conv_v = cache.state_groups["conv_k"], cache.state_groups["conv_v"]
        k_state, v_state = conv_k.data[conv_k.index[ci]], conv_v.data[conv_v.index[ci]]
        if stash is not None:
            stash[("conv_k", ci)] = k_in
            stash[("conv_v", ci)] = v_in
        rows = step.max_query_len
        commit = stash is None
        scale = a.d ** -0.5
        qst, clt, sst = step.query_start_t, step.context_lens_t, step.state_slots_t
        common = (a.q_scale, a.rel_scale, a.k_conv.w, a.v_conv.w, k_state, v_state)
        direct = rows * a.hq // a.hkv <= ka.MAX_ROWS
        if not a.local:
            q, rel = ka.attn_prep(q_raw, r_raw, k_in, v_in, *common, kc, vc, ks, vs, qst, clt, sst, rows,
                                  kv_rows=step.kv_slots_t, k_taps=k_taps, v_taps=v_taps,
                                  log_scaling=(ic.log_alpha, ic.log_floor), commit=commit)
            if direct:
                return ka.attention(q, kc, vc, ks, vs, qst, clt, rows, scale, rel, a.proj_t, sink, gate,
                                    block_tables=step.block_tables, token_rows=ka.step_token_rows(step, q.shape[0]))
            if attention_hd.fits(a.d):
                return attention_hd.prefill_mma(q, kc, vc, step.block_tables, step.query_start, qst, clt, scale, ks,
                                                vs, (gate, gate.stride(0), a.d, 0), sink, rel, a.proj_t)
            g = ka.prefill_groups(step.query_start, step.context_lens, ka.MAX_ROWS * a.hkv // a.hq, q.device)
            return ka.attention(q, kc, vc, ks, vs, g["query_start"], g["context_lens"], ka.MAX_ROWS * a.hkv // a.hq,
                                scale, rel, a.proj_t, sink, gate, block_tables=step.block_tables,
                                table_rows=g["table_rows"])
        if direct:
            q, rel = ka.attn_prep(q_raw, r_raw, k_in, v_in, *common, kc, vc, ks, vs, qst, clt, sst, rows,
                                  ring=kc.shape[1], commit=commit)
            return ka.attention(q, kc, vc, ks, vs, qst, clt, rows, scale, rel, a.proj_t, sink, gate, window=ic.window,
                                ring_slots=sst, token_rows=ka.step_token_rows(step, q.shape[0], ring=True))
        t = q_raw.shape[0]
        chunk_k = torch.empty(t, a.hkv, a.d, dtype=kc.dtype, device=kc.device)
        chunk_v = torch.empty_like(chunk_k)
        chunk_ks = torch.empty(t, a.hkv, dtype=torch.float32, device=kc.device) if ks is not None else None
        chunk_vs = torch.empty_like(chunk_ks) if ks is not None else None
        q, rel = ka.attn_prep(q_raw, r_raw, k_in, v_in, *common, chunk_k, chunk_v, chunk_ks, chunk_vs, qst, clt, sst,
                              rows, commit=commit)
        tokens = ka.MAX_ROWS * a.hkv // a.hq
        g = ka.prefill_groups(step.query_start, step.context_lens, tokens, q.device, step.state_slots)
        out = ka.attention(q, kc, vc, ks, vs, g["query_start"], g["context_lens"], tokens, scale, rel, a.proj_t, sink,
                           gate, window=ic.window, ring_slots=g["ring_slots"],
                           chunk=(chunk_k, chunk_v, chunk_ks, chunk_vs, g["chunk_start"], g["chunk_row"]))
        ka.ring_store(kc, vc, ks, vs, chunk_k, chunk_v, chunk_ks, chunk_vs, step.query_start, step.context_lens,
                      step.state_slots)
        return out

    def _hidden_conv(self, conv: ShortConv, name: str, ci: int, x: torch.Tensor, add: torch.Tensor | None,
                     step: StepInput, cache: ModelCache, stash) -> torch.Tensor:
        """A hidden-size short convolution on the kernel (seventy/ops/inkling.py short_conv), FP32 out, plus add."""
        from ..ops import inkling as ka

        group = cache.state_groups[name]
        if stash is not None:
            stash[(name, ci)] = x
        return ka.short_conv(x, conv.w, group.data[group.index[ci]], step.query_start_t, step.context_lens_t,
                             step.state_slots_t, step.max_query_len, add=add, out_dtype=torch.float32,
                             commit=stash is None)

    def _layer_fast(self, layer: Inkling2Layer, ci: int, cur: torch.Tensor, blocks: torch.Tensor, n: int,
                    msg: torch.Tensor | None, step: StepInput, cache: ModelCache, tau: torch.Tensor,
                    stash) -> tuple[torch.Tensor, int]:
        """One layer visit on the GPU: (the new partial sum, the number of block states). msg: the visit's four
        messages FP32 [4, T, H] in passes after the first."""
        from ..ops import inkling_model as ik

        ic, a = self.ic, layer.attn
        eps = ic.rms_norm_eps
        states = blocks[:n] if n else None
        push = blocks[n] if layer.boundary else None
        if layer.attn_query is None:
            x16 = ik.rms(cur, (MIX_EPS, None) if push is not None else None, (eps, layer.in_norms[0]), out=push)[1]
            for rows, (w,) in _groups(layer.in_norms[:1]):
                x16[rows] = ik.rms(cur.index_select(0, rows), None, (eps, w))[1]
            inputs = [x16] * 3
        elif msg is None:
            x16 = ik.mix(states, cur, layer.attn_query, layer.attn_norms, mixed=False, cur_normed=push,
                         norm_eps=eps, query_major=True)[1]
            for rows, eff in _groups(layer.in_norms):
                x16[:, rows] = ik.mix(_rows(states, rows), cur.index_select(0, rows), layer.attn_query,
                                      torch.stack(eff[:1] if layer.local else eff), mixed=False, norm_eps=eps,
                                      query_major=True)[1]
            inputs = [x16[0]] * 3 if layer.local else list(x16.unbind(0))
        else:
            x = ik.mix(states, cur, layer.attn_query, cur_normed=push, query_major=True)[0]
            x = x.expand(3, -1, -1) if layer.local else x
            inputs = list(self._gates_copies(layer, slice(0, 3), x, msg[:3]).unbind(0))
        n += 1 if layer.boundary else 0
        out = self._attend_fast(layer, ci, inputs, step, cache, stash)
        cur = self._hidden_conv(layer.attn_conv, "conv_attn", ci, self.par.all_reduce(a.o_proj(a.owned(out))),
                                None if layer.boundary else cur, step, cache, stash)
        if msg is None:
            m16 = ik.mix(blocks[:n], cur, layer.mlp_query, layer.mlp_norm, mixed=False, norm_eps=eps)[1][:, 0]
            for rows, (w,) in _groups((layer.mlp_norm,)):
                m16[rows] = ik.mix(_rows(blocks[:n], rows), cur.index_select(0, rows), layer.mlp_query, w,
                                   mixed=False, norm_eps=eps)[1][:, 0]
        else:
            x = ik.mix(blocks[:n], cur, layer.mlp_query, query_major=True)[0]
            m16 = self._gates_copies(layer, slice(3, 4), x, msg[3:])[0]
        z = self.par.all_reduce(layer.mlp(m16))
        return self._hidden_conv(layer.mlp_conv, "conv_mlp", ci, z, cur, step, cache, stash), n

    @torch.inference_mode()
    def commit(self, step: StepInput, cache: ModelCache, stash: dict, commit_lens: torch.Tensor) -> None:
        """After a speculative verify step: the short convolution histories of every visit as if only the first
        commit_lens[b] rows of each sequence had run (stash: (group, cache index) -> the step's inputs)."""
        if self.fast:
            from ..ops import inkling as ka

            pairs = [(cache.state_groups[name].data[cache.state_groups[name].index[ci]], x)
                     for (name, ci), x in stash.items()]
            if pairs:
                entries = self._graph_entries(pairs) if torch.cuda.is_current_stream_capturing() else \
                    ka.conv_entries(pairs)
                ka.conv_commit(entries, step.query_start_t, step.context_lens_t, step.state_slots_t,
                               commit_lens.int())
            return
        lens = commit_lens.tolist()
        for (name, ci), x in stash.items():
            group = cache.state_groups[name]
            state = group.data[group.index[ci]]
            for b in range(step.num_seqs):
                if lens[b] > 0:
                    s = step.query_start[b]
                    _push_history(state, step, b, x[s : s + lens[b]])

    def _attend(self, layer: Inkling2Layer, ci: int, inputs: list, step: StepInput, cache: ModelCache,
                tau: torch.Tensor, stash) -> torch.Tensor:
        """The attention of a visit from its three normed inputs (FP16 [T, H]): the gated output, before the output
        projection, in the model dtype [T, heads x head size]."""
        ic, a = self.ic, layer.attn
        q, rel, gate, sinks, k, kt, vv, vt = a.qkv(*inputs)
        t = q.shape[0]
        k = conv_step(a.k_conv, k, step, cache, "conv_k", ci, kt.view(t, a.hkv, -1) if kt is not None else None,
                      stash)
        vv = conv_step(a.v_conv, vv, step, cache, "conv_v", ci, vt.view(t, a.hkv, -1) if vt is not None else None,
                       stash)
        q = l2_clip(q.view(t, a.hq, a.d), ic.qk_clip, a.q_scale)
        rel = l2_clip(rel.view(t, a.hq, a.r), ic.rel_clip, a.rel_scale)
        if not a.local:
            q = q * tau[:, None, None]
            rel = rel * tau[:, None, None]
        k = l2_clip(k.view(t, a.hkv, a.d), ic.qk_clip)
        vv = rms(vv.view(t, a.hkv, a.d), ic.rms_norm_eps)
        q, k, vv = q.to(self.dtype), k.to(self.dtype), vv.to(self.dtype)
        out = torch.empty(t, a.hq, a.d, dtype=torch.float32, device=q.device)
        for b in range(step.num_seqs):
            s, e = step.query_start[b], step.query_start[b + 1]
            if s == e:
                continue
            kk, vk, kpos = _seq_keys(cache, ci, a.local, step, b, k, vv, ic.window)
            out[s:e] = attention_torch(q[s:e], kk, vk, kpos, step.positions[0][s:e], rel[s:e], a.rel_proj,
                                       sinks[s:e].float(), ic.window if a.local else None)
        return (out.view(t, -1) * torch.sigmoid(gate.float())).to(self.dtype)

    def _graph_entries(self, pairs: list) -> tuple[torch.Tensor, int]:
        """The conv_commit entries of a step that a CUDA graph captures: the host fills the next slot of a pinned
        pool (made at load: no allocation of pinned memory during the capture), and the graph copies it to the
        device at each replay. The stash tensors keep their addresses in the graph's memory pool."""
        rows = [[st.data_ptr(), x.data_ptr(), x.stride(0), st.shape[1]] for st, x in pairs]
        n = len(rows)
        if self._entry_used + n > self._entry_pool.shape[0]:
            raise RuntimeError("the pool of convolution commit entries for CUDA graphs is full")
        host = self._entry_pool[self._entry_used : self._entry_used + n]
        self._entry_used += n
        host.copy_(torch.tensor(rows, dtype=torch.int64))
        dev = torch.empty(n, 4, dtype=torch.int64, device=self.device)
        dev.copy_(host, non_blocking=True)
        return dev, max(st.shape[1] for st, _ in pairs)

    def _layer(self, layer: Inkling2Layer, ci: int, cur: torch.Tensor, blocks: BlockStates, msg, step: StepInput,
               cache: ModelCache, tau: torch.Tensor, stash) -> torch.Tensor:
        """One layer visit (cache index ci): returns the new partial sum of the block; pushes the old one to blocks at
        a block's first layer."""
        ic, a = self.ic, layer.attn
        eps = ic.rms_norm_eps
        inp = cur
        if layer.attn_query is None:
            inputs = [cur.float()] * 3
        else:
            mixed = mix(blocks, cur, layer.attn_query)
            inputs = [mixed[:, 0]] * 3 if layer.local else list(mixed.unbind(1))
        if msg is not None:
            inputs = [layer.gates[j](inputs[j], msg[:, j]) for j in range(3)]
        normed = [rms(inputs[j], eps, layer.in_norms[j]).to(self.dtype) for j in range(3)]
        for rows, eff in _groups(layer.in_norms):
            for j in range(3):
                normed[j][rows] = rms(inputs[j].index_select(0, rows), eps, eff[j]).to(self.dtype)
        out = self._attend(layer, ci, normed, step, cache, tau, stash)
        y = conv_step(layer.attn_conv, self.par.all_reduce(a.o_proj(a.owned(out))), step, cache, "conv_attn", ci, None,
                      stash)
        if layer.boundary:
            blocks.push(inp)
            cur = y
        else:
            cur = inp + y
        mixed = mix(blocks, cur, layer.mlp_query)[:, 0]
        if msg is not None:
            mixed = layer.gates[3](mixed, msg[:, 3])
        normed = rms(mixed, eps, layer.mlp_norm).to(self.dtype)
        for rows, (w,) in _groups((layer.mlp_norm,)):
            normed[rows] = rms(mixed.index_select(0, rows), eps, w).to(self.dtype)
        z = self.par.all_reduce(layer.mlp(normed))
        z = conv_step(layer.mlp_conv, z, step, cache, "conv_mlp", ci, None, stash)
        return cur + z


def _history(state: torch.Tensor, step: StepInput, b: int) -> torch.Tensor:
    """The inputs before sequence b's rows, FP32 [lags, C] oldest first: its slot's history (zeros without
    context)."""
    h = state[step.state_slots[b]].float().T
    return h if step.context_lens[b] > 0 else torch.zeros_like(h)


def _push_history(state: torch.Tensor, step: StepInput, b: int, x: torch.Tensor) -> None:
    """Make the last inputs of sequence b, after rows x, its slot's history (state [slots + 1, C, lags])."""
    lags = state.shape[-1]
    state[step.state_slots[b]] = torch.cat((_history(state, step, b), x.float()), dim=0)[-lags:].T.to(state.dtype)


def conv_step(conv: ShortConv, x: torch.Tensor, step: StepInput, cache: ModelCache, name: str, ci: int,
              dyn: torch.Tensor | None, stash: dict | None) -> torch.Tensor:
    """A short convolution over the rows of every sequence of the step, FP32 [T, C]: each sequence's rows follow its
    history in the cache's state group `name` at cache index ci. Without stash the history becomes the last inputs;
    with stash (a verify step) it stays, and stash keeps the step's inputs for commit."""
    group = cache.state_groups[name]
    state = group.data[group.index[ci]]
    out = torch.empty(x.shape[0], conv.channels, dtype=torch.float32, device=x.device)
    for b in range(step.num_seqs):
        s, e = step.query_start[b], step.query_start[b + 1]
        if s == e:
            continue
        out[s:e] = conv(x[s:e], _history(state, step, b), dyn[s:e] if dyn is not None else None)
        if stash is None:
            _push_history(state, step, b, x[s:e])
    if stash is not None:
        stash[(name, ci)] = x.float()
    return out
