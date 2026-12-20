"""Gated DeltaProduct (GDP): the PyTorch reference, one token and one Householder step at a time, in FP32.

GDP is the linear attention of the `M` layers of Mistral 5 Nano. It is a gated delta rule with several delta-rule
steps (Householder steps) per token and one decay per token. This module is the definition that the CUDA kernels
(csrc/gdp.cu, csrc/gdp_chunk.cu) must match. The math follows Mistral's vLLM fork (Apache-2.0):
`vllm/models/nemotron_shortcut/nvidia/gdp_recur.py` (decode and verify) and
`vllm/models/mistral/mistral_large5/nvidia/gdp.py` (prefill and the checkpoint layout), and llama.cpp (MIT):
`src/models/nemochonk.cpp`.

Per sequence, value head h and token t, with the state S [Dv, Dk] (FP32) of head h:

- The convolution input of the token is [q (H * Dk) | k (H * nh * Dk) | v (H * nh * Dv)], H heads, nh Householder
  steps. The keys and values of a head are next to each other: column (h * nh + j) * Dk of k is the start of key j
  of head h (the layout of the consolidated checkpoint). A depthwise causal convolution over time (taps per
  channel, no bias) and SiLU give q_t, k_tj and v_tj.
- q_t = l2norm(q_t) / sqrt(Dk) and k_tj = l2norm(k_tj), with l2norm(x) = x * rsqrt(sum(x^2) + 1e-6).
- g_t = -exp(A_log) * softplus(a_t + dt_bias) (softplus(x) = x above 20), clamped to decay_min or more when a
  lower bound is set. beta_tj = sigmoid(b_tj).
- S = exp(g_t) * S. Then for j = 0 .. nh - 1: S = S + beta_tj * (v_tj - S k_tj) k_tj^T.
- o_t = S q_t.
- The output gate ("mamba2"): out_t = rms_norm(o_t * silu(z_t)) * w over each head's Dv values (eps of the model),
  with one weight per value column of every head.

Query and key heads are the same heads (n_qk_heads == n_v_heads in Nano).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .reference import causal_conv1d

DK = 128
DV = 64


@dataclass(frozen=True)
class GdpLayout:
    """The columns of one GDP layer's input projection output y [T, width] for `heads` local heads.

    y = [q (heads * dk) | k (heads * nh * dk) | v (heads * nh * dv) | z (heads * dv) | b (heads * nh) | a (heads)].
    k, v and b are head-major: Householder step j of head h is at (h * nh + j). The first `conv` columns are the
    convolution channels.
    """

    heads: int
    nh: int = 3
    dk: int = DK
    dv: int = DV

    @property
    def q_off(self) -> int:
        """First column of q."""
        return 0

    @property
    def k_off(self) -> int:
        """First column of k."""
        return self.heads * self.dk

    @property
    def v_off(self) -> int:
        """First column of v."""
        return self.k_off + self.heads * self.nh * self.dk

    @property
    def conv(self) -> int:
        """The number of convolution channels (q, k and v)."""
        return self.v_off + self.heads * self.nh * self.dv

    @property
    def z_off(self) -> int:
        """First column of the output gate z."""
        return self.conv

    @property
    def b_off(self) -> int:
        """First column of the beta logits b."""
        return self.z_off + self.heads * self.dv

    @property
    def a_off(self) -> int:
        """First column of the decay logits a."""
        return self.b_off + self.heads * self.nh

    @property
    def width(self) -> int:
        """The number of columns of y."""
        return self.a_off + self.heads


def gdp_gates(a: torch.Tensor, b: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
              decay_min: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The log decay g FP32 [T, H] = -exp(a_log) * softplus(a + dt_bias) (at least decay_min if it is set) and the
    write strengths beta FP32 [T, H, nh] = sigmoid(b), from a [T, H] and b [T, H * nh] (head-major)."""
    g = -torch.exp(a_log.float()) * F.softplus(a.float() + dt_bias.float())
    if decay_min is not None:
        g = g.clamp_min(decay_min)
    return g, torch.sigmoid(b.float()).view(b.shape[0], a.shape[1], -1)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    query_start: list[int],
    context_lens: list[int],
    state_slots: list[int],
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """The gated delta product, one token and one Householder step at a time.

    q: [T, H, Dk]; k: [T, H, nh, Dk]; v: [T, H, nh, Dv] (after the convolution, not normalized); g: [T, H];
    beta: [T, H, nh]. state: [slots, H, Dv, Dk] FP32, updated in place (a sequence with context length 0 starts
    from zero). Returns o [T, H, Dv] in out_dtype (default v.dtype).
    """
    scale = 1.0 / math.sqrt(q.shape[-1])
    qf = _l2norm(q.float()) * scale
    kf = _l2norm(k.float())
    vf = v.float()
    nh = k.shape[2]
    out = torch.empty(v.shape[0], v.shape[1], v.shape[3], dtype=out_dtype or v.dtype, device=v.device)
    for b in range(len(context_lens)):
        s, e = query_start[b], query_start[b + 1]
        slot = state_slots[b]
        S = state[slot].clone() if context_lens[b] > 0 else state.new_zeros(state.shape[1:])
        for t in range(s, e):
            S = S * torch.exp(g[t])[:, None, None]
            for j in range(nh):
                u = torch.einsum("hvk,hk->hv", S, kf[t, :, j])
                S = S + (beta[t, :, j][:, None] * (vf[t, :, j] - u))[:, :, None] * kf[t, :, j][:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, qf[t]).to(out.dtype)
        if e > s:
            state[slot] = S
    return out


def gdp_gated_norm(o: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The "mamba2" output gate: rms_norm(o * silu(z)) * weight over each head's Dv values.

    o, z: [T, H, Dv]; weight: [H * Dv] (one weight per value column of every head). Returns [T, H, Dv] in o.dtype.
    """
    x = o.float() * F.silu(z.float())
    x = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    return (x * weight.float().view(o.shape[1], o.shape[2])).to(o.dtype)


def gdp_layer(
    y: torch.Tensor,
    layout: GdpLayout,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    query_start: list[int],
    context_lens: list[int],
    state_slots: list[int],
    eps: float,
    decay_min: float | None = None,
) -> torch.Tensor:
    """One GDP mixer from its input projection output y [T, layout.width] to the input of the output projection
    [T, H * Dv] (in y.dtype).

    conv_weight: [layout.conv, taps]. conv_state: [slots, layout.conv, taps - 1] (the last inputs of each sequence),
    state: [slots, H, Dv, Dk] FP32; both are updated in place. a_log, dt_bias: [H]. norm_weight: [H * Dv]. The
    convolution output and o are rounded to y.dtype, where the kernels keep them in FP16.
    """
    t, lo = y.shape[0], layout
    h, nh, dk, dv = lo.heads, lo.nh, lo.dk, lo.dv
    x = causal_conv1d(y[:, : lo.conv].contiguous(), conv_weight, conv_state, query_start, context_lens, state_slots)
    q = x[:, : lo.k_off].view(t, h, dk)
    k = x[:, lo.k_off : lo.v_off].view(t, h, nh, dk)
    v = x[:, lo.v_off : lo.conv].view(t, h, nh, dv)
    g, beta = gdp_gates(y[:, lo.a_off : lo.width], y[:, lo.b_off : lo.a_off], a_log, dt_bias, decay_min)
    o = gated_delta_product(q, k, v, g, beta, state, query_start, context_lens, state_slots)
    z = y[:, lo.z_off : lo.b_off].view(t, h, dv)
    return gdp_gated_norm(o, z, norm_weight, eps).reshape(t, h * dv)
