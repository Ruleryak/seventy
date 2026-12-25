"""The MTP drafter of Mistral 5 Nano (NemoChonk): one shared layer that drafts the next tokens one after the other
(params.json mtp: one layer, depth 3), on the drafting schedule of seventy.model.mtp.MtpDrafter.

One pass over rows at positions p: e = rms(embed(token at p + 1), mtp_norm_e), h = rms(hidden at p, mtp_norm_h),
x = mtp_linear [e | h]; x2 = x + attention(rms(x, attention_norm)) (sparse attention with its own indexer and its own
K/V and indexer caches at cache index num_layers); out = rms(x2 + moe(rms(x2, ffn_norm), rms(x, shortcut_moe_pre_norm)),
mtp_norm). The routed experts read the layer input x (the shortcut), the shared expert x2. out predicts the token at
p + 2 through the target's LM head (the drafts read an NVFP4 copy of it, draft_head), and the next pass takes it as its
hidden. The hidden of the first pass is the target's final hidden state (after the readout of the streams and the
final norm).

The math is ported from Mistral's vLLM fork (Apache-2.0), vllm/models/mistral/mistral_large5/nvidia/mtp.py, and
llama.cpp (MIT), src/models/nemochonk.cpp (build_mtp).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from ..checkpoint import Checkpoint
from ..engine.step import StepInput
from ..parallel import SINGLE, Parallel
from .layers import Source
from .mtp import MtpConfig, MtpDrafter
from .nemochonk import DSAMixer, Projection, latent_moe_layer


FUSED_NORMS = os.environ.get("SEVENTY_NANO_MTP_FUSED", "1") != "0"
"""On the GPU the MTP layer takes the RMS norm kernel with FP16 residual sums (NanoMtpDrafter._run_fused);
SEVENTY_NANO_MTP_FUSED=0: the FP32 PyTorch steps of run."""
MOE_OVERLAP = os.environ.get("SEVENTY_NANO_MTP_OVERLAP", "1") != "0"
"""On the GPU the routed experts of the MTP layer (they read only the layer input x) run on a side stream beside the
sparse attention (LatentMoE.begin and end, as the target's blocks do): the same launches and values in another order;
SEVENTY_NANO_MTP_OVERLAP=0: after the attention."""


def draft_head(target, dtype, device: torch.device):
    """The drafts' copy of the target's LM head shard: NVFP4 (seventy.model.mtp._nvfp4_head, a quarter of the FP16
    head's bytes) when the head is an FP16 DenseWeight, 8-bit blocks (--dense-q8) or GGUF blocks on a GPU, the head
    itself when it is NVFP4 already (a GemmWeight: GGUF NVFP4 blocks), else None (the drafts use the target's head).
    The drafts only propose tokens: the target's own head verifies them, so the output does not change.
    SEVENTY_MTP_HEAD=fp16 keeps the FP16 head for the drafts."""
    from ..nvfp4 import GemmWeight
    from ..ops.kernels import DenseWeight
    from ..ops.latent_moe import Fp8BlockWeight
    from .mtp import _nvfp4_head

    packed = getattr(target, "lm_head_packed", None)
    if device.type != "cuda" or dtype != torch.float16 or os.environ.get("SEVENTY_MTP_HEAD", "nvfp4") == "fp16":
        return None
    if isinstance(packed, GemmWeight):
        return packed
    if isinstance(packed, DenseWeight):
        return _nvfp4_head(packed)
    if isinstance(packed, Fp8BlockWeight):
        return _nvfp4_from_blocks(packed)
    if getattr(packed, "gguf", None):
        return _nvfp4_from_gguf(packed)
    return None


def _nvfp4_from_gguf(lin, rows: int = 1024):
    """An NVFP4 copy (one global scale) of an output head shard kept in GGUF blocks (a layers.Linear of
    qwen3_5.gguf_head), from its FP16 values (kernels.gguf_dequant), row chunk by row chunk."""
    from .. import nvfp4
    from ..ops import kernels

    def count(w) -> int:
        return w.n if isinstance(w, kernels.DenseWeight) else w.shape[0]

    spans = [(w, kind, k, s, min(s + rows, count(w))) for w, kind, k in lin.gguf for s in range(0, count(w), rows)]

    def part(w, kind, k, a, b) -> torch.Tensor:
        if kind != "F16":
            return kernels.gguf_dequant(w[a:b], kind, k)
        return (kernels.dense_unpack(w) if isinstance(w, kernels.DenseWeight) else w)[a:b]

    amax = max(part(*x).float().abs().amax() for x in spans)
    scale = float(448.0 * 6.0 / amax)
    return nvfp4.pack_for_gemm([nvfp4.quantize(part(*x), scale) for x in spans])


def _nvfp4_from_blocks(w, rows: int = 1024):
    """An NVFP4 copy (one global scale) of an output head shard kept in 8-bit blocks (--dense-q8:
    ops.latent_moe.Fp8BlockWeight), from its values in FP16, row chunk by row chunk."""
    from .. import nvfp4

    scaled = w.scaled_fp16()
    col = w.col_scale[: w.n]

    def part(start: int) -> torch.Tensor:
        stop = min(start + rows, w.n)
        return (scaled[start:stop].float() * col[start:stop, None]).half()

    amax = max(part(s).float().abs().amax() for s in range(0, w.n, rows))
    scale = float(448.0 * 6.0 / amax)
    out = nvfp4.pack_for_gemm([nvfp4.quantize(part(s), scale) for s in range(0, w.n, rows)])
    del scaled
    return out


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight).to(dtype)


class NanoMtpDrafter(MtpDrafter):
    """The NemoChonk MTP layer as a drafter (module docstring). tokens: drafts per step."""

    def __init__(self, path: str | Path, target, device, dtype=torch.float16, par: Parallel = SINGLE,
                 tokens: int = 3):
        t = target.cfg
        nano = t.family_config
        self.target, self.par, self.device, self.dtype = target, par, torch.device(device), dtype
        self.cfg = MtpConfig(block=tokens + 1, layer=t.num_layers)
        self.eps = t.rms_norm_eps
        p = "mtp_layers.0"
        with Checkpoint(Path(path)) as ckpt:
            if "mtp_linear.weight" not in ckpt:
                raise ValueError(f"{path} has no MTP layer (mtp_linear.weight)")
            self.fc = Projection(ckpt, [Source("mtp_linear")], dtype, device)
            norms = {"e": "mtp_norm_e.weight", "h": "mtp_norm_h.weight", "out": "mtp_norm.weight",
                     "attention": f"{p}.attention_norm.weight", "ffn": f"{p}.ffn_norm.weight",
                     "shortcut": f"{p}.shortcut_moe_pre_norm.weight"}
            self.norms = {k: ckpt.tensor(name).float().to(device) for k, name in norms.items() if name in ckpt}
            self.attn = DSAMixer(t, nano.mtp_dsa or nano.dsa, ckpt, f"{p}.attention", par, dtype, device, False)
            self.mlp = latent_moe_layer(nano, t, ckpt, p, par, dtype, device, False)
        self.shortcut = nano.mtp_shortcut and "shortcut" in self.norms
        self.head = draft_head(target, dtype, self.device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def run(self, tokens: torch.Tensor, hidden: torch.Tensor, step: StepInput, cache) -> torch.Tensor:
        """One MTP pass over the rows of step (module docstring). Writes the MTP keys, values and indexer keys of the
        rows; returns the normed output of all rows."""
        dt, eps, n = self.dtype, self.eps, self.norms
        if hidden.is_cuda and dt == torch.float16 and FUSED_NORMS:
            return self._run_fused(tokens, hidden, step, cache)
        e = _rms(self.target.embed_tokens(tokens), n["e"], eps, dt)
        h = _rms(hidden, n["h"], eps, dt)
        x = self.fc(torch.cat((e, h), dim=-1))
        attention = self.par.all_reduce(self.attn(_rms(x, n["attention"], eps, dt), step, cache, self.cfg.layer))
        after = x.float() + attention.float()
        f = _rms(after, n["ffn"], eps, dt)
        r = _rms(x, n["shortcut"], eps, dt) if self.shortcut else f
        out = after + self.par.all_reduce(self._moe_part(r, f)).float()
        return _rms(out, n["out"], eps, dt)

    def _moe_part(self, r: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """This rank's partial output of the MoE for the routed input r and the shared input f."""
        mlp = self.mlp
        if self.par.size > 1 and r.is_cuda and r.shape[0] and hasattr(mlp, "reduce_sums"):
            return mlp.finish(mlp.normalize(mlp.reduce_sums(mlp.routed_sums(r), self.par)), f)
        return mlp(r, f)

    def _run_fused(self, tokens: torch.Tensor, hidden: torch.Tensor, step: StepInput, cache) -> torch.Tensor:
        """run on the GPU with the RMS norm kernel (seventy.ops.rms_norm, the residual add fused into the norm): six
        launches for the norms instead of about thirty PyTorch steps. The two residual sums of the layer are FP16
        here (FP32 in run), so the drafts can change a little; the target verifies every draft. The routed experts
        run beside the attention (MOE_OVERLAP)."""
        from .. import ops

        eps, n = self.eps, self.norms
        e, _ = ops.rms_norm(self.target.embed_tokens(tokens).contiguous(), n["e"], eps)
        h, _ = ops.rms_norm(hidden.contiguous(), n["h"], eps)
        x = self.fc(torch.cat((e, h), dim=-1))
        a, _ = ops.rms_norm(x, n["attention"], eps)
        r = ops.rms_norm(x, n["shortcut"], eps)[0] if self.shortcut else None
        early = None
        if MOE_OVERLAP and r is not None and r.shape[0] and hasattr(self.mlp, "begin"):
            early = self.mlp.begin(r)
        attention = self.par.all_reduce(self.attn(a, step, cache, self.cfg.layer))
        f, after = ops.rms_norm(attention, n["ffn"], eps, residual=x)
        if early is not None:
            routed = self.mlp.end(early)
            if self.par.size > 1:
                routed = self.mlp.normalize(self.mlp.reduce_sums(routed, self.par))
            part = self.mlp.finish(routed, f)
        else:
            part = self._moe_part(r if r is not None else f, f)
        out, _ = ops.rms_norm(self.par.all_reduce(part), n["out"], eps, residual=after)
        return out
