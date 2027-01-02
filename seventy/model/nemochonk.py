"""The Mistral 5 Nano text model (NemoChonk, seventy.families.nemochonk): 40 blocks of a mixer and an optional FFN on
three residual streams. docs/DESIGN.md (Mistral 5 Nano) describes it; tests/nemochonk_reference.py is the FP32
oracle.

- Residual streams: [tokens, 3, hidden] in FP32 on every rank. A read is the weighted sum of the streams
  (sigmoid(read_logit)) and an RMS norm; a write scales each stream by its retention and adds 2 sigmoid(write_logit)
  times the branch output.
- Gated DeltaProduct (GDP, "M"): q, three Householder keys and values per head, a causal convolution with SiLU, L2
  norms, a softplus log decay once per token, three delta-rule steps, the read after the last step, an RMS norm per
  head gated with silu(z).
- Sparse attention (DSA, "*"): the lightning indexer (LayerNorm on its input and keys, 4 heads, relu scores with
  per-token head weights) selects the top tokens; MQA (16 query heads, one K/V head of 256, no rotary) attends over
  them.
- Latent MoE ("E"): the router (sigmoid, load-balancing bias in score space, top 10, renormalized, routed_scale)
  and the routed experts (MXFP4, squared ReLU with a tanh clamp) read the block input; the experts work in a
  768-wide latent space (down projection, the weighted sum of the experts, an RMS norm, up projection). The shared
  expert reads the stream after the mixer.
- Dense FFN ("-"): w2 act(w1 x) with the same activation.

Tensor parallel: GDP heads, attention query heads, the shared expert and the dense FFN split over the ranks; the K/V
head and the indexer are on every rank; the routed experts split by expert (expert parallel), and their latent sums
meet in an all-reduce before the latent norm. Every block output is complete on every rank after its all-reduce, so
each rank keeps the full streams.

The math is ported from Mistral's vLLM fork (Apache-2.0): vllm/models/mistral/mistral_large5/nvidia/ (gdp.py,
indexer.py, sparse_mqa.py, moe.py, mlp.py, wide_residual.py, model.py), and from llama.cpp (MIT),
src/models/nemochonk.cpp.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .. import fallbacks, ops
from ..checkpoint import Checkpoint
from ..config import ModelConfig
from ..engine.cache import ModelCache
from ..engine.step import StepInput
from ..parallel import MLP_ALIGN, SINGLE, VOCAB_ALIGN, Parallel
from ..split import balanced
from ..upload import to_device
from .layers import LORA_HOOK, Linear, LoraSite, Source, _to_dtype, source_rows
from .qwen3_5 import FINAL, Qwen35TextModel, gguf_head, load_embedding

DSA_KERNELS = os.environ.get("SEVENTY_NANO_DSA", "1") != "0"
"""GPU steps run the DSA kernels (seventy.ops.dsa) when the library has them (SEVENTY_NANO_DSA=1), else PyTorch."""
FP8_MASTERS = os.environ.get("SEVENTY_NANO_FP8", "0") == "1"
"""Mistral's checkpoint stores its FP8 projections (DSA, indexer queries, dense FFN, MTP input) and shared experts
as 16-bit master weights with a power-of-two FP8 scale per 32 inputs (Checkpoint.has_masters). By default they stay
16-bit (FP16 copies of the masters: exact, as every BF16 weight of the engine). With SEVENTY_NANO_FP8=1 (engine
option --nano-fp8) they are rounded to FP8 E4M3 at load as Mistral's reference server does, for the FP8 block GEMM:
half the memory and the bytes per step of these layers, lossy (94 % of the values move, about 2.8 % of each weight's
norm). Modules that store FP8 values, and GGUF Q8_0 weights, always keep their blocks (exact)."""

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


SELECT_SPLIT = int(os.environ.get("SEVENTY_NANO_SELECT_SPLIT", "4096"))
"""Prefill steps on several GPUs whose longest row sees more than this many keys split the DSA selection by rows:
each rank selects for its share of the rows and an all-gather gives every rank all rows (DSAMixer.select; the same
selection as on one rank). SEVENTY_NANO_SELECT_SPLIT=0: every rank selects for all rows."""

SELECT_ROWS = 64
"""Steps of up to this many rows (decode and verify, also in CUDA graphs) select with one shared workspace
(select_workspace); larger steps (prefill) let the op size its own buffers."""
_SELECT_WORKSPACES: dict = {}


def select_workspace(kernel, step: StepInput, cache: ModelCache):
    """The DSA selection workspace of SELECT_ROWS rows, shared by the sparse-attention layers of a device (they run
    one after another), for the longest sequence that the step's block tables can hold (in CUDA graphs: the graphs'
    largest table). It is made, or made larger, outside the captures (the warm-up steps before them run the same
    tables), so that captured steps do not allocate it."""
    ld = step.block_tables.shape[1] * cache.block_size + SELECT_ROWS
    key = cache.device.index if cache.device.type == "cuda" else -1
    ws = _SELECT_WORKSPACES.get(key)
    if ws is None or ws.ld < ld:
        ws = kernel.SelectWorkspace(SELECT_ROWS, ld, cache.device)
        _SELECT_WORKSPACES[key] = ws
    return ws


def clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """relu(clamp tanh(x / clamp))^2 in FP32, in the dtype of x."""
    return torch.relu(clamp * torch.tanh(x.float() / clamp)).square().to(x.dtype)


def mxfp4_dequantize(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Values [..., rows, 2 * packed columns] of MXFP4 weights: byte j holds code 2j (low nibble) and 2j + 1 (high
    nibble); each group of 32 codes has an E8M0 scale 2^(byte - 127)."""
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2).long()
    values = table[codes].unflatten(-1, (-1, 32)) * torch.exp2(scale.float() - 127.0)[..., None]
    return values.flatten(-2).to(dtype)


def fp8_pow2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(E4M3 bytes uint8, FP32 scales) of the vectors in the last dimension of x, one power-of-two scale per vector:
    the smallest 2^e with max(|x|, 1e-10) / 2^e <= 448, as the reference's FP8 indexer."""
    scale = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-10) / 448.0)))
    codes = (x / scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes, scale


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm of the last dimension in FP32 (biased variance), in the dtype of x: one launch of
    seventy.ops.layer_norm for FP16 rows on the GPU."""
    if x.is_cuda and x.dtype == torch.float16 and x.dim() == 2 and x.is_contiguous() and weight.is_cuda:
        from ..ops.layer_norm import layer_norm as layer_norm_kernel

        return layer_norm_kernel(x, weight.float(), bias.float(), eps)
    return F.layer_norm(x.float(), (x.shape[-1],), weight, bias, eps).to(x.dtype)


class Projection(LoraSite):
    """A linear layer from checkpoint sources. On a GPU in FP16: the FP8 block-32 GEMM (seventy.model.latent_moe.
    BlockLinear) when every source is an MXFP8 module, else an FP16 weight for the dense GEMM kernel up to 64 rows
    and cuBLAS above (latent_moe.DenseFP16). GGUF Q8_0 weights keep their blocks on the same block kernel
    (latent_moe.gguf_q8_weight). Elsewhere (and for other GGUF types) a Linear. act: the clamped squared
    ReLU on the output (fused into the FP8 block GEMM; on FP16 weights the FP32 product goes through the same
    FP32 activation and one rounding to FP16, latent_moe.scale_act_f16, with no other temporaries). As a LoraSite
    (row_map, cols) it adds the LoRA terms of the step's adapters (LORA_HOOK) before the activation; in the Linear
    form the Linear adds them (the Projection then has no rows)."""

    def __init__(self, ckpt: Checkpoint, sources: list[Source], dtype, device, cols: tuple[int, int] | None = None,
                 keep_dense: bool = False, clamp: float = 0.0):
        self.block = None
        self.dense = None
        self.clamp = clamp
        self.cols = cols
        self.row_map, self.module_rows = source_rows(ckpt, sources)
        refused = ""
        cuda = torch.device(device).type == "cuda" and dtype == torch.float16 and not keep_dense
        masters = any(getattr(ckpt, "has_masters", lambda m: False)(s.module) for s in sources)
        if cuda and (FP8_MASTERS or not masters) and all(ckpt.kind(s.module) == "mxfp8" for s in sources):
            from ..ops.latent_moe import Fp8BlockWeight
            from .latent_moe import BlockLinear

            codes, exponents = [], []
            for s in sources:
                for r in s.rows or ((0, ckpt.out_rows(s.module)),):
                    c, e = ckpt.mxfp8_blocks(s.module, rows=r, cols=cols)
                    codes.append(c)
                    exponents.append(e)
            try:
                weight = Fp8BlockWeight.from_fp8(to_device(torch.cat(codes), device),
                                                 to_device(torch.cat(exponents).to(torch.int32) - 127, device))
                self.block = BlockLinear(weight)
                return
            except ValueError:
                from .latent_moe import MXFP8_IN_FP16

                refused = "+".join(src.module for src in sources)
                fallbacks.report(MXFP8_IN_FP16, refused)
        if cuda and hasattr(ckpt, "gguf_part"):
            from .latent_moe import BlockLinear, gguf_q8_weight

            weight = gguf_q8_weight(ckpt, [(s.module, r) for s in sources
                                           for r in (s.rows or ((0, ckpt.out_rows(s.module)),))], cols, device)
            if weight is not None:
                self.block = BlockLinear(weight)
                self.out_features = weight.n
                return
        if cuda and not hasattr(ckpt, "gguf_part") and all(ckpt.kind(s.module) in ("dense", "mxfp8") for s in sources):
            from .latent_moe import DenseFP16

            parts = [ckpt.linear_part(s.module, rows=r, cols=cols)
                     for s in sources for r in (s.rows or ((0, ckpt.out_rows(s.module)),))]
            weight = torch.cat(parts)
            if weight.shape[1] % 64 == 0 and weight.float().abs().max().item() <= 65504.0:
                from .latent_moe import _fp16

                self.dense = DenseFP16(to_device(_fp16(weight, refused), device))
                self.out_features = self.dense.n
                return
        self.linear = Linear(ckpt, sources, dtype, device, cols=cols, keep_dense=keep_dense)
        self.out_features = self.linear.out_features
        self.row_map, self.module_rows = [], {}

    def __call__(self, x: torch.Tensor, act: bool = False, out: torch.Tensor | None = None) -> torch.Tensor:
        """act(x W^T + the LoRA terms of the step's adapters) in the activation dtype; out: a tensor to write the
        result into (the result is returned)."""
        runtime = LORA_HOOK.runtime
        site = runtime.begin(self, x) if runtime is not None and self.row_map else None
        if site is None:
            return self._plain(x, act, out)
        if not act:
            y = self._plain(x, False, out)
            runtime.finish(site, y)
            return y
        from .latent_moe import act_with_terms

        x = x.contiguous()
        if self.block is not None:
            y = act_with_terms(runtime, site, self.block(x, out_fp32=True), self.block(x, act=1, clamp=self.clamp),
                               self.clamp)
        else:
            y = act_with_terms(runtime, site, self.dense(x, out_fp32=True), None, self.clamp)
        if out is not None:
            out.copy_(y)
            return out
        return y

    def _plain(self, x: torch.Tensor, act: bool, out: torch.Tensor | None) -> torch.Tensor:
        """act(x W^T) without LoRA terms (__call__)."""
        if self.block is not None:
            y = self.block(x.contiguous(), act=int(act), clamp=self.clamp)
        elif self.dense is not None and out is not None and not act:
            return self.dense(x.contiguous(), out=out)
        elif self.dense is not None and act and x.is_cuda:
            from ..ops.latent_moe import scale_act_f16

            y = scale_act_f16(self.dense(x.contiguous(), out_fp32=True), None, act=1, clamp=self.clamp)
        elif self.dense is not None:
            y = self.dense(x.contiguous())
            if act:
                y = clamped_relu2(y, self.clamp)
        else:
            y = self.linear(x, out=out if not act else None)
            if act:
                y = clamped_relu2(y, self.clamp)
            elif out is not None:
                return y
        if out is not None:
            out.copy_(y)
            return out
        return y


class Connection:
    """A reader (and, with write, a writer) of the residual streams: the factors sigmoid(read_logit), and
    2 sigmoid(write_logit) and the retentions 1 - max_forget sigmoid(-retention_logit), in FP32."""

    def __init__(self, ckpt: Checkpoint, prefix: str, max_forget: float, device, write: bool = True):
        self.read = torch.sigmoid(ckpt.tensor(f"{prefix}read_logit").float()).to(device)
        self.write_scale = self.retention = None
        if write:
            base = prefix.removesuffix("reader.")
            self.write_scale = (2.0 * torch.sigmoid(ckpt.tensor(f"{base}writer.write_logit").float())).to(device)
            retention = ckpt.tensor(f"{base}writer.discount.retention_logit").float()
            self.retention = (1.0 - max_forget * torch.sigmoid(-retention)).to(device)


def gdp_recurrence(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_decay: torch.Tensor, beta: torch.Tensor,
                   state: torch.Tensor) -> torch.Tensor:
    """The delta-rule steps of one sequence. q [T, H, K] (normed and scaled), k [T, H, S, K] (normed), v [T, H, S, V],
    log_decay [T, H], beta [T, H, S]; state [H, V, K] (FP32, updated in place). Per token: state *= exp(log_decay);
    for each step j: state += beta_j (v_j - state k_j) k_j^T; out = state q. Returns out [T, H, V] in FP32."""
    s = state.clone()
    out = torch.empty(q.shape[0], q.shape[1], v.shape[-1], dtype=torch.float32, device=q.device)
    qf, kf, vf, gf, bf = q.float(), k.float(), v.float(), log_decay.float(), beta.float()
    for t in range(q.shape[0]):
        s.mul_(torch.exp(gf[t])[:, None, None])
        for j in range(kf.shape[2]):
            kj = kf[t, :, j]
            err = vf[t, :, j] - torch.einsum("hvk,hk->hv", s, kj)
            s.add_(bf[t, :, j, None, None] * err[:, :, None] * kj[:, None, :])
        out[t] = torch.einsum("hvk,hk->hv", s, qf[t])
    state.copy_(s)
    return out


class GDPMixer:
    """The Gated DeltaProduct mixer of a block, with this rank's heads (seventy.split.balanced)."""

    def __init__(self, nano, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, eps: float, keep_dense: bool):
        dk, dv, steps = nano.gdp_k_dim, nano.gdp_v_dim, nano.householder
        h0, h1 = par.span(nano.gdp_heads)
        self.heads, self.dk, self.dv, self.steps, self.eps = h1 - h0, dk, dv, steps, eps
        self.lower = nano.decay_lower_bound
        self.in_proj = Projection(ckpt, [
            Source(f"{p}.wq", ((h0 * dk, h1 * dk),)),
            Source(f"{p}.wk", ((h0 * steps * dk, h1 * steps * dk),)),
            Source(f"{p}.wv", ((h0 * steps * dv, h1 * steps * dv),)),
            Source(f"{p}.wo_gate", ((h0 * dv, h1 * dv),)),
            Source(f"{p}.w_beta", ((h0 * steps, h1 * steps),)),
            Source(f"{p}.w_decay", ((h0, h1),)),
        ], dtype, device, keep_dense=keep_dense)
        self.out_proj = Projection(ckpt, [Source(f"{p}.wo")], dtype, device, cols=(h0 * dv, h1 * dv),
                                   keep_dense=keep_dense)
        conv = [ckpt.tensor(f"{p}.q_conv1d.weight")[h0 * dk : h1 * dk],
                ckpt.tensor(f"{p}.k_conv1d.weight")[h0 * steps * dk : h1 * steps * dk],
                ckpt.tensor(f"{p}.v_conv1d.weight")[h0 * steps * dv : h1 * steps * dv]]
        self.conv_weight = torch.cat(conv).float().to(device)
        self.a_log = ckpt.tensor(f"{p}.decay.A_log")[h0:h1].float().to(device)
        self.dt_bias = ckpt.tensor(f"{p}.decay.dt_bias")[h0:h1].float().to(device)
        self.norm = ckpt.tensor(f"{p}.o_norm.weight")[h0 * dv : h1 * dv].float().to(device)
        self.norm_span = (h0 * dv, h1 * dv)
        self.conv_dim = self.heads * (dk + steps * (dk + dv))

    def split(self, y: torch.Tensor):
        """(conv input, z, beta logits, decay logits) of the input projection's output, whose columns are
        [q | k | v | z | b | a] (seventy.ops.gdp_reference.GdpLayout)."""
        h, dv, steps = self.heads, self.dv, self.steps
        c = self.conv_dim
        z_end = c + h * dv
        return y[:, :c], y[:, c:z_end], y[:, z_end : z_end + h * steps], y[:, z_end + h * steps :]

    def __call__(self, x: torch.Tensor, step: StepInput, cache: ModelCache, layer: int,
                 stash: dict | None = None) -> torch.Tensor:
        y_all = stash.get("y_all") if stash is not None else None
        y = self.in_proj(x, out=y_all[self.gdp_index] if y_all is not None else None)
        if stash is not None:
            stash[layer] = y
        kernel = self.kernel_ops(y)
        if kernel is not None:
            groups = cache.state_groups

            def mixer(norm, commit):
                return kernel.gdp_mixer(y, self.layout, self.conv_weight, groups["gdp_conv"].views()[layer],
                                        groups["gdp"].views()[layer], self.a_log, self.dt_bias, norm,
                                        step.query_start, step.context_lens, step.state_slots, step.query_start_t,
                                        step.context_lens_t, step.state_slots_t, step.max_query_len, self.eps,
                                        commit=commit, decay_min=self.lower)

            copies = [(rows, mixer(w, False).index_select(0, rows)) for rows, (w,) in
                      (ops.NORM_HOOK.norm_groups((self.norm,), whole=True) if ops.NORM_HOOK is not None else ())]
            o = mixer(self.norm, stash is None)
            for rows, part in copies:
                o[rows] = part
            return self.out_proj(o)
        return self.out_proj(self.core(y, step, cache, layer, commit_lens=None, write=stash is None))

    def kernel_ops(self, y: torch.Tensor):
        """seventy.ops.gdp (the GDP kernels of csrc/gdp.cu and csrc/gdp_chunk.cu) for FP16 CUDA tensors, else None
        (the PyTorch path)."""
        if not (y.is_cuda and y.dtype == torch.float16):
            return None
        from ..ops import gdp
        from ..ops.gdp_reference import GdpLayout

        if getattr(self, "layout", None) is None:
            self.layout = GdpLayout(self.heads, self.steps, self.dk, self.dv)
        return gdp

    def commit_kernel(self, y: torch.Tensor, step: StepInput, cache: ModelCache, layer: int,
                      commit_lens: torch.Tensor) -> bool:
        """The commit pass of the GDP kernel (states after the first commit_lens[b] rows); False without the
        kernels."""
        kernel = self.kernel_ops(y)
        if kernel is None:
            return False
        groups = cache.state_groups
        kernel.gdp_recurrent(y, self.layout, self.conv_weight, groups["gdp_conv"].views()[layer],
                             groups["gdp"].views()[layer], self.a_log, self.dt_bias, None, step.query_start_t,
                             step.context_lens_t, step.state_slots_t, self.eps,
                             commit_lens=commit_lens.to(torch.int32), decay_min=self.lower)
        return True

    def core(self, y: torch.Tensor, step: StepInput, cache: ModelCache, layer: int, commit_lens: list[int] | None,
             write: bool = True) -> torch.Tensor:
        """The mixer from the input projection's output to the gated norm (before the output projection). Updates
        the conv and delta-rule states of each sequence after all its rows (write), after its first commit_lens[b]
        rows (a speculative commit), or not at all."""
        t = y.shape[0]
        h, dk, dv, steps = self.heads, self.dk, self.dv, self.steps
        conv_in, z, beta_logits, decay = self.split(y)
        conv_state = cache.state_groups["gdp_conv"].views()[layer]
        states = cache.state_groups["gdp"].views()[layer]
        out = torch.empty(t, h, dv, dtype=torch.float32, device=y.device)
        log_decay = -torch.exp(self.a_log) * F.softplus(decay.float() + self.dt_bias)
        if self.lower is not None:
            log_decay = log_decay.clamp_min(self.lower)
        beta = torch.sigmoid(beta_logits.float()).view(t, h, steps)
        starts, contexts, slots = step.query_start_t.tolist(), step.context_lens_t.tolist(), step.state_slots_t.tolist()
        for b in range(len(contexts)):
            s, e = starts[b], starts[b + 1]
            if e == s:
                continue
            slot = slots[b]
            keep = (e - s) if commit_lens is None else commit_lens[b]
            prev_conv = conv_state[slot : slot + 1].clone()
            seq = ops.causal_conv1d(conv_in[s:e].contiguous(), self.conv_weight, prev_conv, [0, e - s],
                                    [contexts[b]], [0])
            q, k, v = seq.split([h * dk, h * steps * dk, h * steps * dv], dim=-1)
            q = q.float().view(-1, h, dk)
            k = k.float().view(-1, h, steps, dk)
            v = v.float().view(-1, h, steps, dv)
            q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * dk ** -0.5
            k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
            state = states[slot].clone() if contexts[b] > 0 else torch.zeros_like(states[slot])
            after = state.clone()
            out[s:e] = gdp_recurrence(q, k, v, log_decay[s:e], beta[s:e], after)
            if commit_lens is None and not write:
                continue
            if keep == e - s:
                states[slot] = after
                conv_state[slot] = prev_conv[0]
            elif keep > 0:
                gdp_recurrence(q[:keep], k[:keep], v[:keep], log_decay[s : s + keep], beta[s : s + keep], state)
                states[slot] = state
                past = (conv_state[slot].float() if contexts[b] > 0
                        else torch.zeros_like(conv_state[slot], dtype=torch.float32))
                history = torch.cat((past, conv_in[s : s + keep].float().T), dim=1)
                conv_state[slot] = history[:, history.shape[1] - conv_state.shape[-1]:].to(conv_state.dtype)
        gate = z.float().view(t, h, dv)
        gated = out * F.silu(gate)
        normed = gated * torch.rsqrt(gated.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm.view(h, dv)
        return normed.reshape(t, h * dv).to(y.dtype)


def dsa_kernels_take(index_heads: int, index_dim: int) -> bool:
    """Whether the DSA kernels (seventy.ops.dsa) take an indexer of index_heads heads of index_dim values."""
    from ..ops import dsa

    return (index_heads, index_dim) == (dsa.INDEX_HEADS, dsa.INDEX_DIM)


def dsa_path_note(index_heads: int, index_dim: int) -> None:
    """Report the PyTorch path of DSA layers on a GPU (seventy.fallbacks): SEVENTY_NANO_DSA=0, or an indexer of
    another shape than the kernels take."""
    from ..ops import dsa

    if not DSA_KERNELS:
        fallbacks.report("SEVENTY_NANO_DSA=0: the DSA layers use PyTorch operations, which are much slower")
    elif not dsa_kernels_take(index_heads, index_dim):
        fallbacks.report(f"the DSA layers have an indexer of {index_heads} heads of {index_dim} values, and the DSA "
                         f"kernels take {dsa.INDEX_HEADS} heads of {dsa.INDEX_DIM}: these layers use PyTorch "
                         "operations, which are much slower")


class DSAMixer:
    """Sparse MQA with the lightning indexer. This rank computes its own query heads (16 split by HeadSplit.narrow);
    the K/V head and the indexer are on every rank."""

    def __init__(self, cfg, dsa, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense: bool):
        d = cfg.head_dim
        split = par.heads(cfg.num_heads, cfg.num_kv_heads).narrow()
        o0, o1 = split.own
        self.heads, self.head_dim = o1 - o0, d
        self.par = par
        self.top, self.index_heads, self.index_dim, self.index_eps = dsa.top, dsa.heads, dsa.head_dim, dsa.norm_eps
        self.qkv = Projection(ckpt, [Source(f"{p}.wq", ((o0 * d, o1 * d),)), Source(f"{p}.wk"), Source(f"{p}.wv")],
                              dtype, device, keep_dense=keep_dense)
        self.o_proj = Projection(ckpt, [Source(f"{p}.wo")], dtype, device, cols=(o0 * d, o1 * d),
                                 keep_dense=keep_dense)
        ip = f"{p}.indexer"
        self.index_q = Projection(ckpt, [Source(f"{ip}.wq_b")], dtype, device, keep_dense=keep_dense)
        self.index_kw = Projection(ckpt, [Source(f"{ip}.wk"), Source(f"{ip}.weights_proj")], dtype, device,
                                   keep_dense=keep_dense)
        self.q_norm = (ckpt.tensor(f"{ip}.q_input_norm.weight").float().to(device),
                       ckpt.tensor(f"{ip}.q_input_norm.bias").float().to(device))
        self.k_norm = (ckpt.tensor(f"{ip}.k_norm.weight").float().to(device),
                       ckpt.tensor(f"{ip}.k_norm.bias").float().to(device))
        self.scale = d ** -0.5
        self.weight_scale = (self.index_dim * self.index_heads) ** -0.5
        if torch.device(device).type == "cuda" and dtype == torch.float16:
            dsa_path_note(self.index_heads, self.index_dim)

    def projections(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(qkv(x), index_q(layer_norm(x))): both FP8 block products in one launch (latent_moe.fp8_block_gemm_group,
        the same bits) for up to 32 rows on the GPU, then the LoRA terms of the step's adapters on each (LORA_HOOK, as
        Projection.__call__ adds them); else two Projection calls."""
        normed = layer_norm(x, *self.q_norm, self.index_eps)
        for rows, (w, bias) in (ops.NORM_HOOK.norm_groups(self.q_norm) if ops.NORM_HOOK is not None else ()):
            normed[rows] = layer_norm(x.index_select(0, rows), w, bias, self.index_eps)
        a, b = self.qkv.block, self.index_q.block
        if x.is_cuda and a is not None and b is not None:
            from ..ops.latent_moe import Fp8BlockWeight, fp8_block_gemm_group, fp8_block_group_warps

            weights = [a.weight, b.weight]
            if (all(isinstance(w, Fp8BlockWeight) for w in weights)
                    and fp8_block_group_warps(x.shape[0], weights) is not None):
                qkv, index_q = fp8_block_gemm_group([(x.contiguous(), a.weight, False, 0, 0.0),
                                                     (normed.contiguous(), b.weight, False, 0, 0.0)])
                runtime = LORA_HOOK.runtime
                if runtime is not None:
                    for proj, inp, y in ((self.qkv, x, qkv), (self.index_q, normed, index_q)):
                        site = runtime.begin(proj, inp) if proj.row_map else None
                        if site is not None:
                            runtime.finish(site, y)
                return qkv, index_q
        return self.qkv(x), self.index_q(normed)

    def index_keys(self, kernel, index_q: torch.Tensor, kw: torch.Tensor, slots: torch.Tensor,
                   index_cache: torch.Tensor, index_scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """kernel.index_prep (seventy.ops.dsa) of the step's rows: (q8, w), and the indexer keys of kw into
        index_cache and index_scales at slots; in a LoRA step whose adapters hold copies of k_norm
        (ops.NORM_HOOK.norm_groups) again on the rows of each such mix with its weight and bias."""
        d = self.index_dim
        q8, w = kernel.index_prep(index_q, kw[:, :d], kw[:, d:], *self.k_norm, slots, index_cache, index_scales,
                                  self.index_eps)
        for rows, (kn, kb) in (ops.NORM_HOOK.norm_groups(self.k_norm) if ops.NORM_HOOK is not None else ()):
            part = kw.index_select(0, rows)
            q8[rows], w[rows] = kernel.index_prep(index_q.index_select(0, rows), part[:, :d], part[:, d:], kn, kb,
                                                  slots.index_select(0, rows), index_cache, index_scales,
                                                  self.index_eps)
        return q8, w

    def __call__(self, x: torch.Tensor, step: StepInput, cache: ModelCache, layer: int) -> torch.Tensor:
        t, d = x.shape[0], self.head_dim
        qkv, index_q = self.projections(x)
        kw = self.index_kw(x)
        group = cache.kv_groups["mqa"]
        k_cache, v_cache = group.views("k")[layer], group.views("v")[layer]
        k_scale = group.views("k_scale")[layer] if group.k_scale is not None else None
        v_scale = group.views("v_scale")[layer] if group.v_scale is not None else None
        index_cache = cache.kv_groups["index"].views("k")[layer]
        index_scales = cache.kv_groups["index_scale"].views("k")[layer] if "index_scale" in cache.kv_groups else None
        kernel = self.kernel_ops(x, index_scales)
        if kernel is not None:
            slots = step.kv_slots_t.int()
            q8, w = self.index_keys(kernel, index_q, kw, slots, index_cache, index_scales)
            hd = self.heads * d
            q = kernel.kv_prep(qkv[:, :hd], qkv[:, hd : hd + d], qkv[:, hd + d :], slots, k_cache, v_cache, k_scale,
                               v_scale)
            sel = self.select(kernel, q8, w, index_cache, index_scales, step, cache, k_cache.shape[1])
            o = kernel.attention(q, k_cache, v_cache, k_scale, v_scale, sel, step.block_tables, step.query_start_t,
                                 scale=self.scale)
            return self.o_proj(o)
        q = qkv[:, : self.heads * d].view(t, self.heads, d)
        k = qkv[:, self.heads * d : (self.heads + 1) * d].reshape(t, 1, d)
        v = qkv[:, (self.heads + 1) * d :].reshape(t, 1, d)
        index_q = index_q.view(t, self.index_heads, self.index_dim)
        index_k = layer_norm(kw[:, : self.index_dim], *self.k_norm, self.index_eps)
        for rows, (kn, kb) in (ops.NORM_HOOK.norm_groups(self.k_norm) if ops.NORM_HOOK is not None else ()):
            index_k[rows] = layer_norm(kw.index_select(0, rows)[:, : self.index_dim], kn, kb, self.index_eps)
        weights = kw[:, self.index_dim :].float() * self.weight_scale
        slots = step.kv_slots_t.long()
        ops.write_kv(k_cache, v_cache, k, v, slots, k_scale, v_scale)
        if index_scales is not None:
            from ..ops.dsa import store_index_keys

            codes, scales = fp8_pow2(index_k.float())
            store_index_keys(index_cache, index_scales, codes, scales, slots)
            q_codes, q_scales = fp8_pow2(index_q.float())
            index_q = q_codes.view(torch.float8_e4m3fn).float() * q_scales[..., None]
        else:
            index_cache.view(-1, self.index_dim)[slots] = index_k.to(index_cache.dtype)
        out = torch.empty(t, self.heads, d, dtype=x.dtype, device=x.device)
        block_size = k_cache.shape[1]
        starts, contexts = step.query_start_t.tolist(), step.context_lens_t.tolist()
        for b in range(len(contexts)):
            s, e = starts[b], starts[b + 1]
            if e == s:
                continue
            total = contexts[b] + e - s
            pos = torch.arange(total, device=x.device)
            rows = step.block_tables[b, pos // block_size].long() * block_size + pos % block_size
            keys = k_cache.view(-1, d)[rows].float()
            values = v_cache.view(-1, d)[rows].float()
            if k_scale is not None:
                keys = keys * k_scale.reshape(-1)[rows][:, None]
                values = values * v_scale.reshape(-1)[rows][:, None]
            qpos = torch.arange(contexts[b], total, device=x.device)
            visible = pos[None, :] <= qpos[:, None]
            allowed = visible
            if total > self.top:
                if index_scales is not None:
                    from ..ops.dsa import index_keys

                    k8, k_scales = index_keys(index_cache, index_scales, rows)
                    ik = k8 * k_scales[:, None]
                else:
                    ik = index_cache.view(-1, self.index_dim)[rows].float()
                scores = torch.einsum("thd,sd->ths", index_q[s:e].float(), ik).relu()
                scores = torch.einsum("ths,th->ts", scores, weights[s:e]).masked_fill(~visible, float("-inf"))
                picked = torch.zeros_like(visible).scatter_(1, scores.topk(self.top, dim=1).indices, True)
                wide = visible.sum(dim=1) > self.top
                allowed = torch.where(wide[:, None], picked & visible, visible)
            logits = torch.einsum("thd,sd->hts", q[s:e].float(), keys) * self.scale
            logits = logits.masked_fill(~allowed[None], float("-inf"))
            out[s:e] = torch.einsum("hts,sd->thd", torch.softmax(logits, dim=-1), values).to(x.dtype)
        return self.o_proj(out.view(t, self.heads * d))

    def select(self, kernel, q8: torch.Tensor, w: torch.Tensor, index_cache: torch.Tensor, index_scales: torch.Tensor,
               step: StepInput, cache: ModelCache, block_size: int) -> torch.Tensor:
        """The positions that every row of the step attends to (seventy.ops.dsa.select). Up to SELECT_ROWS rows: the
        shared workspace (CUDA graphs). More rows (prefill): the op's own work buffers, which it sizes by a byte
        budget; on several GPUs, when the longest row sees more than SELECT_SPLIT keys, each rank selects for its
        share of the rows and an all-gather joins the shares."""
        t = q8.shape[0]
        if t <= SELECT_ROWS:
            return kernel.select(q8, w, index_cache, index_scales, step.block_tables, step.query_start_t,
                                 step.context_lens_t, block_size, step.max_query_len,
                                 workspace=select_workspace(kernel, step, cache), top=self.top)
        par = self.par
        longest = max((c + step.query_start[b + 1] - step.query_start[b] for b, c in enumerate(step.context_lens)),
                      default=0)
        if par.size > 1 and SELECT_SPLIT and longest > max(SELECT_SPLIT, self.top) and t >= par.size * SELECT_ROWS:
            per = -(-t // par.size)
            r0, r1 = min(t, par.rank * per), min(t, (par.rank + 1) * per)
            part = kernel.select(q8[r0:r1], w[r0:r1], index_cache, index_scales, step.block_tables,
                                 step.query_start_t, step.context_lens_t, block_size, step.max_query_len, row0=r0,
                                 top=self.top)
            if r1 - r0 < per:
                part = torch.cat((part, part.new_full((per - (r1 - r0), self.top), -1)))
            joined = torch.empty(par.size * per, self.top, dtype=torch.int32, device=q8.device)
            torch.distributed.all_gather_into_tensor(joined, part)
            return joined[:t]
        return kernel.select(q8, w, index_cache, index_scales, step.block_tables, step.query_start_t,
                             step.context_lens_t, block_size, step.max_query_len, top=self.top)

    def kernel_ops(self, x: torch.Tensor, index_scales: torch.Tensor | None):
        """seventy.ops.dsa (the DSA kernels of csrc/dsa.cu) for FP16 CUDA tensors with the FP8 indexer key cache and
        an indexer of the kernels' shape (dsa_kernels_take), else None (the PyTorch path, reported at load)."""
        if not (x.is_cuda and x.dtype == torch.float16 and index_scales is not None and DSA_KERNELS):
            return None
        from ..ops import dsa

        return dsa if dsa_kernels_take(self.index_heads, self.index_dim) else None


class ReferenceLatentMoE:
    """The latent MoE of a block in PyTorch (the CPU path; GPUs run seventy.model.latent_moe.LatentMoE): the router,
    the latent projections and norm (on every rank), this rank's routed experts (MXFP4, kept packed) and its columns
    of the shared expert. __call__ returns this rank's partial sum of the block output (the routed output counts on
    rank 0 only)."""

    def __init__(self, nano, cfg, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense: bool):
        self.par, self.dtype, self.eps = par, dtype, cfg.rms_norm_eps
        self.top_k, self.routed_scale, self.clamp = nano.experts_per_token, nano.routed_scale, nano.clamp
        self.bias_on_logits = nano.bias_on_logits
        self.router = ckpt.tensor(f"{p}.gate.weight").float().to(device)
        self.bias = ckpt.tensor(f"{p}.router_biases").float().to(device) if nano.router_bias else None
        self.down = Linear(ckpt, [Source(f"{p}.routed_expert_down_proj")], dtype, device, keep_dense=keep_dense)
        self.up = Linear(ckpt, [Source(f"{p}.routed_expert_up_proj")], dtype, device, keep_dense=keep_dense)
        self.latent_norm = ckpt.tensor(f"{p}.routed_expert_norm.weight").float().to(device)
        s0, s1 = par.span(nano.expert_hidden * nano.shared_experts, MLP_ALIGN)
        self.shared_up = Linear(ckpt, [Source(f"{p}.shared_experts.w1", ((s0, s1),))], dtype, device,
                                keep_dense=keep_dense)
        self.shared_down = Linear(ckpt, [Source(f"{p}.shared_experts.w2")], dtype, device, cols=(s0, s1),
                                  keep_dense=keep_dense)
        self.e0, self.e1 = balanced(nano.num_experts, par.size, par.rank)
        stacks = {}
        for proj in ("w1", "w2"):
            for part in ("weight", "weight_scale"):
                rows = [ckpt.tensor(f"{p}.experts.{e}.{proj}.{part}") for e in range(self.e0, self.e1)]
                stacks[f"{proj}_{part}"] = to_device(torch.stack(rows).view(torch.uint8), device)
        self.w1, self.w1_scale = stacks["w1_weight"], stacks["w1_weight_scale"]
        self.w2, self.w2_scale = stacks["w2_weight"], stacks["w2_weight_scale"]

    def route(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(router logits FP32 [T, E], expert ids [T, k], weights FP32 [T, k]) of the routed input r."""
        logits = r.float() @ self.router.T
        scores = torch.sigmoid(logits)
        keys = scores
        if self.bias is not None:
            keys = logits + self.bias if self.bias_on_logits else scores + self.bias
        ids = keys.topk(self.top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        return logits, ids, weights / weights.sum(-1, keepdim=True) * self.routed_scale

    def latent_sum(self, latent: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """This rank's part of sum_e w_e W2_e act(W1_e latent), FP32 [T, latent]."""
        out = torch.zeros(latent.shape[0], latent.shape[1], dtype=torch.float32, device=latent.device)
        local = (ids >= self.e0) & (ids < self.e1)
        for expert in torch.unique(ids[local]).tolist():
            rows, slots = (ids == expert).nonzero(as_tuple=True)
            e = expert - self.e0
            up = mxfp4_dequantize(self.w1[e], self.w1_scale[e], self.dtype)
            down = mxfp4_dequantize(self.w2[e], self.w2_scale[e], self.dtype)
            hidden = clamped_relu2(latent[rows] @ up.T, self.clamp)
            out.index_add_(0, rows, weights[rows, slots, None] * (hidden @ down.T).float())
        return out

    def __call__(self, r: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        _, ids, weights = self.route(r)
        latent = self.down(r)
        mixed = self.par.all_reduce(self.latent_sum(latent, ids, weights))
        routed = self.up((mixed * torch.rsqrt(mixed.pow(2).mean(-1, keepdim=True) + self.eps)
                          * self.latent_norm).to(self.dtype))
        shared = self.shared_down(clamped_relu2(self.shared_up(f), self.clamp))
        return shared + routed if self.par.rank == 0 else shared


def latent_moe_layer(nano, cfg, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense: bool):
    """The latent MoE of a block: seventy.model.latent_moe.LatentMoE (MXFP4 experts on the tensor cores, FP8 block-32
    shared expert) on a GPU in FP16, with the device's pair buffers for the engine's prompt steps
    (LatentMoE.make_pair_buffers), else ReferenceLatentMoE. Both are called as layer(r, f)."""
    if torch.device(device).type == "cuda" and dtype == torch.float16 and not keep_dense:
        from .latent_moe import LatentMoE, nano_spec, prompt_rows

        layer = LatentMoE(nano_spec(cfg), ckpt, p, par, device)
        layer.make_pair_buffers(prompt_rows())
        return layer
    return ReferenceLatentMoE(nano, cfg, ckpt, p, par, dtype, device, keep_dense)


class DenseFFN:
    """w2 act(w1 x) with this rank's columns."""

    def __init__(self, nano, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense: bool):
        i0, i1 = par.span(nano.dense_hidden, MLP_ALIGN)
        self.up = Projection(ckpt, [Source(f"{p}.w1", ((i0, i1),))], dtype, device, keep_dense=keep_dense,
                             clamp=nano.clamp)
        self.down = Projection(ckpt, [Source(f"{p}.w2")], dtype, device, cols=(i0, i1), keep_dense=keep_dense)

    def __call__(self, r: torch.Tensor | None, f: torch.Tensor) -> torch.Tensor:
        return self.down(self.up(f, act=True))


class NanoLayer:
    """One block: the mixer with its connection and norm, the FFN (dense or latent MoE) with its connection and
    norm, and for a MoE block the routed reader and its norm."""

    def __init__(self, cfg, nano, ckpt: Checkpoint, index: int, par: Parallel, dtype, device, keep_dense: bool):
        block = nano.blocks[index]
        self.block, self.kind = block, block.kind
        p = f"layers.{block.mixer_sublayer}"
        self.attention_conn = Connection(ckpt, f"{p}.attention_connection.reader.", nano.max_forget, device)
        self.attention_norm = ckpt.tensor(f"{p}.attention_norm.weight").float().to(device)
        if block.mixer == "M":
            self.mixer = GDPMixer(nano, ckpt, f"{p}.attention", par, dtype, device, cfg.rms_norm_eps, keep_dense)
        else:
            self.mixer = DSAMixer(cfg, nano.dsa, ckpt, f"{p}.attention", par, dtype, device, keep_dense)
        self.mlp = self.ffn_conn = self.ffn_norm = self.shortcut_conn = self.shortcut_norm = None
        if block.ffn:
            f = f"layers.{block.ffn_sublayer}"
            self.ffn_conn = Connection(ckpt, f"{f}.ffn_connection.reader.", nano.max_forget, device)
            self.ffn_norm = ckpt.tensor(f"{f}.ffn_norm.weight").float().to(device)
            if block.ffn == "E":
                self.mlp = latent_moe_layer(nano, cfg, ckpt, p, par, dtype, device, keep_dense)
                self.shortcut_conn = Connection(ckpt, f"{p}.shortcut_moe_reader.", nano.max_forget, device,
                                                write=False)
                self.shortcut_norm = ckpt.tensor(f"{p}.shortcut_moe_pre_norm.weight").float().to(device)
            else:
                self.mlp = DenseFFN(nano, ckpt, f"{f}.ffn.ffn", par, dtype, device, keep_dense)


class NemoChonkTextModel(Qwen35TextModel):
    """The NemoChonk text model (module docstring). It keeps Qwen35TextModel's embedding, LM head and logits
    methods; forward runs the blocks on the residual streams."""

    def __init__(self, cfg: ModelConfig, ckpt: Checkpoint, device: torch.device | str,
                 dtype: torch.dtype = torch.float16, par: Parallel = SINGLE, layers: int | None = None,
                 keep_dense: bool = False):
        t = cfg.text
        nano = t.family_config
        self.cfg, self.nano, self.par, self.dtype, self.device = t, nano, par, dtype, torch.device(device)
        v0, v1 = par.span(t.vocab_size, VOCAB_ALIGN)
        self.vocab_span = (v0, v1)
        self.vocab_parts = [Parallel(r, par.size).span(t.vocab_size, VOCAB_ALIGN) for r in range(par.size)]
        self.lora_sites(t.hidden_size, t.vocab_size)
        self.embed, self.embed_gguf = load_embedding(ckpt, "tok_embeddings", v0, v1, dtype, device)
        count = t.num_layers if layers is None else layers
        self.layers = [NanoLayer(t, nano, ckpt, i, par, dtype, device, keep_dense) for i in range(count)]
        from .moe import finish_disk_tiers

        finish_disk_tiers([layer.mlp for layer in self.layers])
        self.readout = Connection(ckpt, "wide_residual_readout.", nano.max_forget, device, write=False)
        self.final_norm = ckpt.tensor("norm.weight").float().to(device)
        self.lm_head_packed = gguf_head(ckpt, "output", v0, v1, dtype, device)
        self.lm_head = None if self.lm_head_packed is not None else to_device(
            _to_dtype(ckpt.linear_part("output", rows=(v0, v1)), dtype), device)
        if self.lm_head is not None and self.device.type == "cuda" and dtype == torch.float16:
            from ..ops.kernels import DenseWeight
            from ..ops.latent_moe import Fp8BlockWeight
            from .layers import DENSE_Q8

            q8 = Fp8BlockWeight.from_q8(self.lm_head) if DENSE_Q8 and self.lm_head.shape[1] % 64 == 0 else None
            self.lm_head_packed = q8 if q8 is not None else DenseWeight(self.lm_head)
            self.lm_head = None
            torch.cuda.empty_cache()
        self.gdp = [layer.mixer for layer in self.layers if layer.kind == "linear_attention"]
        self.gdp_params = None
        for j, mixer in enumerate(self.gdp):
            mixer.gdp_index = j
        if self.gdp and self.device.type == "cuda":
            stacked = []
            for name in ("conv_weight", "a_log", "dt_bias"):
                both = torch.stack([getattr(m, name) for m in self.gdp])
                for j, m in enumerate(self.gdp):
                    setattr(m, name, both[j])
                stacked.append(both)
            self.gdp_params = tuple(stacked)
        self.loop = None
        self.gdn = []
        self.gdn_params = None
        self.gdn_visits = []
        self.gdn_slot = {}
        self.prefill_stage = None
        self.inv_freq = None
        self.vision = None

    def streams_op(self, streams: torch.Tensor, pending: tuple | None,
                   reads: list[tuple[torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
        """Apply the pending write (update, its Connection, and whether update holds only this GPU's partial sums) to
        the streams and return the normed reads: on several GPUs the all-reduce and the streams in one launch
        (CustomAllReduce.nano_streams), else par.all_reduce and seventy.ops.nano_streams (one launch on the GPU)."""
        from ..ops.nano_streams import nano_streams

        update, conn, partial = pending if pending is not None else (None, None, False)
        if partial and self.par.size > 1:
            custom = self.par.custom
            if custom is not None and update.is_cuda and self.dtype == torch.float16:
                outs = custom.nano_streams(update, streams, conn.retention, conn.write_scale, reads,
                                           self.cfg.rms_norm_eps)
                if outs is not None:
                    return self._read_copies(streams, reads, outs)
            update = self.par.all_reduce(update)
        outs = nano_streams(streams, update, conn.retention if conn else None, conn.write_scale if conn else None,
                            reads, self.cfg.rms_norm_eps, self.dtype)
        return self._read_copies(streams, reads, outs)

    def _read_copies(self, streams: torch.Tensor, reads: list, outs: list) -> list:
        """In a LoRA step whose adapters hold copies of a read's norm (ops.NORM_HOOK.norm_groups): the rows of each
        such mix of that read again from the updated streams with the mix's norm weight (nano_streams without a
        write). Returns outs."""
        from ..ops.nano_streams import nano_streams

        hook = ops.NORM_HOOK
        if hook is None:
            return outs
        for out, (factors, norm) in zip(outs, reads):
            for rows, (w,) in hook.norm_groups((norm,)):
                out[rows] = nano_streams(streams.index_select(0, rows).contiguous(), None, None, None,
                                         [(factors, w)], self.cfg.rms_norm_eps, self.dtype)[0]
        return outs

    def block(self, i: int, streams: torch.Tensor, pending: tuple | None, step: StepInput, cache: ModelCache,
              stash: dict | None) -> tuple:
        """Block i: applies the pending write of the block before, reads, runs the mixer and the FFN, and returns its
        own last write (this GPU's partial sums, Connection, True), which the next block (or the final readout)
        all-reduces and applies."""
        layer = self.layers[i]
        reads = [(layer.attention_conn.read, layer.attention_norm)]
        if layer.shortcut_conn is not None:
            reads.append((layer.shortcut_conn.read, layer.shortcut_norm))
        outs = self.streams_op(streams, pending, reads)
        x, r = outs[0], (outs[1] if len(outs) > 1 else None)
        early = None
        if r is not None and r.is_cuda and hasattr(layer.mlp, "begin"):
            early = layer.mlp.begin(r)
        if layer.kind == "linear_attention":
            m = layer.mixer(x, step, cache, i, stash)
        else:
            m = layer.mixer(x, step, cache, i)
        if layer.mlp is None:
            return m, layer.attention_conn, True
        if early is not None and self.par.size > 1:
            sums = layer.mlp.end(early)
            fused = self.streams_latent(streams, m, layer, sums)
            if fused is not None:
                f, z = fused
                return layer.mlp.finish(z, f), layer.ffn_conn, True
            (f,) = self.streams_op(streams, (m, layer.attention_conn, True), [(layer.ffn_conn.read, layer.ffn_norm)])
            z = layer.mlp.normalize(layer.mlp.reduce_sums(sums, self.par))
            return layer.mlp.finish(z, f), layer.ffn_conn, True
        (f,) = self.streams_op(streams, (m, layer.attention_conn, True), [(layer.ffn_conn.read, layer.ffn_norm)])
        if early is None:
            return layer.mlp(r, f), layer.ffn_conn, True
        return layer.mlp.finish(layer.mlp.end(early), f), layer.ffn_conn, True

    def streams_latent(self, streams: torch.Tensor, m: torch.Tensor, layer, sums: torch.Tensor):
        """The MoE block's second boundary in one launch on several GPUs: the all-reduce of the mixer output m with
        its write into the streams and the FFN read, and the all-reduce and norm of the experts' FP32 latent sums
        (CustomAllReduce.nano_streams_latent): (f, z), or None when it does not fit."""
        custom = self.par.custom
        if custom is None or self.dtype != torch.float16 or not m.is_cuda or ops.NORM_HOOK is not None:
            return None
        conn, mlp = layer.attention_conn, layer.mlp
        return custom.nano_streams_latent(m, streams, conn.retention, conn.write_scale,
                                          (layer.ffn_conn.read, layer.ffn_norm), self.cfg.rms_norm_eps, sums, mlp.norm,
                                          mlp.spec.eps)

    def lora_norms(self) -> dict[str, tuple]:
        """The norms whose whole copies LoRA adapters can hold (Qwen35TextModel.lora_norms): the norms of the
        streams' reads (attention, FFN, shortcut and final; _read_copies), the GDP mixers' o_norm (this rank's span),
        the DSA indexer's layer norms with their biases, and the latent MoE's routed_expert_norm."""
        out = {"norm": (self.final_norm, 0.0)}
        for layer in self.layers:
            p = f"layers.{layer.block.mixer_sublayer}"
            out[f"{p}.attention_norm"] = (layer.attention_norm, 0.0)
            if layer.ffn_norm is not None:
                out[f"layers.{layer.block.ffn_sublayer}.ffn_norm"] = (layer.ffn_norm, 0.0)
            if layer.shortcut_norm is not None:
                out[f"{p}.shortcut_moe_pre_norm"] = (layer.shortcut_norm, 0.0)
            m = layer.mixer
            if isinstance(m, GDPMixer):
                out[f"{p}.attention.o_norm"] = (m.norm, 0.0, m.norm_span)
            elif isinstance(m, DSAMixer):
                out[f"{p}.attention.indexer.q_input_norm"] = (m.q_norm[0], 0.0, None, m.q_norm[1])
                out[f"{p}.attention.indexer.k_norm"] = (m.k_norm[0], 0.0, None, m.k_norm[1])
            if getattr(layer.mlp, "norm", None) is not None and hasattr(layer.mlp, "normalize"):
                out[f"{p}.routed_expert_norm"] = (layer.mlp.norm, 0.0)
        return out

    def final_hidden(self, streams: torch.Tensor, pending: tuple | None = None) -> torch.Tensor:
        """The LM head's input: the pending write, then the readout of the streams with the final norm."""
        return self.streams_op(streams, pending, [(self.readout.read, self.final_norm)])[0]

    @torch.inference_mode()
    def forward(self, step: StepInput, cache: ModelCache, capture: tuple[int, ...] = (), stash: dict | None = None,
                top: int = 0) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run one step: the logits of step.logit_rows (or head_top of them), and the captured hidden states (block
        i: its output streams [T, 3, H]; FINAL: the final hidden states, the MTP's input). With stash (speculative
        verify) the GDP states stay as they are; commit() writes them for the accepted rows."""
        h = self.lora_embedding(step.token_ids, self.embed_tokens(step.token_ids))
        for start, rows in step.embeds.items():
            h[start : start + rows.shape[0]] = rows.to(h.dtype)
        streams = h.float()[:, None, :].repeat(1, self.nano.streams, 1).contiguous()
        if stash is not None and self.gdp_params is not None:
            width = self.gdp[0].in_proj.out_features
            stash["y_all"] = torch.empty(len(self.gdp), h.shape[0], width, dtype=torch.float16, device=h.device)
        captured = {}
        pending = None
        for i in range(len(self.layers)):
            pending = self.block(i, streams, pending, step, cache, stash)
            if i in capture:
                update, conn, partial = pending
                if partial:
                    update = self.par.all_reduce(update)
                    pending = (update, conn, False)
                captured[i] = streams * conn.retention[None, :, None] + conn.write_scale[None, :, None] * \
                    update.float()[:, None, :]
        x = self.final_hidden(streams, pending)
        if FINAL in capture:
            captured[FINAL] = x
        if top:
            with self.head_rows():
                return self.head_top(x[step.logit_rows], top), captured
        with self.head_rows():
            return self.logits(x[step.logit_rows], host=step.all_logits), captured

    @torch.inference_mode()
    def commit(self, step: StepInput, cache: ModelCache, stash: dict, commit_lens: torch.Tensor) -> None:
        """After a speculative verify step: write each GDP layer's states as if only the first commit_lens[b] rows of
        every sequence had run (from the input projections that the verify step kept in stash)."""
        y_all = stash.get("y_all")
        if y_all is not None and self.gdp_params is not None:
            kernel = self.gdp[0].kernel_ops(y_all[0])
            if kernel is not None:
                groups = cache.state_groups
                kernel.gdp_commit_layers(y_all, self.gdp[0].layout, groups["gdp_conv"].data, groups["gdp"].data,
                                         *self.gdp_params, step.query_start_t, step.context_lens_t,
                                         step.state_slots_t, commit_lens.to(torch.int32),
                                         decay_min=self.nano.decay_lower_bound)
                return
        lens = None
        for i, layer in enumerate(self.layers):
            if layer.kind != "linear_attention" or i not in stash:
                continue
            if layer.mixer.commit_kernel(stash[i], step, cache, i, commit_lens):
                continue
            lens = lens or [int(n) for n in commit_lens.tolist()]
            layer.mixer.core(stash[i], step, cache, i, commit_lens=lens)
