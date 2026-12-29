"""MTP drafter: the multi-token prediction layer of the target checkpoint (mtp.*). It drafts k
tokens one after the other (greedy) and shares the target's embeddings and LM head.

One pass over rows at positions p: e = rms_norm(embed(token at p + 1), pre_fc_norm_embedding), h = rms_norm(hidden
at p, pre_fc_norm_hidden), x = fc([e, h]), then one decoder layer (full attention with an output gate and its own
KV cache at layer index num_layers, then the MLP), then rms_norm(x, mtp.norm). That output predicts the token at
p + 2 (through the LM head), and the next pass takes it as its hidden. The hidden at p of the first pass is the
target's final-normed output at p (the LM head's input).

After a speculative verify of [anchor, d1 .. dk] at positions P .. P + k with n accepted drafts, a catch-up pass
over all k + 1 rows (row i: the token at P + i + 1, hidden: the target's output of row i) writes the MTP keys and
values at P .. P + k. Rows past n are written again by the next step before anything reads them. The output of row
n gives d1 (the token at P + n + 2), and k - 1 one-row passes at P + n + 1 .. P + n + k - 1 give d2 .. dk. After a
prefill, one pass over the prompt rows (token: the next prompt token) writes the MTP keys and values of the
prompt. When the prefill stops one token before the end of the prompt (the prompt snapshot: the last prompt token runs
in the next step), that pass already took the last prompt token at the last prefill row, and its output there gives
the first draft; else the first draft is one pass over the last prompt row with the sampled token. Then k - 1 one-row
passes.

The MTP layer's dense weights are rounded to NVFP4 for the NVFP4 GEMM (a quarter of the FP16 weight traffic of each
draft pass), and the drafts take the argmax of an NVFP4 copy of the target's LM head shard. Greedy on the release
prompts, the NVFP4 head accepts as many drafts as an FP8 copy and as an NVFP4 head whose top 32 candidates are
scored again in FP16, and it is the fastest.

The drafts are greedy: the draft distribution is one-hot, so lossless rejection sampling accepts a draft with the
target's probability of it, and the output distribution stays the target's.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

from .. import ops
from ..checkpoint import Checkpoint
from ..engine.step import StepInput
from ..parallel import SINGLE, Parallel
from .layers import Linear, Source
from .qwen3_5 import FINAL, MLP, AttentionLayer, _norm_weight


STEP_ROWS_KERNEL = os.environ.get("SEVENTY_STEP_ROWS", "1") != "0"
"""CUDA steps of the drafters and the speculative graphs make their device inputs (kv slots, positions, row
indices) in one launch (kernels.step_rows, the same values); SEVENTY_STEP_ROWS=0: PyTorch steps."""


@dataclass(frozen=True)
class MtpConfig:
    block: int
    layer: int
    top_k: int = 1
    window: int = 1 << 30
    target_layers: tuple[int, ...] = (FINAL,)


@dataclass
class Draft:
    tokens: torch.Tensor
    probs: torch.Tensor
    candidates: torch.Tensor


def _dense_rows(w, start: int, stop: int) -> torch.Tensor:
    """Rows [start, stop) (multiples of 32) of a packed FP16 DenseWeight as a dense FP16 tensor."""
    from ..ops.kernels import _LANES

    inv = torch.empty(32, dtype=torch.long)
    inv[torch.tensor(_LANES)] = torch.arange(32)
    blk = w.wpk[start // 32 : stop // 32].permute(0, 2, 1, 3)[:, inv.to(w.wpk.device)]
    return blk.reshape(-1, w.k)


def _nvfp4_head(w, rows: int = 1024):
    """An NVFP4 copy of a packed FP16 LM head shard (one global scale), packed for the NVFP4 GEMM."""
    from .. import nvfp4

    n = w.n
    amax = max(_dense_rows(w, s, min(s + rows, w.n_padded)).float().abs().amax() for s in range(0, w.n_padded, rows))
    scale = float(448.0 * 6.0 / amax)
    parts = [nvfp4.quantize(_dense_rows(w, s, min(s + rows, w.n_padded))[: max(0, min(rows, n - s))], scale)
             for s in range(0, w.n_padded, rows) if s < n]
    return nvfp4.pack_for_gemm(parts)


class MtpDrafter:
    method = "MTP"
    """The drafter method that /info reports (draft_method)."""

    def __init__(self, path: str | Path, target, device, dtype=torch.float16, par: Parallel = SINGLE,
                 tokens: int = 4):
        t = target.cfg
        self.target, self.par, self.device, self.dtype = target, par, torch.device(device), dtype
        self.cfg = MtpConfig(block=tokens + 1, layer=t.num_layers)
        self.eps = t.rms_norm_eps
        with Checkpoint(Path(path)) as ckpt:
            if "mtp.fc.weight" not in ckpt:
                raise ValueError(f"{path} has no MTP layer (mtp.fc.weight)")
            self.fc = Linear(ckpt, [Source("mtp.fc")], dtype, device, quantize=True)
            self.attn = AttentionLayer(t, ckpt, "mtp.layers.0.self_attn", par, dtype, device, False, quantize=True)
            if t.is_moe:
                from .moe import MoE

                self.mlp = MoE(t, ckpt, "mtp.layers.0.mlp", par, dtype, device, False)
            else:
                self.mlp = MLP(t, ckpt, "mtp.layers.0.mlp", par, dtype, device, False, quantize=True)
            self.input_norm = _norm_weight(ckpt, "mtp.layers.0.input_layernorm.weight", device, 1.0)
            self.post_norm = _norm_weight(ckpt, "mtp.layers.0.post_attention_layernorm.weight", device, 1.0)
            self.pre_e = _norm_weight(ckpt, "mtp.pre_fc_norm_embedding.weight", device, 1.0)
            self.pre_h = _norm_weight(ckpt, "mtp.pre_fc_norm_hidden.weight", device, 1.0)
            self.norm = _norm_weight(ckpt, "mtp.norm.weight", device, 1.0)
        self.attn.inv_freq = target.inv_freq
        self.attn.rope_scale = getattr(target, "rope_scale", 1.0)
        self.head = None
        if (self.device.type == "cuda" and dtype == torch.float16 and target.lm_head_packed is not None
                and not isinstance(target.lm_head_packed, Linear)):
            from ..nvfp4 import GemmWeight

            packed = target.lm_head_packed
            self.head = packed if isinstance(packed, GemmWeight) else _nvfp4_head(packed)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def allocate(self, num_slots: int) -> None:
        """The MTP keys and values live in the KV cache blocks (layer cfg.layer); no state per slot."""

    def release_slots(self) -> None:
        """No state per slot (see allocate)."""

    def slot_tensors(self) -> list[tuple[torch.Tensor, int]]:
        """No state per slot (see allocate)."""
        return []

    def copy_slot(self, src: int, dst: int) -> None:
        """No state per slot (see allocate)."""

    def ring_bytes_per_slot(self) -> int:
        return 0

    def table_margin(self, block_size: int) -> int:
        """Block table columns past the widest table that the draft passes may reach (positions up to two verify
        blocks past the anchor). Below the context limit the scheduler gives a sequence its own blocks there
        (draft_reach); the columns past them hold the scratch block."""
        return -(-2 * self.cfg.block // block_size) + 1

    def draft_reach(self) -> int:
        """Positions past the last row of a step whose MTP keys and values the draft passes write: the chain's
        one-row passes (cfg.block - 2) after a verify or decode step and after the prefill of a prompt. The
        scheduler gives each sequence blocks for them (Scheduler draft_reach), up to the context limit, so that a draft
        pass reads only keys and values of its own sequence."""
        return max(0, self.cfg.block - 2)

    def run(self, tokens: torch.Tensor, hidden: torch.Tensor, step: StepInput, cache) -> torch.Tensor:
        """One MTP pass over the rows of step: tokens are the tokens one position after each row, hidden the hidden
        state at each row. Writes the MTP keys and values of the rows; returns the normed output (all rows)."""
        e = ops.rms_norm(self.target.embed_tokens(tokens), self.pre_e, self.eps)[0]
        h = ops.rms_norm(hidden.to(self.dtype), self.pre_h, self.eps)[0]
        residual = self.fc(torch.cat((e, h), dim=-1))
        x = ops.rms_norm(residual, self.input_norm, self.eps)[0]
        if x.is_cuda:
            rope = slots = None
        else:
            cos, sin = ops.rotary_cos_sin(step.positions, self.target.inv_freq, self.target.cfg.mrope_section)
            rope = (cos * self.attn.rope_scale, sin * self.attn.rope_scale)
            slots = ops.kv_slots(step.query_start, step.context_lens, step.block_tables, step.block_size)
        x = self.attn(x, step, cache, self.cfg.layer, rope, slots)
        x, residual = self.par.reduce_norm(x, self.post_norm, self.eps, residual)
        x = self.mlp(x)
        out, _ = self.par.reduce_norm(x, self.norm, self.eps, residual)
        return out

    def argmax(self, h: torch.Tensor) -> torch.Tensor:
        """The greedy token of each row of MTP outputs h, from the draft head (the LM head or its NVFP4 copy)."""
        return self.target.head_top(h, 1, self.head)[0].long()

    @staticmethod
    def one_row_step(tables: torch.Tensor, positions: torch.Tensor, delta: torch.Tensor, cache,
                     slots: torch.Tensor) -> StepInput:
        """A step of one row per sequence at positions (device tensors only, for CUDA graphs). The scheduler gives
        each sequence blocks for the positions of its draft passes (draft_reach) below the context limit; a position
        past a sequence's blocks (at or past the limit, a draft that the next step drops) writes to the scratch
        block."""
        b, dev, bs = positions.shape[0], positions.device, cache.block_size
        if (STEP_ROWS_KERNEL and positions.is_cuda and positions.dtype == delta.dtype == slots.dtype == torch.int64
                and tables.dtype == torch.int32 and positions.dim() == delta.dim() == slots.dim() == 1):
            from ..ops import kernels

            kv, pos3, context, slots32, logit_rows, query_start = kernels.step_rows(
                positions.contiguous(), delta.contiguous(), tables.contiguous(), bs, 1, slots.contiguous(),
                cache.scratch_block)
            return StepInput(
                token_ids=positions, positions=pos3, block_tables=tables, logit_rows=logit_rows,
                query_start=list(range(b + 1)), context_lens=[0] * b, state_slots=[0] * b, block_size=bs,
                query_start_t=query_start, context_lens_t=context, state_slots_t=slots32, kv_slots_t=kv, max_blocks=0,
            )
        col = (positions // bs).long()
        width = tables.shape[1]
        blk = tables.gather(1, col.clamp(max=width - 1)[:, None]).long()[:, 0]
        blk = torch.where(col < width, blk, torch.full_like(blk, cache.scratch_block))
        kv = blk * bs + positions % bs
        return StepInput(
            token_ids=positions, positions=(positions + delta).reshape(1, -1).expand(3, -1).contiguous(),
            block_tables=tables, logit_rows=torch.arange(b, device=dev), query_start=list(range(b + 1)),
            context_lens=[0] * b, state_slots=[0] * b, block_size=bs,
            query_start_t=torch.arange(b + 1, dtype=torch.int32, device=dev), context_lens_t=positions.int(),
            state_slots_t=slots.int(), kv_slots_t=kv.int(), max_blocks=0,
        )

    def chain(self, h: torch.Tensor, first: torch.Tensor, positions: torch.Tensor, tables: torch.Tensor,
              delta: torch.Tensor, slots: torch.Tensor, cache, k: int | None = None) -> torch.Tensor:
        """Drafts [b, k] (default k: the block's drafts): first (the draft from h) and k - 1 more one-row passes,
        the first at positions."""
        drafts = [first]
        k = k or self.cfg.block - 1
        for j in range(1, k):
            step = self.one_row_step(tables, positions + (j - 1), delta, cache, slots)
            h = self.run(drafts[-1], h, step, cache)
            drafts.append(self.argmax(h))
        return torch.stack(drafts, dim=1)

    def after_rows(self, step: StepInput, hidden: torch.Tensor, row_tokens: torch.Tensor, last_rows: torch.Tensor,
                   positions: torch.Tensor, tables: torch.Tensor, delta: torch.Tensor, slots: torch.Tensor,
                   cache, k: int | None = None) -> Draft:
        """The next k drafts (default: the block's) after a verify step: one MTP pass over all its rows
        (row_tokens: the token after each row; hidden: the target's final-normed rows), then the chain from each
        sequence's last accepted row (last_rows), with the next pass at positions."""
        out = self.run(row_tokens, hidden, step, cache)
        h = out[last_rows]
        return self.one_hot(self.chain(h, self.argmax(h), positions, tables, delta, slots, cache, k))

    def after_verify(self, step: StepInput, hidden: torch.Tensor, new: torch.Tensor, n: torch.Tensor,
                     starts: torch.Tensor, tables: torch.Tensor, delta: torch.Tensor, slots: torch.Tensor,
                     cache) -> Draft:
        """after_rows for a verify step of blk rows per sequence (CUDA graphs): new [b, blk] (the accepted drafts
        and the new token: the token after each row), n [b] (accepted drafts), starts [b] (anchor positions). The
        next step verifies as many rows, so the chain drafts blk - 1 tokens."""
        b, blk = new.shape
        rows = torch.arange(b, device=new.device) * blk + n
        return self.after_rows(step, hidden, new.reshape(-1), rows, starts + n + 1, tables, delta, slots, cache,
                               blk - 1)

    def after_plain(self, step: StepInput, hidden: torch.Tensor, new: torch.Tensor, cache) -> None:
        """The MTP keys and values of a plain step's rows (one per sequence, CUDA graphs), without drafts: new [b, 1]
        (the token after each row), hidden the target's final-normed rows."""
        self.run(new.reshape(-1), hidden, step, cache)

    def first(self, hidden: torch.Tensor, tokens: torch.Tensor, positions: torch.Tensor, tables: torch.Tensor,
              delta: torch.Tensor, slots: torch.Tensor, cache, outputs: torch.Tensor | None = None,
              ready: list[bool] | None = None) -> Draft:
        """The first drafts after a prefill: hidden [b, H] (the target's output at the last prefill row),
        tokens [b] (the token after that row), positions [b] (of the last prefill rows). ready (b flags, optional)
        marks the rows whose prefill pass already took that token (the prompt's last token, which runs in the next
        step); their MTP outputs come from outputs [b, H] (that pass's rows). A one-row pass over such a row would
        write its MTP keys and values again with the sums of another step size, so that the state of the prompt
        snapshot would differ from a prefill of the same tokens that goes on past that row."""
        redo = [i for i in range(tokens.shape[0]) if not (ready and ready[i])]
        if len(redo) == tokens.shape[0]:
            step = self.one_row_step(tables, positions, delta, cache, slots)
            h = self.run(tokens, hidden, step, cache)
        else:
            h = outputs.clone()
            if redo:
                i = torch.tensor(redo, device=tokens.device)
                step = self.one_row_step(tables[i], positions[i], delta[i], cache, slots[i])
                h[i] = self.run(tokens[i], hidden[i], step, cache)
        d = self.chain(h, self.argmax(h), positions + 1, tables, delta, slots, cache)
        return self.one_hot(d)

    @staticmethod
    def one_hot(d: torch.Tensor) -> Draft:
        return Draft(d, torch.ones(*d.shape, 1, dtype=torch.float32, device=d.device), d[..., None])
