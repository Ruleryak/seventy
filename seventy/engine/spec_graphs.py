"""CUDA graphs of whole speculative decoding steps, one per batch bucket B.

One replay runs: the target's verify step over [anchor, d1 .. d(V-1)] for B sequences (V rows: the whole drafter
block, or fewer when B is large, see verify_rows), acceptance on the device (seventy.engine.spec.device_accept_top on
each rank's vocabulary top k, cut at stop tokens and token limits), the Gated DeltaNet commit of the accepted rows,
the drafter context of all V rows (rows past the accepted ones are overwritten by the next block before anything
reads them), and the next draft (a whole block) from the new anchor. The host reads back the accepted counts, new
tokens and next drafts once.

Every rank replays the same graph on the same inputs, which come from the host (including the random numbers
drawn from each request's generator), so all ranks compute the same acceptance without extra communication.
Rows beyond the real batch point at the scratch block and slot and are greedy.

Sampling penalties: the model applies each sequence's presence, frequency and repetition penalties to its logits
before the top k (seventy.engine.penalties), from the counts of its state slot, and the graph adds the accepted
tokens to those counts (and takes out the tokens that leave a penalty window). The engine rebuilds a slot's counts
before a step when they do not match the sequence. Rows that must take a closing token of a thinking budget get
logits that allow only that token.

Verify rows: each bucket has a graph for each verify-row count in options[b] (the default verify_rows, and with
adaptive rows also ROW_OPTIONS). Adaptive rows are on for drafters whose drafts come with a confidence (DSpark;
SEVENTY_SPEC_ADAPTIVE=0 turns them off). Plain steps are on for every drafter (SEVENTY_SPEC_PLAIN=0 turns them off):
each bucket also has a graph of a step without drafts (PLAIN: one row per sequence, the drafter only takes that row's
context and drafts nothing) and one of a single verify row with the next drafts (1: the step from plain steps back to
speculation). Before each step the engine asks choose() for the option that gives the most expected tokens per
second: a plain step gives one token per sequence; a speculative option gives what the drafts' confidences predict
(the chance that each draft is accepted when the one before it is), or without confidences the measured mean tokens
per sequence of its past steps (a moving average, observe()). Costs: the time of each graph (replays with random
tokens after the capture, then a moving average of the real steps, observe()). Random tokens can be far cheaper than
real ones: a mixture of experts routes them to few experts, so its 6- and 8-row graphs took a fifth of their real time
on MiniCPM5. The moving average corrects a cost after one or two real steps, and every RECHECK_EVERY steps of a bucket
choose() takes the plausible option that was measured longest ago, so costs that change get measured again. With
plain steps, speculation turns itself off at the batch sizes where it does not pay: on one V100, Inkling 2 Mini with
DFlash2 verifies 8 rows of a mixture of experts per sequence, and at 4 to 6 sequences of chat prompts those steps gave
fewer tokens per second than plain decode steps.
The choices follow measured times, so two runs of the same requests can take different steps (a few other drafter
counts). By default this can also change tokens where two candidates are almost equal: the target's GPU kernels give
a row bits that depend on the number of rows of its step (the launch shapes of the GEMMs, the key splits of the
attention), so a plain step and a verify step of the same position can pick different tokens. The CPU experts of
--expert-compute cpu (csrc/cpu/cpu_experts.cpp) add no such difference: they add up each row's picks in the order of
that row's own picks. In the row-invariant mode (SEVENTY_ROW_INVARIANT=1, kernels.ROW_INVARIANT) the kernels give a
row the same bits in a step of 1 to 64 rows, so that greedy rows and rows with a seed get the same tokens from any
step choice. With SEVENTY_SPEC_PLAIN=0 and SEVENTY_SPEC_ADAPTIVE=0 the steps depend on the requests alone
(repeatable counters).

Batches larger than the speculative buckets (64 / block sequences) get only a PLAIN graph (plain_buckets, the decode
buckets above them): their steps would else verify all their drafts outside the graphs.

A step of one row per sequence (PLAIN, and 1: no drafts to verify) keeps that row, so the model runs it as a decode
step: the recurrent and convolution states take the row directly (no stash, no commit), on the kernels of the decode
graphs.

Whole-vocabulary rows (spec.full_vocab_row: sampled rows of top_k 0) need the work of spec.FullVocab in the step:
sums over the whole vocabulary, and on tensor parallel ranks several all-gathers. With SEVENTY_SPEC_FULL_VOCAB on
(the default) and tensor parallel ranks, each (bucket, option) has two graphs on the same inputs: one without that
work, which steps replay when no row samples from the whole vocabulary, and one with it (wide_graphs). The rows of a
step get the same tokens from both graphs: the whole-vocabulary work changes only the rows of wide_temp > 0. On one
GPU each (bucket, option) has only the graph with the work (_sets): Inkling 2 Mini with DFlash2, greedy requests,
the same steps in both: without the work a step took 0.10 to 0.20 ms less on 2 and 4 GPUs (0.13 to 1.0 % more
tokens per second), and no less on one GPU, where the second graph set cost 92 MiB of GPU memory (4 sequences).
The second set is also left out (narrow False) when its memory would cost the start planned capacity
(Engine._narrow_set): CUDA keeps the memory of an instantiated graph's nodes outside PyTorch's pool after the graph
is freed and gives it to later graphs (2 sets of 24 graphs of 3,000 kernels: 518 MiB per set, none back when they
were freed, none more for a new set), so the engine's profile captures one set only, and capture measures that
memory for each kind of graph (driver).

Logprobs: a step with a sequence that asks for logprobs replays the whole-vocabulary graph, which keeps the LM head's
input of the step (FullVocab.hidden), and then the key's logprob graph (lp_graphs): spec.graph_logprobs computes the
raw logits of every row again and gives the log probability, rank and top LP_TOP alternatives of each row's new token,
as sampling.logprobs_of does on the host path, with the same bits (sampling.exp_sums). Without
SEVENTY_SPEC_FULL_VOCAB such requests take the host path.

Inputs: all but the block tables live in one device buffer per graph (the graph reads views of it). Rank 0 fills the
matching pinned host buffer through numpy views and sends its bytes to the other ranks; every rank copies them with
one transfer. The block tables are copied up to the widest row when they changed since the graph's last step (new
blocks, other sequences).
"""

from __future__ import annotations

import contextlib
import os
import time

import numpy as np
import torch

from ..lora_mix import step_entries
from ..model.mtp import STEP_ROWS_KERNEL
from .cache import ModelCache
from .noise import draft_noise
from .penalties import BAN_SLOTS, BIAS_SLOTS, CLOSE_MAX, NO_FORCE
from .sampling import host_only
from .spec import (FULL_VOCAB, KMAX, STOP_SLOTS, FullVocab, cut_at_stops, device_accept_top, full_vocab_row,
                   full_vocab_step, graph_logprobs)
from .step import StepInput


ROW_BUDGET = 32
MIN_ROWS = 4
def verify_rows(batch: int, block: int, budget: int | None = None) -> int:
    """Rows that a speculative step verifies for each of batch sequences: the anchor and the first drafts of the
    drafter's block. Up to budget rows in total (default ROW_BUDGET, SEVENTY_SPEC_ROW_BUDGET; 0: always the whole
    block), each sequence gets the whole block; above it, budget // batch rows, but at least MIN_ROWS.

    The verify GEMMs of a step cost about as much as the rows they compute, while the drafts late in a block are
    seldom accepted, so with many sequences each one verifies fewer drafts (about 32 rows per step in total)."""
    if budget is None:
        budget = int(os.environ.get("SEVENTY_SPEC_ROW_BUDGET", ROW_BUDGET))
    if budget <= 0:
        return block
    return min(block, max(MIN_ROWS, budget // batch))


ROW_OPTIONS = (2, 3, 4, 6, 8)
"""Verify-row counts that get a graph in each bucket when the rows are adaptive (at most the drafter's block)."""
PLAIN = 0
"""The option of a step without drafts: one row per sequence; the drafter takes the row's context and drafts nothing."""
YIELD_WEIGHT = 0.01
"""Weight of one sequence of a new step in the moving average of the tokens per sequence of a speculative option (a
step of n sequences weighs 1 - (1 - YIELD_WEIGHT) ** n; the first 1 / YIELD_WEIGHT sequences make a plain mean). The
average follows the drafter's acceptance over about a hundred sequence steps: a faster one (0.25, 0.05) turned plain
steps on after short dips of the acceptance, which the next steps did not repeat, and one stream of Inkling 2 Mini
with DFlash2 lost 5 to 12 % instead of gaining."""
MIN_YIELD_SAMPLES = 16
"""Sequences of an option's steps that choose() needs before it compares the option with plain steps."""
SWITCH_MARGIN = 0.05
"""choose() switches between plain steps and speculation only when the other mode gives this share more tokens per
second."""
RECHECK_EVERY = 32
"""Every this many steps of a bucket, choose() takes the plausible option measured longest ago (see choose)."""
STALE_RECHECK_EVERY = 4 * RECHECK_EVERY
"""Every this many steps of a bucket in plain steps, the recheck takes every speculative option as plausible, so that
an average of tokens per sequence is measured again however low it fell (else a bucket stays in plain steps when the
text changes)."""
STALE_WEIGHT = 0.5
"""Least weight of the step of such a recheck in the average of an option that was not plausible: the average is
from text of long ago, the step stands for the text now."""
PLAUSIBLE = 0.7
"""An option is plausible when its expected tokens per second are at least this share of the best option's."""
PLAIN_DRIFT = 0.05
"""Change of the cost of a bucket's best speculative option since the bucket's last measured plain step above which
that plain cost is old: the contexts of the bucket's sequences changed (PLAIN_LEAD). It is above the
change of the moving average from one step to the next in a steady stream (below 1 %), and one stream moves it about
once in each 15,000 tokens of context (27B Ternary Bonsai Q2_0 with its MTP layer, one V100: 1-stream verify step
26.0 ms at 2K tokens, 28.65 ms at 32K)."""
PLAIN_LEAD = (1 + SWITCH_MARGIN) / (1 - 2 * PLAIN_DRIFT)
"""In speculative steps, the recheck of a bucket leaves out the plain step when the best speculative option measured
in the bucket gives this factor times the tokens per second of plain steps and the plain cost is not old (PLAIN_DRIFT).
A plain step's cost follows the contexts of the sequences as the verify step's cost does, by up to twice as much (27B
Ternary Bonsai Q2_0 with its MTP layer, one V100, 2K to 32K tokens: plain / verify steps +11 / +10 % at 1 stream,
+29 / +20 % at 4 streams, +56 / +28 % at 8 streams). So while the verify cost stays within PLAIN_DRIFT, plain steps
give at most 1 / (1 - 2 x PLAIN_DRIFT) times their measured tokens per second, and they need SWITCH_MARGIN more to
be chosen: above this lead, the plain step of a recheck cannot change the choice. Each such recheck runs a plain step
and then a one-row step for the next drafts, two steps of one token per sequence in each RECHECK_EVERY steps."""
COST_WEIGHT = 0.5
"""Weight of a new step time in the moving average of its graph's cost."""


def row_options(batch: int, block: int, adaptive: bool, plain: bool = False) -> tuple[int, ...]:
    """The verify-row counts of a bucket's graphs: verify_rows, with adaptive rows the ROW_OPTIONS up to block, and with
    plain steps PLAIN and 1."""
    out = {verify_rows(batch, block)}
    if adaptive:
        out |= {v for v in ROW_OPTIONS if v <= block}
    if plain:
        out |= {PLAIN, 1}
    return tuple(sorted(out))


def bucket_options(block: int, adaptive: bool, plain: bool, buckets: tuple[int, ...],
                   plain_buckets: tuple[int, ...] = ()) -> dict[int, tuple[int, ...]]:
    """The verify-row options of each bucket of SpecGraphs (in bucket order): row_options for buckets, (PLAIN,) for
    the plain_buckets above them when plain steps are on."""
    speculative = tuple(sorted(buckets))
    larger = tuple(sorted({b for b in plain_buckets if b > max(speculative, default=0)})) if plain else ()
    return {b: row_options(b, block, adaptive, plain) for b in speculative} | {b: (PLAIN,) for b in larger}


def adaptive_rows(drafter) -> bool:
    """Whether the drafter's speculative graphs have adaptive verify rows: a drafter with confidences, unless
    SEVENTY_SPEC_ADAPTIVE=0."""
    return bool(getattr(drafter, "conf_w", None) is not None) and os.environ.get("SEVENTY_SPEC_ADAPTIVE", "1") != "0"


def key_count(drafter, buckets: tuple[int, ...], plain_buckets: tuple[int, ...] = ()) -> int:
    """The number of (bucket, option) keys of SpecGraphs(drafter, buckets, plain_buckets): the graphs of one set."""
    options = bucket_options(drafter.cfg.block, adaptive_rows(drafter), plain_steps(), buckets, plain_buckets)
    return sum(len(v) for v in options.values())


def second_set(model) -> bool:
    """Whether capture can make the second graph set (the graphs without the whole-vocabulary work): with
    SEVENTY_SPEC_FULL_VOCAB on tensor parallel ranks (_sets)."""
    return FULL_VOCAB and getattr(getattr(model, "par", None), "size", 1) > 1


def narrow_bytes(driver: dict[str, tuple[int, int]], keys: int) -> int:
    """The GPU memory beyond that of the profile's graphs that a capture of both sets of keys keys takes: driver
    holds (bytes, graphs) of the profile's capture outside PyTorch's pool for "wide" (the graphs with the
    whole-vocabulary work) and "lp" (the logprob graphs). CUDA gives the freed graphs' memory to later graphs, so the
    capture needs keys x (2 wide + 1 lp) graphs of memory less the profile's; a graph without the work counts as one
    with it (it has the same kernels less those of the work)."""
    wide, n_wide = driver.get("wide", (0, 0))
    lp, n_lp = driver.get("lp", (0, 0))
    if not n_wide:
        return 0
    need = keys * (2 * wide / n_wide + (lp / n_lp if n_lp else 0))
    return max(0, int(need) - wide - lp)


def _outside(device: torch.device) -> int:
    """The memory in use on device outside PyTorch's pool."""
    free, total = torch.cuda.mem_get_info(device)
    return total - free - torch.cuda.memory_reserved(device)


def plain_steps() -> bool:
    """Whether the speculative graphs have plain steps (SEVENTY_SPEC_PLAIN, default on)."""
    return os.environ.get("SEVENTY_SPEC_PLAIN", "1") != "0"


def step_rows(option: int) -> int:
    """Rows per sequence of an option's graph: PLAIN takes one."""
    return max(1, option)


def expected_tokens(conf: np.ndarray, rows: int) -> float:
    """Expected new tokens of a step that verifies rows - 1 drafts of each sequence: per sequence, 1 plus the chance
    that each of the first rows - 1 drafts and all the drafts before it are accepted. conf: [sequences, drafts]."""
    if rows <= 1:
        return float(conf.shape[0])
    survive = np.cumprod(conf[:, : rows - 1], axis=1)
    return float(conf.shape[0] + survive.sum())


class SpecGraphs:
    def __init__(self, model, drafter, cache: ModelCache, device: torch.device, max_blocks_per_seq: int,
                 buckets: tuple[int, ...], plain_buckets: tuple[int, ...] = (), narrow: bool = True, lora=None):
        """buckets: the batch sizes of the speculative graphs; plain_buckets: larger batch sizes that get only a
        PLAIN graph when plain steps are on (their steps would else verify their drafts outside the graphs); narrow:
        capture the second set on tensor parallel ranks (_sets); lora (seventy.lora_runtime.LoraRuntime): every graph
        also gets a LoRA variant, which a step with adapter rows replays (the target's verify rows take their
        sequence's adapters; the drafter runs without adapters)."""
        self.model, self.drafter, self.cache, self.device = model, drafter, cache, device
        self.lora = lora
        self.lora_graphs: dict[tuple[int, int], tuple] = {}
        self.lora_wide: dict[tuple[int, int], tuple] = {}
        self.lora_lp: dict[tuple[int, int], tuple] = {}
        self.copies = lora is not None and lora.has_copies()
        """A loaded adapter holds whole copies: a third set of every graph (copy_graphs, copy_wide, copy_lp) holds the
        LoRA launches and the copies (LoraRuntime.graph_copy); a step with rows of such adapters replays it."""
        self.copy_graphs: dict[tuple[int, int], tuple] = {}
        self.copy_wide: dict[tuple[int, int], tuple] = {}
        self.copy_lp: dict[tuple[int, int], tuple] = {}
        self.lane_sets: dict[int, tuple[dict, dict, dict]] = {}
        """Lane count -> its copy graphs with norm lanes (narrow, wide, logprob sets by key; LoraRuntime.lane_counts):
        a step whose rows hold mixes with copies of norms that layers apply per mix replays the set of the fewest
        lanes that hold those mixes (lora_lane_count of the packed step, LoraRuntime.lanes_for)."""
        self.penalties = cache.penalties(model.vocab_span)
        self.width = max_blocks_per_seq
        self.block = drafter.cfg.block
        self.top = drafter.cfg.top_k
        self.layers = drafter.cfg.target_layers
        self.mtp = hasattr(drafter, "after_verify")
        self.adaptive = adaptive_rows(drafter)
        self.plain = plain_steps()
        self.narrow = narrow
        self.options = bucket_options(self.block, self.adaptive, self.plain, buckets, plain_buckets)
        self.buckets = tuple(self.options)
        self.rows = {b: verify_rows(b, self.block) if b in buckets else PLAIN for b in self.buckets}
        self.driver: dict[str, tuple[int, int]] = {}
        self.costs: dict[tuple[int, int], float] = {}
        self.yields: dict[int, float] = {}
        self.samples: dict[int, int] = {}
        self.stale: set[int] = set()
        self.episode: dict[tuple[int, int], int] = {}
        self.plain_ref: dict[int, dict[int, float]] = {}
        self.pending: dict[int, int] = {}
        self.mode: dict[int, int] = {}
        self.steps: dict[int, int] = {}
        self.seen: dict[tuple[int, int], int] = {}
        self.graphs: dict[tuple[int, int], tuple] = {}
        self.wide_graphs: dict[tuple[int, int], tuple] = {}
        self.lp_graphs: dict[tuple[int, int], tuple] = {}
        self.packed: dict[tuple[int, int], tuple] = {}
        self.host_copied: dict[tuple[int, int], torch.cuda.Event] = {}
        self.host_out: dict[tuple, torch.Tensor] = {}
        self.sent: dict[int, tuple] = {}
        self.slot_tables: dict[int, np.ndarray] = {}
        self.slot_len: dict[int, int] = {}
        self.table_version = 0
        self.tables_sent: dict[tuple[int, int], tuple] = {}
        parts = getattr(model, "vocab_parts", None) or [model.vocab_span]
        self.words = (max(stop for _, stop in parts) + 31) // 32
        self.board = None

    def bucket(self, n: int) -> int | None:
        return next((b for b in self.buckets if b >= n), None)

    def mask_rows(self) -> int:
        """The rows of the largest step: the rows of the mask board (MaskBoard)."""
        return max(b * step_rows(option) for b, option in self.keys())


    def keys(self) -> list[tuple[int, int]]:
        """(bucket, verify rows) of every graph."""
        return [(b, v) for b in self.buckets for v in self.options[b]]

    def _fields(self, key: tuple[int, int]) -> list[tuple[str, tuple[int, ...], torch.dtype, float]]:
        """(name, shape, dtype, padding value) of the packed inputs of the graph of bucket b with v verify rows."""
        (b, _), c = key, self.top
        v = step_rows(key[1])
        k = v - 1
        return [
            ("tokens", (b, v), torch.long, 0), ("starts", (b,), torch.long, 0), ("delta", (b,), torch.long, 0),
            ("slots", (b,), torch.long, self.cache.scratch_slot), ("temp", (b,), torch.float32, 0.0),
            ("top_k", (b,), torch.long, 1), ("top_p", (b,), torch.float32, 1.0), ("min_p", (b,), torch.float32, 0.0),
            ("q", (b, k, c), torch.float32, 0.0), ("cand", (b, k, c), torch.long, 0),
            ("u_accept", (b, k), torch.float32, 0.0), ("u_residual", (b, k + 1), torch.float32, 0.0),
            ("u_gumbel", (b, self.block - 1, c), torch.float32, 0.0), ("stop", (b, STOP_SLOTS), torch.long, -1),
            ("limit", (b,), torch.long, v), ("presence", (b,), torch.float32, 0.0),
            ("frequency", (b,), torch.float32, 0.0), ("repetition", (b,), torch.float32, 1.0),
            ("leaving", (b, v), torch.long, -1), ("force_off", (b,), torch.int32, NO_FORCE),
            ("close", (b, CLOSE_MAX), torch.long, -1), ("close_len", (b,), torch.int32, 0),
            ("think_end", (b,), torch.long, -1), ("wide_temp", (b,), torch.float32, 0.0),
            ("full_temp", (b * v,), torch.float32, 0.0), ("full_min_p", (b * v,), torch.float32, 0.0),
            ("probe", (b * v,), torch.long, -1), ("full_top_p", (b * v,), torch.float32, 1.0),
            ("mask_row", (b * v,), torch.int32, -1), ("mask_step", (1,), torch.long, 0),
            ("keys", (b, 3), torch.long, 0),
            ("logprobs", (b,), torch.int32, 0),
            ("bias_tok", (b, BIAS_SLOTS), torch.long, -1), ("bias_val", (b, BIAS_SLOTS), torch.float32, 0.0),
            ("ban", (b, BAN_SLOTS), torch.long, -1), ("ban_rows", (b,), torch.int32, 0),
        ] + ([("lora_entries", (b, 4), torch.int32, 0), ("lora_rows", (b * v,), torch.int32, 0),
              ("lora_slot", (b * v,), torch.int32, -1), ("lora_lane_count", (1,), torch.int32, 0),
              ("lora_lanes", (b,), torch.int32, self.lora.BASE_ROW)]
             if getattr(self, "lora", None) is not None else [])

    def _inputs(self, key: tuple[int, int]) -> dict[str, torch.Tensor]:
        b = key[0]
        fields = self._fields(key)
        offsets, total = [], 0
        for _, shape, dtype, _ in fields:
            nbytes = int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()
            offsets.append(total)
            total += -(-nbytes // 16) * 16
        dev_buf = torch.zeros(total, dtype=torch.uint8, device=self.device)
        host_buf = torch.zeros(total, dtype=torch.uint8).pin_memory()
        x, views, defaults = {}, {}, host_buf.numpy().copy()
        for (name, shape, dtype, pad), off in zip(fields, offsets):
            nbytes = int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()
            x[name] = dev_buf[off : off + nbytes].view(dtype).view(shape)
            views[name] = host_buf[off : off + nbytes].view(dtype).view(shape).numpy()
            defaults[off : off + nbytes].view(views[name].dtype)[:] = pad
        x["tables"] = torch.full((b, self.width), self.cache.scratch_block, dtype=torch.int32, device=self.device)
        self.packed[key] = (dev_buf, host_buf, views, defaults)
        dev_buf.copy_(torch.from_numpy(defaults))
        return x

    def _body(self, key: tuple[int, int], x: dict[str, torch.Tensor], wide: bool = False):
        """The step of the graph of key on the inputs x; wide: with the whole-vocabulary rows (FullVocab)."""
        (b, option), bs, dev = key, self.cache.block_size, self.device
        blk = step_rows(option)
        if STEP_ROWS_KERNEL:
            from ..ops import kernels

            kv, pos3, context, slots32, logit_rows, query_start = kernels.step_rows(
                x["starts"], x["delta"], x["tables"], bs, blk, x["slots"], self.cache.scratch_block)
            step = StepInput(
                token_ids=x["tokens"].view(-1), positions=pos3, block_tables=x["tables"], logit_rows=logit_rows,
                query_start=[i * blk for i in range(b + 1)], context_lens=[0] * b, state_slots=[0] * b,
                block_size=bs, query_start_t=query_start, context_lens_t=context, state_slots_t=slots32,
                kv_slots_t=kv, max_blocks=0,
            )
            pos = None if self.mtp else x["starts"][:, None] + torch.arange(blk, device=dev)
        else:
            offs = torch.arange(blk, device=dev)
            pos = x["starts"][:, None] + offs
            kv = x["tables"].gather(1, (pos // bs).int().long()).long() * bs + pos % bs
            step = StepInput(
                token_ids=x["tokens"].view(-1),
                positions=(pos + x["delta"][:, None]).reshape(1, -1).expand(3, -1).contiguous(),
                block_tables=x["tables"], logit_rows=torch.arange(b * blk, device=dev),
                query_start=[i * blk for i in range(b + 1)], context_lens=[0] * b, state_slots=[0] * b,
                block_size=bs, query_start_t=torch.arange(b + 1, dtype=torch.int32, device=dev) * blk,
                context_lens_t=x["starts"].int(), state_slots_t=x["slots"].int(), kv_slots_t=kv.view(-1).int(),
                max_blocks=0,
            )
        stash: dict | None = None if blk == 1 else {}
        self.model.penalty_ctx = self.penalties.context(
            x["slots"], x["tokens"], blk, x["presence"], x["frequency"], x["repetition"], x["leaving"],
            (x["force_off"], x["close"], x["close_len"], x["think_end"]), (self.board.bits, x["mask_row"]),
            (self.board, x["mask_step"]), (x["bias_tok"], x["bias_val"]), (x["ban"], x["ban_rows"]))
        full = None
        if wide:
            keys = x["keys"]
            row_keys = torch.stack((keys[:, 0].repeat_interleave(blk), keys[:, 1].repeat_interleave(blk),
                                    (keys[:, 2:3] + torch.arange(blk, device=dev)).reshape(-1)), dim=-1)
            full = FullVocab(x["full_temp"], x["full_min_p"], x["probe"], top_p=x["full_top_p"], keys=row_keys)
            self.model.full_vocab = full
        try:
            (pred, vals, idx), cap = self.model.forward(step, self.cache, capture=self.layers, stash=stash, top=KMAX)
        finally:
            self.model.penalty_ctx = None
            self.model.full_vocab = None
        top_k = x["top_k"]
        if vals.shape[-1] == KMAX and os.environ.get("SEVENTY_SPEC_ACCEPT") != "torch":
            from ..ops import kernels

            n, new = kernels.spec_accept(pred.view(b, blk), vals.view(b, blk, -1), idx.view(b, blk, -1),
                                         x["tokens"][:, 1:], x["q"], x["cand"], x["temp"], top_k, x["top_p"],
                                         x["min_p"], x["u_accept"], x["u_residual"], x["stop"], x["limit"],
                                         x["keys"])
        else:
            n, new = device_accept_top(pred.view(b, blk), vals.view(b, blk, -1), idx.view(b, blk, -1),
                                       x["tokens"][:, 1:], x["q"], x["cand"], x["temp"], top_k, x["top_p"],
                                       x["min_p"], x["u_accept"], x["u_residual"], x["keys"])
            n = cut_at_stops(n, new, x["stop"], x["limit"])
        if full is not None:
            n, new = full_vocab_step(full, x["tokens"][:, 1:], x["q"], x["cand"], x["u_accept"], x["u_residual"],
                                     x["stop"], x["limit"], x["wide_temp"], n, new, x["keys"])
        if stash is not None:
            self.model.commit(step, self.cache, stash, (n + 1).int())
        self.penalties.add(x["slots"], new, n + 1, x["leaving"])
        from ..ops import kernels

        with kernels.row_variant():
            return self._draft(option, b, blk, x, step, cap, pos, n, new, full)

    def _draft(self, option, b, blk, x, step, cap, pos, n, new, full):
        """The drafter part of _body (default launch shapes: kernels.row_variant); full: the step's FullVocab or None
        (_outputs)."""
        dev = self.device
        if option == PLAIN:
            if self.mtp:
                self.drafter.after_plain(step, cap[self.layers[0]], new, self.cache)
            else:
                feats = torch.cat([cap[i] for i in self.layers], dim=-1)
                self.drafter.write_context(feats, pos.reshape(-1), x["slots"])
            return self._outputs({"n": n, "new": new}, full)
        if self.mtp:
            d = self.drafter.after_verify(step, cap[self.layers[0]], new, n, x["starts"], x["tables"], x["delta"],
                                          x["slots"], self.cache)
            return self._outputs({"n": n, "new": new, "drafts": d.tokens, "probs": d.probs, "cand": d.candidates},
                                 full)
        feats = torch.cat([cap[i] for i in self.layers], dim=-1)
        self.drafter.write_context(feats, pos.reshape(-1), x["slots"].repeat_interleave(blk))
        anchors = new[torch.arange(b, device=dev), n]

        def noise(ids: torch.Tensor, first: int = 0) -> torch.Tensor:
            """draft_noise of the candidates ids [B, m, C] of the drafts first .. first + m - 1."""
            return draft_noise(ids, x["keys"], n + first, x["u_gumbel"][:, first:])

        d = self.drafter.propose(anchors, x["starts"] + n + 1, x["slots"], x["temp"], noise)
        out = {"n": n, "new": new, "drafts": d.tokens, "probs": d.probs, "cand": d.candidates}
        if d.confidence is not None:
            out["conf"] = d.confidence
        return self._outputs(out, full)

    @staticmethod
    def _outputs(out: dict[str, torch.Tensor], full: FullVocab | None) -> dict[str, torch.Tensor]:
        """out, and in a whole-vocabulary graph the LM head's input of the step as "hidden" (for graph_logprobs)."""
        if full is not None:
            out["hidden"] = full.hidden
        return out

    def _lp_body(self, out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """graph_logprobs of every row of a whole-vocabulary graph's step from its outputs out (hidden, new)."""
        return graph_logprobs(self.model, out["hidden"], out["new"].reshape(-1))

    def capture(self) -> None:
        """The graphs of every bucket, in one memory pool, and with FULL_VOCAB the whole-vocabulary graph of each on
        the same inputs (wide_graphs) and the logprob graph on its outputs (lp_graphs). The warm-up runs before each
        capture use one side stream, and the allocator's cache is emptied at the end: the caching allocator reuses a
        freed block only on the stream that allocated it, so warm-ups on many streams would keep their blocks
        reserved."""
        pool = self.pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream(self.device)
        from .constrain import MaskBoard

        self.board = MaskBoard(self.mask_rows(), self.words, getattr(self.model, "par", None))
        if self.lora is not None:
            self.lora.reserve_rows(max(b * step_rows(option) for b, option in self.keys()))
        for key in sorted(self.keys(), reverse=True):
            x = self._inputs(key)
            b, v = key[0], step_rows(key[1])
            variants = [(None, self.graphs, self.wide_graphs, self.lp_graphs)]
            if self.lora is not None:
                variants.append(("lora", self.lora_graphs, self.lora_wide, self.lora_lp))
            if self.copies:
                variants.append(("copies", self.copy_graphs, self.copy_wide, self.copy_lp))
            for kind, narrow_set, wide_set, lp_set in variants:
                self._capture_variant(key, x, kind, narrow_set, wide_set, lp_set, pool, side)
            if self.copies:
                self._capture_lanes(key, x, pool, side)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        if self.copies:
            self.lora.mark_copy_graphs("spec")
        if any(len(opts) > 1 for opts in self.options.values()):
            self._time_graphs()

    def _capture_variant(self, key: tuple[int, int], x: dict, kind: str | None, narrow_set: dict, wide_set: dict,
                         lp_set: dict, pool, side) -> None:
        """The graphs of one variant of key (kind None: plain; "lora"; "copies": with the slot of each row; a lane
        count: "copies" with that many norm lanes) into its sets (capture)."""
        b, v = key[0], step_rows(key[1])
        lanes = kind if isinstance(kind, int) else 0
        tables = None if kind is None else self.lora.graph_step(
            x["lora_entries"], x["lora_rows"], b, b * v, row_slot=x["lora_slot"] if kind not in ("lora",) else None,
            lanes=x["lora_lanes"][:lanes] if lanes else None)
        for wide in self._sets():
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side), self._lora(tables):
                for _ in range(2):
                    self._body(key, x, wide)
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            before = _outside(self.device)
            with torch.cuda.graph(graph, pool=pool), self._lora(tables):
                out = self._body(key, x, wide)
            self._count("wide" if wide else "narrow", _outside(self.device) - before)
            (wide_set if wide else narrow_set)[key] = (graph, x, out)
            if wide:
                side.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(side):
                    for _ in range(2):
                        self._lp_body(out)
                torch.cuda.current_stream(self.device).wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                before = _outside(self.device)
                with torch.cuda.graph(graph, pool=pool):
                    lp = self._lp_body(out)
                self._count("lp", _outside(self.device) - before)
                lp_set[key] = (graph, lp)
        if key not in narrow_set:
            narrow_set[key] = wide_set[key]

    def _capture_lanes(self, key: tuple[int, int], x: dict, pool, side) -> None:
        """The copy graphs of key with norm lanes, one variant per lane count of its bucket (LoraRuntime.lane_counts,
        after the capture of the copy variant without lanes)."""
        for g in self.lora.lane_counts(key[0]):
            sets = self.lane_sets.setdefault(g, ({}, {}, {}))
            self._capture_variant(key, x, g, *sets, pool, side)

    def lane_counts(self, b: int) -> list[int]:
        """The lane counts of the copy graphs of bucket b (lane_sets)."""
        return sorted(g for g, sets in self.lane_sets.items() if any(k[0] == b for k in sets[0]))

    def capture_lora(self) -> None:
        """Capture the LoRA variants (and the copy variants when a loaded adapter holds copies) of every graph again,
        in the memory pool of the start, after the loaded adapters changed; the plain graphs stay."""
        self.lane_sets = {}
        for sets in ((self.lora_graphs, self.lora_wide, self.lora_lp), (self.copy_graphs, self.copy_wide,
                                                                          self.copy_lp)):
            for s in sets:
                s.clear()
        self.copies = self.lora.has_copies()
        side = torch.cuda.Stream(self.device)
        for key in sorted(self.keys(), reverse=True):
            x = self.graphs[key][1]
            self._capture_variant(key, x, "lora", self.lora_graphs, self.lora_wide, self.lora_lp, self.pool, side)
            if self.copies:
                self._capture_variant(key, x, "copies", self.copy_graphs, self.copy_wide, self.copy_lp, self.pool,
                                      side)
                self._capture_lanes(key, x, self.pool, side)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        if self.copies:
            self.lora.mark_copy_graphs("spec")

    def _lora(self, tables):
        """The LoRA context of a capture (seventy.lora_runtime; tables None: none)."""
        return self.lora.run(tables) if tables is not None else contextlib.nullcontext()

    def _sets(self) -> tuple[bool, ...]:
        """The graphs that capture makes for each (bucket, option), by their wide flag: without and with the
        whole-vocabulary work on tensor parallel ranks (FULL_VOCAB) when narrow is set, else only with it (steps of
        the graph without it then replay the one with it), only without it when FULL_VOCAB is off (module
        docstring)."""
        if not FULL_VOCAB:
            return (False,)
        return (False, True) if self.narrow and second_set(self.model) else (True,)

    def _count(self, kind: str, grown: int) -> None:
        """Add one graph of kind ("wide", "narrow" or "lp") that took grown bytes outside PyTorch's pool to driver."""
        total, graphs = self.driver.get(kind, (0, 0))
        self.driver[kind] = (total + max(0, grown), graphs + 1)

    def _time_graphs(self, replays: int = 3) -> None:
        """The first costs: each graph's replay time with random tokens (the same on every rank) on the scratch block
        and slot, which routes a mixture of experts' rows about as real text does. The inputs go back to their
        padding values after."""
        gen = torch.Generator(device="cpu").manual_seed(0)
        vocab = self.model.cfg.vocab_size
        for key in sorted(self.keys()):
            graph, x, _ = self.graphs[key]
            dev_buf, _, _, defaults = self.packed[key]
            x["tokens"].copy_(torch.randint(0, vocab, tuple(x["tokens"].shape), generator=gen))
            graph.replay()
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            for _ in range(replays):
                graph.replay()
            torch.cuda.synchronize(self.device)
            self.costs[key] = (time.perf_counter() - start) / replays
            dev_buf.copy_(torch.from_numpy(defaults))
        torch.cuda.synchronize(self.device)

    def expected(self, n: int, option: int, conf: np.ndarray | None) -> float | None:
        """Expected new tokens of a step of n sequences: n for PLAIN; else from the drafts' confidences
        (expected_tokens), or without them n times the option's measured tokens per sequence (None before its first
        step)."""
        if option == PLAIN:
            return float(n)
        if conf is not None:
            return expected_tokens(conf, option)
        y = self.yields.get(option)
        return None if y is None else n * y

    def choose(self, n: int, confs: list, drafts: int | None = None) -> int:
        """The option (verify rows, or PLAIN) of the next step of n sequences. The bucket's default when it has one
        option, or when no speculative option has an estimate of its tokens (expected). Else the speculative option
        with the most expected tokens per second (expected over costs; from the drafts' confidences when they have
        them); with plain steps, PLAIN instead when n tokens per plain step's cost beat the measured tokens per second
        of every speculative option that ran in the bucket (its moving average of tokens per sequence over all
        buckets, never the confidences, so both modes use one measure; its cost in this bucket from real steps, not
        only the random-token replays) by SWITCH_MARGIN, and back to speculation by the same margin. Every
        RECHECK_EVERY steps of the bucket: the plausible option (PLAUSIBLE; in plain steps every STALE_RECHECK_EVERY
        steps every speculative option too) whose cost was measured longest ago. In speculative steps the recheck
        leaves out the plain step while it cannot change the choice (_plain_settled). When the bucket goes into
        plain steps, the average of tokens per sequence of each of its speculative options starts a plain mean again
        (episode, observe). drafts: the fewest drafts that a sequence has; when the chosen option needs more, the
        step verifies 1 row and drafts (and a recheck runs at the next step)."""
        b = self.bucket(n)
        opts = tuple(v for v in self.options[b] if v != 1 or not self.plain)
        if len(opts) == 1 or any((b, v) not in self.costs for v in opts):
            return self._runnable(b, self.rows[b], drafts)
        pending = self.pending.pop(b, None)
        if pending is not None and (drafts is None or drafts >= pending - 1):
            return pending
        conf = None
        if self.adaptive and all(c is not None for c in confs):
            conf = np.stack([np.asarray(c, dtype=np.float64) for c in confs])
        value = {}
        for v in opts:
            tokens = self.expected(n, v, conf)
            if tokens is not None:
                value[v] = tokens / self.costs[(b, v)]
        speculative = [v for v in value if v != PLAIN]
        if not speculative:
            return self._runnable(b, self.rows[b], drafts)
        best = max(speculative, key=value.get)
        measured = {v: n * self.yields[v] / self.costs[(b, v)] for v in speculative
                    if self.samples.get(v, 0) >= MIN_YIELD_SAMPLES and (b, v) in self.seen}
        if PLAIN in value and measured:
            if self.mode.get(b, best) == PLAIN:
                plain = max(measured.values()) <= (1 + SWITCH_MARGIN) * value[PLAIN]
            else:
                plain = value[PLAIN] > (1 + SWITCH_MARGIN) * max(measured.values())
            if plain:
                best = PLAIN
        if best == PLAIN and self.mode.get(b) != PLAIN:
            for v in speculative:
                self.episode[(b, v)] = n
        self.mode[b] = best
        self.steps[b] = self.steps.get(b, 0) + 1
        if self.steps[b] % RECHECK_EVERY == 0:
            from_plain = best == PLAIN
            stale = from_plain and self.steps[b] % STALE_RECHECK_EVERY == 0
            top = value[best]
            plausible = [v for v in value if value[v] >= PLAUSIBLE * top or stale]
            if not from_plain and PLAIN in plausible and self._plain_settled(b, measured, value[PLAIN]):
                plausible.remove(PLAIN)
            best = min(plausible, key=lambda v: self.seen.get((b, v), -1))
            if value[best] < PLAUSIBLE * top:
                self.stale.add(best)
            choice = self._runnable(b, best, drafts)
            if choice != best:
                self.pending[b] = best
            return choice
        return self._runnable(b, best, drafts)

    def _plain_settled(self, b: int, measured: dict[int, float], plain: float) -> bool:
        """Whether the recheck of bucket b in speculative steps can leave out the plain step: the best measured
        speculative option (measured: its tokens per second by option) gives at least PLAIN_LEAD times plain's tokens
        per second (plain), and its cost moved by at most PLAIN_DRIFT since the bucket's last plain step (plain_ref,
        observe). Not before a plain step of the bucket was measured."""
        if not measured:
            return False
        v = max(measured, key=measured.get)
        ref = self.plain_ref.get(b, {}).get(v)
        if not ref or abs(self.costs[(b, v)] / ref - 1) > PLAIN_DRIFT:
            return False
        return measured[v] >= PLAIN_LEAD * plain

    def _runnable(self, b: int, option: int, drafts: int | None) -> int:
        """option, or 1 (one verify row and the next drafts) when the sequences have too few drafts for it."""
        if option != PLAIN and drafts is not None and drafts < option - 1 and 1 in self.options[b]:
            return 1
        return option

    def observe(self, n: int, rows: int, seconds: float | None, tokens: int | None = None,
                counted: int | None = None) -> None:
        """Add the measured time of a step of n sequences with rows verify rows (or PLAIN) to the moving average of
        its graph (None: no time), and for a speculative step the new tokens of its counted sequences (default all
        n) to the moving average of the option's tokens per sequence (YIELD_WEIGHT; at least STALE_WEIGHT for the
        step of a stale recheck). A step without counted sequences leaves the average as it was. A plain step's time
        also keeps the costs of the bucket's speculative options at that time (plain_ref, _plain_settled).

        Plain episodes: from the step where its bucket goes into plain steps (choose), an option's average is a
        plain mean of its new steps' sequences again, in which the average from before counts as one step of the
        bucket (n sequences), until that mean holds 1 / YIELD_WEIGHT sequences (episode). In plain steps, only the
        rechecks measure the option (one step in RECHECK_EVERY): with the weight of their sequences alone (7.7 % at
        8 sequences) a bucket stayed in plain steps for 4 to 14 rechecks (127 to 475 steps) while its rechecks gave
        more tokens per second than plain steps (27B Ternary Bonsai Q2_0 with its MTP layer, 8 streams of 2K and
        32K tokens, one V100). The mean goes on after the bucket speculates again, so that a recheck that gave many
        tokens by chance is corrected by the next steps, not by a hundred of them.

        The engine does not count a sequence whose tokens a token limit or a stop token can cut in the step: they
        show where its request ends, not what the drafts give. It gives no time for the first decode step after a
        prefill step, which runs slower whatever its option and is nearly always a verify step (the prefill
        drafts). Measured on 27B Ternary Bonsai Q2_0 with its MTP layer, one V100: each request of max_tokens 1 ran
        its prompt's last token as a verify step of 1 token after the prefill, 49.5 ms of GPU time against 40.9 for
        the same graph later; 8 such requests took the tokens per sequence from 2.6 to 2.0 and the verify cost to
        49.9 ms, and the next stream of 512 tokens ran 76 plain steps, 61.8 tokens per second against 67 for its
        verify steps alone."""
        b = self.bucket(n)
        key = (b, rows)
        if key in self.costs and seconds is not None:
            self.costs[key] = (1 - COST_WEIGHT) * self.costs[key] + COST_WEIGHT * seconds
            self.seen[key] = self.steps.get(b, 0)
            if rows == PLAIN:
                self.plain_ref[b] = {v: self.costs[(b, v)] for v in self.options[b] if v > 1 and (b, v) in self.costs}
        c = n if counted is None else counted
        if tokens is not None and rows > 1 and c > 0:
            y = tokens / c
            seen = self.samples.get(rows, 0)
            w = max(1 - (1 - YIELD_WEIGHT) ** c, c / (seen + c))
            run = self.episode.get(key)
            if run is not None:
                w = max(w, c / (run + c))
                if run + c < 1 / YIELD_WEIGHT:
                    self.episode[key] = run + c
                else:
                    del self.episode[key]
            if rows in self.stale:
                self.stale.discard(rows)
                w = max(w, STALE_WEIGHT)
            self.yields[rows] = (1 - w) * self.yields.get(rows, 0.0) + w * y
            self.samples[rows] = seen + c

    def pack(self, rows: list[dict], verify: int | None = None, mask_step: int = 0) -> tuple:
        """rows: per sequence {tokens [block], start, delta (rotary position minus token index), slot, table, temp,
        top_k, top_p, min_p, q, cand, u_accept, u_residual, u_gumbel (the uniform draws of the drafter's Gumbel noise,
        which the graph transforms), keys ((1, key, position of the next token) for keyed rows, seventy.engine.noise;
        then no uniform draws), stop (up to STOP_SLOTS ids), limit (most new tokens), presence, frequency, repetition,
        leaving (the tokens that leave the penalty window, one per row), force_off, close, think_end (forced tokens of
        the thinking budget), logprobs (true: the step gives the sequence's logprobs), bias (logit bias (token, value)
        pairs, up to BIAS_SLOTS), ban and ban_rows (min_tokens: the end and stop tokens, up to BAN_SLOTS, and the rows
        that may not take them)} (host values), table_key (sequence id, blocks epoch) to send only appended blocks,
        rebuild ((prompt or None, output) to set the slot's penalty counts before the step), and mask_base (the board
        row of the sequence's first row: its row j takes the grammar mask of board row mask_base + j;
        seventy.engine.constrain.MaskBoard).
        verify: the option of the step (one of options[b]: the verify rows of each sequence, or PLAIN; default
        rows[b]). mask_step: the number of the step's masks on the board, which the graph waits for (0: none).
        Returns what run_packed takes (and what rank 0 sends to the other ranks): the block tables travel as updates
        of each rank's per-slot tables, whole when a slot's sequence or block list changed, else the appended
        blocks. The masks do not travel: every rank reads them from the board."""
        b = self.bucket(len(rows))
        option = self.rows[b] if verify is None else verify
        v = step_rows(option)
        _, host_buf, views, defaults = self.packed[(b, option)]
        self._host_free((b, option))
        flat = host_buf.numpy()
        flat[:] = defaults
        for i, r in enumerate(rows):
            views["tokens"][i] = r["tokens"][:v]
            views["starts"][i] = r["start"]
            views["delta"][i] = r.get("delta", 0)
            views["slots"][i] = r["slot"]
            views["temp"][i] = r["temp"]
            views["top_k"][i] = r["top_k"]
            views["top_p"][i] = r["top_p"]
            views["min_p"][i] = r["min_p"]
            if r.get("logprobs"):
                views["logprobs"][i] = 1
            if full_vocab_row(r["temp"], r["top_k"], r["top_p"]):
                views["top_k"][i] = KMAX
                views["wide_temp"][i] = r["temp"]
                views["full_temp"][i * v : (i + 1) * v] = r["temp"]
                views["full_min_p"][i * v : (i + 1) * v] = r["min_p"]
                views["full_top_p"][i * v : (i + 1) * v] = r["top_p"]
                views["probe"][i * v : (i + 1) * v - 1] = r["tokens"][1:v]
            stops = r.get("stop", ())
            views["stop"][i, : len(stops)] = stops
            views["limit"][i] = min(r.get("limit", v), v)
            for key, neutral in zip(("presence", "frequency", "repetition"), (0.0, 0.0, 1.0)):
                views[key][i] = r.get(key, neutral)
            if r.get("leaving") is not None:
                views["leaving"][i] = r["leaving"][:v]
            if r.get("close"):
                views["force_off"][i] = r["force_off"]
                views["close"][i, : len(r["close"])] = r["close"]
                views["close_len"][i] = len(r["close"])
                views["think_end"][i] = r["think_end"]
            if r.get("keys") is not None:
                views["keys"][i] = r["keys"]
            for key in ("q", "cand", "u_accept", "u_residual", "u_gumbel"):
                val = r.get(key)
                if val is not None:
                    val = val.numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
                    views[key][i] = val[: views[key].shape[1]]
            if r.get("mask_base") is not None:
                views["mask_row"][i * v : (i + 1) * v] = np.arange(r["mask_base"], r["mask_base"] + v)
            bias = r.get("bias")
            if bias:
                views["bias_tok"][i, : len(bias)] = [t for t, _ in bias]
                views["bias_val"][i, : len(bias)] = [val for _, val in bias]
            if r.get("ban_rows"):
                views["ban"][i, : len(r["ban"])] = r["ban"]
                views["ban_rows"][i] = min(r["ban_rows"], v)
        views["mask_step"][0] = mask_step
        if getattr(self, "lora", None) is not None and any(r.get("lora_slot", -1) >= 0 for r in rows):
            row_slots = [r.get("lora_slot", -1) for r in rows for _ in range(v)] + [-1] * ((b - len(rows)) * v)
            entries, lora_rows = step_entries(row_slots, b)
            views["lora_entries"][:] = entries
            views["lora_rows"][:] = lora_rows[: b * v]
            if "lora_slot" in views:
                views["lora_slot"][:] = row_slots[: b * v]
                if self.copies:
                    lanes, slots = self.lora.lanes_for(row_slots[: b * v], self.lane_counts(b))
                    views["lora_lane_count"][0] = lanes
                    views["lora_lanes"][:lanes] = slots
        rebuilds = [(r["slot"], *r["rebuild"]) for r in rows if r.get("rebuild") is not None]
        return (b, option), len(rows), flat.tobytes(), self._table_updates(rows), rebuilds

    def _table_updates(self, rows: list[dict]) -> list[tuple]:
        """(slot, first, total, ids) for each row whose block table differs from what the ranks have: the appended
        blocks when the slot holds the same sequence with the same block list (table_key), else the whole table."""
        updates = []
        for r in rows:
            slot, blocks, key = r["slot"], r["table"], r.get("table_key")
            total = len(blocks)
            sent = self.sent.get(slot)
            same = key is not None and sent is not None and sent[0] == key
            if same and sent[1] == total:
                continue
            first = sent[1] if same and sent[1] < total else 0
            updates.append((slot, first, total, np.asarray(blocks[first:], dtype=np.int32)))
            self.sent[slot] = (key, total)
        return updates

    def _apply_tables(self, updates: list) -> None:
        """Bring this rank's per-slot block tables up to date: (slot, first, total, ids) sets entries
        [first, total) of the slot's table to ids."""
        if updates:
            self.table_version += 1
        for slot, first, total, ids in updates:
            t = self.slot_tables.get(slot)
            if t is None or len(t) < total:
                grown = np.full(max(total, 64, 2 * (len(t) if t is not None else 0)), self.cache.scratch_block,
                                dtype=np.int32)
                if t is not None:
                    grown[:first] = t[:first]
                t = self.slot_tables[slot] = grown
            t[first:total] = ids
            self.slot_len[slot] = total

    def run_packed(self, key: tuple[int, int], n: int, data: bytes, updates: list,
                   rebuilds: list = ()) -> dict[str, torch.Tensor]:
        dev_buf, host_buf, views, _ = self.packed[key]
        b = key[0]
        self._host_free(key)
        host_buf.numpy()[:] = np.frombuffer(data, dtype=np.uint8)
        graph, x, out = self.graph_of(key, views, n)
        dev_buf.copy_(host_buf, non_blocking=True)
        if dev_buf.is_cuda:
            self.host_copied.setdefault(key, torch.cuda.Event()).record(torch.cuda.current_stream(self.device))
        self._apply_tables(updates)
        for slot, prompt, output in rebuilds:
            self.penalties.rebuild(slot, prompt, output)
        slots = tuple(int(s) for s in views["slots"][:n])
        width = max(self.slot_len[s] for s in slots)
        sent = (slots, width, self.table_version)
        if self.tables_sent.get(key) != sent:
            table = np.full((b, width), self.cache.scratch_block, dtype=np.int32)
            for i, s in enumerate(slots):
                table[i, : self.slot_len[s]] = self.slot_tables[s][: self.slot_len[s]]
            x["tables"][:, :width].copy_(torch.from_numpy(table), non_blocking=True)
            self.tables_sent[key] = sent
        graph.replay()
        result = {k: v[:n] for k, v in out.items() if k != "hidden"}
        lp_set = self._step_sets(views)[2]
        if key in lp_set and bool(views["logprobs"][:n].any()):
            lp_graph, lp = lp_set[key]
            lp_graph.replay()
            v = step_rows(key[1])
            result.update({k: t.view(b, v, *t.shape[1:])[:n] for k, t in lp.items()})
        return result

    def _host_free(self, key: tuple[int, int]) -> None:
        """Wait until the last copy from the packed host buffer of key has run (a step of several parts writes the
        buffer again while the copy of the part before can still wait in the stream)."""
        copied = self.host_copied.get(key)
        if copied is not None:
            copied.synchronize()

    def graph_of(self, key: tuple[int, int], views: dict, n: int) -> tuple:
        """(graph, inputs, outputs) that a step of key replays: the whole-vocabulary graph when one of its n rows
        samples from the whole vocabulary (wide_temp > 0 in the packed views) or asks for logprobs, else the graph
        without that work. Every rank reads the same packed bytes, so all ranks replay the same graph."""
        narrow_set, wide_set, _ = self._step_sets(views)
        if key in wide_set and bool((views["wide_temp"][:n] > 0).any() or views["logprobs"][:n].any()):
            return wide_set[key]
        return narrow_set[key]

    def _step_sets(self, views: dict) -> tuple[dict, dict, dict]:
        """The (narrow, wide, logprob) graph sets that the packed step (host views) replays: the copy sets of its
        lane count (lora_lane_count, 0: the copy sets without lanes) when it has rows of adapters with copies, else
        the LoRA sets when it has adapter rows, else the plain sets."""
        if self._copy_step(views):
            lanes = int(views["lora_lane_count"][0])
            return self.lane_sets[lanes] if lanes else (self.copy_graphs, self.copy_wide, self.copy_lp)
        if self._lora_step(views):
            return self.lora_graphs, self.lora_wide, self.lora_lp
        return self.graphs, self.wide_graphs, self.lp_graphs

    def _copy_step(self, views: dict) -> bool:
        """Whether the packed step (host views) has rows of adapters with copies that the copy graphs take: then
        the copy variants run."""
        if not getattr(self, "copies", False):
            return False
        slots = self.lora.copy_slots()
        return bool(slots) and bool(np.isin(views["lora_slot"], list(slots)).any())

    def _lora_step(self, views: dict) -> bool:
        """Whether the packed step (host views) has adapter rows: then the LoRA variants run."""
        if getattr(self, "lora", None) is None:
            return False
        e = views["lora_entries"]
        return bool((e[:, 2] > e[:, 1]).any())

    def to_host_start(self, out: dict[str, torch.Tensor], part: int = 0) -> tuple[dict, torch.cuda.Event | None]:
        """(the outputs of a step in pinned host memory, an event after their copies; None on the CPU), without the wait: work queued
        after this call (the next part of a decode step, which writes the same output buffers) runs while the host
        waits for the event. Each part of a step has its own host tensors; the same part of the next step reuses
        them."""
        host = {}
        for name, t in out.items():
            if not isinstance(t, torch.Tensor):
                host[name] = t
                continue
            key = (part, name, tuple(t.shape), t.dtype)
            buf = self.host_out.get(key)
            if buf is None:
                buf = torch.empty(t.shape, dtype=t.dtype, pin_memory=self.device.type == "cuda")
                self.host_out[key] = buf
            buf.copy_(t, non_blocking=True)
            host[name] = buf
        if self.device.type != "cuda":
            return host, None
        copied = torch.cuda.Event()
        copied.record(torch.cuda.current_stream(self.device))
        return host, copied


def eligible(params, top_k_max: int = KMAX) -> bool:
    """Whether a request's sampling fits the graph's device acceptance (penalties included): greedy, a top_k of 1 ..
    top_k_max, or top_k 0 with any top_p (the whole vocabulary, spec.full_vocab_row); not a request whose sampling
    takes the host path (sampling.host_only)."""
    return not_eligible(params, top_k_max) is None


def not_eligible(params, top_k_max: int = KMAX) -> str | None:
    """Why a request's sampling does not fit the graph's device acceptance ("host_only": a request whose sampling
    takes the host path in every step, sampling.host_only; "logprobs" with SEVENTY_SPEC_FULL_VOCAB=0, "logit_bias":
    more than BIAS_SLOTS entries, or "sampling": a top_k above top_k_max, or top_k 0 with SEVENTY_SPEC_FULL_VOCAB=0),
    or None when it fits (eligible). Prompt logprobs come from the prompt steps and do not concern the decode steps."""
    if host_only(params):
        return "host_only"
    if params.logprobs is not None and not FULL_VOCAB:
        return "logprobs"
    if len(params.logit_bias) > BIAS_SLOTS:
        return "logit_bias"
    if params.temperature == 0:
        return None
    if 1 <= params.top_k <= top_k_max or full_vocab_row(params.temperature, params.top_k, params.top_p):
        return None
    return "sampling"
