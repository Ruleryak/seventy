"""FP32 CPU reference of the Mistral 5 Nano text model (mistralai/NemoChonk-Nano-95B-A7B-Preview), for one sequence.

It reads the Mistral-format checkpoint (params.json and consolidated-*.safetensors) one block at a time, so a run
needs only a few GiB of host memory. It is the oracle for the Nano kernels and for seventy's Nano model; the
`transformers` package has no implementation of this model. docs/DESIGN.md (Mistral 5 Nano) describes the
model.

The math is ported from Mistral's vLLM fork (Apache-2.0): vllm/models/mistral/mistral_large5/nvidia/ gdp.py,
indexer.py, sparse_mqa.py, moe.py, mlp.py, wide_residual.py, mtp.py and model.py; the delta rule from
vllm/third_party/flash_linear_attention/ops/fused_recurrent.py (flash-linear-attention, MIT); the block structure
also from llama.cpp (MIT), src/models/nemochonk.cpp.

Numerics: FP32 for all activations, states and caches. The FP8 layers use the BF16 master weights, or with
fp8_weights the FP8 E4M3 values that the reference serves (round of w / qscale, clamp to 448). The MXFP4 experts are
exact. Options emulate the FP8 indexer and the FP8 K/V cache of the reference (off by default).
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "U8": torch.uint8,
                      "F8_E4M3": torch.float8_e4m3fn, "I32": torch.int32, "I64": torch.int64}
MIXERS = "M*"
FFNS = "-E"


@dataclass(frozen=True)
class Block:
    """One block of the hybrid pattern: a mixer ("M" or "*"), an optional FFN ("-", "E" or ""), the sublayer index of
    the mixer and the sublayer index that holds the FFN's tensors (the mixer's for "E", its own for "-")."""

    index: int
    mixer: str
    ffn: str
    mixer_sublayer: int
    ffn_sublayer: int | None


def parse_blocks(pattern: str) -> list[Block]:
    """The blocks of a hybrid_layer_pattern: each mixer with the FFN character right after it."""
    blocks: list[Block] = []
    for position, symbol in enumerate(pattern):
        if symbol in MIXERS:
            blocks.append(Block(len(blocks), symbol, "", position, None))
        elif symbol in FFNS and blocks and not blocks[-1].ffn:
            last = blocks[-1]
            holder = last.mixer_sublayer if symbol == "E" else position
            blocks[-1] = Block(last.index, last.mixer, symbol, last.mixer_sublayer, holder)
        else:
            raise ValueError(f"unexpected {symbol!r} at {position} of the hybrid_layer_pattern")
    return blocks


class Shards:
    """Tensor lookup over the safetensors files of a folder (header offsets, reads on demand)."""

    def __init__(self, folder: Path):
        self.entries: dict[str, tuple[Path, int, str, list[int]]] = {}
        for path in sorted(folder.glob("consolidated*.safetensors")):
            with open(path, "rb") as handle:
                size = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(size))
            header.pop("__metadata__", None)
            for name, info in header.items():
                start, _ = info["data_offsets"]
                self.entries[name] = (path, 8 + size + start, info["dtype"], info["shape"])

    def __contains__(self, name: str) -> bool:
        return name in self.entries

    def names(self) -> list[str]:
        """All tensor names."""
        return list(self.entries)

    def get(self, name: str) -> torch.Tensor:
        """The tensor in its stored dtype (a copy in host memory)."""
        path, offset, dtype_name, shape = self.entries[name]
        dtype = SAFETENSORS_DTYPES[dtype_name]
        count = math.prod(shape)
        nbytes = count * torch.empty(0, dtype=dtype).element_size()
        with open(path, "rb") as handle:
            handle.seek(offset)
            raw = bytearray(handle.read(nbytes))
        return torch.frombuffer(raw, dtype=dtype).reshape(shape)


class GGUFShards:
    """The Shards lookup over a nemochonk GGUF folder (seventy.gguf_nemochonk.NemoChonkGGUF): every tensor under its
    checkpoint name as its dequantized FP32 values; the routed experts of any GGUF type through expert_values."""

    def __init__(self, folder: Path):
        from seventy.gguf_nemochonk import NemoChonkGGUF

        self.ckpt = NemoChonkGGUF(folder)

    def __contains__(self, name: str) -> bool:
        return name in self.ckpt.names_map

    def names(self) -> list[str]:
        """All tensor names but the experts'."""
        return list(self.ckpt.names_map)

    def get(self, name: str) -> torch.Tensor:
        """The FP32 tensor (rows of the embedding table and the output head on the CPU)."""
        return self.ckpt.tensor(name).float()

    def expert_values(self, prefix: str, expert: int, proj: str) -> torch.Tensor:
        """FP32 weight of routed expert expert of proj ("w1" or "w2") under prefix ("layers.5.")."""
        from seventy.gguf import dequantize

        rows, kind, k = self.ckpt.gguf_experts(prefix.rstrip("."), proj, expert, expert + 1)
        return torch.from_numpy(dequantize(rows[0], kind).reshape(rows.shape[1], k)).float()

    def embed(self, tokens: list[int]) -> torch.Tensor:
        """Rows of the embedding table in FP32."""
        return torch.stack([self.ckpt.rows("tok_embeddings.weight", t, t + 1)[0].float().cpu() for t in tokens])


def fp8_e4m3_values(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """FP32 weight of a block-scaled FP8 layer as the reference serves it: fp8_e4m3(clamp(w / s, 448)) * s, with one
    scale per row and block of in / qscale.shape[1] inputs."""
    rows, cols = weight.shape
    block = cols // qscale.shape[1]
    scale = qscale.float().repeat_interleave(block, dim=1)
    scaled = (weight.float() / scale).clamp(-448.0, 448.0)
    return scaled.to(torch.float8_e4m3fn).float() * scale


def mxfp4_values(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP32 weight [rows, 2 * packed columns] of an MXFP4 tensor: byte j holds code 2j (low nibble) and 2j + 1 (high
    nibble), code -> E2M1 value, times 2^(scale byte - 127) for each group of 32 values."""
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(packed.shape[0], -1).long()
    values = table[codes]
    factors = torch.pow(2.0, scale.float() - 127.0).repeat_interleave(32, dim=1)
    return values * factors


def power_of_two_scale(amax: torch.Tensor, floor: float = 1e-10) -> torch.Tensor:
    """The reference's UE8M0 scale of a group: the smallest power of two s with max(amax, floor) / s <= 448."""
    return torch.pow(2.0, torch.ceil(torch.log2(amax.clamp_min(floor) / 448.0)))


def fp8_round_groups(values: torch.Tensor, group: int) -> torch.Tensor:
    """values after FP8 E4M3 storage with one power-of-two scale per group of the last dimension."""
    shape = values.shape
    grouped = values.reshape(*shape[:-1], shape[-1] // group, group)
    scale = power_of_two_scale(grouped.abs().amax(dim=-1, keepdim=True))
    stored = (grouped / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return stored.reshape(shape)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """x / sqrt(mean(x^2) + eps) * weight over the last dimension."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm over the last dimension (biased variance)."""
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """relu(clamp * tanh(x / clamp))^2."""
    return torch.relu(clamp * torch.tanh(x / clamp)).square()


@dataclass
class Options:
    """Numerics of a reference run. The defaults give the exact FP32 math of the weights that the engine serves: the
    BF16 masters of the FP8 layers, or their FP8 serving form when SEVENTY_NANO_FP8=1 (seventy's --nano-fp8)."""

    fp8_weights: bool = field(default_factory=lambda: os.environ.get("SEVENTY_NANO_FP8", "0") == "1")
    fp8_indexer: bool = False
    fp8_kv: bool = False
    threads: int = 16


@dataclass
class SequenceCache:
    """The state of one sequence: per GDP block the conv inputs and the delta-rule state, per DSA block the keys,
    values and indexer keys of all past tokens; the same for the MTP layer."""

    conv: dict[int, torch.Tensor] = field(default_factory=dict)
    state: dict[int, torch.Tensor] = field(default_factory=dict)
    keys: dict[int, torch.Tensor] = field(default_factory=dict)
    values: dict[int, torch.Tensor] = field(default_factory=dict)
    index_keys: dict[int, torch.Tensor] = field(default_factory=dict)
    length: int = 0


class NemoChonkReference:
    """The text model and its MTP layer, block by block from the checkpoint."""

    def __init__(self, folder: str | Path, options: Options | None = None, blocks: int | None = None):
        self.folder = Path(folder)
        self.options = options or Options()
        self.params = json.loads((self.folder / "params.json").read_text())
        self.shards = GGUFShards(self.folder) if any(self.folder.glob("*.gguf")) else Shards(self.folder)
        self.blocks = parse_blocks(self.params["hybrid_layer_pattern"])
        if blocks is not None:
            self.blocks = self.blocks[:blocks]
        p = self.params
        self.hidden = p["dim"]
        self.eps = p["norm_eps"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        self.gdp = p["gdp"]
        self.dsa = p["dsa"]
        self.moe = p["moe"]
        self.streams = p["residual"]["wide_residual"]["num_residuals"]
        self.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        self.mtp_params = p.get("mtp") or {}
        torch.set_num_threads(self.options.threads)

    def tensor(self, name: str) -> torch.Tensor:
        """A checkpoint tensor in FP32; FP8 layers (with a qscale_weight) as served, unless fp8_weights is off."""
        weight = self.shards.get(name)
        scale_name = name[: -len("weight")] + "qscale_weight" if name.endswith(".weight") else None
        if self.options.fp8_weights and scale_name and scale_name in self.shards:
            return fp8_e4m3_values(weight, self.shards.get(scale_name))
        return weight.float()

    def read_factors(self, prefix: str) -> torch.Tensor:
        """sigmoid(read_logit) of a reader."""
        return torch.sigmoid(self.tensor(prefix + "read_logit"))

    def stream_read(self, streams: torch.Tensor, prefix: str, norm: str) -> torch.Tensor:
        """rms(sum_s sigmoid(read_logit[s]) X[s]; norm) for a reader at prefix and a norm weight name."""
        mixed = torch.einsum("s,tsd->td", self.read_factors(prefix), streams)
        return rms_norm(mixed, self.tensor(norm), self.eps)

    def stream_write(self, streams: torch.Tensor, prefix: str, update: torch.Tensor) -> torch.Tensor:
        """X[s] <- (1 - max_forget sigmoid(-retention_logit[s])) X[s] + 2 sigmoid(write_logit[s]) update."""
        write = 2.0 * torch.sigmoid(self.tensor(prefix + "writer.write_logit"))
        retention = 1.0 - self.max_forget * torch.sigmoid(-self.tensor(prefix + "writer.discount.retention_logit"))
        return streams * retention[None, :, None] + write[None, :, None] * update[:, None, :]

    def gdp_mixer(self, sublayer: int, x: torch.Tensor, cache: SequenceCache, key: int) -> torch.Tensor:
        """Gated DeltaProduct over the rows x [T, H] of one sequence, after cache (conv inputs, state)."""
        g = self.gdp
        heads, dk, dv, steps, taps = (g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"],
                                      g["conv_kernel_size"])
        prefix = f"layers.{sublayer}.attention."
        rows = x.shape[0]
        raw = torch.cat([x @ self.tensor(prefix + f"w{part}.weight").T for part in "qkv"], dim=-1)
        conv_weight = torch.cat([self.tensor(prefix + f"{part}_conv1d.weight") for part in "qkv"], dim=0)
        past = cache.conv.get(key, torch.zeros(taps - 1, raw.shape[1]))
        window = torch.cat([past, raw], dim=0)
        cache.conv[key] = window[-(taps - 1):].clone()
        frames = window.unfold(0, taps, 1)
        mixed = F.silu((frames * conv_weight[None]).sum(dim=-1))
        q, k, v = mixed.split([heads * dk, heads * steps * dk, heads * steps * dv], dim=-1)
        q = q.reshape(rows, heads, dk)
        k = k.reshape(rows, heads, steps, dk)
        v = v.reshape(rows, heads, steps, dv)
        q = q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * dk ** -0.5
        k = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        decay_logit = x @ self.tensor(prefix + "w_decay.weight").T
        beta = torch.sigmoid(x @ self.tensor(prefix + "w_beta.weight").T).reshape(rows, heads, steps)
        a_log = self.tensor(prefix + "decay.A_log")
        dt_bias = self.tensor(prefix + "decay.dt_bias")
        log_decay = -torch.exp(a_log) * F.softplus(decay_logit + dt_bias)
        lower = (g.get("decay") or {}).get("lower_bound")
        if lower is not None:
            log_decay = log_decay.clamp_min(lower)
        state = cache.state.get(key, torch.zeros(heads, dv, dk))
        outputs = torch.empty(rows, heads, dv)
        for t in range(rows):
            state = state * torch.exp(log_decay[t])[:, None, None]
            for j in range(steps):
                kj = k[t, :, j]
                error = v[t, :, j] - torch.einsum("hvk,hk->hv", state, kj)
                state = state + beta[t, :, j, None, None] * error[:, :, None] * kj[:, None, :]
            outputs[t] = torch.einsum("hvk,hk->hv", state, q[t])
        cache.state[key] = state
        gate = (x @ self.tensor(prefix + "wo_gate.weight").T).reshape(rows, heads, dv)
        gated = outputs * F.silu(gate)
        norm_weight = self.tensor(prefix + "o_norm.weight").reshape(heads, dv)
        normed = rms_norm(gated, norm_weight, self.eps).reshape(rows, heads * dv)
        return normed @ self.tensor(prefix + "wo.weight").T

    def dsa_mixer(self, prefix: str, dsa: dict, x: torch.Tensor, cache: SequenceCache, key: int,
                  fp8_kv: bool) -> torch.Tensor:
        """Sparse MQA with the lightning indexer over the rows x [T, H] of one sequence, after cache."""
        heads, head_dim = self.params["n_heads"], self.params["head_dim"]
        index_heads, index_dim, top = dsa["n_heads"], dsa["head_dim"], dsa["topk"]
        index_eps = dsa.get("norm_eps", 1e-6)
        rows = x.shape[0]
        q = (x @ self.tensor(prefix + "wq.weight").T).reshape(rows, heads, head_dim)
        k = x @ self.tensor(prefix + "wk.weight").T
        v = x @ self.tensor(prefix + "wv.weight").T
        if fp8_kv:
            k, v = fp8_round_groups(k, 128), fp8_round_groups(v, 128)
        index_q = layer_norm(x, self.tensor(prefix + "indexer.q_input_norm.weight"),
                             self.tensor(prefix + "indexer.q_input_norm.bias"), index_eps)
        index_q = (index_q @ self.tensor(prefix + "indexer.wq_b.weight").T).reshape(rows, index_heads, index_dim)
        index_k = layer_norm(x @ self.tensor(prefix + "indexer.wk.weight").T,
                             self.tensor(prefix + "indexer.k_norm.weight"),
                             self.tensor(prefix + "indexer.k_norm.bias"), index_eps)
        head_weights = (x @ self.tensor(prefix + "indexer.weights_proj.weight").T) * (index_dim * index_heads) ** -0.5
        if self.options.fp8_indexer:
            index_q = fp8_round_groups(index_q, index_dim)
            index_k = fp8_round_groups(index_k, index_dim)
        all_k = torch.cat([cache.keys.get(key, torch.zeros(0, head_dim)), k])
        all_v = torch.cat([cache.values.get(key, torch.zeros(0, head_dim)), v])
        all_index_k = torch.cat([cache.index_keys.get(key, torch.zeros(0, index_dim)), index_k])
        cache.keys[key], cache.values[key], cache.index_keys[key] = all_k, all_v, all_index_k
        start = all_k.shape[0] - rows
        visible = torch.arange(all_k.shape[0])[None, :] <= (start + torch.arange(rows))[:, None]
        allowed = visible.clone()
        if all_k.shape[0] > top:
            scores = torch.einsum("thd,sd->ths", index_q, all_index_k).relu()
            scores = torch.einsum("ths,th->ts", scores, head_weights)
            scores = scores.masked_fill(~visible, float("-inf"))
            wide = visible.sum(dim=1) > top
            chosen = scores.topk(top, dim=1).indices
            picked = torch.zeros_like(visible).scatter_(1, chosen, True)
            allowed = torch.where(wide[:, None], picked & visible, visible)
        logits = torch.einsum("thd,sd->ths", q, all_k) * head_dim ** -0.5
        logits = logits.masked_fill(~allowed[:, None, :], float("-inf"))
        attended = torch.einsum("ths,sd->thd", torch.softmax(logits, dim=-1), all_v)
        return attended.reshape(rows, heads * head_dim) @ self.tensor(prefix + "wo.weight").T

    def latent_moe(self, prefix: str, shared_input: torch.Tensor, routed_input: torch.Tensor,
                   trace: Callable[[str, torch.Tensor], None] | None = None) -> torch.Tensor:
        """Routed experts on routed_input (sigmoid router with score-space bias, latent space with its RMS norm) plus
        the shared expert on shared_input."""
        m = self.moe
        logits = routed_input @ self.tensor(prefix + "gate.weight").T
        scores = torch.sigmoid(logits)
        keys = scores + self.tensor(prefix + "router_biases") if m.get("use_load_balancing_bias", True) else scores
        chosen = keys.topk(m["num_experts_per_tok"], dim=-1).indices
        weights = scores.gather(1, chosen)
        weights = weights / weights.sum(dim=-1, keepdim=True) * m["routed_scale"]
        latent = routed_input @ self.tensor(prefix + "routed_expert_down_proj.weight").T
        mixed = torch.zeros_like(latent)
        for expert in chosen.unique().tolist():
            token_rows, slots = (chosen == expert).nonzero(as_tuple=True)
            if isinstance(self.shards, GGUFShards):
                up, down = (self.shards.expert_values(prefix, expert, proj) for proj in ("w1", "w2"))
            else:
                up = mxfp4_values(self.shards.get(prefix + f"experts.{expert}.w1.weight"),
                                  self.shards.get(prefix + f"experts.{expert}.w1.weight_scale"))
                down = mxfp4_values(self.shards.get(prefix + f"experts.{expert}.w2.weight"),
                                    self.shards.get(prefix + f"experts.{expert}.w2.weight_scale"))
            hidden = clamped_relu2(latent[token_rows] @ up.T, self.clamp)
            mixed.index_add_(0, token_rows, weights[token_rows, slots, None] * (hidden @ down.T))
        if trace:
            trace("router_logits", logits)
            trace("experts", chosen)
            trace("expert_weights", weights)
            trace("latent", latent)
            trace("latent_sum", mixed)
        routed = rms_norm(mixed, self.tensor(prefix + "routed_expert_norm.weight"), self.eps)
        routed = routed @ self.tensor(prefix + "routed_expert_up_proj.weight").T
        shared = clamped_relu2(shared_input @ self.tensor(prefix + "shared_experts.w1.weight").T, self.clamp)
        shared = shared @ self.tensor(prefix + "shared_experts.w2.weight").T
        return routed + shared

    def dense_ffn(self, prefix: str, x: torch.Tensor) -> torch.Tensor:
        """w2 act(w1 x) of a dense sublayer."""
        hidden = clamped_relu2(x @ self.tensor(prefix + "ffn.ffn.w1.weight").T, self.clamp)
        return hidden @ self.tensor(prefix + "ffn.ffn.w2.weight").T

    def block(self, block: Block, streams: torch.Tensor, cache: SequenceCache,
              trace: Callable[[str, torch.Tensor], None] | None = None) -> torch.Tensor:
        """One block over the rows of one sequence: streams [T, 3, H] in, streams out."""
        i = block.mixer_sublayer
        prefix = f"layers.{i}."

        def emit(name: str, value: torch.Tensor) -> None:
            if trace:
                trace(f"block{block.index}.{name}", value)

        mixer_input = self.stream_read(streams, prefix + "attention_connection.reader.",
                                       prefix + "attention_norm.weight")
        emit("mixer_input", mixer_input)
        routed_input = None
        if block.ffn == "E":
            routed_input = self.stream_read(streams, prefix + "shortcut_moe_reader.",
                                            prefix + "shortcut_moe_pre_norm.weight")
            emit("routed_input", routed_input)
        if block.mixer == "M":
            mixed = self.gdp_mixer(i, mixer_input, cache, block.index)
        else:
            mixed = self.dsa_mixer(prefix + "attention.", self.dsa, mixer_input, cache, block.index,
                                   self.options.fp8_kv)
        emit("mixer_output", mixed)
        streams = self.stream_write(streams, prefix + "attention_connection.", mixed)
        if block.ffn:
            holder = f"layers.{block.ffn_sublayer}."
            ffn_input = self.stream_read(streams, holder + "ffn_connection.reader.", holder + "ffn_norm.weight")
            emit("ffn_input", ffn_input)
            if block.ffn == "E":
                update = self.latent_moe(prefix, ffn_input, routed_input,
                                         (lambda n, v: emit("moe." + n, v)) if trace else None)
            else:
                update = self.dense_ffn(holder, ffn_input)
            emit("ffn_output", update)
            streams = self.stream_write(streams, holder + "ffn_connection.", update)
        emit("streams", streams)
        return streams

    def head(self, hidden: torch.Tensor, rows: str = "all") -> torch.Tensor:
        """FP32 logits [T, vocab] of hidden states (after the final norm); rows "last" keeps the last row."""
        if rows == "last":
            hidden = hidden[-1:]
        weight = self.shards.get("output.weight")
        chunk = 32768
        parts = [hidden @ weight[start:start + chunk].float().T for start in range(0, weight.shape[0], chunk)]
        return torch.cat(parts, dim=-1)

    def embed(self, tokens: list[int]) -> torch.Tensor:
        """Rows of tok_embeddings in FP32."""
        if isinstance(self.shards, GGUFShards):
            return self.shards.embed(tokens)
        name = "tok_embeddings.weight"
        if name not in self.shards:
            name = "mm_embeddings.tok_embeddings.weight"
        path, offset, dtype_name, shape = self.shards.entries[name]
        dtype = SAFETENSORS_DTYPES[dtype_name]
        row_bytes = shape[1] * torch.empty(0, dtype=dtype).element_size()
        rows = []
        with open(path, "rb") as handle:
            for token in tokens:
                handle.seek(offset + token * row_bytes)
                rows.append(torch.frombuffer(bytearray(handle.read(row_bytes)), dtype=dtype).float())
        return torch.stack(rows)

    def forward(self, tokens: list[int], cache: SequenceCache, logits: str = "all",
                trace: Callable[[str, torch.Tensor], None] | None = None) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Run tokens (the next tokens of the sequence in cache) through the blocks. Returns the logits ("all",
        "last" or "none") and the final hidden states [T, H] (after the readout and norm, the MTP's input)."""
        embedded = self.embed(tokens)
        streams = embedded[:, None, :].repeat(1, self.streams, 1)
        for block in self.blocks:
            streams = self.block(block, streams, cache, trace)
        hidden = self.stream_read(streams, "wide_residual_readout.", "norm.weight")
        if trace:
            trace("final_hidden", hidden)
        cache.length += len(tokens)
        if logits == "none":
            return None, hidden
        return self.head(hidden, logits), hidden

    def mtp(self, hidden: torch.Tensor, next_tokens: list[int], cache: SequenceCache,
            logits: str = "all") -> tuple[torch.Tensor | None, torch.Tensor]:
        """One pass of the MTP layer: hidden [T, H] (trunk output at positions p, or the MTP's own output) with the
        embeddings of the tokens at p + 1. Its DSA cache is the cache's key -1. Returns logits for p + 2 and the
        MTP's output hidden state."""
        e = rms_norm(self.embed(next_tokens), self.tensor("mtp_norm_e.weight"), self.eps)
        h = rms_norm(hidden, self.tensor("mtp_norm_h.weight"), self.eps)
        x = torch.cat([e, h], dim=-1) @ self.tensor("mtp_linear.weight").T
        prefix = "mtp_layers.0."
        dsa = dict(self.mtp_params.get("dsa") or self.dsa)
        attention_input = rms_norm(x, self.tensor(prefix + "attention_norm.weight"), self.eps)
        attention = self.dsa_mixer(prefix + "attention.", dsa, attention_input, cache, -1,
                                   self.options.fp8_kv and bool(dsa.get("fp8_kv_cache")))
        after = x + attention
        shared_input = rms_norm(after, self.tensor(prefix + "ffn_norm.weight"), self.eps)
        routed_input = (rms_norm(x, self.tensor(prefix + "shortcut_moe_pre_norm.weight"), self.eps)
                        if self.mtp_params.get("shortcut_moe", True) else shared_input)
        out = rms_norm(after + self.latent_moe(prefix, shared_input, routed_input),
                       self.tensor("mtp_norm.weight"), self.eps)
        if logits == "none":
            return None, out
        return self.head(out, logits), out


def pattern_blocks(params: dict) -> list[Block]:
    """The blocks of a params.json dictionary."""
    return parse_blocks(params["hybrid_layer_pattern"])


def snapshot(repo: str = "mistralai/NemoChonk-Nano-95B-A7B-Preview") -> Path:
    """The local snapshot folder of the checkpoint in the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, local_files_only=True))


def name_kind(name: str) -> str:
    """A short class of a checkpoint tensor name (for loader checks): mtp, vision, expert, layer or top."""
    if name.startswith("mtp_"):
        return "mtp"
    if name.startswith("mm_embeddings.") and name != "mm_embeddings.tok_embeddings.weight":
        return "vision"
    if re.match(r"layers\.\d+\.experts\.\d+\.", name):
        return "expert"
    if name.startswith("layers."):
        return "layer"
    return "top"
