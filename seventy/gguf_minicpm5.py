"""llama.cpp GGUF files of the minicpm5_moe architecture (MiniCPM5-15B-A2.5B) and of the llama architecture (dense
models such as MiniCPM5-2B and -1B), read like the Hugging Face checkpoint.

The names follow llama.cpp's converter (MIT), conversion/minicpm.py (MiniCPM5MoEModel), conversion/llama.py
(LlamaModel) and gguf-py's tensor map: blk.N.attn_q and blk.N.attn_gate of minicpm5_moe are the query rows and the
gate rows of each head of the checkpoint's q_proj (here interleaved again per head: query rows, then gate rows); the
llama converter permutes the rows of q_proj and k_proj for llama.cpp's interleaved rotary pairs (LlamaModel.permute;
here undone); the routed experts are stacked (ffn_gate_exps, ffn_up_exps, ffn_down_exps) and stay in their GGUF
blocks (float experts load as FP16: moe.MoE._load_gguf_float); the norms are stored as they are (no 1 + w
offset)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .gguf import BLOCKS, GGUFCheckpoint, Tensor, model_files, open_model

_LAYER = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
    "ffn_gate_shexp.weight": "mlp.shared_experts.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_experts.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_experts.down_proj.weight",
}
_EXPERTS = {"ffn_gate_exps.weight": "gate", "ffn_up_exps.weight": "up", "ffn_down_exps.weight": "down"}


class MiniCPM5GGUF(GGUFCheckpoint):
    """A minicpm5_moe or llama GGUF model under the checkpoint's names (module docstring). The reading methods are
    those of GGUFCheckpoint; reordered[name] = (GGUF tensors, the row of their concatenation for each checkpoint row)
    gives q_proj (and k_proj of llama models) in the checkpoint's row order."""

    pack_dense = True

    def __init__(self, path: str | Path, text_prefix: str = "model."):
        main, _ = model_files(path)
        if not main:
            raise ValueError(f"no GGUF model file in {path}")
        self.metadata, self.raw = open_model(main[0])
        m = self.metadata
        arch = m.get("general.architecture")
        if arch not in ("minicpm5_moe", "llama"):
            raise ValueError(f"{main[0]}: GGUF architecture {arch!r} is not minicpm5_moe or llama")
        a = arch + "."
        self.arch = arch
        self.prefix = text_prefix
        self.key_heads = self.value_heads = 1
        self.key_dim = self.value_dim = 1
        self.heads = int(m[a + "attention.head_count"])
        self.kv_heads = int(m.get(a + "attention.head_count_kv") or self.heads)
        self.head_dim = int(m.get(a + "attention.key_length") or int(m[a + "embedding_length"]) // self.heads)
        self.layers = int(m[a + "block_count"])
        self._cache: dict[str, np.ndarray] = {}
        self.names_map: dict[str, tuple] = {}
        self.expert_map: dict[str, dict[str, Tensor]] = {}
        self.slices: dict = {}
        self.row_views: dict = {}
        self.stacks: dict = {}
        self.meta_tensors: dict = {}
        self.reordered: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
        p = text_prefix
        self.names_map[f"{p}embed_tokens.weight"] = ("token_embd.weight",)
        self.names_map["lm_head.weight"] = ("output.weight",) if "output.weight" in self.raw else ("token_embd.weight",)
        self.names_map[f"{p}norm.weight"] = ("output_norm.weight",)
        unknown = []
        for raw in self.raw:
            if not raw.startswith("blk."):
                if raw not in ("token_embd.weight", "output.weight", "output_norm.weight"):
                    unknown.append(raw)
                continue
            _, block, suffix = raw.split(".", 2)
            base = f"{p}layers.{block}."
            if suffix == "attn_q.weight" and arch == "llama":
                self.reordered[base + "self_attn.q_proj.weight"] = ((raw,), self._unpermute(self.heads))
            elif suffix == "attn_k.weight" and arch == "llama":
                self.reordered[base + "self_attn.k_proj.weight"] = ((raw,), self._unpermute(self.kv_heads))
            elif suffix in _LAYER:
                self.names_map[base + _LAYER[suffix]] = (raw,)
            elif suffix in _EXPERTS:
                self.expert_map.setdefault(base + "mlp.experts", {})[_EXPERTS[suffix]] = self.raw[raw]
            elif suffix == "attn_q.weight":
                gate = f"blk.{block}.attn_gate.weight"
                rows = self.raw[raw].data.shape[0] + self.raw[gate].data.shape[0]
                self.reordered[base + "self_attn.q_proj.weight"] = ((raw, gate), self._interleave(rows))
            elif suffix != "attn_gate.weight":
                unknown.append(raw)
        if unknown:
            raise ValueError(f"GGUF tensors that seventy does not map: {unknown[:8]}")

    def __contains__(self, name: str) -> bool:
        return name in self.names_map or name in self.reordered

    def names(self, prefix: str = "") -> list[str]:
        return sorted(n for n in (*self.names_map, *self.reordered) if n.startswith(prefix))

    def _interleave(self, rows: int) -> np.ndarray:
        """Rows of [attn_q; attn_gate] in the order of q_proj: per head its query rows, then its gate rows."""
        d, h = self.head_dim, rows // (2 * self.head_dim)
        i = np.arange(rows)
        head, part, j = i // (2 * d), (i // d) % 2, i % d
        return part * h * d + head * d + j

    def _unpermute(self, heads: int) -> np.ndarray:
        """Rows of a llama GGUF attn_q or attn_k in the checkpoint's order: the converter stores row (h, p, j) of each
        head's halves p (rotate-half pairs) at h * D + 2 j + p."""
        d = self.head_dim
        i = np.arange(heads * d)
        head, part, j = i // d, (i % d) // (d // 2), i % (d // 2)
        return head * d + 2 * j + part

    def _restore(self, name: str) -> np.ndarray:
        if name in self.reordered:
            raws, order = self.reordered[name]
            both = np.concatenate([self._dequantize(self.raw[r]) for r in raws], axis=0)
            return np.ascontiguousarray(both[order])
        x = np.concatenate([self._dequantize(self.raw[r]) for r in self.names_map[name]], axis=0)
        if name.endswith("e_score_correction_bias"):
            return x.reshape(-1)
        return x

    def shape(self, name: str) -> tuple[int, ...]:
        if name in self.reordered:
            shapes = [self.raw[r].shape for r in self.reordered[name][0]]
            return (sum(s[0] for s in shapes), *shapes[0][1:])
        return super().shape(name)

    def gguf_type(self, module: str) -> str | None:
        name = f"{module}.weight"
        if name in self.reordered:
            kinds = {self.raw[r].type for r in self.reordered[name][0]}
            kind = kinds.pop()
            return kind if not kinds and kind not in ("F32", "F16", "BF16") else None
        return super().gguf_type(module)

    def gguf_part(self, module: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None):
        """GGUFCheckpoint.gguf_part; for a reordered weight its GGUF rows in the checkpoint's order, when its tensors
        have one block type."""
        name = f"{module}.weight"
        if name not in self.reordered:
            return super().gguf_part(module, rows, cols)
        raws, order = self.reordered[name]
        parts = [self.raw[r] for r in raws]
        kind = parts[0].type
        if any(t.type != kind or t.dims[0] != parts[0].dims[0] for t in parts) or kind in ("F32", "F16", "BF16"):
            return None
        values, size = BLOCKS[kind]
        k = parts[0].dims[0]
        c0, c1 = cols or (0, k)
        if c0 % values or c1 % values:
            return None
        r0, r1 = rows or (0, len(order))
        data = np.concatenate([t.data for t in parts], axis=0) if len(parts) > 1 else parts[0].data
        data = data[order[r0:r1]]
        return np.ascontiguousarray(data[:, c0 // values * size : c1 // values * size]), kind, c1 - c0
