"""The MTP drafter of Qwen4-Exp models (seventy/model/mtp_exp.py, ExpMtpDrafter) against an independent PyTorch
reference of the MTP layer on the real weights of a Qwen4 checkpoint (qwen4_path: BF16 or FP8 MTP layer).

The reference follows the MTP of vLLM (vllm/models/qwen4_exp: cpu/mtp.py, common/hyperconnection.py, the dense path of
cpu/qsa.py; Apache-2.0) and the layers of transformers' Qwen4 MoE (RMS norm, gated attention, router and experts;
Apache-2.0). It uses no seventy code. One pass over rows at positions p (token at p + 1, streams at p):
  e = fc_embedding(rms(embed(token))), h = fc_hidden on each stream of rms(streams over all hc x hidden values),
  h += e on every stream; one decoder layer (gated hyper-connections around the attention and the mixture of experts);
  the streams after the layer go to the next pass, their final mix to the LM head.
The engine's order: one pass over all rows of a step, then one-row passes at the next positions, each taking the
previous pass's streams and draft (MtpDrafter.chain)."""

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from conftest import available_memory
from seventy.checkpoint import Checkpoint
from seventy.config import load_config
from seventy.engine.cache import ModelCache
from seventy.engine.step import SequenceChunk, StepInput

NEED_MEMORY = 24 << 30

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(available_memory() < NEED_MEMORY,
                       reason=f"needs about {NEED_MEMORY >> 30} GiB of free host memory "
                              f"({available_memory() >> 30} GiB available)"),
]

ROWS = 12
CHAINED = 3
BLOCK = 16
FP8_BLOCK = 128


class MtpReference:
    """The MTP layer of a Qwen4-Exp checkpoint in FP32 from its BF16 (or block-FP8) weights. With int8_kv set, the
    cached keys and values get the rounding of an int8 key/value cache (cached)."""

    def __init__(self, path: Path, max_pos: int = 256):
        raw = json.loads((path / "config.json").read_text())
        c = raw.get("text_config", raw)
        self.H, self.hc, self.eps = c["hidden_size"], c["hc_count"], c["rms_norm_eps"]
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.topk, self.norm_topk = c["num_experts_per_tok"], c.get("norm_topk_prob", True)
        rp = c.get("rope_parameters") or {}
        theta = rp.get("rope_theta", c.get("rope_theta"))
        self.rot = int(self.hd * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, self.rot, 2, dtype=torch.float64) / self.rot))
        from safetensors import safe_open

        index = path / "model.safetensors.index.json"
        files = (json.loads(index.read_text())["weight_map"] if index.is_file()
                 else {k: "model.safetensors" for k in safe_open(str(path / "model.safetensors"), "pt").keys()})
        embed = next(k for k in files if k.endswith("embed_tokens.weight") and "mtp" not in k)
        names = [k for k in files if k.startswith("mtp.")] + [embed, "lm_head.weight"]
        handles, self.w = {}, {}
        for name in names:
            f = files[name]
            if f not in handles:
                handles[f] = safe_open(str(path / f), "pt")
            self.w[name] = handles[f].get_tensor(name)
        self.embed = self.w.pop(embed)
        self.K = torch.zeros(max_pos, self.nkv, self.hd)
        self.V = torch.zeros(max_pos, self.nkv, self.hd)
        self.int8_kv = False

    def cached(self, x: torch.Tensor) -> torch.Tensor:
        """Key or value rows [tokens, heads, head_dim] as the MTP key/value cache keeps them: unchanged, or with
        int8_kv rounded to FP16 and then to int8 per token and head (scale = the largest magnitude / 127, round to the
        nearest value, the rule of the engine's int8 cache)."""
        if not self.int8_kv:
            return x
        x = x.half().float()
        scale = x.abs().amax(-1, keepdim=True) / 127.0
        return torch.where(scale > 0, torch.clamp(torch.round(x / scale), -127, 127) * scale, torch.zeros_like(x))

    def W(self, name: str) -> torch.Tensor:
        w = self.w[name]
        if w.dtype == torch.float8_e4m3fn:
            s = self.w[name + "_scale_inv"].float()
            s = s.repeat_interleave(FP8_BLOCK, 0)[: w.shape[0]].repeat_interleave(FP8_BLOCK, 1)[:, : w.shape[1]]
            return w.float() * s
        return w.float()

    def expert(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        p = "mtp.layers.0.mlp.experts"
        if f"{p}.gate_up_proj" in self.w:
            return self.w[f"{p}.gate_up_proj"][e].float(), self.w[f"{p}.down_proj"][e].float()
        gate_up = torch.cat((self.W(f"{p}.{e}.gate_proj.weight"), self.W(f"{p}.{e}.up_proj.weight")))
        return gate_up, self.W(f"{p}.{e}.down_proj.weight")

    def rms(self, x: torch.Tensor, name: str, group: int | None = None) -> torch.Tensor:
        shape = x.shape
        f = x.float() if group is None else x.float().reshape(*shape[:-1], -1, group)
        f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.eps)
        return f.reshape(shape) * (1.0 + self.w[name].float())

    def read(self, h: torch.Tensor, p: str, inject: bool = True):
        """Gated hyper-connection read of streams h: the block input and the injection weights per stream."""
        n = self.rms(h, f"{p}.hc_norm.weight", self.H)
        g = F.silu(F.linear(n, self.W(f"{p}.input_mix_weight_down.weight")) / self.hc)
        g = torch.sigmoid(F.linear(g, self.W(f"{p}.input_mix_weight_up.weight")))
        x = (g * n).view(-1, self.hc, self.H).mean(1)
        if not inject:
            return x, None
        return x, 2.0 * torch.sigmoid(F.linear(n, self.W(f"{p}.block_inject_weight.weight")) / self.hc)

    def write(self, h: torch.Tensor, y: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        return (h.view(-1, self.hc, self.H) + y[:, None, :] * inj[:, :, None]).reshape(h.shape)

    def rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        f = pos.double()[:, None] * self.inv_freq[None, :]
        emb = torch.cat((f, f), -1)
        cos, sin = emb.cos().float()[:, None, :], emb.sin().float()[:, None, :]
        r, half = x[..., : self.rot], self.rot // 2
        turned = torch.cat((-r[..., half:], r[..., :half]), -1)
        return torch.cat((r * cos + turned * sin, x[..., self.rot:]), -1)

    def attention(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        p = "mtp.layers.0.self_attn"
        t = x.shape[0]
        qg = F.linear(x, self.W(f"{p}.q_proj.weight")).view(t, self.nh, 2 * self.hd)
        q, gate = qg[..., : self.hd], qg[..., self.hd:].reshape(t, -1)
        k = F.linear(x, self.W(f"{p}.k_proj.weight")).view(t, self.nkv, self.hd)
        v = F.linear(x, self.W(f"{p}.v_proj.weight")).view(t, self.nkv, self.hd)
        q = self.rope(self.rms(q, f"{p}.q_norm.weight"), pos)
        self.K[pos] = self.cached(self.rope(self.rms(k, f"{p}.k_norm.weight"), pos))
        self.V[pos] = self.cached(v)
        rep = self.nh // self.nkv
        out = torch.empty(t, self.nh, self.hd)
        for i in range(t):
            n = int(pos[i]) + 1
            kk, vv = self.K[:n].repeat_interleave(rep, 1), self.V[:n].repeat_interleave(rep, 1)
            s = torch.einsum("hd,nhd->hn", q[i], kk) / math.sqrt(self.hd)
            out[i] = torch.einsum("hn,nhd->hd", torch.softmax(s, -1), vv)
        return F.linear(out.reshape(t, -1) * torch.sigmoid(gate), self.W(f"{p}.o_proj.weight"))

    def moe(self, x: torch.Tensor) -> torch.Tensor:
        p = "mtp.layers.0.mlp"
        probs = torch.softmax(F.linear(x, self.W(f"{p}.gate.weight")), -1)
        top, idx = torch.topk(probs, self.topk, -1)
        if self.norm_topk:
            top = top / top.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for i in range(x.shape[0]):
            for j in range(self.topk):
                gate_up, down = self.expert(int(idx[i, j]))
                g, u = F.linear(x[i : i + 1], gate_up).chunk(2, -1)
                out[i] += F.linear(F.silu(g) * u, down)[0] * top[i, j]
        s = F.silu(F.linear(x, self.W(f"{p}.shared_expert.gate_proj.weight")))
        s = F.linear(s * F.linear(x, self.W(f"{p}.shared_expert.up_proj.weight")),
                     self.W(f"{p}.shared_expert.down_proj.weight"))
        return out + torch.sigmoid(F.linear(x, self.W(f"{p}.shared_expert_gate.weight"))) * s

    def run(self, tokens: torch.Tensor, streams: torch.Tensor, pos: torch.Tensor):
        """One pass: (the final mix [rows, hidden], the streams after the layer [rows, hc x hidden])."""
        t = tokens.shape[0]
        e = F.linear(self.rms(self.embed[tokens], "mtp.pre_fc_norm_embedding.weight"), self.W("mtp.fc_embedding.weight"))
        n = self.rms(streams, "mtp.pre_fc_norm_hidden.weight")
        h = F.linear(n.view(t * self.hc, self.H), self.W("mtp.fc_hidden.weight")).view(t, self.hc, self.H)
        h = (h + e[:, None, :]).reshape(t, -1)
        x, inj = self.read(h, "mtp.layers.0.attn_hyper_connection")
        h = self.write(h, self.attention(x, pos), inj)
        x, inj = self.read(h, "mtp.layers.0.mlp_hyper_connection")
        h = self.write(h, self.moe(x), inj)
        x, _ = self.read(h, "mtp.hyper_connection_mixer", inject=False)
        return x, h

    def draft(self, x: torch.Tensor) -> int:
        return int(F.linear(x[-1:], self.w["lm_head.weight"].float()).argmax())


def _mtp_weights_read(path: Path) -> bool:
    """Whether the checkpoint's MTP experts are BF16 or block FP8 (the formats the reference reads)."""
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        return False
    names = json.loads(index.read_text())["weight_map"]
    return "mtp.fc_hidden.weight" in names and ("mtp.layers.0.mlp.experts.gate_up_proj" in names
                                               or "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv" in names)


def _step(start: int, rows: int, device) -> StepInput:
    return StepInput.build([SequenceChunk([0] * rows, start, list(range(1, 4)), 1)], BLOCK, device)


@pytest.fixture(scope="module")
def mtp_case(qwen4_path):
    """The reference, the input token ids and the target streams (random, at the scale of the last layer's streams)."""
    if not _mtp_weights_read(qwen4_path):
        pytest.skip("the reference reads BF16 or block-FP8 MTP layers only")
    g = torch.Generator().manual_seed(0)
    cfg = load_config(qwen4_path)
    t = cfg.text
    tokens = torch.randint(1000, 100000, (ROWS + CHAINED + 1,), generator=g)
    streams = torch.randn(ROWS, t.exp.hc_count * t.hidden_size, generator=g) * 4.0
    return cfg, MtpReference(qwen4_path), tokens, streams


def _passes(cfg, path, device, dtype, tokens, streams, kv_dtype=None):
    """The outputs of seventy's drafter for one pass over ROWS rows and CHAINED one-row passes (teacher-forced tokens):
    a list of (final mix, streams) per pass, on the CPU in FP32."""
    from seventy.model.mtp_exp import ExpMtpDrafter
    from seventy.model.qwen4_exp import Qwen4ExpTextModel

    t = cfg.text
    with Checkpoint(path) as ckpt:
        target = Qwen4ExpTextModel(cfg, ckpt, device, dtype, layers=0)
    drafter = ExpMtpDrafter(path, target, device, dtype, tokens=CHAINED + 1)
    cache = ModelCache(t, num_blocks=4, block_size=BLOCK, num_slots=2, dtype=dtype, device=device, kv_dtype=kv_dtype,
                       extra_attention_layers=(t.num_layers,))
    tk = tokens.to(device)
    out = []
    with torch.inference_mode():
        h = drafter.run(tk[1 : ROWS + 1], streams.to(device), _step(0, ROWS, device), cache)
        out.append((drafter.mixer(h)[0].float().cpu(), h.float().cpu()))
        h = h[-1:]
        for j in range(1, CHAINED + 1):
            h = drafter.run(tk[ROWS + j : ROWS + j + 1], h, _step(ROWS - 1 + j, 1, device), cache)
            out.append((drafter.mixer(h)[0].float().cpu(), h.float().cpu()))
    return out


def _reference_passes(ref: MtpReference, tokens, streams, int8_kv: bool = False):
    """The reference's (final mix, streams) of each pass, the passes of _passes; int8_kv: with the int8 cache's
    rounding of the cached keys and values."""
    out = []
    ref.int8_kv = int8_kv
    try:
        with torch.inference_mode():
            x, h = ref.run(tokens[1 : ROWS + 1], streams, torch.arange(ROWS))
            out.append((x, h))
            h = h[-1:]
            for j in range(1, CHAINED + 1):
                x, h = ref.run(tokens[ROWS + j : ROWS + j + 1], h, torch.tensor([ROWS - 1 + j]))
                out.append((x, h))
    finally:
        ref.int8_kv = False
    return out


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


def test_mtp_passes_match_the_reference_on_the_cpu(mtp_case, qwen4_path):
    """FP32 on the CPU: the first pass and each chained pass give the reference's streams and final mix to 1e-5."""
    cfg, ref, tokens, streams = mtp_case
    ours = _passes(cfg, qwen4_path, "cpu", torch.float32, tokens, streams)
    want = _reference_passes(ref, tokens, streams)
    for i, ((x, h), (rx, rh)) in enumerate(zip(ours, want)):
        assert _rel(h, rh) < 1e-5, f"pass {i}: streams differ by {_rel(h, rh):.2e}"
        assert _rel(x, rx) < 1e-5, f"pass {i}: final mix differs by {_rel(x, rx):.2e}"
        assert ref.draft(x) == ref.draft(rx), f"pass {i}: other draft"


@pytest.mark.gpu
@pytest.mark.parametrize("kv", ["fp16", "int8"])
def test_mtp_passes_match_the_reference_on_the_gpu(mtp_case, qwen4_path, kv):
    """FP16 on the GPU (the engine's kernels, FP32 streams) with an FP16 or int8 MTP key/value cache: each pass's
    streams within the bound and its final mix within two times the bound of the reference's largest value; the draft
    of each pass is the reference's (FP32 cache) wherever the reference's top two logits are more than 0.5 apart.

    FP16 cache: bound 1e-2 against the reference. int8 cache: bound 3e-2 against the reference with the int8 cache's
    rounding of its keys and values (MtpReference.cached). The int8 bound comes from measured int8 rounding, one V100,
    BF16 MTP layers of 2026-12-03 and 2026-12-07: on the inputs of this test, the GPU int8 path was 0.5 % to 2.7 %
    (streams) and 0.7 % to 3.2 % (final mix) from the rounded reference, and the rounding alone moved the reference's
    final mix by 1.2 % to 9.1 %. On real streams of Qwen4-35B-A3B (a code prompt), the rounding alone moved streams and
    final mix by 0.8 % to 2.6 %. In the engine (Qwen4-35B-A3B NVFP4, copy, code and math prompts, 4 drafts,
    teacher-forced), the share of accepted drafts per draft position with the int8 cache was within 0.008 of the FP16
    cache for both MTP layers."""
    cfg, ref, tokens, streams = mtp_case
    int8 = kv == "int8"
    bound = 3e-2 if int8 else 1e-2
    kv_dtype = torch.int8 if int8 else torch.float16
    ours = _passes(cfg, qwen4_path, "cuda", torch.float16, tokens, streams, kv_dtype=kv_dtype)
    want = _reference_passes(ref, tokens, streams)
    near = _reference_passes(ref, tokens, streams, int8_kv=True) if int8 else want
    head = ref.w["lm_head.weight"].float()
    for i, ((x, h), (rx, rh), (nx, nh)) in enumerate(zip(ours, want, near)):
        assert _rel(h, nh) < bound, f"pass {i}: streams differ by {_rel(h, nh):.2e}"
        assert _rel(x, nx) < 2 * bound, f"pass {i}: final mix differs by {_rel(x, nx):.2e}"
        top = F.linear(rx[-1:], head)[0].topk(2).values
        if float(top[0] - top[1]) > 0.5:
            assert ref.draft(x) == ref.draft(rx), f"pass {i}: other draft"
