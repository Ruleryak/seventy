"""The DSpark drafter of Inkling 2 (seventy/model/inkling2_dspark.py, Inkling2Drafter) against an independent PyTorch
reference of the drafter of Mistral's vLLM fork (vllm/models/inkling2/nvidia/dspark.py and speculator.py,
Apache-2.0) on the real weights of mtp.safetensors and the target's embed, embed_norm and unembed (inkling_path), with
random target features for CONTEXT positions. It uses no seventy code.

The reference: the context keys and values of drafter layer l come from RMSNorm(sum_j softmax(fuse_weight)[l, j] F_j);
the block is [normed embedding of the anchor, mask_embed x 7] at positions P .. P + 7; the local layers see the
sliding_window_size positions before the block and the block, the global layer the whole context and the block (no
causal mask in the block); the final norm and the unembedding give the base logits U_i; the recurrent Markov head
gives the bias B_i; draft i is the argmax of softcap(U_i + B_i) over the whole vocabulary (greedy). The vocabulary is
the tokenizer's (unpadded_vocab_size, 200,058 tokens for Inkling 2 Mini): the padding rows of the unembedding (up to
vocab_size, 201,024) belong to no token, and the fork's logits leave them out.

seventy's drafter differs from the reference in documented rules, which the reference here takes as options: its
global layer sees the last GLOBAL_WINDOW positions (SEVENTY_INKLING_DRAFT_WINDOW); with SEVENTY_DSPARK_CANDIDATES=base,
only the top TOP_K tokens of U_i get the bias B_i (SEVENTY_DSPARK_TOP_K). The default candidates (markov) are the
top_k tokens of softcap(U_i + B_i) over the whole vocabulary: their argmax is the reference's greedy draft."""

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from conftest import available_memory

NEED_MEMORY = 12 << 30
CONTEXT = 5000
TRIALS = 4

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(available_memory() < NEED_MEMORY,
                       reason=f"needs about {NEED_MEMORY >> 30} GiB of free host memory "
                              f"({available_memory() >> 30} GiB available)"),
]


def _inkling_path() -> Path | None:
    """The Inkling 2 Mini folder (SEVENTY_TEST_INKLING_MODEL, else the Hugging Face cache), or None."""
    if os.environ.get("SEVENTY_TEST_INKLING_MODEL"):
        return Path(os.environ["SEVENTY_TEST_INKLING_MODEL"])
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True))
    except Exception:
        return None


class DSparkReference:
    """The DSpark drafter of an Inkling 2 checkpoint in FP32 (module docstring)."""

    def __init__(self, path: Path):
        from safetensors import safe_open

        raw = json.loads((path / "config.json").read_text())
        m, text = raw["mtp_config"], raw.get("text_config", raw)
        self.H, self.nh, self.nkv, self.d = m["hidden_size"], m["num_attention_heads"], m["num_key_value_heads"], \
            m["head_dim"]
        self.r, self.block, self.local_window = m["markov_rank"], m["block_size"], m["sliding_window_size"]
        self.eps, self.theta, self.layers = m["rms_norm_eps"], float(m["rope_theta"]), m["num_hidden_layers"]
        self.local = set(m["local_layer_ids"])
        self.taps = len(m["target_layer_ids"])
        self.softcap = float(text["final_logit_softcapping"])
        self.vocab = int(text.get("unpadded_vocab_size", text["vocab_size"]))
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(str(path / index["model.llm.embed.weight"]), "pt") as f:
            self.embed = f.get_tensor("model.llm.embed.weight").float()
            self.embed_norm = f.get_tensor("model.llm.embed_norm.weight").float()
            self.unembed = f.get_tensor("model.llm.unembed.weight").float()
        with safe_open(str(path / "mtp.safetensors"), "pt") as f:
            self.w = {k: f.get_tensor(k).float() for k in f.keys()}
        self.alpha = torch.softmax(self.w["fuse_weight"], -1)
        head = self.unembed[: self.vocab].double()
        self.fold_w = (head @ self.w["markov_head.hidden_out.weight"].double()).float()
        self.fold_b = (head @ self.w["markov_head.hidden_out.bias"].double()).float()

    def rms(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * weight

    def rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        half = self.d // 2
        inv = 1.0 / (self.theta ** (torch.arange(0, half, dtype=torch.float64) * 2 / self.d))
        ang = pos.double()[:, None] * inv[None, :]
        cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
        a, b = x[..., :half], x[..., half:]
        return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

    def mix(self, features: torch.Tensor, row: int, norm: torch.Tensor) -> torch.Tensor:
        f = features.view(features.shape[0], self.taps, self.H)
        return self.rms(torch.einsum("nth,t->nh", f, self.alpha[row]), norm)

    def draft(self, features: torch.Tensor, anchor: int, global_window: int | None = None,
              top_k: int | None = None) -> tuple[list[int], torch.Tensor, list[float]]:
        """Greedy drafts (block - 1) from the anchor at position N = len(features), the final normed hidden states of
        the block [block, hidden] and the gap between the two largest logits of each draft. global_window: the
        global layer sees the last global_window positions only; top_k: only the top_k tokens of U_i get the
        bias."""
        n, w, blk = features.shape[0], self.w, self.block
        pos = torch.arange(n, n + blk)
        x = w["mask_embed"].expand(blk, self.H).clone()
        x[0] = self.rms(self.embed[anchor], self.embed_norm)
        res = x
        for i in range(self.layers):
            p = f"layers.{i}"
            c = self.mix(features, i, w[f"{p}.dflare_norm.weight"])
            kc = self.rope(self.rms((c @ w[f"{p}.self_attn.k_proj_ctx.weight"].T).view(n, self.nkv, self.d),
                                    w[f"{p}.self_attn.k_norm_ctx.weight"]), torch.arange(n))
            vc = (c @ w[f"{p}.self_attn.v_proj_ctx.weight"].T).view(n, self.nkv, self.d)
            h = self.rms(res, w[f"{p}.input_layernorm.weight"])
            q = self.rope(self.rms((h @ w[f"{p}.self_attn.q_proj.weight"].T).view(blk, self.nh, self.d),
                                   w[f"{p}.self_attn.q_norm.weight"]), pos)
            k = self.rope(self.rms((h @ w[f"{p}.self_attn.k_proj.weight"].T).view(blk, self.nkv, self.d),
                                   w[f"{p}.self_attn.k_norm.weight"]), pos)
            v = (h @ w[f"{p}.self_attn.v_proj.weight"].T).view(blk, self.nkv, self.d)
            seen = self.local_window if i in self.local else global_window
            lo = 0 if seen is None else max(0, n - seen)
            keys = torch.cat((kc[lo:], k)).repeat_interleave(self.nh // self.nkv, 1)
            vals = torch.cat((vc[lo:], v)).repeat_interleave(self.nh // self.nkv, 1)
            s = torch.einsum("qhd,khd->hqk", q, keys) / math.sqrt(self.d)
            o = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), vals).reshape(blk, -1)
            res = res + o @ w[f"{p}.self_attn.o_proj.weight"].T
            h = self.rms(res, w[f"{p}.post_attention_layernorm.weight"])
            gate, up = h @ w[f"{p}.mlp.gate_proj.weight"].T, h @ w[f"{p}.mlp.up_proj.weight"].T
            res = res + (F.silu(gate) * up) @ w[f"{p}.mlp.down_proj.weight"].T
        hidden = self.rms(res, w["norm.weight"])
        base = hidden[1:] @ self.unembed[: self.vocab].T
        f_rnn = self.mix(features[n - 1 :], self.layers, w["markov_head.dflare_norm.weight"])[0]
        proj, bias, r = w["markov_head.rnn_proj.weight"], w["markov_head.rnn_proj.bias"], self.r
        state, prev, drafts, gaps = torch.zeros(r), anchor, [], []
        for i in range(blk - 1):
            raw = bias + proj[:, 2 * r :] @ torch.cat((hidden[1 + i], f_rnn)) \
                + proj[:, : 2 * r] @ torch.cat((state, w["markov_head.markov_w1.weight"][prev]))
            gate, cand, out = raw.split(r)
            gate = torch.sigmoid(gate)
            state = gate * state + (1 - gate) * torch.tanh(cand)
            logits = torch.tanh((base[i] + self.fold_w @ torch.tanh(out) + self.fold_b) / self.softcap) * self.softcap
            keep = torch.arange(self.vocab) if top_k is None else torch.topk(base[i], top_k).indices
            top = logits[keep].topk(2)
            prev = int(keep[top.indices[0]])
            drafts.append(prev)
            gaps.append(float(top.values[0] - top.values[1]))
        return drafts, hidden, gaps


@pytest.fixture(scope="module")
def dspark_case():
    path = _inkling_path()
    if path is None or not (path / "mtp.safetensors").is_file():
        pytest.skip("needs thinkingmachines/Inkling-2-Mini with mtp.safetensors (SEVENTY_TEST_INKLING_MODEL)")
    ref = DSparkReference(path)
    target = SimpleNamespace(
        embed_tokens=lambda ids: ref.rms(ref.embed[ids.cpu()], ref.embed_norm), lm_head=ref.unembed,
        lm_head_packed=None, vocab_span=(0, ref.unembed.shape[0]), vocab_parts=[(0, ref.unembed.shape[0])],
        ic=SimpleNamespace(unpadded_vocab_size=ref.vocab))
    return path, ref, target


def _cases(ref: DSparkReference):
    g = torch.Generator().manual_seed(0)
    for _ in range(TRIALS):
        yield torch.randn(CONTEXT, ref.taps * ref.H, generator=g), int(torch.randint(1000, 100000, (1,), generator=g))


def _seventy(drafter, features: torch.Tensor, anchor: int, device) -> tuple[list[int], torch.Tensor]:
    """seventy's greedy drafts and block hidden states after the engine's context write (the last cfg.window
    positions, engine.Engine._context)."""
    n = features.shape[0]
    first = max(0, n - drafter.cfg.window)
    drafter.write_context(features[first:].to(device, drafter.dtype), torch.arange(first, n, device=device),
                          torch.zeros(n - first, dtype=torch.long, device=device))
    a, s, slot = (torch.tensor([v], device=device) for v in (anchor, n, 0))
    drafts = drafter.draft(a, s, slot, [0.0], None).tokens[0].tolist()
    return drafts, drafter.hidden(a, s, slot)[0].float().cpu()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


def _until_tie(drafts: list[int], gaps: list[float], margin: float) -> list[int]:
    """The drafts before the first one whose two largest logits are less than margin apart (a near tie: another
    rounding may pick the other token, and the later drafts follow from it)."""
    n = next((i for i, g in enumerate(gaps) if g < margin), len(gaps))
    return drafts[:n]


def _rule_top_k(monkeypatch, candidates: str, cfg) -> int | None:
    """Sets the drafter's candidate rule; the reference's top_k for it (None: the whole vocabulary)."""
    from seventy.model import inkling2_dspark

    monkeypatch.setattr(inkling2_dspark, "CANDIDATES", candidates)
    return None if candidates == "markov" else cfg.top_k


@pytest.mark.parametrize("candidates", ["markov", "base"])
def test_drafter_matches_the_reference_with_its_rules_on_the_cpu(dspark_case, monkeypatch, candidates):
    """FP32 on the CPU, the reference under seventy's rules (global window; candidates: markov, the default, or
    base): the block hidden states within 1e-3 of the reference's largest value (RoPE angles in FP32 at positions near
    CONTEXT) and the reference's greedy drafts up to the first near tie (two logits less than 0.01 apart)."""
    from seventy.model.inkling2_dspark import Inkling2Drafter

    path, ref, target = dspark_case
    drafter = Inkling2Drafter(path, target, "cpu", torch.float32, num_slots=1)
    cfg = drafter.cfg
    top_k = _rule_top_k(monkeypatch, candidates, cfg)
    for features, anchor in _cases(ref):
        drafts, hidden = _seventy(drafter, features, anchor, "cpu")
        want, want_hidden, gaps = ref.draft(features, anchor, global_window=cfg.window, top_k=top_k)
        assert _rel(hidden, want_hidden) < 1e-3
        keep = _until_tie(want, gaps, 0.01)
        assert drafts[: len(keep)] == keep


@pytest.mark.gpu
@pytest.mark.parametrize("candidates", ["markov", "base"])
def test_drafter_matches_the_reference_with_its_rules_on_the_gpu(dspark_case, monkeypatch, candidates):
    """FP16 on the GPU (the drafter kernels: drafter_qk, drafter_attention), the reference under seventy's rules
    (global window; candidates: markov, the default, or base): the block hidden states within 2e-2 of the reference's
    largest value and the reference's greedy drafts up to the first near tie (two logits less than 0.5 apart)."""
    from seventy.model.inkling2_dspark import Inkling2Drafter

    path, ref, target = dspark_case
    gpu_target = SimpleNamespace(**vars(target))
    gpu_target.lm_head = ref.unembed.half().cuda()
    gpu_target.embed_tokens = lambda ids: ref.rms(ref.embed[ids.cpu()], ref.embed_norm).cuda()
    drafter = Inkling2Drafter(path, gpu_target, "cuda", torch.float16, num_slots=1)
    cfg = drafter.cfg
    top_k = _rule_top_k(monkeypatch, candidates, cfg)
    for features, anchor in _cases(ref):
        drafts, hidden = _seventy(drafter, features, anchor, "cuda")
        want, want_hidden, gaps = ref.draft(features, anchor, global_window=cfg.window, top_k=top_k)
        assert _rel(hidden, want_hidden) < 2e-2
        keep = _until_tie(want, gaps, 0.5)
        assert drafts[: len(keep)] == keep


def test_markov_context_after_a_long_write(dspark_case):
    """One write_context of the last cfg.window positions (the engine after a prompt; here in shuffled order) leaves
    in each of the F_RING Markov context rows the context of the newest position of that row, as the reference's
    compute_f_rnn of that position. Before, a write of more than F_RING positions repeated rows and kept any one of
    the values: the first drafts after a prompt read the context of another position."""
    from seventy.model.inkling2_dspark import F_RING, Inkling2Drafter

    path, ref, target = dspark_case
    drafter = Inkling2Drafter(path, target, "cpu", torch.float32, num_slots=1)
    features, _ = next(_cases(ref))
    n = features.shape[0]
    first = n - drafter.cfg.window
    order = first + torch.randperm(n - first, generator=torch.Generator().manual_seed(1))
    drafter.write_context(features[order], order, torch.zeros(n - first, dtype=torch.long))
    for p in range(n - F_RING, n):
        want = ref.mix(features[p : p + 1], ref.layers, ref.w["markov_head.dflare_norm.weight"])[0]
        assert _rel(drafter.f_rnn[0, p % F_RING], want) < 1e-5, p
