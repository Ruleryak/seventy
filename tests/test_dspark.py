"""The DSpark drafter (seventy/model/dspark.py) against a PyTorch reference of the method, with the real drafter
weights of openbmb/MiniCPM5-15B-A2.5B-DSpark and synthetic target features, embeddings and LM head.

The reference follows DeepSpec (github.com/deepseek-ai/DeepSpec, MIT): deepspec/modeling/dspark/qwen3/modeling.py
(Qwen3DSparkModel._forward_backbone with the context keys and values of the target features, no causal mask) and
markov_head.py (VanillaMarkov.sample_block_tokens, greedy), in FP32 over the full vocabulary.
"""

import math
import os
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import LocalEntryNotFoundError

DRAFTER_REPO = "openbmb/MiniCPM5-15B-A2.5B-DSpark"
DEV = "cuda"


def drafter_path() -> Path:
    """The MiniCPM5 DSpark drafter: SEVENTY_TEST_DSPARK, else DRAFTER_REPO in the Hugging Face cache."""
    override = os.environ.get("SEVENTY_TEST_DSPARK")
    if override:
        return Path(override)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(DRAFTER_REPO, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"drafter checkpoint not found (set SEVENTY_TEST_DSPARK or download {DRAFTER_REPO})")


def test_config_and_shape():
    """The config reader and the memory model read the DSpark config.json."""
    from seventy import memory
    from seventy.model.dspark import DSparkConfig, is_dspark

    path = drafter_path()
    assert is_dspark(path)
    cfg = DSparkConfig.load(path)
    assert (cfg.query, cfg.block, cfg.markov_rank, cfg.layers) == (7, 8, 256, 5)
    assert cfg.target_layers == (1, 7, 13, 19, 25)
    shape = memory.DrafterShape.from_checkpoint(path)
    assert shape.ring == cfg.ring and shape.layers == 5 and shape.kv_heads == 2


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rotate(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """Neox RoPE over the whole head of x [T, H, D] at positions pos [T] (transformers' rotate_half)."""
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device=x.device) / d))
    ang = pos.double()[:, None] * inv
    cos = torch.cat((ang.cos(), ang.cos()), -1).float()[:, None]
    sin = torch.cat((ang.sin(), ang.sin()), -1).float()[:, None]
    rot = torch.cat((-x[..., d // 2 :], x[..., : d // 2]), -1)
    return x * cos + rot * sin


def reference_block(w: dict, raw: dict, features: torch.Tensor, anchor: int, embed: torch.Tensor,
                    lm_head: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """One sequence: context features [P, 5 * hidden] at positions 0 .. P - 1, the block [anchor, mask x 6] at
    P .. P + 6. Returns (final hidden [7, hidden], base logits [7, vocab], greedy Markov drafts)."""
    eps, theta = raw["rms_norm_eps"], raw["rope_parameters"]["rope_theta"]
    heads, kv, d = raw["num_attention_heads"], raw["num_key_value_heads"], raw["head_dim"]
    n = raw["block_size"]
    p = features.shape[0]
    ctx = rms(features @ w["fc.weight"].T, w["hidden_norm.weight"], eps)
    ids = torch.full((n,), raw["mask_token_id"], dtype=torch.long, device=features.device)
    ids[0] = anchor
    x = embed[ids]
    pos_ctx = torch.arange(p, device=features.device)
    pos_blk = torch.arange(p, p + n, device=features.device)
    for i in range(raw["num_hidden_layers"]):
        g = lambda name: w[f"layers.{i}.{name}"]
        h = rms(x, g("input_layernorm.weight"), eps)
        q = rms((h @ g("self_attn.q_proj.weight").T).view(n, heads, d), g("self_attn.q_norm.weight"), eps)
        k = torch.cat((ctx, h)) @ g("self_attn.k_proj.weight").T
        v = (torch.cat((ctx, h)) @ g("self_attn.v_proj.weight").T).view(p + n, kv, d)
        k = rms(k.view(p + n, kv, d), g("self_attn.k_norm.weight"), eps)
        q = rotate(q, pos_blk, theta)
        k = rotate(k, torch.cat((pos_ctx, pos_blk)), theta)
        rep = heads // kv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        att = torch.softmax(torch.einsum("thd,shd->hts", q, k) / math.sqrt(d), -1)
        o = torch.einsum("hts,shd->thd", att, v).reshape(n, heads * d)
        x = x + o @ g("self_attn.o_proj.weight").T
        h = rms(x, g("post_attention_layernorm.weight"), eps)
        x = x + (F.silu(h @ g("mlp.gate_proj.weight").T) * (h @ g("mlp.up_proj.weight").T)) @ g(
            "mlp.down_proj.weight").T
    final = rms(x, w["norm.weight"], eps)
    base = final @ lm_head.T
    drafts, prev = [], anchor
    for i in range(n):
        step = base[i] + w["markov_head.markov_w2.weight"] @ w["markov_head.markov_w1.weight"][prev]
        prev = int(step.argmax())
        drafts.append(prev)
    return final, base, drafts


class StubTarget:
    """What the drafter reads from a target model: embeddings, the LM head (FP16, one rank) and the config."""

    def __init__(self, embed: torch.Tensor, lm_head: torch.Tensor):
        self.embed = embed.half()
        self.lm_head = lm_head.half()
        self.lm_head_packed = None
        self.vocab_span = (0, embed.shape[0])
        self.cfg = types.SimpleNamespace(vocab_size=embed.shape[0], exp=None)

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed[ids]


@pytest.mark.gpu
@pytest.mark.parametrize("fp8", [False, True])
def test_drafter_matches_reference(fp8, monkeypatch):
    """Two sequences with 300 and 77 context tokens: the drafter's final hidden states against the reference's, and
    its greedy drafts against the reference's Markov chain where the reference's choice is clear."""
    import json

    from safetensors.torch import load_file

    from seventy.model.dspark import DSparkDrafter

    monkeypatch.setenv("SEVENTY_DRAFTER_FP8", "1" if fp8 else "0")
    path = drafter_path()
    raw = json.loads((path / "config.json").read_text())
    torch.manual_seed(5)
    vocab, hidden = raw["vocab_size"], raw["hidden_size"]
    embed = torch.randn(vocab, hidden, device=DEV) * 0.03
    lm_head = torch.randn(vocab, hidden, device=DEV) * 0.03
    target = StubTarget(embed, lm_head)
    drafter = DSparkDrafter(path, target, DEV, num_slots=4)
    weights = {k: v.to(DEV).float() for k, v in load_file(str(path / "model.safetensors")).items()}

    lens, slots, anchors = [300, 77], [2, 0], [1234, 98765]
    feats = [torch.randn(n, 5 * hidden, device=DEV) * 2.0 for n in lens]
    for f, n, s in zip(feats, lens, slots):
        drafter.write_context(f, torch.arange(n, device=DEV), torch.full((n,), s, device=DEV))
    a = torch.tensor(anchors, device=DEV)
    st = torch.tensor(lens, device=DEV)
    sl = torch.tensor(slots, device=DEV)
    h = drafter.hidden(a, st, sl).float().view(2, 7, -1)
    d = drafter.propose(a, st, sl, torch.zeros(2, device=DEV), None)
    clear = agree = overlap = 0
    w1, w2 = weights["markov_head.markov_w1.weight"], weights["markov_head.markov_w2.weight"]
    for b in range(2):
        final, base, _ = reference_block(weights, raw, feats[b], anchors[b], embed.half().float(),
                                         lm_head.half().float())
        cos = F.cosine_similarity(h[b], final, dim=-1)
        assert cos.min() > (0.98 if fp8 else 0.999), cos
        prev = anchors[b]
        for i in range(7):
            cand = d.candidates[b, i]
            overlap += len(set(cand.tolist()) & set(base[i].topk(cand.numel()).indices.tolist()))
            sub = base[i][cand] + w2[cand] @ w1[prev]
            top2 = sub.topk(2).values
            if (top2[0] - top2[1]).item() > (0.3 if fp8 else 0.05) * sub.std().item():
                clear += 1
                agree += int(d.tokens[b, i].item() == cand[sub.argmax()].item())
            prev = d.tokens[b, i].item()
    assert overlap >= (0.75 if fp8 else 0.9) * 14 * d.candidates.shape[-1], overlap
    assert clear >= 7 and (agree >= clear // 2 if fp8 else agree == clear), (agree, clear)


@pytest.mark.gpu
def test_walk_kernel_matches_torch(monkeypatch):
    """The Markov walk through the DFlash2 walk kernel (hidden projection of ones) against the drafter's PyTorch
    walk, greedy and sampled rows."""
    from seventy.model.dspark import DSparkDrafter

    torch.manual_seed(3)
    vocab, rank, b, n, k = 5000, 256, 4, 7, 32
    d = DSparkDrafter.__new__(DSparkDrafter)
    d.w1 = (torch.randn(vocab, rank, device=DEV) * 0.2).half()
    d.w2 = (torch.randn(vocab, rank, device=DEV) * 0.2).half()
    anchors = torch.randint(0, vocab, (b,), device=DEV)
    values = torch.randn(b, n, k, device=DEV) * 3
    ids = torch.stack([torch.randperm(vocab, device=DEV)[:k] for _ in range(b * n)]).view(b, n, k)
    temps = torch.tensor([0.0, 0.7, 1.0, 1.3], device=DEV)
    gumbel = -torch.log(-torch.log(torch.rand(b, n, k, device=DEV).clamp(1e-6, 1 - 1e-6)))
    got = d.walk(anchors, values, ids, temps, gumbel)
    monkeypatch.setenv("SEVENTY_DRAFTER_WALK", "torch")
    ref = d.walk(anchors, values, ids, temps, gumbel)
    assert torch.equal(got.tokens, ref.tokens)
    torch.testing.assert_close(got.probs, ref.probs, atol=2e-5, rtol=1e-4)
    assert torch.allclose(got.probs.sum(-1), torch.ones(b, n, device=DEV), atol=1e-5)
