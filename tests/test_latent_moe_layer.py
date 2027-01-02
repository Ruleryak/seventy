"""The latent MoE layer of Mistral 5 Nano (seventy/model/latent_moe.py) against its FP32 reference: small random
layers on the GPU (decode and prefill, one rank and expert-parallel ranks, FP8 and FP16 shared experts, experts in
host memory), and layer 12 of the checkpoint (SEVENTY_TEST_NANO_MODEL, else the Hugging Face cache)."""

import os
from pathlib import Path

import pytest
import torch

from seventy import mxfp4
from seventy.model import latent_moe as lm
from seventy.model import moe
from seventy.ops import kernels_available
from seventy.parallel import Parallel

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

NANO_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


class DictCheckpoint:
    """The reading methods of seventy.checkpoint.Checkpoint that the layer uses, over a dict of tensors: modules
    with a qscale_weight are "mxfp8" (BF16 master weight, power-of-two scale per 32 columns, served as RNE E4M3)."""

    def __init__(self, tensors):
        self.t = tensors

    def __contains__(self, name):
        return name in self.t

    def tensor(self, name):
        return self.t[name]

    def kind(self, module):
        return "mxfp8" if f"{module}.qscale_weight" in self.t else "dense"

    def has_masters(self, module):
        return self.kind(module) == "mxfp8"

    def _cut(self, x, rows, cols):
        r0, r1 = rows or (0, x.shape[0])
        c0, c1 = cols or (0, x.shape[1])
        return x[r0:r1, c0:c1]

    def mxfp8_blocks(self, module, rows=None, cols=None):
        w = self._cut(self.t[f"{module}.weight"].float(), rows, cols)
        c = cols or (0, w.shape[1])
        s = self._cut(self.t[f"{module}.qscale_weight"].float(), rows, (c[0] // 32, c[1] // 32))
        q = (w.view(w.shape[0], -1, 32) / s[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        return q.view(w.shape).view(torch.uint8), (torch.log2(s) + 127).to(torch.uint8)

    def linear_part(self, module, rows=None, cols=None):
        return self._cut(self.t[f"{module}.weight"], rows, cols)


def random_layer(spec: lm.LatentMoESpec, seed: int, prefix: str = "layers.0") -> dict:
    g = torch.Generator().manual_seed(seed)
    h, lat, ex, eh, sh = spec.hidden, spec.latent, spec.experts, spec.expert_hidden, spec.shared_hidden
    t = {
        f"{prefix}.gate.weight": (torch.randn(ex, h, generator=g) * 0.05).bfloat16(),
        f"{prefix}.router_biases": torch.randn(ex, generator=g) * 0.05,
        f"{prefix}.routed_expert_down_proj.weight": (torch.randn(lat, h, generator=g) * 0.05).bfloat16(),
        f"{prefix}.routed_expert_norm.weight": (torch.rand(lat, generator=g) + 1.5).bfloat16(),
        f"{prefix}.routed_expert_up_proj.weight": (torch.randn(h, lat, generator=g) * 0.05).bfloat16(),
    }
    for name, (n, k) in (("w1", (sh, h)), ("w2", (h, sh))):
        w = (torch.randn(n, k, generator=g) * 0.03).bfloat16()
        amax = w.float().view(n, -1, 32).abs().amax(-1)
        t[f"{prefix}.shared_experts.{name}.weight"] = w
        t[f"{prefix}.shared_experts.{name}.qscale_weight"] = torch.exp2(torch.ceil(torch.log2(amax / 448)))
    for e in range(ex):
        for name, (n, k) in (("w1", (eh, lat)), ("w2", (lat, eh))):
            q = mxfp4.quantize(torch.randn(n, k, generator=g) * 0.05)
            t[f"{prefix}.experts.{e}.{name}.weight"] = q.packed
            t[f"{prefix}.experts.{e}.{name}.weight_scale"] = q.scales
    return t


SPEC = lm.LatentMoESpec(hidden=256, latent=128, experts=16, top_k=4, expert_hidden=256, shared_hidden=256,
                        routed_scale=3.16, clamp=16.0, eps=1e-5)


def _inputs(tokens, seed):
    g = torch.Generator().manual_seed(seed)
    return ((torch.randn(tokens, SPEC.hidden, generator=g)).half(), (torch.randn(tokens, SPEC.hidden, generator=g)).half())


def _close(got, ref, rel=3e-3):
    err = (got.float().cpu() - ref).abs().max().item()
    assert err <= rel * ref.abs().max().item(), (err, ref.abs().max().item())


@pytest.mark.parametrize("tokens", [1, 7, 64, 200])
@pytest.mark.parametrize("fp8", [True, False])
def test_layer_matches_reference(tokens, fp8):
    t = random_layer(SPEC, 1)
    ckpt = DictCheckpoint(t)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", fp8_shared=fp8)
    r, f = _inputs(tokens, tokens)
    got = layer(r.cuda(), f.cuda())
    ref = lm.reference(SPEC, lambda n: t[f"layers.0.{n}"], r, f, shared_fp8=fp8)
    _close(got, ref)


@pytest.mark.parametrize("size", [3, 4])
@pytest.mark.parametrize("tokens", [5, 100])
def test_expert_parallel_parts_add_up(size, tokens):
    t = random_layer(SPEC, 2)
    ckpt = DictCheckpoint(t)
    r, f = _inputs(tokens, 3)
    ranks = [lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(rank=i, size=size), "cuda") for i in range(size)]
    sums = sum(m.routed_sums(r.cuda()) for m in ranks)
    out = sum(m.finish(m.normalize(sums), f.cuda()).float() for m in ranks)
    ref = lm.reference(SPEC, lambda n: t[f"layers.0.{n}"], r, f)
    _close(out, ref)
    spans = [(m.e0, m.e1) for m in ranks]
    assert spans[0][0] == 0 and spans[-1][1] == SPEC.experts and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_experts_in_host_memory():
    t = random_layer(SPEC, 4)
    ckpt = DictCheckpoint(t)
    r, f = _inputs(9, 5)
    ref = lm.reference(SPEC, lambda n: t[f"layers.0.{n}"], r, f)
    saved = moe.EXPERT_POOL
    try:
        moe.EXPERT_POOL = 4
        layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
        assert layer.cache is not None and layer.gate_up.host is not None
        for _ in range(2):
            _close(layer(r.cuda(), f.cuda()), ref)
        stage = moe.link_prefill_stage([layer])
        assert stage is not None
        r2, f2 = _inputs(150, 6)
        _close(layer(r2.cuda(), f2.cuda()), lm.reference(SPEC, lambda n: t[f"layers.0.{n}"], r2, f2))
    finally:
        moe.EXPERT_POOL = saved


def test_decode_runs_in_a_cuda_graph():
    t = random_layer(SPEC, 7)
    layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(), "cuda")
    r, f = _inputs(8, 8)
    r, f = r.cuda(), f.cuda()
    eager = layer(r, f)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        layer(r, f)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(r, f)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def _nano_shard() -> Path | None:
    """The first shard of the Nano checkpoint: in the folder SEVENTY_TEST_NANO_MODEL (as for the other tests of Mistral
    5 Nano), else in the Hugging Face cache, else None."""
    override = os.environ.get("SEVENTY_TEST_NANO_MODEL")
    if override:
        folders = [Path(override)]
    else:
        root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        folders = sorted((root / f"models--{NANO_REPO.replace('/', '--')}" / "snapshots").glob("*"))
    for folder in folders:
        for p in sorted(folder.glob("consolidated-00001-of-0000*.safetensors")):
            return p
    return None


def test_the_checkpoint_comes_from_the_variable_of_the_other_nano_tests(tmp_path, monkeypatch):
    """SEVENTY_TEST_NANO_MODEL names the checkpoint of the layer 12 tests, as of the other tests of Mistral 5 Nano."""
    shard = tmp_path / "consolidated-00001-of-00004.safetensors"
    shard.write_bytes(b"")
    monkeypatch.setenv("SEVENTY_TEST_NANO_MODEL", str(tmp_path))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty"))
    assert _nano_shard() == shard


def _checkpoint_layer_12(offload: float = 0.0):
    """(LatentMoE of layer 12 of the Nano checkpoint on one GPU with the share offload of its experts in host memory,
    its checkpoint reader, its spec), or a skip when the checkpoint is not found."""
    from safetensors import safe_open

    shard = _nano_shard()
    if shard is None:
        pytest.skip(f"needs the {NANO_REPO} checkpoint (SEVENTY_TEST_NANO_MODEL or the Hugging Face cache)")
    handle = safe_open(str(shard), framework="pt")

    class Shard(DictCheckpoint):
        def __init__(self):
            super().__init__({})

        def __contains__(self, name):
            return name in handle.keys()

        def tensor(self, name):
            if name not in self.t:
                self.t[name] = handle.get_tensor(name)
            return self.t[name]

        def kind(self, module):
            return "mxfp8" if f"{module}.qscale_weight" in handle.keys() else "dense"

        def has_masters(self, module):
            return self.kind(module) == "mxfp8"

        def mxfp8_blocks(self, module, rows=None, cols=None):
            self.tensor(f"{module}.weight"), self.tensor(f"{module}.qscale_weight")
            return super().mxfp8_blocks(module, rows, cols)

        def linear_part(self, module, rows=None, cols=None):
            self.tensor(f"{module}.weight")
            return super().linear_part(module, rows, cols)

    ckpt = Shard()
    spec = lm.LatentMoESpec(hidden=3072, latent=768, experts=512, top_k=10, expert_hidden=4096, shared_hidden=4096,
                            routed_scale=3.16, clamp=16.0, eps=1e-5)
    return lm.LatentMoE(spec, ckpt, "layers.12", Parallel(), "cuda", offload=offload), ckpt, spec


def _checkpoint_inputs(ckpt, tokens: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Normed FP16 inputs (r, f) of layer 12 for tokens rows, on the CPU."""
    norm_r = ckpt.tensor("layers.12.shortcut_moe_pre_norm.weight").float()
    norm_f = ckpt.tensor("layers.12.ffn_norm.weight").float()
    r = (torch.nn.functional.normalize(torch.randn(tokens, 3072, generator=g), dim=-1) * 3072**0.5 * norm_r).half()
    f = (torch.nn.functional.normalize(torch.randn(tokens, 3072, generator=g), dim=-1) * 3072**0.5 * norm_f).half()
    return r, f


@pytest.mark.model
def test_checkpoint_layer_12_matches_reference():
    layer, ckpt, spec = _checkpoint_layer_12()
    g = torch.Generator().manual_seed(0)
    for tokens in (1, 4, 70):
        r, f = _checkpoint_inputs(ckpt, tokens, g)
        got = layer(r.cuda(), f.cuda())
        ref = lm.reference(spec, lambda n: ckpt.tensor(f"layers.12.{n}"), r, f)
        rel = (got.float().cpu() - ref).norm() / ref.norm()
        assert rel.item() < 2e-3, rel.item()


@pytest.mark.model
def test_checkpoint_layer_12_with_experts_in_host_memory_gives_the_same_output():
    """The MXFP4 experts of the checkpoint (repacked to NVFP4) with half of them in host memory (--expert-offload
    0.5): decode rows through the expert slots and prompt rows through the prefill stage give the output of the layer
    with all experts on the GPU, bit for bit."""
    whole, ckpt, _ = _checkpoint_layer_12()
    saved = moe.EXPERT_POOL
    try:
        moe.EXPERT_POOL = 16
        hosted, _, _ = _checkpoint_layer_12(offload=0.5)
    finally:
        moe.EXPERT_POOL = saved
    assert hosted.cache is not None and hosted.gate_up.host is not None
    assert moe.link_prefill_stage([hosted]) is not None
    g = torch.Generator().manual_seed(1)
    for tokens in (1, 4, 1, 300):
        r, f = _checkpoint_inputs(ckpt, tokens, g)
        assert torch.equal(hosted(r.cuda(), f.cuda()), whole(r.cuda(), f.cuda())), tokens


def test_begin_end_overlaps_the_routed_part():
    t = random_layer(SPEC, 9)
    layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(), "cuda")
    r, f = _inputs(6, 10)
    r, f = r.cuda(), f.cuda()
    direct = layer(r, f)
    handle = layer.begin(r)
    busy = torch.randn(512, 512, device="cuda") @ torch.randn(512, 512, device="cuda")
    z = layer.end(handle)
    assert torch.equal(layer.finish(z, f), direct) and busy.shape == (512, 512)


def test_a_prompt_steps_pair_buffers_come_from_the_callers_stream():
    """A prompt step's routed part on the side stream (begin with more than SMALL_TOKENS tokens): its pair buffers
    come from the stream that called begin, so the side stream's pool maps no segment of their size (a side pool of
    1.2 GiB took Mistral 5 Nano on 4 GPUs past its activation reserve: allocator retries in every prompt step), and
    the output is the direct call's. 16,384 tokens: each pair buffer (32 MiB) is above the allocator's 20 MiB
    segments for allocations of 1 to 10 MiB, so only a pair buffer maps a segment of its size."""
    t = random_layer(SPEC, 9)
    layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(), "cuda")
    tokens = 16384
    r, f = _inputs(tokens, 10)
    r, f = r.cuda(), f.cuda()
    direct = layer(r, f)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    side = lm.side_stream(r.device, 4).cuda_stream
    got = layer.finish(layer.end(layer.begin(r)), f)
    torch.cuda.synchronize()
    pair = tokens * SPEC.top_k * SPEC.latent * 4
    mapped = [seg["total_size"] for seg in torch.cuda.memory_snapshot() if seg["stream"] == side]
    assert torch.equal(got, direct)
    assert max(mapped, default=0) < pair, f"side stream segments {sorted(mapped)[-4:]}, pair buffer {pair}"


def test_prompt_steps_reuse_the_devices_pair_buffers_made_at_load():
    """make_pair_buffers (at load, for the engine's prefill budget) makes the device's pair buffers; prompt steps of
    up to that many tokens take them, make no tensor of a pair buffer's size (the allocator's records of the step:
    the activated w1 rows and the weighted w2 rows of its pairs; the side stream's first product also makes cuBLAS's
    workspace, 8,519,680 bytes), and give the direct call's output. A new 640 MiB tensor in each prompt step left the
    allocator's pool in pieces that a later step could not use."""
    t = random_layer(SPEC, 9)
    layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(), "cuda")
    layer.make_pair_buffers(4096)
    dev = torch.cuda.current_device()
    act, sums = lm._PAIR_BUFFERS[(dev, "act")], lm._PAIR_BUFFERS[(dev, "sums")]
    assert act.numel() >= 4096 * SPEC.top_k * layer.gate_up.n and sums.numel() >= 4096 * SPEC.top_k * SPEC.latent
    for tokens, seed in ((4096, 11), (3000, 12)):
        r, f = _inputs(tokens, seed)
        r, f = r.cuda(), f.cuda()
        direct = layer(r, f)
        torch.cuda.synchronize()
        torch.cuda.memory._record_memory_history(enabled="all", context="alloc", stacks="python",
                                                 max_entries=20000)
        try:
            got = layer.finish(layer.end(layer.begin(r)), f)
            torch.cuda.synchronize()
            trace = torch.cuda.memory._snapshot()["device_traces"][dev]
        finally:
            torch.cuda.memory._record_memory_history(enabled=None)
        pairs = {tokens * SPEC.top_k * layer.gate_up.n * 2, tokens * SPEC.top_k * SPEC.latent * 4}
        made = [(e["size"], [f"{f['filename'].rsplit('/', 1)[-1]}:{f['line']} {f['name']}"
                             for f in e.get("frames", [])[:4]])
                for e in trace if e["action"] == "alloc" and e["size"] in pairs]
        assert torch.equal(got, direct), tokens
        assert not made, f"{tokens} tokens: pair buffers made in the step ({sorted(pairs)} bytes): {made}"
        assert lm._PAIR_BUFFERS[(dev, "act")] is act and lm._PAIR_BUFFERS[(dev, "sums")] is sums
