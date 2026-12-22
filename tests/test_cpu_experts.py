"""Routed experts computed on the CPU (seventy/ops/cpu_experts.py, csrc/cpu) against FP64 products of the
CPU-dequantized GGUF blocks: the row kernel of each GGUF type, a layer of experts in both rounding modes (the hidden
values rounded to FP16 where the GPU kernels round them), rows that give the same bits in a call of any number of
rows, the MXFP4 layout of Mistral's checkpoints, and the step in a CUDA graph. SEVENTY_TEST_NANO_GGUF_DIR (a folder of
a Mistral 5 Nano GGUF build, as for tests/test_nemochonk_gguf.py) adds a check on real expert blocks."""

import ctypes
import os

import numpy as np
import pytest
import torch

from seventy import gguf, mxfp4
from seventy.ops import cpu_experts

pytestmark = pytest.mark.skipif(not cpu_experts.cpu_supported(), reason="needs a CPU with AVX-512")

LATENT, HIDDEN = 768, 4096
KINDS = ["Q8_0", "MXFP4", "IQ4_NL", "IQ4_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M",
         "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"]


def random_rows(kind: str, rows: int, values: int, seed: int) -> np.ndarray:
    """Random rows uint8 [rows, bytes] of kind with small finite scales (tests/test_gguf.py)."""
    from test_gguf import random_blocks

    per_row = values // gguf.BLOCKS[kind][0]
    return random_blocks(kind, rows * per_row, seed).reshape(rows, -1)


def fp64(rows: np.ndarray, kind: str) -> torch.Tensor:
    """The FP64 dequantized values of GGUF rows."""
    return torch.from_numpy(gguf.dequantize(rows, kind).astype(np.float64))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tokens", [1, 3, 6])
def test_row_kernel_matches_fp64(kind, tokens):
    k = 768
    rows = random_rows(kind, 40, k, seed=len(kind) + tokens)
    x = (torch.randn(tokens, k, generator=torch.Generator().manual_seed(tokens)) * 0.5).half().float()
    got = cpu_experts.dot(kind, rows, x).double()
    w = fp64(rows, kind)
    want = w @ x.double().T
    scale = w.abs() @ x.double().abs().T
    assert float(((got - want).abs() / scale).max()) < 1e-6


def reference(up: dict, down: dict, lat: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, clamp: float,
              mode: int) -> torch.Tensor:
    """FP64 products with the GPU kernels' FP16 roundings of the hidden values (mode: cpu_experts.MODE_*), for the
    experts in up and down (FP64 [hidden, latent] and [latent, hidden] by expert)."""
    t, k = ids.shape
    y = torch.zeros(t, lat.shape[1], dtype=torch.float64)
    x = lat.double()
    for i in range(t):
        for j in range(k):
            e = int(ids[i, j])
            if e not in up:
                continue
            h = up[e] @ x[i]
            if mode == cpu_experts.MODE_GGUF:
                h = h.half().double()
            if clamp > 0:
                h = clamp * torch.tanh(h / clamp)
            h = (torch.relu(h) ** 2).half().double()
            y[i] += float(weights[i, j]) * (down[e] @ h)
    return y


def layer_case(up_kind, down_kind, clamp, mode, tokens, k, experts=6, seed=0):
    layer = cpu_experts.CpuExpertLayer(up_kind, down_kind, experts + 2, LATENT, HIDDEN, clamp, mode=mode)
    up, down = {}, {}
    for e in range(experts):
        u = random_rows(up_kind, HIDDEN, LATENT, seed + 2 * e)
        d = random_rows(down_kind, LATENT, HIDDEN, seed + 2 * e + 1)
        layer.load([e], u, d)
        up[e], down[e] = fp64(u, up_kind), fp64(d, down_kind)
    gen = torch.Generator().manual_seed(seed)
    lat = (torch.randn(tokens, LATENT, generator=gen) * 4.0).half()
    ids = torch.stack([torch.randperm(experts + 2, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    got = layer.run(lat, ids, weights).double()
    want = reference(up, down, lat, ids, weights, clamp, mode)
    return float((got - want).norm() / want.norm())


@pytest.mark.parametrize("up_kind,down_kind", [("IQ2_XXS", "IQ1_S"), ("IQ2_XS", "IQ2_S"), ("MXFP4", "IQ3_S"),
                                               ("MXFP4", "IQ3_XXS"), ("MXFP4", "MXFP4"), ("Q4_K", "Q6_K")])
@pytest.mark.parametrize("mode", [cpu_experts.MODE_GGUF, cpu_experts.MODE_NVFP4])
def test_layer_matches_fp64_with_the_gpu_roundings(up_kind, down_kind, mode):
    err = layer_case(up_kind, down_kind, 16.0, mode, tokens=3, k=4)
    assert err < 1e-4, f"relative error {err:.3e}"


def test_layer_groups_tokens_of_one_expert():
    err = layer_case("IQ2_XXS", "IQ2_XS", 16.0, cpu_experts.MODE_GGUF, tokens=9, k=6, experts=4)
    assert err < 1e-4, f"relative error {err:.3e}"


def test_layer_rows_do_not_depend_on_the_other_rows():
    """Each row gives the same bits alone and in a call of more rows whose earlier rows bring up its experts in
    another order (a plain decode step against a speculative verify step of the same tokens), also with picks of
    experts that the layer does not hold."""
    experts, k, tokens = 6, 4, 8
    layer = cpu_experts.CpuExpertLayer("IQ2_XXS", "IQ2_XS", experts + 2, LATENT, HIDDEN, 16.0)
    for e in range(experts):
        layer.load([e], random_rows("IQ2_XXS", HIDDEN, LATENT, 60 + 2 * e),
                   random_rows("IQ2_XS", LATENT, HIDDEN, 61 + 2 * e))
    gen = torch.Generator().manual_seed(12)
    lat = (torch.randn(tokens, LATENT, generator=gen) * 4.0).half()
    ids = torch.stack([torch.randperm(experts + 2, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    full = layer.run(lat, ids, weights)
    for i in range(tokens):
        assert torch.equal(layer.run(lat[i : i + 1], ids[i : i + 1], weights[i : i + 1])[0], full[i]), f"row {i}"
    for rows in (2, 3, 5):
        assert torch.equal(layer.run(lat[-rows:], ids[-rows:], weights[-rows:]), full[-rows:]), f"{rows} rows"


def test_mxfp4_to_ggml_inverts_from_ggml():
    rows = random_rows("MXFP4", 8, 128, seed=3)
    w = mxfp4.from_ggml(torch.from_numpy(rows))
    assert np.array_equal(cpu_experts.mxfp4_to_ggml(w.packed, w.scales), rows)


def test_flushed_mxfp4_groups_match_the_nvfp4_weights():
    rng = np.random.default_rng(7)
    packed = torch.from_numpy(rng.integers(0, 256, (16, 384), dtype=np.uint8))
    scales = torch.from_numpy(rng.integers(115, 131, (16, 24), dtype=np.uint8))
    scales[3, 5] = 60
    rows = cpu_experts.mxfp4_to_ggml(packed, scales, flush=True)
    e4m3, alpha = mxfp4.nvfp4_scales(scales)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)
    from seventy.nvfp4 import scale_values

    s16 = scale_values(e4m3).double().repeat_interleave(16, dim=-1)
    want = values[codes] * s16 * alpha.double()[:, None]
    assert torch.equal(fp64(rows, "MXFP4"), want)
    assert float(want[3, 160:192].abs().max()) == 0.0


@pytest.mark.skipif(not os.environ.get("SEVENTY_TEST_NANO_GGUF_DIR"), reason="SEVENTY_TEST_NANO_GGUF_DIR is not set")
def test_real_nano_experts_match_fp64():
    g = gguf.GGUFFile(gguf.model_files(os.environ["SEVENTY_TEST_NANO_GGUF_DIR"])[0][0])
    up_t = next(t for t in g.tensors.values() if t.name.endswith("ffn_up_exps.weight"))
    down_t = g.tensors[up_t.name.replace("ffn_up_exps", "ffn_down_exps")]
    experts = up_t.dims[2]
    up_all = np.asarray(up_t.data).reshape(experts, HIDDEN, -1)
    down_all = np.asarray(down_t.data).reshape(experts, LATENT, -1)
    picks = [3, 77, 400]
    layer = cpu_experts.CpuExpertLayer(up_t.type, down_t.type, experts, LATENT, HIDDEN, 16.0)
    for e in picks:
        layer.load([e], up_all[e], down_all[e])
    up = {e: fp64(up_all[e], up_t.type) for e in picks}
    down = {e: fp64(down_all[e], down_t.type) for e in picks}
    gen = torch.Generator().manual_seed(4)
    lat = (torch.randn(2, LATENT, generator=gen) * 4.0).half()
    ids = torch.tensor([[3, 77, 5], [400, 3, 9]], dtype=torch.int32)
    weights = torch.rand(2, 3, generator=gen)
    got = layer.run(lat, ids, weights).double()
    want = reference(up, down, lat, ids, weights, 16.0, cpu_experts.MODE_GGUF)
    err = float((got - want).norm() / want.norm())
    assert err < 1e-4, f"{up_t.type}/{down_t.type}: relative error {err:.3e}"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_step_in_a_cuda_graph_matches_run():
    experts, k = 6, 4
    dev = torch.device("cuda")
    layer = cpu_experts.CpuExpertLayer("Q8_0", "Q8_0", experts, LATENT, HIDDEN, 16.0, device=dev, top_k=k)
    for e in range(experts):
        layer.load([e], random_rows("Q8_0", HIDDEN, LATENT, 10 + e), random_rows("Q8_0", LATENT, HIDDEN, 20 + e))
    gen = torch.Generator().manual_seed(6)
    lat = (torch.randn(2, LATENT, generator=gen) * 4.0).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(2)]).int()
    weights = torch.rand(2, k, generator=gen)
    want = layer.run(lat, ids, weights)
    lat_d, ids_d, w_d = lat.to(dev), ids.to(dev), weights.to(dev)
    eager = layer.step(lat_d, ids_d, w_d).clone()
    torch.cuda.synchronize()
    assert torch.equal(eager.cpu(), want)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer.step(lat_d, ids_d, w_d)
    lat_d.copy_(lat_d.flip(0))
    ids_d.copy_(ids_d.flip(0))
    w_d.copy_(w_d.flip(0))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), want.flip(0))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("up_kind,down_kind", [("IQ2_XXS", "IQ1_S"), ("IQ2_XS", "IQ2_S"), ("MXFP4", "IQ3_S")])
def test_cpu_layer_matches_the_gpu_gguf_kernels(up_kind, down_kind):
    """The CPU experts against the GPU's exact GGUF expert kernels (the decode path of LatentMoE._gguf_pairs) on the
    same blocks and inputs: equal up to the order of the FP32 sums (and the rare FP16 rounding of a hidden value
    that this order moves across a rounding boundary)."""
    from seventy.ops import kernels, latent_moe

    experts, tokens, k, dev = 12, 4, 10, torch.device("cuda")
    up = np.stack([random_rows(up_kind, HIDDEN, LATENT, 40 + e) for e in range(experts)])
    down = np.stack([random_rows(down_kind, LATENT, HIDDEN, 80 + e) for e in range(experts)])
    layer = cpu_experts.CpuExpertLayer(up_kind, down_kind, experts, LATENT, HIDDEN, 16.0)
    layer.load(list(range(experts)), up, down)
    gen = torch.Generator().manual_seed(9)
    lat = (torch.randn(tokens, LATENT, generator=gen) * 4.0).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    got = layer.run(lat, ids, weights).double()
    w1, w2 = torch.from_numpy(up).to(dev), torch.from_numpy(down).to(dev)
    flat = ids.reshape(-1).to(dev)
    plan = kernels.moe_plan(flat, 0, experts, 8)
    a = torch.empty(tokens * k, HIDDEN, dtype=torch.float16, device=dev)
    kernels.gguf_gemv(lat.to(dev), w1, up_kind, LATENT, a, plan, row_div=k)
    latent_moe.relu2_clamp(a, 16.0, out=a)
    y = torch.empty(tokens * k, LATENT, dtype=torch.float32, device=dev)
    kernels.gguf_gemv(a, w2, down_kind, HIDDEN, y, plan, pair_weight=weights.reshape(-1).to(dev))
    want = latent_moe.moe_latent_sum(y, flat, k, 0, experts).double().cpu()
    err = float((got - want).norm() / want.norm())
    assert err < 1e-5, f"{up_kind}/{down_kind}: relative difference {err:.3e}"


def test_cpu_expert_types_are_the_cpu_kernel_types_that_the_gpu_reads_as_stored():
    """memory.CPU_EXPERT_TYPES (the rule of the engine and the panel, no PyTorch) = the types of the CPU library less
    those that the GPU kernels repack as tiles or planes."""
    from seventy import memory
    from seventy.ops import kernels

    library = {kind for kind in gguf.TYPE_NAMES.values() if cpu_experts.has_type(kind)}
    assert set(memory.CPU_EXPERT_TYPES) == library - set(kernels.GGUF_TILED) - set(kernels.GGUF_PLANAR)
    assert memory.cpu_expert_types_ok("IQ2_XXS", "IQ1_S") and not memory.cpu_expert_types_ok("Q3_K", "Q4_K")


def _nano_gguf(path, layers: dict[int, tuple[str, str]]) -> None:
    """A GGUF model file with the routed experts of these blocks (block: (up type, down type), one block of values
    each), the MTP block 4 (nextn_predict_layers 1, Q8_0 experts) and 100 small tensors (gguf.model_files takes a
    file with fewer for an MTP file)."""
    from test_gguf import write_gguf

    tensors = [(f"blk.0.norm_{i}.weight", (1,), "F32", bytes(4)) for i in range(100)]
    for block, kinds in {**layers, 4: ("Q8_0", "Q8_0")}.items():
        for proj, kind in zip(("up", "down"), kinds):
            values, size = gguf.BLOCKS[kind]
            tensors.append((f"blk.{block}.ffn_{proj}_exps.weight", (values, 1, 1), kind, bytes(size)))
    write_gguf(path, {"general.architecture": "nemochonk", "nemochonk.block_count": 5,
                      "nemochonk.nextn_predict_layers": 1}, tensors)


def test_engine_option_checks(tmp_path, monkeypatch):
    """--expert-compute cpu: the refusals of seventy/__main__.py (offload, GPUs, family, checkpoint format, a build
    whose MoE layers all stay on the GPU path, a library that does not load) and the layers of a build that the CPU
    computes (memory.cpu_expert_layers, without the MTP layer)."""
    import argparse
    from types import SimpleNamespace

    from seventy import __main__ as cli
    from seventy import families, memory

    nano = SimpleNamespace(cpu_experts=True, title="Mistral 5 Nano")
    monkeypatch.setattr(families, "of", lambda cfg: cfg)
    for name in ("gguf", "q3_k_m", "st"):
        (tmp_path / name).mkdir()
    _nano_gguf(tmp_path / "gguf" / "m.gguf", {1: ("Q3_K", "Q4_K"), 2: ("IQ3_S", "IQ3_S"), 3: ("MXFP4", "IQ1_S")})
    _nano_gguf(tmp_path / "q3_k_m" / "m.gguf", {1: ("Q3_K", "Q4_K"), 2: ("Q3_K", "Q4_K")})
    (tmp_path / "st" / "consolidated-00001.safetensors").write_bytes(b"")
    assert memory.cpu_expert_layers(tmp_path / "gguf") == (frozenset({2, 3}), frozenset({1, 2, 3}), ("Q4_K",))
    assert memory.cpu_expert_layers(tmp_path / "st") == (frozenset(), frozenset(), ())
    args = argparse.Namespace(expert_offload=0.5)
    assert cli._cpu_experts_problem(args, 1, nano, tmp_path / "gguf") is None
    assert cli._cpu_experts_problem(args, 1, nano, tmp_path / "q3_k_m") == (
        "computes no layer of this build: every MoE layer has experts of Q4_K, which stay on the GPU path (the CPU "
        f"computes the expert types {', '.join(memory.CPU_EXPERT_TYPES)}); leave out --expert-compute cpu")
    assert "GGUF build" in cli._cpu_experts_problem(args, 1, nano, tmp_path / "st")
    assert "one GPU" in cli._cpu_experts_problem(args, 2, nano, tmp_path / "gguf")
    assert "--expert-offload" in cli._cpu_experts_problem(argparse.Namespace(expert_offload=0.0), 1, nano,
                                                          tmp_path / "gguf")
    other = SimpleNamespace(cpu_experts=False, title="Inkling 2")
    assert "not available for Inkling 2" in cli._cpu_experts_problem(args, 1, other, tmp_path / "gguf")
    monkeypatch.setattr(cpu_experts, "_lib", None)
    monkeypatch.setenv("SEVENTY_CPU_LIB", str(tmp_path / "missing.so"))
    assert cli._cpu_experts_problem(args, 1, nano, tmp_path / "gguf").startswith(
        f"cannot load the CPU expert kernels {tmp_path / 'missing.so'}: ")


def _sysfs(root, nodes: dict[int, str], siblings: dict[int, str]):
    """A fake sysfs folder: node/nodeN/cpulist and cpu/cpuN/topology/thread_siblings_list."""
    for n, text in nodes.items():
        (root / f"node/node{n}").mkdir(parents=True)
        (root / f"node/node{n}/cpulist").write_text(text + "\n")
    for c, text in siblings.items():
        (root / f"cpu/cpu{c}/topology").mkdir(parents=True)
        (root / f"cpu/cpu{c}/topology/thread_siblings_list").write_text(text + "\n")
    return root


def test_worker_plan_uses_the_numa_nodes_that_have_cpus(tmp_path, monkeypatch):
    """Two NUMA nodes with CPUs: one worker per core of each, on its node; a node with memory only (empty cpulist)
    is left out, and the one node with CPUs makes both groups without a NUMA node; SEVENTY_CPU_EXPERT_THREADS limits
    each group and must be 1 or more; the C++ start refuses no workers."""
    siblings = {c: f"{c % 4},{c % 4 + 4}" for c in range(8)}
    two = _sysfs(tmp_path / "two", {0: "0-1,4-5", 1: "2-3,6-7"}, siblings)
    monkeypatch.setattr(cpu_experts, "SYSFS", two)
    assert cpu_experts.worker_plan() == (([0, 1], 0), ([2, 3], 1))
    memory_only = _sysfs(tmp_path / "cxl", {0: "0-3,4-7", 1: ""}, siblings)
    monkeypatch.setattr(cpu_experts, "SYSFS", memory_only)
    assert cpu_experts.worker_plan() == (([0, 1], -1), ([2, 3], -1))
    monkeypatch.setattr(cpu_experts, "THREADS", "1")
    assert cpu_experts.worker_plan() == (([0], -1), ([2], -1))
    for bad in ("0", "-2", "two"):
        monkeypatch.setattr(cpu_experts, "THREADS", bad)
        with pytest.raises(ValueError, match="1 or more"):
            cpu_experts.worker_plan()
        assert "SEVENTY_CPU_EXPERT_THREADS" in cpu_experts.load_problem()
    none = (ctypes.c_int * 1)()
    assert cpu_experts._library().seventy_cpu_experts_init(none, 0, -1, none, 0, -1) == -1
