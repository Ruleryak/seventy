"""Expert disk tier (seventy/model/expert_disk.py, csrc/expert_disk.cu) on the CPU: the host-side layout transforms
give the bytes of the load-time repack (ops.kernels.gguf_tile_k, gguf_planar) for every GGUF layout that a host bank
holds, and the tier writes into the staging bank exactly the host-bank rows of the experts that a step needs, from
its host cache or from the model file, with the decode rule (experts in a GPU slot are not needed) and the
prompt-step rule."""

import numpy as np
import pytest
import torch

from seventy.model import expert_disk
from seventy.ops import kernels, kernels_available

pytestmark = pytest.mark.skipif(not kernels_available(), reason="needs the kernel library")

BLOCK_BYTES = {"Q4_K": 144, "Q5_K": 176, "Q6_K": 210, "Q8_0": 34, "IQ4_NL": 18,
               **{kind: block for kind, (block, _) in kernels.GGUF_IQ_PLANES.items()}}


def _rows(rows: int, kind: str, blocks: int, seed: int) -> np.ndarray:
    """Random raw GGUF rows of a type (the transforms move bytes; any values do)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(rows, blocks * BLOCK_BYTES[kind]), dtype=np.uint8)


@pytest.mark.parametrize("kind", ["Q4_K", "Q5_K", "Q6_K"])
@pytest.mark.parametrize("rows,blocks", [(32, 1), (64, 3), (96, 2)])
def test_tile_transform_is_the_load_repack(kind, rows, blocks):
    raw = _rows(rows, kind, blocks, rows + blocks)
    tiled = kernels.GGUF_TILED[kind]
    want = kernels.gguf_tile_k(torch.from_numpy(raw.copy()), kind).numpy().reshape(-1)
    desc = expert_disk.gguf_desc(tiled, kind, rows, raw.shape[1])
    assert np.array_equal(expert_disk.transform(desc, raw), want)


@pytest.mark.parametrize("kind", sorted(kernels.GGUF_IQ_TILED))
@pytest.mark.parametrize("rows,blocks", [(8, 1), (32, 3), (40, 2)])
def test_iq_tile_transform_is_the_load_repack(kind, rows, blocks):
    raw = _rows(rows, kind, blocks, 3 * rows + blocks)
    want = kernels.gguf_tile_k(torch.from_numpy(raw.copy()), kind).numpy().reshape(-1)
    desc = expert_disk.gguf_desc(kernels.GGUF_IQ_TILED[kind], kind, rows, raw.shape[1])
    assert desc[1] == want.size
    assert np.array_equal(expert_disk.transform(desc, raw), want)


@pytest.mark.parametrize("kind", ["Q6_K", "Q8_0", "IQ4_NL"])
@pytest.mark.parametrize("rows,blocks", [(1, 1), (5, 3), (16, 7)])
def test_planar_transform_is_the_load_repack(kind, rows, blocks):
    raw = _rows(rows, kind, blocks, 7 * rows + blocks)
    want = kernels.gguf_planar(torch.from_numpy(raw.copy()), kind).numpy().reshape(-1)
    desc = expert_disk.gguf_desc(kernels.GGUF_PLANAR[kind], kind, rows, raw.shape[1])
    assert desc[1] == want.size
    assert np.array_equal(expert_disk.transform(desc, raw), want)


def test_raw_transform_and_refusals():
    raw = _rows(4, "Q8_0", 2, 3)
    desc = expert_disk.gguf_desc("Q8_0", "Q8_0", 4, raw.shape[1])
    assert np.array_equal(expert_disk.transform(desc, raw), raw.reshape(-1))
    with pytest.raises(ValueError, match="no layout"):
        expert_disk.gguf_desc("IQ9_X", "Q8_0", 4, raw.shape[1])
    bad = expert_disk.gguf_desc("Q4_KT", "Q4_K", 33, 144)
    with pytest.raises(RuntimeError, match="expert_disk_transform failed"):
        expert_disk.transform(bad, np.zeros(33 * 144, dtype=np.uint8))


class _Module:
    """The two attributes of a MoE layer that the tier reads."""

    def __init__(self, e0: int):
        self.e0 = e0


def _layer_file(tmp_path, experts: int, e0: int, layout):
    """A model file of `experts` experts per array (layout: (raw type, rows, blocks) of gate, up, down), stored
    expert after expert per array with a header in front (offsets not page-aligned), and the host-bank bytes of each
    array of each expert by the load-time repack."""
    parts, banks, offsets = [np.arange(1000, dtype=np.uint64).view(np.uint8)[:5003]], [], []
    pos = 5003
    for a, (kind, rows, blocks) in enumerate(layout):
        data = np.stack([_rows(rows, kind, blocks, 100 * a + e) for e in range(experts)])
        offsets.append(pos)
        parts.append(data.reshape(-1))
        pos += data.size
        loaded = kernels.GGUF_TILED.get(kind, kind)
        banks.append([kernels.gguf_tile_k(torch.from_numpy(d.copy()), kind).numpy().reshape(-1)
                      if loaded != kind else d.reshape(-1) for d in data])
    path = tmp_path / "experts.bin"
    np.concatenate(parts).tofile(path)
    descs = []
    for a, (kind, rows, blocks) in enumerate(layout):
        width = blocks * BLOCK_BYTES[kind]
        descs.append(expert_disk.gguf_desc(kernels.GGUF_TILED.get(kind, kind), kind, rows, width, 0,
                                           offsets[a] + e0 * rows * width))
    descs.append(expert_disk.zero_desc(16))
    banks.append([np.zeros(16, dtype=np.uint8)] * experts)
    return path, descs, banks


LAYOUT = [("Q4_K", 32, 2), ("Q4_K", 32, 2), ("Q6_K", 64, 1)]


def _tier(tmp_path, share, experts=12, resident=(0, 5), direct=True, e0=0, cached_first=()):
    """A tier of one layer of `experts` local experts (resident: the ones on the GPU) on the file of _layer_file."""
    path, descs, banks = _layer_file(tmp_path, experts + e0, e0, LAYOUT)
    hosted = [e for e in range(experts) if e not in resident]
    host_index = [hosted.index(e) if e in hosted else -1 for e in range(experts)]
    tier = expert_disk.ExpertDisk(share, "cpu", threads=3, direct=direct)
    for d in descs[:3]:
        d[14] = tier.file(str(path))
    shapes = [(d[1],) for d in descs]
    cached = [(e, [torch.from_numpy(banks[a][e0 + e]) for a in range(4)]) for e in cached_first]
    layer = tier.add_layer(_Module(e0), host_index, descs, shapes, cached)
    tier.finish()
    return tier, layer, banks, host_index


def _staged(tier, layer, host_index, e):
    return [tier.staging[a][host_index[e] * layer.descs[a][1] : (host_index[e] + 1) * layer.descs[a][1]].numpy()
            for a in range(4)]


@pytest.mark.parametrize("direct", [True, False])
def test_prompt_step_rule_reads_every_used_offloaded_expert(tmp_path, direct):
    tier, layer, banks, hi = _tier(tmp_path, 1.0, direct=direct)
    assert layer.slots == 0 and layer.hosted == 10
    ids = [3, 0, 7, 3, 11, 5, 1]
    tier.fill(layer, ids)
    for e in {3, 7, 11, 1}:
        assert all(np.array_equal(s, banks[a][e]) for a, s in enumerate(_staged(tier, layer, hi, e)))
    st = tier.stats()
    assert st["misses"] == 4 and st["hits"] == 0 and st["bytes"] >= 4 * sum(d[2] * d[3] for d in layer.descs[:3])
    tier.close()


def test_decode_rule_skips_experts_in_gpu_slots_and_the_cache_keeps_the_last_used(tmp_path):
    tier, layer, banks, hi = _tier(tmp_path, 0.7, cached_first=(1, 2, 3, 4))
    assert layer.slots == 3
    assert [e for e, s in enumerate(tier.cached(layer)) if s >= 0] == [1, 2, 3]
    slot_of = [-2 if h < 0 else -1 for h in hi]
    slot_of[7] = 0
    tier.fill(layer, [1, 7, 9], slot_of)
    st = tier.stats()
    assert (st["hits"], st["misses"]) == (1, 1)
    assert all(np.array_equal(s, banks[a][9]) for a, s in enumerate(_staged(tier, layer, hi, 9)))
    assert {e for e, s in enumerate(tier.cached(layer)) if s >= 0} == {1, 2, 9}
    tier.fill(layer, [9, 1, 4, 6], slot_of)
    assert {e for e, s in enumerate(tier.cached(layer)) if s >= 0} == {1, 4, 9}
    for e in (9, 1, 4, 6):
        assert all(np.array_equal(s, banks[a][e]) for a, s in enumerate(_staged(tier, layer, hi, e)))
    tier.close()


def test_cache_hits_give_the_same_rows_as_reads(tmp_path):
    tier, layer, banks, hi = _tier(tmp_path, 0.0)
    assert layer.slots == layer.hosted
    for step in range(3):
        tier.fill(layer, [2, 4, 6, 8, 10, 11])
        for e in (2, 4, 6, 8, 10, 11):
            assert all(np.array_equal(s, banks[a][e]) for a, s in enumerate(_staged(tier, layer, hi, e)))
    st = tier.stats()
    assert (st["misses"], st["hits"]) == (6, 12)
    tier.close()


def test_rank_offset_reads_the_rank_experts(tmp_path):
    tier, layer, banks, hi = _tier(tmp_path, 1.0, experts=6, resident=(), e0=6)
    tier.fill(layer, [6, 11, 2, 13])
    for e in (0, 5):
        assert all(np.array_equal(s, banks[a][6 + e]) for a, s in enumerate(_staged(tier, layer, hi, e)))
    assert tier.stats()["misses"] == 2
    tier.close()


def test_a_short_file_fails_with_its_reason(tmp_path):
    tier, layer, banks, hi = _tier(tmp_path, 1.0)
    layer_path = tmp_path / "experts.bin"
    size = layer_path.stat().st_size
    with open(layer_path, "r+b") as f:
        f.truncate(size - 4096 * 3)
    with pytest.raises(RuntimeError, match="expert disk tier failed"):
        tier.fill(layer, [11])
    tier.close()


def test_the_descriptors_of_a_gguf_file_read_the_rank_experts(tmp_path):
    """gguf_tensor_desc finds each expert tensor in its mapped GGUF file (file_span): the tier then reads the rows of
    the rank's experts (e0 = 2 of 4) and converts them as the load does."""
    from seventy import gguf

    from test_gguf import random_blocks, write_gguf

    experts, k = 4, 512
    layout = {"gate": ("Q4_K", 32), "up": ("Q5_K", 32), "down": ("Q8_0", 64)}
    tensors, raw = [], {}
    for name, (kind, n) in layout.items():
        values, size = gguf.BLOCKS[kind]
        blocks = random_blocks(kind, experts * n * k // values, len(name))
        raw[name] = blocks.reshape(experts, n, -1)
        tensors.append((f"blk.0.ffn_{name}_exps.weight", (k, n, experts), kind, blocks.tobytes()))
    path = tmp_path / "m.gguf"
    write_gguf(path, {"general.architecture": "test"}, tensors)
    f = gguf.GGUFFile(path)
    tier = expert_disk.ExpertDisk(1.0, "cpu", threads=2)
    loaded = {"gate": "Q4_KT", "up": "Q5_KT", "down": "Q8_0P"}
    descs = [expert_disk.gguf_tensor_desc(f.tensors[f"blk.0.ffn_{name}_exps.weight"], loaded[name], 2, tier.file)
             for name in layout] + [expert_disk.zero_desc(16)]
    assert tier.paths == [str(path)]
    layer = tier.add_layer(_Module(2), [0, 1], descs, [(d[1],) for d in descs], [])
    tier.finish()
    tier.fill(layer, [3, 2, 0])
    for e in (0, 1):
        for a, name in enumerate(layout):
            rows = torch.from_numpy(raw[name][2 + e].copy())
            kind = layout[name][0]
            want = (kernels.gguf_tile_k(rows, kind) if kind in kernels.GGUF_TILED else kernels.gguf_planar(rows, kind))
            got = tier.staging[a][e * descs[a][1] : (e + 1) * descs[a][1]].numpy()
            assert np.array_equal(got, want.numpy().reshape(-1)), (e, name)
    tier.close()


def test_reads_ahead_fill_the_next_layer_cache_with_its_predicted_experts(tmp_path):
    """fill with ahead (the next layer's predicted experts) reads, in the same batch, the predicted experts that the
    next layer has in neither a GPU slot nor its host cache into its host cache, at most its slots; the next layer's
    step then finds them there (stats ahead_used) and stages the same rows as reads from the file."""
    path, descs, banks = _layer_file(tmp_path, 12, 0, LAYOUT)
    tier = expert_disk.ExpertDisk(0.6, "cpu", threads=3)
    for d in descs[:3]:
        d[14] = tier.file(str(path))
    hi = [-1, -1] + list(range(10))
    first = tier.add_layer(_Module(0), hi, descs, [(d[1],) for d in descs], [])
    second = tier.add_layer(_Module(0), hi, descs, [(d[1],) for d in descs],
                            [(2, [torch.from_numpy(banks[a][2]) for a in range(4)])])
    assert second.slots == 4
    tier.finish()
    slot_of = [-2, -2] + [-1] * 10
    slot_of[5] = 1
    tier.fill(first, [3, 4], ahead=(second, [0, 2, 5, 6, 7, 8, 9, 10], slot_of))
    cached = {e for e, s in enumerate(tier.cached(second)) if s >= 0}
    assert cached == {2, 6, 7, 8}
    st = tier.stats()
    assert st["ahead"] == 3 and st["misses"] == 2 and st["ahead_used"] == 0
    tier.fill(second, [6, 7, 9], slot_of)
    for e in (6, 7, 9):
        assert all(np.array_equal(s, banks[a][e]) for a, s in enumerate(_staged(tier, second, hi, e)))
    st = tier.stats()
    assert st["ahead_used"] == 2 and st["misses"] == 3 and st["hits"] == 2
    tier.close()


def test_reads_ahead_have_top_k_host_cache_slots_with_every_expert_on_disk(monkeypatch):
    """slots: a layer with all offloaded experts on disk (share 1) has no host cache, so reads ahead would have no
    place; with AHEAD it keeps top k slots (at most its offloaded experts), and a smaller share keeps its own count
    when that is larger."""
    tier = expert_disk.ExpertDisk(1.0, "cpu", threads=1)
    assert tier.slots(10, 4) == 0
    monkeypatch.setattr(expert_disk, "AHEAD", True)
    assert tier.slots(10, 4) == 4 and tier.slots(3, 4) == 3 and tier.slots(10) == 0
    tier.share = 0.2
    assert tier.slots(10, 4) == 8
    tier.close()


@pytest.mark.parametrize("kinds,forms", [(("Q4_K", "Q4_K", "Q6_K"), ("Q4_KT", "Q4_KT", "Q6_KT")),
                                         (("IQ2_XXS", "IQ2_XXS", "Q8_0"), ("IQ2_XXS", "IQ2_XXS", "Q8_0P"))])
def test_a_cpu_layer_on_given_host_memory_computes_the_bits_of_a_loaded_layer(kinds, forms):
    """--expert-compute cpu with --expert-disk: the CPU store computes from the disk tier's staging bank
    (CpuExpertLayer.attach: expert i of the list at index i of each region) and gives the bits of a store that loaded
    the same experts; picks of experts not in the list give no rows; a region of another size per expert is
    refused."""
    from seventy.ops import cpu_experts

    if not cpu_experts.cpu_supported():
        pytest.skip("needs a CPU with the CPU expert kernels")
    from test_cpu_experts import gpu_form, random_rows

    dim, width, experts, k, tokens = 512, 1024, 8, 4, 5
    rows = {}
    for e in range(experts):
        g = gpu_form(random_rows(kinds[0], width, dim, 40 + 3 * e), forms[0])
        u = gpu_form(random_rows(kinds[1], width, dim, 41 + 3 * e), forms[1])
        d = gpu_form(random_rows(kinds[2], dim, width, 42 + 3 * e), forms[2])
        rows[e] = (g, d, u)

    def layer():
        return cpu_experts.CpuExpertLayer(forms[1], forms[2], experts, dim, width, 0.0, act=cpu_experts.ACT_SWIGLU,
                                          gate_type=forms[0], pairs=True, slots=experts - 2)

    held = [5, 0, 3, 7, 1, 6]
    loaded = layer()
    for e in held:
        loaded.load([e], *rows[e])
    attached = layer()
    staging = {r: torch.from_numpy(np.stack([rows[e][r] for e in held])) for r in range(3)}
    attached.attach({0: staging[0], 1: staging[1], 2: staging[2]}, held)
    assert attached.held == held and attached.host_view(1).data_ptr() == staging[1].data_ptr()
    gen = torch.Generator().manual_seed(9)
    x = (torch.randn(tokens, dim, generator=gen) * 0.05).half()
    ids = torch.stack([torch.randperm(experts, generator=gen)[:k] for _ in range(tokens)]).int()
    weights = torch.rand(tokens, k, generator=gen)
    want, got = loaded.run(x, ids, weights), attached.run(x, ids, weights)
    assert torch.equal(got, want) and torch.isfinite(got).all()
    missing = ~torch.isin(ids.reshape(-1), torch.tensor(held, dtype=torch.int32))
    assert missing.any() and (got[missing] == 0).all() and (got[~missing] != 0).any(dim=1).all()
    other = layer()
    with pytest.raises(RuntimeError, match="cannot compute from the given host memory"):
        other.attach({0: staging[0][:, :-1], 1: staging[1], 2: staging[2]}, held)


@pytest.mark.parametrize("rows,k", [(32, 64), (64, 512), (48, 128), (1, 192)])
@pytest.mark.parametrize("group", [16, 32])
def test_nvfp4_transforms_are_the_gemm_repack(rows, k, group):
    """NVFP4 experts (codes and E4M3 scales of the checkpoint rows) become the wpk and wsc of nvfp4.pack_for_gemm
    (ExpertStack.to_gemm; rows past the last are zero up to a whole 32-row tile; group 32: the scale bytes of
    scale_group 32)."""
    from seventy import nvfp4

    rng = np.random.default_rng(rows + k + group)
    packed = rng.integers(0, 256, (rows, k // 2), dtype=np.uint8)
    scales = rng.integers(0, 0x7F, (rows, k // 16), dtype=np.uint8)
    if group == 32:
        scales[:, 1::2] = scales[:, 0::2]
    g = nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(torch.from_numpy(packed), torch.from_numpy(scales), 1.0)])
    wsc = g.wsc[..., 0::2] if group == 32 else g.wsc
    codes = expert_disk.nvfp4_desc("codes", rows, k)
    sc = expert_disk.nvfp4_desc("scales", rows, k, group)
    assert codes[1] == g.wpk.numel() and sc[1] == wsc.numel()
    assert np.array_equal(expert_disk.transform(codes, packed), g.wpk.numpy().reshape(-1))
    assert np.array_equal(expert_disk.transform(sc, scales), wsc.contiguous().numpy().reshape(-1))


@pytest.mark.parametrize("direct", [True, False])
def test_nvfp4_experts_of_separate_tensors_read_into_the_gemm_tiles(tmp_path, direct):
    """NVFP4 checkpoint experts stored as separate tensors (gate, up and down codes and scales of each expert at their
    own offsets, as in a safetensors file): the tier reads the gate rows and then the up rows of each array from their
    own offsets (seventy_expert_disk_sources) and gives the staging rows that ExpertStack.to_gemm gives (wpk and wsc
    of nvfp4.pack_for_gemm of the gate rows then the up rows; down alone)."""
    from seventy import nvfp4

    experts, width, hidden = 3, 64, 192
    rng = np.random.default_rng(5)
    parts = {}
    blob, offsets = bytearray(), {}
    for e in range(experts):
        for proj, (n, k) in (("gate", (width, hidden)), ("up", (width, hidden)), ("down", (hidden, width))):
            codes = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
            scales = rng.integers(0, 0x7F, (n, k // 16), dtype=np.uint8)
            parts[e, proj] = (codes, scales)
            for what, a in (("codes", codes), ("scales", scales)):
                blob += bytes(int(rng.integers(1, 700)))
                offsets[e, proj, what] = len(blob)
                blob += a.tobytes()
    path = tmp_path / "experts.bin"
    path.write_bytes(bytes(blob))
    tier = expert_disk.ExpertDisk(1.0, "cpu", threads=2, direct=direct)
    f = tier.file(str(path))
    descs = [expert_disk.nvfp4_desc("codes", 2 * width, hidden, file=f),
             expert_disk.nvfp4_desc("scales", 2 * width, hidden, file=f),
             expert_disk.nvfp4_desc("codes", hidden, width, file=f),
             expert_disk.nvfp4_desc("scales", hidden, width, file=f)]
    sources = {}
    for a, what in enumerate(("codes", "scales")):
        sources[a] = [(width, [(f, offsets[e, "gate", what]) for e in range(experts)]),
                      (width, [(f, offsets[e, "up", what]) for e in range(experts)])]
        sources[2 + a] = [(hidden, [(f, offsets[e, "down", what]) for e in range(experts)])]
    layer = tier.add_layer(_Module(0), [0, 1, 2], descs, [(d[1],) for d in descs], [], sources)
    tier.finish()
    tier.fill(layer, [2, 0, 1])
    for e in range(experts):
        gate_up = nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(torch.from_numpy(parts[e, p][0]), torch.from_numpy(
            parts[e, p][1]), 1.0) for p in ("gate", "up")])
        down = nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(*(torch.from_numpy(a) for a in parts[e, "down"]), 1.0)])
        for a, want in enumerate((gate_up.wpk, gate_up.wsc, down.wpk, down.wsc)):
            got = tier.staging[a][e * descs[a][1] : (e + 1) * descs[a][1]].numpy()
            assert np.array_equal(got, want.numpy().reshape(-1)), (e, a)
    tier.close()


@pytest.mark.parametrize("rows,k", [(32, 64), (40, 256), (1, 128)])
def test_mxfp4_scale_transform_is_the_load_repack(rows, k):
    """MXFP4 experts in NVFP4 form (mxfp4.nvfp4_scales, then ExpertStack.to_gemm scale_group 32): from the UE8M0 scale
    rows and the code rows of an expert, MXFP4_SCALES gives the wsc bytes of the load (groups of zeros and a row of
    zeros included)."""
    from seventy import mxfp4, nvfp4

    rng = np.random.default_rng(rows + k)
    packed = rng.integers(0, 256, (rows, k // 2), dtype=np.uint8)
    top = rng.integers(140, 160, (rows, 1))
    scales = (top - rng.integers(0, 18, (rows, k // 32))).astype(np.uint8)
    groups = packed.reshape(rows, k // 32, 16)
    groups[:, 1::3] &= 0x88
    if rows > 1:
        packed[-1] &= 0x88
    e4m3, _ = mxfp4.nvfp4_scales(torch.from_numpy(scales), torch.from_numpy(packed))
    g = nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(torch.from_numpy(packed), e4m3, 1.0)])
    want = g.wsc[..., 0::2].contiguous().numpy().reshape(-1)
    desc = expert_disk.nvfp4_desc("mxfp4_scales", rows, k)
    assert desc[1] == want.size
    assert np.array_equal(expert_disk.transform(desc, np.concatenate((scales.reshape(-1), packed.reshape(-1)))), want)


def _mxfp8_rows(rows: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random E4M3 codes (no NaN codes) and UE8M0 exponents of an MXFP8 expert whose values fit FP16: exponents
    from 2^-40 (FP16 zeros and subnormals) to 2^6."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 256, (rows, k), dtype=np.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x3C
    exps = rng.integers(127 - 40, 127 + 7, (rows, k // 32), dtype=np.uint8)
    return codes, exps


def _mxfp8_fp16(codes: np.ndarray, exps: np.ndarray, alternate: bool) -> np.ndarray:
    """The FP16 rows of the load (Inkling2MoE: the w13 rows in gate-then-up order, ExpertStack.dense in FP32, then
    half) as bytes."""
    rows, k = codes.shape
    if alternate:
        order = np.concatenate((np.arange(0, rows, 2), np.arange(1, rows, 2)))
        codes, exps = codes[order], exps[order]
    v = torch.from_numpy(codes.copy()).view(torch.float8_e4m3fn).float().view(rows, k // 32, 32)
    dense = (v * torch.exp2(torch.from_numpy(exps.copy()).float() - 127.0)[..., None]).view(rows, k)
    return dense.half().view(torch.uint8).numpy().reshape(-1)


@pytest.mark.parametrize("rows,k", [(2, 32), (64, 256), (6, 2304)])
@pytest.mark.parametrize("alternate", [False, True])
def test_mxfp8_transform_gives_the_fp16_rows_of_the_load(rows, k, alternate):
    """MXFP8 experts kept as FP16 values (the MXFP8 layers of Inkling 2): from the E4M3 code rows and then the UE8M0
    exponent rows of an expert, MXFP8_FP16 gives the FP16 bytes of the load (FP32 value x 2^(e - 127), rounded to the
    nearest even, zeros and subnormals included); alternate takes the even rows, then the odd rows."""
    codes, exps = _mxfp8_rows(rows, k, rows + k + alternate)
    want = _mxfp8_fp16(codes, exps, alternate)
    desc = expert_disk.mxfp8_desc(rows, k, alternate)
    assert desc[1] == want.size
    assert np.array_equal(expert_disk.transform(desc, np.concatenate((codes.reshape(-1), exps.reshape(-1)))), want)
    assert (want.view(np.uint16) & 0x7C00 == 0).any() and (want.view(np.uint16) & 0x7FFF != 0).any()


@pytest.mark.parametrize("direct", [True, False])
def test_stacked_experts_read_from_their_rows_of_the_stacked_tensors(tmp_path, direct):
    """Experts stored in stacked tensors [experts, rows, ...] (Inkling 2: experts.w13_weight and its scale tensor at
    their own offsets of a safetensors file): MoE._expert_rows gives each local expert's rows of a rank (e0 2), and
    the tier reads NVFP4 codes and scales into the GEMM tiles (as ExpertStack.to_gemm of the stored rows) and MXFP8
    codes and exponents into the FP16 rows of the load (gate rows first)."""
    from seventy import nvfp4
    from seventy.model.moe import MoE

    experts, e0, local, width, hidden = 5, 2, 3, 32, 128
    rng = np.random.default_rng(9)
    tensors = {
        "nv.w13_weight": rng.integers(0, 256, (experts, 2 * width, hidden // 2), dtype=np.uint8),
        "nv.w13_weight_scale": rng.integers(0, 0x7F, (experts, 2 * width, hidden // 16), dtype=np.uint8),
        "mx.w13_weight": np.stack([_mxfp8_rows(2 * width, hidden, e)[0] for e in range(experts)]),
        "mx.w13_weight_scale": np.stack([_mxfp8_rows(2 * width, hidden, e)[1] for e in range(experts)]),
    }
    blob, spans = bytearray(), {}
    for name, a in tensors.items():
        blob += bytes(int(rng.integers(1, 900)))
        spans[name] = (len(blob), a.nbytes)
        blob += a.tobytes()
    path = tmp_path / "model.safetensors"
    path.write_bytes(bytes(blob))

    class Ckpt:
        def tensor_span(self, name):
            return str(path), *spans[name]

        def shape(self, name):
            return tensors[name].shape

    tier = expert_disk.ExpertDisk(1.0, "cpu", threads=2, direct=direct)
    ckpt = Ckpt()
    rows = {name: MoE._expert_rows(ckpt, lambda e, n=name: (n, e0 + e), local, tier) for name in tensors}
    assert rows["mx.w13_weight_scale"][:2] == (2 * width, hidden // 32)
    f = rows["nv.w13_weight"][2][0][0]
    descs = [expert_disk.nvfp4_desc("codes", 2 * width, hidden, file=f),
             expert_disk.nvfp4_desc("scales", 2 * width, hidden, file=f),
             expert_disk.mxfp8_desc(2 * width, hidden, True, f), expert_disk.zero_desc(16)]
    sources = {0: [rows["nv.w13_weight"]], 1: [rows["nv.w13_weight_scale"]],
               2: [rows["mx.w13_weight"], rows["mx.w13_weight_scale"]]}
    layer = tier.add_layer(_Module(0), [0, 1, 2], descs, [(d[1],) for d in descs], [], sources)
    tier.finish()
    tier.fill(layer, [2, 0, 1])
    for e in range(local):
        g = nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(torch.from_numpy(tensors["nv.w13_weight"][e0 + e]),
                                                   torch.from_numpy(tensors["nv.w13_weight_scale"][e0 + e]), 1.0)])
        fp16 = _mxfp8_fp16(tensors["mx.w13_weight"][e0 + e], tensors["mx.w13_weight_scale"][e0 + e], True)
        for a, want in enumerate((g.wpk.numpy().reshape(-1), g.wsc.numpy().reshape(-1), fp16)):
            got = tier.staging[a][e * descs[a][1] : (e + 1) * descs[a][1]].numpy()
            assert np.array_equal(got, want), (e, a)
    tier.close()


def test_two_part_arrays_need_both_sources(tmp_path):
    """An MXFP8_FP16 array takes exactly two sources (codes of k bytes per row, exponents of k / 32): one source or a
    wrong width is refused."""
    path = tmp_path / "x.bin"
    path.write_bytes(bytes(8192))
    tier = expert_disk.ExpertDisk(1.0, "cpu", threads=1, direct=False)
    f = tier.file(str(path))
    descs = [expert_disk.mxfp8_desc(4, 64, False, f)] + [expert_disk.zero_desc(16)] * 3
    for parts in ([(8, 64, [(f, 0)])], [(4, 64, [(f, 0)]), (4, 4, [(f, 512)])]):
        with pytest.raises(RuntimeError):
            tier.add_layer(_Module(0), [0], descs, [(d[1],) for d in descs], [], {0: parts})
    tier.close()


def _nvfp4_gguf_rows(rows: int, k: int, seed: int) -> np.ndarray:
    """Random GGUF NVFP4 rows (blocks of 36 bytes: 4 E4M3 scale bytes below 0x7F, then 32 code bytes)."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (rows, k // 64, 36), dtype=np.uint8)
    b[:, :, :4] = rng.integers(0, 0x7F, (rows, k // 64, 4), dtype=np.uint8)
    return b.reshape(rows, -1)


def _mxfp4_ggml_rows(rows: int, k: int, seed: int) -> np.ndarray:
    """Random ggml MXFP4 rows (blocks of 17 bytes: a UE8M0 scale within the NVFP4 form of its row, then 16 code
    bytes), with groups of zeros and a row of zeros."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (rows, k // 32, 17), dtype=np.uint8)
    top = rng.integers(140, 160, (rows, 1))
    b[:, :, 0] = (top - rng.integers(0, 18, (rows, k // 32))).astype(np.uint8)
    b[:, 1::3, 1:] &= 0x88
    if rows > 1:
        b[-1, :, 1:] &= 0x88
    return b.reshape(rows, -1)


@pytest.mark.parametrize("rows,k", [(32, 64), (40, 256), (2, 128)])
@pytest.mark.parametrize("alternate", [False, True])
def test_nvfp4_block_transforms_are_the_load_repack(rows, k, alternate):
    """GGUF NVFP4 experts (Inkling 2 GGUF builds): from the blocks of an expert, NVFP4_BLOCKS and NVFP4_BLOCK_SCALES
    give the wpk and wsc of pack_for_gemm of gguf.nvfp4_blocks_to_modelopt, with the gate rows and up rows
    alternating as Inkling2MoE._load_gguf repacks them (alternate)."""
    from seventy import gguf, nvfp4

    data = _nvfp4_gguf_rows(rows, k, rows + k + alternate)
    packed, scales = gguf.nvfp4_blocks_to_modelopt(data)
    if alternate:
        order = np.stack((np.arange(rows // 2), rows // 2 + np.arange(rows // 2)), axis=1).reshape(-1)
        packed, scales = packed[order], scales[order]
    g = nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(torch.from_numpy(packed), torch.from_numpy(scales), 1.0)])
    codes, sc = expert_disk.block_descs("NVFP4", rows, data.shape[1], alternate)
    assert codes[1] == g.wpk.numel() and sc[1] == g.wsc.numel()
    assert np.array_equal(expert_disk.transform(codes, data), g.wpk.numpy().reshape(-1))
    assert np.array_equal(expert_disk.transform(sc, data), g.wsc.numpy().reshape(-1))


@pytest.mark.parametrize("rows,k", [(32, 64), (40, 256), (1, 128)])
def test_mxfp4_block_transforms_are_the_load_repack(rows, k):
    """ggml MXFP4 experts (Mistral 5 Nano GGUF builds) in their NVFP4 form: from the blocks of an expert,
    MXFP4_BLOCKS and MXFP4_BLOCK_SCALES give the wpk and wsc (scale group 32) of the load (mxfp4.from_ggml,
    mxfp4.nvfp4_scales, ExpertStack.to_gemm)."""
    from seventy import mxfp4, nvfp4

    from seventy.gguf_nemochonk import unpack_mxfp4

    data = _mxfp4_ggml_rows(rows, k, rows + k)
    w = mxfp4.from_ggml(torch.from_numpy(data))
    codes_nemo, scales_nemo = unpack_mxfp4(data, k)
    assert np.array_equal(codes_nemo.reshape(rows, -1), w.packed.numpy())
    assert np.array_equal(scales_nemo.reshape(rows, -1), w.scales.numpy())
    e4m3, _ = mxfp4.nvfp4_scales(w.scales, w.packed)
    g = nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(w.packed, e4m3, 1.0)])
    want = g.wsc[..., 0::2].contiguous().numpy().reshape(-1)
    codes, sc = expert_disk.block_descs("MXFP4", rows, data.shape[1])
    assert codes[1] == g.wpk.numel() and sc[1] == want.size
    assert np.array_equal(expert_disk.transform(codes, data), g.wpk.numpy().reshape(-1))
    assert np.array_equal(expert_disk.transform(sc, data), want)


@pytest.mark.parametrize("fmt", ["NVFP4", "MXFP4"])
def test_block_experts_are_read_once_for_both_arrays(tmp_path, fmt):
    """The two arrays of GGUF NVFP4 or MXFP4 experts read each offloaded expert's blocks once (SHARED READ): the
    staging rows are the transforms of the blocks, and the tier reads one expert's bytes per miss (aligned)."""
    experts, rows, k = 4, 64, 256
    make = _nvfp4_gguf_rows if fmt == "NVFP4" else _mxfp4_ggml_rows
    data = np.stack([make(rows, k, 30 + e) for e in range(experts)])
    path = tmp_path / "experts.bin"
    path.write_bytes(bytes(4096) + data.tobytes())
    tier = expert_disk.ExpertDisk(1.0, "cpu", threads=2, direct=False)
    f = tier.file(str(path))
    descs = expert_disk.block_descs(fmt, rows, data.shape[2], fmt == "NVFP4", f, 4096) * 2
    layer = tier.add_layer(_Module(0), [0, 1, 2, 3], descs, [(d[1],) for d in descs], [])
    tier.finish()
    tier.fill(layer, [3, 1, 0, 2])
    for e in range(experts):
        for a in range(4):
            want = expert_disk.transform(descs[a], data[e])
            got = tier.staging[a][e * descs[a][1] : (e + 1) * descs[a][1]].numpy()
            assert np.array_equal(got, want), (e, a)
    stats = tier.stats()
    assert stats["misses"] == experts and stats["bytes"] == 2 * experts * data[0].nbytes
    tier.close()
