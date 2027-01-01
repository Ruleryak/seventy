"""The control panel with the model families of seventy 2.0: Mistral 5 Nano (nemochonk), Inkling 2 (inkling2) and
MiniCPM5 (minicpm5).

The model check and the scan of their folders, their drafters (DSpark, DFlash2, MTP drafter files) and the targets
that each drafter fits, the start settings per family (drafter order, reasoning effort, thinking control, sampling),
the GPU counts, the plan, the probe kinds, and the check of a Mistral-format repository on the Hub.

The folders are skeletons of the checkpoints in the Hugging Face cache: their small files, and safetensors files with
the real headers made sparse to their real sizes (no weights are read or copied). A test skips when its checkpoint
is not in the cache."""

import json
import shutil
import struct
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

import seventy

from seventy import families, memory
from seventy.config import has_mtp, load_config
from seventy.panel import hardware, models, planner
from seventy.panel.supervisor import Settings

NANO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
INKLING = "thinkingmachines/Inkling-2-Mini"
MINICPM5 = "openbmb/MiniCPM5-15B-A2.5B"
DSPARK = "openbmb/MiniCPM5-15B-A2.5B-DSpark"
INKLING_DFLASH2 = "incoai/Inkling-2-Mini-DFlash2"
QWEN27 = "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4"
QWEN27_DFLASH2 = "incoai/Qwen3.8-27B-DFlash2"
SMALL = 1 << 20
V100 = 34359738368
"""The memory of a Tesla V100-SXM2-32GB as NVML reports it (driver 580)."""
RESERVED = {34359738368: 287_178_752, 17179869184: 251_527_168}
"""NVML's reserved memory (nvmlMemory_v2) of a Tesla V100-SXM2-32GB and a Tesla V100-PCIE-16GB (driver 580)."""
V100_CUDA = V100 - RESERVED[V100]
"""The memory of a Tesla V100-SXM2-32GB as CUDA reports it: 34,072,559,616 bytes, the gpu_total of engine starts."""
V100_16_CUDA = 17179869184 - RESERVED[17179869184]
"""The memory of a Tesla V100-PCIE-16GB as CUDA reports it: 16,928,342,016 bytes, the gpu_total of engine starts."""
HUB = models.hub_cache()
"""The Hugging Face cache of this machine (the tests' scans use a cache of their own)."""
LOCAL = "http://127.0.0.1:8270"
"""The base URL of the panel test clients: the panel without a token answers requests to this machine only."""


def snapshot(repo: str) -> Path:
    """The snapshot folder of repo in the Hugging Face cache of this machine, or a skip."""
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo, local_files_only=True, cache_dir=HUB))
    except LocalEntryNotFoundError:
        pytest.skip(f"{repo} is not in the Hugging Face cache")


def skeleton(repo: str, root: Path) -> Path:
    """A copy of repo's snapshot in root without weights: index files and files up to SMALL bytes as they are,
    safetensors files with
    their header and the rest of their size as a hole, a large tekken.json without its vocabulary, other large files
    empty."""
    src = snapshot(repo)
    dst = root / ("models--" + repo.replace("/", "--")) / "snapshots" / "abc"
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        size = f.stat().st_size
        if f.suffix == ".safetensors":
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = struct.pack("<Q", n) + fh.read(n)
            with open(out, "wb") as fh:
                fh.write(head)
                fh.truncate(size)
        elif size <= SMALL or f.name.endswith(".index.json"):
            shutil.copyfile(f, out)
        elif f.name == "tekken.json":
            out.write_text(json.dumps({**json.loads(f.read_text()), "vocab": []}))
        else:
            out.touch()
    return dst


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache for the scan."""
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


def tekken_file(folder: Path, settings: dict | None, padding: int = 0) -> None:
    """A tekken.json with a vocabulary of padding bytes and, at its end, the model settings."""
    raw = {"config": {"version": "v15"}, "vocab": ["x" * padding], "special_tokens": []}
    if settings is not None:
        raw["model_settings_builder"] = settings
    (folder / "tekken.json").write_text(json.dumps(raw))


EFFORT = {"reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high",
                                "values": ["low", "high", "max"]}}


def test_tekken_settings_come_from_the_end_of_the_file(tmp_path):
    """The model settings of a large tekken.json come from its last bytes; settings earlier in the file are found by
    reading the whole file; a file without them gives none."""
    from seventy.families.nemochonk import tekken_settings

    tail = tmp_path / "tail"
    tail.mkdir()
    tekken_file(tail, EFFORT, padding=3 << 20)
    assert tekken_settings(tail)["reasoning_effort"]["values"] == ["low", "high", "max"]
    head = tmp_path / "head"
    head.mkdir()
    (head / "tekken.json").write_text(json.dumps({"model_settings_builder": EFFORT, "vocab": ["x" * (1 << 17)]}))
    assert tekken_settings(head) == EFFORT
    plain = tmp_path / "plain"
    plain.mkdir()
    tekken_file(plain, None)
    assert tekken_settings(plain) == {} and tekken_settings(tmp_path / "none") == {}


def test_a_dspark_drafter_is_a_drafter_with_its_block_and_target_count():
    """A DSpark checkpoint (Qwen3DSparkModel) is a drafter, not a target that seventy refuses: its drafts per step are
    its block (DFlash2: the block less the anchor), and it names the layer count of its target."""
    raw = {"architectures": ["Qwen3DSparkModel"], "block_size": 7, "target_layer_ids": [1, 7, 13, 19, 25],
           "num_target_layers": 28, "hidden_size": 2048, "num_hidden_layers": 5}
    d = models.classify(raw, "d", "openbmb/MiniCPM5-15B-A2.5B-DSpark", 1 << 29, False)
    assert d.ok and d.kind == "drafter"
    assert (d.details["method"], d.details["drafts"], d.details["target_count"]) == ("DSpark", 7, 28)
    flash = models.classify({"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}, "d", "d", 5,
                            False)
    assert (flash.details["method"], flash.details["drafts"], flash.details["target_count"]) == ("DFlash2", 7, None)
    broken = models.classify({"architectures": ["Qwen3DSparkModel"]}, "d", "d", 5, False)
    assert not broken.ok and broken.kind == "drafter" and "block size" in broken.reasons[0]


def test_settings_pass_the_reasoning_effort_to_the_chat_template():
    """The reasoning effort is a default chat template option of the engine; thinking stays on."""
    cmd = Settings(model="/m", gpus=[0], reasoning_effort="max").command()
    kwargs = json.loads(cmd[cmd.index("--default-chat-template-kwargs") + 1])
    assert kwargs == {"preserve_thinking": True, "reasoning_effort": "max"}
    plain = Settings(model="/m", gpus=[0]).command()
    assert "reasoning_effort" not in json.loads(plain[plain.index("--default-chat-template-kwargs") + 1])


def test_recommended_lists_each_new_family_official_checkpoint_first_and_its_drafters():
    """Per family the official checkpoint comes first, then its GGUF build; the drafters of the new families are
    there, and the Inkling DFlash2 drafter is the default of every model it fits (no default_with): it is faster than
    the model's own drafter file."""
    repos = [r["repo"] for r in models.RECOMMENDED]
    for official, later in ((NANO, None), (INKLING, None), (MINICPM5, "openbmb/MiniCPM5-15B-A2.5B-GGUF")):
        assert official in repos
        if later:
            assert repos.index(official) < repos.index(later)
    drafters = {r["repo"]: r for r in models.RECOMMENDED_DRAFTERS}
    assert DSPARK in drafters and drafters[INKLING_DFLASH2].get("default_with") is None
    assert all(r["size"] > 0 and r["needs"] and r["about"] for r in models.RECOMMENDED + models.RECOMMENDED_DRAFTERS)


def test_the_catalog_says_that_nano_and_inkling_read_images():
    """The Models page tells that Mistral 5 Nano and Inkling 2 Mini read text and images: the official checkpoints,
    and the GGUF builds with the vision projector file that their download takes. The Inkling DFlash2 drafter splits
    over the GPUs of the model."""
    tabs = {t["tab"]: t["about"] for t in models.CATALOG_TABS}
    assert tabs["nano"].endswith("Text and images.") and tabs["inkling"].endswith("Text and images.")
    builds = [r for r in models.RECOMMENDED if r["tab"] in ("nano", "inkling")]
    assert len(builds) == 8
    for r in builds:
        assert "text and images" in r["about"] and "does not read" not in r["about"], r["key"]
        assert ("vision projector file" in r["about"]) == bool(r["variant"]), r["key"]
    drafter = next(r for r in models.RECOMMENDED_DRAFTERS if r["repo"] == INKLING_DFLASH2)
    assert drafter["needs"].endswith("split over the GPUs")


def test_each_drafter_states_the_gpu_memory_that_engine_starts_measured():
    """The Models page's needs text of each recommended drafter gives the GPU memory that engine starts measured on
    one GPU (the catalog fact gpu_size, in GB to 0.1), not the size of its files: the engine keeps the projections in
    FP8 and adds a copy of the target's head and the context rings (memory.drafter_gpu_bytes), so RadixArk's Qwen4
    DFlash2 drafter takes 1.06 GB for 0.79 GB of files and the MiniCPM5-2B DSpark drafter 0.44 GB for 0.65 GB."""
    facts = models.catalog_facts()["entries"]
    for d in models.RECOMMENDED_DRAFTERS:
        measured = facts[d["key"]]["gpu_size"]
        assert f"{measured / 1e9:.1f} GB" in d["needs"], (d["key"], d["needs"], measured)


def test_scan_shows_every_family_with_its_details(cache):
    """The scan finds Nano's folder (params.json, no config.json) and gives each target its family, experts, MTP
    drafter, context, the GPU counts its code splits over and those whose memory holds it, its sampling and its
    thinking control; each drafter lists the targets it fits."""
    nano = skeleton(NANO, cache)
    inkling = skeleton(INKLING, cache)
    cpm = skeleton(MINICPM5, cache)
    dspark = skeleton(DSPARK, cache)
    found = {m.name: m for m in models.scan([], gpu_bytes=V100_CUDA, gpu_count=4)}
    n, i, c = found[NANO], found[INKLING], found[MINICPM5]
    assert n.ok and i.ok and c.ok, (n.reasons, i.reasons, c.reasons)
    assert (n.details["family_name"], i.details["family_name"], c.details["family_name"]) == \
        ("Mistral 5 Nano", "Inkling 2", "MiniCPM5")
    assert (n.details["experts"], n.details["experts_per_token"], n.details["max_context"]) == (512, 10, 1 << 20)
    assert n.details["mtp"] is True and n.details["mtp_file"] is False and n.details["mtp_tokens"] == 3
    assert (n.details["vision"], n.details["video"]) == (True, False) == (i.details["vision"], i.details["video"])
    assert i.details["mtp"] is True and i.details["mtp_file"] is True and not i.details["mtp_tokens_fixed"]
    assert i.details["mtp_tokens"] == 2 and i.details["drafter_order"][:2] == ["DFlash2", "MTP"]
    assert c.details["mtp"] is False and (c.details["experts"], c.details["experts_per_token"]) == (160, 16)
    assert i.details["gpu_counts"] == [1, 2, 3, 4, 8] and {1, 3, 4} <= set(i.details["fits"])
    assert n.details["gpu_counts"] == [1, 2, 3, 4] and 1 not in n.details["fits"] and 4 in n.details["fits"]
    assert c.details["fits"][-1] == 4
    assert n.details["sampling"] == {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    assert n.details["sampling_source"] == "model card" and c.details["sampling_source"] == "generation_config.json"
    assert n.details["thinking"] == "effort" and n.details["efforts"]["default"] == "high"
    assert n.details["efforts"]["values"] == ["low", "high", "max"]
    assert i.details["thinking"] == "effort" and i.details["efforts"]["default"] == "high"
    assert c.details["thinking"] == "switch" and not c.details["preserve"] and c.details["efforts"] is None
    assert n.details["drafter_order"][0] == "MTP" and c.details["drafter_order"][0] == "DSpark"
    d = found[DSPARK]
    assert d.kind == "drafter" and d.details["method"] == "DSpark" and d.details["targets"] == [str(cpm)]
    assert str(nano) not in d.details["targets"] and str(inkling) not in d.details["targets"]
    assert dspark.is_dir()


def test_inkling_dflash2_drafter_fits_inkling_by_its_layer_visits(cache):
    """Inkling's drafters name its 48 layer visits (num_target_layers) and read up to index 48 (the final-normed
    state): they fit Inkling 2 Mini of 24 layers and no other model."""
    inkling = skeleton(INKLING, cache)
    flash = skeleton(INKLING_DFLASH2, cache)
    cfg = load_config(inkling)
    assert families.of(cfg).drafter_layers(cfg) == (48, 48)
    assert memory.drafter_problems(cfg, flash) == []
    other = load_config(skeleton(MINICPM5, cache))
    assert memory.drafter_problems(other, flash)
    found = {m.name: m for m in models.scan([])}
    assert found[INKLING_DFLASH2].details["targets"] == [str(inkling)]
    assert found[INKLING_DFLASH2].details["base"] == INKLING


def test_new_families_have_the_probe_kinds_of_their_weights(cache):
    """The probe measures one layer of each kind: MiniCPM5's dense first layer and its MoE layers apart; Inkling's
    layers with MXFP8 experts (FP16 on the GPU) apart from those with NVFP4 experts."""
    cpm = load_config(skeleton(MINICPM5, cache))
    kinds = [families.of(cpm).layer_kind(cpm, k) for k in range(cpm.text.num_layers)]
    assert kinds[0] == "dense" and set(kinds[1:]) == {"moe"}
    ink = load_config(skeleton(INKLING, cache))
    kinds = [families.of(ink).layer_kind(ink, k) for k in range(ink.text.num_layers)]
    assert [k for k, kind in enumerate(kinds) if kind.endswith("+mxfp8")] == [20, 21, 22, 23]
    assert kinds[6] == "local_attention+loop" and kinds[5] == "global_attention"


def test_has_mtp_reads_the_mistral_index_and_the_drafter_file(cache):
    assert has_mtp(skeleton(NANO, cache)) is True
    assert has_mtp(skeleton(INKLING, cache)) is True
    assert has_mtp(skeleton(MINICPM5, cache)) is False


def fake_inventory(n=4, mem=V100):
    """n V100s of mem bytes (NVML), with the driver's reserved memory of RESERVED."""
    gpus = [hardware.Gpu(k, "Tesla V100-SXM2-32GB", f"u{k}", f"00000000:{k:02x}:00.0", mem, (7, 0),
                         {j: 2 for j in range(n) if j != k}, memory_reserved=RESERVED.get(mem, 0)) for k in range(n)]
    return hardware.Inventory("580", gpus, "cpu", 32, 128 << 30, 100 << 30, 1 << 40, "/")


def test_plans_of_the_new_families(cache, tmp_path):
    """Nano does not fit one GPU (a plain "does not fit" error); Inkling runs on 1 to 4 GPUs (on 3 its 8 KV heads split
    3, 3 and 2), its drafter file adds weights and rings per state slot, and an FP16 KV cache changes the paged global
    layers only (the local rings are FP16 in both); MiniCPM5 has no MTP drafter; a reasoning effort that the model does
    not take is refused."""
    inv = fake_inventory()
    nano, inkling, cpm = skeleton(NANO, cache), skeleton(INKLING, cache), skeleton(MINICPM5, cache)
    one = planner.plan(Settings(model=str(nano), gpus=[0]), inv)
    assert one["errors"] and one["errors"][-1].startswith("the model does not fit on 1 GPU: its weights take")
    four = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2, 3], draft_model="mtp"), inv)
    assert four["errors"] == [] and four["kv_tokens"] > 1_000_000
    effort = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2, 3], reasoning_effort="medium"), inv)
    assert effort["errors"] == ["this model takes the reasoning efforts low, high, max"]
    assert planner.plan(Settings(model=str(nano), gpus=[0, 1, 2, 3], reasoning_effort="max"), inv)["errors"] == []
    assert planner.plan(Settings(model=str(inkling), gpus=[0, 1]), inv)["errors"] == []
    three = planner.plan(Settings(model=str(inkling), gpus=[0, 1, 2]), inv)
    assert three["errors"] == [] and three["kv_tokens"] > planner.plan(Settings(model=str(inkling), gpus=[0, 1]),
                                                                       inv)["kv_tokens"]
    plain = planner.plan(Settings(model=str(inkling), gpus=[0]), inv)
    mtp = planner.plan(Settings(model=str(inkling), gpus=[0], draft_model="mtp"), inv)
    assert plain["errors"] == [] and mtp["errors"] == []
    fp16 = planner.plan(Settings(model=str(inkling), gpus=[0], kv_cache_dtype="fp16"), inv)
    assert fp16["errors"] == [] and fp16["kv_tokens"] < plain["kv_tokens"] and fp16["state"] == plain["state"]
    two = planner.plan(Settings(model=str(inkling), gpus=[0, 1]), inv)
    two_mtp = planner.plan(Settings(model=str(inkling), gpus=[0, 1], draft_model="mtp"), inv)
    fold = families.of(load_config(inkling)).own_drafter_growth(load_config(inkling), inkling)
    assert fold == 201024 * 256 * 2 + 201024 * 4
    assert two_mtp["errors"] == [] and two_mtp["weights"] - two["weights"] == memory.own_drafter_bytes(inkling) + fold
    assert mtp["weights"] - plain["weights"] == memory.own_drafter_bytes(inkling) + fold > fold
    assert mtp["state"] > plain["state"] and mtp["kv_tokens"] < plain["kv_tokens"]
    none = planner.plan(Settings(model=str(cpm), gpus=[0], draft_model="mtp"), inv)
    assert none["errors"] == ["the model has no MTP layer; choose another drafter or none"]


def test_nano_mxfp4_experts_can_stay_in_host_memory(cache):
    """The MXFP4 routed experts of Nano's checkpoint (layers.N.experts.E.*, Mistral's names) can stay in host memory:
    the model check offers it, the estimate moves the offloaded share of the experts off the GPUs (47.9 GB of experts:
    the MTP layer's 1.7 GB stay on the GPU, as in ggml-org's MXFP4 build), the plan takes it, and the Models page offers
    2 GPUs with a share of the experts in host memory. Each layer keeps 16 expert cache slots (Family.expert_pool): on 3
    GPUs decode was 16 to 37 % faster than with 8 at a quarter and a half of the experts in host memory, with the same
    tokens."""
    nano = skeleton(NANO, cache)
    cfg = load_config(nano)
    assert memory.expert_pool(cfg) == families.of(cfg).expert_pool == 16
    assert models.check(nano).details["offload"] is True
    routed = memory.routed_expert_bytes(nano)
    assert 47.5e9 < routed < 48.5e9
    total, host = memory.offload_split(nano, cfg, 3, 0.25)
    assert total < memory.checkpoint_bytes(nano) - 0.2 * routed and host > 0.25 * routed
    plan = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2], expert_offload=0.25), fake_inventory())
    assert plan["errors"] == []
    rows = {r["gpus"]: r for r in planner.count_plans(str(nano), "mtp", fake_inventory())}
    assert rows[2]["state"] == "ram" and rows[2]["offload"] > 0
    for name in ("layers.12.experts.0.w1.weight", "model.layers.3.mlp.experts.7.gate_proj.weight",
                 "model.layers.3.mlp.experts.gate_up_proj"):
        assert memory.ROUTED_EXPERT.search(name), name
    for name in ("layers.12.shared_experts.w1.weight", "layers.12.routed_expert_up_proj.weight"):
        assert not memory.ROUTED_EXPERT.search(name), name


def test_the_host_memory_figure_counts_the_engine_buffers(cache):
    """The plan's host memory counts what the engine's host check counts (memory.host_memory): the experts in host
    memory and the engine's buffers in page-locked memory (host_buffers: the logits buffer of rank 0, a GGUF model's
    embedding table), with the streams and the drafts per step of its settings; the Models page rows list the buffers
    among the host parts."""
    nano = skeleton(NANO, cache)
    cfg = load_config(nano)
    inv = fake_inventory()
    plain = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2]), inv)
    row = cfg.text.vocab_size * 4
    assert plain["errors"] == [] and plain["host_buffers"] == memory.host_logits_bytes(cfg) == 519 * row
    many = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2], draft_model="mtp", mtp_tokens=7, max_num_seqs=96),
                        inv)
    assert many["host_buffers"] == 96 * 8 * row
    off = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2], expert_offload=0.25), inv)
    pinned = memory.host_memory(nano, cfg, off["host_experts"])
    assert off["host_experts"] > 0 and off["host_buffers"] == pinned.buffers and pinned.total > off["host_experts"]
    rows = {r["gpus"]: r for r in planner.count_plans(str(nano), "mtp", inv)}
    assert rows[3]["host_parts"]["buffers"] == 519 * row and rows[3]["host"] == sum(rows[3]["host_parts"].values())


def test_memory_that_the_driver_or_other_programs_hold_is_not_planned(cache, tmp_path, monkeypatch):
    """The plan counts the GPU memory that other programs and the driver hold (hardware.held_memory: NVML's used
    memory without the processes of the panel's engine, which a new start replaces) as memory the engine does not get:
    the engine sizes its KV cache from the free memory after loading. A V100 whose driver keeps 0.12 GiB gave 2 to 3 %
    fewer KV tokens than the plan of an idle one. With a measured start, only what is held beyond what was held then
    counts. When NVML cannot tell (an NVML error, or the engine's process listed without its memory), held_memory
    gives the reason (Gpu.memory_held_problem) and the plan warns, instead of counting nothing held."""
    from types import SimpleNamespace

    gib = 2**30
    mine, other = 4242, 4343
    procs = [SimpleNamespace(pid=10, usedGpuMemory=5 * gib), SimpleNamespace(pid=11, usedGpuMemory=gib)]
    fake = SimpleNamespace(nvmlMemory_v2=2, nvmlDeviceGetMemoryInfo=lambda h, version=1: SimpleNamespace(
        used=6 * gib + (126 << 20)), nvmlDeviceGetComputeRunningProcesses=lambda h: procs)
    monkeypatch.setattr(hardware, "_session", lambda pid: mine if pid == 10 else other)
    assert hardware.held_memory(fake, None, mine) == (gib + (126 << 20), "")
    assert hardware.held_memory(fake, None, None) == (6 * gib + (126 << 20), "")
    procs[0].usedGpuMemory = None
    held, problem = hardware.held_memory(fake, None, mine)
    assert held == 0 and "engine process 10" in problem
    held, problem = hardware.held_memory(SimpleNamespace(), None, mine)
    assert held == 0 and "AttributeError" in problem

    class NVMLError(Exception):
        """pynvml.NVMLError."""

    def fail(h, version=1):
        raise NVMLError("Not Supported")

    broken = SimpleNamespace(NVMLError=NVMLError, nvmlMemory_v2=2, nvmlDeviceGetMemoryInfo=fail)
    assert hardware.held_memory(broken, None, mine) == (
        0, "NVML cannot read the GPU memory in use (NVMLError: Not Supported)")
    inkling = skeleton(INKLING, cache)
    s = Settings(model=str(inkling), gpus=[0])
    idle, driver = fake_inventory(), fake_inventory()
    driver.gpus[0].memory_held = 126 << 20
    a, b = planner.plan(s, idle), planner.plan(s, driver)
    assert b["overhead"] - a["overhead"] == 126 << 20 and b["weights"] == a["weights"]
    assert 0.015 < 1 - b["kv_tokens"] / a["kv_tokens"] < 0.05
    assert planner.gpu_held(driver, [0, 1]) == 126 << 20 and planner.gpu_held(driver, [1, 2]) == 0
    profiles = planner.Profiles(tmp_path)
    profiles.put(s, planner.gpu_memory(idle, [0]), {"gpu_total": V100_CUDA, "weights": 20 * gib,
                                                    "overhead": gib, "reserve": 3 * gib, "held": 4 << 20})
    assert planner.plan(s, driver, profiles)["overhead"] == gib + (122 << 20)
    assert planner.plan(s, idle, profiles)["overhead"] == gib
    assert not [w for w in planner.plan(s, idle)["warnings"] if "could not be read" in w]
    idle.gpus[0].memory_held_problem = "NVML cannot read the GPU memory in use (NVMLError: Unknown Error)"
    warned = [w for w in planner.plan(s, idle)["warnings"] if "could not be read" in w]
    assert len(warned) == 1 and "GPU 0" in warned[0] and "Unknown Error" in warned[0]


def test_inkling_weights_count_the_copies_that_every_gpu_holds(cache, tmp_path, monkeypatch):
    """Inkling 2's loader keeps beyond the files' bytes (Family.weight_growth): the loop core's message gates in FP32
    with stacked FP32 and BF16 copies, the routers in FP32 with an FP16 copy (the files hold both in BF16 or as GGUF
    F32 counted at 2 bytes), the FP32 row factors of GGUF NVFP4 experts and small FP32 tensors; GGUF expert rows of
    the planar types padded to 16 bytes count on the GPU (memory.gguf_stack_bytes). With lmstudio-community's Q4_K_M
    (Q8_0 down projections of 1152 values in half the layers) the census of a load without offload found 18.911 GB:
    the estimate is within 12 MiB of it, and of the engine's load at 0.5 and 0.9 of the experts in host memory within
    +2 to +4 MiB (unsloth's UD-Q4_K_XL, NVFP4 experts: +4 MiB). The catalog rows split a measured 1-GPU size as the
    first plan splits its estimate: the growth on every GPU, the rest over the GPUs (memory.weights_per_gpu)."""
    from seventy.families import inkling2

    folder = tmp_path / "q4km"
    sizes = inkling_gguf(cache, folder, {i: "Q8_0" for i in range(0, 24, 2)})
    cfg = load_config(folder)
    fam = families.of(cfg)
    gates, router, embed = 12 * 16 * 64 * 2304, 24 * 128 * 2304, 2 * 201024 * 2304
    head = 2 * 32 * 2304
    assert fam.weight_growth(cfg, folder, 1) == 8 * gates + 4 * router + inkling2.SMALL_FP32
    assert fam.weight_growth(cfg, folder, 2) == 9 * gates + 5 * router + embed // 2 + head + inkling2.SMALL_FP32
    assert inkling2.gguf_nvfp4_factor_bytes(folder) == 0 and inkling2.gguf_nvfp4_factor_bytes(None) == 0
    padding = 12 * 8 * 2304 * 128
    stored = 24 * sizes["gate_up"] + 12 * (sizes["Q8_0"] + sizes["Q5_0"])
    tables = 2 * 2 * 2304 * 201024
    assert memory.checkpoint_bytes(folder) == stored + padding + tables
    tied = memory.tied_head_bytes(cfg, 2)
    assert memory.weights_per_gpu(cfg, 10 << 30, 2, folder) == (5 << 30) + tied + fam.weight_growth(cfg, folder, 2)
    own = models.catalog_facts()["entries"]["inkling-2-mini-q4km"]
    size, growth = own["gpu_size"], own["size_growth"]
    assert growth == fam.weight_growth(cfg, None, 1)
    assert memory.weights_per_gpu(cfg, size - growth, 1) == size + memory.tied_head_bytes(cfg, 1)
    for n in (2, 4):
        assert memory.weights_per_gpu(cfg, size - growth, n) > size // n + memory.tied_head_bytes(cfg, n) + 0.1e9, n
    seen = []
    real = models.fit_tokens
    monkeypatch.setattr(models, "fit_tokens", lambda cfg, size, *a, **k: seen.append(size) or real(cfg, size, *a, **k))
    entry = next(r for r in models.RECOMMENDED if r["key"] == "inkling-2-mini-q4km")
    models.catalog_rows(entry, V100_CUDA, 4)
    assert seen and set(seen) == {size - growth}


WEIGHT_STARTS = [
    (INKLING, None, 1, 0.0, 23_785_383_936), (INKLING, None, 2, 0.0, 12_528_861_696),
    (INKLING, None, 3, 0.0, 8_887_953_408), (INKLING, None, 4, 0.0, 6_900_594_688),
    (INKLING, INKLING_DFLASH2, 1, 0.0, 24_956_321_792), (INKLING, INKLING_DFLASH2, 3, 0.0, 9_434_575_360),
    (INKLING, "mtp", 1, 0.0, 24_533_090_304),
    (NANO, "mtp", 4, 0.0, 16_011_769_856), (NANO, None, 4, 0.0, 15_418_935_296),
    (NANO, "mtp", 3, 0.0, 21_290_451_968), (NANO, "mtp", 2, 0.25, 25_587_139_584),
    (MINICPM5, None, 2, 0.0, 15_029_608_960), (MINICPM5, None, 3, 0.0, 10_044_661_760),
    (MINICPM5, None, 4, 0.0, 7_547_475_968), (MINICPM5, DSPARK, 1, 0.0, 30_834_565_632),
    (MINICPM5, DSPARK, 3, 0.0, 10_406_889_984),
]
"""Weights and drafter on the first GPU (GET /info: weights + drafter) of engine starts of seventy 2.1.0 on V100s
with the default settings (vision on), by (model, drafter, GPUs, share of experts in host memory): Inkling 2 Mini's
official build without a drafter on 1 to 4 GPUs, with incoai's DFlash2 drafter on 1 and 3 GPUs, with its own DSpark
drafter (mtp.safetensors) on 1 GPU; Mistral 5 Nano's checkpoint with and without its MTP layer on 4 GPUs, with it
on 3 GPUs and on 2 GPUs with a quarter of the experts in host memory; MiniCPM5-15B-A2.5B (BF16) on 2 to 4 GPUs, with
openbmb's DSpark drafter on 1 and 3 GPUs."""


GGUF_WEIGHT_STARTS = [
    ("SEVENTY_TEST_NANO_MXFP4_GGUF", "mtp", 2, 0.25, 23_497_712_640),
    ("SEVENTY_TEST_NANO_MXFP4_GGUF", "mtp", 3, 0.0, 19_898_152_960),
    ("SEVENTY_TEST_NANO_MXFP4_GGUF", "mtp", 4, 0.0, 14_966_339_584),
    ("SEVENTY_TEST_NANO_UD_Q3_GGUF", "mtp", 3, 0.0, 18_893_733_376),
    ("SEVENTY_TEST_NANO_UD_Q3_GGUF", "mtp", 4, 0.0, 14_114_873_344),
    ("SEVENTY_TEST_NANO_UD_IQ2_GGUF", "mtp", 2, 0.0, 16_231_474_176),
    ("SEVENTY_TEST_NANO_UD_IQ2_GGUF", "mtp", 3, 0.0, 11_197_822_976),
    ("SEVENTY_TEST_NANO_UD_IQ2_GGUF", "mtp", 4, 0.0, 8_381_319_168),
]
"""Weights and MTP drafter on the first GPU (GET /info) of engine starts of seventy 2.1.0 on V100s with GGUF builds of
Mistral 5 Nano (each a folder with the model file, its mtp- and mmproj- files and tekken.json): ggml-org's MXFP4 build
on 2 GPUs with a quarter of the experts in host memory, on 3 and on 4 GPUs; unsloth's UD-Q3_K_XL on 3 and 4 GPUs and
UD-IQ2_XXS on 2 to 4 GPUs (with mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf and mmproj-BF16.gguf)."""


@pytest.mark.parametrize("env, drafter, gpus, offload, measured", GGUF_WEIGHT_STARTS)
def test_the_nano_gguf_weights_follow_the_loader(env, drafter, gpus, offload, measured, tmp_path):
    """The engine repacks GGUF MXFP4 experts to NVFP4 stacks of the stored size and keeps an FP32 factor per row of
    every expert (memory.MXFP4_ROW_FACTOR); the MTP file's nextn block takes the GGUF rules of the model's tensors
    (NemoChonkFamily.gguf_mtp_bytes: Q8_0 weights in their blocks; the file's head and embedding table do not load);
    a weight split by columns whose range on the first GPU is not on its type's blocks loads in FP16
    (NemoChonkFamily.gguf_split_bytes: the K-quant and IQ shared-expert and output projections of unsloth's builds on
    3 and 4 GPUs). The plan's weights and drafter on the first GPU are within 0.2 % of the starts (at most 29 MiB
    off). With a growth factor fitted on one 1-GPU probe (1.0223 of the stored experts) and the MTP file's bytes times
    1.215, the MXFP4 estimate was 160 to 355 MiB high; without the FP16 column parts, unsloth's builds were 57 to 168
    MiB low on 3 and 4 GPUs."""
    model = folder(env)
    p = planner.plan(Settings(model=str(model), gpus=list(range(gpus)), draft_model=drafter, expert_offload=offload),
                     fake_inventory(), planner.Profiles(tmp_path), planner.Probes(tmp_path))
    assert p["errors"] == [] and p["weights_source"] == "estimate"
    assert abs(p["weights"] - measured) <= 0.002 * measured, (p["weights"] - measured) / 2**20


@pytest.mark.parametrize("offload, measured", [(0.95, 4_293_678_080), (0.5, 14_761_851_392)])
def test_the_nano_gguf_weights_hold_the_load_without_the_vision_tower(offload, measured, tmp_path):
    """unsloth's UD-IQ2_XXS on one GPU with --no-vision, 4 streams and a share of the experts in host memory: the
    plan's weights hold the start's weights and are at most 2 MiB above. A load census of the start at 0.95
    (2026-12-23, its tensors by the loader line that made them) and the start at 0.5 (2026-12-22) measured these
    weights. Before, the plan was 41.5 MiB below both: --no-vision took out the vision projector at its stored F32
    size (64 MiB for the patch merger) where the count of the files holds it at 2 bytes a value (34.5 MiB), and the
    count missed the small tensors that the loader keeps in FP32 (the convolutions and norms: 4.9 MiB), the indexer's
    rows padded to 32 (1.3 MiB) and the tables of the layers with experts in host memory (0.75 MiB)."""
    model = folder("SEVENTY_TEST_NANO_UD_IQ2_GGUF")
    s = Settings(model=str(model), gpus=[0], vision=False, max_num_seqs=4, expert_offload=offload, host_cache_gib=1)
    p = planner.plan(s, fake_inventory(), planner.Profiles(tmp_path), planner.Probes(tmp_path))
    assert p["errors"] == [] and p["weights_source"] == "estimate"
    assert measured <= p["weights"] <= measured + 2 * 2**20, (p["weights"] - measured) / 2**20


def test_an_mxfp4_expert_tensor_and_the_nano_mtp_file_by_the_loader_rules(tmp_path):
    """memory.gguf_gpu_bytes counts a GGUF MXFP4 expert tensor (dims: row length, rows, experts) at its stored blocks
    plus 4 bytes per row of each expert; NemoChonkFamily.gguf_mtp_bytes counts the nextn block of the MTP file by the
    same rules (Q8_0 at its blocks) and leaves out the file's output head and embedding table."""
    from seventy import gguf

    k, n, e = 4096, 768, 512
    stored = k * n * e // 32 * 17
    assert memory.gguf_gpu_bytes([("blk.3.ffn_down_exps.weight", (k, n, e, 1), "MXFP4")])[0] == stored + 4 * n * e
    nano = tmp_path / "nano-gguf"
    nano.mkdir()
    sparse_gguf(nano / "model.gguf", {"general.architecture": "nemochonk"},
                [("blk.3.ffn_gate_exps.weight", (3072, 768, 512), "Q4_K")])
    sparse_gguf(nano / "mtp-model.gguf", {"general.architecture": "nemochonk", "nemochonk.nextn_predict_layers": 1},
                [("output.weight", (3072, 262144, 1, 1), "Q8_0"), ("token_embd.weight", (3072, 262144, 1, 1), "Q8_0"),
                 ("blk.40.ffn_down_exps.weight", (k, n, e, 1), "MXFP4"),
                 ("blk.40.attn_q.weight", (3072, 4096, 1, 1), "Q8_0")])
    q8 = 3072 * 4096 // gguf.BLOCKS["Q8_0"][0] * gguf.BLOCKS["Q8_0"][1]
    assert families.named("nemochonk").gguf_mtp_bytes(nano) == stored + 4 * n * e + q8


def test_a_column_split_off_the_blocks_counts_in_fp16(tmp_path):
    """NemoChonkFamily.gguf_split_bytes: on 3 GPUs the first GPU's columns of a shared expert's down projection
    (split.balanced of 4,096 in units of 64: 1,408) are not on the 256-value blocks of Q4_K, so they load in FP16; on 2
    and 4 GPUs (2,048 and 1,024 columns) and for Q8_0 (32-value blocks) they stay blocks."""
    from seventy import gguf
    from seventy.split import MLP_ALIGN, balanced

    cfg = models.parse_config(models.catalog_facts()["configs"]["mistralai/NemoChonk-Nano-95B-A7B-Preview"])
    n = cfg.text.family_config
    moe = next(i for i, b in enumerate(n.blocks) if b.ffn == "E")
    width = n.expert_hidden * n.shared_experts
    fam = families.of(cfg)
    for kind, fp16 in (("Q4_K", True), ("Q8_0", False)):
        folder = tmp_path / kind
        folder.mkdir()
        sparse_gguf(folder / "model.gguf", {"general.architecture": "nemochonk"},
                    [(f"blk.{moe}.ffn_down_shexp.weight", (width, cfg.text.hidden_size), kind)])
        c0, c1 = balanced(width, 3, 0, MLP_ALIGN)
        per, size = gguf.BLOCKS[kind]
        stored = cfg.text.hidden_size * width // per * size
        want = 2 * cfg.text.hidden_size * (c1 - c0) - stored // 3 if fp16 else 0
        assert (c1 - c0) % 256 != 0 and fam.gguf_split_bytes(cfg, folder, 3) == want
        assert fam.gguf_split_bytes(cfg, folder, 2) == fam.gguf_split_bytes(cfg, folder, 4) == 0


@pytest.mark.parametrize("repo, drafter, gpus, offload, measured", WEIGHT_STARTS)
def test_the_weights_estimate_holds_what_every_gpu_keeps(repo, drafter, gpus, offload, measured, tmp_path,
                                                         monkeypatch):
    """Before a probe, the plan's weights on the first GPU are within 0.2 % of what engine starts measured (at most
    15 MiB off; Inkling 2 on 3 GPUs 14 MiB low, Nano with MTP on 4 GPUs 15 MiB low): the parts
    that every GPU keeps whole count on every GPU (Inkling 2: its FP16 embedding table; Mistral 5 Nano: the latent
    down projections, the K/V heads and indexers of the sparse-attention layers, the vision tower's patch merger and
    adapter), the fullest GPU of an uneven split counts its larger share (on 3 GPUs: Inkling 2's 3 of 8 KV heads and
    43 of 128 experts, Nano's 171 of 512 experts and 6 of 16 attention heads, the vision towers' heads), and Inkling
    2's DSpark drafter counts the Markov head that it folds at load (0.10 GB); MiniCPM5 keeps its routers in FP32 on
    every GPU, and its first GPU keeps one of the 2 KV heads, 8 of the 32 query heads and 54 of 160 experts on 3 GPUs.
    Before these terms the estimate was 0.44 to 0.70 GB low for Inkling 2 on 2 to 4 GPUs, 0.10 GB low with its DSpark
    drafter, 0.10 to 0.24 GB low for Nano on 2 to 4 GPUs and 16 to 44 MiB low for MiniCPM5 on 1 to 4 GPUs. The Nano
    starts kept their dense weights in FP8 blocks (SEVENTY_NANO_FP8=1)."""
    monkeypatch.setenv("SEVENTY_NANO_FP8", "1")
    model = str(snapshot(repo))
    draft = drafter if drafter in (None, "mtp") else str(snapshot(drafter))
    p = planner.plan(Settings(model=model, gpus=list(range(gpus)), draft_model=draft, expert_offload=offload),
                     fake_inventory(), planner.Profiles(tmp_path), planner.Probes(tmp_path))
    assert p["errors"] == [] and p["weights_source"] == "estimate"
    assert abs(p["weights"] - measured) <= 0.002 * measured, (p["weights"] - measured) / 2**20


def test_the_cpu_computes_the_host_experts_of_gguf_builds_and_fp4_checkpoints(cache, tmp_path, monkeypatch):
    """The switch "CPU computes the host experts" (--expert-compute cpu): the model check gives it to the GGUF builds
    of the families that have it, to NVFP4 checkpoints (Inkling 2's) and to Mistral's MXFP4 checkpoint of Nano (the
    CPU reads the GPU's repacked NVFP4 tiles: one host copy); the plan takes it on two GPUs, refuses it for other
    models and on a CPU without the kernels' features, and ignores it without experts in host memory;
    with it, host memory keeps no copies for the GPU slots in the layers that the CPU computes (the CPU path has none;
    memory.cpu_expert_layers, all or some of them), except in Nano's layers with a GPU expert pool, where it keeps
    every expert (the pool takes the whole GPU share and caches them; SEVENTY_CPU_EXPERT_POOL=off: only the offloaded
    ones; a number of slots: those too); the GPU memory stays the same, except that a pool with slots in a layer of
    NVFP4 experts keeps a second copy of the layer's row factors (memory.pool_factor_bytes: of all its experts); and the
    measured profile is a profile of its own."""
    nano, inkling = skeleton(NANO, cache), skeleton(INKLING, cache)
    cfg = load_config(nano)
    assert models.check(nano).details["cpu_experts_family"] is True
    assert models.check(nano).details["cpu_experts"] is True
    assert models.check(inkling).details["cpu_experts_family"] is True
    assert models.check(inkling).details["cpu_experts"] is True
    gguf = tmp_path / "nano-gguf"
    gguf.mkdir()
    sparse_gguf(gguf / "model.gguf", {"general.architecture": "nemochonk"},
                [("blk.3.ffn_gate_exps.weight", (3072, 768, 512), "Q4_K")])
    assert memory.can_cpu_experts(cfg, gguf) and memory.can_cpu_experts(cfg, nano)
    assert memory.can_cpu_experts(load_config(inkling), gguf)
    assert set(memory.cpu_expert_families()) == {"Mistral 5 Nano", "Qwen", "MiniCPM5", "Inkling 2"}
    inv = fake_inventory()
    inv.cpu_experts = True
    one = Settings(model=str(nano), gpus=[0], expert_offload=0.9, expert_compute="cpu")
    assert planner.plan(one, inv)["errors"] == []
    monkeypatch.setattr(memory, "can_cpu_experts", lambda cfg, path: False)
    assert planner.plan(one, inv)["errors"] == [
        f"the CPU computes the experts of {memory.CPU_EXPERT_MODELS} only; turn off CPU computes the host experts"]
    monkeypatch.setattr(memory, "can_cpu_experts", lambda cfg, path: True)
    moe = frozenset(i for i in range(100) if memory.routed_expert_bytes(nano, only={i}))
    gpu_path = planner.plan(Settings(model=str(nano), gpus=[0], expert_offload=0.9), inv)
    routed = memory.routed_expert_bytes(nano)
    per_gpu = cfg.text.num_experts
    hosted = round(per_gpu * 0.9)
    assert gpu_path["errors"] == [] and gpu_path["host_experts"] == int(routed * (hosted + 16) / per_gpu)
    for cpu in (moe, frozenset(sorted(moe)[::2])):
        monkeypatch.setattr(memory, "cpu_expert_layers",
                            lambda path, cfg=None, cache=None: memory.CpuExpertLayers(cpu, moe, ("Q4_K",), cpu))
        cpu_path = planner.plan(one, inv)
        on_cpu = memory.routed_expert_bytes(nano, only=cpu)
        factors = memory.pool_factor_bytes(nano, cpu)
        assert factors == 512 * (4096 + 768) * 4 * len(cpu)
        assert cpu_path["errors"] == [] and cpu_path["weights"] == gpu_path["weights"] + factors
        assert 0 < on_cpu <= routed
        assert cpu_path["host_experts"] == int((routed - on_cpu) * (hosted + 16) / per_gpu + on_cpu)
        for pool, slots in (("off", 0), ("20", 20)):
            monkeypatch.setattr(memory, "CPU_EXPERT_POOL", pool)
            p = planner.plan(one, inv)
            assert p["host_experts"] == int((routed - on_cpu) * (hosted + 16) / per_gpu + on_cpu * (hosted + slots)
                                            / per_gpu)
            assert p["weights"] == gpu_path["weights"] + (factors if slots else 0)
        monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
        monkeypatch.setattr(memory, "cpu_expert_layers",
                            lambda path, cfg=None, cache=None: memory.CpuExpertLayers(cpu, moe, ("Q4_K",)))
        p = planner.plan(one, inv)
        assert p["host_experts"] == int((routed - on_cpu) * (hosted + 16) / per_gpu + on_cpu * hosted / per_gpu)
        assert p["weights"] == gpu_path["weights"]
    two = Settings(model=str(nano), gpus=[0, 1], expert_offload=0.5, expert_compute="cpu")
    assert planner.plan(two, inv)["errors"] == [] and "--expert-compute cpu" in " ".join(two.command())
    inv.cpu_experts = False
    assert planner.plan(one, inv)["errors"][0].startswith("this CPU does not have avx2, bmi2, fma, f16c")
    none = Settings(model=str(nano), gpus=[0, 1, 2], expert_compute="cpu")
    assert planner.plan(none, inv)["errors"] == [] and "--expert-compute" not in none.command()
    assert planner.plan(Settings(model=str(nano), gpus=[0], expert_offload=0.9, expert_compute="both"), inv)[
        "errors"] == ["the experts in host memory are computed by the GPU or by the CPU (gpu or cpu)"]
    cmd = one.command()
    assert cmd[cmd.index("--expert-compute") + 1] == "cpu" and cmd[cmd.index("--expert-offload") + 1] == "0.9"
    assert "--expert-compute" not in Settings(model=str(nano), gpus=[0], expert_offload=0.9).command()
    key = planner.profile_key(one, V100)
    assert "cpu experts" in key and key != planner.profile_key(Settings(model=str(nano), gpus=[0], expert_offload=0.9),
                                                               V100)


def test_all_experts_in_host_memory_as_the_docs_start_them(cache, monkeypatch):
    """The panel plans the documented start with every expert in host memory (--expert-offload 1, with and without
    --expert-compute cpu), as the engine accepts it (0 to 1); a share above 1 is refused. With every expert in host
    memory a layer has no GPU slots (moe.MoE: pool 0), so host memory keeps each expert once."""
    nano = skeleton(NANO, cache)
    cfg = load_config(nano)
    inv = fake_inventory()
    inv.cpu_experts = True
    monkeypatch.setattr(memory, "can_cpu_experts", lambda cfg, path: True)
    moe = frozenset(i for i in range(100) if memory.routed_expert_bytes(nano, only={i}))
    monkeypatch.setattr(memory, "cpu_expert_layers",
                        lambda path, cfg=None, cache=None: memory.CpuExpertLayers(moe, moe, ()))
    routed, per_gpu = memory.routed_expert_bytes(nano), cfg.text.num_experts
    cpu = Settings(model=str(nano), gpus=[0], expert_offload=1.0, expert_compute="cpu")
    p = planner.plan(cpu, inv)
    assert p["errors"] == [] and p["host_experts"] == routed
    cmd = cpu.command()
    assert cmd[cmd.index("--expert-offload") + 1] == "1" and cmd[cmd.index("--expert-compute") + 1] == "cpu"
    gpu_path = planner.plan(Settings(model=str(nano), gpus=[0], expert_offload=1.0), inv)
    assert gpu_path["errors"] == [] and gpu_path["host_experts"] == routed
    assert memory.expert_host_share(cfg, 1, 0.95) == (round(per_gpu * 0.95) + 16) / per_gpu
    assert planner.plan(Settings(model=str(nano), gpus=[0], expert_offload=1.05), inv)["errors"] == [
        "Experts in host memory is a share from 0 to 100 %"]


def test_inkling_checkpoint_experts_can_stay_in_host_memory(cache, monkeypatch):
    """Inkling's routed experts can stay in host memory: the NVFP4 experts of layers 0 to 19 and the MXFP8 experts of
    layers 20 to 23, which move as the FP16 values that the GPU keeps (two bytes a value, without their scales:
    memory.routed_growth). The model check offers it, the estimate moves the offloaded share of all experts off the
    GPUs (less the extra slots of the loop core), the plan takes it, and the engine's check before loading passes (on
    a 32 GB GPU)."""
    from types import SimpleNamespace

    import torch

    from seventy.engine import engine

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory=34072559616))
    from seventy.families import of

    inkling = skeleton(INKLING, cache)
    cfg = load_config(inkling)
    assert models.check(inkling).details["offload"] is True
    assert of(cfg).gpu_expert_layers(inkling) == frozenset()
    every = memory.routed_expert_bytes(inkling)
    nvfp4 = memory.routed_expert_bytes(inkling, frozenset(range(20, 24)))
    assert 11e9 < nvfp4 < 12e9 and 4e9 < every - nvfp4 < 4.5e9
    growth = memory.routed_growth(inkling)
    mxfp8 = every - nvfp4 + sum(growth.values())
    assert growth and all(".layers.2" in name for name in growth) and 7.5e9 < mxfp8 < 8.5e9
    total, host = memory.offload_split(inkling, cfg, 1, 0.5)
    pool = memory.expert_pool(cfg)
    assert pool == of(cfg).expert_pool == 16
    assert memory.checkpoint_bytes(inkling) - total > 0.25 * (nvfp4 + mxfp8)
    assert abs(host - (nvfp4 + mxfp8) * (64 + pool) / 128) < 1e6
    p = planner.plan(Settings(model=str(inkling), gpus=[0], expert_offload=0.5), fake_inventory())
    assert p["errors"] == []
    config = SimpleNamespace(model=str(inkling), draft_model=None, expert_offload=0.5, vision=True)
    engine._check_weights_fit(config, [0], cfg)


def test_inkling_loop_layers_get_expert_slots_for_each_pass(cache):
    """With --expert-offload, each layer of Inkling's loop core (layers 6 to 17, 3 passes per token) gets the
    family's 16 GPU slots for each pass (the extra ones at most half of the layer's offloaded experts): the file
    estimate and the probe estimate count the 32 extra slots of each of those 12 layers on the GPU, and the host share
    stays the same. With 8 slots (other families' default), 16 extra slots."""
    from seventy.families import of

    inkling = skeleton(INKLING, cache)
    cfg = load_config(inkling)
    pool = memory.expert_pool(cfg)
    assert of(cfg).expert_visits(cfg) == {i: 3 for i in range(6, 18)} and pool == 16
    assert memory.extra_pool_slots(128, 0.5, 3, 8) == 16 and memory.extra_pool_slots(128, 0.5, 1, 8) == 0
    assert memory.extra_pool_slots(128, 0.05, 3, 8) == 3 and memory.extra_pool_slots(128, 0.0, 3, 8) == 0
    assert memory.extra_pool_slots(32, 0.5, 3, 8) == 8 and memory.extra_pool_slots(64, 0.25, 3, 8) == 8
    assert memory.extra_pool_slots(128, 0.5, 3, pool) == 32 and memory.extra_pool_slots(128, 0.9, 3, pool) == 24
    nvfp4 = memory.routed_expert_bytes(inkling, frozenset(range(20, 24)))
    extra = memory.loop_pool_bytes(inkling, cfg, 1, 0.5)
    assert abs(extra - nvfp4 * 12 * 32 / (20 * 128)) < 1e6
    for tp in (2, 4):
        slots = memory.extra_pool_slots(128 // tp, 0.5, 3, pool)
        assert slots == 128 // tp // 4
        assert abs(memory.loop_pool_bytes(inkling, cfg, tp, 0.5) - nvfp4 * 12 * slots * tp / (20 * 128)) < 1e6
    assert memory.loop_pool_bytes(inkling, cfg, 1, 0.0) == 0
    plain, _ = memory.probe_weights(INKLING_PROBE_1, 0.5, False, False, None, pool=pool)
    looped, _ = memory.probe_weights(INKLING_PROBE_1, 0.5, False, False, None, visits=of(cfg).expert_visits(cfg),
                                     pool=pool)
    per = (575668224 - 2359296) / 128
    assert abs(looped - plain - 12 * 32 * per) < 64
    assert abs(memory.loop_pool_share(cfg, 1, 0.5) - 12 * 32 / (128 * cfg.text.num_layers)) < 1e-9


V100_16 = 16945512448
"""The memory of a Tesla V100-SXM2-16GB as torch reports it."""


def sparse_gguf(path: Path, metadata: dict, tensors: list[tuple[str, tuple[int, ...], str]]) -> int:
    """A GGUF v3 file with string and uint32 metadata and the header entries of tensors (name, dims fastest first,
    type) whose data is a hole of their real size (no weights are written). Returns the bytes of the data."""
    from seventy import gguf

    ids = {v: k for k, v in gguf.TYPE_NAMES.items()}
    text = lambda v: struct.pack("<Q", len(v.encode())) + v.encode()
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        head += text(k) + (struct.pack("<I", 8) + text(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    offset = 0
    for name, dims, kind in tensors:
        per, size = gguf.BLOCKS[kind]
        values = 1
        for d in dims:
            values *= d
        head += text(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", ids[kind], offset)
        offset += -(-(values // per * size) // 32) * 32
    head += b"\0" * (-len(head) % 32)
    with open(path, "wb") as fh:
        fh.write(head)
        fh.truncate(len(head) + offset)
    return offset


def inkling_gguf(cache: Path, folder: Path, down: dict[int, str]) -> dict[str, int]:
    """A GGUF folder of Inkling 2 Mini in the layout of lmstudio-community's Q4_K_M (Q4_K expert gate and up rows,
    the down projection of layer i in down.get(i, "Q5_0"), the embedding table and the head) with the config.json
    of the checkpoint, and no other tensors. Returns the bytes of one layer's gate_up and of one down projection of
    each type."""
    from seventy import gguf

    src = snapshot(INKLING)
    folder.mkdir()
    for name in ("config.json", "generation_config.json"):
        shutil.copyfile(src / name, folder / name)
    hidden, width, experts, vocab = 2304, 1152, 128, 201024
    tensors = [("token_embd.weight", (hidden, vocab), "Q4_K"), ("output.weight", (hidden, vocab), "Q6_K")]
    for i in range(24):
        tensors += [(f"blk.{i}.ffn_gate_up_exps.weight", (hidden, 2 * width, experts), "Q4_K"),
                    (f"blk.{i}.ffn_down_exps.weight", (width, hidden, experts), down.get(i, "Q5_0"))]
    sparse_gguf(folder / "Inkling-2-Mini-Q4_K_M.gguf", {"general.architecture": "inkling2_loop",
                                                        "inkling2_loop.expert_count": experts,
                                                        "inkling2_loop.expert_used_count": 8}, tensors)
    size = lambda kind, values: values // gguf.BLOCKS[kind][0] * gguf.BLOCKS[kind][1]
    out = {"gate_up": size("Q4_K", hidden * 2 * width * experts)}
    for kind in {"Q5_0", *down.values()}:
        out[kind] = size(kind, width * hidden * experts)
    return out


def test_inkling_gguf_experts_in_blocks_leave_the_gpu_and_fit_a_16_gb_gpu(cache, tmp_path, monkeypatch):
    """Inkling 2 GGUF experts in K-quant and other block types move to host memory with --expert-offload, as the loader
    moves them (families.inkling2.gguf_expert_offloads): the estimate keeps none of their layers on the GPU,
    lmstudio-community's Q4_K_M layout starts on one 16 GB GPU with a half and 0.9 of the experts in host memory, and
    the check of host memory sees the experts there (Q8_0 rows padded to 16 bytes, as the loader pins them; the GPU
    keeps them so too, and the moved bytes are the padded ones). The two prefill banks are as large as the largest
    layer's host arrays (moe.PrefillStage; Q8_0 rows padded to 16 bytes, as the GPU keeps them), not the average
    layer's, with the pointer tables of each layer (under a MiB); the GPU keeps the offload tables of each of the 24
    layers too (memory.OFFLOAD_TABLE_BYTES). Float experts (FP16 on the GPU) move as well, at two bytes a value, and
    their layer's extra loop slots count them."""
    from types import SimpleNamespace

    import torch

    from seventy.engine import engine
    from seventy.families import of

    q8 = {0, 1, 2, 3, 4, 5, 8, 11, 14, 17, 20, 23}
    folder = tmp_path / "q4km"
    sizes = inkling_gguf(cache, folder, {i: "Q8_0" for i in q8})
    cfg = load_config(folder)
    assert of(cfg).gpu_expert_layers(folder) == frozenset()
    routed = memory.routed_expert_bytes(folder)
    assert routed == 24 * sizes["gate_up"] + 12 * sizes["Q8_0"] + 12 * sizes["Q5_0"]
    q8_rows = memory.gguf_stack_bytes("Q8_0", (1152, 2304, 128))
    assert q8_rows == sizes["Q8_0"] + 8 * 2304 * 128
    for offload in (0.5, 0.9):
        share = memory.expert_host_share(cfg, 1, offload)
        banks = memory.prefill_bank_bytes(folder, cfg, 1, offload)
        assert 0 <= banks - 2 * share * (sizes["gate_up"] + q8_rows + 2 * memory.BANK_PLACEHOLDER * 128) < 1 << 20
        total, host = memory.offload_split(folder, cfg, 1, offload)
        assert host == int((routed + 12 * (q8_rows - sizes["Q8_0"])) * share) > 0
        padded = routed + 12 * (q8_rows - sizes["Q8_0"])
        moved = int(padded * round(cfg.text.num_experts * offload) / cfg.text.num_experts)
        assert total == (memory.checkpoint_bytes(folder) - moved + banks
                         + memory.loop_pool_bytes(folder, cfg, 1, offload) + 24 * memory.OFFLOAD_TABLE_BYTES)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory=V100_16))
    monkeypatch.setattr(memory, "available_host_memory", lambda: 64 << 30)
    start = lambda offload: SimpleNamespace(model=str(folder), draft_model=None, expert_offload=offload, vision=True)
    for offload in (0.5, 0.9):
        engine._check_weights_fit(start(offload), [0], cfg)
    with pytest.raises(RuntimeError, match="does not fit"):
        engine._check_weights_fit(start(0.0), [0], cfg)
    monkeypatch.setattr(memory, "available_host_memory", lambda: 8 << 30)
    with pytest.raises(RuntimeError, match="experts in host memory"):
        engine._check_weights_fit(start(0.9), [0], cfg)

    mixed = tmp_path / "f16"
    sizes = inkling_gguf(cache, mixed, {7: "F16", 23: "F16", 0: "Q8_0"})
    cfg = load_config(mixed)
    assert of(cfg).gpu_expert_layers(mixed) == frozenset()
    assert memory.routed_expert_bytes(mixed) == (24 * sizes["gate_up"] + sizes["Q8_0"] + 2 * sizes["F16"]
                                                 + 21 * sizes["Q5_0"])
    share = memory.expert_host_share(cfg, 1, 0.5)
    assert 0 <= (memory.prefill_bank_bytes(mixed, cfg, 1, 0.5)
                 - 2 * share * (sizes["gate_up"] + sizes["F16"] + 2 * memory.BANK_PLACEHOLDER * 128)) < 1 << 20
    slots = memory.extra_pool_slots(128, 0.5, 3, memory.expert_pool(cfg))
    loop = (12 * sizes["gate_up"] + 11 * sizes["Q5_0"] + sizes["F16"]) * slots // 128
    assert abs(memory.loop_pool_bytes(mixed, cfg, 1, 0.5) - loop) < 1e6


def test_minicpm5_counts_its_prefill_banks(cache, tmp_path):
    """MiniCPM5's model links the prefill stage of Qwen35TextModel (moe.link_prefill_stage), so with
    --expert-offload the estimate counts its two banks: each as large as the largest layer's host arrays of each
    projection (openbmb's Q4_K_M: Q6_K down projections in some layers, Q4_K in the others), and the offload tables of
    each layer (memory.OFFLOAD_TABLE_BYTES)."""
    from seventy import gguf

    assert families.of(load_config(skeleton(MINICPM5, cache))).prefill_banks
    folder = tmp_path / "cpm"
    folder.mkdir()
    shutil.copyfile(snapshot(MINICPM5) / "config.json", folder / "config.json")
    hidden, width, experts = 2048, 768, 160
    tensors = [("token_embd.weight", (hidden, 1024), "Q4_K")]
    six = {1, 2, 5, 8}
    for i in range(1, 12):
        tensors += [(f"blk.{i}.ffn_{w}_exps.weight", (hidden, width, experts), "Q4_K") for w in ("gate", "up")]
        tensors.append((f"blk.{i}.ffn_down_exps.weight", (width, hidden, experts), "Q6_K" if i in six else "Q4_K"))
    sparse_gguf(folder / "MiniCPM5-Q4_K_M.gguf", {"general.architecture": "minicpm5_moe"}, tensors)
    cfg = load_config(folder)
    values = hidden * width * experts
    q4, q6 = (values // gguf.BLOCKS[k][0] * gguf.BLOCKS[k][1] for k in ("Q4_K", "Q6_K"))
    share = memory.expert_host_share(cfg, 1, 0.5)
    banks = memory.prefill_bank_bytes(folder, cfg, 1, 0.5)
    assert 0 <= banks - 2 * share * (2 * q4 + q6 + 3 * memory.BANK_PLACEHOLDER * cfg.text.num_experts) < 1 << 20
    total, _ = memory.offload_split(folder, cfg, 1, 0.5)
    tables = cfg.text.num_layers * memory.OFFLOAD_TABLE_BYTES
    assert total == memory.checkpoint_bytes(folder) - int(memory.routed_expert_bytes(folder) * 0.5) + banks + tables


def test_float_gguf_experts_move_at_two_bytes_a_value(tmp_path):
    """GGUF experts of a float type (openbmb's BF16 GGUF of MiniCPM5-15B-A2.5B) load as FP16 values, which
    --expert-offload moves as the experts of a BF16 checkpoint (moe.MoE._load_gguf_float): the estimate counts them
    at two bytes a value, F32 too (memory.gguf_gpu_stack_bytes), on the GPUs and in host memory, with the offload
    tables of each layer (memory.OFFLOAD_TABLE_BYTES). In a folder with float experts in one layer, the experts of
    every layer move."""
    from seventy import gguf

    hidden, width, experts = 2048, 768, 160
    values = hidden * width * experts

    def folder(name: str, kinds: dict[int, str]) -> Path:
        out = tmp_path / name
        out.mkdir()
        shutil.copyfile(snapshot(MINICPM5) / "config.json", out / "config.json")
        tensors = [("token_embd.weight", (hidden, 1024), "BF16")]
        for i, kind in kinds.items():
            tensors += [(f"blk.{i}.ffn_{w}_exps.weight", (hidden, width, experts), kind) for w in ("gate", "up")]
            tensors.append((f"blk.{i}.ffn_down_exps.weight", (width, hidden, experts), kind))
        sparse_gguf(out / f"{name}.gguf", {"general.architecture": "minicpm5_moe"}, tensors)
        return out

    assert memory.gguf_gpu_bytes([("blk.1.ffn_up_exps.weight", (hidden, width, experts), "F32")]) == (2 * values, 0)
    bf16 = folder("bf16", {i: "F32" if i == 3 else "BF16" for i in range(1, 12)})
    cfg = load_config(bf16)
    assert families.of(cfg).gpu_expert_layers(bf16) == frozenset()
    assert memory.routed_expert_bytes(bf16) == 10 * 3 * 2 * values + 3 * 4 * values
    gpu = 11 * 3 * 2 * values
    share = memory.expert_host_share(cfg, 1, 0.5)
    total, host = memory.offload_split(bf16, cfg, 1, 0.5)
    banks = memory.prefill_bank_bytes(bf16, cfg, 1, 0.5)
    tables = cfg.text.num_layers * memory.OFFLOAD_TABLE_BYTES
    assert host == int(gpu * share) and total == memory.checkpoint_bytes(bf16) - gpu // 2 + banks + tables
    assert 0 <= banks - 2 * share * (3 * 2 * values + 3 * memory.BANK_PLACEHOLDER * experts) < 1 << 20
    mixed = folder("mixed", {i: "BF16" if i == 3 else "Q4_K" for i in range(1, 12)})
    assert families.of(cfg).gpu_expert_layers(mixed) == frozenset()
    q4 = values // gguf.BLOCKS["Q4_K"][0] * gguf.BLOCKS["Q4_K"][1]
    assert memory.routed_expert_bytes(mixed) == 10 * 3 * q4 + 3 * 2 * values
    assert memory.offload_split(mixed, cfg, 1, 0.5)[1] == int((10 * 3 * q4 + 3 * 2 * values) * share)


def test_a_layer_with_one_float_expert_projection_counts_all_its_experts_in_fp16(tmp_path):
    """moe.MoE (the Qwen and MiniCPM5 families) loads a GGUF layer whose routed experts have one projection of a float
    type as FP16 stacks, its block-type projections dequantized (_load_gguf_float): the estimate counts all of that
    layer's experts at two bytes a value (Family.gguf_float_layers_whole), not the block projections at their block
    size, on the GPUs and, with --expert-offload, in the moved bytes, in host memory and in the prefill banks (the
    layer moves its FP16 stacks: moe.MoE._place_dense). A build whose routed experts are all of a float type moves
    them too: the model check, the plan and the start offer --expert-offload for it (memory.can_offload)."""
    from seventy import gguf

    hidden, width, experts = 2048, 768, 160
    values = hidden * width * experts

    def folder(name: str, kinds: dict[int, tuple[str, str]]) -> Path:
        out = tmp_path / name
        out.mkdir()
        shutil.copyfile(snapshot(MINICPM5) / "config.json", out / "config.json")
        tensors = [("token_embd.weight", (hidden, 1024), "BF16")]
        for i, (up, down) in kinds.items():
            tensors += [(f"blk.{i}.ffn_{w}_exps.weight", (hidden, width, experts), up) for w in ("gate", "up")]
            tensors.append((f"blk.{i}.ffn_down_exps.weight", (width, hidden, experts), down))
        sparse_gguf(out / f"{name}.gguf", {"general.architecture": "minicpm5_moe"}, tensors)
        return out

    q4 = values // gguf.BLOCKS["Q4_K"][0] * gguf.BLOCKS["Q4_K"][1]
    mixed = folder("mixed", {i: ("Q4_K", "BF16" if i == 3 else "Q4_K") for i in range(1, 12)})
    blocks = folder("blocks", {i: ("Q4_K", "Q4_K") for i in range(1, 12)})
    assert memory.checkpoint_bytes(mixed) - memory.checkpoint_bytes(blocks) == 3 * 2 * values - 3 * q4
    layer = [(f"blk.3.ffn_{w}_exps.weight", (hidden, width, experts), "Q4_K") for w in ("gate", "up")]
    layer.append(("blk.3.ffn_down_exps.weight", (width, hidden, experts), "BF16"))
    assert memory.gguf_gpu_bytes(layer, float_layers_whole=True)[0] == 3 * 2 * values
    assert memory.gguf_gpu_bytes(layer)[0] == 2 * q4 + 2 * values
    cfg = load_config(mixed)
    assert memory.can_offload(cfg, mixed) and memory.can_offload(cfg, blocks)
    share = memory.expert_host_share(cfg, 1, 0.5)
    moved = 10 * 3 * q4 + 3 * 2 * values
    total, host = memory.offload_split(mixed, cfg, 1, 0.5)
    banks = memory.prefill_bank_bytes(mixed, cfg, 1, 0.5)
    tables = cfg.text.num_layers * memory.OFFLOAD_TABLE_BYTES
    assert host == int(moved * share) and total == memory.checkpoint_bytes(mixed) - moved // 2 + banks + tables
    assert 0 <= banks - 2 * share * (3 * 2 * values + 3 * memory.BANK_PLACEHOLDER * experts) < 1 << 20
    floats = folder("floats", {i: ("BF16", "BF16") for i in range(1, 12)})
    assert memory.can_offload(cfg, floats)
    plan = planner.plan(Settings(model=str(floats), gpus=[0], expert_offload=0.5), fake_inventory())
    plain = planner.plan(Settings(model=str(floats), gpus=[0]), fake_inventory())
    assert plan["errors"] == [] == plain["errors"] and plan["kv_tokens"] > plain["kv_tokens"]


def test_dense_q8_has_a_probe_and_a_profile_of_its_own(cache, tmp_path, monkeypatch):
    """With --dense-q8 the plan takes the weights of a probe that ran with SEVENTY_DENSE_Q8=1 (here a fake with
    smaller layers), so its memory numbers change; a measured start keeps a profile of its own."""
    import subprocess
    import time

    cpm = str(skeleton(MINICPM5, cache))
    envs = []

    def fake_run(cmd, env, **kw):
        envs.append(env["SEVENTY_DENSE_Q8"])
        layer = (1 << 28) if env["SEVENTY_DENSE_Q8"] == "1" else (1 << 29)
        result = {"version": memory.PROBE_VERSION, "seventy": seventy.__version__, "tp": 1, "vision": 0,
                  "base": 1 << 30, "mtp": 0,
                  "layer": {"x": layer}, "experts": {"x": 0}, "experts_per_rank": 0, "count": {"x": 32}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(result) + "\n", "")

    monkeypatch.setattr(planner.subprocess, "run", fake_run)
    probes = planner.Probes(tmp_path)
    for q8 in (False, True):
        probes.run(cpm, 1, 0, ("dense q8",) if q8 else ())
        for _ in range(100):
            if not probes.running:
                break
            time.sleep(0.05)
    assert envs == ["0", "1"]
    inv = fake_inventory()
    plain = planner.plan(Settings(model=cpm, gpus=[0]), inv, planner.Profiles(tmp_path), probes)
    q8 = planner.plan(Settings(model=cpm, gpus=[0], dense_q8=True), inv, planner.Profiles(tmp_path), probes)
    assert plain["weights_source"] == q8["weights_source"] == "probe"
    assert plain["weights"] - q8["weights"] == 32 * (1 << 28) and q8["kv_tokens"] > plain["kv_tokens"]
    assert planner.profile_key(Settings(model=cpm, gpus=[0], dense_q8=True), 1) != \
        planner.profile_key(Settings(model=cpm, gpus=[0]), 1)


def kept(reserve: int) -> int:
    """A reserve that an engine start measured before the reserve kept memory.SERVE_KEEP free outside PyTorch's pool,
    as a start measures it now: the same measured parts and that term."""
    return reserve + memory.SERVE_KEEP


INKLING_RESERVES = [
    (1, "none", False, False, 2_950_880_256), (1, "none", True, False, 2_959_268_864),
    (1, "dflash2", False, False, 3_315_142_144), (1, "dflash2", True, False, 3_302_559_744),
    (1, "dflash2", True, True, 3_460_909_568), (1, "mtp", False, False, 3_273_710_592),
    (1, "mtp", True, False, 3_225_345_024),
    (2, "none", False, False, 2_958_626_304), (2, "none", True, False, 2_958_626_304),
    (2, "dflash2", False, False, 3_216_576_000), (2, "dflash2", True, False, 3_208_187_904),
    (3, "none", False, False, 2_960_723_456), (3, "dflash2", False, False, 3_193_507_328),
    (3, "dflash2", True, False, 3_183_022_080), (4, "none", False, False, 2_958_626_304),
    (4, "dflash2", False, False, 3_191_410_176), (4, "dflash2", True, False, 3_183_022_080),
    (2, "mtp", False, False, 3_224_964_608), (3, "mtp", False, False, 3_227_061_760),
    (4, "mtp", False, False, 3_222_867_456)]
"""The largest reserve that engine starts of Inkling 2 Mini measured with the default settings (8 streams, 8192
prompt tokens per step, the vision tower), by (GPUs, drafter, GGUF, experts with .scale factors): 2026-12-22 starts
of the official build and of 21 GGUF builds on V100-SXM2 32 GB (the GGUF builds with .scale factors: unsloth's
UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ3_XXS, UD-Q2_K_XL and UD-Q3_K_XL). Each value is the start's measured parts
(prompt step, vision tower, CUDA graphs and the largest image's embeddings, 48,886,272 bytes on every GPU count) with
the embeddings that a prompt step can hold (memory.pending_image_bytes): the start's reserve and 86,635,008 bytes
(8192 rows of 4,608 bytes and one more image), as an engine start with that term measured on one GPU. The rows of
the official build with DFlash2 on 4 GPUs and with its own DSpark drafter (mtp) on 2 to 4 GPUs are 2026-12-23 starts
whose CUDA graphs Engine._build measured after it gave the allocator's cached blocks back (before, the capture's own
release hid them: DSpark 0 bytes measured on 1 and 2 GPUs, DFlash2 186 instead of 246 MiB on 1). The 1-GPU rows are
2026-12-31 starts of the code whose MoE layers keep the gate and up rows and the down rows in one buffer
(moe.prompt_rows): the official build without a drafter, with DFlash2 and with its own drafter (7 drafts, 30 MiB above
the default 2), unsloth's UD-IQ4_XS without a drafter, with DFlash2 and with its own drafter, and unsloth's UD-IQ1_S
(.scale factors) with DFlash2. Each is the start's reserve with the allocator margin (memory.fragmentation_term: 512
MiB or a tenth of the activations) in place of the measured term that the start held (its code reserved the memory
that its profile run mapped beyond the allocations), less memory.SERVE_KEEP (the term that kept() adds)."""


@pytest.mark.parametrize("tp, drafter, gguf, scaled, measured", INKLING_RESERVES)
def test_the_inkling_estimate_holds_every_measured_reserve(tp, drafter, gguf, scaled, measured):
    """Before a first start, Inkling's activation reserve (memory.activation_estimate with Inkling2Family's peaks and
    graphs) holds what every start measured: never less, and at most 0.07 GiB more (one GPU with DFlash2: 0.068 GiB,
    of which 0.035 GiB are the five captured layers that it counts for the four that DFlash2 reads). With its own
    DSpark drafter (MTP: the graphs of that drafter kind, Inkling2Family.graph_bytes) at most 0.26 GiB more (the 2.1.0
    start of unsloth's UD-Q4_K_XL measured its graphs before the fix of Engine._build). The MoE layer's buffers have
    no rows for the slots' padding (the profile with spread tokens measured the same 65,536 pairs on one GPU as one
    token repeated). Before, the estimate was the same on every GPU count (0.27 to 0.36 GiB more on 2 to 4 GPUs),
    0.17 to 0.25 GiB below the starts of the builds with .scale factors on one GPU, and then counted 0.12 GiB of slot
    padding on one GPU."""
    facts = models.catalog_facts()
    cfg = models.parse_config(facts["configs"]["thinkingmachines/Inkling-2-Mini"])
    estimate = memory.activation_estimate(cfg, tp, 8192, dflash2=drafter != "none", gguf=gguf, scaled=scaled,
                                          drafter="DSpark" if drafter == "mtp" else None)
    slack = 0.26 if drafter == "mtp" else 0.07
    measured = kept(measured)
    assert measured <= estimate <= measured + slack * 2**30, (estimate - measured) / 2**20


def test_the_reserve_holds_the_image_embeddings_that_a_prompt_step_holds():
    """A prompt step holds the embeddings of every image that its rows reach (memory.pending_image_bytes): the prefill
    budget and two of the largest images, one that began in the step before and one that goes on in the next. Inkling
    2 Mini with DFlash2 on one GPU (tests/test_reserve_margin.py, 2026-12-23): the profile measured a prompt step of
    2,580,898,816 bytes and 48,886,272 bytes of embeddings for the largest image (2 x hidden x its tokens); the steps
    of the mixed load allocated up to 2,642,250,240 bytes, 12,465,152 bytes more than the two together."""
    cfg = models.parse_config(models.catalog_facts()["configs"][INKLING])
    tokens = families.of(cfg).largest_image(cfg, None)[1]
    row = 2 * cfg.text.hidden_size
    assert row * tokens == 48_886_272
    held, waiting = memory.pending_image_bytes(row, tokens, 8192)
    assert 2_580_898_816 + row * tokens < 2_642_250_240 <= 2_580_898_816 + held
    assert waiting == held - row * tokens


INKLING_GRAPHS = [("DFlash2", 1, 257_949_696), ("DFlash2", 2, 159_383_552), ("DFlash2", 4, 134_217_728),
                  ("DSpark", 1, 234_881_024), ("DSpark", 2, 167_772_160), ("DSpark", 3, 169_869_312),
                  ("DSpark", 4, 165_675_008)]
"""The CUDA graphs (graphs_measured) of `seventy engine` starts of the official Inkling 2 Mini with 8 streams and its
DFlash2 drafter, or its own DSpark drafter (--draft-model mtp: 7 drafts on one GPU, 2 on more), with Engine._build
giving the allocator's cached blocks back before it measures (2026-12-23)."""


@pytest.mark.parametrize("drafter, tp, measured", INKLING_GRAPHS)
def test_the_inkling_graph_estimate_takes_the_drafter_kind(drafter, tp, measured, tmp_path):
    """Inkling2Family.graph_bytes holds the CUDA graphs that starts measured with each kind of drafter, at most
    64 MiB more: the DSpark drafter's graphs take more than DFlash2's on 2 to 4 GPUs. Before, the estimate took
    DFlash2's for both (154, 135 and 125 MiB on 2, 3 and 4 GPUs). The planner gives the kind: the drafter
    checkpoint's method, or DSpark for Inkling's own drafter in mtp.safetensors."""
    facts = models.catalog_facts()["configs"]
    cfg = models.parse_config(facts[INKLING])
    got = families.of(cfg).graph_bytes(cfg, tp, True, drafter)
    assert measured <= got <= measured + (64 << 20), (got - measured) / 2**20
    (tmp_path / "config.json").write_text(json.dumps(facts[INKLING]))
    own = Settings(model=str(tmp_path), gpus=list(range(tp)), draft_model="mtp")
    assert planner.drafter_kind(own, cfg, None) == "DSpark"
    shape = memory.DrafterShape.from_config(facts["incoai/Inkling-2-Mini-DFlash2"])
    assert planner.drafter_kind(Settings(model=str(tmp_path), gpus=[0]), cfg, shape) == "DFlash2"


INKLING_TOWER_PEAKS = [(1, 653_425_664, 653_425_664), (2, 492_778_496, 526_332_928), (3, 437_134_336, 490_242_048),
                       (4, 386_993_152, 424_741_888)]
"""(GPUs, default mode, row-invariant mode): the largest-image peak (Engine._vision_peak: the 4120 x 4120 probe,
42,436 patches) of Inkling 2 Mini's vision tower on 1 to 4 V100s (2026-12-24): the tower code on random weights of
the real shapes on the engine's allocator, measured as Engine._vision_peak measures it. The default mode's NCCL
all-reduce sums in place; the row-invariant mode's ordered all-reduce holds its temporaries. With this method the
code before the last patch band was freed (and the ordered all-reduce in both modes) gave 657,393,152, 530,300,416,
494,209,536 and 428,709,376 bytes, the peaks of `seventy engine` starts with DFlash2 on 1, 2 and 4 GPUs to the
byte."""


@pytest.mark.parametrize("tp, default, row_invariant", INKLING_TOWER_PEAKS)
def test_the_inkling_tower_peak_is_counted_from_its_tensors(monkeypatch, tp, default, row_invariant):
    """Before a first start, the image term of Inkling's reserve counts the tensors of its vision tower at the peak
    in whole allocation blocks (Inkling2Family.vision_peak_bytes), with the all-reduce's temporaries of the mode on
    more than one GPU (families.all_reduce_bytes): the measured peak to the byte in both modes."""
    from seventy.ops import kernels

    cfg = models.parse_config(models.catalog_facts()["configs"]["thinkingmachines/Inkling-2-Mini"])
    for mode, measured in ((False, default), (True, row_invariant)):
        monkeypatch.setattr(kernels, "ROW_INVARIANT", mode)
        assert families.of(cfg).vision_peak_bytes(cfg, None, tp) == measured, mode


def test_the_plan_takes_the_tower_peak_of_the_mode_that_repeatable_replies_set(monkeypatch):
    """The plan's reserve before a first start (planner.estimated_reserve) counts the vision tower's all-reduce of the
    mode that the settings start: with Repeatable replies the row-invariant mode's temporaries, without them none,
    whatever mode the panel's own process has (kernels.ROW_INVARIANT); Inkling 2 Mini on 2 GPUs: the measured peaks
    526,332,928 and 492,778,496 bytes. The catalog's default settings count the default mode."""
    from seventy.ops import kernels

    cfg = models.parse_config(models.catalog_facts()["configs"]["thinkingmachines/Inkling-2-Mini"])
    family = families.of(cfg)
    seen = []
    plain = type(family).vision_peak_bytes

    def peak(self, c, pixels, tp=1, row_invariant=None):
        """vision_peak_bytes, recorded."""
        seen.append(plain(self, c, pixels, tp, row_invariant))
        return seen[-1]

    monkeypatch.setattr(type(family), "vision_peak_bytes", peak)
    for process_mode in (False, True):
        monkeypatch.setattr(kernels, "ROW_INVARIANT", process_mode)
        for repeatable, measured in ((True, 526_332_928), (False, 492_778_496)):
            seen.clear()
            planner.estimated_reserve(Settings(model="/m", gpus=[0, 1], repeatable=repeatable), cfg, 2, None)
            assert seen == [measured], (process_mode, repeatable)
        seen.clear()
        memory.activation_estimate(cfg, 2, repeatable=Settings(model="/m", gpus=[0, 1]).repeatable)
        assert seen == [492_778_496], process_mode


def test_inkling_gguf_experts_with_scale_factors_are_found(tmp_path):
    """Inkling2Family.gguf_scaled_experts: a GGUF folder whose gate and up experts in GGUF blocks have a .scale tensor
    (unsloth's low-bit files) is scaled; NVFP4 experts take their .scale as alpha and are not; a safetensors folder
    is not."""
    from test_gguf import write_gguf

    from seventy import gguf

    family = families.of(models.parse_config(models.catalog_facts()["configs"]["thinkingmachines/Inkling-2-Mini"]))

    def folder(name: str, kind: str, scale: bool) -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text("{}")
        values, size = gguf.BLOCKS[kind]
        tensors = [("blk.0.ffn_gate_up_exps.weight", (256, 4, 2), kind, bytes(8 * 256 // values * size))]
        if scale:
            tensors.append(("blk.0.ffn_gate_up_exps.scale", (2,), "F32", bytes(8)))
        write_gguf(d / "m.gguf", {"general.architecture": "inkling2_loop"}, tensors)
        return d

    assert family.gguf_scaled_experts(folder("iq2", "IQ2_XXS", True))
    assert not family.gguf_scaled_experts(folder("q4", "Q4_K", False))
    assert not family.gguf_scaled_experts(folder("nv", "NVFP4", True))
    assert not family.gguf_scaled_experts(tmp_path)


MINICPM5_RESERVES = [
    ("openbmb/MiniCPM5-15B-A2.5B", 1, "dspark", False, 1_336_323_072),
    ("openbmb/MiniCPM5-15B-A2.5B", 2, "dspark", False, 1_286_319_104),
    ("openbmb/MiniCPM5-15B-A2.5B", 3, "dspark", False, 1_247_652_864),
    ("openbmb/MiniCPM5-15B-A2.5B", 4, "dspark", False, 1_245_787_136),
    ("openbmb/MiniCPM5-15B-A2.5B", 2, "none", False, 1_005_530_112),
    ("openbmb/MiniCPM5-15B-A2.5B", 3, "none", False, 1_005_100_032),
    ("openbmb/MiniCPM5-15B-A2.5B", 4, "none", False, 1_002_524_672),
    ("openbmb/MiniCPM5-15B-A2.5B", 1, "dspark", True, 2_418_481_664),
    ("openbmb/MiniCPM5-15B-A2.5B", 1, "none", True, 2_057_626_112),
    ("openbmb/MiniCPM5-15B-A2.5B", 2, "dspark", True, 1_864_244_224),
    ("openbmb/MiniCPM5-2B", 1, "dspark", False, 1_288_088_576),
    ("openbmb/MiniCPM5-2B", 1, "dspark", True, 1_332_128_256),
    ("openbmb/MiniCPM5-1B", 1, "none", False, 923_184_128), ("openbmb/MiniCPM5-1B", 1, "none", True, 923_184_128)]
"""The largest reserve that engine starts of MiniCPM5 measured with the default settings (8 streams, 8192 prompt
tokens per step), by (model, GPUs, drafter, GGUF): 2026-12-22 starts of the BF16 checkpoints and of 14 GGUF builds
(Q4_K_M, Q8_0, IQ2_S and others) on V100-SXM2 32 GB and 16 GB. The GGUF rows of MiniCPM5-15B-A2.5B are 2026-12-31
starts of Q4_K_M on V100-SXM2 32 GB (the code with moe.prompt_rows): the start's reserve with the allocator margin
(memory.fragmentation_term) in place of the measured term that it held, less memory.SERVE_KEEP (as the
INKLING_RESERVES rows)."""


@pytest.mark.parametrize("config, tp, drafter, gguf, measured", MINICPM5_RESERVES)
def test_the_minicpm5_estimate_holds_every_measured_reserve(config, tp, drafter, gguf, measured):
    """Before a first start, MiniCPM5's activation reserve (MiniCPM5Family's peaks and graphs) holds what every start
    measured: never less, and at most 0.04 GiB more, except the 2B model, whose graphs are smaller than the 15B
    model's (up to 0.11 GiB more). GGUF experts count the pairs of the GPU only (their buffers have no rows for the
    slots' padding; the profile with spread tokens measured the same 131,072 pairs as one token repeated) and the
    measured share of the pairs on the fullest of two GPUs (0.014 GiB more). Before, the BF16 15B model was 0.09 GiB
    below on one GPU and 0.04 on two, the 2B model up to 0.09 below, the estimate's CUDA graphs were 256 MiB for
    each, and the GGUF builds counted 0.11 GiB of padding on one GPU."""
    cfg = models.parse_config(models.catalog_facts()["configs"][config])
    estimate = memory.activation_estimate(cfg, tp, 8192, dflash2=drafter != "none", gguf=gguf)
    slack = 0.11 if config.endswith("2B") else 0.04
    measured = kept(measured)
    assert measured <= estimate <= measured + slack * 2**30, (estimate - measured) / 2**20


@pytest.mark.parametrize("tp, gguf, measured, pinned", [
    (1, True, 2_418_481_664, 2_443_706_368), (2, True, 1_864_244_224, 1_923_187_712),
    (3, True, 1_637_751_808, 1_751_920_298), (4, True, 1_595_808_768, 1_666_286_592),
    (1, False, 1_336_323_072, 1_386_217_472), (2, False, 1_286_319_104, 1_325_400_064),
    (3, False, 1_247_652_864, 1_305_127_594), (4, False, 1_245_787_136, 1_294_991_360)])
def test_the_minicpm5_estimate_holds_its_measured_reserve(tp, gguf, measured, pinned):
    """Before a first start, MiniCPM5-15B-A2.5B's activation reserve with the DSpark drafter is the pinned value (the
    planner's estimate, in bytes) and holds what the engine measured, at most 0.3 GiB more: GGUF Q4_K_M on V100-SXM2
    32 GB (2026-12-31 starts on 1 to 4 GPUs, in the form of the MINICPM5_RESERVES rows), BF16 on V100-SXM2 32 GB (the
    largest reserve of the 2026-12-22 starts with DSpark on each GPU count, 16 GB starts included). The pinned values
    grew by memory.SERVE_KEEP (23,068,672 bytes) when the reserve began to keep it free outside PyTorch's pool; the
    measured reserves are those of starts before it (kept)."""
    cfg = models.parse_config(models.catalog_facts()["configs"][MINICPM5])
    reserve = memory.activation_estimate(cfg, tp, 8192, dflash2=True, gguf=gguf)
    assert reserve == pinned
    measured = kept(measured)
    assert measured <= pinned <= measured + 0.3 * 2**30


QWEN4_EXP_STARTS = [
    ("qwen4-35b-a3b-nvfp4", "DFlash2", False, 1, 1_549_244_928, kept(2_486_671_872)),
    ("qwen4-35b-a3b-nvfp4", "DFlash2", False, 2, 1_448_650_752, 2_306_840_576),
    ("qwen4-35b-a3b-nvfp4", "DFlash2", False, 3, 1_349_347_840, 2_186_566_144),
    ("qwen4-35b-a3b-nvfp4", "DFlash2", False, 4, 1_297_557_504, 2_113_804_288),
    ("qwen4-35b-a3b", "MTP", True, 1, 1_551_363_072, kept(2_395_073_024)),
    ("qwen4-35b-a3b", "MTP", True, 2, 1_448_651_264, 2_252_482_560),
    ("qwen4-35b-a3b", "MTP", True, 3, 1_349_348_352, 2_151_082_496),
    ("qwen4-35b-a3b", "MTP", True, 4, 1_297_558_016, 2_099_292_160),
]
"""Starts of Qwen4-35B-A3B with the default settings on V100-SXM2 32 GB: (catalog key, drafter, GGUF, GPUs, the prompt
step that the engine measured: activations_prompt, its reserve): RadixArk's NVFP4 build with its DFlash2 drafter and
unsloth's UD-Q4_K_XL with the MTP layer in its own file. On 2 to 4 GPUs starts of the 2.1.0 code (2026-12-24 and
2026-12-25); on one GPU the NVFP4 start of 2026-12-21, whose reserve took the CUDA graphs in full (the 2.1.0 starts on
one GPU measured the graphs less the step's captured tensors that the model kept until the next step, 155 to 173 MiB,
which Qwen4ExpTextModel.forward no longer keeps), and the UD-Q4_K_XL start of 2026-12-31 (the code with
moe.prompt_rows; its reserve in the form of the INKLING_RESERVES rows)."""


@pytest.mark.parametrize("key, drafter, gguf, tp, prompt, reserve", QWEN4_EXP_STARTS)
def test_the_qwen4_estimate_holds_its_measured_reserve(key, drafter, gguf, tp, prompt, reserve):
    """Before a first start, the activation reserve of Qwen4-35B-A3B holds what engine starts measured, and at most 0.1
    GiB more. On one GPU RadixArk's NVFP4 build with its DFlash2 drafter peaks in the first Gated DeltaNet layer
    (Family.layer_peak_bytes, the allocations at the peak and the block tables: 1,551,342,080 bytes; this count 2.7
    MB more), and so does unsloth's UD-Q4_K_XL build with the MTP layer (1,551,363,072 bytes): its MTP layer's GGUF
    experts keep the down rows over the gate and up rows in one buffer (memory.moe_gguf_pair_bytes: 512 + 64 MiB;
    moe.prompt_rows), and the MTP pass (qwen.exp_mtp_pass_bytes) takes less (before moe.prompt_rows the MTP layer's
    experts took 512 + 128 + 64 MiB and the step 1.73 GiB there); on 2 to 4 GPUs both peak in the n-gram
    embedding layer (qwen.ple_layer_peak_bytes, the allocations at the peak of rank 0 on 2, 3 and 4 GPUs: this count
    is above them by the small buffers it counts, at most rows x STEP_ROW_BYTES and the block tables), the MTP
    layer's pass with UD-Q4_K_XL (qwen.exp_mtp_pass_bytes) taking less. Before, the estimate on 2 to 4 GPUs was 0.20
    to 0.35 GiB above these starts: it counted the n-gram embedding layer's FP32 gate path, which the fused FP16
    kernels replaced, and the shared terms with the GGUF pair buffers. With experts in host memory, 16 expert cache
    slots per layer (Family.expert_pool): both builds decoded 5 to 21 % faster than with 8 at 0.5 on one GPU, with
    the same tokens."""
    from seventy.families import qwen

    facts = models.catalog_facts()
    cfg = models.parse_config(facts["configs"][facts["entries"][key]["config"]])
    assert memory.expert_pool(cfg) == 16
    family = families.of(cfg)
    peak = family.layer_peak_bytes(cfg, 8192, tp, drafter == "DFlash2", gguf)
    if drafter == "MTP":
        assert family.mtp_pass_bytes(cfg, 8192, tp, gguf) <= peak
    small = 8192 * qwen.STEP_ROW_BYTES + memory.table_bytes(memory.AUTO_STREAMS, cfg.text.max_context, 16)
    assert prompt <= peak <= prompt + small
    if gguf:
        assert memory.moe_gguf_pair_bytes(cfg, 8192, 1) == (512 + 64) << 20
    estimate = memory.activation_estimate(cfg, tp, 8192, dflash2=drafter == "DFlash2", gguf=gguf, drafter=drafter)
    assert reserve <= estimate <= reserve + 0.1 * 2**30


FLASH_NEXT_MTP_STARTS = [
    ("nvidia/Qwen3.8-Flash-Next-FP4-Local", False, 2, 1_807_788_032, 2_672_470_016),
    ("nvidia/Qwen3.8-Flash-Next-FP4-Local", False, 3, 1_683_675_648, 2_525_288_960),
    ("nvidia/Qwen3.8-Flash-Next-FP4-Local", False, 4, 1_618_946_048, 2_441_684_992),
    ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", True, 3, 1_683_676_160, 2_535_774_720),
    ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", True, 4, 1_618_946_560, 2_452_170_752),
    ("AtomicChat/Qwen3.8-Flash-Next-GGUF", True, 4, 1_618_946_048, 2_460_558_848),
    ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", True, 2, 1_807_788_544, 2_678_720_512),
    ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", True, 3, 1_683_676_160, 2_535_733_760),
    ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", True, 4, 1_618_946_560, 2_450_032_640),
]
"""Starts of Qwen3.8 Flash-Next builds with the MTP drafter on V100-SXM2 32 GB (the default settings; FP4-Local on 2
GPUs with 40 % of the experts in host memory, the catalog's row): (build, GGUF, GPUs, the prompt step that the engine
measured: activations_prompt, its reserve). FP4-Local, ISTA-DASLab's GSQ-RCO and AtomicChat's build: 2026-12-31 starts
of the code with moe.prompt_rows, the reserve with the allocator margin (memory.fragmentation_term) in place of the
measured term that the start held (as the INKLING_RESERVES rows, memory.SERVE_KEEP included); the Coder: starts of
the 2.1.0 code (2026-12-24 and 2026-12-25)."""


@pytest.mark.parametrize("build, gguf, tp, prompt, reserve", FLASH_NEXT_MTP_STARTS)
def test_the_flash_next_estimate_holds_its_measured_reserve(build, gguf, tp, prompt, reserve):
    """Before a first start, the activation reserve of Flash-Next with its MTP layer holds what engine starts measured,
    and at most 0.12 GiB more. The prompt step peaks in the n-gram embedding layer (qwen.ple_layer_peak_bytes) or in
    the MTP layer's pass (qwen.exp_mtp_pass_bytes), whose mixture of experts takes the (token, expert) pairs of the
    profile's token on the fullest GPU: the count takes the share of the build that put the most pairs on one GPU
    (FP4-Local: its steps are this count less at most 0.8 MB), and the builds whose token puts fewer pairs on one GPU
    keep the difference free: at most 0.12 GiB (the Coder on 3 GPUs). Before, the estimate counted the n-gram layer's
    FP32 gate path and no MTP pass: 0.29 to 0.39 GiB above the Coder's starts and 0.09 GiB below FP4-Local's on 3
    GPUs."""
    facts = models.catalog_facts()
    cfg = models.parse_config(facts["configs"][facts["entries"]["flash-next"]["config"]])
    family = families.of(cfg)
    step = max(family.layer_peak_bytes(cfg, 8192, tp, False, gguf), family.mtp_pass_bytes(cfg, 8192, tp, gguf))
    assert prompt <= step
    estimate = memory.activation_estimate(cfg, tp, 8192, gguf=gguf, drafter="MTP")
    assert reserve <= estimate <= reserve + 0.12 * 2**30


QWEN27_PROMPT_STEPS = [(1, True, 1_968_556_032), (2, True, 1_320_237_056), (3, True, 1_158_163_456),
                       (4, True, 1_071_437_312), (1, False, 1_549_125_632), (4, False, 652_072_448)]
"""(GPUs, DFlash2 drafter, the prompt step that the engine measured: activations_prompt) of Qwen3.8 27B QUASAR NVFP4
starts of the 2.1.0 code at 8192 rows: with incoai's DFlash2 drafter on 1 to 4 GPUs (2026-12-25), without a drafter
on one GPU and with the MTP layer on 4 (2026-12-24). The allocations at the peaks (rank 0) were the last Gated DeltaNet
layer's on 1 to 3 GPUs and an MLP's on 4."""


@pytest.mark.parametrize("tp, dflash2, measured", QWEN27_PROMPT_STEPS)
def test_the_qwen27_prompt_step_is_counted_from_its_layers(tp, dflash2, measured):
    """Before a first start, the prompt step of Qwen3.8 27B (Gated DeltaNet layers without hyper-connections) is
    QwenFamily.layer_peak_bytes (qwen.hybrid_layer_peak_bytes): with the vision tower, as the starts ran (its profile
    makes cuBLAS's workspace before the step), at least the measured prompt step and at most the small buffers that
    it counts more (HYBRID_ROW_BYTES a row: the most that a measured peak held); without the tower, cuBLAS's
    workspace more; its least (the high end of a plan's range) at most the measured step. It sets the prompt term of
    memory.activation_estimate. Before, the count also had 5 MiB of small buffers (STEP_ROW_BYTES a row) and the
    workspace with the tower: 12.9 MB above the measured steps on every GPU count, which lowered the first plan of
    test_panel.py::test_plan_for_the_real_checkpoint by 1,552 KV tokens. Before that, the estimate counted only the
    shared terms (1.05 GB with DFlash2 on every GPU count): 0.92 GB short on one GPU."""
    from seventy.families import CUBLAS_WORKSPACE, qwen

    facts = models.catalog_facts()
    cfg = models.parse_config(facts["configs"][facts["entries"]["27b"]["config"]])
    family = families.of(cfg)
    peak = family.layer_peak_bytes(cfg, 8192, tp, dflash2, tower=True)
    assert measured <= peak <= measured + 8192 * qwen.HYBRID_ROW_BYTES
    assert family.layer_peak_bytes(cfg, 8192, tp, dflash2, tower=True, least=True) <= measured
    assert family.layer_peak_bytes(cfg, 8192, tp, dflash2) == peak + CUBLAS_WORKSPACE
    estimate = memory.activation_estimate(cfg, tp, 8192, dflash2=dflash2, drafter="DFlash2" if dflash2 else "MTP")
    graphs = families.of(cfg).graph_bytes(cfg, tp, dflash2, "DFlash2" if dflash2 else "MTP")
    image_rows = families.of(cfg).largest_image(cfg, None)[1]
    held = memory.pending_image_bytes(2 * cfg.text.hidden_size, image_rows, 8192)[0]
    assert estimate == peak + held + graphs + memory.fragmentation_term(peak + held) + memory.SERVE_KEEP


QWEN27_DECODE_GRAPHS = [(1, 42_807_296), (4, 42_844_160)]
"""(GPUs, graphs_measured) of Qwen3.8 27B QUASAR NVFP4 starts without a drafter, 8 streams, context 262,144: seventy
2.1.0 on one GPU (2026-12-24) and the code after 2.1.1 on four (2026-12-29)."""


@pytest.mark.parametrize("tp, measured", QWEN27_DECODE_GRAPHS)
def test_the_qwen27_decode_graphs_are_their_logits_and_block_tables(tp, measured):
    """Without a drafter, the CUDA graphs of Qwen3.8 27B NVFP4 are those of plain decode steps
    (QwenFamily.graph_bytes): the FP32 logits over the whole vocabulary of every bucket (1 to 8 streams: 36 rows,
    gathered, so the same on every GPU count) with their block tables (memory.decode_graph_bytes), and
    DECODE_GRAPH_REST: at least the measured graphs and at most 2 MiB (one allocator page) more; the least (the high
    end of a plan's range) at most the measured graphs. More streams take more buckets. With the MTP layer (its
    speculative graphs) the rule of the other drafters stays. Before, every start without a
    capturing drafter took 64 MiB plus 64 MiB over the GPU count (fitted to the MTP layer's graphs): 80 MiB on four
    GPUs, 37 MiB above the measured graphs. The catalog's configuration leaves out the checkpoint's
    quantization_config (compressed-tensors NVFP4), which the rule reads (cfg.quant); with 16-bit weights the rule of
    the other drafters stays."""
    import dataclasses

    from seventy.config import QuantConfig
    from seventy.families import qwen

    facts = models.catalog_facts()
    bf16 = models.parse_config(facts["configs"][facts["entries"]["27b"]["config"]])
    cfg = dataclasses.replace(bf16, quant=QuantConfig(method="nvfp4", group_size=16))
    family = families.of(cfg)
    assert family.graph_bytes(bf16, tp, False, None) == family.graph_bytes(cfg, tp, False, "MTP")
    got = family.graph_bytes(cfg, tp, False, None)
    assert measured <= got <= measured + (2 << 20)
    assert family.graph_bytes(cfg, tp, False, None, least=True) <= measured
    assert got == memory.decode_graph_bytes(cfg.text.vocab_size, None, 262_144) + qwen.DECODE_GRAPH_REST
    assert memory.decode_graph_bytes(cfg.text.vocab_size, 8, 262_144) == 36 * (248_320 * 4 + 16_384 * 4)
    assert family.graph_bytes(cfg, tp, False, None, streams=16) > got
    assert family.graph_bytes(cfg, tp, False, "MTP") == qwen.QwenFamily.graph_reserve // 4 + (128 << 20) // (2 * tp)


@pytest.mark.parametrize("key, slots", [("qwen4-35b-a3b-nvfp4", 16), ("qwen4-35b-a3b", 16),
                                        ("flash-next", 16), ("flash-next-coder", 16)])
def test_qwen_models_keep_the_expert_slots_that_were_measured(key, slots, monkeypatch):
    """With experts in host memory, the Qwen mixture-of-experts models keep 16 GPU slots per layer
    (QwenFamily.expert_pool): Qwen4-35B-A3B on one GPU with --expert-offload 0.5 decoded 37.5 / 43.8 / 52.3 tok/s at
    1 / 4 / 8 streams with 8 slots and 44.3 / 53.1 / 59.8 with 16 (RadixArk's NVFP4; unsloth's UD-Q4_K_XL 38.6 / 37.3
    / 44.0 and 43.2 / 40.9 / 46.1); Flash-Next FP4-Local on 4 GPUs with --expert-offload 0.5 decoded 51.4 / 74.3 /
    86.4 tok/s at 1 / 4 / 8 streams with 8 slots and 56.7 / 88.8 / 107.9 with 16 (2 runs in each start, the same
    greedy replies); its Coder build has the same router (top 10 of 512)."""
    monkeypatch.delenv("SEVENTY_EXPERT_POOL", raising=False)
    facts = models.catalog_facts()
    cfg = models.parse_config(facts["configs"][facts["entries"][key]["config"]])
    assert memory.expert_pool(cfg) == slots


@pytest.mark.parametrize("tp, gguf, reserve", [(1, False, 2_501_618_176), (1, True, 2_628_211_200),
                                               (2, False, 2_438_700_544)])
def test_the_nano_estimate_holds_its_measured_reserve_with_experts_in_host_memory(tp, gguf, reserve):
    """Before a first start, Mistral 5 Nano's activation reserve with its MTP layer (drafter "MTP") and the
    sparse-attention selection workspace of the model's context (NemoChonkFamily.workspace_bytes, which the plan counts
    in the overhead) hold what engine starts with a share of the experts in host memory measured, and at most 0.2 GiB
    more: the official checkpoint on one GPU (0.8 in host memory) and on two (0.25), unsloth's UD-IQ2_XXS on one GPU
    (0.25: the prompt step peaks in a dense layer's FP32 squared-ReLU temporaries, 1.46 GiB). These starts measured
    the workspace (304.5 MiB at 1,048,576 tokens) in their CUDA graphs, since their graphs' warm-up made it; the
    engine's reserve now leaves it out (it stays allocated). Before, the estimate was 2.30 GiB for each."""
    cfg = models.parse_config(models.catalog_facts()["configs"][NANO])
    workspace = families.of(cfg).workspace_bytes(cfg, cfg.text.max_context, tp)
    estimate = memory.activation_estimate(cfg, tp, 8192, gguf=gguf, drafter="MTP")
    reserve = kept(reserve)
    assert reserve <= estimate + workspace <= reserve + 0.2 * 2**30


NANO_TOWER_PEAKS = [(1, 471_633_920, 471_633_920), (2, 349_483_520, 349_483_520), (3, 307_636_736, 352_328_704),
                    (4, 282_567_168, 299_295_232)]
"""(GPUs, default mode, row-invariant mode): the largest-image peak (Engine._vision_peak: 1540 x 1540 pixels, 12,100
patches) of Mistral 5 Nano's FP16 vision tower on 1 to 4 V100s (2026-12-24): the tower code on random weights of the
real shapes on the engine's allocator, measured as Engine._vision_peak measures it, the same for every build,
drafter and expert share. The default mode's NCCL all-reduce sums in place; the row-invariant mode's ordered
all-reduce holds its temporaries. With this method the code that kept the last q, k, v chunk gave 519,655,424 and
373,494,272 bytes on 1 and 2 GPUs, the peaks of `seventy engine` starts to the byte."""


@pytest.mark.parametrize("tp, default, row_invariant", NANO_TOWER_PEAKS)
def test_the_nano_tower_peak_is_counted_from_its_tensors(monkeypatch, tp, default, row_invariant):
    """Before a first start, the image term of Nano's reserve counts the tensors of the Pixtral tower at its peak in
    whole allocation blocks (NemoChonkFamily.vision_peak_bytes), with the all-reduce's temporaries of the mode on
    more than one GPU (families.all_reduce_bytes): the measured peak to the byte in both modes."""
    from seventy.ops import kernels

    cfg = models.parse_config(models.catalog_facts()["configs"][NANO])
    family = families.of(cfg)
    pixels, tokens = family.largest_image(cfg, None)
    assert (pixels, tokens) == (1540 * 1540, 55 * 55 + 54)
    for mode, measured in ((False, default), (True, row_invariant)):
        monkeypatch.setattr(kernels, "ROW_INVARIANT", mode)
        assert family.vision_peak_bytes(cfg, None, tp) == measured, mode


def test_the_nano_image_term_binds_at_a_small_prefill_budget():
    """With a small prefill budget, the largest image is the reserve's largest activation: the estimate keeps the
    tower's peak on one GPU (471,633,920 bytes measured) with the embeddings that can wait meanwhile
    (memory.pending_image_bytes), its CUDA graphs, the allocator margin (memory.fragmentation_term) and the memory
    kept outside PyTorch's pool."""
    cfg = models.parse_config(models.catalog_facts()["configs"][NANO])
    family = families.of(cfg)
    graphs = family.graph_bytes(cfg, 1, False)
    waiting = memory.pending_image_bytes(2 * cfg.text.hidden_size, family.largest_image(cfg, None)[1], 1024)[1]
    assert memory.activation_estimate(cfg, 1, 1024) == (471_633_920 + waiting + graphs + memory.FRAGMENTATION_FLOOR
                                                        + memory.SERVE_KEEP)


@pytest.mark.parametrize("limit", [None, 4_000_000, 1_000_000, 250_000, 500])
def test_the_nano_largest_image_is_the_engine_probe(limit):
    """NemoChonkFamily.largest_image gives the pixels of the engine's probe image (vision_probes: the largest token
    grid of multimodal.PixtralSettings, in whole tokens of 28 x 28 pixels) and its tokens with the [IMG_BREAK] token
    after each row but the last (model.pixtral.PixtralTower.span_tokens)."""
    cfg = models.parse_config(models.catalog_facts()["configs"][NANO])
    family = families.of(cfg)
    probes, largest = family.vision_probes(cfg, None, limit)
    rows, cols = probes[0].shape[0] // 28, probes[0].shape[1] // 28
    assert family.largest_image(cfg, limit) == (largest, rows * cols + rows - 1)


def test_the_vision_chunk_of_the_estimates_is_the_towers():
    """families.VISION_CHUNK, which the estimates count, is the rows per chunk of the vision towers."""
    from seventy.model.vision import CHUNK

    assert families.VISION_CHUNK == CHUNK


def test_nano_vision_tensors_count_in_the_estimate(cache):
    """Nano's vision tower (3 GiB) is loaded: the GPU estimate keeps it; --no-vision leaves its bytes out."""
    nano = skeleton(NANO, cache)
    cfg = load_config(nano)
    assert cfg.vision is not None and memory.unloaded_bytes(cfg, nano) == 0
    assert 2.9 * 2**30 < memory.vision_bytes(nano, families.of(cfg).vision_prefixes) < 3.2 * 2**30


class FakeHub:
    """HfApi and HfFileSystem for check_remote: a repository's files (name -> bytes); nothing written anywhere."""

    def __init__(self, files: dict):
        self.files = files

    def api(self, **kw):
        files = self.files

        class Api:
            def model_info(self, repo, revision=None, files_metadata=False):
                sib = [type("S", (), {"rfilename": k, "size": len(v)})() for k, v in files.items()]
                return type("I", (), {"siblings": sib})()
        return Api()

    def fs(self, **kw):
        import io

        files = self.files

        class Fs:
            def read_text(self, path):
                return files[path.split("/", 2)[2]].decode()

            def open(self, path, mode="rb", block_size=0):
                return io.BytesIO(files[path.split("/", 2)[2]])
        return Fs()


def test_check_remote_reads_a_mistral_format_repository(monkeypatch, tmp_path):
    """A repository in Mistral's format (params.json, consolidated index, tekken.json, no config.json) is checked
    before its download from those files: a target with its MTP layer; nothing is written to the cache."""
    import huggingface_hub

    params = (snapshot(NANO) / "params.json").read_bytes()
    index = {"weight_map": {"layers.0.attention.wq.weight": "consolidated-00001-of-00001.safetensors",
                            "mtp_layers.0.attention.wq.weight": "consolidated-00001-of-00001.safetensors"}}
    hub = FakeHub({"params.json": params, "tekken.json": b"{}", "README.md": b"",
                   "consolidated.safetensors.index.json": json.dumps(index).encode(),
                   "consolidated-00001-of-00001.safetensors": b"x" * 100})
    monkeypatch.setattr(huggingface_hub, "HfApi", hub.api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", hub.fs)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    info = models.check_remote(NANO)
    assert info.ok and info.kind == "target" and info.details["family"] == "nemochonk", info.reasons
    assert info.details["mtp"] is True and info.size == 100
    no_tokenizer = FakeHub({k: v for k, v in hub.files.items() if k != "tekken.json"})
    monkeypatch.setattr(huggingface_hub, "HfApi", no_tokenizer.api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", no_tokenizer.fs)
    assert models.check_remote(NANO).reasons == ["no tekken.json"]
    assert not (tmp_path / "cache").exists()


def test_the_probe_runs_only_on_a_chosen_gpu_that_no_other_process_uses(tmp_path, monkeypatch):
    """With every chosen GPU busy the plan says that the probe waits; else the probe runs on a free chosen GPU."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    monkeypatch.setattr(planner, "plan", lambda *a, **k: {"probe": "none", "errors": [], "measured": False})
    runs = []
    monkeypatch.setattr(planner.Probes, "run", lambda self, model, tp, gpu, options=(): runs.append((tp, gpu)))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        monkeypatch.setattr(hardware, "busy_gpus", lambda: {0, 1})
        assert c.post("/api/plan", json={"model": "/m", "gpus": [0, 1]}).json()["probe"] == "waiting" and not runs
        assert c.post("/api/plan", json={"model": "/m", "gpus": [0, 1, 2]}).json()["probe"] == "running"
        assert runs == [(3, 2)]


def test_the_web_ui_names_only_elements_that_exist():
    """Every element id that the web UI's scripts read with $() is in index.html or made by one of the scripts, and
    index.html loads every script and stylesheet of the folder."""
    import re

    web = Path(models.__file__).parent / "webui"
    html = (web / "index.html").read_text()
    js = "\n".join(f.read_text() for f in sorted(web.glob("*.js")))
    used = set(re.findall(r'\$\("([\w-]+)"\)', js))
    made = set(re.findall(r'(?:id: |\binput\()"([\w-]+)"', js)) | {"page-" + p for p in re.findall(r'PAGES\.(\w+) =', js)}
    have = set(re.findall(r'id="([\w-]+)"', html))
    assert used - have - made == set()
    assert {f.name for f in web.glob("*.js")} | {f.name for f in web.glob("*.css")} == set(
        re.findall(r'/static/([\w.-]+)', html))


def test_the_family_registry_loads_once_when_requests_come_together(monkeypatch):
    """The panel scans in several threads at once (/api/models and /api/catalog): the registry imports each family
    once, so that no architecture is listed twice."""
    import threading

    monkeypatch.setattr(families, "_FAMILIES", [])
    barrier = threading.Barrier(8)
    seen = []

    def lookup():
        barrier.wait()
        seen.append(len(families.families()))

    threads = [threading.Thread(target=lookup) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert seen == [len(families.FAMILY_MODULES)] * 8
    assert len(families.all_architectures()) == len(set(families.all_architectures()))


def test_a_gguf_repository_of_a_mistral_format_model_takes_its_base_configuration(monkeypatch):
    """A GGUF repository whose card names a base model in Mistral's format (params.json, no config.json) gets its
    configuration from the base model's params.json (with its vision projector file: images, no videos), and a
    download takes params.json and tekken.json."""
    import io

    import huggingface_hub

    params = (snapshot(NANO) / "params.json").read_bytes()
    repos = {"o/nano-GGUF": {"Nano-MXFP4.gguf": b"x", "mmproj-Nano-Q8_0.gguf": b"x"},
             NANO: {"params.json": params, "tekken.json": b"{}"}}
    card = type("C", (), {"base_model": NANO})()

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            sib = [type("S", (), {"rfilename": k, "size": len(v)})() for k, v in repos[repo].items()]
            return type("I", (), {"siblings": sib, "card_data": card if repo != NANO else None})()

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            repo, name = path.rsplit("/", 1)
            if name not in repos.get(repo.split("@")[0], {}):
                raise FileNotFoundError(path)
            return repos[repo.split("@")[0]][name].decode()

        def open(self, path, mode="rb", block_size=0):
            repo, name = path.rsplit("/", 1)
            return io.BytesIO(repos[repo.split("@")[0]][name])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    info = models.check_remote("o/nano-GGUF")
    assert info.kind == "gguf" and info.details["base_model"] == NANO and info.details["layers"] == 40
    assert info.details["vision"] is True and info.details["video"] is False
    assert "params.json" in models.GGUF_BASE_FILES and "tekken.json" in models.GGUF_BASE_FILES


def test_the_check_takes_every_nano_gguf_build():
    """The engine reads the Mistral 5 Nano GGUF builds with experts in any block format and split files, so the
    check of a repository lists them without a reason against them (2.0.1 refused all but ggml-org's MXFP4)."""
    assert not hasattr(models, "nano_gguf_refused") and not hasattr(models, "NANO_GGUF_REFUSAL")
    keys = {r["key"]: r for r in models.RECOMMENDED}
    assert keys["nano-ud-iq2"]["variant"] == "IQ2_XXS" and keys["nano-ud-q3"]["variant"] == "Q3_K_XL"
    assert all("refuses" not in r["about"] for r in models.RECOMMENDED if r["tab"] == "nano")


def test_a_gguf_repository_whose_card_names_no_base_model_takes_the_repository_of_its_name(monkeypatch):
    """openbmb/MiniCPM5-15B-A2.5B-GGUF names no base model in its card: the check takes the configuration of
    openbmb/MiniCPM5-15B-A2.5B (the same name without -GGUF); a repository without that twin is refused and the
    reason names the twin it tried."""
    import io

    import huggingface_hub

    config = (snapshot(MINICPM5) / "config.json").read_bytes()
    repos = {MINICPM5 + "-GGUF": {"MiniCPM5-15B-A2.5B-Q4_K_M.gguf": b"x"}, MINICPM5: {"config.json": config},
             "o/other-GGUF": {"Other-Q4_K_M.gguf": b"x"}}

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            if repo not in repos:
                import httpx2
                from huggingface_hub.errors import RepositoryNotFoundError

                missing = httpx2.Response(404, request=httpx2.Request("GET", f"https://hub.example/api/models/{repo}"))
                raise RepositoryNotFoundError(repo, response=missing)
            sib = [type("S", (), {"rfilename": k, "size": len(v)})() for k, v in repos[repo].items()]
            return type("I", (), {"siblings": sib, "card_data": None})()

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            repo, name = path.rsplit("/", 1)
            if name not in repos.get(repo.split("@")[0], {}):
                raise FileNotFoundError(path)
            return repos[repo.split("@")[0]][name].decode()

        def open(self, path, mode="rb", block_size=0):
            repo, name = path.rsplit("/", 1)
            return io.BytesIO(repos[repo.split("@")[0]][name])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    info = models.check_remote(MINICPM5 + "-GGUF")
    assert info.details["base_model"] == MINICPM5 and info.details["architecture"] == "MiniCPM5MoEForCausalLM"
    assert not any("base model" in r for r in info.reasons)
    other = models.check_remote("o/other-GGUF")
    assert other.details["base_model"] is None and any("o/other has none" in r for r in other.reasons)
    assert models.gguf_twin("openbmb/MiniCPM5-2B-GGUF") == "openbmb/MiniCPM5-2B"
    assert models.gguf_twin("o/model") is None


DATA = Path(__file__).parent / "data"


def _probe_data(name: str) -> dict:
    """A probe of tests/data (seventy.probe of 2026-12-22, probe version 2; Mistral 5 Nano's of 2026-12-26, probe
    version 5) with the current memory.PROBE_VERSION
    and the version of the seventy package. Probe version 3 changed only the experts of the FP8 and MXFP8 layers,
    which it counts as movable. These probes have no FP8 layers; Inkling's MXFP8 layers count no movable experts
    here, which plans without experts in host memory do not read. Probe version 4 counts the workspaces that the
    kernels keep for a device once, in base (the hyper-connections of Qwen4-Exp models; for these models the 5.5 KiB
    of kernels.gguf_row_plan at most, which no layer refers to). The tests that use these probes compare the plan
    with starts of the current engine, so the probes stand for the current loader and a version change does not make
    them stale."""
    return {**json.loads((DATA / name).read_text()), "version": memory.PROBE_VERSION, "seventy": seventy.__version__}


def test_the_probe_fixtures_count_for_every_seventy_version(monkeypatch, tmp_path):
    """Each probe of tests/data counts for the plan (Probes.get) with the seventy version of the package, also
    after a version change: the files keep the version that measured them, and _probe_data gives the current one."""
    monkeypatch.setattr(seventy, "__version__", "9.9.9")
    monkeypatch.setattr(planner, "__version__", "9.9.9")
    probes = planner.Probes(tmp_path)
    names = sorted(p.name for p in DATA.glob("probe_*.json"))
    assert names
    for name in names:
        probes.path.write_text(json.dumps({planner.Probes.key(name, 1): _probe_data(name)}))
        assert probes.get(name, 1) is not None, name


INKLING_PROBE_1 = _probe_data("probe_inkling_2_mini_1gpu.json")
"""seventy.probe of Inkling-2-Mini on one GPU with the MTP drafter (2026-12-22: the loader with the vision tower)."""
NANO_PROBE_3 = _probe_data("probe_nano_3gpu.json")
"""seventy.probe of Mistral 5 Nano for 3 GPUs with the MTP drafter (2026-12-26, probe version 5)."""


@pytest.mark.parametrize("repo, probe, settings, engine_tokens, reserve, weights, state", [
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), INKLING_PROBE_1, {"gpus": [0]}, 211_936, 3_068_089_856, 23_785_383_936,
     3_080_059_541),
    ((NANO, "SEVENTY_TEST_NANO_MODEL"), NANO_PROBE_3, {"gpus": [0, 1, 2], "draft_model": "mtp"},
     1_367_856, 2_192_363_008, 21_754_817_024, 445_818_465),
])
def test_a_first_plan_does_not_promise_more_kv_cache_than_the_engine_had(repo, probe, settings, engine_tokens,
                                                                         reserve, weights, state, tmp_path):
    """Before a first start, with a probe's weights: with the start's measured reserve the engine's KV tokens lie in
    the plan's range (the most and the least memory outside the weights of measured starts), and with the estimated
    reserve the plan gives no more than the engine; the slack is the probe estimate's error against the start's
    weights and state and two blocks. Starts of seventy 2.1.0 with the default settings (GET /info): Inkling 2 Mini
    on one GPU without a drafter (with its probe of 2026-12-22), Mistral 5 Nano on 3 GPUs with its MTP layer (probe of
    2026-12-26, start of 2026-12-28 with the checkpoint slots of long prompts). A probe of another seventy version does
    not count (Probes.get). The model folder: the row's environment variable, else the Hugging Face cache."""
    model = str(folder(repo[1], repo[0]))
    probes = planner.Probes(tmp_path)
    probes.path.write_text(json.dumps({planner.Probes.key(model, len(settings["gpus"])): probe}))
    inv = fake_inventory()
    first = planner.plan(Settings(model=model, **settings), inv, planner.Profiles(tmp_path), probes)
    exact = planner.plan(Settings(model=model, **settings, activation_reserve=reserve / 2**30), inv,
                         planner.Profiles(tmp_path), probes)
    assert first["errors"] == [] and first["weights_source"] == exact["weights_source"] == "probe"
    off = abs(exact["weights"] - weights) + abs(exact["state"] - state)
    slack = -(-off * exact["kv_tokens"] // exact["kv"]) + 32
    assert exact["kv_tokens"] - slack <= engine_tokens <= exact["kv_tokens_high"] + slack
    assert first["kv_tokens"] <= engine_tokens + slack
    stale = {**probe, "seventy": "0.0.0"}
    probes.path.write_text(json.dumps({planner.Probes.key(model, len(settings["gpus"])): stale}))
    assert planner.plan(Settings(model=model, **settings), inv, planner.Profiles(tmp_path), probes)[
        "weights_source"] == "estimate"


def folder(env: str, repo: str | None = None) -> Path:
    """The checkpoint folder named by the environment variable env, else repo's snapshot in the Hugging Face cache,
    else a skip."""
    import os

    if os.environ.get(env):
        return Path(os.environ[env])
    if repo is None:
        pytest.skip(f"set {env}")
    return snapshot(repo)


FIRST_PLAN_STARTS = [
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), (INKLING_DFLASH2, "SEVENTY_TEST_INKLING_DFLASH2"), 1, 0.0,
     91_760, 3_534_309_376, 24_956_321_792, 0, 3_128_309_702),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), (INKLING_DFLASH2, "SEVENTY_TEST_INKLING_DFLASH2"), 2, 0.0,
     1_603_088, 3_239_644_672, 13_224_565_760, 0, 2_809_726_525),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), (INKLING_DFLASH2, "SEVENTY_TEST_INKLING_DFLASH2"), 3, 0.0,
     2_682_880, 3_218_673_152, 9_434_575_360, 0, 3_044_936_628),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), (INKLING_DFLASH2, "SEVENTY_TEST_INKLING_DFLASH2"), 4, 0.0,
     4_683_824, 3_208_469_504, 7_358_681_600, 0, 2_274_329_800),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), None, 1, 0.0, 211_936, 3_068_089_856, 23_785_383_936, 0, 3_080_059_541),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), None, 2, 0.0, 1_780_240, 2_973_948_928, 12_528_861_696, 0, 2_828_864_731),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), None, 4, 0.0, 5_063_248, 2_973_948_928, 6_900_594_688, 0, 1_944_203_730),
    ((NANO, "SEVENTY_TEST_NANO_MODEL"), "mtp", 4, 0.0, 2_360_016, 2_171_389_952, 16_009_279_488, 0, 334_356_705),
    ((NANO, "SEVENTY_TEST_NANO_MODEL"), "mtp", 3, 0.0, 1_448_624, 2_192_363_008, 21_287_124_992, 0, 445_818_465),
    ((NANO, "SEVENTY_TEST_NANO_MODEL"), "mtp", 2, 0.25, 701_952, 2_196_557_312, 25_582_174_208, 0, 490_389_669),
    ((NANO, "SEVENTY_TEST_NANO_MODEL"), None, 4, 0.0, 2_845_600, 2_154_621_440, 15_416_444_928, 0, 334_356_705),
    ((NANO, "SEVENTY_TEST_NANO_MODEL"), "mtp", 1, 0.8, 888_784, 2_257_574_400, 24_319_621_632, 0, 861_896_849),
    ((None, "SEVENTY_TEST_QWEN4_NVFP4"), (None, "SEVENTY_TEST_QWEN4_DFLASH2"), 1, 0.0,
     282_528, 2_338_331_136, 25_938_263_040, 0, 1_301_779_301),
    ((None, "SEVENTY_TEST_QWEN4_NVFP4"), (None, "SEVENTY_TEST_QWEN4_DFLASH2"), 2, 0.0,
     2_495_488, 2_306_861_056, 13_549_000_704, 0, 1_577_518_173),
    ((None, "SEVENTY_TEST_QWEN4_NVFP4"), (None, "SEVENTY_TEST_QWEN4_DFLASH2"), 4, 0.0,
     6_504_704, 2_113_824_768, 7_457_156_608, 0, 993_076_785),
    ((None, "SEVENTY_TEST_QWEN4_GGUF"), "mtp", 1, 0.0, 331_696, 2_418_141_696, 25_385_405_440, 0, 1_122_268_005),
    ((None, "SEVENTY_TEST_QWEN4_GGUF"), "mtp", 2, 0.0, 2_406_512, 2_252_515_328, 13_001_596_928, 0, 1_394_417_010),
    ((None, "SEVENTY_TEST_QWEN4_GGUF"), "mtp", 4, 0.0, 6_157_408, 2_099_324_928, 6_863_921_152, 0, 755_672_625),
    ((QWEN27, "SEVENTY_TEST_QWEN27_NVFP4"), (QWEN27_DFLASH2, "SEVENTY_TEST_QWEN27_DFLASH2"), 1, 0.0,
     103_344, 3_182_807_040, 23_199_041_536, 0, 3_356_758_613),
    ((QWEN27, "SEVENTY_TEST_QWEN27_NVFP4"), (QWEN27_DFLASH2, "SEVENTY_TEST_QWEN27_DFLASH2"), 2, 0.0,
     941_008, 2_429_630_464, 11_773_122_560, 0, 2_961_845_910),
    ((QWEN27, "SEVENTY_TEST_QWEN27_NVFP4"), (QWEN27_DFLASH2, "SEVENTY_TEST_QWEN27_DFLASH2"), 3, 0.0,
     1_161_792, 2_250_779_648, 8_215_057_920, 0, 2_811_795_902),
    ((QWEN27, "SEVENTY_TEST_QWEN27_NVFP4"), (QWEN27_DFLASH2, "SEVENTY_TEST_QWEN27_DFLASH2"), 4, 0.0,
     2_708_768, 2_140_984_832, 6_058_456_576, 0, 1_925_199_939),
]
"""Engine starts with the default settings on V100-SXM2 32 GB (NVML: 32 GiB, 274 MiB of it reserved): (model, drafter,
GPUs, share of experts in host memory, KV tokens per GPU, the measured reserve, the weights and drafter on the first
GPU, MiB that another program held on GPU 0 then, the state slots' bytes). Starts of seventy 2.1.0 (2026-12-26, the
catalog's default settings): Inkling 2 Mini with incoai's DFlash2 drafter on 1 to 4 GPUs, Mistral 5 Nano with its MTP
layer on 4, 3, 2 (25 % of the experts in host memory) and 1 GPU (80 %) and without a drafter on 4 GPUs, its dense
weights in FP8 blocks (SEVENTY_NANO_FP8=1, as the rows' last field sets it), and Inkling 2 Mini without a drafter on
4 GPUs; Inkling 2 Mini without a drafter on 1 and 2 GPUs (2026-12-22); starts of 2026-12-25 (the catalog's default
settings and drafter, the KV cache in its default format): RadixArk's
Qwen4-35B-A3B NVFP4 with its DFlash2 drafter and unsloth's UD-Q4_K_XL with the MTP layer in its model file on 1, 2 and
4 GPUs, and Qwen3.8 27B QUASAR NVFP4 with incoai's DFlash2 drafter on 1 to 4 GPUs (before
the count of its Gated DeltaNet and MLP layers, qwen.hybrid_layer_peak_bytes, the first plan gave 120,240 KV tokens on
one GPU for the engine's 103,344: its reserve estimate was 0.82 GiB below the measured reserve). The rows whose engine
keeps state slots for the checkpoints of long prompts (memory.checkpoint_slots: a KV cache past one request at the full
context) are starts of 2026-12-28 with those slots and the same settings; the other rows keep no such slot. The row
of UD-Q4_K_XL on one GPU is a start of 2026-12-31 (the code whose MoE layers keep the pair stages in one buffer,
moe.prompt_rows, with the allocator margin of memory.fragmentation_term) with the same settings.
"""
FIRST_PLAN_MASTERS_STARTS = [
    ((NANO, "SEVENTY_TEST_NANO_MODEL"), "mtp", 1, 0.8, 672_864, 2_257_574_400, 25_582_918_144, 0, 713_293_944),
]
"""Starts as FIRST_PLAN_STARTS with the dense weights of Mistral 5 Nano as FP16 copies of their masters (the default;
SEVENTY_NANO_FP8 unset or 0): one GPU, 80 % of the experts in host memory, the MTP layer (2026-12-26)."""


@pytest.mark.parametrize("model, drafter, gpus, offload, engine_tokens, reserve, weights, held, state, nano_fp8",
                         [row + ("1",) for row in FIRST_PLAN_STARTS]
                         + [row + ("0",) for row in FIRST_PLAN_MASTERS_STARTS])
def test_a_first_plan_shows_a_range_that_holds_the_engine(model, drafter, gpus, offload, engine_tokens, reserve,
                                                          weights, held, state, nano_fp8, tmp_path, monkeypatch):
    """The first plan (no start, no probe) counts the most memory outside the weights that measured starts of the family
    on as many GPUs with the same drafter class left (memory.start_overhead) and shows the KV cache with the least of
    them too. With the start's measured reserve, the engine's KV tokens lie in that range; with the estimated reserve,
    the plan gives no more than the engine. The only other slack is the weights estimate's own error against the start
    (at most 15 MiB for the 2.1.0 starts, test_the_weights_estimate_holds_what_every_gpu_keeps; 27 MiB for Qwen4 GGUF on
    2 GPUs), the state slots' difference (none for the 2.1.0 starts; 0.3 MB for the starts of 2026-12-21, whose code
    sized the slots otherwise) and two blocks of 16 tokens (the plan and the engine each round their room down to whole
    blocks). Memory that another program held on GPU 0 (131 MiB until 2026-12-22) counts as the plan counts it
    (gpu_held). The Nano starts of FIRST_PLAN_STARTS kept their dense weights in FP8 blocks (SEVENTY_NANO_FP8=1),
    those of FIRST_PLAN_MASTERS_STARTS as FP16 copies of the masters (SEVENTY_NANO_FP8=0, the default)."""
    monkeypatch.setenv("SEVENTY_NANO_FP8", nano_fp8)
    target = folder(model[1], model[0])
    draft = drafter if drafter in (None, "mtp") else str(folder(drafter[1], drafter[0]))
    inv = fake_inventory()
    inv.gpus[0].memory_held = held << 20
    settings = dict(model=str(target), gpus=list(range(gpus)), draft_model=draft, expert_offload=offload)
    first = planner.plan(Settings(**settings), inv, planner.Profiles(tmp_path), planner.Probes(tmp_path))
    exact = planner.plan(Settings(**settings, activation_reserve=reserve / 2**30), inv, planner.Profiles(tmp_path),
                         planner.Probes(tmp_path))
    assert first["errors"] == [] and first["weights_source"] == "estimate" and exact["reserve"] == reserve
    off = abs(exact["weights"] - weights) + abs(exact["state"] - state)
    slack = -(-off * exact["kv_tokens"] // exact["kv"]) + 32
    assert exact["kv_tokens"] - slack <= engine_tokens <= exact["kv_tokens_high"] + slack
    assert first["kv_tokens"] <= engine_tokens + slack
    assert first["kv_tokens"] < first["kv_tokens_high"] or first["overhead"] == first["overhead_least"]


FIRST_PLAN_DENSE_Q8_STARTS = [
    ((None, "SEVENTY_TEST_QWEN4_NVFP4"), None, 1, 574_144, 2_319_837_696, 23_061_864_448, 1_386_159_033),
    ((None, "SEVENTY_TEST_QWEN4_NVFP4"), (None, "SEVENTY_TEST_QWEN4_DFLASH2"), 1, 488_528, 2_279_053_824,
     23_611_283_968, 1_378_354_554),
]
"""Starts as FIRST_PLAN_STARTS with --dense-q8 (seventy 2.1.0, 2026-12-26, one V100-SXM2 32 GB): RadixArk's
Qwen4-35B-A3B NVFP4 without a drafter and with its DFlash2 drafter, the other settings the catalog's defaults: (model,
drafter, GPUs, KV tokens per GPU, the measured reserve, the weights and drafter on the GPU, the state slots' bytes).
No other program held memory on the GPU."""


@pytest.mark.parametrize("model, drafter, gpus, engine_tokens, reserve, weights, state", FIRST_PLAN_DENSE_Q8_STARTS)
def test_a_first_plan_with_dense_q8_counts_the_dense_weights_in_q8(model, drafter, gpus, engine_tokens, reserve,
                                                                    weights, state, tmp_path):
    """--dense-q8 keeps the dense BF16 weights in Q8_0 blocks (memory.dense_q8_change). The first plan's weights are
    within 0.2 % of the start's, and its range holds the engine's KV tokens as in
    test_a_first_plan_shows_a_range_that_holds_the_engine. Before the term, the plan counted the weights of a start
    without the option (1.69 GiB more on one GPU), and the high end of its range was below the engine."""
    target = folder(model[1], model[0])
    draft = drafter if drafter in (None, "mtp") else str(folder(drafter[1], drafter[0]))
    inv = fake_inventory()
    settings = dict(model=str(target), gpus=list(range(gpus)), draft_model=draft, dense_q8=True)
    first = planner.plan(Settings(**settings), inv, planner.Profiles(tmp_path), planner.Probes(tmp_path))
    exact = planner.plan(Settings(**settings, activation_reserve=reserve / 2**30), inv, planner.Profiles(tmp_path),
                         planner.Probes(tmp_path))
    assert first["errors"] == [] and first["weights_source"] == "estimate" and exact["reserve"] == reserve
    assert abs(first["weights"] - weights) <= 0.002 * weights, (first["weights"] - weights) / 2**20
    off = abs(exact["weights"] - weights) + abs(exact["state"] - state)
    slack = -(-off * exact["kv_tokens"] // exact["kv"]) + 32
    assert exact["kv_tokens"] - slack <= engine_tokens <= exact["kv_tokens_high"] + slack
    assert first["kv_tokens"] <= engine_tokens + slack


DENSE_Q8_WEIGHT_STARTS = [(3, 20_346_420_736), (4, 15_286_218_752)]
"""Weights and MTP drafter on the first GPU (GET /info) of starts of Mistral's Nano checkpoint with its MTP layer and
--dense-q8 on 3 and 4 V100s (2026-12-26; the dense weights as FP16 copies of the masters, the default)."""


@pytest.mark.parametrize("gpus, measured", DENSE_Q8_WEIGHT_STARTS)
def test_the_nano_weights_estimate_counts_the_dense_weights_in_q8(gpus, measured, tmp_path, monkeypatch):
    """Before a probe, the plan's weights with --dense-q8 are within 0.2 % of what the starts measured
    (memory.dense_q8_change; Family.dense_q8_whole: the parts that every GPU keeps whole). Before the term the plan
    gave the weights of a start without the option: 1.31 GiB more on 3 GPUs."""
    monkeypatch.setenv("SEVENTY_NANO_FP8", "0")
    model = str(folder("SEVENTY_TEST_NANO_MODEL", NANO))
    p = planner.plan(Settings(model=model, gpus=list(range(gpus)), draft_model="mtp", dense_q8=True),
                     fake_inventory(), planner.Profiles(tmp_path), planner.Probes(tmp_path))
    assert p["errors"] == [] and p["weights_source"] == "estimate"
    assert abs(p["weights"] - measured) <= 0.002 * measured, (p["weights"] - measured) / 2**20


def test_dense_q8_frees_two_bytes_less_34_per_32_values_of_the_dense_weights(tmp_path):
    """memory.dense_q8_change: each 2-D BF16 or F16 weight [n, k] with n a multiple of 32 and k of 64 frees
    64 - 34 bytes per 32 values (Q8_0 blocks instead of FP16), split over the GPUs or whole on each GPU
    (Family.dense_q8_whole); routed experts, the vision tower, the MTP layer without the MTP drafter, other shapes and
    types, and the family's dense_q8_keep weights free nothing. A family without the term gives 0."""
    cfg = load_config(folder("SEVENTY_TEST_QWEN4_NVFP4"))
    model = tmp_path / "model"
    model.mkdir()
    shutil.copy(folder("SEVENTY_TEST_QWEN4_NVFP4") / "config.json", model / "config.json")
    lm = "model.language_model.layers.0."
    tensors = {f"{lm}self_attn.q_proj.weight": ("BF16", [64, 128]), f"{lm}ple.key_proj.weight": ("F16", [64, 128]),
               "mtp.layers.0.self_attn.q_proj.weight": ("BF16", [64, 128]),
               f"{lm}mlp.gate.weight": ("BF16", [64, 128]),
               "model.language_model.embed_tokens.weight": ("BF16", [64, 128]),
               f"{lm}mlp.experts.0.down_proj.weight": ("BF16", [64, 128]),
               "model.visual.blocks.0.attn.qkv.weight": ("BF16", [64, 128]),
               f"{lm}self_attn.k_proj.weight": ("BF16", [48, 128]), f"{lm}self_attn.o_proj.weight": ("BF16", [64, 96]),
               f"{lm}self_attn.v_proj.weight": ("F8_E4M3", [64, 128]), f"{lm}input_layernorm.weight": ("BF16", [128])}
    header, at = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = {"BF16": 2, "F16": 2, "F8_E4M3": 1}[dtype] * (shape[0] * shape[1] if len(shape) == 2 else shape[0])
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    raw = json.dumps(header).encode()
    (model / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    saved = 64 * 128 * 2 - 64 * 4 * 34
    assert memory.dense_q8_change(model, cfg, 1) == -2 * saved
    assert memory.dense_q8_change(model, cfg, 2) == -(saved // 2 + saved)
    assert memory.dense_q8_change(model, cfg, 2, mtp=True) == -(2 * saved // 2 + saved)
    assert families.named("inkling2").dense_q8_keep is None


RANGE_STARTS = [
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), None, 1, {}, 557_949_291, 2_973_948_928),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), "mtp", 1, {}, 785_337_402, 3_265_321_984),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), "mtp", 1, {"mtp_tokens": 7}, 816_868_410, 3_296_779_264),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), None, 2, {}, 699_317_760, 2_973_948_928),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), (INKLING_DFLASH2, "SEVENTY_TEST_INKLING_DFLASH2"), 2, {},
     1_253_516_288, 3_239_644_672),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), None, 4, {}, 866_600_960, 2_973_948_928),
    ((INKLING, "SEVENTY_TEST_INKLING_MODEL"), (INKLING_DFLASH2, "SEVENTY_TEST_INKLING_DFLASH2"), 4, {},
     1_446_604_288, 3_208_469_504),
    ((QWEN27, "SEVENTY_TEST_QWEN27_NVFP4"), (QWEN27_DFLASH2, "SEVENTY_TEST_QWEN27_DFLASH2"), 4, {},
     1_413_040_640, 2_140_984_832),
    ((QWEN27, "SEVENTY_TEST_QWEN27_NVFP4"), "mtp", 4, {}, 1_248_689_152, 1_680_573_952),
    ((None, "SEVENTY_TEST_QWEN4_NVFP4"), (None, "SEVENTY_TEST_QWEN4_DFLASH2"), 3, {}, 1_452_071_936, 2_186_566_144),
    ((None, "SEVENTY_TEST_QWEN4_GGUF"), None, 1, {"expert_offload": 0.5, "expert_compute": "cpu"}, 719_985_152,
     2_324_032_000),
    ((None, "SEVENTY_TEST_FLASH_NEXT"), None, 4, {}, 1_019_510_272, 2_456_365_056),
]
"""Engine starts of seventy 2.1.0 (wheel B, 2026-12-25) with the default settings on V100-SXM2 32 GB and the options
of each row: (model, drafter, GPUs, settings, the start's memory outside the weights, the drafter, the KV cache and
the activation reserve less the family's workspace (start_overheads.json counts it), the measured activation reserve).
Inkling 2 Mini official without a drafter, with its own drafter (--mtp-tokens 7 in one row) and with incoai's DFlash2
drafter (the 1-GPU rows without DFlash2: 2026-12-31 starts of the code with moe.prompt_rows, the memory outside the
weights as total less weights, drafter, KV cache, saved states and reserve); Qwen3.8 27B QUASAR NVFP4 with
incoai's DFlash2 drafter and the MTP layer; RadixArk's Qwen4-35B-A3B NVFP4 with its DFlash2 drafter; unsloth's
Qwen4-35B-A3B UD-Q4_K_XL with half of the experts in host memory, computed by the CPU; Qwen3.8 Flash-Next FP4-Local
without a drafter."""


@pytest.mark.parametrize("model, drafter, gpus, extra, overhead, reserve", RANGE_STARTS)
def test_the_range_of_a_first_plan_holds_the_memory_of_measured_starts(model, drafter, gpus, extra, overhead, reserve):
    """The first plan's KV cache range comes from the memory outside the weights: the high end from the least start
    overhead of the family with the least reserve estimate (graphs and buffers that every start has), the low end
    from the most start overhead with the reserve estimate. For each start, the high end's count is at most the
    start's overhead and reserve, and the low end's count is at least that, so the start's KV cache lies in the range
    when the weights are right (test_a_first_plan_shows_a_range_that_holds_the_engine). The graph rules of the
    families take the most that starts measured, so the high end was below 11 of these starts by 9 to 188 MiB (the
    CUDA graphs of the 27B with the MTP layer on 4 GPUs: 49.1 MB measured, 80 MiB counted)."""
    target = folder(model[1], model[0])
    draft = drafter if drafter in (None, "mtp") else str(folder(drafter[1], drafter[0]))
    s = Settings(model=str(target), gpus=list(range(gpus)), draft_model=draft, **extra)
    cfg = load_config(target)
    shape = memory.DrafterShape.from_checkpoint(draft) if draft not in (None, "mtp") else None
    guess = memory.start_overhead(families.of(cfg).name, gpus, memory.drafter_class(draft))
    start = overhead + reserve
    assert guess.least + planner.estimated_reserve(s, cfg, gpus, shape, least=True) <= start, guess.basis
    assert guess.most + planner.estimated_reserve(s, cfg, gpus, shape) >= start, guess.basis


CPU_EXPERT_STARTS = [
    ("cpu", 313_584, 2_144_353_280, 28_383_912_448, 505_249_877),
    ("gpu", 382_736, 2_123_365_376, 28_112_562_688, 505_249_877),
]
"""Starts of Mistral's checkpoint of Mistral 5 Nano with the default settings on one V100-SXM2 32 GB (2.1.0 code,
2026-12-25) with --expert-offload 0.7: (--expert-compute, KV tokens, the measured reserve, the weights, the state slots'
bytes). With cpu, the GPU expert cache is on (auto)."""


@pytest.mark.parametrize("compute, engine_tokens, reserve, weights, state", CPU_EXPERT_STARTS)
def test_a_first_plan_with_cpu_experts_holds_the_engine(compute, engine_tokens, reserve, weights, state, tmp_path):
    """Mistral's checkpoint of Nano on one GPU with 70 % of the experts in host memory: the first plan's weights are
    within 0.2 % of the start's, and the start's KV tokens lie in the plan's range, as
    test_a_first_plan_shows_a_range_that_holds_the_engine requires of the other starts. With --expert-compute cpu the
    first plan promised 394,608 KV tokens and the engine had 313,584: the weights were 256 MB above the plan (the GPU
    expert pool's copy of the row factors: 278,921,216 bytes, memory.pool_factor_bytes), and the memory outside the
    weights was 214 MiB above the most of the measured starts of Nano on one GPU (GGUF builds only: 149 MiB on the GPU
    path, 65 MiB more with the CPU path)."""
    target = folder("SEVENTY_TEST_NANO_MODEL", NANO)
    inv = fake_inventory()
    inv.cpu_experts = True
    settings = dict(model=str(target), gpus=[0], expert_offload=0.7, expert_compute=compute)
    first = planner.plan(Settings(**settings), inv, planner.Profiles(tmp_path), planner.Probes(tmp_path))
    exact = planner.plan(Settings(**settings, activation_reserve=reserve / 2**30), inv, planner.Profiles(tmp_path),
                         planner.Probes(tmp_path))
    assert first["errors"] == [] and first["weights_source"] == "estimate" and exact["reserve"] == reserve
    assert abs(first["weights"] - weights) <= 0.002 * weights, (first["weights"] - weights) / 2**20
    off = abs(exact["weights"] - weights) + abs(exact["state"] - state)
    slack = -(-off * exact["kv_tokens"] // exact["kv"]) + 32
    assert exact["kv_tokens"] - slack <= engine_tokens <= exact["kv_tokens_high"] + slack
    assert first["kv_tokens"] <= engine_tokens + slack


def test_the_inkling_estimate_without_a_probe_counts_its_mxfp8_experts_in_fp16(tmp_path):
    """Before a probe, the plan's weights of Inkling 2 Mini on one GPU come from the checkpoint's files with the MXFP8
    experts of layers 20 to 23 at two bytes a value, as the engine keeps them: within 0.5 GiB of the weights that the
    probe measured (INKLING_PROBE_1, without the vision tower). The file sizes alone are 3.9 GiB short."""
    model = str(snapshot(INKLING))
    p = planner.plan(Settings(model=model, gpus=[0], vision=False), fake_inventory(mem=32 << 30),
                     planner.Profiles(tmp_path), planner.Probes(tmp_path))
    measured, _ = memory.probe_weights(INKLING_PROBE_1, 0.0, False, False, None,
                                       pool=memory.expert_pool(load_config(model)))
    assert p["errors"] == [] and p["weights_source"] == "estimate"
    assert abs(p["weights"] - measured) < 0.5 * 2**30


def test_inkling_with_its_drafter_and_no_host_tier_fits_one_gpu_with_fewer_cache_entries(tmp_path):
    """Inkling 2 Mini with its DFlash2 drafter on one GPU without the host tier and without the vision tower (the
    probe's weights): three cache entries per stream leave no room for the KV cache, so the plan keeps fewer, as the
    engine does, instead of refusing to start."""
    model, drafter = str(snapshot(INKLING)), str(snapshot(INKLING_DFLASH2))
    probes = planner.Probes(tmp_path)
    probes.path.write_text(json.dumps({planner.Probes.key(model, 1): INKLING_PROBE_1}))
    s = Settings(model=model, gpus=[0], draft_model=drafter, host_cache_gib=0, vision=False)
    p = planner.plan(s, fake_inventory(mem=32 << 30), planner.Profiles(tmp_path), probes)
    assert p["errors"] == [] and p["ok"] and p["weights_source"] == "probe" and p["kv_tokens"] >= 65_536
    assert 0 < p["cache_entries"] < 24


def test_gguf_recommendations_wait_for_their_architecture(monkeypatch, tmp_path):
    """The Inkling and Nano GGUF entries show on the Models page only when seventy reads their GGUF architecture;
    the other entries always show."""
    from seventy import gguf

    keys = lambda: {r["key"] for r in models.recommended([], tmp_path)}
    monkeypatch.setattr(gguf, "ARCHITECTURES", {k: v for k, v in gguf.ARCHITECTURES.items()
                                                if k not in ("inkling2_loop", "nemochonk")})
    without = keys()
    assert "inkling-2-mini-q4" not in without and "nano-mxfp4" not in without and "minicpm5-15b-q4" in without
    monkeypatch.setattr(gguf, "ARCHITECTURES", {**gguf.ARCHITECTURES, "inkling2_loop": "x", "nemochonk": "y"})
    assert keys() - without == {"inkling-2-mini-q4", "inkling-2-mini-nvfp4", "inkling-2-mini-q4km", "nano-mxfp4",
                                "nano-ud-q3", "nano-ud-iq2"}


OOM_IDLE = ("Traceback (most recent call last):\n...\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate "
            "1.50 GiB. GPU 0 has a total capacity of 31.73 GiB of which 1.16 GiB is free. Including non-PyTorch "
            "memory, this process has 30.56 GiB memory in use. Of the allocated memory 30.09 GiB is allocated by "
            "PyTorch, and 116.74 MiB is reserved by PyTorch but unallocated.")
"""PyTorch's error of a probe that ran out of memory on a V100 that no other program used (2026-12-20)."""
OOM_SHARED = ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 162.00 MiB. GPU 0 has a total capacity "
              "of 31.73 GiB of which 82.75 MiB is free. Process 2575492 has 24.00 GiB memory in use. Including "
              "non-PyTorch memory, this process has 7.60 GiB memory in use. Of the allocated memory 7.06 GiB is "
              "allocated by PyTorch, and 171.51 MiB is reserved by PyTorch but unallocated.")
"""PyTorch's error of a probe that ran out of memory on a V100 where an engine held 24 GiB (2026-12-20)."""


def test_a_probe_out_of_gpu_memory_says_does_not_fit(cache, tmp_path):
    """A memory check (probe) that runs out of GPU memory on a GPU that no other program used (PyTorch's figures:
    total less free less the probe's own memory within their rounding) fails with "does not fit on N GPUs" instead
    of the CUDA error, and the plan for that count without experts in host memory then refuses with that reason (the
    probe of rank 0 needs less than the whole share, so the share does not fit either); the Models page then offers
    that count with a share of the experts in host memory only."""
    oom = OOM_IDLE
    assert planner.probe_failure(oom, 1) == "does not fit on 1 GPU: one GPU's share is more than its memory"
    assert planner.probe_failure("ValueError: no config.json\n", 2) == "ValueError: no config.json"
    inkling = skeleton(INKLING, cache)
    probes = planner.Probes(tmp_path)
    probes.failed[probes.key(str(inkling), 1)] = planner.probe_failure(oom, 1)
    p = planner.plan(Settings(model=str(inkling), gpus=[0]), fake_inventory(), None, probes)
    assert p["errors"][-1].startswith("the memory check found that the model does not fit on 1 GPU; use more GPUs")
    assert planner.count_plans(str(inkling), None, fake_inventory(1), None, probes)[0]["state"] == "ram"
    assert not planner.plan(Settings(model=str(inkling), gpus=[0]), fake_inventory(), None, None)["errors"]


def test_a_probe_out_of_memory_on_a_shared_gpu_does_not_refuse_the_start_and_can_run_again(cache, tmp_path,
                                                                                           monkeypatch):
    """A probe that runs out of memory while another program holds memory on its GPU (24 GiB by PyTorch's figures),
    or whose error has no figures, says so: the plan keeps the estimate and does not refuse the start. A failed probe
    does not start again by itself; the user's click (Probes.run with retry) starts it again."""
    shared = planner.probe_failure(OOM_SHARED, 1)
    assert shared.startswith("ran out of GPU memory while other programs held 24.05 GiB")
    bare = planner.probe_failure("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB", 1)
    assert bare.startswith("ran out of GPU memory, and the error does not give")
    inkling = skeleton(INKLING, cache)
    probes = planner.Probes(tmp_path)
    key = probes.key(str(inkling), 1)
    for reason in (shared, bare):
        probes.failed[key] = reason
        p = planner.plan(Settings(model=str(inkling), gpus=[0]), fake_inventory(), None, probes)
        assert not p["errors"] and p["weights_source"] == "estimate" and p["probe"] == "failed: " + reason
    started = []
    monkeypatch.setattr(planner.threading, "Thread", lambda target, args, **k: type(
        "T", (), {"start": lambda self: started.append(args)})())
    probes.run(str(inkling), 1, 0)
    assert started == [] and probes.status(str(inkling), 1).startswith("failed")
    probes.run(str(inkling), 1, 0, retry=True)
    assert len(started) == 1 and probes.status(str(inkling), 1) == "running"

ENGINE_DRAFTER_TP2 = 695_704_064
"""The drafter bytes on GPU 0 of an engine start of Inkling-2-Mini with incoai's DFlash2 drafter on two GPUs."""


def test_a_plan_counts_a_drafter_as_the_engine_loads_it(cache):
    """The plan counts a DFlash2 or DSpark drafter at memory.drafter_gpu_bytes on each GPU, not at its file size divided
    over the GPUs: incoai's Inkling DFlash2 (a 0.99 GB file) takes 1.17 GB on one GPU and 0.70 GB on each of two
    (engine starts: 1,170,937,856 and, on GPU 0 of two, ENGINE_DRAFTER_TP2), with the FP8 copy of Inkling's FP16 head.
    --dense-q8 keeps the head in Q8_0 blocks, so the drafter has no copy of it, and its FP8 weights take less than the
    file."""
    inkling, drafter = skeleton(INKLING, cache), skeleton(INKLING_DFLASH2, cache)
    cfg = load_config(inkling)
    raw = memory.drafter_config(drafter)
    assert memory.head_in_fp16(cfg, inkling) and not memory.head_in_fp16(cfg, inkling, dense_q8=True)
    inv = fake_inventory()
    for gpus, measured in (([0], 1_170_937_856), ([0, 1], ENGINE_DRAFTER_TP2)):
        with_drafter = planner.plan(Settings(model=str(inkling), gpus=gpus, draft_model=str(drafter)), inv)
        plain = planner.plan(Settings(model=str(inkling), gpus=gpus), inv)
        added = with_drafter["weights"] - plain["weights"]
        assert added == memory.drafter_gpu_bytes(raw, cfg, len(gpus)) and abs(added - measured) < 1e-4 * measured
    q8 = memory.drafter_gpu_bytes(raw, cfg, 1, fp16_head=False)
    assert memory.drafter_gpu_bytes(raw, cfg, 1) - q8 == memory.fp8_packed_bytes(cfg.text.vocab_size,
                                                                              cfg.text.hidden_size)
    assert q8 < memory.checkpoint_bytes(drafter) < 1_170_937_856


def test_a_plan_without_the_mtp_drafter_leaves_out_the_mtp_layer(cache):
    """The engine loads the MTP layer of a safetensors checkpoint only with --draft-model mtp: a plan with another
    drafter or none leaves its bytes out (memory.mtp_layer_bytes, the family's mtp_prefixes; RadixArk's Qwen4 NVFP4
    with its DFlash2 drafter: the engine's weights 24.88 GB, the checkpoint 26.40 GB of which the MTP layer is
    1.72 GB). With the MTP drafter the plan also counts the drafter's own copies (Family.weight_growth: Nano's NVFP4
    copy of the output head shard and the MTP layer's router)."""
    nano = skeleton(NANO, cache)
    cfg = load_config(nano)
    layer = memory.mtp_layer_bytes(cfg, nano)
    assert layer > 0 and families.of(cfg).mtp_prefixes[0] == "mtp_layers."
    inv = fake_inventory()
    with_mtp = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2, 3], draft_model="mtp"), inv)
    plain = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2, 3]), inv)
    own = families.of(cfg).weight_growth(cfg, nano, 4, True) - families.of(cfg).weight_growth(cfg, nano, 4, False)
    assert own > 0 and with_mtp["weights"] - plain["weights"] == layer // 4 + own


def test_the_engine_check_counts_the_weights_of_the_plan(cache, monkeypatch):
    """The engine's weights check (engine._check_weights_fit) counts the weights of a start by the rule of the panel's
    first plan (memory.start_weights): without the MTP drafter it leaves out the MTP layer (1.75 GiB in Mistral's
    checkpoint of Nano), with it the drafter's own copies are added, and --no-vision leaves out the vision tower. On
    one V100 with --expert-offload 0.6 --expert-compute cpu, the check counted the MTP layer: 32.4 GiB of weights
    instead of the plan's 30.6 GiB (and the GPU expert pool's copy of the row factors, memory.pool_factor_bytes)."""
    import torch
    from types import SimpleNamespace

    from seventy.engine import distributed, engine

    nano = skeleton(NANO, cache)
    cfg = load_config(nano)
    inv = hardware.Inventory(**{**fake_inventory().__dict__, "cpu_experts": True})
    seen = []
    monkeypatch.setattr(memory, "available_host_memory", lambda: 1 << 40)
    monkeypatch.setattr(distributed, "memory_cap", lambda i, utilization, limit: 1 << 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=1 << 30))
    monkeypatch.setattr(memory, "weights_shortage", lambda per_gpu, *a, **k: seen.append(per_gpu) or "short")
    cases = (([0], 0.6, "cpu", None, True), ([0], 0.6, "cpu", None, False), ([0], 0.6, "cpu", "mtp", True),
             ([0, 1, 2, 3], 0.0, "gpu", None, True), ([0, 1, 2, 3], 0.0, "gpu", "mtp", True))
    weights = []
    for gpus, offload, compute, drafter, vision in cases:
        s = Settings(model=str(nano), gpus=gpus, expert_offload=offload, expert_compute=compute, draft_model=drafter,
                     vision=vision)
        config = SimpleNamespace(model=str(nano), draft_model=drafter, expert_offload=offload,
                                 expert_compute=compute, vision=vision)
        with pytest.raises(RuntimeError, match="short"):
            engine._check_weights_fit(config, gpus, cfg)
        weights.append(planner.plan(s, inv)["weights"])
        assert seen[-1] == weights[-1], (gpus, offload, drafter, vision)
    layer = memory.mtp_layer_bytes(cfg, nano)
    own = families.of(cfg).weight_growth(cfg, nano, 1, True) - families.of(cfg).weight_growth(cfg, nano, 1, False)
    assert layer > 1.7 * 2**30 and weights[2] - weights[0] == layer + own
    assert weights[0] - weights[1] == memory.vision_bytes(nano, families.of(cfg).vision_prefixes)
    pool = memory.pool_factor_bytes(nano, memory.cpu_expert_layers(nano, cfg).pool)
    assert pool == 278_921_216 and 30.5 * 2**30 < weights[0] - pool < 30.8 * 2**30


def test_the_start_overheads_name_each_model_by_its_public_name():
    """start_overheads.json (in the wheel) names the models of its starts by their Hugging Face repository id, and a
    GGUF build by that id and its first model file: no name of a folder on the machine that measured the starts."""
    import re

    names = {n for e in json.loads(memory.START_OVERHEADS.read_text())["entries"] for n in e["builds"]}
    assert names and all(re.fullmatch(r"[\w.-]+/[\w.-]+( [\w.-]+\.gguf)?", n) for n in names), sorted(names)


def test_the_overhead_before_a_start_is_the_most_of_the_measured_starts_with_nanos_workspace(cache):
    """Before a start measures it, the plan's memory outside the weights is the most that measured starts of the family
    on as many GPUs with the same drafter class left (memory.start_overhead), plus the family's buffers: Nano's
    sparse-attention selection workspace, sized like ops.dsa.SelectWorkspace (0.32 GB at a context of 1,048,576 tokens,
    less with a shorter --max-model-len). Each entry of start_overheads.json is the least and the most of the values of
    its starts (overheads, the generator's input), and Mistral 5 Nano has its own entries on 4 GPUs with the MTP layer
    and without a drafter. A key without starts takes the family's other GPU counts (when a larger count was
    measured), else the other families on as many GPUs, else all starts (8 GPUs); the basis says which. The MTP
    drafter adds no bytes per KV token, and Nano's reserve estimate with its MTP layer holds the reserves that seventy
    2.1.0 starts of unsloth's UD-Q3_K_XL with its MTP layer measured on 2, 3 and 4 GPUs (2.01 GiB each: the engine's
    reserve leaves out the selection workspace, which stays allocated), and at most 0.2 GiB more. Before, the starts
    measured 2.2 to 2.3 GiB with the workspace in their CUDA graphs."""
    from seventy.model.nemochonk import SELECT_ROWS
    from seventy.ops.dsa import SelectWorkspace

    nano, cpm = skeleton(NANO, cache), skeleton(MINICPM5, cache)
    cfg = load_config(nano)
    family = families.of(cfg)
    for tp, reserve in ((2, kept(2_158_546_432)), (3, kept(2_160_643_584)), (4, kept(2_162_739_200))):
        assert reserve <= memory.activation_estimate(cfg, tp, gguf=True, drafter="MTP") <= reserve + 0.2 * 2**30
    for tokens in (1000, 100_000):
        assert family.workspace_bytes(cfg, tokens) == SelectWorkspace(SELECT_ROWS, tokens + SELECT_ROWS, "cpu").nbytes()
    assert family.workspace_bytes(cfg, 1_048_576) == 319_309_824
    table = memory._start_overheads()
    for e in table.values():
        assert (e["least"], e["most"], e["starts"]) == (min(e["overheads"]), max(e["overheads"]), len(e["overheads"]))
    mtp4, none4 = memory.start_overhead("nemochonk", 4, "mtp"), memory.start_overhead("nemochonk", 4, "none")
    for got, drafter in ((mtp4, "mtp"), (none4, "none")):
        e = table[("nemochonk", 4, drafter)]
        assert (got.least, got.most) == (e["least"], e["most"])
        assert got.basis == f"{e['starts']} measured starts of this family on 4 GPUs with this drafter class"
    inv = fake_inventory()
    p = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2, 3], draft_model="mtp"), inv)
    short = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2, 3], draft_model="mtp", max_model_len=131072), inv)
    per_token = memory.kv_bytes_per_block(cfg, 16, "int8", 4, 1, memory.kv_split(cfg, 4, 16))
    assert p["kv"] == p["kv_tokens"] // 16 * per_token
    assert p["overhead"] == mtp4.most + family.workspace_bytes(cfg, cfg.text.max_context)
    assert p["overhead_least"] == mtp4.least + family.workspace_bytes(cfg, cfg.text.max_context)
    assert p["kv_tokens"] < p["kv_tokens_high"] and p["overhead_basis"] == mtp4.basis
    assert short["overhead"] == mtp4.most + family.workspace_bytes(cfg, 131072) < p["overhead"]
    guess = planner.overhead_guess(cfg, 1, "mtp", 4096)
    assert guess.most == memory.start_overhead("nemochonk", 1, "mtp").most + family.workspace_bytes(cfg, 4096)
    assert planner.overhead_guess(load_config(cpm), 1, None, 4096) == memory.start_overhead("minicpm5", 1, "none")
    gaps = [(f, n, d) for (f, _, d) in table for n in range(1, max(m for g, m, h in table if (g, h) == (f, d)))
            if (f, n, d) not in table]
    assert gaps
    for f, n, d in gaps:
        got = memory.start_overhead(f, n, d)
        assert got.most == max(e["most"] for (g, _, h), e in table.items() if (g, h) == (f, d))
        assert got.basis.startswith(f"no measured start of this family on {n} GPU")
    llama = memory.start_overhead("llama", 2, "none")
    assert ("llama", 2, "none") not in table and max(m for f, m, _ in table if f == "llama") < 2
    assert llama.most == max(e["most"] for (f, n, d), e in table.items() if n == 2 and d == "none")
    assert llama.basis.startswith("no measured start of this family; the starts of the other families on 2 GPUs")
    eight = memory.start_overhead("nemochonk", 8, "mtp")
    assert eight.most == max(e["most"] for (_, _, d), e in table.items() if d == "mtp")
    assert eight.basis.startswith("no measured start on 8 GPUs")


def test_the_plan_takes_the_gpu_memory_that_cuda_reports(cache):
    """The plan's GPU memory is NVML's total less the driver's reserved memory (nvmlMemory_v2: 274 MiB of a
    V100-SXM2-32GB, 240 MiB of a V100-PCIE-16GB with driver 580), the total that CUDA reports to the engine (its
    starts: 34,072,559,616 and 16,928,342,016 bytes), not a fixed 288 MiB less."""
    cpm = skeleton(MINICPM5, cache)
    assert planner.plan(Settings(model=str(cpm), gpus=[0]), fake_inventory())["gpu_bytes"] == V100_CUDA == 34072559616
    small = planner.plan(Settings(model=str(cpm), gpus=[0]), fake_inventory(mem=17179869184))
    assert small["gpu_bytes"] == V100_16_CUDA == 16928342016
    assert hardware.usable_memory(fake_inventory().gpus) == V100_CUDA


def test_a_measured_start_is_used_only_for_its_mtp_settings_and_scales_nanos_workspace_to_the_context(cache, tmp_path):
    """A profile is the start of the same MTP experts (2-bit or as stored), the same MTP draft count and the same GGUF
    products: each changes the MTP layer's weights or the memory that the start measured outside the weights. The
    context length changes only Nano's selection workspace (Family.workspace_bytes): a profile stores it apart, and a
    plan for another context length counts the workspace of its own length, as the engine allocates it."""
    nano = str(skeleton(NANO, cache))
    cfg = load_config(nano)
    family = families.of(cfg)
    base = Settings(model=nano, gpus=[0, 1, 2, 3], draft_model="mtp")
    keys = {planner.profile_key(s, V100) for s in (
        base, Settings(model=nano, gpus=[0, 1, 2, 3], draft_model="mtp", mtp_experts="q2_0"),
        Settings(model=nano, gpus=[0, 1, 2, 3], draft_model="mtp", mtp_tokens=3),
        Settings(model=nano, gpus=[0, 1, 2, 3], draft_model="mtp", gguf_int8=True))}
    assert len(keys) == 4
    inv = fake_inventory()
    info = {"max_model_len": 1_048_576, "memory": {
        "gpu_total": 34072559616, "weights": 14_705 << 20, "drafter": 565 << 20, "graphs": 200 << 20,
        "budget_min": 12_000 << 20, "reserve": 2_308 << 20}}
    entry = planner.profile_entry(base, info, inv)
    overhead = 34072559616 - (2_308 + 12_000 + 14_705 + 565 << 20)
    assert entry["overhead"] == overhead and entry["max_model_len"] == 1_048_576
    assert entry["workspace"] == family.workspace_bytes(cfg, 1_048_576, 4) == 319_309_824
    profiles = planner.Profiles(tmp_path)
    profiles.put(base, V100, entry)
    full = planner.plan(base, inv, profiles)
    short = planner.plan(Settings(model=nano, gpus=[0, 1, 2, 3], draft_model="mtp", max_model_len=131_072), inv,
                         profiles)
    assert full["measured"] and short["measured"]
    assert full["overhead"] == overhead
    assert short["overhead"] == overhead - entry["workspace"] + family.workspace_bytes(cfg, 131_072, 4)
    q2 = planner.plan(Settings(model=nano, gpus=[0, 1, 2, 3], draft_model="mtp", mtp_experts="q2_0"), inv, profiles)
    assert not q2["measured"]


def test_a_start_whose_figures_do_not_add_up_is_reported_not_stored_as_zero(cache, tmp_path):
    """A start whose memory figures leave a negative overhead (weights, drafter, KV budget and reserve above the
    GPU's budget: the engine's figures and its memory model disagree) is not stored as an overhead of 0: the profile
    keeps the reason (overhead_error) and no overhead, and the plan of these settings stays an estimate with the
    reason in its warnings. Before, the plan took the overhead 0 as measured and promised that memory."""
    nano = str(skeleton(NANO, cache))
    base = Settings(model=nano, gpus=[0, 1, 2, 3], draft_model="mtp")
    inv = fake_inventory()
    info = {"max_model_len": 1_048_576, "memory": {
        "gpu_total": 34072559616, "weights": 14_705 << 20, "drafter": 565 << 20, "graphs": 200 << 20,
        "budget_min": 15_000 << 20, "reserve": 2_308 << 20}}
    entry = planner.profile_entry(base, info, inv)
    short = (2_308 + 15_000 + 14_705 + 565 << 20) - 34072559616
    assert "overhead" not in entry and f"{short / 2**20:.0f} MiB more" in entry["overhead_error"]
    profiles = planner.Profiles(tmp_path)
    profiles.put(base, V100, entry)
    p = planner.plan(base, inv, profiles)
    assert not p["measured"] and entry["overhead_error"] in p["warnings"] and p["overhead"] > 0


def test_the_model_check_tells_the_start_page_which_options_the_engine_takes(cache, monkeypatch):
    """The check gives the Start page the engine's own rules. YaRN: the family's reason when the engine refuses it
    (Mistral 5 Nano, Inkling 2), else None. Experts of the MTP layer in 2 bits: only GGUF mixture-of-experts models of
    the qwen family (moe.MoE requantizes the "mtp." layer; Nano's MTP layer is a LatentMoE, Inkling's a dense drafter).
    CPU experts: the layers whose GGUF expert types the CPU path takes (memory.cpu_expert_layers; Inkling 2 Mini's
    checkpoint: the 20 NVFP4 layers, its MXFP8 layers 20 to 23 stay on the GPU path), and the plan refuses the switch
    when it takes none (memory.cpu_experts_type_problem, the CLI's sentence)."""
    import types

    nano, inkling, cpm = skeleton(NANO, cache), skeleton(INKLING, cache), skeleton(MINICPM5, cache)
    n, i, c = (models.check(x).details for x in (nano, inkling, cpm))
    assert "YaRN" in n["yarn_problem"] and "YaRN" in i["yarn_problem"] and c["yarn_problem"] is None
    assert models.MTP_Q2_FAMILIES == ("qwen",)
    assert not n["mtp_experts_q2"] and not i["mtp_experts_q2"] and not c["mtp_experts_q2"]
    built = {f.name for f in Path(models.__file__).parents[1].joinpath("model").glob("*.py")
             if 'MoE(t, ckpt, "mtp.' in f.read_text()}
    assert built == {"mtp.py"}
    assert n["cpu_expert_layers"]["cpu"] == n["cpu_expert_layers"]["moe"] > 0
    assert (i["cpu_expert_layers"]["cpu"], i["cpu_expert_layers"]["moe"]) == (20, 24)
    q2 = planner.plan(Settings(model=str(inkling), gpus=[0], draft_model="mtp", mtp_experts="q2_0"), fake_inventory())
    assert any("Qwen GGUF" in w for w in q2["warnings"])
    layers = {c: types.SimpleNamespace(cpu=frozenset({1, 2}), moe=frozenset({1, 2, 3}), refused=("Q4_K",),
                                       pool=frozenset({1, 2}) if c == "on" else frozenset()) for c in ("auto", "on")}
    monkeypatch.setattr(models, "can_cpu_experts", lambda cfg, path: True)
    monkeypatch.setattr(memory, "cpu_expert_layers", lambda path, cfg=None, cache=None: layers[cache], raising=False)
    assert models.check(nano).details["cpu_expert_layers"] == {"cpu": 2, "moe": 3, "refused": ["Q4_K"],
                                                               "cache_auto": 0, "cache_on": 2}
    monkeypatch.setattr(memory, "can_cpu_experts", lambda cfg, path: True)
    why = "computes no layer of this build: every MoE layer has experts of Q4_K, which stay on the GPU path"
    monkeypatch.setattr(memory, "cpu_experts_type_problem", lambda path: why, raising=False)
    inv = fake_inventory()
    inv.cpu_experts = True
    p = planner.plan(Settings(model=str(nano), gpus=[0], expert_offload=0.9, expert_compute="cpu"), inv)
    assert p["errors"] == [f"--expert-compute cpu {why}; turn off CPU computes the host experts"]


def test_without_max_num_seqs_a_start_takes_the_streams_that_leave_a_usable_kv_cache(cache, monkeypatch):
    """memory.kv_blocks sizes the KV cache of a measured budget as the engine does: Inkling 2 Mini on two 16 GB V100s
    (seventy 2.1.0 starts) kept 326 blocks (5,216 tokens) with 8 streams and 3,492 (55,872 tokens) with 2 streams, each
    from its own budget. Without --max-num-seqs the engine takes memory.auto_streams of its budget: the most streams
    up to 8 that leave at least 32,768 KV tokens, here 3 (37,616 tokens) instead of the 8 that left 5,216. The command
    line passes that choice to the engine; --max-num-seqs still sets the streams. The command line sets
    CUDA_VISIBLE_DEVICES and two allocator variables of its process: the test gives them back after it, so that later
    tests of the session start engines on every GPU."""
    import os

    from seventy import __main__ as cli
    from seventy.api import server

    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "PYTORCH_CUDA_ALLOC_CONF"):
        had = key in os.environ
        monkeypatch.setenv(key, os.environ.get(key, ""))
        if not had:
            monkeypatch.delenv(key)

    inkling = skeleton(INKLING, cache)
    cfg = load_config(inkling)
    per_slot = memory.state_bytes_per_slot(cfg, 2)
    per_block = memory.kv_bytes_per_block(cfg, 16, "int8", 2, 0, memory.kv_split(cfg, 2, 16))
    size = dict(max_model_len=1_048_576, block_size=16, prefix_cache=True, host=True)
    assert memory.kv_blocks(865_395_712, 8, per_slot, per_block, **size)[0] * 16 == 5_216
    assert memory.kv_blocks(928_310_272, 2, per_slot, per_block, **size)[0] * 16 == 55_872
    assert memory.auto_streams(865_395_712, per_slot, per_block, **size) == 3
    assert memory.kv_blocks(865_395_712, 3, per_slot, per_block, **size)[0] * 16 == 37_616
    assert memory.auto_streams(40 << 30, per_slot, per_block, **size) == memory.AUTO_STREAMS == 8
    seen = []
    monkeypatch.setattr(cli, "_gpu_problems", lambda tp: [])
    monkeypatch.setattr(server, "run", lambda config, host, port: seen.append(config.engine))
    assert cli.main(["engine", "--model", str(inkling), "--gpus", "0,1"]) in (0, None)
    assert cli.main(["engine", "--model", str(inkling), "--gpus", "0,1", "--max-num-seqs", "4"]) in (0, None)
    assert [c.max_num_seqs for c in seen] == [None, 4]


def test_a_given_stream_count_is_exact_and_none_is_automatic(cache):
    """EngineConfig.max_num_seqs as the command line: None (no --max-num-seqs) takes memory.auto_streams of the
    measured budget; a given count is taken exactly, also where the automatic count is smaller (never "at most N");
    EngineConfig() has None, as `seventy engine` without options."""
    import dataclasses

    from seventy.engine.engine import EngineConfig

    cfg = load_config(skeleton(INKLING, cache))
    per_slot = memory.state_bytes_per_slot(cfg, 2)
    per_block = memory.kv_bytes_per_block(cfg, 16, "int8", 2, 0, memory.kv_split(cfg, 2, 16))
    size = dict(max_model_len=1_048_576, block_size=16, prefix_cache=True, host=True)
    budget = 865_395_712
    assert memory.engine_streams(None, budget, per_slot, per_block, **size) == 3
    assert memory.engine_streams(None, 40 << 30, per_slot, per_block, **size) == memory.AUTO_STREAMS
    for n in (1, 4, 8, 12):
        assert memory.engine_streams(n, budget, per_slot, per_block, **size) == n
    assert EngineConfig(model="/path/to/model").max_num_seqs is None
    assert "streams_auto" not in {f.name for f in dataclasses.fields(EngineConfig)}


def test_the_start_page_leaves_the_stream_count_to_the_engine(cache):
    """The Start page sets no stream count by default (Settings.max_num_seqs None, the pill Automatic): the engine
    then takes memory.auto_streams of its measured budget (its command line has no --max-num-seqs), and the plan shows
    the count that the same rule gives for the plan's budget. With Inkling 2 Mini on two GPUs of 15 to 17 GiB (steps
    of 1/8 GiB), at each size: the automatic count is the most streams up to 8 that leave at least 32,768 KV tokens;
    when no count does, the most that leave a cache; when none does, 1 and the plan fails (the engine refuses the
    start). The plan of that count set by hand is the same. The sizes hold counts between 1 and 8 and counts that
    leave a cache of fewer than 32,768 tokens. On 32 GiB the count is 8. A count set by hand goes to the engine and to
    the plan as it is. The slider of "Set by hand" shows the plan's count, and the Start page's most streams of an
    automatic count is the engine's."""
    import re

    assert Settings(model="m", gpus=[0]).max_num_seqs is None
    assert "--max-num-seqs" not in Settings(model="m", gpus=[0]).command()
    cmd = Settings(model="m", gpus=[0], max_num_seqs=4).command()
    assert cmd[cmd.index("--max-num-seqs") + 1] == "4"
    ink = skeleton(INKLING, cache)
    least = min(memory.SMALL_KV_TOKENS, load_config(ink).text.max_context)

    def plans(gib: float, n=None) -> dict:
        return planner.plan(Settings(model=str(ink), gpus=[0, 1], max_num_seqs=n), fake_inventory(2, int(gib * 2**30)))

    between, short = set(), 0
    for gib in [15 + k / 8 for k in range(17)]:
        auto = plans(gib)
        n = auto["streams"]
        by_hand = [plans(gib, m) for m in range(1, memory.AUTO_STREAMS + 1)]
        assert auto["streams_auto"] and not any(p["streams_auto"] for p in by_hand)
        assert [p["streams"] for p in by_hand] == list(range(1, memory.AUTO_STREAMS + 1))
        assert by_hand[n - 1]["kv_tokens"] == auto["kv_tokens"]
        more = [p["kv_tokens"] for p in by_hand[n:]]
        if auto["kv_tokens"] >= least:
            assert auto["ok"] and all(tokens < least for tokens in more), gib
            between |= {n} if n < memory.AUTO_STREAMS else set()
        elif auto["kv_tokens"] > 0:
            assert auto["ok"] and all(p["kv_tokens"] < least for p in by_hand) and not any(more), gib
            short += 1
        else:
            assert n == 1 and not auto["ok"] and not any(p["kv_tokens"] for p in by_hand), gib
    assert between - {1} and short
    full = plans(V100 / 2**30)
    assert full["streams"] == memory.AUTO_STREAMS and full["kv_tokens"] == plans(V100 / 2**30, 8)["kv_tokens"]
    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    assert "max_model_len: null, max_num_seqs: null," in js
    assert 'pillsEl([["auto", "Automatic"], ["hand", "Set by hand"]], hand ? "hand" : "auto"' in js
    assert "value: now, disabled: !hand" in js and "planned || AUTO_STREAMS" in js
    assert int(re.search(r"const AUTO_STREAMS = (\d+);", js).group(1)) == memory.AUTO_STREAMS


def test_plans_name_the_files_they_cannot_read(cache, monkeypatch):
    """A weight file whose header cannot be read is the plan's error, with the file named (the plan counted 0 bytes for
    it before); the Models page rows of a model whose default drafter cannot be read carry that error and are
    planned without it; a host-memory figure that is not known is a warning of the plan."""
    folder = skeleton(MINICPM5, cache)
    inv = fake_inventory()
    inv.ram_notes = ["the free host memory is not known; the plan does not check host memory"]
    ok = planner.plan(Settings(model=str(folder), gpus=[0, 1]), inv)
    assert ok["errors"] == [] and inv.ram_notes[0] in ok["warnings"]
    drafter = folder.parent / "gone-drafter"
    rows = planner.count_plans(str(folder), str(drafter), fake_inventory(2))
    assert rows and all(r["drafter_error"].startswith(f"the default drafter {drafter} cannot be read") for r in rows)
    assert all(r["note"].startswith("the default drafter") for r in rows)
    shard = sorted(folder.glob("*.safetensors"))[0]
    with open(shard, "r+b") as f:
        f.seek(8)
        f.write(b"{{{{")
    bad = planner.plan(Settings(model=str(folder), gpus=[0, 1]), fake_inventory())
    assert bad["ok"] is False and len(bad["errors"]) == 1 and str(shard) in bad["errors"][0]
    assert "cannot be read" in bad["errors"][0]
    rows = planner.count_plans(str(folder), None, fake_inventory(2))
    assert [r["state"] for r in rows] == ["no", "no"] and str(shard) in rows[0]["note"]


def test_eight_gpu_plans_say_that_8_gpus_are_not_tested(cache):
    """Only Inkling 2 Mini splits over 8 GPUs (docs/ADVANCED.md requirements: the other families' KV heads do not
    divide by 8); its 8-GPU plan warns that 8 GPUs are not tested, a 4-GPU plan does not."""
    from seventy.config import parse_config

    facts = models.catalog_facts()
    for r in models.RECOMMENDED:
        cfg = parse_config(facts["configs"][facts["entries"][r["key"]]["config"]])
        assert (not memory.split_problems(cfg, 8)) == (r["tab"] == "inkling"), r["key"]
    ink = skeleton(INKLING, cache)
    eight = planner.plan(Settings(model=str(ink), gpus=list(range(8))), fake_inventory(8))
    assert eight["errors"] == [] and any("8 GPUs in tensor parallel are not tested" in w for w in eight["warnings"])
    four = planner.plan(Settings(model=str(ink), gpus=[0, 1, 2, 3]), fake_inventory(8))
    assert not any("not tested" in w for w in four["warnings"])
    text = (Path(__file__).resolve().parents[1] / "docs" / "ADVANCED.md").read_text()
    assert "8 GPUs: only Inkling 2 Mini splits over 8 GPUs" in text


def test_models_without_a_built_in_profile_say_expert_number_order(cache):
    """The panel shows "Built-in profile" only for models that have one (Inkling 2 Mini here; Flash-Next and its
    Coder too); for Mistral 5 Nano the details say none, and a plan with experts in host memory and no profile file
    warns that the GPUs keep the experts with the lowest numbers."""
    nano, ink = skeleton(NANO, cache), skeleton(INKLING, cache)
    assert models.check(ink).details["builtin_profile"] is True
    assert models.check(nano).details["builtin_profile"] is False
    p = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2], expert_offload=0.25), fake_inventory())
    assert any("no built-in expert profile" in w for w in p["warnings"])
    mine = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2], expert_offload=0.25, expert_profile="/p.json"),
                        fake_inventory())
    assert not any("no built-in expert profile" in w for w in mine["warnings"])
    q = planner.plan(Settings(model=str(ink), gpus=[0], expert_offload=0.5), fake_inventory())
    assert not any("no built-in expert profile" in w for w in q["warnings"])


def test_the_plan_and_the_engine_size_the_default_host_tier_by_one_rule(cache, monkeypatch):
    """The default host tier of the prefix cache is HOST_CACHE_SHARE of the host memory left once the engine keeps
    its tables and page-locked buffers (memory.default_host_cache): the engine reads the available memory after
    loading, the panel's plan before the start and takes the tables and buffers off; both give the same bytes."""
    gib = 2**30
    assert memory.default_host_cache(100 * gib, 20 * gib) == int(80 * gib * memory.HOST_CACHE_SHARE)
    assert memory.default_host_cache(10 * gib, 20 * gib) == 0
    monkeypatch.setattr(memory, "available_host_bytes", lambda: 80 * gib)
    per_block, per_slot = 1 << 20, 64 << 20
    blocks, slots = memory.host_tier(None, True, 1, per_block, per_slot, 1 << 30)
    total = memory.default_host_cache(80 * gib)
    assert slots == int(total * memory.HOST_SLOT_SHARE) // per_slot
    assert blocks == (total - slots * per_slot) // per_block
    cpm = skeleton(MINICPM5, cache)
    inv = fake_inventory()
    p = planner.plan(Settings(model=str(cpm), gpus=[0]), inv)
    assert p["host_cache"] == memory.default_host_cache(inv.ram_available, p["host_table"] + p["host_buffers"]
                                                        + p["host_experts"])


@pytest.mark.parametrize("variable, gpus, measured", [
    ("SEVENTY_TEST_FLASH_NEXT", 3, 26_833_323_520), ("SEVENTY_TEST_FLASH_NEXT", 4, 20_498_073_088),
    ("SEVENTY_TEST_QWEN4_NVFP4", 1, 24_877_007_360), ("SEVENTY_TEST_QWEN4_NVFP4", 2, 12_884_314_624),
    ("SEVENTY_TEST_QWEN4_NVFP4", 3, 9_075_469_312), ("SEVENTY_TEST_QWEN4_NVFP4", 4, 6_982_844_928),
    ("SEVENTY_TEST_QWEN4_GGUF", 1, 24_760_763_904), ("SEVENTY_TEST_QWEN4_GGUF", 2, 12_664_232_448),
    ("SEVENTY_TEST_QWEN4_GGUF", 4, 6_666_606_592), ("SEVENTY_TEST_QWEN27_NVFP4", 1, 19_736_194_560),
    ("SEVENTY_TEST_QWEN27_NVFP4", 2, 9_880_461_824), ("SEVENTY_TEST_QWEN27_NVFP4", 3, 6_827_079_680),
    ("SEVENTY_TEST_QWEN27_NVFP4", 4, 4_950_888_960)])
def test_the_qwen_weight_estimate_holds_the_fullest_gpu(variable, gpus, measured):
    """The weights estimate of a first plan (memory.weights_per_gpu without the MTP layer) holds the weights that
    starts measured on the first GPU (GET /info) and is at most 0.3 % above them, also where the split is not even
    (QwenFamily.uneven_bytes: Qwen3.8 Flash-Next FP4 keeps 171 of 512 experts, 6 of 16 Gated DeltaNet key heads and
    256 of 640 shared-expert columns on the first of 3 GPUs; its attention rows are FP8, one byte a value) and with
    the vision tower in FP16 (QwenFamily.vision_growth). Starts: Flash-Next FP4-Local on 3 V100s and Qwen4-35B-A3B
    NVFP4 on 3 (2026-12-23, MXFP8 weights with their block scales), Flash-Next on 4 (2026-12-23, MXFP8 weights then
    with row scales: 25 MiB below the files), Qwen4 on 1, 2 and 4 (2026-12-21) and unsloth's Qwen4-35B-A3B
    UD-Q4_K_XL with its MTP drafter on 1, 2 and 4 (2026-12-25; SEVENTY_TEST_QWEN4_GGUF: the model folder, the GGUF
    headers are enough) and Qwen3.8 27B QUASAR NVFP4 with its DFlash2 drafter on 1 to 4 (2026-12-25; the weights
    without the drafter). Before, the estimate was 245 and 39 MiB below Flash-Next on 3 and 4 GPUs and 129 MiB below
    Qwen4 on 3, the UD-Q4_K_XL build was 0.6 and 102.7 MiB below on 1 and 2 GPUs and 101.6 MiB above on 4 (its Q8_0
    hyper-connections counted as FP16 copies, the MLP of its vision projector file in the split of the layers, the
    Gated DeltaNet convolution and the norms in FP32, the hyper-connections' workspace: QwenFamily.weight_growth,
    gguf_hc_bytes), and the 27B was 19.7, 14.5, 14.0 and 9.8 MiB below on 1 to 4 GPUs (the FP32 factor per row and
    the padded rows of its NVFP4 GEMM weights, QwenFamily.nvfp4_gemm_growth; its norms and convolution in FP32)."""
    import os

    folder = os.environ.get(variable)
    if not folder:
        pytest.skip(f"set {variable} to the model folder")
    cfg = load_config(folder)
    total, _ = memory.offload_split(folder, cfg, gpus, 0.0)
    estimate = (memory.weights_per_gpu(cfg, total, gpus, folder) - memory.unloaded_bytes(cfg, folder) // gpus
                - memory.mtp_layer_bytes(cfg, folder) // gpus)
    assert measured <= estimate <= measured * 1.003, (estimate - measured) / 2**20


@pytest.mark.parametrize("gpus, weights, drafter", [(1, 24_760_763_904, 624_641_536),
                                                     (2, 12_664_232_448, 337_364_480),
                                                     (4, 6_666_606_592, 197_314_560)])
def test_the_qwen4_gguf_estimate_with_its_mtp_layer_holds_the_fullest_gpu(gpus, weights, drafter):
    """The weights estimate of a first plan with the MTP drafter (memory.start_weights) holds the weights and the
    drafter that starts of unsloth's Qwen4-35B-A3B UD-Q4_K_XL with its MTP layer measured on the first GPU (GET /info,
    2026-12-25) and is at most 0.3 % above them: the MTP layer of the model files (its hyper-connections in FP16, its
    input projections fc_embedding and fc_hidden in FP16 on every GPU, the unit weights of its embedding add). Before,
    the drafter was 10.8, 13.6 and 15.3 MiB below on 1, 2 and 4 GPUs. SEVENTY_TEST_QWEN4_GGUF: the model folder (the
    GGUF headers are enough)."""
    import os

    folder = os.environ.get("SEVENTY_TEST_QWEN4_GGUF")
    if not folder:
        pytest.skip("set SEVENTY_TEST_QWEN4_GGUF to the model folder")
    cfg = load_config(folder)
    total, _ = memory.offload_split(folder, cfg, gpus, 0.0)
    estimate = memory.start_weights(cfg, total, gpus, folder, True)
    assert weights + drafter <= estimate <= (weights + drafter) * 1.003, (estimate - weights - drafter) / 2**20


@pytest.mark.parametrize("gpus, offload, weights, drafter", [
    (1, 0.25, 24_636_949_504, 1_469_948_416), (2, 0.0, 16_078_889_984, 1_443_498_496),
    (3, 0.0, 11_650_741_248, None), (4, 0.0, 8_912_920_576, None)])
def test_the_flash_next_coder_estimate_with_the_mtp_file_holds_its_start(gpus, offload, weights, drafter):
    """ISTA-DASLab's Flash-Next Coder GGUF IQ1_M keeps 256 of each layer's 512 experts (gguf.config_overrides);
    ggml-org's MTP file of Flash-Next has 512. The MTP layer loads all 512 when all of the model's experts are on the
    GPUs, else 256 with the router cut to them (qwen.mtp_layer_experts). The weights estimate of a first plan
    (memory.start_weights with the MTP drafter when the start had it: QwenFamily.gguf_mtp_bytes, mtp_experts,
    uneven_bytes with the MTP file, gguf_dense_split_bytes) holds the weights and the drafter of the first GPU (GET
    /info) and is at most 0.3 % above them. Starts of the 2.1.0 code: 2 GPUs (2026-12-26) with all 512 experts;
    1 GPU at --expert-offload 0.25 (2026-12-25), its drafter with the whole router less the 2,621,440 bytes that the
    cut saves (2-GPU starts with and without it); 3 and 4 GPUs (2026-12-25), the weights. Before, the estimate counted
    the MTP file's 512 experts with offload too (1,246 MiB above on 1 GPU), and on 3 GPUs it was 235 MB below the
    weights (the Gated DeltaNet output projections in FP16: gguf_dense_split_bytes). SEVENTY_TEST_FLASH_NEXT_CODER: the
    model folder with its MTP file (the GGUF headers are enough)."""
    import os

    folder = os.environ.get("SEVENTY_TEST_FLASH_NEXT_CODER")
    if not folder:
        pytest.skip("set SEVENTY_TEST_FLASH_NEXT_CODER to the model folder")
    cfg = load_config(folder)
    total, _ = memory.offload_split(folder, cfg, gpus, offload)
    estimate = memory.start_weights(cfg, total, gpus, folder, drafter is not None, offload=offload)
    measured = weights + (drafter or 0)
    assert measured <= estimate <= measured * 1.003, (estimate - measured) / 2**20


def test_the_mtp_layer_loads_its_own_experts_only_with_all_experts_on_the_gpus():
    """qwen.mtp_layer_experts, the rule of the engine (model.mtp_exp.ExpMtpDrafter) and of the estimate: the MTP
    layer's own count of experts without --expert-offload, the model's with it, and never fewer than the model's."""
    from seventy.families import qwen

    assert qwen.mtp_layer_experts(256, 512, 0.0) == 512
    assert qwen.mtp_layer_experts(256, 512, 0.25) == 256
    assert qwen.mtp_layer_experts(256, 256, 0.0) == 256 and qwen.mtp_layer_experts(512, 256, 0.0) == 512


def test_a_probe_gives_the_mtp_drafter_of_the_offload_share():
    """memory.probe_weights takes the probe's MTP drafter as it loads with --expert-offload (mtp_offload,
    mtp_q2_0_offload) for a share above 0, else mtp (and mtp_q2_0): the Coder's MTP layer loads 512 experts without
    offload and 256 with it (qwen.mtp_layer_experts). A probe without them gives mtp for every share."""
    probe = {"base": 1000, "vision": 0, "mtp": 500, "mtp_q2_0": 200, "mtp_offload": 300, "mtp_q2_0_offload": 100,
             "experts_per_rank": 0, "layer": {}, "experts": {}, "count": {}, "tp": 1}
    weights = lambda offload, experts="model": memory.probe_weights(probe, offload, False, True, experts, pool=0)[0]
    assert weights(0.0) == 1500 and weights(0.25) == 1300
    assert weights(0.0, "q2_0") == 1200 and weights(0.25, "q2_0") == 1100
    old = {k: v for k, v in probe.items() if "offload" not in k}
    assert memory.probe_weights(old, 0.25, False, True, pool=0)[0] == 1500


def test_the_nvfp4_gemm_tile_of_the_estimate_is_the_kernel_tile():
    """QwenFamily.nvfp4_gemm_growth pads the rows of NVFP4 GEMM weights as nvfp4.pack_for_gemm pads them."""
    from seventy import nvfp4
    from seventy.families import qwen

    assert qwen.NVFP4_GEMM_TILE == nvfp4.GEMM_TILE
