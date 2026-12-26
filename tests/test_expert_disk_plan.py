"""Expert disk tier (--expert-disk) in the memory model, the engine's start check, the CLI rules and the panel's
plan and start command, on a sparse GGUF folder of MiniCPM5 (no kernel library needed)."""

import pytest
import torch

@pytest.fixture
def minicpm5_q4km(tmp_path, monkeypatch):
    """A sparse GGUF folder in the layout of openbmb's MiniCPM5 Q4_K_M (Q4_K gate and up, Q6_K or Q4_K down) with the
    checkpoint's config.json (from the Hugging Face cache, else a skip)."""
    import shutil

    from seventy.config import load_config
    from test_panel_families import MINICPM5, snapshot, sparse_gguf

    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    folder = tmp_path / "cpm"
    folder.mkdir()
    shutil.copyfile(snapshot(MINICPM5) / "config.json", folder / "config.json")
    hidden, width, experts = 2048, 768, 160
    tensors = [("token_embd.weight", (hidden, 1024), "Q4_K")]
    for i in range(1, 12):
        tensors += [(f"blk.{i}.ffn_{w}_exps.weight", (hidden, width, experts), "Q4_K") for w in ("gate", "up")]
        tensors.append((f"blk.{i}.ffn_down_exps.weight", (width, hidden, experts), "Q6_K" if i in {1, 2} else "Q4_K"))
    sparse_gguf(folder / "MiniCPM5-Q4_K_M.gguf", {"general.architecture": "minicpm5_moe"}, tensors)
    return folder, load_config(folder)


def test_the_memory_model_keeps_the_disk_share_in_the_model_files(minicpm5_q4km):
    """expert_disk_split: host memory keeps off - round(off x share) of each layer's off offloaded experts, one
    staging bank (one layer's offloaded experts, as large as one prefill bank) and the read buffers; the rest stays
    in the files. Share 0 is offload_split's host memory."""
    from seventy import memory

    folder, cfg = minicpm5_q4km
    _, host = memory.offload_split(folder, cfg, 1, 0.5)
    assert memory.expert_disk_split(folder, cfg, 1, 0.5, 0.0) == (host, 0, 0)
    off = round(cfg.text.num_experts * memory.expert_host_share(cfg, 1, 0.5))
    bank = memory.prefill_bank_bytes(folder, cfg, 1, 0.5)
    for share in (0.25, 0.75, 1.0):
        ram, staging, in_files = memory.expert_disk_split(folder, cfg, 1, 0.5, share)
        kept = (off - round(off * share)) / off
        assert in_files == host - int(host * kept) and in_files > 0
        assert 0 <= bank / 2 - staging < 1 << 20
        reads = memory.EXPERT_DISK_THREADS * 8192
        assert int(host * kept) + staging + reads <= ram < int(host * kept) + staging + reads + (128 << 20)
    assert memory.expert_disk_split(folder, cfg, 1, 0.5, 1.0)[0] < host / 8


def test_reads_ahead_keep_top_k_experts_per_layer_in_host_memory(minicpm5_q4km, monkeypatch):
    """With reads ahead (memory.EXPERT_DISK_AHEAD) each layer keeps at least top k experts in its host cache, also
    at share 1: expert_disk_split counts them in host memory, not in the files."""
    from seventy import memory

    folder, cfg = minicpm5_q4km
    _, host = memory.offload_split(folder, cfg, 1, 0.5)
    off = round(cfg.text.num_experts * memory.expert_host_share(cfg, 1, 0.5))
    base = memory.expert_disk_split(folder, cfg, 1, 0.5, 1.0)
    quarter = memory.expert_disk_split(folder, cfg, 1, 0.5, 0.25)
    assert base[2] == host
    monkeypatch.setattr(memory, "EXPERT_DISK_AHEAD", True)
    ram, staging, in_files = memory.expert_disk_split(folder, cfg, 1, 0.5, 1.0)
    kept = int(host * cfg.text.experts_per_token / off)
    assert in_files == host - kept and ram == base[0] + kept and staging == base[1]
    assert memory.expert_disk_split(folder, cfg, 1, 0.5, 0.25) == quarter


def test_the_disk_tier_reads_with_16_threads_by_default():
    """Without SEVENTY_EXPERT_DISK_THREADS, each rank of the disk tier keeps 16 reads in flight (faster decoding than
    8 on MiniCPM5 Q4_K_M with the experts on disk), and the disk tier object takes that number."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    env = {k: v for k, v in os.environ.items() if k != "SEVENTY_EXPERT_DISK_THREADS"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = "from seventy import memory; from seventy.model import expert_disk; print(memory.EXPERT_DISK_THREADS, " \
           "expert_disk.THREADS)"
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=root, capture_output=True, text=True,
                         check=True).stdout
    assert out.split() == ["16", "16"]


def test_the_disk_tier_refusals(minicpm5_q4km, tmp_path):
    from seventy import memory

    folder, cfg = minicpm5_q4km
    assert memory.disk_problem(cfg, folder, 0.5, 0.0) is None
    assert memory.disk_problem(cfg, folder, 0.5, 0.5) is None
    assert "from 0 to 1" in memory.disk_problem(cfg, folder, 0.5, 1.5)
    assert "--expert-offload too" in memory.disk_problem(cfg, folder, 0.0, 0.5)
    assert memory.disk_problem(cfg, folder, 0.5, 0.5, "cpu") is None
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text((folder / "config.json").read_text())
    assert "GGUF" in memory.disk_problem(cfg, plain, 0.5, 0.5)


def test_the_engine_counts_host_memory_without_the_disk_share(minicpm5_q4km, monkeypatch):
    """The start check of host memory counts the experts that stay in host memory: a start that does not fit the
    free memory with every offloaded expert there fits with --expert-disk, and the error names the option."""
    from types import SimpleNamespace

    import torch

    from seventy import memory
    from seventy.engine import engine

    folder, cfg = minicpm5_q4km
    _, host = memory.offload_split(folder, cfg, 1, 0.5)
    ram, _, _ = memory.expert_disk_split(folder, cfg, 1, 0.5, 0.75)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory=32 << 30))
    monkeypatch.setattr(memory, "available_host_memory", lambda: (host + ram) // 2)
    start = lambda disk: SimpleNamespace(model=str(folder), draft_model=None, expert_offload=0.5, vision=True,
                                         expert_disk=disk)
    with pytest.raises(RuntimeError, match="larger --expert-disk"):
        engine._check_weights_fit(start(0.0), [0], cfg)
    engine._check_weights_fit(start(0.75), [0], cfg)
    with pytest.raises(RuntimeError, match="--expert-disk keeps in the model files"):
        engine._check_weights_fit(SimpleNamespace(**{**vars(start(0.5)), "expert_offload": 0.0}), [0], cfg)


def test_the_panel_plans_and_starts_the_disk_tier(minicpm5_q4km):
    """The plan of the Start page counts the experts in host memory with the disk share, the bytes left in the files
    and the staging bank; it refuses the disk share without experts in host memory; the start command has the
    option only with experts in host memory."""
    from seventy import memory
    from seventy.panel import planner
    from seventy.panel.supervisor import Settings
    from test_panel_families import fake_inventory

    folder, cfg = minicpm5_q4km
    inv = fake_inventory(1)
    base = planner.plan(Settings(model=str(folder), gpus=[0], expert_offload=0.5), inv)
    disk = planner.plan(Settings(model=str(folder), gpus=[0], expert_offload=0.5, expert_disk=0.75), inv)
    ram, staging, in_files = memory.expert_disk_split(folder, cfg, 1, 0.5, 0.75)
    assert not disk.get("errors") and disk["host_experts"] == ram < base["host_experts"]
    assert disk["disk_experts"] == in_files and disk["host_staging"] == staging and base["disk_experts"] == 0
    assert disk["weights"] == base["weights"]
    cpu = planner.plan(Settings(model=str(folder), gpus=[0], expert_offload=0.5, expert_disk=0.75,
                                expert_compute="cpu"), inv)
    assert not any("Experts on disk" in e for e in cpu.get("errors") or [])
    if not cpu.get("errors"):
        assert cpu["disk_experts"] == in_files and cpu["host_staging"] == staging
    s = Settings(model=str(folder), gpus=[0], expert_offload=0.5, expert_disk=0.75)
    assert s.command()[-2:] == ["--expert-disk", "0.75"]
    assert "--expert-disk" not in Settings(model=str(folder), gpus=[0], expert_disk=0.75).command()


def test_expert_prefetch_and_the_disk_tier_exclude_each_other(capsys, monkeypatch):
    """The decode prefetch copies experts from the host banks ahead of their step; a disk layer's host banks are the
    staging bank, which the tier fills only for the step that needs them. The command line refuses the two options
    together, and moe.link_prefetch links no disk layer."""
    import torch

    from seventy import __main__ as cli
    from seventy.model import moe

    args = ["engine", "--model", "/path/to/model", "--expert-offload", "0.5", "--expert-disk", "0.5",
            "--expert-prefetch", "2"]
    assert cli.main(args) == 1
    assert "--expert-prefetch copies experts from host memory" in capsys.readouterr().err

    def layer(disk):
        m = moe.MoE.__new__(moe.MoE)
        m.cache = type("Cache", (), {"stage": 2})()
        m.gates = type("Gates", (), {"n": 8})()
        m.device = torch.device("cuda")
        m.disk_layer = disk
        return m

    monkeypatch.setattr(torch, "empty", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: None)
    before = [layer(None) for _ in range(moe.PREFETCH_AHEAD)]
    plain, on_disk = layer(None), layer(object())
    assert moe.link_prefetch(before + [plain]) == 1 and before[0].prefetch_next is plain
    assert moe.link_prefetch(before + [on_disk]) == 0


DISK_FAMILIES = [("Qwen/Qwen3.8-Flash-Next", "qwen4exp", ("Q4_K", "IQ3_S", "Q8_0"), ("NVFP4", "BF16")),
                 ("openbmb/MiniCPM5-15B-A2.5B", "minicpm5_moe", ("Q4_K", "IQ2_XXS", "MXFP4"), ("BF16", "F16")),
                 ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "nemochonk", ("Q4_K", "IQ3_S", "F16", "MXFP4"),
                  ("BF16",)),
                 ("thinkingmachines/Inkling-2-Mini", "inkling2_loop", ("Q4_K", "IQ3_S", "Q8_0", "NVFP4"), ("F16",))]


def _expert_folder(path, arch: str, kinds: tuple, mtp_kind: str | None = None):
    """A sparse GGUF folder (no weights) whose layer i has routed gate and down experts of kinds[i], with an MTP layer
    of mtp_kind after them in the same file (100 norm tensors so that the file is not an MTP file)."""
    from test_panel_families import sparse_gguf

    path.mkdir()
    meta = {"general.architecture": arch, f"{arch}.block_count": len(kinds) + (mtp_kind is not None)}
    tensors = [(f"blk.{i}.ffn_{w}_exps.weight", (256, 64, 4), kind) for i, kind in enumerate(kinds)
               for w in ("gate", "down")]
    if mtp_kind is not None:
        meta[f"{arch}.nextn_predict_layers"] = 1
        tensors.append((f"blk.{len(kinds)}.ffn_up_exps.weight", (256, 64, 4), mtp_kind))
    tensors += [(f"blk.0.norm_{i}.weight", (256,), "F32") for i in range(100)]
    sparse_gguf(path / "model.gguf", meta, tensors)
    return path


@pytest.mark.parametrize("repo, arch, stored, converted", DISK_FAMILIES)
def test_the_disk_tier_takes_gguf_builds_whose_experts_load_as_stored(repo, arch, stored, converted, tmp_path):
    """--expert-disk takes a GGUF build of Qwen, MiniCPM5, Mistral 5 Nano or Inkling 2 whose routed experts the
    family's loader keeps as stored (block types; Nano's F16 too) or whose GEMM tiles the disk tier makes from the
    blocks (Nano's MXFP4, Inkling's NVFP4), and refuses a build with experts that load converted (float types to 16-bit
    stacks; Qwen's NVFP4 experts, whose separate gate and up tensors load as one NVFP4 stack), with the types in the
    reason; the MTP layer's experts do not count."""
    from seventy import memory
    from seventy.panel import models

    cfg = models.parse_config(models.catalog_facts()["configs"][repo])
    good = _expert_folder(tmp_path / "good", arch, stored, mtp_kind=converted[0])
    assert memory.gguf_expert_types(good) == frozenset(stored)
    assert memory.disk_refused_types(cfg, good) == [] and memory.disk_problem(cfg, good, 0.5, 0.5) is None
    for kind in converted:
        bad = _expert_folder(tmp_path / kind, arch, stored[:1] + (kind,))
        assert memory.disk_refused_types(cfg, bad) == [kind]
        why = memory.disk_problem(cfg, bad, 0.5, 1.0)
        assert why.startswith(f"reads GGUF experts as stored, and the {kind} experts of this build load converted")


def test_the_disk_tier_names_the_families_that_have_it():
    """A model of a family without the disk tier gets the families that have it; dense families are not named."""
    from seventy import memory
    from seventy.panel import models

    assert memory.expert_disk_families() == ["Qwen", "Mistral 5 Nano", "MiniCPM5", "Inkling 2"]
    cfg = models.parse_config(models.catalog_facts()["configs"]["openbmb/MiniCPM5-2B"])
    assert "Qwen, Mistral 5 Nano, MiniCPM5, Inkling 2" in memory.disk_problem(cfg, "/path/to/model", 0.5, 0.5)


def _disk_block(*cases) -> list:
    """diskBlock of the Start page (start.js) for (settings, details) cases, run with node."""
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path

    from seventy.panel import planner

    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    rule = re.search(r"\nfunction diskBlock\(s, d\) \{.*?\n\}\n", js, re.S).group(0)
    join = re.search(r"\nfunction listJoin\(items\) \{.*?\}\n", js).group(0)
    calls = "".join(f"out.push(diskBlock({json.dumps(s)}, {json.dumps(d)}));\n" for s, d in cases)
    script = join + rule + "const out = [];\n" + calls + "console.log(JSON.stringify(out));\n"
    return json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)


def test_the_start_page_names_the_expert_types_that_block_experts_on_disk():
    """Experts on disk is disabled with the reason: the family, the expert types that load converted, a checkpoint
    that is not GGUF, an NVFP4 checkpoint with CSF-coded block scales, no experts in host memory; open otherwise, also
    with the CPU computing the host experts."""
    on = {"expert_offload": 0.5}
    family, types, plain, ram, cpu, ok, csf = _disk_block(
        (on, {"expert_disk_family": False}),
        (on, {"expert_disk_family": True, "expert_disk": False, "expert_disk_types": ["BF16", "MXFP4"]}),
        (on, {"expert_disk_family": True, "expert_disk": False, "expert_disk_types": []}),
        ({}, {"expert_disk_family": True, "expert_disk": True}),
        ({**on, "expert_compute": "cpu"}, {"expert_disk_family": True, "expert_disk": True}),
        (on, {"expert_disk_family": True, "expert_disk": True}),
        (on, {"expert_disk_family": True, "expert_disk": False, "expert_disk_types": [], "expert_disk_csf": True,
              "expert_disk_nvfp4": "NVFP4"}))
    assert family.startswith("Only the mixture-of-experts models of Qwen, MiniCPM5, Mistral 5 Nano and Inkling 2")
    assert types.startswith("The BF16 and MXFP4 experts of this build load converted")
    assert plain == "Only the GGUF builds of this model have this option."
    assert ram.startswith("On with experts in host memory") and cpu is None and ok is None
    assert csf == ("This checkpoint keeps the block scales of its NVFP4 experts CSF-coded, and this option reads the "
                   "experts from the model files as stored.")


def test_the_disk_tier_takes_nvfp4_checkpoints_of_qwen_models(tmp_path):
    """A Qwen NVFP4 checkpoint (ModelOpt: experts with weight, weight_scale and weight_scale_2) can keep its offloaded
    experts in the safetensors files, also with --expert-compute cpu; not with CSF-coded scales, not for experts of
    another form (FP8 ModelOpt experts) and not for a family without NVFP4 disk reads (MiniCPM5)."""
    import dataclasses

    from safetensors.torch import save_file

    from seventy import memory
    from seventy.panel import models

    cfg = models.parse_config(models.catalog_facts()["configs"]["RadixArk/Qwen4-35B-A3B-NVFP4"])
    cfg = dataclasses.replace(cfg, quant=dataclasses.replace(cfg.quant, method="modelopt"))
    e = "model.language_model.layers.0.mlp.experts.0.gate_proj"

    def folder(name, tensors):
        f = tmp_path / name
        f.mkdir()
        save_file({k: torch.zeros(2, 2, dtype=torch.uint8) for k in tensors}, str(f / "model.safetensors"))
        return f

    nvfp4 = folder("nvfp4", [f"{e}.weight", f"{e}.weight_scale", f"{e}.weight_scale_2"])
    assert memory.disk_problem(cfg, nvfp4, 0.5, 0.5) is None
    assert memory.disk_problem(cfg, nvfp4, 0.5, 0.5, "cpu") is None
    csf = folder("csf", [f"{e}.weight", f"{e}.weight_scale.nvfp4_csf_fixed", f"{e}.weight_scale_2"])
    assert "CSF-coded" in memory.disk_problem(cfg, csf, 0.5, 0.5)
    fp8 = folder("fp8", [f"{e}.weight", f"{e}.weight_scale", f"{e}.input_scale"])
    assert "GGUF builds and NVFP4 checkpoints" in memory.disk_problem(cfg, fp8, 0.5, 0.5)
    cpm = models.parse_config(models.catalog_facts()["configs"]["openbmb/MiniCPM5-15B-A2.5B"])
    cpm = dataclasses.replace(cpm, quant=dataclasses.replace(cpm.quant, method="modelopt"))
    assert memory.disk_problem(cpm, nvfp4, 0.5, 0.5).endswith("model files of GGUF builds: give one of them")



def test_the_models_page_says_when_csf_coded_scales_block_experts_on_disk(flash_next_path):
    """nvidia's Qwen3.8 Flash-Next FP4-Local keeps the block scales of its NVFP4 experts CSF-coded: the model's details
    say so (expert_disk_csf), so the Start page gives that reason, not "only NVFP4 checkpoints"."""
    from seventy.panel import models

    d = models.check(flash_next_path).details
    assert d["expert_disk_family"] and d["expert_disk_nvfp4"] == "NVFP4"
    assert d["expert_disk"] is False and d["expert_disk_csf"] is True

def test_the_disk_tier_takes_mistral_mxfp4_checkpoints_of_nano(tmp_path):
    """Mistral's MXFP4 checkpoint of Mistral 5 Nano can keep its offloaded experts in the safetensors files; a Qwen
    model with MXFP4 experts in safetensors cannot (GGUF builds and NVFP4 checkpoints only)."""
    import dataclasses

    from safetensors.torch import save_file

    from seventy import memory
    from seventy.panel import models

    configs = models.catalog_facts()["configs"]
    nano = models.parse_config(configs["mistralai/NemoChonk-Nano-95B-A7B-Preview"])
    nano = dataclasses.replace(nano, quant=dataclasses.replace(nano.quant, method="mxfp4"))
    folder = tmp_path / "nano"
    folder.mkdir()
    save_file({"layers.1.experts.0.w1.weight": torch.zeros(2, 2, dtype=torch.uint8)}, str(folder / "model.safetensors"))
    assert memory.disk_problem(nano, folder, 0.5, 0.5) is None
    assert memory.disk_problem(nano, folder, 0.5, 0.5, "cpu") is None
    qwen = models.parse_config(configs["RadixArk/Qwen4-35B-A3B-NVFP4"])
    qwen = dataclasses.replace(qwen, quant=dataclasses.replace(qwen.quant, method="mxfp4"))
    assert "GGUF builds and NVFP4 checkpoints" in memory.disk_problem(qwen, folder, 0.5, 0.5)


def test_the_disk_tier_takes_inkling_nvfp4_checkpoints_with_mxfp8_layers(tmp_path):
    """The Inkling 2 checkpoint (ModelOpt NVFP4 experts stacked per layer with _weight_amax, MXFP8 experts in some
    layers) can keep its offloaded experts in the safetensors files, also with --expert-compute cpu, and the panel
    then shows Experts on disk for it."""
    import dataclasses

    from safetensors.torch import save_file

    from seventy import memory
    from seventy.panel import models

    cfg = models.parse_config(models.catalog_facts()["configs"]["thinkingmachines/Inkling-2-Mini"])
    cfg = dataclasses.replace(cfg, quant=dataclasses.replace(cfg.quant, method="modelopt"))
    folder = tmp_path / "inkling"
    folder.mkdir()
    nv, mx = "model.llm.layers.0.mlp.experts", "model.llm.layers.21.mlp.experts"
    tensors = {f"{nv}.w13_weight": torch.zeros(2, 2, dtype=torch.uint8),
               f"{nv}.w13_weight_amax": torch.zeros(2), f"{nv}.w13_weight_outer_scale_denominator": torch.ones(1),
               f"{mx}.w13_weight": torch.zeros(2, 2, dtype=torch.uint8),
               f"{mx}.w13_weight_scale": torch.zeros(2, 1, dtype=torch.uint8)}
    save_file(tensors, str(folder / "model.safetensors"))
    assert memory.nvfp4_experts(folder)
    assert memory.disk_problem(cfg, folder, 0.5, 0.5) is None
    assert memory.disk_problem(cfg, folder, 0.5, 1.0, "cpu") is None


def test_the_plan_turns_the_gpu_expert_cache_off_when_host_memory_does_not_hold_its_copies(minicpm5_q4km, monkeypatch):
    """--expert-compute cpu with the GPU expert cache on (--expert-cache on): the plan counts the copies of the GPU's
    experts in host memory (host_expert_cache). With free host memory that holds the experts with the copies (and
    memory.CPU_POOL_SPARE more) the cache stays on; with memory that holds them only without the copies, the plan is
    the one without the cache, with a warning, as the engine's start check decides. The prefix cache in host memory
    is off (host_cache_gib 0): its least size would also need free memory in the tight plans."""
    import dataclasses

    from seventy import memory
    from seventy.panel import planner
    from seventy.panel.supervisor import Settings
    from test_panel_families import fake_inventory

    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
    folder, _ = minicpm5_q4km
    inv = dataclasses.replace(fake_inventory(1), cpu_experts=True)
    s = Settings(model=str(folder), gpus=[0], expert_offload=0.5, expert_compute="cpu", expert_cache="on",
                 host_cache_gib=0)
    on = planner.plan(s, inv)
    assert not on["errors"] and on["host_expert_cache"] > 0 and "expert_cache_off" not in on, on["errors"]
    tight = dataclasses.replace(inv, ram_available=on["host_need"] - on["host_expert_cache"] // 2
                                + memory.CPU_POOL_SPARE)
    off = planner.plan(s, tight)
    assert not off["errors"] and off["expert_cache_off"] == on["host_expert_cache"], off["errors"]
    assert off["host_expert_cache"] == 0 and off["host_experts"] == on["host_experts"] - on["host_expert_cache"]
    assert any("GPU expert cache is off" in w for w in off["warnings"])
    short = planner.plan(s, dataclasses.replace(inv, ram_available=on["host_need"] // 4))
    assert short["host_short"] and "expert_cache_off" not in short


def test_the_plan_takes_the_expert_cache_setting(minicpm5_q4km, monkeypatch):
    """Settings.expert_cache in the plan of a MiniCPM5 GGUF build with --expert-compute cpu: no copies of the cache's
    experts in host memory with auto (the family's measured default for GGUF builds is off) and with off, the copies
    with on; the host experts without the copies are the same in all three. Another value is an error."""
    import dataclasses

    from seventy import memory
    from seventy.panel import planner
    from seventy.panel.supervisor import Settings
    from test_panel_families import fake_inventory

    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
    monkeypatch.setattr(memory, "EXPERT_CACHE", "on")
    folder, _ = minicpm5_q4km
    inv = dataclasses.replace(fake_inventory(1), cpu_experts=True)
    plans = {v: planner.plan(Settings(model=str(folder), gpus=[0], expert_offload=0.5, expert_compute="cpu",
                                      expert_cache=v), inv) for v in ("auto", "on", "off")}
    assert all(not p["errors"] for p in plans.values()), {v: p["errors"] for v, p in plans.items()}
    assert plans["auto"]["host_expert_cache"] == plans["off"]["host_expert_cache"] == 0
    assert plans["on"]["host_expert_cache"] > 0
    alone = plans["on"]["host_experts"] - plans["on"]["host_expert_cache"]
    assert plans["auto"]["host_experts"] == plans["off"]["host_experts"] == alone
    bad = planner.plan(Settings(model=str(folder), gpus=[0], expert_offload=0.5, expert_compute="cpu",
                                expert_cache="always"), inv)
    assert any("GPU expert cache" in e for e in bad["errors"])


def test_the_plan_keeps_the_gpu_expert_cache_only_where_host_memory_holds_it(monkeypatch):
    """planner.plan with a plan that has copies of the GPU expert cache (host_expert_cache): the plan with the cache
    when the free host memory less memory.CPU_POOL_SPARE holds host_need; else the plan without the cache, when that
    one is not short of host memory (expert_cache_off and a warning); else the plan with the cache and its error."""
    import dataclasses

    from seventy import memory
    from seventy.panel import planner
    from test_panel_families import fake_inventory

    GIB = 1 << 30
    calls = []

    def fake(s, inv, profiles=None, probes=None, cache=True):
        calls.append(cache)
        need = 30 * GIB if cache else 20 * GIB
        short = need > inv.ram_available - memory.CPU_POOL_SPARE
        return {"errors": ["host memory"] if short else [], "warnings": [], "host_need": need, "host_short": short,
                "host_expert_cache": 10 * GIB if cache else 0}

    monkeypatch.setattr(planner, "_plan", fake)
    inv = fake_inventory(1)
    for free, want in ((40 * GIB, "on"), (30 * GIB, "off"), (20 * GIB, "short")):
        calls.clear()
        p = planner.plan(None, dataclasses.replace(inv, ram_available=free))
        if want == "on":
            assert calls == [True] and p["host_expert_cache"] and "expert_cache_off" not in p
        elif want == "off":
            assert calls == [True, False] and p["expert_cache_off"] == 10 * GIB and not p["errors"]
            assert any("GPU expert cache is off" in w for w in p["warnings"])
        else:
            assert calls == [True, False] and p["host_short"] and "expert_cache_off" not in p
