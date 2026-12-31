"""The checks of `seventy engine` before it downloads or loads a model: the GPUs (from NVML), the split of the
model over the GPUs, and the memory of the weights (with the head copy of tied embeddings); the engine's own check of
the GPUs; the message when the KV cache does not fit; and the CPU threads of each engine process."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from conftest import RESERVE_MARGIN_21

from seventy import __main__ as cli
from seventy import memory
from seventy.config import load_config
from seventy.panel import hardware


def inventory(n=4, cc=(7, 0)):
    gpus = [hardware.Gpu(i, "Tesla V100-SXM2-32GB" if cc == (7, 0) else "NVIDIA A100-SXM4-40GB", f"u{i}",
                         f"00000000:{i:02x}:00.0", 32 << 30, cc) for i in range(n)]
    return hardware.Inventory("580", gpus, "cpu", 32, 128 << 30, 100 << 30, 1 << 40, "/")


@pytest.fixture
def gpus(monkeypatch):
    def use(inv, visible):
        monkeypatch.setattr(hardware, "inventory", lambda: inv)
        if visible is None:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    return use


def test_v100_gpus_pass(gpus):
    gpus(inventory(), "0,1,2,3")
    assert cli._gpu_problems(4) == []
    gpus(inventory(), "2,3")
    assert cli._gpu_problems(2) == []
    gpus(inventory(), None)
    assert cli._gpu_problems(1) == []


def test_other_gpus_are_refused_before_the_download(gpus):
    gpus(inventory(cc=(8, 0)), "0")
    assert any("not a V100" in p for p in cli._gpu_problems(1))


def test_missing_gpu_ids_and_counts(gpus):
    gpus(inventory(), "0,1,2,3,4,5,6,7")
    assert any("no GPU with id 4, 5, 6, 7" in p for p in cli._gpu_problems(8))
    gpus(inventory(), "0,1")
    assert any("only 2 are given" in p for p in cli._gpu_problems(4))
    gpus(inventory(), "0,1,2")
    assert cli._gpu_problems(3) == []
    gpus(inventory(8), "0,1,2,3,4,5")
    assert any("1, 2, 3, 4 or 8" in p for p in cli._gpu_problems(6))


def test_unknown_gpu_ids_and_no_nvml_are_left_to_the_engine(gpus):
    gpus(inventory(), "GPU-0a1b")
    assert cli._gpu_problems(1) == []
    broken = inventory()
    broken.error = "NVML is not available"
    gpus(broken, "0")
    assert cli._gpu_problems(1) == []


@pytest.mark.model
def test_split_over_8_gpus_is_refused(model_path):
    cfg = load_config(model_path)
    assert memory.split_problems(cfg, 4) == []
    assert any("4 attention KV heads do not split over 8 GPUs" in p for p in memory.split_problems(cfg, 8))
    assert memory.split_problems(cfg, 3) == []


def test_engine_stops_on_other_gpus(monkeypatch):
    from seventy.engine import engine

    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: SimpleNamespace(name="NVIDIA A100-SXM4-40GB", major=8, minor=0))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    with pytest.raises(RuntimeError, match=r"GPU 3 \(NVIDIA A100-SXM4-40GB\) has compute capability 8.0"):
        engine._check_gpus([0])


def test_usable_cpus_follows_a_cgroup_quota(tmp_path):
    from seventy.engine import distributed

    cores = len(os.sched_getaffinity(0))
    assert distributed.usable_cpus(str(tmp_path)) == cores
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert distributed.usable_cpus(str(tmp_path)) == cores
    (tmp_path / "cpu.max").write_text("150000 100000\n")
    assert distributed.usable_cpus(str(tmp_path)) == min(cores, 1)
    (tmp_path / "cpu.max").unlink()
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("200000\n")
    (tmp_path / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert distributed.usable_cpus(str(tmp_path)) == min(cores, 2)
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    assert distributed.usable_cpus(str(tmp_path)) == cores


def test_available_host_bytes_follows_cgroup_memory_limits(tmp_path):
    """Verify cgroup v2/v1 memory headroom, reclaimable page-cache subtraction, mountinfo roots, and zero limits.

    Covers unlimited and 'max' cgroups, v2 working-set subtraction of memory.stat inactive_file (including
    container caches exceeding limit and stale stats exceeding current), tighter ancestor limits, measured zero
    MemAvailable vs exhausted vs unreadable cgroups, v1 working-set subtraction of total_inactive_file, finite
    zero v1 limits, and subtree mounts with octal-escaped spaces.
    """
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       524288000 kB\nMemAvailable:   419430400 kB\n")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/user.slice/job.service\n")
    cg = tmp_path / "cgroup"
    leaf = cg / "user.slice" / "job.service"
    leaf.mkdir(parents=True)

    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 400 << 30

    (leaf / "memory.max").write_text("max\n")
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 400 << 30

    (leaf / "memory.max").write_text(f"{48 << 30}\n")
    (leaf / "memory.current").write_text(f"{8 << 30}\n")
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 40 << 30

    (leaf / "memory.max").write_text(f"{64 << 30}\n")
    (leaf / "memory.current").write_text(f"{50 << 30}\n")
    (leaf / "memory.stat").write_text(f"anon {30 << 30}\ninactive_file {20 << 30}\n")
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 34 << 30

    (leaf / "memory.current").write_text(f"{84 << 30}\n")
    (leaf / "memory.stat").write_text(f"inactive_file {28 << 30}\n")
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 8 << 30

    (leaf / "memory.current").write_text(f"{10 << 30}\n")
    (leaf / "memory.stat").write_text(f"inactive_file {15 << 30}\n")
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 64 << 30

    (leaf / "memory.stat").write_text("inactive_file not_a_number\n")
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 54 << 30

    (leaf / "memory.max").write_text(f"{48 << 30}\n")
    (leaf / "memory.current").write_text(f"{8 << 30}\n")
    (leaf / "memory.stat").unlink()

    (cg / "user.slice" / "memory.max").write_text(f"{32 << 30}\n")
    (cg / "user.slice" / "memory.current").write_text(f"{18 << 30}\n")
    (cg / "user.slice" / "memory.stat").write_text(f"inactive_file {6 << 30}\n")
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 20 << 30

    zero_meminfo = tmp_path / "meminfo_zero"
    zero_meminfo.write_text("MemTotal:       524288000 kB\nMemAvailable:   0 kB\n")
    assert memory.available_host_memory(str(cg), str(proc_cg), str(zero_meminfo)) == 0
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(zero_meminfo)) == 0

    (leaf / "memory.current").write_text(f"{48 << 30}\n")
    assert memory.available_host_memory(str(cg), str(proc_cg), str(meminfo)) == 0
    assert memory.available_host_memory(str(tmp_path / "none"), str(tmp_path / "none"), str(tmp_path / "none")) is None

    (leaf / "memory.max").unlink()
    (cg / "user.slice" / "memory.max").unlink()
    proc_cg.write_text("3:memory:/group/leaf\n")
    v1_root = cg / "memory"
    v1_parent = v1_root / "group"
    v1_leaf = v1_parent / "leaf"
    v1_leaf.mkdir(parents=True)
    (v1_root / "memory.limit_in_bytes").write_text(f"{1 << 62}\n")
    (v1_parent / "memory.limit_in_bytes").write_text(f"{4 << 30}\n")
    (v1_parent / "memory.usage_in_bytes").write_text(f"{3 << 30}\n")
    (v1_leaf / "memory.limit_in_bytes").write_text(f"{4 << 30}\n")
    (v1_leaf / "memory.usage_in_bytes").write_text(f"{2 << 30}\n")
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 1 << 30

    (v1_parent / "memory.usage_in_bytes").write_text(f"{4 << 30}\n")
    (v1_parent / "memory.stat").write_text(f"inactive_file {1 << 30}\ntotal_inactive_file {3 << 30}\n")
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 2 << 30

    (v1_leaf / "memory.limit_in_bytes").write_text("0\n")
    (v1_leaf / "memory.usage_in_bytes").write_text("0\n")
    assert memory.available_host_memory(str(cg), str(proc_cg), str(meminfo)) == 0
    assert memory.available_host_bytes(str(cg), str(proc_cg), str(meminfo)) == 0

    other_mp = tmp_path / "other_cg"
    other_mp.mkdir()
    sub_mp = tmp_path / "sub cg"
    sub_job = sub_mp / "job"
    sub_job.mkdir(parents=True)
    (sub_mp / "memory.max").write_text("max\n")
    (sub_job / "memory.max").write_text(f"{1 << 30}\n")
    (sub_job / "memory.current").write_text(f"{768 << 20}\n")
    (sub_job / "memory.stat").write_text(f"inactive_file {256 << 20}\n")
    sub_proc = tmp_path / "sub_proc_cgroup"
    sub_proc.write_text("0::/tenant/job\n")
    sub_mountinfo = tmp_path / "sub_mountinfo"
    escaped_mp = str(sub_mp).replace(" ", r"\040")
    sub_mountinfo.write_text(
        f"41 20 0:29 /unrelated {other_mp} rw,nosuid - cgroup2 cgroup2 rw\n"
        f"42 20 0:30 /tenant {escaped_mp} rw,nosuid - cgroup2 cgroup2 rw\n"
    )
    assert memory.available_host_bytes(str(sub_mp), str(sub_proc), str(meminfo), str(sub_mountinfo)) == 512 << 20

    space_leaf = tmp_path / "cg_space"
    space_dir = space_leaf / "batch "
    space_dir.mkdir(parents=True)
    (space_leaf / "batch").mkdir()
    (space_dir / "memory.max").write_text("4096\n")
    (space_dir / "memory.current").write_text("1024\n")
    space_proc = tmp_path / "space_proc"
    space_proc.write_bytes(b"0::/batch \n")
    small_meminfo = tmp_path / "small_meminfo"
    small_meminfo.write_text("MemTotal:       2097152 kB\nMemAvailable:   1048576 kB\n")
    assert memory.available_host_memory(str(space_leaf), str(space_proc), str(small_meminfo)) == 3072

    raw_mountinfo = tmp_path / "raw_mountinfo"
    raw_mountinfo.write_bytes(
        b"41 20 0:29 /bad\xff " + os.fsencode(other_mp) + b"/bad\xff rw - tmpfs tmpfs rw\n"
        + b"42 20 0:30 /tenant " + os.fsencode(sub_mp).replace(b" ", b"\\040") + b" rw,nosuid - cgroup2 cgroup2 rw\n"
    )
    raw_proc = tmp_path / "raw_proc"
    raw_proc.write_bytes(b"4:pids:/ignored/\xffname\n0::/tenant/job\n")
    assert memory.available_host_memory(str(sub_mp), str(raw_proc), str(meminfo), str(raw_mountinfo)) == 512 << 20

    cr_leaf = tmp_path / "cg_cr"
    cr_dir = cr_leaf / "batch\r"
    cr_dir.mkdir(parents=True)
    (cr_dir / "memory.max").write_text("4096\n")
    (cr_dir / "memory.current").write_text("1024\n")
    cr_proc = tmp_path / "cr_proc"
    cr_proc.write_bytes(b"0::/batch\r\n")
    assert memory.available_host_memory(str(cr_leaf), str(cr_proc), str(small_meminfo)) == 3072


@pytest.mark.parametrize("ctrl", [b"\r", b"\x0b", b"\x0c"])
def test_cgroup_mountinfo_preserves_control_bytes_in_paths(tmp_path, ctrl):
    """Mountinfo paths containing literal CR, VT, or FF control bytes must not split on Python whitespace."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       2097152 kB\nMemAvailable:   1048576 kB\n")
    mp = tmp_path / os.fsdecode(b"mp" + ctrl + b"dir")
    mp_bytes = os.fsencode(mp)
    leaf = mp / "job"
    leaf.mkdir(parents=True)
    (mp / "memory.max").write_text("max\n")
    (leaf / "memory.max").write_text("4096\n")
    (leaf / "memory.current").write_text("1024\n")
    proc_cg = tmp_path / "proc_cg"
    proc_cg.write_bytes(b"0::/tenant/job\n")
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_bytes(b"42 20 0:30 /tenant " + mp_bytes + b" rw,nosuid - cgroup2 cgroup2 rw\n")
    assert memory.available_host_memory(str(mp), str(proc_cg), str(meminfo), str(mountinfo)) == 3072


def test_offload_check_rejects_measured_zero_host_memory(monkeypatch):
    """The host memory check of --expert-offload: no host memory stops the start; with --expert-compute cpu, the
    layers that the CPU computes (memory.cpu_expert_layers) count without GPU slot copies, as in the plan."""
    from seventy.engine import engine

    split = []
    monkeypatch.setattr(memory, "offload_split", lambda path, cfg, tp, offload, cpu_layers=frozenset(),
                        pool_layers=frozenset(): (
        split.append(cpu_layers) or (10 << 30, 4 << 30)))
    monkeypatch.setattr(memory, "can_offload", lambda cfg, path: True)
    monkeypatch.setattr(memory, "host_table_bytes", lambda path: 0)
    monkeypatch.setattr(memory, "available_host_memory", lambda: 0)
    monkeypatch.setattr(memory, "cpu_expert_layers", lambda path, cfg=None: memory.CpuExpertLayers(
        frozenset({3}), frozenset({3, 4}), ("Q4_K",)))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=32 << 30))
    config = SimpleNamespace(model="m", draft_model=None, expert_offload=0.5, vision=True)
    with pytest.raises(RuntimeError, match=r"0\.0 GiB is available"):
        engine._check_weights_fit(config, [0], tiny_config(False))
    with pytest.raises(RuntimeError, match=r"0\.0 GiB is available"):
        engine._check_weights_fit(SimpleNamespace(**vars(config), expert_compute="cpu"), [0], tiny_config(False))
    assert split == [frozenset(), frozenset({3})]


def test_the_gpu_expert_cache_turns_off_when_host_memory_does_not_hold_its_copies(monkeypatch):
    """With --expert-compute cpu the host memory check counts the copies of the GPU expert pool's experts. A start
    whose host memory holds them (and memory.CPU_POOL_SPARE more) keeps the pool; a start whose host memory holds
    the experts only without the copies turns the pool off with a note (memory.cpu_pool_off, also for the worker
    processes: SEVENTY_CPU_EXPERT_POOL); a start that holds neither stops."""
    from seventy import fallbacks
    from seventy.engine import distributed, engine

    def split(path, cfg, tp, offload, cpu_layers=frozenset(), pool_layers=frozenset()):
        return 1 << 30, (8 << 30) if pool_layers else (4 << 30)

    monkeypatch.setattr(memory, "offload_split", split)
    monkeypatch.setattr(memory, "can_offload", lambda cfg, path: True)
    monkeypatch.setattr(memory, "host_table_bytes", lambda path: 0)
    monkeypatch.setattr(memory, "cpu_expert_layers", lambda path, cfg=None: memory.CpuExpertLayers(
        frozenset({3}), frozenset({3, 4}), (), frozenset({3})))
    monkeypatch.setattr(distributed, "memory_cap", lambda i, utilization, limit: 32 << 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=32 << 30))
    monkeypatch.setattr(fallbacks, "_reasons", {})
    config = SimpleNamespace(model="m", draft_model=None, expert_offload=0.5, vision=True, expert_compute="cpu")
    for free, pool in ((20 << 30, "all"), (10 << 30, "off")):
        monkeypatch.setenv("SEVENTY_CPU_EXPERT_POOL", "all")
        monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
        monkeypatch.setattr(memory, "available_host_memory", lambda free=free: free)
        engine._check_weights_fit(config, [0], tiny_config(False))
        assert memory.CPU_EXPERT_POOL == pool and os.environ["SEVENTY_CPU_EXPERT_POOL"] == pool, free
    assert any("GPU expert cache is off" in line for line in fallbacks.taken())
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
    monkeypatch.setattr(memory, "available_host_memory", lambda: 3 << 30)
    with pytest.raises(RuntimeError, match=r"3\.0 GiB is available"):
        engine._check_weights_fit(config, [0], tiny_config(False))


def test_weights_check_counts_the_dense_weights_in_q8_with_dense_q8(monkeypatch):
    """With --dense-q8 (SEVENTY_DENSE_Q8=1) the weights check counts the dense weights in Q8_0 blocks
    (memory.dense_q8_change, the plan's term): a start whose weights fit the GPU only in that form starts; without
    the option it stops before the load."""
    from seventy.engine import distributed, engine

    monkeypatch.setattr(memory, "start_weights", lambda *a, **k: 30 << 30)
    monkeypatch.setattr(memory, "dense_q8_change", lambda path, cfg, tp, mtp=False: -(2 << 30), raising=False)
    monkeypatch.setattr(memory, "host_table_bytes", lambda path: 0)
    cap = (29 << 30) + memory.start_minimum(None)
    monkeypatch.setattr(distributed, "memory_cap", lambda i, utilization, limit: cap)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=32 << 30))
    config = SimpleNamespace(model="m", draft_model=None, expert_offload=0.0, vision=True)
    monkeypatch.setenv("SEVENTY_DENSE_Q8", "1")
    engine._check_weights_fit(config, [0], tiny_config(False))
    monkeypatch.setenv("SEVENTY_DENSE_Q8", "0")
    with pytest.raises(RuntimeError, match=r"not fit on 1 GPU: it needs about 30\.0 GiB per GPU"):
        engine._check_weights_fit(config, [0], tiny_config(False))


def test_weights_check_counts_the_gpu_memory_of_the_lora_adapters(monkeypatch):
    """The weights check counts the GPU memory of the LoRA adapters as the plan does (memory.lora_adapter_bytes:
    the --lora-memory room, or the adapters of --lora-modules, and the runtime's tables): a start whose weights fit
    the GPU only without that memory stops before the load, not after it (the KV cache check after the load)."""
    from seventy.engine import distributed, engine

    monkeypatch.setattr(memory, "start_weights", lambda *a, **k: 28 << 30)
    monkeypatch.setattr(memory, "host_table_bytes", lambda path: 0)
    monkeypatch.setattr(memory, "lora_sizes", lambda model, adapters: [512 << 20 for _ in adapters])
    cap = (29 << 30) + memory.start_minimum(None)
    monkeypatch.setattr(distributed, "memory_cap", lambda i, utilization, limit: cap)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=32 << 30))
    base = dict(model="m", draft_model=None, expert_offload=0.0, vision=True)
    engine._check_weights_fit(SimpleNamespace(**base), [0], tiny_config(False))
    engine._check_weights_fit(SimpleNamespace(**base, lora_memory_gib=0.5), [0], tiny_config(False))
    engine._check_weights_fit(SimpleNamespace(**base, lora_modules=(("a", "/path/a"),)), [0], tiny_config(False))
    with pytest.raises(RuntimeError, match=r"not fit on 1 GPU: it needs about 30\.0 GiB per GPU"):
        engine._check_weights_fit(SimpleNamespace(**base, lora_memory_gib=2.0 - 22 / 1024), [0], tiny_config(False))
    with pytest.raises(RuntimeError, match=r"not fit on 1 GPU: it needs about 29\.5 GiB per GPU"):
        engine._check_weights_fit(SimpleNamespace(**base, lora_modules=(("a", "/a"), ("b", "/b"), ("c", "/c"))),
                                  [0], tiny_config(False))


def test_host_check_counts_the_logits_buffer_and_the_gguf_embedding_table(tmp_path, monkeypatch):
    """The page-locked host memory besides the experts (memory.host_memory, the rule of the engine's check and of the
    panel's figure): rank 0's buffer of the logits of whole prompts (the profile run made 513 rows with 8 streams:
    0.38 GiB for Inkling 2 Mini, 0.25 GiB for MiniCPM5; the rule counts the most rows that a prompt step or a verify
    step outside the CUDA graphs can have) and the block-quantized embedding table of a GGUF model (none for a family
    that keeps its tables in FP16 on the GPUs). The engine refuses a start whose experts and buffers do not fit."""
    import json

    from test_gguf import write_gguf

    from seventy.engine import engine

    cfg = tiny_config(False, vocab=1 << 16)
    row = (1 << 16) * 4
    assert memory.host_logits_bytes(cfg) == 519 * row
    assert memory.host_logits_bytes(cfg, 64, 15) == 64 * 16 * row
    assert memory.host_logits_bytes(cfg, 1, 0) == memory.PROMPT_LOGPROBS_CHUNK * row
    for name, rows in (("inkling", 201024), ("minicpm5", 130560)):
        assert 513 * rows * 4 < memory.host_logits_bytes(tiny_config(False, rows)) < 1.02 * 513 * rows * 4, name
    assert memory.draft_tokens(cfg, None) == 0 and memory.draft_tokens(cfg, "mtp", 5) == 5
    drafters = {"DFlash2": {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 16}},
                "DSpark": {"architectures": ["Qwen3DSparkModel"], "block_size": 8}}
    for method, raw in drafters.items():
        assert memory.drafter_method(raw) == method, raw
        (tmp_path / method).mkdir()
        (tmp_path / method / "config.json").write_text(json.dumps(raw))
    assert memory.draft_tokens(cfg, str(tmp_path / "DFlash2")) == 15
    assert memory.draft_tokens(cfg, str(tmp_path / "DSpark")) == 8
    with pytest.raises(memory.UnreadableFile, match="the drafter .*none cannot be read"):
        memory.draft_tokens(cfg, str(tmp_path / "none"))
    table = bytes(68 * 32)
    for arch, host in (("qwen35", 68 * 32), ("inkling2_loop", 0)):
        folder = tmp_path / arch
        folder.mkdir()
        write_gguf(folder / "model.gguf", {"general.architecture": arch},
                   [("token_embd.weight", (64, 32), "Q8_0", table)])
        assert memory.gguf_host_embedding_bytes(folder) == host, arch
        tensors = [("token_embd.weight", (64, 32), "Q8_0"), ("output.weight", (64, 32), "Q8_0")]
        assert memory.gguf_gpu_bytes(tensors, memory.gguf_tables_on_gpu(arch))[1] == host, arch
        assert memory.host_memory(folder, cfg, 1 << 30) == (1 << 30, host, 519 * row, 0)
    assert memory.gguf_host_embedding_bytes(tmp_path / "DFlash2") == 0
    pinned = memory.host_memory(tmp_path / "qwen35", cfg, 4 << 30, 8, 3)
    assert pinned.total == (4 << 30) + pinned.buffers and pinned.buffers == 68 * 32 + 519 * row
    monkeypatch.setattr(memory, "offload_split", lambda path, cfg, tp, offload, cpu_layers=frozenset(),
                        pool_layers=frozenset(): (
        10 << 30, 4 << 30))
    monkeypatch.setattr(memory, "can_offload", lambda cfg, path: True)
    monkeypatch.setattr(memory, "host_table_bytes", lambda path: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=32 << 30))
    config = SimpleNamespace(model=str(tmp_path / "qwen35"), draft_model="mtp", mtp_tokens=3, expert_offload=0.5,
                             vision=True, max_num_seqs=8)
    monkeypatch.setattr(memory, "available_host_memory", lambda: pinned.total)
    engine._check_weights_fit(config, [0], cfg)
    monkeypatch.setattr(memory, "available_host_memory", lambda: pinned.total - 1)
    with pytest.raises(RuntimeError, match=r"its embedding table and logits buffer 0\.1 GiB"):
        engine._check_weights_fit(config, [0], cfg)


def test_share_cpus_splits_the_cpus_and_keeps_omp_num_threads(monkeypatch):
    from seventy.engine import distributed

    before = torch.get_num_threads()
    try:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        distributed.share_cpus(4)
        assert torch.get_num_threads() == max(1, distributed.usable_cpus() // 4)
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        torch.set_num_threads(5)
        distributed.share_cpus(4)
        assert torch.get_num_threads() == 5
    finally:
        torch.set_num_threads(before)


def tiny_config(tied: bool, vocab: int = 1 << 20):
    """A small text config of the qwen3_5 architecture (hidden 1024) with a large vocabulary, with or without tied
    embeddings."""
    from seventy.config import parse_config

    t = {"model_type": "qwen3_5_text", "attn_output_gate": True, "head_dim": 256, "hidden_act": "silu",
         "hidden_size": 1024, "intermediate_size": 4096, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
         "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 4,
         "linear_num_value_heads": 8, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
         "num_attention_heads": 8, "num_hidden_layers": 4, "num_key_value_heads": 4, "rms_norm_eps": 1e-6,
         "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                             "mrope_section": [11, 11, 10], "mrope_interleaved": True},
         "vocab_size": vocab, "dtype": "bfloat16", "tie_word_embeddings": tied}
    return parse_config({"architectures": ["Qwen3_5ForCausalLM"], "text_config": t})


def test_tied_embeddings_add_the_head_copy():
    assert memory.tied_head_bytes(tiny_config(True), 1) == (1 << 20) * 1024 * 2
    assert memory.tied_head_bytes(tiny_config(True), 4) == (1 << 20) * 1024 * 2 // 4
    assert memory.tied_head_bytes(tiny_config(False), 1) == 0


def test_weights_check_counts_the_head_copy_of_tied_embeddings(monkeypatch):
    from seventy.engine import engine

    monkeypatch.setattr(memory, "checkpoint_bytes", lambda path: 15 << 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=16 << 30))
    config = SimpleNamespace(model="m", draft_model=None)
    engine._check_weights_fit(config, [0], tiny_config(False))
    with pytest.raises(RuntimeError, match=r"the model does not fit on 1 GPU: it needs about 17.0 GiB per GPU"):
        engine._check_weights_fit(config, [0], tiny_config(True))


def test_kv_shortage_names_the_numbers_and_the_options():
    short = memory.kv_shortage(2 << 30, 3 << 30, 8, 24)
    assert "2.0 GiB is left after the weights and the activation reserve" in short
    assert "the state of 8 streams and 24 prefix-cache entries takes 3.0 GiB" in short
    assert "--max-num-seqs" in short and "--no-prefix-cache" in short and "--gpus" in short
    over = memory.kv_shortage(-(1 << 29), 1 << 30, 8, 24)
    assert "take 0.5 GiB more than the budget of the smallest GPU" in over and "--max-num-seqs" in over
    streams_only = memory.kv_shortage(1 << 30, 2 << 30, 8, 0)
    assert "--max-num-seqs" in streams_only and "--no-prefix-cache" not in streams_only
    assert "--expert-offload" in short
    dense = memory.kv_shortage(1 << 30, 2 << 30, 8, 0, offload=False)
    assert "--prefill-budget" in dense and "--expert-offload" not in dense


def test_weights_check_keeps_room_for_the_cuda_context_and_the_activations(monkeypatch):
    """Weights that fit the GPU's memory but leave less than memory.start_minimum (a 16 GB V100 with MiniCPM5 GGUF Q8_0
    and its DSpark drafter: 15.7 GiB of 15.8 GiB) stop the start with the options that apply, instead of a CUDA
    out-of-memory error while the drafter loads. The minimum is the least memory outside the weights of the measured
    starts (458,907,136 bytes: MiniCPM5-1B Q4 on one V100 without a drafter), the least memory that measured starts
    mapped beyond their allocations (memory.START_FRAGMENTATION; the 2.1 margin of 512 MiB for the 2.1 starts that
    these sizes come from) and the memory kept outside PyTorch's pool (memory.SERVE_KEEP), or a reserve set by
    hand."""
    from seventy.engine import engine

    sizes = {"m": int(14.9 * 2**30), "d": int(0.8 * 2**30)}
    monkeypatch.setattr(memory, "checkpoint_bytes", lambda path: sizes[path])
    monkeypatch.setattr(memory, "drafter_config", lambda path: {"path": path})
    monkeypatch.setattr(memory, "head_in_fp16", lambda cfg, path, dense_q8=False: False)
    monkeypatch.setattr(memory, "drafter_gpu_bytes", lambda raw, cfg, tp=1, fp16_head=True: sizes[raw["path"]] // tp)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: SimpleNamespace(total_memory=int(15.77 * 2**30)))
    monkeypatch.setattr(memory, "can_offload", lambda cfg, path: True)
    assert memory.start_minimum() == 458_907_136 + RESERVE_MARGIN_21 + memory.SERVE_KEEP
    assert memory.start_minimum(256 << 20) == 458_907_136 + (256 << 20)
    plain = SimpleNamespace(model="m", draft_model=None)
    with pytest.raises(RuntimeError, match=r"it needs about 14\.9 GiB per GPU, and a start needs about 0\.9 GiB more"):
        engine._check_weights_fit(plain, [0], tiny_config(False))
    engine._check_weights_fit(SimpleNamespace(model="m", draft_model=None, activation_reserve_gib=0.25), [0],
                              tiny_config(False))
    sizes["m"] = int(14.7 * 2**30)
    engine._check_weights_fit(plain, [0], tiny_config(False))
    with pytest.raises(RuntimeError, match=r"the model and the drafter do not fit on 1 GPU: they need about 15\.5 GiB "
                                           r"per GPU, and a start needs about 0\.9 GiB more") as e:
        engine._check_weights_fit(SimpleNamespace(model="m", draft_model="d"), [0], tiny_config(False))
    assert "--gpus" in str(e.value) and "--expert-offload" in str(e.value) and "no drafter" in str(e.value)
    sizes["m"] = int(15.2 * 2**30)
    monkeypatch.setattr(memory, "can_offload", lambda cfg, path: False)
    with pytest.raises(RuntimeError, match=r"the model does not fit on 1 GPU: it needs about 15\.2 GiB") as e:
        engine._check_weights_fit(plain, [0], tiny_config(False))
    assert "--expert-offload" not in str(e.value) and "drafter" not in str(e.value)
    engine._check_weights_fit(plain, [0, 1], tiny_config(False))


def test_activation_shortage_names_the_numbers_and_the_options():
    text = memory.activation_shortage(int(14.2 * 2**30), int(15.8 * 2**30), 8192, True, False, True)
    assert "the weights and the drafter take 14.2 GiB of the 15.8 GiB of the GPU" in text
    assert "one prompt step of 8,192 tokens or the largest image needs more than the 1.6 GiB that is left" in text
    assert "--prefill-budget, for example 4096" in text and "--gpus" in text and "--no-vision" in text
    assert "no drafter" in text and "--expert-offload" not in text
    text = memory.activation_shortage(1 << 30, 2 << 30, 512, False, True, False)
    assert "the weights take" in text and "--expert-offload" in text and "example 512" in text
    assert "--no-vision" not in text and "drafter" not in text


def test_out_of_memory_in_the_profile_run_stops_with_the_options(monkeypatch):
    """A CUDA out-of-memory error in the profile run of the activation memory (MiniCPM5 BF16 or Inkling 2 Mini with
    DFlash2 on two 16 GB V100s) ends the start with the activation_shortage message. The fake engine is on the CPU,
    so the CUDA memory counters are stubs (with CUDA started by an earlier test, the real ones refuse a CPU device)."""
    from seventy.engine.engine import Engine

    def build(*args):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 108.00 MiB")

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (1 << 30, 16 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(memory, "can_offload", lambda cfg, path: False)
    config = SimpleNamespace(prefill_budget=8192, max_model_len=65536, max_num_seqs=8, block_size=16,
                             cuda_graphs=True, expert_offload=0.0, model="m")
    fake = SimpleNamespace(config=config, device=torch.device("cpu"), _build=build, drafter=object(), vision=True,
                           model_config=tiny_config(False))
    with pytest.raises(RuntimeError, match=r"not enough GPU memory for the activations: the weights and the drafter "
                                           r"take 15\.0 GiB of the 16\.0 GiB") as e:
        Engine._measure_reserve(fake)
    assert "--prefill-budget, for example 4096" in str(e.value) and "OutOfMemoryError" not in str(e.value)


def test_profile_prompts_fill_the_prefill_budget_with_prompts_that_fit_the_context():
    """The profile run's prompts: the prefill budget in one prompt with prompt_logprobs (at most the chunk) and the
    rest; with a context shorter than the budget, prompts of the longest length, as many as the streams take. The
    scheduler runs at most as many prompts in a step as the streams: when the prompts are more, a step of the most
    rows that the streams can take follows (one stream: one prompt of the whole budget, as one request without
    prompt_logprobs makes)."""
    from seventy.engine.engine import profile_prompts

    assert profile_prompts(8192, 262144, 8, 512) == [512, 7680]
    assert profile_prompts(256, 262144, 8, 512) == [256]
    assert profile_prompts(8192, 2048, 8, 512) == [512, 2047, 2047, 2047, 1539]
    assert profile_prompts(8192, 512, 4, 512) == [511, 511, 511, 511]
    assert profile_prompts(8192, 2, 1, 512) == [1]
    assert profile_prompts(8192, 262144, 1, 512) == [512, 8192]
    assert profile_prompts(8192, 4097, 2, 512) == [512, 4096, 4096, 4096]
    assert profile_prompts(8192, 2048, 2, 512) == [512, 2047, 2047, 2047]
    for streams in (1, 2, 3, 8):
        for context in (2, 600, 2048, 4097, 8192, 262144):
            sizes = profile_prompts(8192, context, streams, 512)
            steps = [sum(sizes[i:i + streams]) for i in range(0, len(sizes), streams)]
            assert max(steps) == min(8192, streams * (context - 1)), (streams, context, sizes)
    assert profile_prompts(8192, 262144, 8, 512, single=True) == [512, 8192]
    assert profile_prompts(8192, 2048, 8, 512, single=True) == [512, 2047]


def test_a_small_kv_cache_gets_a_warning_with_the_stream_state():
    """Inkling 2 Mini NVFP4 on two 16 GB V100s with 8 streams started with 5,456 KV tokens per GPU and no word about
    it; the start now says that fewer streams give the KV cache more memory."""
    text = memory.small_kv_warning(5456, 1_048_576, 8, 85 << 20)
    assert "only 5,456 tokens on each GPU, less than 32,768" in text
    assert "--max-num-seqs, now 8" in text and "85 MiB" in text
    assert memory.small_kv_warning(56_112, 1_048_576, 2, 85 << 20) is None
    assert memory.small_kv_warning(4096, 4096, 8, 1 << 20) is None
    assert "--max-num-seqs" not in memory.small_kv_warning(2048, 1_048_576, 1, 1 << 20)


def test_out_of_memory_while_loading_says_does_not_fit(monkeypatch):
    """A CUDA out-of-memory error while the model or the drafter loads ends as a plain "does not fit on N GPUs" error
    with the options (unsloth's Nano UD-IQ2_XXS with MTP on one 32 GB GPU passed the weights check and ran out of
    memory while the MTP layer loaded)."""
    from seventy.engine import engine

    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: int(30.09 * 2**30))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=int(31.73 * 2**30)))
    monkeypatch.setattr(memory, "can_offload", lambda cfg, path: True)
    config = SimpleNamespace(model="m", draft_model="mtp", expert_offload=0.0)
    with pytest.raises(RuntimeError) as e:
        with engine._plain_load_shortage("the drafter", config, 1, None, torch.device("cpu")):
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.50 GiB")
    assert str(e.value) == ("the model and the drafter do not fit on 1 GPU: loading the drafter ran out of GPU memory "
                            "with 30.1 GiB of the GPU's 31.7 GiB in use; use more GPUs (--gpus), a part of the experts "
                            "in host memory (--expert-offload) or no drafter")


def test_an_unreadable_checkpoint_file_stops_the_byte_counts(tmp_path):
    """The memory model's byte counts read every safetensors header of a checkpoint: a file whose header cannot be
    read (a partial download) raises UnreadableFile with its name (it counted 0 bytes, so plans and the start's
    checks were too small)."""
    import struct

    from seventy import memory

    header = json.dumps({"model.layers.0.mlp.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]}})
    good = tmp_path / "model-00001-of-00002.safetensors"
    good.write_bytes(struct.pack("<Q", len(header)) + header.encode() + bytes(32))
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(struct.pack("<Q", 4096) + b'{"model.lay')
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "model.layers.0.mlp.weight": good.name, "model.layers.1.mlp.weight": "model-00002-of-00002.safetensors"}}))
    with pytest.raises(memory.UnreadableFile, match="model-00002-of-00002.safetensors cannot be read"):
        memory._tensor_bytes(tmp_path, lambda name: True)


def test_the_profile_runs_one_repeated_token_and_tokens_that_spread_over_the_experts():
    """The reserve's profile step runs twice (Engine._measure_reserve): once with one token repeated, once with
    engine.profile_tokens spread, plain tokens of the lower half of the vocabulary (at most 100,000), each profile
    prompt with tokens of its own, so that a mixture of experts routes the rows to many experts; the larger peak
    counts. A small vocabulary keeps the tokens in its lower half too."""
    from seventy.engine.engine import PROFILE_TOKEN, profile_tokens

    assert profile_tokens(5, 0, 151_936, False) == [PROFILE_TOKEN] * 5
    first, second = profile_tokens(8192, 0, 248_320, True), profile_tokens(8192, 1, 248_320, True)
    assert min(first) >= PROFILE_TOKEN and max(first) < 100_000 and len(set(first)) == 8192 and first != second
    small = profile_tokens(4096, 0, 32_000, True)
    assert min(small) >= PROFILE_TOKEN and max(small) < 16_000
    tiny = profile_tokens(64, 0, 256, True)
    assert min(tiny) >= 64 and max(tiny) < 128


def test_the_qwen_vision_probe_is_the_largest_image(tmp_path):
    """Family.vision_probes (the Qwen towers): one image with the most merged patches that the largest area holds,
    whose peak the engine scales to that area (Engine._vision_peak): 4,096 x 4,096 pixels (128 x 128 patches of 32
    pixels) for 16,777,216 pixels; 2,800 x 2,800 for 7,840,000 pixels of 28-pixel patches."""
    import json

    from seventy import families

    qwen = families.named("qwen")
    probes, largest = qwen.vision_probes(None, tmp_path, None)
    assert largest == 16_777_216 and [p.shape for p in probes] == [(4096, 4096, 3)]
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({"patch_size": 14, "merge_size": 2,
                                                                  "max_pixels": 7_840_000}))
    probes, largest = qwen.vision_probes(None, tmp_path, None)
    assert largest == 7_840_000 and [p.shape for p in probes] == [(2800, 2800, 3)]
    probes, largest = qwen.vision_probes(None, tmp_path, 1_000_000)
    rows, cols = probes[0].shape[0] // 28, probes[0].shape[1] // 28
    assert largest == 1_000_000 and rows * cols == 1_000_000 // 784


def test_a_start_without_max_num_seqs_plans_for_the_most_automatic_streams(monkeypatch):
    """Without --max-num-seqs (EngineConfig.max_num_seqs None) the engine takes its stream count after the profile
    run (memory.engine_streams of the measured budget). Before that, the profile prompts, the profile run's small
    cache (its scheduler and CUDA graphs), the host buffers of offloaded experts and the row-invariant scope plan for
    start_streams: memory.AUTO_STREAMS, the most that the automatic count takes; with --max-num-seqs N, N."""
    from types import SimpleNamespace

    from seventy import memory
    from seventy.engine import engine as E

    assert E.start_streams(None) == memory.AUTO_STREAMS and E.start_streams(3) == 3
    assert E.row_invariant_scope(E.start_streams(None), 10, 8) is None

    class Stop(Exception):
        """Ends _measure_reserve at its profile prompts."""

    seen = []

    def prompts(budget, max_model_len, streams, chunk, single=False):
        seen.append(streams)
        raise Stop

    monkeypatch.setattr(E, "profile_prompts", prompts)
    monkeypatch.setattr(E, "_stage", lambda *a: None)
    monkeypatch.setattr(E, "ModelCache", lambda *a, **k: SimpleNamespace(slot_peers=[]))
    monkeypatch.setattr(E, "ModelRunner", lambda *a, **k: SimpleNamespace(mtp=False))
    monkeypatch.setattr(E.memory, "kv_split", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    eng = E.Engine.__new__(E.Engine)
    eng._peers, eng.workers, eng.drafter, eng.model = [], [], None, None
    eng.device, eng._kv_dtype = torch.device("cpu"), torch.int8
    eng.model_config = SimpleNamespace(text=SimpleNamespace(num_layers=2, eos_token_ids=[0]))
    for given, want in ((None, memory.AUTO_STREAMS), (3, 3)):
        eng.config = E.EngineConfig(model="m", device="cpu", max_num_seqs=given)
        with pytest.raises(Stop):
            eng._measure_reserve()
        eng._build(64, 20, 0, False)
        assert seen[-1] == want and eng.scheduler.max_running == want


def test_the_second_speculative_graph_set_is_captured_only_when_it_costs_no_capacity(monkeypatch, capsys):
    """Engine._narrow_set: on tensor parallel ranks the second set's memory beyond the profile's graphs
    (spec_graphs.narrow_bytes of the profile's driver measure) is taken from the KV budget only when the streams and
    the KV target stay the same; else the set is not captured and the budget stays. One GPU, no drafter, no graphs:
    never. A set reserve (--activation-reserve): always, at no budget cost."""
    from seventy.engine import engine as E
    from seventy.engine import spec_graphs

    monkeypatch.setattr(spec_graphs, "FULL_VOCAB", True)
    monkeypatch.delenv("SEVENTY_SPEC_PLAIN", raising=False)
    eng = E.Engine.__new__(E.Engine)
    eng.config = SimpleNamespace(cuda_graphs=True, activation_reserve_gib=None, max_num_seqs=None,
                                 max_model_len=262144, block_size=16, prefix_cache=True, cache_entries=0)
    eng.drafter = SimpleNamespace(cfg=SimpleNamespace(block=8), conf_w=None)
    eng.model = SimpleNamespace(par=SimpleNamespace(size=3))
    mib = 2**20
    keys = spec_graphs.key_count(eng.drafter, *eng._spec_buckets(8))
    eng._spec_driver = {"wide": (keys * 25 * mib, keys), "lp": (keys * mib, keys)}
    extra = spec_graphs.narrow_bytes(eng._spec_driver, keys)
    per_slot, per_block = 42 * mib, 7604 * 16
    edge = 262144 // 16 * per_block + 10 * per_slot
    assert extra > 0
    assert eng._narrow_set(edge, per_slot, per_block, True) == (False, 0)
    assert "not captured" in capsys.readouterr().out
    assert eng._narrow_set(edge + (2 << 30), per_slot, per_block, True) == (True, extra)
    assert "captured" in capsys.readouterr().out
    eng.config.activation_reserve_gib = 2.5
    assert eng._narrow_set(edge, per_slot, per_block, True) == (True, 0)
    eng.config.activation_reserve_gib = None
    eng.model.par.size = 1
    assert eng._narrow_set(edge + (2 << 30), per_slot, per_block, True) == (False, 0)
    eng.model.par.size = 3
    eng.drafter = None
    assert eng._narrow_set(edge + (2 << 30), per_slot, per_block, True) == (False, 0)
