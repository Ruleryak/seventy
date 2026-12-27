"""The panel's plans for GPUs of 12 GB (a TITAN V has compute capability 7.0 and 12 GB): the memory size comes from
the GPU's own report, and Mistral 5 Nano starts on one such GPU with the panel's defaults by keeping 95 % of its
experts in host memory and no drafter. SEVENTY_TEST_NANO_SMALL_GGUF: a folder of unsloth's UD-IQ2_XXS build of
Mistral 5 Nano (model file, MTP file, vision projector file and Mistral's tekken.json, params.json)."""

import os

import pytest

from seventy.panel import guided, hardware, models, planner
from seventy.panel.supervisor import Settings

GIB = 2**30
TWELVE = 12 * GIB
"""The memory of a 12 GB GPU as NVML reports it (12,288 MiB)."""


def inventory(memory: int = TWELVE, cc=(7, 0), name: str = "NVIDIA TITAN V") -> hardware.Inventory:
    gpu = hardware.Gpu(0, name, "u0", "00000000:01:00.0", memory, cc)
    return hardware.Inventory("580", [gpu], "cpu", 16, 64 * GIB, 60 * GIB, 1 << 40, "/", None, True)


def test_catalog_rows_of_one_12_gb_gpu():
    """Of the Mistral 5 Nano builds, the small UD-IQ2_XXS build starts on one 12 GB GPU: 95 % of its experts in host
    memory (about 21 GiB), without the MTP drafter (its layer and experts take 2.3 GB of the GPU), with a KV cache of
    more than planner.TINY_KV_TOKENS tokens. The builds with MXFP4 experts do not start."""
    by_key = {e["key"]: e for e in models.RECOMMENDED}
    small = models.catalog_rows(by_key["nano-ud-iq2"], TWELVE, 1, 60 * GIB)[0]
    assert small["state"] == "ram" and small["offload"] == 0.95 and small["drafter"] is None
    assert small["tokens"] > planner.TINY_KV_TOKENS and planner.NO_DRAFTER_NOTE in small["note"]
    assert 20 * GIB < small["host_parts"]["experts"] < 22 * GIB
    for key in ("nano", "nano-mxfp4", "nano-ud-q3"):
        assert models.catalog_rows(by_key[key], TWELVE, 1, 60 * GIB)[0]["state"] == "no", key


def test_the_start_leaves_the_drafter_out_when_only_that_fits(monkeypatch, tmp_path):
    """A model that fits one GPU only with 95 % of its experts in host memory and without its drafter: the Models
    page row is "ram" with 95 % and says that the drafter stays out, and Guided starts it with that share and no
    drafter. A start that fits with the drafter keeps it."""
    real = planner.plan

    def plan(s, *a, **k):
        fits = s.expert_offload >= 0.95 and not s.draft_model
        return {"ok": fits, "errors": [] if fits else ["the GPUs have no room left for a KV cache"],
                "kv_tokens": 200_000 if fits else 0, "max_model_len": 1_048_576, "host_experts": 21 * GIB,
                "weights_source": "estimate"}

    monkeypatch.setattr(planner, "plan", plan)
    monkeypatch.setattr(guided, "plan", plan)
    monkeypatch.setattr(planner.memory, "can_offload", lambda cfg, path: True)
    monkeypatch.setattr(planner, "load_config", lambda path, **k: object())
    s = Settings(model=str(tmp_path), gpus=[0], draft_model="mtp")
    share, p = planner.offload_share(s, inventory())
    assert share == 0.95 and p["drafter_left_out"]
    details = {"default_drafter": "mtp", "max_context": 1_048_576}
    derived = guided.derive({"model": str(tmp_path), "gpus": 1, "use": "chat", "priority": "balanced",
                             "think": "normal"}, details, inventory())
    assert derived["expert_offload"] == 0.95 and derived["draft_model"] is None
    monkeypatch.setattr(planner, "plan", lambda s, *a, **k: {**plan(s), "ok": s.expert_offload >= 0.5,
                                                              "errors": [], "kv_tokens": 200_000})
    share, p = planner.offload_share(s, inventory())
    assert share == 0.5 and not p.get("drafter_left_out")
    monkeypatch.setattr(planner, "plan", real)


def test_the_gpu_checks_take_the_detected_gpu():
    """The plan sizes the start with the memory that the GPU reports (here 12 GiB, less the part that CUDA does not
    show: planner.CUDA_HIDDEN), and the GPU check takes a compute capability 7.0 GPU of any memory size (TITAN V)
    and refuses other GPUs with the reason (the engine's kernels are sm_70 code)."""
    assert hardware.gpu_set_problems(inventory(), [0]) == []
    assert hardware.usable_memory(inventory().gpus) == TWELVE
    assert planner.gpu_memory(inventory(), [0]) == TWELVE
    refused = hardware.gpu_set_problems(inventory(cc=(8, 6), name="NVIDIA GeForce RTX 3060"), [0])
    assert refused == ["GPU 0 (NVIDIA GeForce RTX 3060) is not a V100 (sm_70)"]


@pytest.mark.skipif(not os.environ.get("SEVENTY_TEST_NANO_SMALL_GGUF"),
                    reason="SEVENTY_TEST_NANO_SMALL_GGUF is not set")
def test_guided_starts_nano_ud_iq2_xxs_on_one_12_gb_gpu():
    """With the model folder: Guided's start on one 12 GB GPU fits by the plan, with the smallest share of the experts
    in host memory that fits by Guided's rule (planner.offload_share with the settings of Guided's search: the model's
    full context, or the context of many short jobs, and the fewest streams of the use; the context then shrinks to
    what the KV cache holds), no drafter and a KV cache of more than planner.TINY_KV_TOKENS tokens."""
    folder = os.environ["SEVENTY_TEST_NANO_SMALL_GGUF"]
    info = models.check(folder)
    details = {**info.details, "default_drafter": models.default_drafter(info, [info])}
    assert details["default_drafter"] == "mtp"
    profile = guided.normalize({"model": folder, "gpus": 1}, details, inventory())
    derived = guided.derive(profile, details, inventory())
    share = derived["expert_offload"]
    assert share in planner.OFFLOAD_SHARES and derived["draft_model"] is None
    settings = {k: v for k, v in derived.items() if k != "model"}
    p = planner.plan(Settings(model=folder, **settings), inventory())
    assert p["ok"] and not p["errors"] and p["kv_tokens"] > planner.TINY_KV_TOKENS
    assert p["gpu_bytes"] == planner.gpu_cuda_memory(inventory(), [0])
    if share > planner.OFFLOAD_SHARES[0]:
        use = profile["use"]
        search = {**settings, "expert_offload": round(share - 0.05, 2),
                  "max_model_len": guided.JOBS_CONTEXT if use == "jobs" else None,
                  "max_num_seqs": guided.STREAM_STEPS[use][0][-1] if use in guided.STREAM_STEPS else 2}
        lower = planner.plan(Settings(model=folder, **search), inventory())
        assert not (lower["ok"] and lower["kv_tokens"] >= planner.TINY_KV_TOKENS)


def test_the_panel_cap_takes_each_gpu_as_a_smaller_gpu(monkeypatch, tmp_path):
    """seventy panel --gpu-memory 12 on 32 GB V100s: the inventory gives 12 GiB GPUs (with the V100's own size for
    the tooltip), the plan sizes the start with 12 GiB less planner.CUDA_HIDDEN, and the engine command gets that as
    its --gpu-memory; without the cap the GPUs keep their size and the command has no --gpu-memory."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    v100 = 32 * GIB
    monkeypatch.setattr(hardware, "driver_version", lambda: "580")
    monkeypatch.setattr(hardware, "gpus", lambda session=None: [
        hardware.Gpu(i, "Tesla V100-SXM2-32GB", f"u{i}", f"00000000:{i:02x}:00.0", v100, (7, 0)) for i in range(2)])
    monkeypatch.setattr(hardware, "sample", lambda: [])
    assert [g.memory_total for g in hardware.inventory(memory_cap=TWELVE).gpus] == [TWELVE] * 2
    assert hardware.inventory(memory_cap=TWELVE).gpus[0].memory_physical == v100
    assert hardware.inventory(memory_cap=40 * GIB).gpus[0].memory_physical == 0
    starts = []
    monkeypatch.setattr(panel.Supervisor, "start", lambda self, s: starts.append(s.command()))
    monkeypatch.setattr(planner, "plan", lambda s, inv, *a, **k: {
        "errors": [], "ok": True, "gpu_bytes": planner.gpu_memory(inv, s.gpus) - planner.CUDA_HIDDEN})
    app = panel.create_app("127.0.0.1", tmp_path / "home", gpu_memory=12)
    with TestClient(app, base_url="http://127.0.0.1:8270") as c:
        inv = c.get("/api/inventory").json()
        assert [g["memory_total"] for g in inv["gpus"]] == [TWELVE] * 2
        plan = c.post("/api/plan", json={"model": "/m", "gpus": [0], "probe": False}).json()
        assert plan["gpu_bytes"] == TWELVE - planner.CUDA_HIDDEN
        assert c.post("/api/start", json={"model": "/m", "gpus": [0]}).status_code == 200
    cmd = starts[-1]
    assert float(cmd[cmd.index("--gpu-memory") + 1]) == pytest.approx((TWELVE - planner.CUDA_HIDDEN) / GIB, abs=1e-4)
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "other"), base_url="http://127.0.0.1:8270") as c:
        assert [g["memory_total"] for g in c.get("/api/inventory").json()["gpus"]] == [v100] * 2
        assert c.post("/api/start", json={"model": "/m", "gpus": [0]}).status_code == 200
    assert "--gpu-memory" not in starts[-1]


def test_the_gpu_size_of_the_settings_page_caps_like_the_panel_option(monkeypatch, tmp_path):
    """The GPU size of the Settings page (gpu_size, GiB) takes each GPU as a GPU of that size, as seventy panel
    --gpu-memory does: the inventory, and the start's --gpu-memory (the size less planner.CUDA_HIDDEN). None gives the
    GPUs their own size again. A size that leaves no memory gets 400; with --gpu-memory the page cannot change it."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    v100 = 32 * GIB
    monkeypatch.setattr(hardware, "driver_version", lambda: "580")
    monkeypatch.setattr(hardware, "gpus", lambda session=None: [
        hardware.Gpu(i, "Tesla V100-SXM2-32GB", f"u{i}", f"00000000:{i:02x}:00.0", v100, (7, 0)) for i in range(2)])
    monkeypatch.setattr(hardware, "sample", lambda: [])
    starts = []
    monkeypatch.setattr(panel.Supervisor, "start", lambda self, s: starts.append(s.command()))
    monkeypatch.setattr(planner, "plan", lambda s, inv, *a, **k: {"errors": [], "ok": True})
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url="http://127.0.0.1:8270") as c:
        assert c.get("/api/prefs").json()["gpu_size"] is None and c.get("/api/prefs").json()["gpu_size_fixed"] is None
        assert c.post("/api/prefs", json={"gpu_size": 12}).status_code == 200
        assert [g["memory_total"] for g in c.get("/api/inventory").json()["gpus"]] == [TWELVE] * 2
        assert c.post("/api/start", json={"model": "/m", "gpus": [0]}).status_code == 200
        cmd = starts[-1]
        assert float(cmd[cmd.index("--gpu-memory") + 1]) == pytest.approx((TWELVE - planner.CUDA_HIDDEN) / GIB,
                                                                          abs=1e-4)
        assert c.post("/api/prefs", json={"gpu_size": 0.25}).status_code == 400
        assert c.post("/api/prefs", json={"gpu_size": True}).status_code == 400
        assert c.post("/api/prefs", json={"gpu_size": None}).status_code == 200
        assert [g["memory_total"] for g in c.get("/api/inventory").json()["gpus"]] == [v100] * 2
        assert c.post("/api/start", json={"model": "/m", "gpus": [0]}).status_code == 200
        assert "--gpu-memory" not in starts[-1]
    app = panel.create_app("127.0.0.1", tmp_path / "fixed", gpu_memory=16)
    with TestClient(app, base_url="http://127.0.0.1:8270") as c:
        assert c.get("/api/prefs").json()["gpu_size_fixed"] == 16
        assert c.post("/api/prefs", json={"gpu_size": 12}).status_code == 400
        assert [g["memory_total"] for g in c.get("/api/inventory").json()["gpus"]] == [16 * GIB] * 2


def test_the_smallest_share_is_found_by_bisection():
    """planner.smallest_share: the smallest of planner.OFFLOAD_SHARES for which the GPU test passes, with at most 6
    tests for the 19 shares, and None after one test when the largest share does not pass. offload_share checks host
    memory after it (a larger share needs more host memory, so no larger share passes then:
    test_a_share_too_large_for_host_memory_leaves_the_smaller_shares_in_the_search)."""
    for need in planner.OFFLOAD_SHARES:
        asked = []
        got = planner.smallest_share(lambda share: asked.append(share) or share >= need)
        assert got == need and len(asked) <= 6, (need, asked)
    asked = []
    assert planner.smallest_share(lambda share: asked.append(share) or False) is None
    assert asked == [planner.OFFLOAD_SHARES[-1]]


def test_a_share_too_large_for_host_memory_leaves_the_smaller_shares_in_the_search(monkeypatch, tmp_path):
    """A larger share of the experts in host memory needs less GPU memory and more host memory. A model that fits on
    the GPU from 50 % of its experts in host memory (75 % with its drafter), where 75 % and 95 % need more host memory
    than is free: offload_share gives 50 %, without the drafter when only that fits. It does not give 0 because the
    largest share fails in host memory."""

    def plan(s, *a, **k):
        gpu = s.expert_offload >= (0.75 if s.draft_model else 0.5)
        short = s.expert_offload >= 0.75
        errors = (["host memory: the experts in host memory need more than is free"] if short else []) + (
            [] if gpu else ["the GPUs have no room left for a KV cache with these settings"])
        return {"ok": gpu, "errors": errors, "kv_tokens": 200_000 if gpu else 0, "max_model_len": 262_144,
                "host_experts": int(40 * GIB * s.expert_offload), "host_short": short, "weights_source": "estimate"}

    monkeypatch.setattr(planner, "plan", plan)
    monkeypatch.setattr(planner.memory, "can_offload", lambda cfg, path: True)
    monkeypatch.setattr(planner, "load_config", lambda path, **k: object())
    share, p = planner.offload_share(Settings(model=str(tmp_path), gpus=[0]), inventory())
    assert share == 0.5 and not p["errors"] and not p.get("drafter_left_out")
    share, p = planner.offload_share(Settings(model=str(tmp_path), gpus=[0], draft_model="mtp"), inventory())
    assert share == 0.5 and not p["errors"] and p["drafter_left_out"]


def test_the_plan_marks_a_host_memory_shortage(monkeypatch, tmp_path):
    """The plan's host_short is true when the experts in host memory and the engine's buffers need more host memory
    than is free (less planner.HOST_SPARE): MiniCPM5 on one GPU with 22 GiB free fits in host memory with 50 % of its
    experts there (about 15 GiB) and not with 75 % (about 22 GiB); the Models page row of a GPU that holds it only
    from 50 % gives 50 %."""
    import dataclasses

    from test_panel_families import MINICPM5, fake_inventory, skeleton

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(planner.memory, "can_offload", lambda cfg, path: True)
    cpm = str(skeleton(MINICPM5, tmp_path))
    inv = dataclasses.replace(fake_inventory(1), ram_available=22 * GIB)
    real = planner.plan

    def plan(s, *a, **k):
        p = real(s, *a, **k)
        if s.expert_offload < 0.5:
            p = {**p, "ok": False, "errors": ["the GPUs have no room left for a KV cache with these settings"]}
        return p

    monkeypatch.setattr(planner, "plan", plan)
    row = planner.count_plans(cpm, None, inv)[0]
    assert row["state"] == "ram" and row["offload"] == 0.5, row
    half = real(Settings(model=cpm, gpus=[0], expert_offload=0.5), inv)
    more = real(Settings(model=cpm, gpus=[0], expert_offload=0.75), inv)
    assert not half["host_short"] and not half["errors"]
    assert more["host_short"] and more["errors"][0].startswith("host memory:")


def test_catalog_rows_go_on_after_a_share_that_does_not_fit_in_host_memory():
    """catalog_rows tries the shares with the drafter, then share 0 and the shares without it, as count_plans does;
    a share that needs more host memory than is free is skipped, and the tries go on. unsloth's UD-Q3_K_XL build of
    Mistral 5 Nano on one 32 GB GPU with 30 GiB of free host memory: the smallest share with the MTP drafter (60 %)
    needs more host memory than is free, the smallest share without the drafter fits (planner.smallest_share). The
    official checkpoint on three 24 GB GPUs with 8 GiB free: no share fits with the drafter (5 % needs 6 GiB of
    experts), and without it all experts fit on the GPUs (the row of a plain plan, without the drafter)."""
    from test_panel_models_page import smallest_share_of

    by_key = {e["key"]: e for e in models.RECOMMENDED}
    row = models.catalog_rows(by_key["nano-ud-q3"], 32 * GIB, 1, 30 * GIB)[0]
    assert row["state"] == "ram" and row["drafter"] is None and row["drafter_left_out"]
    smallest_share_of(by_key["nano-ud-q3"], 32 * GIB, 1, row, drafted=False)
    assert planner.NO_DRAFTER_NOTE in row["note"]
    row = models.catalog_rows(by_key["nano"], 24 * GIB, 3, 8 * GIB)[2]
    assert row["state"] == "tight" and row["offload"] == 0.0 and row["drafter"] is None and row["drafter_left_out"]
    assert row["note"] == planner.NO_DRAFTER_NOTE and row["host_parts"]["experts"] == 0


def test_the_panel_refuses_a_gpu_memory_size_that_leaves_the_engine_nothing(monkeypatch, tmp_path, capsys):
    """seventy panel --gpu-memory: each engine start gets the size less planner.CUDA_HIDDEN as its --gpu-memory, which
    the engine takes only above 0. A size of CUDA_HIDDEN or less (0.25 GiB gave -0.0312 to every start) is refused
    when the panel starts, with the reason, and the panel does not run; 12 GiB gives the engine 11.7188."""
    from seventy import __main__ as cli
    from seventy.panel import app as panel

    runs = []
    monkeypatch.setattr(panel, "run", lambda *a, **k: runs.append(a))
    for size in ("0.25", "0.28125", "0", "-1"):
        assert cli.main(["panel", "--home", str(tmp_path), "--gpu-memory", size]) == 1, size
        assert "--gpu-memory is a GPU memory size in GiB above 0.2812" in capsys.readouterr().err, size
    assert runs == []
    assert cli.main(["panel", "--home", str(tmp_path), "--gpu-memory", "12"]) == 0 and len(runs) == 1
    assert planner.engine_gpu_memory(TWELVE) == 11.7188
    with pytest.raises(ValueError):
        panel.create_app("127.0.0.1", tmp_path / "home", gpu_memory=0.25)
