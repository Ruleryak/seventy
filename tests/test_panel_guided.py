"""The Guided mode of the Start page (seventy/panel/guided.py): the settings of each choice, the stream count that the
plan allows, the blocked choices and the API.

The checkpoint folders are skeletons of the checkpoints in the Hugging Face cache (test_panel_families.skeleton). A
test skips when its checkpoint is not in the cache."""

import pytest
from test_panel_families import INKLING, MINICPM5, fake_inventory, skeleton

from seventy.panel import guided, hardware, models

LOCAL = "http://127.0.0.1:8270"
"""The base URL of the panel test clients: the panel without a token answers requests to this machine only."""


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache for the scan."""
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


def profile(model, **changes):
    return {"model": str(model), "gpus": 4, "use": "agents", "priority": "balanced", "think": "normal", **changes}


def test_thinking_choices_for_a_switch_and_for_effort_levels():
    """A model with a thinking switch: quick turns it off; normal keeps it on with the budget; deep has no budget.
    A model with effort levels: quick takes low, deep the highest level, normal the model's default."""
    switch = {"thinking": "switch"}
    off = {"reasoning_effort": None, "thinking_budget": None}
    assert guided.thinking_values(switch, "quick") == {"thinking": False, **off}
    assert guided.thinking_values(switch, "normal")["thinking_budget"] == guided.NORMAL_BUDGET
    assert guided.thinking_values(switch, "deep") == {"thinking": True, **off}
    nano = {"thinking": "effort", "efforts": {"values": ["low", "high", "max"], "default": "high"}}
    assert guided.thinking_values(nano, "quick")["reasoning_effort"] == "low"
    assert guided.thinking_values(nano, "deep")["reasoning_effort"] == "max"
    assert guided.thinking_values(nano, "normal")["reasoning_effort"] is None
    inkling = {"thinking": "effort", "efforts": {"values": ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
                                                  "default": "high"}}
    assert guided.thinking_values(inkling, "quick")["reasoning_effort"] == "low"


def test_each_use_and_priority_sets_its_settings(cache):
    """Agents get the most streams that leave each one 32K tokens, many short jobs 32 streams with a 32K context and
    an 8K reply limit, long documents a larger prompt step; exact takes the FP16 KV cache, speed 8-bit dense weights;
    on one GPU the context shrinks to what the KV cache holds."""
    cpm = skeleton(MINICPM5, cache)
    m = models.check(cpm, 32 << 30, 4)
    d, inv = m.details, fake_inventory()
    agents = guided.derive(profile(cpm), d, inv)
    assert agents["max_num_seqs"] == 8 and agents["gpus"] == [0, 1, 2, 3] and agents["kv_cache_dtype"] == "int8"
    jobs = guided.derive(profile(cpm, use="jobs"), d, inv)
    assert (jobs["max_num_seqs"], jobs["max_model_len"], jobs["max_tokens_default"]) == (32, 32768, 8192)
    assert guided.derive(profile(cpm, use="docs"), d, inv)["prefill_budget"] == guided.DOCS_PREFILL
    assert guided.derive(profile(cpm, priority="exact"), d, inv)["kv_cache_dtype"] == "fp16"
    fast = guided.derive(profile(cpm, priority="fast"), d, inv)
    assert fast["dense_q8"] and not fast["gguf_int8"]
    one = guided.derive(profile(cpm, gpus=1), d, inv)
    assert one["gpus"] == [0] and one["max_model_len"] and one["max_model_len"] % 4096 == 0
    assert one["max_model_len"] < d["max_context"]


def test_speed_takes_the_8bit_gguf_products_only_for_the_families_where_they_are_faster(monkeypatch):
    """GGUF models: "speed" turns on --gguf-int8 only for the families of guided.GGUF_INT8_FAMILIES (where the 8-bit
    products measured faster than the exact ones). For the other families "speed" would set what "balanced" sets, so
    it is not offered, with the reason. Plans of a model that fits (planner stubs)."""
    monkeypatch.setattr(guided, "plan", lambda *a, **k: {"ok": True, "errors": [], "kv_tokens": 1 << 20,
                                                         "max_model_len": 262144})
    monkeypatch.setattr(guided, "offload_share", lambda *a, **k: (0.0, None))
    d = {"weights": "gguf", "family": "nemochonk", "family_name": "Mistral 5 Nano", "max_context": 262144,
         "kv_dtypes": ["int8", "fp16"], "gpu_counts": [1, 2, 4]}
    inv = fake_inventory()
    for families, on in (((), False), (("qwen",), False), (("nemochonk",), True)):
        monkeypatch.setattr(guided, "GGUF_INT8_FAMILIES", families)
        assert guided.derive(profile("m", priority="fast"), d, inv)["gguf_int8"] is on, families
        fast = next(r for r in guided.choices(profile("m"), d, inv)["slots"]["priority"] if r["key"] == "fast")
        assert (fast["derived"]["gguf_int8"] is True and not fast["blocked"] if on
                else "not faster" in fast["blocked"] and "Mistral 5 Nano" in fast["blocked"]), families
    monkeypatch.setattr(guided, "GGUF_INT8_FAMILIES", ())
    dense = guided.derive(profile("m", priority="fast"), {**d, "weights": "nvfp4"}, inv)
    assert dense["dense_q8"] and not dense["gguf_int8"]


def test_choices_say_why_a_choice_is_not_offered(cache, monkeypatch):
    """A model that does not split over 3 GPUs (here Inkling 2 with a family rule that refuses 3) has the count
    blocked; a model that takes only the INT8 KV cache has no exact choice; every offered choice has its settings and
    its plan. A count that the model does not run on stays chosen, and its plan says why it cannot start."""
    from seventy.families.inkling2 import Inkling2Family

    monkeypatch.setattr(Inkling2Family, "split_problems",
                        lambda self, cfg, tp: ["8 KV heads do not split over 3 GPUs"] if tp == 3 else [])
    ink = skeleton(INKLING, cache)
    d = models.check(ink, 32 << 30, 4).details
    out = guided.choices(profile(ink), d, fake_inventory())
    gpus = {r["key"]: r for r in out["slots"]["gpus"]}
    assert gpus[3]["blocked"] and "1, 2 or 4" in gpus[3]["blocked"]
    assert all(r["plan"]["ok"] for r in out["slots"]["use"] if not r["blocked"])
    only_int8 = guided.choices(profile(ink), {**d, "kv_dtypes": ["int8"]}, fake_inventory())
    exact = next(r for r in only_int8["slots"]["priority"] if r["key"] == "exact")
    assert "INT8" in exact["blocked"]
    assert guided.normalize({"model": "m", "gpus": 3, "use": "x"}, d, 4) == profile("m", gpus=3)
    assert guided.normalize({"model": "m", "gpus": 9}, d, 4)["gpus"] == 4
    chosen = guided.choices(profile(ink, gpus=3), d, fake_inventory())
    assert chosen["profile"]["gpus"] == 3 and not chosen["plan"]["ok"] and "3 GPUs" in chosen["plan"]["error"]


def test_the_guided_api_answers_for_a_model_of_the_scan(cache, tmp_path, monkeypatch):
    """POST /api/guided gives the choices of a model of the scan, with the profile made valid; a model that is not
    on the machine is refused. A start keeps the Guided state with the settings, without the API key."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel
    from seventy.panel.supervisor import Supervisor

    cpm = skeleton(MINICPM5, cache)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    monkeypatch.setattr(Supervisor, "start", lambda self, s: None)
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        path = next(m["path"] for m in c.get("/api/models").json() if m["name"] == MINICPM5)
        r = c.post("/api/guided", json={"profile": {"model": path, "gpus": 9}})
        assert r.status_code == 200 and r.json()["profile"]["gpus"] == 4
        assert set(r.json()["slots"]) == {"gpus", "use", "priority", "think"} and r.json()["plan"]["ok"]
        assert c.post("/api/guided", json={"profile": {"model": "/nowhere"}}).status_code == 400
        body = {**r.json()["derived"], "api_key": "sk-x", "guided": {"profile": r.json()["profile"], "over": {}}}
        assert c.post("/api/start", json=body).status_code == 200
        saved = c.get("/api/state").json()["last_settings"]
        assert saved["guided"]["profile"]["use"] == "agents" and "api_key" not in saved


def test_guided_takes_the_share_of_experts_in_host_memory_that_the_models_page_shows(cache, monkeypatch):
    """A GPU count that holds the model only with experts in host memory ("ram" on the Models page) gets the same share
    in Guided (planner.offload_share, one rule for both pages), so "Start with this" lands on a plan that starts; the
    8-bit GGUF products stay off with it (the engine needs the exact products). A count that holds the model without it
    gets no share."""
    from seventy.panel import planner

    cpm = skeleton(MINICPM5, cache)
    d = models.check(cpm, 32 << 30, 4).details
    real = planner.plan

    def plan(s, *a, **k):
        p = real(s, *a, **k)
        if len(s.gpus) == 1 and not s.expert_offload:
            p = {**p, "ok": False, "errors": ["the GPUs have no room left for a KV cache with these settings"]}
        return p

    monkeypatch.setattr(planner, "plan", plan)
    monkeypatch.setattr(guided, "plan", plan)
    monkeypatch.setattr(planner.memory, "can_offload", lambda cfg, path: True)
    inv = fake_inventory()
    row = planner.count_plans(str(cpm), None, inv)[0]
    assert row["state"] == "ram" and row["offload"] == planner.OFFLOAD_TRIES[0]
    one = guided.derive(profile(cpm, gpus=1, priority="fast"), {**d, "weights": "gguf"}, inv)
    assert one["expert_offload"] == row["offload"] and one["gguf_int8"] is False
    assert guided.derive(profile(cpm, gpus=4), d, inv)["expert_offload"] == 0.0
    out = guided.choices(profile(cpm, gpus=1), d, inv)
    assert out["plan"]["ok"] and out["derived"]["expert_offload"] == row["offload"]
    gpus = {r["key"]: r for r in out["slots"]["gpus"]}
    assert gpus[1]["derived"]["expert_offload"] == row["offload"] and gpus[4]["derived"]["expert_offload"] == 0.0
    assert "expert_offload" in guided.SLOT_KEYS["gpus"]
