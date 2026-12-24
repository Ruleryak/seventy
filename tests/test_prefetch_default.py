"""The default of the decode prefetch (memory.prefetch_default, engine._prefetch_count, the panel's Default pill):
on with PREFETCH_DEFAULT experts per layer where it measured faster, else off; an explicit count always wins."""
from types import SimpleNamespace

from seventy import memory
from seventy.engine import engine
from seventy.panel.supervisor import Settings


def test_the_default_turns_the_prefetch_on_up_to_the_measured_share(monkeypatch):
    """A model that can prefetch gets PREFETCH_DEFAULT experts per layer for every share in (0,
    PREFETCH_DEFAULT_SHARE], and none above it, without experts in host memory, with the expert disk tier, with the
    CPU computing the host experts or for a model that cannot prefetch."""
    monkeypatch.setattr(memory, "can_prefetch", lambda cfg, path: True)
    top = memory.PREFETCH_DEFAULT_SHARE
    for share in (0.05, top / 2, top):
        assert memory.prefetch_default(None, "/m", share) == memory.PREFETCH_DEFAULT
    assert memory.prefetch_default(None, "/m", 0.0) == 0
    assert memory.prefetch_default(None, "/m", min(1.0, top + 0.05)) == 0
    assert memory.prefetch_default(None, "/m", top, disk=0.5) == 0
    assert memory.prefetch_default(None, "/m", top, compute="cpu") == 0
    monkeypatch.setattr(memory, "can_prefetch", lambda cfg, path: False)
    assert memory.prefetch_default(None, "/m", top) == 0


def test_an_engine_takes_the_given_count_then_the_environment_then_the_default(monkeypatch):
    """EngineConfig.expert_prefetch wins (0 turns the prefetch off); without it SEVENTY_EXPERT_PREFETCH, when it is
    set; else memory.prefetch_default with the engine's offload share, disk share and expert compute."""
    from seventy.model import moe

    seen = []
    monkeypatch.setattr(memory, "prefetch_default", lambda cfg, path, offload, disk, compute:
                        seen.append((offload, disk, compute)) or 2)
    config = SimpleNamespace(expert_prefetch=None, expert_offload=0.5, expert_disk=0.0, expert_compute=None)
    monkeypatch.delenv("SEVENTY_EXPERT_PREFETCH", raising=False)
    assert engine._prefetch_count(config, "/m", None) == 2 and seen == [(0.5, 0.0, "gpu")]
    assert engine._prefetch_count(SimpleNamespace(**{**vars(config), "expert_prefetch": 0}), "/m", None) == 0
    assert engine._prefetch_count(SimpleNamespace(**{**vars(config), "expert_prefetch": 4}), "/m", None) == 4
    monkeypatch.setenv("SEVENTY_EXPERT_PREFETCH", "1")
    monkeypatch.setattr(moe, "EXPERT_PREFETCH", 1)
    assert engine._prefetch_count(config, "/m", None) == 1 and len(seen) == 1


def test_the_panel_passes_a_count_only_when_one_is_chosen():
    """The Default pill (None) leaves --expert-prefetch out, so the engine's default applies; Off passes 0 and a
    count passes that count, both only with experts in host memory."""
    def flag(**kw):
        cmd = Settings(model="/m", gpus=[0], **kw).command()
        return cmd[cmd.index("--expert-prefetch") + 1] if "--expert-prefetch" in cmd else None

    assert Settings(model="/m", gpus=[0]).expert_prefetch is None
    assert flag(expert_offload=0.5) is None
    assert flag(expert_offload=0.5, expert_prefetch=0) == "0"
    assert flag(expert_offload=0.5, expert_prefetch=2) == "2"
    assert flag(expert_offload=0.0, expert_prefetch=2) is None
