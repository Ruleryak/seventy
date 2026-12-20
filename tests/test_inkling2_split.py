"""How tensor parallel splits Inkling 2 models (seventy/families/inkling2.py, seventy/model/inkling2.py): on 1 to 4
GPUs every rank keeps whole KV heads with all their query heads (split.head_split), so that 3 GPUs keep 3, 3 and 2 of
the 8 KV heads of Inkling 2 Mini; each rank's cache layout has its own KV heads, and the plan sizes every rank as the
fullest. No checkpoint needed: the configuration is Inkling 2 Mini's config.json, cut to the fields that matter."""

import pytest

from seventy import memory
from seventy.families.inkling2 import FAMILY, Inkling2Config, kv_heads_of_rank, tp_problems
from seventy.split import head_split

RAW = {
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "text_config": {
        "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024, "unpadded_vocab_size": 200058,
        "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128, "swa_num_attention_heads": 24,
        "swa_num_key_value_heads": 8, "swa_head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 8,
        "intermediate_size": 1152,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False},
    },
}


@pytest.fixture(scope="module")
def cfg():
    return FAMILY.parse(RAW, None, None, None)


@pytest.mark.parametrize("tp", [1, 2, 3, 4])
def test_one_to_four_gpus_split(cfg, tp):
    assert tp_problems(cfg.text.family_config, tp) == []
    assert memory.split_problems(cfg, tp) == []


def test_more_gpus_than_kv_heads_do_not_split():
    ic = Inkling2Config.from_raw(RAW)
    assert tp_problems(ic, 9) == ["8 KV heads do not split over 9 GPUs"]


@pytest.mark.parametrize("tp", [1, 2, 3, 4])
def test_ranks_keep_whole_groups(tp):
    """The KV heads of the ranks cover the 8 heads once, the query heads of each rank are exactly the groups of its
    KV heads, and every rank adds all the query heads it computes (no head is computed twice)."""
    splits = [head_split(24, 8, r, tp) for r in range(tp)]
    kv = [h for s in splits for h in range(*s.kv)]
    assert kv == list(range(8))
    for s in splits:
        assert s.heads == (s.kv[0] * 3, s.kv[1] * 3) and s.own == s.heads
    if tp == 3:
        assert [s.num_kv for s in splits] == [3, 3, 2]


@pytest.mark.parametrize("tp", [1, 2, 3, 4])
def test_cache_layout_of_each_rank(cfg, tp):
    """Every visit's KV cache and key and value convolution histories have the rank's KV heads; without a rank, the
    most that a rank keeps (the memory plan)."""
    ic = cfg.text.family_config
    for rank in [None, *range(tp)]:
        layout = FAMILY.cache_layout(cfg.text, tp=tp, rank=rank, device_type="cpu")
        heads = max(head_split(24, 8, r, tp).num_kv for r in range(tp)) if rank is None else \
            head_split(24, 8, rank, tp).num_kv
        assert len(layout.layers) == len(ic.visits())
        for layer in layout.layers:
            assert all(spec.heads == heads for spec in layer.kv)
            convs = {s.name: s for s in layer.states}
            assert convs["conv_k"].shape[0] == convs["conv_v"].shape[0] == heads * 128
            assert convs["conv_attn"].shape[0] == 2304
        assert kv_heads_of_rank(ic, 0, tp, rank) == heads


def test_plan_sizes_the_fullest_rank(cfg):
    """3 GPUs: the KV bytes per block of the plan are those of the ranks with 3 KV heads, 3/8 of one GPU's."""
    one = memory.kv_bytes_per_block(cfg, 16, "int8", 1)
    three = memory.kv_bytes_per_block(cfg, 16, "int8", 3)
    assert three * 8 == one * 3
