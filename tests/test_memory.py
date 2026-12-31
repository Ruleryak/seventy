"""Start sizing rules of seventy.memory: the capacity of a KV budget and the block tables of the longest context."""


def test_capacity_is_the_streams_and_the_kv_target():
    """capacity: the streams of engine_streams and the first auto_streams target that their KV cache holds; a budget
    that holds the same gives the same capacity (Engine._narrow_set keeps the speculative graphs' second set only
    then). Flash-Next on three 32 GB GPUs with MTP and an int8 KV cache (7,020 + 584 bytes per token, 42 MiB per state
    slot, context 262,144): 278 MiB less budget changed 8 streams at the full context to 2."""
    from seventy import memory

    per_slot, per_block, ctx = 42 << 20, (7020 + 584) * 16, 262144
    args = (per_slot, per_block, ctx, 16, True, 0, True)
    need = ctx // 16 * per_block
    edge = need + (8 + 1 + 1) * per_slot
    assert memory.capacity(None, edge, *args) == (8, 0)
    assert memory.capacity(None, edge - (278 << 20), *args) != (8, 0)
    assert memory.capacity(None, edge + (1 << 30), *args) == memory.capacity(None, edge + (1 << 30) - (278 << 20),
                                                                             *args)
    assert memory.capacity(4, edge, *args) == (4, 0)
    assert memory.capacity(4, 1 << 30, *args) == (4, 1)
    assert memory.capacity_text((2, 0), ctx) == "2 streams with one request at the full context (262,144 tokens)"


def test_table_bytes_is_one_int32_row_per_stream_at_the_longest_context():
    """The reserve adds the block tables of a step whose sequences are all at the longest context: 8 streams at
    1,048,576 tokens in blocks of 16 take 2 MiB (a 1,044,837-token Qwen4 prompt grew 260,096 bytes for its one row)."""
    from seventy import memory

    assert memory.table_bytes(8, 1048576, 16) == 2 << 20
    assert memory.table_bytes(1, 1044837, 16) == 65303 * 4


def test_checkpoint_tokens_come_from_the_bytes_of_a_state_slot_and_of_the_kv_cache():
    """The tokens between two checkpoints of a long prompt: the smallest multiple of the prefill budget whose KV
    bytes are at least CHECKPOINT_SHARE times one state slot. Qwen4-35B-A3B NVFP4 with DFlash2 on 4 GPUs (22,068,373
    bytes per slot, 3,372 KV bytes per token): 57,344 tokens; a slot of a few bytes: one prefill budget."""
    from seventy import memory

    assert memory.checkpoint_tokens(22_068_373, 3_372 * 16, 16, 8192) == 57_344
    assert memory.checkpoint_tokens(56_858_252, 4_224 * 16, 16, 8192) == 114_688
    assert memory.checkpoint_tokens(1000, 3_372 * 16, 16, 8192) == 8192
    assert memory.checkpoint_tokens(22_068_373, 3_372 * 16, 16, 4096) == 53_248


def test_checkpoint_slots_take_only_memory_past_one_request_at_the_full_context():
    """The checkpoints of long prompts get state slots of their own: as many as a prompt of the full context keeps,
    at most half the entries, and only from the memory past one request at the full context, so the automatic
    streams and the KV target do not change. Qwen4-35B-A3B NVFP4 with DFlash2 on 4 GPUs (the budget of its 6,583,232
    KV tokens with 8 streams and 24 entries): 12 slots of 22.1 MB, 1.2 % of the KV tokens."""
    from seventy import memory

    per_slot, per_block, ctx = 22_068_373, 3_372 * 16, 1_048_576
    budget = 6_583_232 * 3_372 + 33 * per_slot
    args = (per_slot, per_block, ctx, 16, True, 0, True)
    assert memory.checkpoint_slots(budget, 8, 24, per_slot, per_block, ctx, 16, 8192) == (90_112, 12, 57_344)
    plain, entries = memory.kv_blocks(budget, 8, *args)
    blocks, same = memory.kv_blocks(budget, 8, *args, prefill_budget=8192)
    assert same == entries == 24 and blocks == (budget - (8 + 24 + 12 + 1) * per_slot) // per_block
    assert blocks * 16 == 6_504_688 and plain * 16 == 6_583_232
    edge = (8 + 24 + 1) * per_slot + ctx // 16 * per_block
    assert memory.checkpoint_slots(edge + 5 * per_slot, 8, 24, per_slot, per_block, ctx, 16, 8192) == (
        352_256, 3, 57_344)
    assert memory.checkpoint_slots(edge + per_slot - 1, 8, 24, per_slot, per_block, ctx, 16, 8192) == (0, 0, 0)
    assert memory.kv_blocks(edge + 3 * per_slot, 8, *args, prefill_budget=8192)[0] * 16 >= ctx
    assert memory.checkpoint_slots(budget, 8, 4, per_slot, per_block, ctx, 16, 8192)[1] == 2
    assert memory.checkpoint_slots(budget, 8, 0, per_slot, per_block, ctx, 16, 8192) == (0, 0, 0)
    assert memory.checkpoint_slots(budget, 8, 24, per_slot, per_block, 65_536, 16, 8192) == (65_536, 1, 57_344)
    assert memory.checkpoint_slots(budget, 8, 24, per_slot, per_block, 32_768, 16, 8192) == (0, 0, 0)
    assert memory.checkpoint_slots(10_690_000 * 33 + 3_098_880 * 7_392, 8, 24, 10_690_000, 7_392 * 16, 524_288, 16,
                                   8192)[:2] == (49_152, 11)
    for b in range(edge - 3 * per_block, edge + 3 * per_slot, per_block // 3):
        full = memory.kv_blocks(b, 8, *args)[0] * 16 >= ctx
        assert (memory.kv_blocks(b, 8, *args, prefill_budget=8192)[0] * 16 >= ctx) == full


def test_checkpoint_slots_take_at_most_two_percent_of_the_kv_cache():
    """The checkpoint slots take at most CHECKPOINT_KV_SHARE (2 %) of the memory that the KV cache has without them,
    at least one slot when one fits past a request at the full context, and the checkpoints are then spaced by the
    context over the slots (a request that leaves a cached prompt computes at most that much of it again); the tail
    checkpoint still needs a prompt of checkpoint_tokens only. Inkling 2 Mini with DFlash2 on 4 GPUs (56.9 MB per
    slot, the budget of its 2.1.0 start's 4,778,048 KV tokens): 7 slots every 155,648 tokens instead of 10 every
    114,688; its KV cache keeps 98 % (4,683,808 tokens). Qwen4-35B-A3B on 4 GPUs (1.2 %) keeps its 12 slots."""
    from seventy import memory

    ctx, per_slot, per_block = 1_048_576, 56_858_245, 4_224 * 16
    budget = 4_778_048 * 4_224 + 33 * per_slot
    args = (per_slot, per_block, ctx, 16, True, 0, True)
    every, count, tail = memory.checkpoint_slots(budget, 8, 24, per_slot, per_block, ctx, 16, 8192)
    assert (every, count, tail) == (155_648, 7, 114_688)
    points = memory.checkpoint_points(ctx - 1, every, 8192, False, tail)
    assert points == [155_648 * k for k in range(1, 7)] + [1_040_384]
    plain = memory.kv_blocks(budget, 8, *args)[0]
    capped = memory.kv_blocks(budget, 8, *args, prefill_budget=8192)[0]
    assert capped * 16 == 4_683_808 and (plain - capped) * per_block <= memory.CHECKPOINT_KV_SHARE * plain * per_block
    big = int(0.03 * ctx // 16 * per_block)
    edge = 33 * big + ctx // 16 * per_block
    assert memory.checkpoint_slots(edge + 2 * big, 8, 24, big, per_block, ctx, 16, 8192)[:2] == (ctx, 1)
    one = memory.checkpoint_slots(edge + 2 * big, 8, 24, big, per_block, ctx, 16, 8192)[2]
    assert memory.checkpoint_points(ctx - 1, ctx, 8192, False, one) == [1_040_384]


def test_the_plan_counts_the_mtp_layers_state_slot_bytes_as_the_engine_does():
    """With the MTP drafter, the engine sizes a state slot with the MTP layer (Engine.__init__: state_bytes_per_slot
    with extra_layers=1); in a Qwen4-Exp model that attention layer has a ring of raw indexer keys in each slot. The
    panel's plan (planner.kv_plan, memory.plan) and the Models page's host-tier floor count the same bytes: a start of
    Qwen4-35B-A3B NVFP4 with the MTP drafter had 186,016 KV tokens while its measured plan showed 186,032 (17 slots
    of 8,192 bytes more freed one block)."""
    from seventy import families, memory
    from seventy.config import parse_config
    from seventy.panel import models, planner
    from seventy.panel.supervisor import Settings
    from test_families import qwen_exp

    cfg = parse_config(qwen_exp())
    per_slot = memory.state_bytes_per_slot(cfg, 1, extra_layers=1, kv_dtype="int8")
    assert per_slot > memory.state_bytes_per_slot(cfg, 1, kv_dtype="int8")
    p = memory.plan(cfg, 32 << 30, 8 << 30, 1, 9, 16, "int8", 1.0, 1 << 30, None, 4096, 1)
    assert p.state == 10 * per_slot
    s = Settings(model="unused", gpus=[0], draft_model="mtp", max_num_seqs=8, max_model_len=4096,
                 kv_cache_dtype="int8")
    assert planner.kv_plan(s, cfg, 1, 32 << 30, 8 << 30, 1 << 30, None, 0, True)[2] == per_slot
    kv = families.of(cfg).kv_dtype_default(cfg)
    block = memory.kv_bytes_per_block(cfg, 16, kv, 1, 1, memory.kv_split(cfg, 1, 16))
    assert models.host_tier_floor(cfg, 1, True) == memory.host_tier_minimum(
        memory.state_bytes_per_slot(cfg, 1, extra_layers=1, kv_dtype=kv), block, 1)


def test_one_host_copy_keeps_only_spares_beside_the_offloaded_experts(monkeypatch):
    """With --expert-compute cpu and a GPU expert pool, host memory holds the offloaded experts and the pool's experts
    (two copies, --expert-cache-copy both), or the offloaded experts and CACHE_COPY_SPARES spare store slots (one
    copy, single), from the setting given (the panel's plan) or else the engine's (memory.EXPERT_CACHE_COPY); without
    a pool the offloaded experts only."""
    from types import SimpleNamespace

    from seventy import memory

    cfg = SimpleNamespace(text=SimpleNamespace(num_experts=128, is_moe=True))
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "all")
    monkeypatch.setattr(memory, "EXPERT_CACHE_COPY", "both")
    assert memory.expert_host_share(cfg, 1, 0.5, cpu=True) == 1.0
    assert memory.expert_host_share(cfg, 1, 0.5, cpu=True, copy="single") == (64 + memory.CACHE_COPY_SPARES) / 128
    monkeypatch.setattr(memory, "EXPERT_CACHE_COPY", "single")
    assert memory.expert_host_share(cfg, 1, 0.5, cpu=True) == (64 + memory.CACHE_COPY_SPARES) / 128
    assert memory.expert_host_share(cfg, 1, 0.5, cpu=True, copy="both") == 1.0
    monkeypatch.setattr(memory, "CPU_EXPERT_POOL", "off")
    assert memory.expert_host_share(cfg, 1, 0.5, cpu=True) == 0.5
