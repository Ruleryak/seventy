"""Without --max-num-seqs, a start keeps one request at the model's full context in its KV cache when two or more
streams can: memory.auto_streams takes the most such streams (up to 8), and the 32,768-token rule only when even two
streams cannot hold the full context. Flash-Next on three 32 GB GPUs (42 MiB of state per stream, 7,020 bytes of KV
per token) is the case: 8 streams left less than its 262,144 tokens."""

from seventy import memory

PER_SLOT = 44_177_813
PER_BLOCK = 112_320
SIZE = dict(max_model_len=262_144, block_size=16, prefix_cache=True, host=True)


def kv(budget, streams):
    return memory.kv_blocks(budget, streams, PER_SLOT, PER_BLOCK, **SIZE)[0] * 16


def test_the_most_streams_that_hold_the_full_context():
    for budget, want in ((2_550_000_000, 7), (2_500_000_000, 6), (2_400_000_000, 5)):
        assert kv(budget, 8) < 262_144
        assert memory.auto_streams(budget, PER_SLOT, PER_BLOCK, **SIZE) == want
        assert kv(budget, want) >= 262_144 > kv(budget, want + 1)


def test_the_32k_rule_when_two_streams_cannot_hold_the_full_context():
    budget = 1_500_000_000
    assert kv(budget, 2) < 262_144 and kv(budget, 8) >= memory.SMALL_KV_TOKENS
    assert memory.auto_streams(budget, PER_SLOT, PER_BLOCK, **SIZE) == 8


def test_eight_streams_when_they_hold_the_full_context():
    assert memory.auto_streams(40 << 30, PER_SLOT, PER_BLOCK, **SIZE) == memory.AUTO_STREAMS


def test_fewer_streams_never_leave_a_smaller_kv_cache_without_the_host_tier():
    """Without the host tier, the default prefix-cache entries shrink (down to one per stream) when three per stream
    leave less than the KV cache that one request of SMALL_KV_TOKENS needs, so fewer streams never leave a smaller KV
    cache than more streams, and auto_streams takes the most streams that leave that cache. Numbers of Inkling 2 Mini
    on two 16 GB V100s without a drafter (91 MB per state slot, 132 KiB per KV block, context 1,048,576): before,
    two streams with six entries left 2,304 KV tokens and three streams with three entries 23,904, and the start
    took one stream."""
    per_slot, per_block, budget = 91_253_701, 135_168, 840_754_176
    size = dict(max_model_len=1_048_576, block_size=16, prefix_cache=True, host=False)
    tokens = [memory.kv_blocks(budget, n, per_slot, per_block, **size)[0] * 16 for n in range(1, 9)]
    assert tokens == sorted(tokens, reverse=True)
    streams = memory.auto_streams(budget, per_slot, per_block, **size)
    assert streams == 2
    assert tokens[streams - 1] >= memory.SMALL_KV_TOKENS > tokens[streams]
