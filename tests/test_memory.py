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
