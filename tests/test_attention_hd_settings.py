"""The verify thresholds of the head-128 attention (seventy.ops.attention_hd.VERIFY_FROM and its developer setting
SEVENTY_HD_VERIFY_FROM), without a GPU."""

from seventy.ops import attention_hd


def test_verify_from_setting_reads_token_counts_and_inf():
    """SEVENTY_HD_VERIFY_FROM="T:keys,..." gives a context threshold per token count; "inf" keeps the per-token
    blocks at every context; no setting keeps the table."""
    got = attention_hd._parse_verify_from("2:inf,8:16384, 16:0")
    assert got == {2: attention_hd.INT_MAX, 8: 16384, 16: 0}
    assert attention_hd._parse_verify_from("") is None
    assert attention_hd._parse_verify_from(None) is None


def test_the_table_is_keyed_by_tokens_and_sequences(monkeypatch):
    """Without the developer setting, VERIFY_TABLE gives the threshold per (tokens, sequences): 8 tokens per-token
    below 23,680 keys at 1 sequence, the verify kernel at 3 and at 9 sequences; 2 tokens per-token at every context
    up to 8 sequences. The setting (VERIFY_FROM) replaces it for every sequence count."""
    monkeypatch.setattr(attention_hd, "VERIFY_FROM", {})
    assert attention_hd.verify_tokens_from(8, 1) == 23680
    assert attention_hd.verify_tokens_from(8, 3) == 0
    assert attention_hd.verify_tokens_from(8, 9) == 0
    assert attention_hd.verify_tokens_from(2, 8) == attention_hd.INT_MAX
    monkeypatch.setattr(attention_hd, "VERIFY_FROM", {8: 1000})
    assert attention_hd.verify_tokens_from(8, 1) == 1000 and attention_hd.verify_tokens_from(8, 3) == 1000


def test_token_counts_without_an_entry_take_the_verify_kernel(monkeypatch):
    """A token count missing from VERIFY_FROM sends every sequence to the verify kernel (threshold 0)."""
    monkeypatch.setattr(attention_hd, "VERIFY_FROM", {8: 4096})
    assert attention_hd.verify_tokens_from(8) == 4096
    assert attention_hd.verify_tokens_from(5) == 0


def test_the_decode_options_are_keyword_only():
    """attention_hd.decode takes splits, verify_from, token_splits and workspace by name only: a caller that passes
    one of them by position (in the place of another) gets a TypeError instead of a wrong split layout."""
    import inspect

    import pytest

    params = inspect.signature(attention_hd.decode).parameters
    assert [n for n, p in params.items() if p.kind is inspect.Parameter.KEYWORD_ONLY] == [
        "splits", "verify_from", "token_splits", "workspace"]
    with pytest.raises(TypeError):
        attention_hd.decode(*range(13), 40)


def test_the_token_variant_names_its_split_count(monkeypatch):
    """decode_tokens (the "tokens" row-invariant attention) passes the split count of one sequence by name (splits=),
    not by position: on the warp decode kernel (16 query heads per KV head, INT8 blocks of 16) as the split count of
    the step's per-token blocks (verify_from INT_MAX, token_splits); on other caches (blocks of 12 tokens) as the
    split count of a plain step per token (token_layout)."""
    import torch

    from seventy.ops import kernels

    seen = []
    monkeypatch.setattr(kernels, "_sm_count", lambda device: 80)
    monkeypatch.setattr(attention_hd, "decode", lambda *args, **kwargs: seen.append((args, kwargs)))
    seqs, n, hq, hkv = 2, 3, 32, 2
    q = torch.zeros(seqs * n, hq, 128, dtype=torch.float16)
    tables = torch.zeros(seqs, 4, dtype=torch.int32)
    starts = torch.arange(0, seqs * n + 1, n, dtype=torch.int32)
    lens = torch.tensor([40, 7], dtype=torch.int32)
    for block in (16, 12):
        k_cache = torch.zeros(8, block, hkv, 128, dtype=torch.int8)
        attention_hd.decode_tokens(q, q, k_cache, k_cache, tables, starts, lens, n, 0.1)
    s1 = attention_hd.decode_splits(1, hkv, hq // hkv, torch.zeros(8, 16, hkv, 128, dtype=torch.int8))
    (args, kwargs), (args12, kwargs12) = seen
    assert len(args) == 13 and args[7:9] == (n, 0)
    assert kwargs == {"splits": s1, "verify_from": attention_hd.INT_MAX, "token_splits": s1}
    assert len(args12) == 13 and args12[7:9] == (1, 0)
    assert kwargs12 == {"splits": attention_hd.decode_splits(1, hkv, hq // hkv,
                                                             torch.zeros(8, 12, hkv, 128, dtype=torch.int8))}


def test_every_call_of_the_verify_launch_names_both_options():
    """csrc: verify_i8_hd_launch takes its two options as VerifyCanon and VerifyShortBelow (types that no int and
    neither other option converts to: static_assert in csrc/attention_hd_warp.cuh), and every call names both, in
    that order (or passes on verify_hd_launch's own VerifyShortBelow); verify_tile_hd_launch and verify_hd_launch
    (the kernel of the steps outside the row-invariant mode) take VerifyShortBelow last, and every call names it."""
    import re
    from pathlib import Path

    csrc = Path(__file__).resolve().parents[1] / "csrc"
    text = "\n".join(p.read_text() for p in sorted(csrc.glob("*.cu")) + sorted(csrc.glob("*.cuh")))
    found = {"verify_i8_hd_launch": 0, "verify_tile_hd_launch": 0, "verify_hd_launch": 0}
    for name in found:
        for m in re.finditer(rf"\b{name}\(", text):
            depth, i = 1, m.end()
            while depth:
                depth += {"(": 1, ")": -1}.get(text[i], 0)
                i += 1
            args = " ".join(text[m.end():i - 1].split())
            if name == "verify_i8_hd_launch":
                tail = args.rsplit(",", 2)[1:]
                if "cudaStream_t" in args:
                    assert [t.split()[0] for t in tail] == ["VerifyCanon", "VerifyShortBelow"], args
                    continue
                canon, below = (t.strip().removeprefix("seventy::") for t in tail)
                assert canon.startswith("VerifyCanon{") and (below.startswith("VerifyShortBelow{")
                                                             or below == "short_below"), args
            else:
                last = args.rsplit(",", 1)[1].strip()
                if "cudaStream_t" in args:
                    assert last.split()[0].split("::")[-1] == "VerifyShortBelow", args
                    continue
                assert last.startswith("VerifyShortBelow{") or last == "short_below", args
            found[name] += 1
    assert found["verify_i8_hd_launch"] >= 1 and found["verify_hd_launch"] >= 2 and found["verify_tile_hd_launch"] >= 1


def test_split_counts_never_take_more_blocks_than_sms(monkeypatch):
    """With one block per SM, a split count that needs more blocks than SMs runs a second wave of a few blocks: the
    default split counts of head-128 decode and verify steps (decode_splits) and of their per-token blocks take at
    most one block per SM whenever one split per unit fits; the Inkling 2 attention (attention_splits) rounds down
    unless that leaves more than 40 % of the SMs idle (then to the nearest)."""
    import torch

    from seventy.ops import inkling, kernels

    monkeypatch.setattr(kernels, "_sm_count", lambda device: 80)
    monkeypatch.setattr(inkling, "_sm_count", lambda device: 80)
    k_cache = torch.zeros(8, 16, 2, 128, dtype=torch.int8)
    for seqs in range(1, 41):
        for rows in (16, 48, 128, 256):
            groups = 1 if rows <= 16 else -(-rows // 128)
            units = seqs * 2 * groups
            splits = attention_hd.decode_splits(seqs, 2, rows, k_cache)
            assert splits >= 1 and (units > 80 or splits * units <= 80), (seqs, rows, splits)
        for heads in (1, 2, 4, 8):
            splits = inkling.attention_splits(seqs, 8, torch.device("cpu"), heads)
            units = max(1, seqs * 8 // heads)
            if (80 // units) * units >= 48:
                assert splits == 80 // units, (seqs, heads, splits)
            else:
                assert splits == max(1, min(128, round(80 / units))), (seqs, heads, splits)
