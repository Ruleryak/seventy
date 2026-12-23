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


def test_token_counts_without_an_entry_take_the_verify_kernel(monkeypatch):
    """A token count missing from VERIFY_FROM sends every sequence to the verify kernel (threshold 0)."""
    monkeypatch.setattr(attention_hd, "VERIFY_FROM", {8: 4096})
    assert attention_hd.verify_tokens_from(8) == 4096
    assert attention_hd.verify_tokens_from(5) == 0
