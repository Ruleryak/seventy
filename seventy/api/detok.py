"""Incremental detokenization: the new text of each new token, without splitting multi-byte characters."""

from __future__ import annotations

from tokenizers import Tokenizer


class IncrementalDecoder:
    """Decodes a growing token list. Text that ends in an incomplete UTF-8 sequence is held back until the next
    token completes it. A window of recent tokens keeps each step's decode short. skip_special_tokens: the special
    tokens (the end of the reply, for example) give no text (vLLM's default)."""

    def __init__(self, tokenizer: Tokenizer, window: int = 8, skip_special_tokens: bool = True):
        self.tok = tokenizer
        self.skip = skip_special_tokens
        self.ids: list[int] = []
        self.prefix_start = 0
        self.read_start = 0
        self.window = window

    def push(self, new_ids: list[int]) -> str:
        self.ids.extend(new_ids)
        prefix = self.tok.decode(self.ids[self.prefix_start : self.read_start], skip_special_tokens=self.skip)
        full = self.tok.decode(self.ids[self.prefix_start :], skip_special_tokens=self.skip)
        if full.endswith("�"):
            return ""
        text = full[len(prefix) :] if full.startswith(prefix) else full
        self.read_start = len(self.ids)
        self.prefix_start = max(0, self.read_start - self.window)
        return text

    def flush(self) -> str:
        prefix = self.tok.decode(self.ids[self.prefix_start : self.read_start], skip_special_tokens=self.skip)
        full = self.tok.decode(self.ids[self.prefix_start :], skip_special_tokens=self.skip)
        self.read_start = len(self.ids)
        return full[len(prefix) :] if full.startswith(prefix) else ""


class KeptTokens:
    """A tokenizer whose decode with skip_special_tokens keeps the text of the special tokens of keep (llama.cpp's
    preserved_tokens) and skips the other special tokens: those of special_ids (seventy.api.reply_rules
    .special_tokens: the added tokens of a tokenizers.Tokenizer, the control tokens of Tekken) that skip_special_tokens
    drops."""

    def __init__(self, tokenizer, keep: frozenset[int]):
        from .reply_rules import special_tokens

        self.tok = tokenizer
        self.keep = keep
        skipped = set()
        for text, t in special_tokens(tokenizer).items():
            if tokenizer.decode([t], skip_special_tokens=True) == "":
                skipped.add(t)
        self.skipped = frozenset(skipped)

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if not skip_special_tokens:
            return self.tok.decode(ids, skip_special_tokens=False)
        return self.tok.decode([t for t in ids if t in self.keep or t not in self.skipped], skip_special_tokens=False)
