"""Mistral's Tekken tokenizer (tekken.json) on the `tokenizers` library.

Tekken is a byte-level BPE in the tiktoken style: a regular expression splits the text, and each piece becomes the
tokens of the lowest-rank merges of its bytes. The first `default_num_special_tokens` ids are control tokens; the
regular token of rank r has the id r + that number. The vocabulary is cut at `default_vocab_size`.

The BPE here is the conversion of transformers (MistralConverter in transformers/integrations/mistral/tokenizer.py,
Apache-2.0, Copyright Mistral AI and The Hugging Face team): the merges are the splits of each token into two tokens,
in the order of the merged token's rank, and a piece that is one token is not split (tiktoken does the same). The
token ids, the decoding and the special-token rules follow the Tekkenizer of mistral_common
(mistral_common/tokens/tokenizers/tekken.py, Apache-2.0, Copyright Mistral AI): encoding never makes a control token
from text, and decoding takes the control tokens apart from the text tokens.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from pathlib import Path

from .prefix_tokens import LONG_TEXT

TEXT_TAGS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")
"""Control tokens that a decoded reply keeps as text (the reply parser finds reasoning and tool calls by them), as
the reference's MistralTokenizer keeps them when it skips special tokens."""

TAG_MARKS = {"[THINK]": "\ud800", "[/THINK]": "\ud801", "[TOOL_CALLS]": "\ud802", "[ARGS]": "\ud803"}
"""The characters that stand for the TEXT_TAGS tokens in a reply decoded for the reply parser (Tekken.marked): lone
surrogates, which decoded UTF-8 text never holds, so the parser finds the tags by token and a tag that the model writes
with ordinary tokens stays text, as in the reference, which matches the tags by token id."""

FILLER = "<SPECIAL_{id}>"
"""The text of a control token id that tekken.json does not name (mistral_common's SPECIAL_TOKEN_TEMPLATE)."""

CHUNK_CHARS = 16384
"""Texts longer than this are cut into parts of about this many characters, which encode in parallel."""

SAFE_CUT = re.compile(r"\n(?=[^\W\d_])")
"""A line break before a letter. No piece of the Tekken pattern spans it: the pieces that hold a line break end with
line breaks (or a slash), and a piece of letters cannot start with a line break. So the text before the cut and the
text after it give the same tokens alone as together."""


@dataclass
class Encoded:
    """The token ids of a text (the `ids` of a `tokenizers.Encoding`)."""

    ids: list[int]


def cut_points(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """The text in parts of at least `size` characters (the last may be shorter), cut at SAFE_CUT positions."""
    parts, last = [], 0
    for match in SAFE_CUT.finditer(text, size):
        if match.end() - last >= size:
            parts.append(text[last:match.end()])
            last = match.end()
    parts.append(text[last:])
    return parts


def byte_alphabet() -> dict[int, str]:
    """The byte-to-character table of byte-level BPE (GPT-2): printable bytes map to themselves, the others to
    characters from 256 on."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    chars = keep[:]
    extra = 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(keep, chars, strict=True)}


BYTE_CHARS = byte_alphabet()
LATIN1_TO_BPE = {b: c for b, c in BYTE_CHARS.items()}


def piece_text(data: bytes) -> str:
    """The byte-level BPE text of a token's bytes."""
    return data.decode("latin-1").translate(LATIN1_TO_BPE)


def bpe_merges(ranks: dict[bytes, int]) -> list[tuple[str, str]]:
    """The merges that make a byte-level BPE give the tokens of a tiktoken rank table: every split of a token into
    two tokens, ordered by the rank of the token, then by the ranks of the left and the right part."""
    merges = []
    for token, _ in sorted(ranks.items(), key=lambda item: item[1]):
        if len(token) < 2:
            continue
        splits = [(ranks[token[:i]], ranks[token[i:]], i) for i in range(1, len(token))
                  if token[:i] in ranks and token[i:] in ranks]
        splits.sort()
        merges.extend((piece_text(token[:i]), piece_text(token[i:])) for _, _, i in splits)
    return merges


class Tekken:
    """A Tekken tokenizer with the methods of `tokenizers.Tokenizer` that seventy's API uses: encode, encode_batch,
    decode, token_to_id, id_to_token and get_vocab_size.

    encode never gives a control token: a control token's text in the input is ordinary text. decode with
    skip_special_tokens keeps TEXT_TAGS as text and drops the other control tokens; without it, every control token
    shows as its text."""

    def __init__(self, path: str | Path):
        from tokenizers import Regex, Tokenizer, decoders, pre_tokenizers
        from tokenizers.models import BPE

        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        config = raw["config"]
        self.version: str = config.get("version", "")
        self.num_special: int = int(config["default_num_special_tokens"])
        self.vocab_size: int = int(config["default_vocab_size"])
        named = raw.get("special_tokens") or []
        texts = [FILLER.format(id=i) for i in range(self.num_special)]
        for token in named:
            texts[int(token["rank"])] = token["token_str"]
        self.special_texts: list[str] = texts
        self.special_ids: dict[str, int] = {t: i for i, t in enumerate(texts)}
        self.tag_ids = frozenset(self.special_ids[t] for t in TEXT_TAGS if t in self.special_ids)
        inner = raw["vocab"][: self.vocab_size - self.num_special]
        ranks = {base64.b64decode(t["token_bytes"]): int(t["rank"]) for t in inner}
        if len(ranks) != len(inner) or any(ranks.get(bytes([b])) != b for b in range(256)):
            raise ValueError(f"{path}: the vocabulary is not a Tekken byte-level BPE")
        vocab = {piece_text(token): rank + self.num_special for token, rank in ranks.items()}
        self.bpe = Tokenizer(BPE(vocab, bpe_merges(ranks), fuse_unk=False, ignore_merges=True))
        self.bpe.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(config["pattern"]), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        self.bpe.decoder = decoders.ByteLevel()
        self.image = raw.get("image")
        self.model_settings = raw.get("model_settings_builder")

    def encode(self, text: str, add_special_tokens: bool = False) -> Encoded:
        """The token ids of plain text (control tokens are never made from text)."""
        return Encoded(self.ids(text))

    def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[Encoded]:
        """The token ids of several plain texts."""
        return [Encoded(self.ids(text)) for text in texts]

    def ids(self, text: str) -> list[int]:
        """The token ids of plain text. A text of LONG_TEXT characters or more goes through encode_batch of
        `tokenizers`, which releases the GIL; a long text is cut at safe points (SAFE_CUT) and its parts encode in
        parallel."""
        if len(text) < LONG_TEXT:
            return self.bpe.encode(text, add_special_tokens=False).ids
        out: list[int] = []
        for part in self.bpe.encode_batch(cut_points(text), add_special_tokens=False):
            out.extend(part.ids)
        return out

    def decode(self, ids, skip_special_tokens: bool = True, marks: bool = False) -> str:
        """The text of token ids. A run of text tokens decodes as one byte string (an incomplete UTF-8 sequence at
        its end shows as U+FFFD); control tokens show as their text, or only TEXT_TAGS with skip_special_tokens
        (with marks: as their TAG_MARKS character). An id at or above the vocabulary size raises ValueError (no text
        of the reply is dropped)."""
        outside = [t for t in ids if t >= self.vocab_size]
        if outside:
            raise ValueError(f"token id {outside[0]} is outside the vocabulary of {self.vocab_size} tokens")
        out = []
        for special, run in groupby(ids, lambda t: t < self.num_special):
            run = list(run)
            if not special:
                out.append(self.bpe.decode(run, skip_special_tokens=False))
            elif skip_special_tokens:
                texts = (self.special_texts[t] for t in run if t in self.tag_ids)
                out.extend(TAG_MARKS[t] if marks else t for t in texts)
            else:
                out.extend(self.special_texts[t] for t in run if t >= 0)
        return "".join(out)

    def marked(self) -> "MarkedTekken":
        """This tokenizer for the reply parser: decode gives the TEXT_TAGS tokens as TAG_MARKS characters."""
        return MarkedTekken(self)

    def decode_bytes(self, token_id: int) -> bytes:
        """The bytes of one text token, or the UTF-8 text of a control token."""
        if token_id < self.num_special:
            return self.special_texts[token_id].encode()
        piece = self.bpe.id_to_token(token_id)
        return bytes(self._char_bytes[c] for c in piece) if piece is not None else b""

    @cached_property
    def _char_bytes(self) -> dict[str, int]:
        return {c: b for b, c in BYTE_CHARS.items()}

    def token_to_id(self, text: str) -> int | None:
        """The id of a control token's text, else of the text token with these UTF-8 bytes (None if none)."""
        if text in self.special_ids:
            return self.special_ids[text]
        return self.bpe.token_to_id(piece_text(text.encode()))

    def id_to_token(self, token_id: int) -> str | None:
        """The text of a control token, or the byte-level BPE text of a text token."""
        if 0 <= token_id < self.num_special:
            return self.special_texts[token_id]
        return self.bpe.id_to_token(token_id)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        """The number of token ids (control and text tokens)."""
        return self.vocab_size

    @property
    def bos_id(self) -> int | None:
        """The id of the start token <s> (the server puts it before plain-text prompts), None without one."""
        return self.special_ids.get("<s>")

    def special(self, text: str) -> int:
        """The id of a control token; raises KeyError when the tokenizer has no such token."""
        return self.special_ids[text]


class MarkedTekken:
    """A Tekken tokenizer whose decode gives the TEXT_TAGS tokens as TAG_MARKS characters (for the reply parser)."""

    def __init__(self, tok: Tekken):
        self.tok = tok

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        """Tekken.decode with marks."""
        return self.tok.decode(ids, skip_special_tokens, marks=True)
