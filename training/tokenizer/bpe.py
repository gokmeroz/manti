"""Standard-library reference for the Mantı byte-level BPE tokenizer.

Step 30 (issue #44). This module defines the tokenizer's behaviour without
the Hugging Face `tokenizers` package, so CI can test it and the native C
encoder in Step 37 has a short, readable specification to match.

Input: a `tokenizer.json` written by training/tokenizer/train.py.
Output: token IDs for raw bytes, and raw bytes for token IDs.
Side effects: none. Reading the JSON file is the only I/O.

The encoder works on bytes rather than Python strings. For valid UTF-8 it
gives the same IDs as Hugging Face `tokenizers` with
`encode_special_tokens = True` (checked by the parity fixtures and by the
full validation-split comparison in train.py). It also accepts invalid
UTF-8, which the C encoder will receive from files or the keyboard.
"""

import json
import re

# ---------------------------------------------------------------------------
# Fixed design constants. Changing any of them changes the token IDs of
# existing text, so it needs a new tokenizer version and a new record.
# ---------------------------------------------------------------------------

# Special tokens and their IDs. The trainer places them first, so BOS is 0
# and EOS is 1. They are added by ID only: text that happens to read
# "<|eos|>" is encoded as ordinary bytes (see encode()).
BOS = "<|bos|>"
EOS = "<|eos|>"
SPECIAL_TOKENS = (BOS, EOS)

# The six ASCII whitespace bytes: tab, LF, VT, FF, CR and space. Writing
# them as hex escapes keeps Oniguruma (used by `tokenizers`) and Python's
# `re` in exact agreement, because \s and \v differ between engines.
WHITESPACE = r"\x09\x0A\x0B\x0C\x0D\x20"

# Pre-tokenizer pattern. It is GPT-2's split rule with every character
# class written in ASCII, so the C encoder needs no Unicode tables:
#   1. English contractions ('s 't 'd 'm 'll 've 're), case-sensitive.
#   2. An optional space followed by ASCII letters.
#   3. An optional space followed by ASCII digits.
#   4. An optional space followed by anything else that is not whitespace.
#      Every byte of a non-ASCII character lands here, so a UTF-8 sequence
#      is never split between two pre-tokens.
#   5. A whitespace run that is not followed by a non-whitespace byte. The
#      lookahead leaves the last space of a run to join the next word.
#   6. Any remaining whitespace run.
# BPE merges never cross a pre-token boundary.
PATTERN = (
    rf"'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]+| ?[^{WHITESPACE}A-Za-z0-9]+"
    rf"|[{WHITESPACE}]+(?![^{WHITESPACE}])|[{WHITESPACE}]+"
)
_PATTERN_BYTES = re.compile(PATTERN.encode("ascii"))

# Sorts after every real merge rank.
_NO_MERGE = float("inf")


def bytes_to_unicode():
    """Return GPT-2's map from each byte value 0-255 to one printable character.

    Byte-level BPE stores tokens as strings of these characters, so a space
    (0x20) appears as "Ġ" and LF (0x0A) as "Ċ" inside tokenizer.json.
    Printable Latin-1 bytes map to themselves; the other 68 bytes map to
    U+0100 upwards in byte order. Hugging Face's ByteLevel uses this map.
    """
    keep = list(range(ord("!"), ord("~") + 1))
    keep += list(range(ord("¡"), ord("¬") + 1))
    keep += list(range(ord("®"), ord("ÿ") + 1))
    table = {}
    extra = 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + extra)
            extra += 1
    return table


BYTE_TO_CHAR = bytes_to_unicode()
CHAR_TO_BYTE = {c: b for b, c in BYTE_TO_CHAR.items()}


def pretokenize(data):
    """Split raw bytes into the pre-tokens that BPE merges inside.

    Every input byte belongs to exactly one pre-token and the pieces join
    back to the input, which test_tokenizer.py checks. Empty input gives an
    empty list.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("pretokenize() takes bytes")
    return [m.group(0) for m in _PATTERN_BYTES.finditer(bytes(data))]


class Tokenizer:
    """Byte-level BPE encoder and decoder loaded from a tokenizer.json.

    Only the configuration that train.py writes is accepted: a BPE model
    without unknown token, dropout, subword prefixes or byte fallback, our
    exact pre-tokenizer, and the two special tokens at IDs 0 and 1. Any
    other file raises ValueError rather than encoding differently.
    """

    def __init__(self, spec):
        model = spec.get("model", {})
        if model.get("type") != "BPE":
            raise ValueError("not a BPE tokenizer")
        for key in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"):
            if model.get(key) is not None:
                raise ValueError(f"unsupported BPE option: {key}")
        if model.get("byte_fallback") or model.get("ignore_merges"):
            raise ValueError("unsupported BPE option: byte_fallback or ignore_merges")
        if spec.get("normalizer") is not None:
            raise ValueError("a normalizer is not supported")
        if spec.get("post_processor") is not None:
            raise ValueError("a post-processor is not supported")
        if _pattern_of(spec) != PATTERN:
            raise ValueError("pre-tokenizer differs from the Mantı pattern")

        self.vocab = dict(model["vocab"])
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        if len(self.id_to_token) != len(self.vocab) or sorted(self.id_to_token) != list(range(len(self.vocab))):
            raise ValueError("token IDs must be unique and contiguous from 0")

        # Special tokens must sit at the fixed IDs and be the only added tokens.
        added = [(t["id"], t["content"]) for t in spec.get("added_tokens", [])]
        if added != list(enumerate(SPECIAL_TOKENS)):
            raise ValueError(f"expected special tokens {SPECIAL_TOKENS} at IDs 0 and 1")
        self.special_ids = {i for i, _ in added}

        # Every byte needs its own token, otherwise some input cannot be encoded.
        missing = [b for b, c in BYTE_TO_CHAR.items() if c not in self.vocab]
        if missing:
            raise ValueError(f"{len(missing)} byte values have no token")

        # Merge rank: a lower number was learned earlier and is applied first.
        self.ranks = {}
        for rank, pair in enumerate(model["merges"]):
            left, right = pair.split(" ") if isinstance(pair, str) else pair
            if left + right not in self.vocab:
                raise ValueError(f"merge {rank} produces a token missing from the vocabulary")
            self.ranks[(left, right)] = rank
        self._cache = {}

    @classmethod
    def from_file(cls, path):
        """Load a tokenizer.json from disk. Raises ValueError for other configurations."""
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @property
    def bos_id(self):
        return self.vocab[BOS]

    @property
    def eos_id(self):
        return self.vocab[EOS]

    def __len__(self):
        return len(self.vocab)

    def _bpe(self, piece):
        """Merge one pre-token and return its token strings.

        At each step the adjacent pair with the lowest merge rank is joined.
        Every non-overlapping occurrence of that pair is joined from left to
        right before the next rank is considered, which gives the same result
        as the priority queue in Hugging Face's BPE model.
        """
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        symbols = [BYTE_TO_CHAR[b] for b in piece]
        while len(symbols) > 1:
            # Pairs without a merge rank sort last and stop the loop.
            rank, (left, right) = min(
                (self.ranks.get(pair, _NO_MERGE), pair) for pair in zip(symbols, symbols[1:])
            )
            if rank == _NO_MERGE:
                break
            merged = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
                    merged.append(left + right)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        # A long story repeats the same words, so caching pays off. The bound
        # keeps memory flat on inputs with endless unique pre-tokens.
        if len(self._cache) < 200_000:
            self._cache[piece] = symbols
        return symbols

    def encode(self, data, bos=False, eos=False):
        """Return the token IDs of raw bytes.

        `bos` and `eos` add the special tokens by ID. Text that contains the
        characters "<|eos|>" is encoded as those ordinary bytes, never as the
        special token, so typed input cannot end a story early. A str is
        accepted and encoded as UTF-8.
        """
        if isinstance(data, str):
            data = data.encode("utf-8")
        ids = [self.bos_id] if bos else []
        for piece in pretokenize(data):
            ids.extend(self.vocab[t] for t in self._bpe(piece))
        if eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special=True):
        """Return the raw bytes of token IDs.

        Special tokens are dropped by default, as the PSP display does. With
        `skip_special=False` they appear as their ASCII names. The result may
        be invalid UTF-8 when a multi-byte character is split across a cut,
        so callers decide how to display it. Unknown IDs raise ValueError.
        """
        out = bytearray()
        for i in ids:
            token = self.id_to_token.get(i)
            if token is None:
                raise ValueError(f"unknown token ID {i}")
            if i in self.special_ids:
                if not skip_special:
                    out += token.encode("ascii")
                continue
            out += bytes(CHAR_TO_BYTE[c] for c in token)
        return bytes(out)

    def token_bytes(self, i):
        """Return the bytes one non-special token stands for."""
        return bytes(CHAR_TO_BYTE[c] for c in self.id_to_token[i])


def _pattern_of(spec):
    """Return the Split regex of a tokenizer.json, or None if the layout differs.

    The expected pre-tokenizer is Sequence[Split(PATTERN, isolated),
    ByteLevel(add_prefix_space=False, use_regex=False)].
    """
    pre = spec.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not steps or len(steps) != 2:
        return None
    split, level = steps
    if split.get("type") != "Split" or split.get("behavior") != "Isolated" or split.get("invert"):
        return None
    if level.get("type") != "ByteLevel" or level.get("add_prefix_space") or level.get("use_regex"):
        return None
    return split.get("pattern", {}).get("Regex")
