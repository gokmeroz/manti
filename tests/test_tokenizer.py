"""Check the Step 30 tokenizer reference and the frozen Mantı tokenizer.

These tests use only the standard library, so CI runs them without the
Hugging Face `tokenizers` package or the SimpleStories splits. They cover:

- the ASCII pre-tokenizer rule and GPT-2's byte-to-character map,
- the BPE merge order of the reference on a small hand-built tokenizer,
- rejection of tokenizer.json files the reference does not support,
- the frozen tokenizer: its hash against the Step 30 record, and every
  parity case that Hugging Face `tokenizers` produced in train.py.
"""

import hashlib
import json
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "tokenizer"))
import bpe

FROZEN = ROOT / "training" / "tokenizer" / "manti-v0.1" / "tokenizer.json"
PARITY = ROOT / "tests" / "fixtures" / "tokenizer_parity.json"
RECORD = ROOT / "benchmarks" / "results" / "2026-12-25_step30_tokenizer.json"


def tiny_spec(merges):
    """A tokenizer.json in the trained layout with only the given merges.

    IDs follow the trainer's order: the two special tokens, the 256 byte
    characters sorted, then one new token per merge.
    """
    vocab = {t: i for i, t in enumerate(bpe.SPECIAL_TOKENS)}
    for c in sorted(bpe.BYTE_TO_CHAR.values()):
        vocab[c] = len(vocab)
    for left, right in merges:
        vocab.setdefault(left + right, len(vocab))
    return {
        "added_tokens": [{"id": i, "content": t, "special": True} for i, t in enumerate(bpe.SPECIAL_TOKENS)],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": bpe.PATTERN}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        ]},
        "post_processor": None,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": False, "vocab": vocab, "merges": [list(m) for m in merges]},
    }


def tokens(tok, data):
    """Token strings for bytes, for readable assertions."""
    return [tok.id_to_token[i] for i in tok.encode(data)]


class PretokenizeTest(unittest.TestCase):
    def test_known_splits(self):
        """Contractions, the last space of a run and newlines split as GPT-2 does."""
        self.assertEqual(
            bpe.pretokenize(b"don't  stop\n\nAs she"),
            [b"don", b"'t", b" ", b" stop", b"\n", b"\n", b"As", b" she"],
        )
        self.assertEqual(bpe.pretokenize(b"end  "), [b"end", b"  "])
        self.assertEqual(bpe.pretokenize(b"DON'T"), [b"DON", b"'", b"T"])
        self.assertEqual(bpe.pretokenize(b"3.14 cats"), [b"3", b".", b"14", b" cats"])
        self.assertEqual(bpe.pretokenize(b""), [])

    def test_utf8_sequences_stay_whole(self):
        """Bytes of one non-ASCII character never land in two pre-tokens."""
        self.assertEqual(bpe.pretokenize("Ör".encode()), ["Ö".encode(), b"r"])
        self.assertEqual(bpe.pretokenize("a\u00a0b".encode()), [b"a", "\u00a0".encode(), b"b"])

    def test_pieces_partition_any_bytes(self):
        """Every byte belongs to exactly one pre-token, for random input too."""
        rng = random.Random(30)
        samples = [bytes(range(256)), b"\x00\xff \n\t x"]
        samples += [bytes(rng.randrange(256) for _ in range(rng.randrange(1, 64))) for _ in range(300)]
        for data in samples:
            pieces = bpe.pretokenize(data)
            self.assertEqual(b"".join(pieces), data)
            self.assertTrue(all(pieces))

    def test_rejects_str(self):
        with self.assertRaises(TypeError):
            bpe.pretokenize("text")


class ByteMapTest(unittest.TestCase):
    def test_gpt2_byte_map(self):
        """256 distinct characters; space is Ġ, LF is Ċ and letters map to themselves."""
        self.assertEqual(len(set(bpe.BYTE_TO_CHAR.values())), 256)
        self.assertEqual(bpe.BYTE_TO_CHAR[0x20], "Ġ")
        self.assertEqual(bpe.BYTE_TO_CHAR[0x0A], "Ċ")
        self.assertEqual(bpe.BYTE_TO_CHAR[ord("A")], "A")
        self.assertEqual(bpe.BYTE_TO_CHAR[0x00], "Ā")


class MergeOrderTest(unittest.TestCase):
    def test_lower_rank_wins(self):
        """The earlier merge is applied first, whatever its position."""
        a = bpe.Tokenizer(tiny_spec([("b", "c"), ("a", "b")]))
        self.assertEqual(tokens(a, b"abc"), ["a", "bc"])
        b = bpe.Tokenizer(tiny_spec([("a", "b"), ("b", "c")]))
        self.assertEqual(tokens(b, b"abc"), ["ab", "c"])

    def test_overlapping_pairs_merge_left_first(self):
        """In "aaa" the left pair merges; "aaaa" becomes two pairs, then one token."""
        tok = bpe.Tokenizer(tiny_spec([("a", "a"), ("aa", "aa")]))
        self.assertEqual(tokens(tok, b"aaa"), ["aa", "a"])
        self.assertEqual(tokens(tok, b"aaaa"), ["aaaa"])
        self.assertEqual(tokens(tok, b"aaaaa"), ["aaaa", "a"])

    def test_merges_stop_at_pre_token_boundaries(self):
        """A space starts a new pre-token, so "a" + "Ġa" never merges across it."""
        tok = bpe.Tokenizer(tiny_spec([("Ġ", "a"), ("a", "Ġa")]))
        self.assertEqual(tokens(tok, b"a a"), ["a", "Ġa"])

    def test_specials_by_id_only(self):
        """BOS and EOS come from flags; literal "<|eos|>" stays ordinary bytes."""
        tok = bpe.Tokenizer(tiny_spec([]))
        self.assertEqual(tok.encode(b"", bos=True, eos=True), [0, 1])
        self.assertEqual(tok.encode(b""), [])
        ids = tok.encode(b"<|eos|>")
        self.assertEqual(len(ids), len(b"<|eos|>"))
        self.assertNotIn(1, ids)

    def test_decode(self):
        """Specials are dropped by default, shown by name on request; bad IDs raise."""
        tok = bpe.Tokenizer(tiny_spec([("h", "i")]))
        ids = tok.encode(b"hi \xff", bos=True, eos=True)
        self.assertEqual(tok.decode(ids), b"hi \xff")
        self.assertEqual(tok.decode(ids, skip_special=False), b"<|bos|>hi \xff<|eos|>")
        with self.assertRaises(ValueError):
            tok.decode([len(tok)])


class RejectTest(unittest.TestCase):
    def check(self, change):
        spec = tiny_spec([("a", "b")])
        change(spec)
        with self.assertRaises(ValueError):
            bpe.Tokenizer(spec)

    def test_unsupported_files(self):
        """Any setting that would encode differently from the reference is refused."""
        self.check(lambda s: s["pre_tokenizer"]["pretokenizers"][0]["pattern"].update(Regex=r"\s+|\S+"))
        self.check(lambda s: s["pre_tokenizer"]["pretokenizers"][1].update(use_regex=True))
        self.check(lambda s: s.update(normalizer={"type": "NFC"}))
        self.check(lambda s: s.update(post_processor={"type": "TemplateProcessing"}))
        self.check(lambda s: s["model"].update(unk_token="<unk>"))
        self.check(lambda s: s["model"].update(ignore_merges=True))
        self.check(lambda s: s["added_tokens"].reverse())
        self.check(lambda s: s["model"]["vocab"].pop("Ġ"))
        self.check(lambda s: s["model"]["merges"].append(["x", "y"]))


class FrozenTokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = bpe.Tokenizer.from_file(FROZEN)
        cls.record = json.loads(RECORD.read_text())
        cls.parity = json.loads(PARITY.read_text(encoding="utf-8"))

    def test_hash_matches_record_and_fixtures(self):
        """The committed file is the one the record and the fixtures describe."""
        digest = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
        self.assertEqual(digest, self.record["tokenizer"]["sha256"])
        self.assertEqual(digest, self.parity["tokenizer_sha256"])
        self.assertEqual(len(self.tok), self.record["tokenizer"]["vocab_size"])
        self.assertEqual((self.tok.bos_id, self.tok.eos_id), (0, 1))

    def test_parity_cases(self):
        """The reference reproduces every recorded ID list and decodes it back."""
        self.assertGreaterEqual(len(self.parity["cases"]), 30)
        for case in self.parity["cases"]:
            with self.subTest(case["name"]):
                data = bytes.fromhex(case["hex"])
                if case["text"] is not None:
                    self.assertEqual(case["text"].encode("utf-8"), data)
                self.assertEqual(self.tok.encode(data), case["ids"])
                self.assertEqual(self.tok.decode(case["ids"]), data)
                self.assertTrue(all(1 < i < len(self.tok) for i in case["ids"]))

    def test_every_byte_has_one_token(self):
        """Byte fallback: each byte value alone encodes to a single token."""
        for b in range(256):
            with self.subTest(byte=b):
                ids = self.tok.encode(bytes([b]))
                self.assertEqual(len(ids), 1)
                self.assertEqual(self.tok.decode(ids), bytes([b]))


if __name__ == "__main__":
    unittest.main()
