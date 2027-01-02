"""Replay the frozen Step 48 Hugging Face IDs with only the Python byte reference."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import step48_tokenizer as step
from training.tokenizer import bpe, train


class FrozenTokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Load only tracked assets so the same tests run offline in CI."""
        cls.record = json.loads((step.RESULTS / "2027-01-02_step48_tokenizer.json").read_text())
        cls.ref = bpe.Tokenizer.from_file(step.FROZEN)

    def test_pins(self):
        """Bind the new files to Step 46 and protect the original model's assets."""
        old = json.loads((step.RESULTS / "2027-01-01_step46_tokenizers.json").read_text())
        mix = next(t for t in old["tokenizers"] if t["vocab_size"] == 8192)
        self.assertEqual(train.sha256_file(step.FROZEN), mix["sha256"])
        self.assertEqual(self.record["tokenizer_sha256"], mix["repeat_sha256"])
        self.assertEqual(train.sha256_file(step.CONFIG), self.record["config_sha256"])
        self.assertEqual(train.sha256_file(train.FROZEN), old["tokenizers"][0]["sha256"])
        self.assertEqual(train.sha256_file(train.FROZEN.with_name("tokenizer_config.json")),
                         "aa453d26fcc83ca1a91fdb3a39fe4175a41e4a05f4fb51fa59520438df7968f5")

    def test_contract(self):
        """The two controls precede 256 individual bytes and 7,934 merges."""
        cfg = json.loads(step.CONFIG.read_text())
        self.assertEqual((cfg["bos_token"], cfg["eos_token"]), bpe.SPECIAL_TOKENS)
        self.assertTrue(cfg["split_special_tokens"])
        self.assertFalse(cfg["clean_up_tokenization_spaces"])
        self.assertEqual(cfg["model_max_length"], 256)
        self.assertEqual((len(self.ref), self.ref.bos_id, self.ref.eos_id), (8192, 0, 1))
        self.assertEqual({self.ref.token_bytes(i) for i in range(2, 258)},
                         {bytes([i]) for i in range(256)})
        self.assertEqual(len(self.ref.ranks), 7934)
        self.assertEqual(max(len(self.ref.token_bytes(i)) for i in range(2, 8192)), 32)

    def test_replay(self):
        """Match each saved ID and recover the input, even for non-UTF-8 bytes."""
        cases = self.record["cases"]
        self.assertEqual(len(cases), 39)
        self.assertEqual(sum(c["utf8"] for c in cases), 35)
        for case, (name, raw) in zip(cases, step.examples(self.ref), strict=True):
            with self.subTest(name=name):
                ids = case["ids"]
                self.assertEqual(case["name"], name)
                self.assertFalse({0, 1}.intersection(ids))
                self.assertEqual(self.ref.encode(raw), ids)
                self.assertEqual(self.ref.encode(raw, bos=True, eos=True), [0, *ids, 1])
                self.assertEqual(self.ref.decode([0, *ids, 1]), raw)

    def test_context(self):
        """Encoding preserves overflow for the caller to reject before inference."""
        for length in range(253, 257):
            text = " a" * length
            prompt = self.ref.encode(text, bos=True)
            row = self.ref.encode(text, bos=True, eos=True)
            self.assertEqual(len(prompt), length + 1)
            self.assertEqual(len(row), length + 2)
            self.assertEqual(self.ref.decode(row), text.encode())
