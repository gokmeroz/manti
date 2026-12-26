"""Compare native MP01 bytes, frozen IDs and optional PyTorch model exports."""

import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from test_model import build_runner
from tools import export_manti as export
from training.tokenizer.bpe import Tokenizer

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from training.model.decoder import Decoder
    from tools.check_manti import reference, verify_weights


class PieceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Build the portable byte decoder even on hosts without PyTorch."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.runner = build_runner(folder.name, "tests/pieces_runner.c")
        cls.tokenizer = Tokenizer.from_file(export.FROZEN)
        cls.table = export.pieces(cls.tokenizer)

    def decode(self, ids, status=0, table=None, count=4096, size=None):
        """Require a clean result or the specific expected rejection code."""
        data = self.table if table is None else table
        result = subprocess.run([self.runner, str(len(data) if size is None else size),
                                 str(count), *map(str, ids)], input=data, capture_output=True)
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertEqual(result.stderr, b"")
        return result.stdout

    def test_fixtures(self):
        """Encode with Python and compare C bytes for text and invalid UTF-8."""
        fixture = json.loads((export.ROOT / "tests/fixtures/tokenizer_parity.json").read_text())
        self.assertEqual(export.digest(export.FROZEN.read_bytes()), fixture["tokenizer_sha256"])
        self.assertEqual(len(fixture["cases"]), 33)
        for case in fixture["cases"]:
            with self.subTest(case=case["name"]):
                raw = bytes.fromhex(case["hex"])
                self.assertEqual(self.tokenizer.encode(raw), case["ids"])
                self.assertEqual(self.decode([0, *case["ids"], 1]), raw)

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "install requirements-tokenizer.txt")
    def test_hugging_face(self):
        """Check all valid Unicode fixtures with the original training library."""
        from tokenizers import Tokenizer as HFTokenizer
        tokenizer = HFTokenizer.from_file(str(export.FROZEN))
        tokenizer.encode_special_tokens = True
        cases = json.loads((export.ROOT / "tests/fixtures/tokenizer_parity.json").read_text())["cases"]
        valid = [case for case in cases if case["source"] == "tokenizers"]
        self.assertEqual(len(valid), 29)
        for case in valid:
            ids = tokenizer.encode(case["text"], add_special_tokens=False).ids
            self.assertEqual(ids, case["ids"])
            self.assertEqual(tokenizer.decode(ids).encode().hex(), case["hex"])

    def test_desktop_prompts(self):
        """Exercise the 4K desktop path in CI with a deterministic one-layer file."""
        with tempfile.TemporaryDirectory() as folder:
            app = build_runner(folder, "apps/manti-desktop/main.c", ["-O2"])
            model = Path(folder) / "test.manti"
            table = Path(folder) / "test.pieces"
            table.write_bytes(self.table)
            # Identity residuals and a common nonzero embedding make ID 2
            # the lowest winning token. An all-zero tie would select BOS.
            weights = [0.0] * (4096 * 2 + 7 * 4 + 6)
            weights[4] = 2.0
            for i in range(3, 4096):
                weights[2 * i] = 1.0
            weights[-2:] = [1.0, 1.0]
            model.write_bytes(export.pack(struct.pack(f"<{len(weights)}f", *weights),
                                          shape=(2, 2, 1, 1, 1, 4096, 16)))
            output = json.loads(subprocess.check_output([app, "--json", model, table]))
            examples = json.loads(export.RECORD.read_text())["evaluation"]["examples"]
            self.assertEqual(output["eos"], 1)
            for run, example in zip(output["runs"], examples, strict=True):
                ids = example["prompt_ids"] + [2] * 4
                self.assertEqual(run["ids"], ids)
                self.assertEqual(run["text_hex"], self.tokenizer.decode(ids).hex())

    def test_vocabulary(self):
        """Check each length and byte span independently of concatenation."""
        self.assertEqual(self.decode(["--all"]), self.table[4:])
        self.assertEqual(self.decode([]), b"")
        self.assertEqual(self.decode([0, 222, 1, 4096]), b" ")
        self.assertEqual(self.decode([222, 0], 3), b"")
        self.assertEqual(self.decode([4096], 3), b"")

    def test_corruption(self):
        """Reject malformed pieces, stale checksums and mismatched dimensions."""
        for pos, value in [(0, 0), (4, 0), (4, 16), (-1, self.table[-1] ^ 1)]:
            data = bytearray(self.table)
            data[pos] = value
            self.decode([], 2, data)
        self.decode([], 2, count=512)
        self.decode([], 2, self.table[:-1])
        self.decode([], 2, self.table[:-1], size=len(self.table))
        self.decode([], 2, self.table + b"x")

    def test_special_names(self):
        """Ensure package metadata names the two frozen special tokens."""
        cfg = json.loads(export.FROZEN.with_name("tokenizer_config.json").read_text())
        for name, expected in (("bos_token", 0), ("eos_token", 1)):
            self.assertEqual(self.tokenizer.vocab[cfg[name]], expected)


@unittest.skipUnless(HAS_TORCH, "install training/requirements-model.txt")
class ExportTests(unittest.TestCase):
    def test_wire_profiles(self):
        """Exercise layer grouping, tied table and both scale layouts on a tiny model."""
        from dataclasses import replace
        from training.model.config import prototype

        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(35)
        cfg = replace(prototype(), hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      vocab_size=16)
        model = Decoder(cfg)
        payload = export.serialize(model)
        self.assertEqual(len(payload), 4 * cfg.parameter_count())
        for profile, version in export.PROFILES.items():
            data = export.artifact(payload, cfg, profile)
            self.assertEqual(struct.unpack_from("<4sI", data), (b"MNTI", version))
            self.assertEqual(struct.unpack_from("<I", data, 48)[0], len(data) - 64)
            # Independently expand the first embedding row from actual wire bytes.
            if version == 1:
                row = torch.tensor(struct.unpack_from("<32f", data, 64))
            else:
                scale, = struct.unpack_from("<f", data, 64)
                if version == 2:
                    codes = struct.unpack_from("<32b", data, 128)
                else:
                    codes = [((b >> shift & 15) ^ 8) - 8
                             for b in data[128:144] for shift in (0, 4)]
                row = torch.tensor(codes) * scale
            reconstructed = reference(model, profile)
            self.assertEqual(verify_weights(reconstructed, profile, bytearray(data)), 20)
            changed = bytearray(data)
            changed[-1] ^= 1
            with self.assertRaises(ValueError):
                verify_weights(reconstructed, profile, changed)
            expected = reconstructed.embedding.weight[0]
            torch.testing.assert_close(row, expected, atol=0, rtol=0)
