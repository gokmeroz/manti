"""Exercise MB01 loading and native byte-to-ID parity without training dependencies."""

import json
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

from check_encoder import ROOT, build_runner, run
from tools.export_manti import FROZEN, RECORD
from tools.export_merges import merges
from training.tokenizer.bpe import Tokenizer


class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Generate a disposable table and standalone sanitizer-capable probe."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.runner = build_runner(folder.name, "tests/encoder_runner.c")
        cls.table = Path(folder.name) / "manti.merges"
        cls.table.write_bytes(merges())
        cls.reference = Tokenizer.from_file(FROZEN)

    def encode(self, inputs):
        """Return complete sequences and require equality with independent Python BPE."""
        actual = [list(map(int, line.split())) for line in run(self.runner, self.table, inputs)]
        for raw, ids in zip(inputs, actual, strict=True):
            self.assertEqual(ids, self.reference.encode(raw))
        return actual

    def test_fixtures(self):
        """Check historical IDs too, including literal specials and invalid UTF-8."""
        cases = json.loads((ROOT / "tests/fixtures/tokenizer_parity.json").read_text())["cases"]
        self.assertEqual(len(cases), 33)
        actual = self.encode([bytes.fromhex(case["hex"]) for case in cases])
        self.assertEqual(actual, [case["ids"] for case in cases])

    def test_prompts(self):
        """Only generation prepends BOS. Match all three Step 35 profiles."""
        prompts = json.loads(RECORD.read_text())["evaluation"]["examples"]
        ids = self.encode([item["prompt"].encode() for item in prompts])
        self.assertEqual(len(ids), 3)
        desktop = ROOT / "benchmarks/results/2026-12-26_step35_desktop.json"
        for profile in json.loads(desktop.read_text())["profiles"].values():
            self.assertEqual([[0, *seq] for seq in ids], [r["prompt"] for r in profile["runs"]])

    def test_boundaries(self):
        """Exercise all single bytes, contraction precedence and overlapping merges."""
        rng = random.Random(37)
        cases = [bytes([b]) for b in range(256)]
        cases += [b"'s't'd'm'll've're 's 'LL", b"\r\n  a\t \vb  11...\xff", b"a" * 1025]
        cases += [rng.randbytes(n) for n in range(512)]
        self.encode(cases)

    def test_context(self):
        """The runner also checks that a 256-slot destination rejects excess IDs."""
        self.assertEqual([len(seq) for seq in self.encode([b"\0" * n for n in (256, 257)])],
                         [256, 257])

    def test_rejection(self):
        """Require clean failure for bad sizes, short reads, invalid IDs and stale CRC."""
        data = self.table.read_bytes()
        bad = self.table.with_suffix(".bad")

        def reject(blob, size=len(data), vocab=4096):
            """Distinguish a parser rejection from a crash or sanitizer report."""
            bad.write_bytes(blob)
            result = subprocess.run([self.runner, bad, str(size), str(vocab)],
                                    input=b"", capture_output=True)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (2, b"", b""))

        reject(data, vocab=512)
        reject(data[:-1])
        reject(data, len(data) - 1)
        reject(data + b"x", len(data) + 1)
        # Magic, duplicate byte, special operand, forward reference, duplicate
        # result, duplicate pair, and a valid alphabet permutation with wrong CRC.
        for offset, replacement in [(0, b"MP01"), (4, data[6:8]), (516, b"\1\0"),
                                    (518, b"\xff\xff"), (520, data[526:528]),
                                    (522, data[516:520]), (4, data[6:8] + data[4:6])]:
            reject(data[:offset] + replacement + data[offset + len(replacement):])
