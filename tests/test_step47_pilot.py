"""Check Step 47 packing, budget and recorded rates without private data or PyTorch."""

import json
from pathlib import Path
from statistics import median
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import step47_pilot as pilot

RECORD = ROOT / "benchmarks/results/2027-01-02_step47_pilot.json"


class PilotTest(unittest.TestCase):
    def test_byte_budget(self):
        """Trim only the last row per source, including a split UTF-8 sequence."""
        rows = [json.dumps(dict(source=k, text=v)) for k, v in
                [("a", "ab"), ("a", "cğ"), ("a", "skip"), ("b", "12345")]]
        self.assertEqual(pilot.sample(rows, ["a", "b"], 4), ["ab", "c", "1234"])
        with self.assertRaises(ValueError):
            pilot.sample(rows, ["a", "b"], 6)

    def test_packed_targets(self):
        """Every next ID appears once, even across window and update boundaries."""
        for n in (511, 512, 513, 1025):
            ids = list(range(n + 1))
            pairs = list(pilot.batches(ids))
            self.assertEqual(len(pairs), (n + 511) // 512)
            for x, y in pairs:
                self.assertEqual((len(x), len(y)), (512, 512))
            real = [(a, b) for x, y in pairs for a, b in zip(x, y) if b != -100]
            self.assertEqual(real, list(zip(ids, ids[1:])))

    def test_hash_mismatch(self):
        """A changed pin stops preparation before any model is initialized."""
        with self.assertRaises(ValueError):
            pilot.verify(pilot.REFERENCE, "0" * 64)

    def test_rates(self):
        """Timing includes the final partial batch, padding contributes no work units."""
        self.assertEqual(pilot.rates([500_000_000, 1_500_000_000], 600, 2100),
                         dict(seconds=2, targets_s=300, source_bytes_s=1050))

    def test_evidence(self):
        """Recompute each rate and median from raw measured updates only."""
        record = json.loads(RECORD.read_text())
        previous = json.loads(pilot.REFERENCE.read_text())
        source = record["source"]
        self.assertEqual(source["train_sha256"], previous["corpus"]["train"]["sha256"])
        self.assertEqual(source["source_bytes"], 10 * pilot.BYTES_PER_SOURCE)
        self.assertEqual([t["vocab"] for t in record["trials"]],
                         [4096, 8192, 8192, 4096, 4096, 8192])
        for old in previous["tokenizers"][1:]:
            vocab = old["vocab_size"]
            info = record["candidates"][str(vocab)]
            self.assertEqual(info["sha256"], old["sha256"])
            self.assertEqual(info["parameters"], 14948736 + 384 * vocab)
            self.assertEqual(info["targets"] + info["padding"], info["updates"] * 512)
            self.assertTrue(0 <= info["padding"] < 512)
            group = [t for t in record["trials"] if t["vocab"] == vocab]
            for t in group:
                self.assertEqual(len(t["warmup_ns"]), 2)
                self.assertEqual(len(t["update_ns"]), info["updates"])
                self.assertLessEqual(info["updates"], 16)
                self.assertGreater(min(t["warmup_ns"] + t["update_ns"]), 0)
                self.assertGreater(t["peak_rss_bytes"], info["parameters"] * 4)
                elapsed = sum(t["update_ns"]) / 1_000_000_000
                self.assertEqual(t["seconds"], elapsed)
                self.assertAlmostEqual(t["targets_s"], info["targets"] / elapsed)
                self.assertAlmostEqual(t["source_bytes_s"], source["source_bytes"] / elapsed)
            for key in ("seconds", "targets_s", "source_bytes_s", "peak_rss_bytes"):
                self.assertEqual(info["median"][key], median(t[key] for t in group))
