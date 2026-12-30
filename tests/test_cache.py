"""Compare every incremental position with independent Python and full native logits."""

import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import test_decoder as decoder
from test_model import build_runner, serialize, stories260k


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Compile a standalone runner so ASan and UBSan cover the cache lifecycle."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name) / "cache.manti"
        cls.runner = build_runner(folder.name, "tests/cache_runner.c")

    def compare(self, profile, ids, depth=2):
        """Fill to the exact context limit. The runner checks overflow and reset."""
        model, _ = decoder.fixture(depth)
        model.context_limit = len(ids)
        data = serialize(model)
        if profile != "fp32":
            shape = (8, 16, depth, 2, 1, 16, len(ids))
            int4 = profile == "int4"
            payload = stories260k.quantize(data[64:], shape, int4=int4)
            data = stories260k.pack(payload, int8=not int4, shape=shape, int4=int4)
            decoder.quantized_reference(model, int4=int4)
        self.path.write_bytes(data)
        result = subprocess.run([self.runner, self.path, "--fixture", *map(str, ids)],
                                capture_output=True, check=True)
        self.assertEqual(result.stderr, b"")
        actual = json.loads(result.stdout)
        self.assertEqual(actual["kv_bytes"], 2 * depth * len(ids) * 4 * 4)
        expected = decoder.reference(model, ids)
        for score, ref in zip(actual["scores"], expected, strict=True):
            self.assertAlmostEqual(score, ref, delta=1e-5 * (1 + abs(ref)))

    def test_teacher_forcing(self):
        """Check both NLL sums against Python, including the last shifted target."""
        model, _ = decoder.fixture(2)
        model.context_limit = 4
        self.path.write_bytes(serialize(model))
        ids = [1, 4, 7, 2, 15]
        result = json.loads(subprocess.check_output(
            [self.runner, self.path, '--quality', *map(str, ids)]))
        scores = decoder.reference(model, ids[:-1])
        expected = 0.
        for i, target in enumerate(ids[1:]):
            row = scores[i * 16:(i + 1) * 16]
            expected += math.log(math.fsum(math.exp(x) for x in row)) - row[target]
        self.assertEqual(result['logits'], 64)
        for key in ('full_nll', 'cached_nll'):
            self.assertAlmostEqual(result[key], expected, delta=1e-5)

    def test_single_position(self):
        """Reset a one-slot cache and reject the next token without eviction."""
        self.compare("fp32", [7], depth=1)

    def test_profiles(self):
        """Repeated IDs at different absolute positions exercise RoPE and GQA."""
        for profile in ("fp32", "int8", "int4"):
            with self.subTest(profile=profile):
                self.compare(profile, [1, 4, 7, 1, 4, 7, 0, 15])

    def test_score_workspace(self):
        """At 33 positions the score vector outgrows the fixture FFN workspace."""
        self.compare("fp32", [i % 16 for i in range(33)], depth=3)
