"""Check Step 33 measurement arithmetic and the effect of profiling on training."""

from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.model.config import prototype
from training.scripts import pilot

# The recipe and metric calculations remain testable on the standard CI host.
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from training.scripts import check_resume, train


class MetricTests(unittest.TestCase):
    def test_recipe(self):
        """Keep the full prototype and account for every next-token target."""
        cfg, model, steps = pilot.settings(pilot.CONFIG)
        self.assertEqual(model, prototype())
        self.assertEqual((steps, cfg["token_budget"]), (32, 16384))
        self.assertEqual((cfg["train_stories"], cfg["validation_stories"]), (40, 8))

    def test_rate(self):
        """Aggregate elapsed seconds before dividing, including the slower update."""
        rows = [dict(seconds=1, gradient_l2=5), dict(seconds=3, gradient_l2=1)]
        summary = pilot.summarize(rows, 500)
        self.assertEqual(summary["targets_per_second"], 250)
        self.assertEqual(summary["median_gradient_l2"], 3)
        self.assertAlmostEqual(summary["hours_per_million_targets"], 4000 / 3600)
        with self.assertRaises(ValueError):
            pilot.summarize([dict(seconds=0)], 500)
        with self.assertRaises(ValueError):
            pilot.summarize([], 500)

    def test_memory_units(self):
        """Darwin reports bytes and Linux reports KiB for ru_maxrss."""
        self.assertEqual(pilot.peak_bytes(12, "darwin"), 12)
        self.assertEqual(pilot.peak_bytes(12, "linux"), 12288)
        with self.assertRaises(ValueError):
            pilot.peak_bytes(12, "other")


@unittest.skipUnless(HAS_TORCH, "install training/requirements-model.txt")
class ObservationTests(unittest.TestCase):
    def setUp(self):
        """Use two accumulated microbatches and a tiny synthetic stream."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        cfg, model, _ = pilot.settings()
        cfg.update(token_budget=128, checkpoint_interval=1)
        self.recipe = cfg, replace(model, vocab_size=16), 2
        self.data = {"train": list(range(16)) * 6, "validation": [0, 2, 1]}

    def test_observations_and_resume(self):
        """Timing must exclude evaluation and never enter the saved state."""
        full, split = self.root / "full", self.root / "split"
        train.run(self.recipe, self.data, {}, full)
        train.run(self.recipe, self.data, {}, split, stop_after=1)
        rows = []
        with patch.object(train, "perf_counter", side_effect=[10.0, 12.0]):
            train.run(self.recipe, self.data, {}, split, resume=True, observations=rows)
        check_resume.compare(full / "latest.pt", split / "latest.pt")
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["step"], rows[0]["seconds"]), (2, 2.0))
        self.assertGreater(rows[0]["gradient_l2"], 0)
        self.assertTrue(math.isfinite(rows[0]["loss"]))

    def test_nonfinite_norm(self):
        """A failed diagnostic must stop before an optimizer update or save."""
        out = self.root / "failed"
        with patch.object(torch.linalg, "vector_norm", return_value=torch.tensor(math.inf)):
            with self.assertRaisesRegex(FloatingPointError, "gradient norm"):
                train.run(self.recipe, self.data, {}, out, observations=[])
        self.assertFalse((out / "latest.pt").exists())
