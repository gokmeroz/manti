"""Exercise Step 32 packing, target accounting and CPU checkpoint recovery."""

from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.scripts import batches

# Leave the data tests active on hosts without the optional model dependencies.
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from training.scripts import train, check_resume


class PackingTests(unittest.TestCase):
    def test_recipe(self):
        """Verify the checked-in budget and reject a fractional final update."""
        cfg, model, steps = batches.settings()
        self.assertEqual((steps, model.parameter_count()), (100, 140384))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.json"
            for change in (dict(token_budget=6399), dict(sequence_length=32),
                           dict(accumulation=0), dict(precision="float16"),
                           dict(optimizer="SGD"), dict(schedule="unknown")):
                path.write_text(json.dumps(cfg | change))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    batches.settings(path)

    def test_split_isolation(self):
        """Use distinct fake split paths and the real frozen tokenizer."""
        cfg, model, _ = batches.settings()
        tokenizer = batches.Tokenizer.from_file(batches.FROZEN)
        with tempfile.TemporaryDirectory() as folder:
            def source(name):
                """Provide only the two allowed splits. An evaluation read fails."""
                path = Path(folder) / name
                text = {"train": "a", "validation": "b"}[name]
                path.write_text(json.dumps({"text": text}) + "\n")
                return {"path": path, "sha256": name}

            with patch.object(batches, "verify_split", side_effect=source):
                data, _ = batches.streams(cfg, model)
            self.assertEqual(data["train"], [0, *tokenizer.encode("a"), 1])
            self.assertEqual(data["validation"], [0, *tokenizer.encode("b"), 1])
        with self.assertRaises(ValueError):
            batches.packed(iter([]), tokenizer, 1)

    def test_window_boundaries(self):
        """Check packed EOS/BOS transitions and one-ID overlap between windows."""
        tokenizer = batches.Tokenizer.from_file(batches.FROZEN)
        rows = iter(['{"text":"a"}', '{"text":"b"}'])
        ids = batches.packed(rows, tokenizer, 2)
        self.assertEqual(ids[2:4], [1, 0])
        windows = batches.Windows(ids, 2, 3)
        self.assertCountEqual(windows.take(2), [ids[:3], ids[2:5]])
        with self.assertRaises(ValueError):
            batches.Windows(ids, len(ids), 3)

    def test_shuffle_resume(self):
        """Restore in mid-epoch and cross several future reshuffles."""
        windows = batches.Windows(list(range(15)), 2, 32)
        windows.take(4)
        restored = batches.Windows(list(range(15)), 2, 0)
        restored.restore(windows.state())
        self.assertEqual(restored.take(30), windows.take(30))
        with self.assertRaises(ValueError):
            restored.restore(windows.state() | {"cursor": 8})


@unittest.skipUnless(HAS_TORCH, "install training/requirements-model.txt")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        """Shrink the vocabulary for fast, entirely synthetic CPU tests."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        cfg, model, _ = batches.settings()
        cfg.update(sequence_length=4, checkpoint_interval=3, validation_interval=5,
                   token_budget=320)
        self.recipe = cfg, replace(model, vocab_size=16), 20
        self.data = {"train": [0, 2, 3, 4, 1] * 6, "validation": [0, 5, 6, 7, 8, 1]}

    def test_resume(self):
        """Compare every saved value and ensure this tiny batch can be learned."""
        full, paused = self.root / "full", self.root / "paused"
        direct = train.run(self.recipe, self.data, {}, full)
        train.run(self.recipe, self.data, {}, paused, stop_after=7)
        with self.assertRaises(AssertionError):
            check_resume.compare(full / "latest.pt", paused / "latest.pt")
        resumed = train.run(self.recipe, self.data, {}, paused, resume=True)
        self.assertEqual(direct, resumed)
        check_resume.compare(full / "latest.pt", paused / "latest.pt")
        history = direct["history"]
        self.assertEqual([r["tokens"] for r in history], [0, 80, 160, 240, 320])
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"] / 2)
        self.assertTrue(all(math.isfinite(r["validation_loss"]) for r in history))

    def test_resume_guards(self):
        """Reject accidental overwrite, input drift and a changed training recipe."""
        out = self.root / "run"
        train.run(self.recipe, self.data, {}, out, stop_after=2)
        with self.assertRaises(FileExistsError):
            train.run(self.recipe, self.data, {}, out)
        with self.assertRaises(ValueError):
            train.run(self.recipe, self.data, {"train": "changed"}, out, resume=True)
        cfg, model, steps = self.recipe
        with self.assertRaises(ValueError):
            train.run((cfg | {"seed": 99}, model, steps), self.data, {}, out, resume=True)

    def test_validation_tail(self):
        """Compare summed cross-entropy with a direct per-target calculation."""
        model = torch.nn.Embedding(3, 3)
        with torch.no_grad():
            model.weight.copy_(torch.eye(3))
        # Three matches and one mismatch. The last target occupies its own row.
        actual = train.evaluate(model, [0, 0, 0, 0, 1], 3)
        self.assertAlmostEqual(actual, math.log(math.e + 2) - 0.75, places=6)
        self.assertTrue(model.training)

    def test_update_intervals(self):
        """Observe scheduled writes and the final update even off cadence."""
        with patch.object(train, "save") as save:
            train.run(self.recipe, self.data, {}, self.root / "run", stop_after=7)
        self.assertEqual([call.args[1]["step"] for call in save.call_args_list], [3, 6, 7])
