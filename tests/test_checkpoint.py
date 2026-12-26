"""Check the Step 34 recipe, compact batches and evaluation boundary offline."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.model.config import prototype
from training.scripts import batches

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from training.scripts import evaluate, train


class RecipeTests(unittest.TestCase):
    def test_budget_and_plan(self):
        """Lock the full architecture, fresh seed, update count and held-out sample."""
        config = batches.DEFAULT.with_name("step34.json")
        cfg, model, steps = batches.settings(config)
        self.assertEqual((model, cfg["seed"], steps), (prototype(), 34, 2048))
        self.assertEqual(cfg["token_budget"], 1048576)
        self.assertEqual(cfg["train_probe_windows"], 16)
        plan = json.loads(config.with_name("step34-evaluation.json").read_text())
        self.assertEqual(plan["evaluation_stories"], 256)
        self.assertEqual(len(set(plan["prompts"])), 3)

    def test_compact_windows(self):
        """Compare ordinary and compact streams through several shuffles."""
        tokenizer = batches.Tokenizer.from_file(batches.FROZEN)
        rows = [json.dumps({"text": text}) for text in ("Hello", "A little bird", "İzmir")]
        plain = batches.packed(iter(rows), tokenizer, 3)
        compact = batches.packed(iter(rows), tokenizer, 3, compact=True)
        self.assertEqual(compact.itemsize, 2)
        self.assertEqual(list(compact), plain)
        expected = batches.Windows(plain, 3, 34).take(12)
        actual = batches.Windows(compact, 3, 34).take(12)
        self.assertEqual([list(row) for row in actual], expected)

    def test_invalid_probe(self):
        """Reject settings that could silently disable the training probe."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recipe.json"
            cfg, _, _ = batches.settings()
            for size in (0, -1, True, 2.5):
                path.write_text(json.dumps(cfg | {"train_probe_windows": size}))
                with self.assertRaises(ValueError):
                    batches.settings(path)


@unittest.skipUnless(HAS_TORCH, "install training/requirements-model.txt")
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        """Use a tiny synthetic recipe, never the actual held-out stories."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"
        cfg, model, _ = batches.settings()
        cfg.update(train_probe_windows=1, token_budget=128, validation_interval=1)
        self.recipe = cfg, replace(model, vocab_size=16), 2
        self.data = dict(train=list(range(16)) * 6, validation=[0, 3, 1])

    def test_probe_and_reload(self):
        """Probe only one window while training still consumes the full stream."""
        with patch.object(train.sys, "stderr"), patch.object(
                train, "evaluate", wraps=train.evaluate) as measure:
            result = train.run(self.recipe, self.data, {}, self.out)
        self.assertEqual([len(c.args[1]) for c in measure.call_args_list], [17, 3] * 3)
        self.assertEqual(result["train_targets"], 80)
        state = torch.load(self.out / "latest.pt", weights_only=True)
        model = evaluate.verified_model(state, self.recipe, {}, self.data["validation"])
        self.assertFalse(model.training)
        state["history"][-1]["validation_loss"] += 1
        with self.assertRaisesRegex(ValueError, "validation loss"):
            evaluate.verified_model(state, self.recipe, {}, self.data["validation"])

    def test_incomplete_run_keeps_evaluation_closed(self):
        """An intermediate update must fail before opening the evaluation split."""
        with patch.object(train.sys, "stderr"):
            train.run(self.recipe, self.data, {}, self.out, stop_after=1)
        with patch.object(evaluate, "settings", return_value=self.recipe), \
                patch.object(evaluate, "streams", return_value=(self.data, {})), \
                patch.object(evaluate, "verify_split") as read:
            with self.assertRaisesRegex(ValueError, "completed run"):
                evaluate.report(self.out / "latest.pt")
            read.assert_not_called()

    def test_greedy_limits(self):
        """Force a repeating token and EOS in a controlled score table."""
        tokenizer = batches.Tokenizer.from_file(batches.FROZEN)
        model = torch.nn.Embedding(16, 16)
        model.config = self.recipe[1]
        with torch.no_grad():
            model.weight.zero_()
            model.weight[:, 3] = 1
            self.assertEqual(evaluate.greedy(model, tokenizer, "", 2)["generated_ids"], [3, 3])
            model.weight[:, 1] = 2
            result = evaluate.greedy(model, tokenizer, "", 2)
            self.assertEqual((result["generated_ids"], result["stop"]), ([1], "eos"))
            with self.assertRaises(ValueError):
                evaluate.greedy(model, tokenizer, "", 16)

    def test_weight_hash(self):
        """Equal parameter values match across copies. One change breaks equality."""
        model = torch.nn.Linear(3, 2)
        other = torch.nn.Linear(3, 2)
        other.load_state_dict(model.state_dict())
        digest = evaluate.weight_digest(model)
        self.assertEqual(digest, evaluate.weight_digest(other))
        with torch.no_grad():
            other.weight[0, 0] += 1
        self.assertNotEqual(digest, evaluate.weight_digest(other))
