"""Check the photographed results against the public desktop and transfer records."""

import json
from pathlib import Path
import unittest

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks/results"


class PhysicalParityTests(unittest.TestCase):
    def test_step36(self):
        """Each precision has its own expected tokens, even for identical input."""
        record = json.loads((RESULTS / "2026-12-26_psp3006_step36.json").read_text())
        desktop = json.loads((RESULTS / record["desktop"]).read_text())
        build = json.loads((RESULTS / record["build"]).read_text())
        files = build["deployment"]["verified_files"]
        trials = record["trials"]
        self.assertEqual([(t["trial"], t["profile"]) for t in trials],
                         [(i, p) for i in range(1, 4) for p in ("int8", "int4")])
        self.assertEqual(len({t["sha256"] for t in trials}), 6)
        for profile in ("int8", "int4"):
            reference = desktop["profiles"][profile]
            model = reference["manifest"]
            for artifact in (model, model["pieces"]):
                self.assertEqual(files[artifact["file"]],
                                 {key: artifact[key] for key in ("bytes", "sha256")})
            observations = record["observations"][profile]
            self.assertEqual(len(observations), len(reference["runs"]))
            for seen, expected in zip(observations, reference["runs"]):
                self.assertEqual(seen["passed_logits"], expected["logits"])
                self.assertEqual(seen["total_logits"], expected["logits"])
                self.assertTrue(seen["ids_ok"] and seen["text_ok"])
                self.assertEqual(seen["generated"], expected["generated"])
                self.assertEqual(seen["text"].encode().hex(), expected["text_hex"])

        # Follow the same process across alternating loads and cleanups.
        previous = 552
        for trial in trials:
            self.assertEqual(trial["status"], "PASS")
            self.assertEqual(trial["heap_start_bytes"], previous)
            previous = trial["heap_end_bytes"]
            self.assertEqual(previous, 760)
            self.assertEqual(len(trial["prompts"]), 3)
            for timing in trial["prompts"]:
                self.assertGreater(timing["first_us"], timing["prefill_us"])
                self.assertGreater(timing["decode_us"], 0)
