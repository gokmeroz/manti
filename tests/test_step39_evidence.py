"""Cross-check the six physical KV cache screens against deployment and desktop data."""

import json
import unittest

from tools.step39_report import RECORD, RESULTS, tables


class CacheEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Use committed evidence only. CI needs neither private weights nor photos."""
        cls.record = json.loads(RECORD.read_text())
        cls.build = json.loads((RESULTS / cls.record["build"]).read_text())
        cls.baseline = json.loads((RESULTS / cls.record["baseline"]).read_text())

    def test_reference(self):
        """Match each precision to its own prompt IDs, outputs and deployed bytes."""
        desktop = json.loads((RESULTS / self.record["desktop"]).read_text())
        files = self.build["deployment"]["verified_files"]
        self.assertEqual(self.build["physical_results"], RECORD.name)
        self.assertEqual(self.record["all_trials"]["kv_bytes"], self.build["host"]["kv_bytes"])
        for profile in ("int8", "int4"):
            ref = desktop["profiles"][profile]
            model = ref["manifest"]
            for asset in (model, model["pieces"]):
                self.assertEqual(files[asset["file"]],
                                 {key: asset[key] for key in ("bytes", "sha256")})
            observed = self.record["observations"][profile]
            self.assertEqual(len(observed), 3)
            for prompt, row, expected in zip(self.record["prompts"], observed, ref["runs"],
                                             strict=True):
                self.assertEqual(prompt, expected["prompt"])
                self.assertEqual(row["passed_logits"], expected["logits"])
                self.assertEqual(row["total_logits"], len(prompt) * 4096)
                self.assertTrue(row["ids_ok"] and row["text_ok"])
                self.assertEqual(row["generated"], expected["generated"])
                self.assertEqual(row["text"].encode().hex(), expected["text_hex"])

    def test_trials(self):
        """Follow heap cleanup in order and verify every long-run fingerprint."""
        trials = self.record["trials"]
        self.assertEqual([(t["trial"], t["profile"]) for t in trials],
                         [(i, p) for i in range(1, 4) for p in ("int8", "int4")])
        self.assertEqual(len({t["sha256"] for t in trials}), 6)
        previous = 552
        total = 0
        for t in trials:
            self.assertEqual(t["status"], "PASS")
            profile = t["profile"]
            self.assertEqual(t["id_fingerprint"], self.build["host"]["id_fingerprints"][profile])
            total += sum(r["passed_logits"] for r in self.record["observations"][profile])
            self.assertEqual(t["heap_start_bytes"], previous)
            previous = t["heap_end_bytes"]
            self.assertEqual(previous, 760)
            self.assertGreater(t["heap_peak_bytes"], previous)
            self.assertEqual(len(t["prompts"]), 3)
            for row in t["prompts"]:
                self.assertGreater(row["first_us"], row["prefill_us"])
                self.assertGreater(row["decode_us"], 0)
            self.assertEqual([s["positions"] for s in t["sweep"]], [32, 128, 256])
            elapsed = 0
            for s in t["sweep"]:
                self.assertGreater(s["forward_us"], elapsed)
                self.assertGreater(s["plus_final_pick_us"], s["forward_us"])
                self.assertGreater(s["last_three_us"], 0)
                elapsed = s["forward_us"]
        self.assertEqual(total, 491520)

    def test_report(self):
        """Ensure published rates and spreads still follow the raw microseconds."""
        self.assertEqual(self.record["desktop"], self.baseline["desktop"])
        for field in ("cpu_mhz_before_after", "bus_mhz_before_after"):
            self.assertEqual(self.record["all_trials"][field], self.baseline["all_trials"][field])
        report = (RESULTS.parents[1] / "docs/step39.md").read_text()
        self.assertIn(tables(self.record, self.baseline), report)
