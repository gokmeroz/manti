"""Check the Step 46 tokenizer comparison rules and record.

tools/step46_tokenizers.py builds a 1 GB corpus and trains tokenizers,
which CI cannot repeat. These tests check offline that:

* held-out selection depends only on a document's normalized words and
  picks close to the documented share;
* parameter counts follow ADR 0006 at both vocabulary sizes;
* every derived figure in benchmarks/results/2027-01-01_step46_tokenizers.json
  follows from the counts beside it, the candidates trained repeatably and
  agree with the standard-library reference, and the baseline is the
  frozen v0.1 file.

Standard library only; the tool's heavy imports happen inside its commands.
"""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import step46_tokenizers as s46

RECORD = ROOT / "benchmarks/results/2027-01-01_step46_tokenizers.json"


class SelectionTest(unittest.TestCase):
    def test_bucket_ignores_case_and_punctuation(self):
        """Equal words give equal buckets, in [0, 1000)."""
        a = s46.bucket("Ankara is the capital of Türkiye.")
        self.assertEqual(a, s46.bucket("ANKARA  is the capital, of TÜRKİYE!"))
        self.assertTrue(0 <= a < 1000)
        self.assertNotEqual(s46.bucket("one"), s46.bucket("one", salt=b"other"))

    def test_holdout_shares(self):
        """About 1% and 2% of distinct documents are held out."""
        docs = [f"document number {i} about topic {i * 7}" for i in range(40000)]
        for source, per_mille in s46.HOLDOUT_PER_MILLE.items():
            share = sum(s46.held_out(source, d) for d in docs) / len(docs)
            self.assertAlmostEqual(share, per_mille / 1000, delta=0.003, msg=source)

    def test_disjoint_holdout(self):
        """Reject full matches across sources and both corpora, including normalized copies."""
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / name for name in ("baseline", "mix")]
            for path, text in zip(files, ("A red pen", "A BLUE kite!")):
                path.write_text(json.dumps({"source": "other", "text": text}) + "\n")
            kept, audit = s46.disjoint_holdout(
                {"test": ["A red pen", "a blue kite", "A blue kite flies."]}, files)
            self.assertEqual(kept, {"test": ["A blue kite flies."]})
            self.assertEqual(audit, {"test": {"excluded": 2, "exact": 1}})
            with self.assertRaises(ValueError):
                s46.disjoint_holdout({"empty": ["A red pen"]}, files)

    def test_parameters(self):
        """Tied-embedding parameter counts from ADR 0006."""
        self.assertEqual(s46.parameters(4096), 16521600)
        self.assertEqual(s46.parameters(8192), 18094464)

    def test_plan_shares(self):
        """The chosen plan's shares cover every planned source and sum to one."""
        shares = s46.plan_shares()
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=12)
        self.assertEqual(set(shares), set(s46.PAIR_SOURCES) | set(s46.DOCUMENT_SOURCES))


class RecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(RECORD.read_text(encoding="utf-8"))

    def test_inputs_and_holdout(self):
        """Check hashes, source coverage and the holdout denominator for all three runs."""
        meta = self.record["corpus"]
        step30 = json.loads((ROOT / "benchmarks/results/2026-12-25_step30_tokenizer.json").read_text())
        self.assertEqual(self.record["baseline_train_sha256"], step30["splits"]["train"]["sha256"])
        self.assertEqual(meta["protected_prompts_sha256"],
                         s46.sha256_file(ROOT / "benchmarks/configs/step44.json"))
        self.assertEqual(self.record["mix_sha256"], s46.sha256_file(s46.MIX))
        self.assertEqual(self.record["plan_shares"], {s: round(w, 6) for s, w in s46.plan_shares().items()})
        self.assertEqual(meta["holdout_per_mille"], s46.HOLDOUT_PER_MILLE)
        self.assertEqual(meta["salt"], s46.SALT.decode())
        sources = meta["holdout"]["sources"]
        audit = self.record["holdout_overlap"]
        self.assertEqual(set(sources), set(s46.plan_shares()))
        self.assertEqual(set(audit), set(sources))
        self.assertEqual(sum(row["exact"] for row in audit.values()), 4)
        self.assertEqual(sum(row["excluded"] for row in audit.values()), 6)
        self.assertEqual(audit["arc"]["exact"], 2)
        for entry in self.record["tokenizers"]:
            self.assertEqual(set(entry["holdout"]), set(sources))
            self.assertEqual(set(entry["pairs_train"]), set(s46.PAIR_SOURCES))
            for key, counts in sources.items():
                self.assertLessEqual(audit[key]["exact"], audit[key]["excluded"])
                self.assertEqual(entry["holdout"][key]["examples"],
                                 counts["documents"] - audit[key]["excluded"])
            self.assertEqual(entry["reference_checked"], sum(
                min(s46.PARITY_SAMPLE, h["examples"]) for h in entry["holdout"].values()))

    def test_baseline_is_frozen_v01(self):
        """The first entry is the frozen Step 30 tokenizer."""
        base = self.record["tokenizers"][0]
        self.assertEqual(base["sha256"], hashlib.sha256(s46.FROZEN.read_bytes()).hexdigest())
        self.assertEqual(base["vocab_size"], 4096)

    def test_candidates_repeat_and_match_reference(self):
        """Each candidate retrained identically and matches bpe.py on the checked sample."""
        for entry in self.record["tokenizers"]:
            self.assertEqual(entry["reference_mismatches"], 0, entry["path"])
            self.assertGreater(entry["reference_checked"], 0)
        self.assertEqual([t["vocab_size"] for t in self.record["tokenizers"]], [4096, 4096, 8192])
        for entry in self.record["tokenizers"][1:]:
            self.assertTrue(entry["repeat_identical"], entry["path"])
            self.assertEqual(entry["repeat_sha256"], entry["sha256"])

    def test_derived_figures(self):
        """Ratios, mix figures and parameter counts follow from the raw counts."""
        shares = self.record["plan_shares"]
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=5)
        exact = s46.plan_shares()
        for entry in self.record["tokenizers"]:
            for source, h in entry["holdout"].items():
                self.assertEqual(h["tokens_per_byte"], round(h["tokens"] / h["text_bytes"], 5))
                if "fit_context" in h:
                    self.assertLessEqual(h["fit_context"], h["examples"])
                    self.assertLessEqual(h["fit_framed_tokens"], 256 * h["fit_context"])
            for source, p in entry["pairs_train"].items():
                self.assertLessEqual(p["fit_context"], p["examples"])
                self.assertGreaterEqual(p["fit_framed_tokens"], 2 * p["fit_context"])
            tpb = {s: entry["holdout"][s]["tokens_per_byte"] for s in shares}
            # Recompute with unrounded shares from the selected plan.
            mix = sum(exact[s] * tpb[s] for s in exact)
            self.assertEqual(entry["mix_tokens_per_byte"], round(mix, 5))
            covered = sum(exact[s] * 330432000 / tpb[s] for s in exact)
            self.assertEqual(entry["mix_text_bytes_per_budget"], round(covered))
            self.assertEqual(entry["parameters_per_text_byte"], round(mix * entry["parameters"]))
            self.assertEqual(entry["parameters"], s46.parameters(entry["vocab_size"]))

    def test_table_sizes(self):
        """Match the v0.1 layout and pin candidate estimates without exporting assets."""
        entries = self.record["tokenizers"]
        self.assertEqual([e["mp01_bytes"] for e in entries], [25408, 23344, 52429])
        self.assertEqual([e["longest_token_bytes"] for e in entries], [15, 16, 32])
        for entry in entries:
            self.assertEqual(entry["mb01_bytes"], 516 + 6 * (entry["vocab_size"] - 258))
            self.assertEqual(entry["embedding_share"],
                             round(384 * entry["vocab_size"] / entry["parameters"], 4))

    def test_corpus_drops_known_prompt_copies(self):
        """The corpus dropped the three Step 44 copies found in Step 45, and no others."""
        for part in ("train", "holdout", "pairs_train"):
            drops = {s: c["dropped_prompt_matches"]
                     for s, c in self.record["corpus"][part]["sources"].items()
                     if c["dropped_prompt_matches"]}
            self.assertEqual(drops, {} if part == "holdout" else {"squad": 1, "oasst2": 2})

    def test_v01_pair_fits_match_step45(self):
        """Reconcile fitting pairs with the Step 45 audit and the separate Dolly holdout."""
        results = ROOT / "benchmarks/results"
        survey = json.loads((results / "2026-12-30_step45_sources.json").read_text())
        audit = json.loads((results / "2027-01-01_step45_overlap.json").read_text())
        base = self.record["tokenizers"][0]["pairs_train"]
        for source, counts in base.items():
            original = survey["sources"][source]["splits"]["train"]
            before = audit["pairs"][source]
            held = 320 if source == "dolly" else 0
            if held:
                dolly = self.record["tokenizers"][0]["holdout"]["dolly"]
                self.assertEqual((dolly["examples"], dolly["fit_context"], dolly["fit_framed_tokens"]),
                                 (320, 214, 24692))
            self.assertEqual(counts["examples"] + held + len(before["matches"]), original["examples"])
            # Only 214 of the 320 Dolly holdouts fit under the frozen tokenizer.
            self.assertEqual(counts["fit_context"] + (214 if held else len(before["matches"])),
                             original["fit_context"], source)
            self.assertEqual(counts["fit_framed_tokens"] + (24692 if held else 0),
                             before["remaining_framed_tokens"], source)
            self.assertEqual(counts["fit_context"],
                             self.record["corpus"]["train"]["sources"][source]["documents"])
        self.assertEqual(sum(c["fit_framed_tokens"] for c in base.values()), 11_029_611)


if __name__ == "__main__":
    unittest.main()
