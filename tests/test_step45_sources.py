"""Check the Step 45 source survey record and the proposed data mix.

The record benchmarks/results/2026-12-30_step45_sources.json comes from
tools/step45_survey.py with network access and about 315 MB of downloads.
CI cannot repeat that, so these tests check what can be checked offline:

* the record names exactly the pinned files and revisions in the tool;
* every derived number (framed tokens, ratios, estimates) follows from the
  counts beside it;
* the frozen tokenizer and the protected prompt file have the hashes the
  record claims;
* the proposed mix in benchmarks/configs/step45_mix.json uses only surveyed
  sources, respects its repetition limits and adds up to its budget.

Standard library only.
"""

import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import step45_survey as survey

RECORD = ROOT / "benchmarks/results/2026-12-30_step45_sources.json"
MIX = ROOT / "benchmarks/configs/step45_mix.json"
PROMPTS = ROOT / "benchmarks/configs/step44.json"


def sha256(path):
    """SHA-256 hex digest of a small repository file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


class RangeTest(unittest.TestCase):
    """Simulate remote shards without accessing the network."""

    @staticmethod
    def response(span, body):
        """Return a context manager with a controlled HTTP response."""
        reply = MagicMock(status=206, headers={"Content-Range": span})
        reply.__enter__.return_value = reply
        reply.read.return_value = body
        return reply

    @patch.object(survey.urllib.request, "urlopen")
    def test_partial_reads(self, opened):
        """A server returning a different offset or length must not advance the cursor."""
        wrong = self.response("bytes 0-1/5", b"ab")
        opened.side_effect = [self.response("bytes 0-0/5", b"a"), wrong,
                              self.response("bytes 3-4/5", b"d"),
                              self.response("bytes 3-4/5", b"de")]
        stream = survey.RangeFile("https://example.invalid/shard", 5)
        stream.seek(-2, 2)
        for _ in range(2):
            with self.assertRaises(OSError):
                stream.read(4)
            self.assertEqual(stream.tell(), 3)
        wrong.read.assert_not_called()
        self.assertEqual(stream.read(4), b"de")
        self.assertEqual(stream.read(1), b"")

    @patch.object(survey.urllib.request, "urlopen")
    def test_ignored_range(self, opened):
        """A full-shard response must be rejected before reading the body."""
        reply = self.response("bytes 0-0/5", b"abcde")
        reply.status = 200
        opened.return_value = reply
        with self.assertRaises(OSError):
            survey.RangeFile("https://example.invalid/shard", 5)
        reply.read.assert_not_called()


class RecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = load(RECORD)

    def test_pins_match_tool(self):
        """Each source lists the same repository, revision and files as the tool."""
        pinned = {s["key"]: s for s in survey.SOURCES}
        self.assertEqual(set(self.record["sources"]), set(pinned))
        for key, entry in self.record["sources"].items():
            source = pinned[key]
            self.assertEqual(entry["repo"], source["repo"], key)
            self.assertEqual(entry["revision"], source["revision"], key)
            self.assertRegex(entry["revision"], r"^[0-9a-f]{40}$")
            self.assertEqual([(f["path"], f["bytes"], f["sha256"]) for f in entry["files"]],
                             [tuple(f) for f in source["files"]], key)

    def test_tokenizer_hash(self):
        """The record measured with the frozen Step 30 tokenizer."""
        self.assertEqual(self.record["tokenizer"]["sha256"],
                         sha256(ROOT / self.record["tokenizer"]["path"]))
        self.assertEqual(self.record["tokenizer"]["sha256"], survey.TOKENIZER_SHA256)

    def test_protected_prompts_hash(self):
        """The overlap counts protect the current Step 44 prompt file."""
        protected = self.record["protected_prompts"]
        self.assertEqual(protected["sha256"], sha256(PROMPTS))
        self.assertEqual(protected["cases"], len(load(PROMPTS)["cases"]))

    def test_split_arithmetic(self):
        """Derived token figures follow from the raw counts."""
        for key, entry in self.record["sources"].items():
            for split, t in entry["splits"].items():
                where = f"{key}/{split}"
                self.assertGreater(t["examples"], 0, where)
                self.assertEqual(t["framed_tokens"], t["tokens"] + 2 * t["examples"], where)
                self.assertEqual(t["tokens_per_byte"], round(t["tokens"] / t["text_bytes"], 5), where)
                self.assertEqual(t["mean_framed_tokens"],
                                 round(t["framed_tokens"] / t["examples"], 2), where)
                self.assertLessEqual(t["fit_context"], t["examples"], where)
                self.assertEqual(t["fit_context_fraction"],
                                 round(t["fit_context"] / t["examples"], 4), where)
                self.assertLessEqual(t["non_ascii_examples"], t["examples"], where)
                # Fitting examples are at most CONTEXT long and at least BOS + EOS.
                self.assertLessEqual(t["fit_framed_tokens"], t["framed_tokens"], where)
                self.assertLessEqual(t["fit_framed_tokens"],
                                     t["fit_context"] * self.record["context_positions"], where)
                self.assertGreaterEqual(t["fit_framed_tokens"], 2 * t["fit_context"], where)
                self.check_overlap(t["prompt_overlap"], t["examples"], where)

    def check_overlap(self, overlap, documents, where):
        """Per-prompt counts are bounded by the matching documents and each other."""
        self.assertLessEqual(overlap["documents"], documents, where)
        for prompt_id, count in overlap["by_prompt"].items():
            self.assertLessEqual(count, overlap["documents"], where)
            self.assertLessEqual(overlap["contiguous_by_prompt"].get(prompt_id, 0), count, where)
        self.assertLessEqual(set(overlap["contiguous_by_prompt"]), set(overlap["by_prompt"]), where)
        if overlap["documents"]:
            self.assertGreaterEqual(sum(overlap["by_prompt"].values()), overlap["documents"], where)

    def test_sample_estimates(self):
        """Range-sampled sources estimate totals as shards x first shard x sampled mean."""
        for key, entry in self.record["sources"].items():
            if entry["mode"] != "sample":
                self.assertNotIn("sample", entry, key)
                continue
            sample, train = entry["sample"], entry["splits"]["train"]
            self.assertEqual(sample["rows"], train["examples"], key)
            self.assertEqual(sample["estimated_rows"], sample["first_file_rows"] * sample["shards"], key)
            self.assertEqual(sample["estimated_tokens"],
                             round(sample["estimated_rows"] * train["tokens"] / train["examples"]), key)

    def test_simplestories_scan(self):
        """The local SimpleStories scan matches the Step 29 split it names."""
        scan = self.record["simplestories_train"]
        step29 = load(ROOT / "benchmarks/results/2026-12-25_step29_simplestories.json")
        self.assertEqual(scan["stories"], 2094387)
        self.assertIn(scan["sha256"], json.dumps(step29) + json.dumps(
            load(ROOT / "benchmarks/results/2026-12-25_step30_tokenizer.json")))
        self.check_overlap(scan["prompt_overlap"], scan["stories"], "simplestories")


class MixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = load(RECORD)
        cls.mix = load(MIX)

    def available(self, key, kind):
        """Training tokens available for a mix entry.

        Documents are packed into 256-position windows, so all framed
        tokens count. Question-answer and instruction pairs are dropped
        rather than cut when too long, so only fitting examples count.
        Range-sampled sources use the record's estimate.
        """
        if kind not in ("document", "pair"):
            raise AssertionError(f"unknown kind {kind!r}")
        if key == "simplestories":
            self.assertEqual(kind, "document")
            return load(ROOT / "benchmarks/results/2026-12-25_step30_tokenizer.json")[
                "splits"]["train"]["framed_tokens"]
        entry = self.record["sources"][key]
        if kind == "pair":
            return entry["splits"]["train"]["fit_framed_tokens"]
        if entry["mode"] == "sample":
            train = entry["splits"]["train"]
            return round(entry["sample"]["estimated_tokens"]
                         * train["framed_tokens"] / train["tokens"])
        return entry["splits"]["train"]["framed_tokens"]

    def test_status_names_the_choice(self):
        """The mix is proposed, or accepted with the chosen plan named."""
        status = self.mix["status"]
        self.assertTrue(status.startswith(("proposed", "accepted")), status)
        if status.startswith("accepted"):
            self.assertIn(self.mix["chosen"], self.mix["plans"])
            self.assertIn("no training authorized", status)

    def test_plans_add_up(self):
        """Check the pre-exclusion allocation against the original survey."""
        for name, plan in self.mix["plans"].items():
            total = 0
            for item in plan["sources"]:
                key, targets = item["source"], item["targets"]
                self.assertTrue(key == "simplestories" or key in self.record["sources"], key)
                self.assertEqual(item["share"], round(targets / self.mix["budget_targets"], 4))
                epochs = targets / self.available(key, item["kind"])
                self.assertLessEqual(epochs, self.mix["max_epochs"] + 1e-9, f"{name}/{key}")
                self.assertEqual(item["epochs"], round(epochs, 3), f"{name}/{key}")
                total += targets
            self.assertEqual(total, self.mix["budget_targets"], name)

    def test_pair_capacity_after_exclusions(self):
        """Check that protected documents are subtracted once before the epoch cap."""
        audit = load(ROOT / "benchmarks/results/2027-01-01_step45_overlap.json")
        self.assertEqual(audit["survey_sha256"], sha256(RECORD))
        self.assertEqual(audit["mix_sha256"], sha256(MIX))
        self.assertEqual(audit["plan"], self.mix["chosen"])
        self.assertTrue(audit["before_dolly_holdout"])
        items = self.mix["plans"][audit["plan"]]["sources"]
        pairs = {i["source"]: i for i in items if i["kind"] == "pair"}
        self.assertEqual(set(audit["pairs"]), set(pairs))
        total = gap = 0
        for key, row in audit["pairs"].items():
            train = self.record["sources"][key]["splits"]["train"]
            overlap = train["prompt_overlap"]
            self.assertEqual(len(row["matches"]), overlap["documents"])
            hits = survey.Counter(p for hit in row["matches"] for p in hit["prompts"])
            self.assertEqual(dict(hits), overlap["by_prompt"])
            removed = sum(hit["framed_tokens"] for hit in row["matches"]
                          if hit["framed_tokens"] <= self.mix["context_positions"])
            remaining = train["fit_framed_tokens"] - removed
            self.assertEqual(row["remaining_framed_tokens"], remaining)
            capacity = remaining * self.mix["max_epochs"]
            self.assertEqual(row["shortfall"], max(0, pairs[key]["targets"] - capacity))
            total += remaining
            gap += row["shortfall"]
        self.assertEqual((total, gap), (audit["remaining_framed_tokens"], audit["shortfall"]))
        self.assertEqual((total, gap), (11_054_303, 777))

    def test_permissive_plan_avoids_share_alike(self):
        """The permissive plan uses no source whose declared license is share-alike."""
        licenses = self.mix["declared_licenses"]
        for item in self.mix["plans"]["permissive"]["sources"]:
            self.assertNotIn("sa", licenses[item["source"]].lower().split("-"), item["source"])

    def test_excluded_sources_are_not_planned(self):
        """No plan draws on a source the review excluded."""
        planned = {item["source"] for plan in self.mix["plans"].values() for item in plan["sources"]}
        self.assertFalse(planned & set(self.mix["excluded"]))


if __name__ == "__main__":
    unittest.main()
