"""Check the Step 29 SimpleStories split rules on small in-memory corpora.

These tests use only the standard library, so CI runs them without pyarrow
or the 1.7 GB dataset. They cover normalization, duplicate keys, the
content-based validation choice, n-gram overlap and the three-pass
Splitter, including the guard against mismatched training passes.
"""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "data"))
import simplestories as ss


def run(splitter, evaluation, train):
    """Run all three passes and return the kept rows of each split."""
    ev = list(splitter.evaluation(evaluation))
    val = list(splitter.validation_pass(train))
    tr = list(splitter.train_pass(train))
    return ev, val, tr


def story(seed, length=20):
    """A deterministic story of distinct pseudo-words, so n-grams never collide by chance."""
    return " ".join(hashlib.sha256(f"{seed}/{i}".encode()).hexdigest()[:6] for i in range(length)) + "."


class NormalizeTest(unittest.TestCase):
    def test_whitespace_and_unicode(self):
        """CRLF, trailing spaces, blank-line runs and decomposed accents are canonicalized."""
        self.assertEqual(ss.normalize("  A cat.  \r\n\r\n\r\n\rIt sat.\t \n"), "A cat.\n\nIt sat.")
        self.assertEqual(ss.normalize("Cafe\u0301"), "Caf\u00e9")
        self.assertEqual(ss.normalize(" \n\r\n "), "")

    def test_paragraphs_and_words_survive(self):
        """One blank line between paragraphs and all punctuation are kept."""
        text = "Hi, Sam!\n\n\"Run,\" she said."
        self.assertEqual(ss.normalize(text), text)

    def test_loose_key(self):
        """Case, punctuation and spacing do not change the key; words do."""
        self.assertEqual(ss.loose_key("The dog ran!"), ss.loose_key("the   DOG, ran"))
        self.assertNotEqual(ss.loose_key("The dog ran"), ss.loose_key("The dog sat"))
        self.assertEqual(len(ss.loose_key("x")), 16)


class ValidationChoiceTest(unittest.TestCase):
    def test_deterministic_and_close_to_one_percent(self):
        """Same key, same answer. About 1% of 20,000 keys are chosen."""
        keys = [ss.loose_key(f"story {i}") for i in range(20000)]
        chosen = [ss.is_validation(k) for k in keys]
        self.assertEqual(chosen, [ss.is_validation(k) for k in keys])
        self.assertTrue(120 <= sum(chosen) <= 280, sum(chosen))

    def test_salt_changes_choice_and_bounds(self):
        """A different salt picks a different set. Percent must be in (0, 100)."""
        keys = [ss.loose_key(f"story {i}") for i in range(2000)]
        a = [ss.is_validation(k, 50) for k in keys]
        b = [ss.is_validation(k, 50, b"other") for k in keys]
        self.assertNotEqual(a, b)
        for bad in (0, 100, -1):
            with self.assertRaises(ValueError):
                ss.is_validation(keys[0], bad)


class NgramTest(unittest.TestCase):
    def test_counts_and_short_stories(self):
        """n words give one n-gram. Fewer give none and an overlap of zero."""
        tokens = ss.words(story("a", 15))
        self.assertEqual(len(ss.ngrams(tokens, 13)), 3)
        self.assertEqual(ss.ngrams(tokens[:12], 13), set())
        self.assertEqual(ss.overlap(set(), {b"x"}), 0.0)

    def test_overlap_fraction(self):
        """Overlap counts n-grams present in any of several held-out sets."""
        grams = ss.ngrams(ss.words(story("b", 6)), 3)  # four n-grams
        first, second = sorted(grams)[:1], sorted(grams)[1:2]
        self.assertEqual(ss.overlap(grams, set(first)), 0.25)
        self.assertEqual(ss.overlap(grams, set(first), set(second)), 0.5)


class SplitterTest(unittest.TestCase):
    def corpus(self):
        """Evaluation and training rows with known duplicates and near copies."""
        e1, e2 = story("e1"), story("e2")
        evaluation = [("test:0", e1), ("test:1", e1.upper()), ("test:2", "  \n "), ("test:3", e2)]
        near = " ".join(e1.split()[:16]) + " " + story("tail", 4)  # 16 of 20 words copied
        train = [(f"train-0:{i}", story(f"t{i}")) for i in range(40)]
        train += [("train-0:40", train[3][1] + "  "),  # exact duplicate after normalization
                  ("train-0:41", e2.replace(" ", "\n")),  # loose duplicate of evaluation
                  ("train-0:42", near)]
        return evaluation, train, near

    def test_rules(self):
        """Duplicates, empty and near stories go. Splits never share a key."""
        evaluation, train, near = self.corpus()
        splitter = ss.Splitter(n=3, threshold=0.5, percent=25)
        ev, val, tr = run(splitter, evaluation, train)
        self.assertEqual([i for i, _ in ev], ["test:0", "test:3"])
        kept = {i for i, _ in val + tr}
        self.assertFalse({"train-0:40", "train-0:41", "train-0:42"} & kept)
        stats = splitter.stats
        self.assertEqual((stats["evaluation_duplicates"], stats["evaluation_empty"]), (1, 1))
        self.assertEqual(stats["train_source_duplicates"], 2)
        self.assertEqual(stats["validation_near_duplicates"] + stats["train_near_duplicates"], 1)
        # Every distinct training story is in exactly one split, chosen by content.
        self.assertEqual(len(val) + len(tr), 40)
        for row_id, text in val:
            self.assertTrue(ss.is_validation(ss.loose_key(text), 25))
        for row_id, text in tr:
            self.assertFalse(ss.is_validation(ss.loose_key(text), 25))
        keys = [ss.loose_key(t) for _, t in ev + val + tr]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertGreater(len(val), 0)

    def test_deterministic(self):
        """Two runs on the same rows give identical output."""
        evaluation, train, _ = self.corpus()
        first = run(ss.Splitter(n=3, percent=25), evaluation, train)
        second = run(ss.Splitter(n=3, percent=25), evaluation, train)
        self.assertEqual(first, second)

    def test_near_validation_story_removed_from_train(self):
        """A training story close to a kept validation story is dropped."""
        val_text = next(story(f"v{i}") for i in range(1000)
                        if ss.is_validation(ss.loose_key(story(f"v{i}")), 10))
        copy = " ".join(val_text.split()[:18]) + " " + story("x", 2)
        if ss.is_validation(ss.loose_key(copy), 10):
            self.skipTest("copy also chosen for validation; pick another seed")
        splitter = ss.Splitter(n=3, percent=10)
        _, val, tr = run(splitter, [], [("a", val_text), ("b", copy)])
        self.assertEqual([i for i, _ in val], ["a"])
        self.assertEqual(tr, [])
        self.assertEqual(splitter.stats["train_near_duplicates"], 1)

    def test_fixture_is_held_out(self):
        """A training story containing a fixture story is reported and can be dropped."""
        fixture = story("fix", 10)
        splitter = ss.Splitter([fixture], n=3, threshold=0.4, percent=1)
        _, _, tr = run(splitter, [], [("a", fixture + " " + story("y", 5)), ("b", story("z"))])
        self.assertEqual(splitter.stats["train_sharing_fixture_ngram"]
                         + splitter.stats["validation_sharing_fixture_ngram"], 1)
        self.assertNotIn("a", [i for i, _ in tr])

    def test_pass_order_and_row_mismatch(self):
        """Passes must run in order, and both training passes must see the same rows."""
        splitter = ss.Splitter(n=3)
        with self.assertRaises(RuntimeError):
            list(splitter.train_pass([]))
        list(splitter.evaluation([]))
        list(splitter.validation_pass([("a", story("a")), ("b", story("b"))]))
        with self.assertRaises(ValueError):
            list(splitter.train_pass([("a", story("a"))]))
        rows = [("a", story("a")), ("b", story("b")), ("c", story("c"))]
        splitter = ss.Splitter(n=3)
        list(splitter.evaluation([]))
        list(splitter.validation_pass(rows[:2]))
        with self.assertRaises(ValueError):
            list(splitter.train_pass(rows))

    def test_zero_counts_are_reported(self):
        """Counts that never occur still appear as 0, and no new keys appear later."""
        evaluation, train, _ = self.corpus()
        splitter = ss.Splitter(n=3, percent=25)
        initial = set(splitter.stats)
        self.assertEqual(splitter.stats["train_source_non_ascii"], 0)
        run(splitter, evaluation, train)
        self.assertEqual(set(splitter.stats), initial)
        self.assertEqual(splitter.stats["train_sharing_fixture_ngram"], 0)

    def test_threshold_bounds(self):
        """The near-duplicate threshold must be a fraction in (0, 1]."""
        for bad in (0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                ss.Splitter(threshold=bad)


class FileTest(unittest.TestCase):
    def test_verify_inputs(self):
        """Missing files, wrong sizes and wrong hashes are all rejected."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "f.parquet"
            path.write_bytes(b"abc")
            good = {"f.parquet": (3, hashlib.sha256(b"abc").hexdigest())}
            ss.verify_inputs(temp, good)
            for bad in ({"f.parquet": (4, good["f.parquet"][1])},
                        {"f.parquet": (3, "0" * 64)},
                        {"g.parquet": good["f.parquet"]}):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    ss.verify_inputs(temp, bad)

    def test_write_jsonl_round_trip(self):
        """Paragraph breaks survive as escaped newlines on one line per story."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "s.jsonl"
            rows = [("a", "One.\n\nTwo."), ("b", "Three.")]
            self.assertEqual(ss.write_jsonl(path, rows), (2, 16))
            lines = path.read_bytes().split(b"\n")
            self.assertEqual(lines[-1], b"")
            self.assertEqual([tuple(json.loads(l).values()) for l in lines[:-1]], rows)

    def test_pinned_manifest(self):
        """Eight files, each with a size and a 64-digit SHA-256."""
        self.assertEqual(set(ss.EXPECTED), {ss.EVALUATION_FILE, *ss.TRAIN_FILES})
        for size, digest in ss.EXPECTED.values():
            self.assertGreater(size, 0)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
