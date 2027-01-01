"""Check the Step 45 rule for removing copies of protected prompts.

training/data/decontaminate.py decides which training documents copy or
nearly copy an evaluation prompt. These tests use only the standard library
and small hand-written texts, so CI runs them without any dataset. They pin
Unicode normalization, the window size for short and long prompts, the 50%
threshold, the contiguous flag and the prefilter's agreement with a
brute-force check.
"""

from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "data"))
import decontaminate as dc


def brute_force(prompts, text, n=dc.PROMPT_NGRAM, threshold=dc.NEAR_THRESHOLD):
    """Independent reference: compare window sets directly, with no index or prefilter."""
    doc = dc.words(text)
    result = {}
    for prompt_id, prompt in prompts:
        tokens = dc.words(prompt)
        size = min(n, len(tokens))
        grams = dc.windows(tokens, size)
        frac = len(grams & dc.windows(doc, size)) / len(grams)
        if frac >= threshold:
            whole = any(doc[i:i + len(tokens)] == tokens for i in range(len(doc) - len(tokens) + 1))
            result[prompt_id] = (frac, whole)
    return result


class WordsTest(unittest.TestCase):
    def test_case_punctuation_and_turkish_forms(self):
        """Case, punctuation, compatibility forms and both Turkish capitals normalize alike."""
        self.assertEqual(dc.words("What is the capital of Turkey?"),
                         ["what", "is", "the", "capital", "of", "turkey"])
        for form in ("Türkiye", "TÜRKIYE", "TÜRKİYE", "Tu\u0308rkiye"):
            self.assertEqual(dc.words(form), ["türkiye"], form)
        self.assertEqual(dc.words("ＣＰＵ"), ["cpu"])
        self.assertEqual(dc.words(" ,.!? "), [])


class PromptIndexTest(unittest.TestCase):
    def test_short_prompt_needs_whole_sequence(self):
        """A prompt shorter than the window must appear in order, as one window."""
        index = dc.PromptIndex([("kitty", "A blue kitty")])
        self.assertEqual(index.scan("Once, a BLUE kitty slept."), {"kitty": (1.0, True)})
        self.assertEqual(index.scan("A kitty that was blue."), {})

    def test_question_is_not_the_fact(self):
        """A sentence stating the answer is not a copy of the question."""
        index = dc.PromptIndex([("fact01", "What is the capital of Turkey?")])
        self.assertEqual(index.scan("Ankara is the capital of Turkey."), {})
        self.assertEqual(index.scan("Q: what is the capital of turkey A: Ankara"),
                         {"fact01": (1.0, True)})

    def test_long_prompt_threshold(self):
        """Long prompts match at half of their 8-word windows, not before."""
        prompt = "one two three four five six seven eight nine ten eleven"  # 4 windows
        index = dc.PromptIndex([("p", prompt)])
        # Two of four windows: "one ... eight" and "two ... nine".
        self.assertEqual(index.scan("x one two three four five six seven eight nine y"),
                         {"p": (0.5, False)})
        # One window only: below the threshold.
        self.assertEqual(index.scan("one two three four five six seven eight"), {})
        self.assertEqual(index.scan("say " + prompt + " again"), {"p": (1.0, True)})

    def test_related_prompts_are_separate(self):
        """Prompts that differ by one word are counted separately."""
        index = dc.PromptIndex([
            ("read01", "Lena gave her red pen to Jo and kept the blue pen."),
            ("read02", "Lena gave her blue pen to Jo and kept the red pen."),
        ])
        hits = index.scan("Lena gave her red pen to Jo and kept the blue pen.")
        self.assertEqual(hits["read01"], (1.0, True))
        self.assertNotIn("read02", hits)

    def test_invalid_prompts_and_settings(self):
        """Empty or duplicate prompts and impossible settings are rejected."""
        with self.assertRaises(ValueError):
            dc.PromptIndex([("empty", " ?! ")])
        with self.assertRaises(ValueError):
            dc.PromptIndex([("a", "one"), ("a", "two")])
        with self.assertRaises(ValueError):
            dc.PromptIndex([("a", "one")], n=0)
        for threshold in (0, 1.5):
            with self.assertRaises(ValueError):
                dc.PromptIndex([("a", "one")], threshold=threshold)

    def test_matches_brute_force(self):
        """Index plus prefilter agrees with the direct reference on random texts."""
        vocab = "a the blue red pen kitty lena jo kept gave her to and of capital turkey".split()
        prompts = [("p1", "A blue kitty"), ("p2", "Lena gave her red pen to Jo and kept the blue pen"),
                   ("p3", "What is the capital of Turkey"), ("p4", "the red pen")]
        index = dc.PromptIndex(prompts)
        rng = random.Random(45)
        matched = 0
        for _ in range(2000):
            filler = [rng.choice(vocab) for _ in range(rng.randint(0, 40))]
            if rng.random() < 0.5:
                # Splice a random slice of a prompt into the filler, so that
                # partial, full and over-threshold matches all occur.
                prompt = dc.words(rng.choice(prompts)[1])
                start = rng.randrange(len(prompt))
                end = rng.randint(start + 1, len(prompt))
                at = rng.randint(0, len(filler))
                filler[at:at] = prompt[start:end]
            text = " ".join(filler)
            expected = brute_force(prompts, text)
            self.assertEqual(index.scan(text), expected, text)
            matched += bool(expected)
        # The random texts must exercise matches, not only misses. Seed 45
        # gives 111 matching texts; most splices are too short to reach 50%.
        self.assertGreaterEqual(matched, 100)


if __name__ == "__main__":
    unittest.main()
