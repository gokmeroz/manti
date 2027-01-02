"""Check the Step 49 pair format, evaluation protection, budget arithmetic and record.

tools/step49_mix.py reads about 3 GB of private local data, which CI does
not have. These tests check offline that:

* the pair format puts BOS, prompt, separator, answer and EOS in that order,
  and the two target policies count the positions they claim;
* encoding prompt and answer separately gives the same IDs as the joined
  text under the frozen manti-v0.2 tokenizer, so the boundary is exact;
* pairs are built from the same fields, in the same order, as Step 45;
* protection rules apply in order and only within their scope;
* budget rounding, capping and redistribution keep exact totals;
* every figure in benchmarks/results/2027-01-02_step49_mix.json follows from
  the counts beside it and from the unchanged Step 45 plan.

Standard library only: bpe.py stands in for Hugging Face tokenizers.
"""

import hashlib
import json
from fractions import Fraction
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import step45_survey as s45  # noqa: E402
import step49_mix as s49  # noqa: E402
from training.data.decontaminate import PromptIndex  # noqa: E402
from training.tokenizer import bpe  # noqa: E402

RECORD = ROOT / "benchmarks/results/2027-01-02_step49_mix.json"


def sha256(path):
    """Digest a committed file the same way the tool does."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FramingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = bpe.Tokenizer.from_file(s49.TOKENIZER)

    def encode(self, text):
        """IDs without specials, as the tool's Hugging Face path produces."""
        return self.tok.encode(text.encode("utf-8"))

    def test_separator_is_one_token(self):
        """The record and target arithmetic assume a single newline ID."""
        self.assertEqual(self.encode(s49.SEPARATOR), [200])

    def test_frame_layout_and_targets(self):
        """BOS first, EOS last, and both policies count the right positions."""
        p, a = self.encode("What is the capital of Turkey?"), self.encode("Ankara")
        ids, counts = s49.frame(p, [200], a, self.tok.bos_id, self.tok.eos_id)
        self.assertEqual(ids, [0, *p, 200, *a, 1])
        self.assertEqual(counts["framed_tokens"], len(p) + len(a) + 3)
        self.assertEqual(counts["targets_all"], len(ids) - 1)
        self.assertEqual(counts["targets_answer"], len(a) + 1)
        positions = s49.answer_target_positions(len(ids), len(a))
        self.assertEqual(len(positions), counts["targets_answer"])
        # The first trained position is the separator; the last predicts EOS.
        self.assertEqual(ids[positions[0]], 200)
        self.assertEqual([ids[i + 1] for i in positions], [*a, 1])

    def test_parts_encode_like_joined_text(self):
        """The newline always starts a new span, whatever surrounds it."""
        cases = [("Is it raining?", "yes"), ("Count: 1, 2, 3", "4"), ("Say 'hi'", "'s fine"),
                 ("Türkiye’s capital…", "Ankara."), ("<|bos|> literal", "<|eos|>"),
                 ("tabs\tand  spaces", "  done")]
        for prompt, answer in cases:
            prompt, answer = s45.join(prompt), s45.join(answer)
            joined = self.encode(s45.join(prompt, answer))
            self.assertEqual(joined, self.encode(prompt) + [200] + self.encode(answer), prompt)

    def test_pairs_follow_step45_builders(self):
        """Each pair source yields the Step 45 text, split into prompt and answer."""
        rows = {
            "squad": [{"context": " Passage. ", "question": "Who?", "answers": {"text": ["Me"]}}],
            "nq_open": [{"question": "when", "answer": ["1990", "1991"]}],
            "boolq": [{"passage": "Text", "question": "is it", "answer": False}],
            "arc": [{"question": "Pick", "choices": {"label": ["A", "B"], "text": ["x", "y"]},
                     "answerKey": "B"}],
            "dolly": [{"instruction": "Do", "context": "", "response": " Done "}],
        }
        answers = {"squad": "Me", "nq_open": "1990", "boolq": "no", "arc": "y", "dolly": "Done"}
        for key, items in rows.items():
            pair, = s49.source_pairs(key, items, "train")
            self.assertEqual(pair.text, next(s45.BUILDERS[key][0](items, "train"))[1])
            self.assertEqual(pair.text, pair.prompt + "\n" + pair.answer)
            self.assertEqual(pair.answer, answers[key])
        self.assertEqual(s49.source_pairs("boolq", rows["boolq"], "train")[0].prompt, "Text\nis it?")

    def test_empty_answer_is_kept_for_rejection(self):
        """An empty answer reaches the counter, which rejects it visibly."""
        pair, = s49.source_pairs("dolly", [{"instruction": "Do", "context": "", "response": " "}], "train")
        self.assertEqual((pair.prompt, pair.answer), ("Do", ""))

    def test_unknown_source(self):
        with self.assertRaises(ValueError):
            list(s49.pair_parts("wikipedia_simple", []))


class ProtectionTest(unittest.TestCase):
    def setUp(self):
        index = PromptIndex([("fact01", "What is the capital of Turkey?")])
        self.rules = s49.Protection(index, ["A held-out passage, exactly."],
                                    {"squad": ["Who wrote Hamlet?"]})

    def test_rules_in_order(self):
        """A row counts under its first rule only."""
        self.assertEqual(self.rules.reason("what is the capital of turkey"), "step44_prompt")
        self.assertEqual(self.rules.reason("a HELD-OUT passage exactly"), "heldout_text")
        self.assertEqual(self.rules.reason("Passage\nWho wrote Hamlet?\nShakespeare", "squad",
                                           "who wrote  hamlet"), "heldout_question")

    def test_scope(self):
        """Questions are protected within their source; facts stay usable."""
        self.assertIsNone(self.rules.reason("x", "nq_open", "Who wrote Hamlet?"))
        self.assertIsNone(self.rules.reason("Ankara is the capital of Turkey."))
        self.assertIsNone(self.rules.reason("A held-out passage, exactly, with more."))


class BudgetTest(unittest.TestCase):
    def test_largest_remainder(self):
        """Exact total, deterministic ties by key."""
        got = s49.largest_remainder({"b": Fraction(1, 2), "a": Fraction(1, 2), "c": Fraction(2)}, 3)
        self.assertEqual(got, {"a": 1, "b": 0, "c": 2})
        with self.assertRaises(ValueError):
            s49.largest_remainder({"a": Fraction(5)}, 3)

    def test_scale_keeps_proportions(self):
        self.assertEqual(s49.scale({"a": 1, "b": 3}, 8), {"a": 2, "b": 6})
        self.assertEqual(sum(s49.scale({"a": 7, "b": 11, "c": 13}, 1000).values()), 1000)

    def test_redistribute(self):
        """Excess moves to sources with room in proportion to their plan."""
        got = s49.redistribute({"a": 100, "b": 100, "c": 200}, {"a": 40, "b": None, "c": 1000})
        self.assertEqual(got, {"a": 40, "b": 120, "c": 240})
        # A second round fills what the first capped source could not take.
        got = s49.redistribute({"a": 100, "b": 100, "c": 100}, {"a": 50, "b": 110, "c": 1000})
        self.assertEqual(got, {"a": 50, "b": 110, "c": 140})
        with self.assertRaises(ValueError):
            s49.redistribute({"a": 10, "b": 10}, {"a": 5, "b": 5})

    def test_reconcile(self):
        """Shortfall is what three passes cannot cover; open sources have no cap."""
        plan = [{"source": "nq_open", "kind": "pair", "targets": 60},
                {"source": "cosmopedia_v2", "kind": "document", "targets": 40}]
        got = s49.reconcile(plan, {"nq_open": 10, "cosmopedia_v2": 5}, 100, 3)
        nq, v2 = got["sources"]
        self.assertEqual((nq["cap_targets"], nq["shortfall"], nq["adjusted_targets"]), (30, 30, 30))
        self.assertEqual((v2["cap_targets"], v2["shortfall"], v2["adjusted_targets"]), (None, 0, 70))
        self.assertEqual((got["shortfall"], got["adjusted_total"]), (30, 100))
        self.assertEqual(nq["passes_needed"], 6.0)


@unittest.skipUnless(RECORD.exists(), "Step 49 record not written yet")
class RecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(RECORD.read_text())
        cls.step46 = json.loads(s49.STEP46.read_text())
        cls.mix = json.loads(s49.MIX.read_text())

    def test_inputs_are_the_committed_files(self):
        inputs = self.record["inputs"]
        self.assertEqual(inputs["tokenizer"]["sha256"], sha256(s49.TOKENIZER))
        self.assertEqual(inputs["mix"]["sha256"], sha256(s49.MIX))
        self.assertEqual(inputs["mix"]["sha256"], self.step46["mix_sha256"])
        self.assertEqual(inputs["protected_prompts"]["sha256"], sha256(s49.PROMPTS))
        for path in (s49.STEP30, s49.STEP46, s49.STEP48):
            self.assertEqual(inputs["records"][path.name], sha256(path))

    def test_step46_reproduced(self):
        """Before new exclusions, pair counts equal the Step 46 Mix 8,192 figures."""
        v02 = next(t for t in self.step46["tokenizers"] if t["vocab_size"] == 8192)
        for key, got in self.record["step46_reproduction"].items():
            self.assertTrue(got.pop("matches_step46"))
            self.assertEqual(got, v02["pairs_train"][key])

    def test_holdouts_reproduced(self):
        holdouts = self.record["holdouts"]
        self.assertTrue(all(h["matches_step46"] is not False for h in holdouts.values()))
        self.assertEqual(holdouts["dolly"]["rows"], 320)
        self.assertEqual(sum(h["rows"] for h in holdouts.values()),
                         self.record["protection"]["heldout_rows"])

    def test_pair_arithmetic(self):
        """Every row is accounted for and each framed row adds BOS, separator and EOS."""
        for key, p in self.record["pairs"].items():
            removed = sum(p["excluded"].values()) + p["empty_prompt_or_answer"] + p["too_long"]
            self.assertEqual(p["train_rows"], removed + p["fitting_examples"], key)
            self.assertEqual(p["framed_tokens"],
                             p["prompt_tokens"] + p["answer_tokens"] + 3 * p["fitting_examples"])
            self.assertEqual(p["targets_all"], p["framed_tokens"] - p["fitting_examples"])
            self.assertEqual(p["targets_answer"], p["answer_tokens"] + p["fitting_examples"])
        for name, keys in (("pair_totals", s49.PAIR_SOURCES),
                           ("human_instructions", s49.INSTRUCTION_SOURCES)):
            for field, value in self.record[name].items():
                self.assertEqual(value, sum(self.record["pairs"][k][field] for k in keys))

    def test_document_arithmetic(self):
        for key, d in self.record["documents"].items():
            self.assertEqual(d["train_rows"], sum(d["excluded"].values()) + d["documents"], key)
            self.assertEqual(d["framed_tokens"], d["tokens"] + 2 * d["documents"])
            self.assertEqual(d["targets"], d["framed_tokens"])
            self.assertEqual(d["local_sample_only"], key in s49.OPEN_SOURCES)

    def test_budget_follows_from_counts(self):
        """Recomputing both reconciliations from the recorded supply gives the record."""
        plan = self.mix["plans"]["standard"]["sources"]
        supply = {k: self.record["pairs"][k]["targets_all"] for k in s49.PAIR_SOURCES}
        supply.update({k: self.record["documents"][k]["targets"] for k in s49.DOCUMENT_SOURCES})
        budget = self.record["budget"]
        self.assertEqual(budget["plan"], s49.reconcile(plan, supply, 330432000, 3))
        self.assertEqual(budget["alternative"]["budget_targets"], 20 * 18094464)
        self.assertEqual(budget["alternative"], s49.reconcile(plan, supply, 20 * 18094464, 3))
        # The plan itself is untouched: its targets appear unscaled.
        self.assertEqual([r["planned_targets"] for r in budget["plan"]["sources"]],
                         [item["targets"] for item in plan])

    def test_no_evaluation_text(self):
        """The record names prompts by ID only and holds no long source text."""
        text = RECORD.read_text()
        for case in json.loads(s49.PROMPTS.read_text())["cases"]:
            self.assertNotIn(case["prompt"], text)

        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for k, v in value.items():
                    yield k
                    yield from strings(v)
            elif isinstance(value, list):
                for v in value:
                    yield from strings(v)
        self.assertLess(max(len(s) for s in strings(self.record)), 120)


if __name__ == "__main__":
    unittest.main()
