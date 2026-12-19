"""Check offline greedy generation against the Python decoder and exercise limits."""

import ctypes
import math
import unittest

import test_decoder as decoder
from scalar_support import FLOAT_PTR, ScalarTestCase

# Mirror the public stop reasons and the native ID and length types.
ERROR, BUDGET, EOS, CONTEXT = -1, 0, 1, 2
ID = ctypes.c_uint32
Size = ctypes.c_size_t
MAX_SIZE = Size(-1).value
PROMPTS = ([1, 4, 7], [4, 1], [7, 2], [9])


def reference(model, prompt, budget, eos):
    """Recompute Python logits after every append and return the entire sequence."""
    ids = list(prompt)
    for _ in range(budget):
        # Never consume more positions than the model can represent.
        if ids[-1] == eos or len(ids) == model.context_limit:
            break

        # Python's max keeps the first winner on ties, matching the ID policy.
        scores = decoder.reference(model, ids)[-model.vocab_size:]
        ids.append(max(range(len(scores)), key=scores.__getitem__))
    return ids


class GreedyTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        """Bind each C function with the same pointer types as greedy.h."""
        super().setUpClass()
        model_ptr = ctypes.POINTER(decoder.Decoder)
        id_ptr = ctypes.POINTER(ID)

        # Test the selector separately so ties and invalid scores are easy to force.
        cls.pick = cls.library.manti_argmax_f32
        cls.pick.argtypes = [id_ptr, FLOAT_PTR, Size]
        cls.pick.restype = ctypes.c_int

        # Generation writes the new total length back through a size_t pointer.
        cls.size = cls.library.manti_greedy_scratch_f32
        cls.size.argtypes = [model_ptr, Size]
        cls.size.restype = Size
        cls.generate = cls.library.manti_greedy_f32
        cls.generate.argtypes = [id_ptr, Size, ctypes.POINTER(Size), Size, ID,
                                 model_ptr, FLOAT_PTR, Size]
        cls.generate.restype = ctypes.c_int

    def setUp(self):
        """Keep #9's 728 weights unchanged and allow eight token positions."""
        self.model, count = decoder.fixture()
        self.assertEqual(count, 728)
        self.model.context_limit = 8

        # Seven input positions can produce an eighth token. Poison unused space
        # so accidentally reading a future row produces a visible failure.
        self.count = self.size(self.model, 7)
        self.scratch = (ctypes.c_float * self.count)(*([math.nan] * self.count))

    def run_prompt(self, prompt, budget, eos=15, capacity=8, space=None):
        """Return the stop reason and IDs, checking that no unused slots changed."""
        # Sentinels reveal writes after the reported end, even on early stopping.
        ids = (ID * 8)(*(list(prompt) + [99] * (8 - len(prompt))))
        length = Size(len(prompt))
        if space is None:
            space = self.count

        # A null scratch pointer is valid when no forward pass is necessary.
        stop = self.generate(ids, capacity, length, budget, eos, self.model,
                             self.scratch if space else None, space)
        self.assertEqual(ids[:len(prompt)], list(prompt))
        self.assertEqual(ids[length.value:], [99] * (8 - length.value))
        return stop, ids[:length.value]

    def test_argmax(self):
        """Check negative scores, equal winners and the final vocabulary ID."""
        for values, expected in [([-8, -2, -2, -4], 1), ([0], 0), ([1, 3, 1, 4], 3)]:
            scores = (ctypes.c_float * len(values))(*values)
            token = ID(99)
            self.assertEqual(self.pick(token, scores, len(values)), 0)
            self.assertEqual(token.value, expected)

    def test_bad_scores(self):
        """Reject empty or nonfinite rows without publishing a partial winner."""
        token = ID(99)
        for bad in [math.nan, math.inf, -math.inf]:
            scores = (ctypes.c_float * 2)(5, bad)
            self.assertEqual(self.pick(token, scores, 2), ERROR)
        self.assertEqual(self.pick(token, scores, 0), ERROR)
        self.assertEqual(self.pick(token, None, 2), ERROR)
        self.assertEqual(token.value, 99)

    def test_fixed_prompts_match_python(self):
        """Compare complete sequences twice using the same scratch memory."""
        for prompt in PROMPTS:
            with self.subTest(prompt=prompt):
                expected = reference(self.model, prompt, 4, 15)
                for _ in range(2):
                    self.assertEqual(self.run_prompt(prompt, 4), (BUDGET, expected))

    def test_eos(self):
        """The second prediction changes from 1 to 6. Retain the EOS exactly once."""
        self.assertEqual(self.run_prompt([4, 1], 5, eos=6), (EOS, [4, 1, 1, 6]))
        # An already finished prompt does not need to touch the decoder.
        self.assertEqual(self.run_prompt([4, 6], 5, eos=6, space=0), (EOS, [4, 6]))

    def test_context_and_budget(self):
        """A huge budget must not wrap around or evict the original prompt."""
        self.assertEqual(self.run_prompt([4], 0, space=0), (BUDGET, [4]))
        self.assertEqual(self.run_prompt([7] * 8, 1, space=0), (CONTEXT, [7] * 8))
        self.assertEqual(self.run_prompt([7], MAX_SIZE), (CONTEXT, [7] * 8))
        # Context wins a tie with budget. A generated EOS wins over both.
        self.model.context_limit = 4
        self.assertEqual(self.run_prompt([4, 1], 2), (CONTEXT, [4, 1, 1, 6]))
        self.assertEqual(self.run_prompt([4, 1], 2, eos=6), (EOS, [4, 1, 1, 6]))

    def test_invalid_prompts_and_limits(self):
        """Reject empty, oversized or out-of-range inputs before appending."""
        for prompt in [[], [16], [16, 15]]:
            self.assertEqual(self.run_prompt(prompt, 1), (ERROR, prompt))
        self.assertEqual(self.run_prompt([1], 1, eos=16), (ERROR, [1]))
        self.model.context_limit = 1
        self.assertEqual(self.run_prompt([1, 2], 1), (ERROR, [1, 2]))
        self.assertEqual(self.size(self.model, 2), 0)
        self.assertEqual(self.size(None, 1), 0)

    def test_exact_and_short_buffers(self):
        """One generation step needs the three-token decoder plus 48 logits."""
        prompt = [1, 4, 7]
        needed = self.size(self.model, 3)
        self.assertEqual(needed, 115 + 48)
        self.assertEqual(self.run_prompt(prompt, 1, capacity=4, space=needed),
                         (BUDGET, prompt + [7]))
        # Check the worst-case capacity before writing even the first new ID.
        self.assertEqual(self.run_prompt(prompt, 1, space=needed - 1), (ERROR, prompt))
        self.assertEqual(self.run_prompt(prompt, 2, capacity=4), (ERROR, prompt))
        self.assertEqual(self.run_prompt(prompt, 1, space=0), (ERROR, prompt))


if __name__ == "__main__":
    unittest.main()
