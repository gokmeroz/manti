"""Compare the portable softmax kernel with a Python reference."""

import ctypes
import math
import unittest

from scalar_support import FLOAT_PTR, ScalarTestCase


class SoftmaxTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.softmax = cls.library.manti_softmax_f32
        cls.softmax.argtypes = [FLOAT_PTR, FLOAT_PTR, ctypes.c_size_t]
        cls.softmax.restype = ctypes.c_int

    def check_scores(self, values, *, in_place=False):
        count = len(values)
        vector = ctypes.c_float * count
        scores = vector(*values)
        output = scores if in_place else vector(*([math.nan] * count))

        # Use the exact FP32 inputs and Python's higher-precision arithmetic.
        maximum = max(scores)
        terms = [math.exp(score - maximum) for score in scores]
        total = math.fsum(terms)
        expected = [term / total for term in terms]

        self.assertEqual(self.softmax(output, scores, count), 0)
        for i, (actual, target) in enumerate(zip(output, expected)):
            self.assertTrue(0.0 <= actual <= 1.0)
            self.assertTrue(math.isclose(actual, target, rel_tol=1e-6, abs_tol=1e-8),
                            f"score {i}: got {actual}, expected {target}")
        self.assertAlmostEqual(math.fsum(output), 1.0, delta=1e-6)
        return list(output)

    def test_attention_example(self):
        self.check_scores([1, 3, 1, 2])

    def test_equal_scores(self):
        self.assertEqual(self.check_scores([5] * 4), [0.25] * 4)

    def test_single_score(self):
        self.assertEqual(self.check_scores([-7]), [1.0])

    def test_large_offsets_preserve_probabilities(self):
        # Direct exponentiation would overflow or underflow at these offsets.
        expected = self.check_scores([0, -1, -2])
        for offset in (10000, -10000):
            self.assertEqual(self.check_scores([offset, offset - 1, offset - 2]),
                             expected)

    def test_masked_attention_in_place(self):
        result = self.check_scores([-math.inf, 1, 3, -math.inf], in_place=True)
        self.assertEqual(result[0], 0.0)
        self.assertEqual(result[3], 0.0)

    def test_many_small_contributions(self):
        self.check_scores([0] + [-18] * 4095)

    def test_invalid_rows_leave_output_untouched(self):
        for values in ([], [-math.inf, -math.inf], [1, math.nan], [math.inf, 1]):
            with self.subTest(values=values):
                scores = (ctypes.c_float * len(values))(*values)
                output = (ctypes.c_float * 2)(42, 42)
                self.assertEqual(self.softmax(output, scores, len(values)), -1)
                self.assertEqual(list(output), [42, 42])


if __name__ == "__main__":
    unittest.main()
