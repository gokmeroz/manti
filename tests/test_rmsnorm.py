"""Check the C RMSNorm kernel against an independent Python calculation."""

import ctypes
import math
import unittest

from scalar_support import FLOAT_PTR, ScalarTestCase


class RMSNormTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.rmsnorm = cls.library.manti_rmsnorm_f32
        cls.rmsnorm.argtypes = [FLOAT_PTR, FLOAT_PTR, FLOAT_PTR,
                                ctypes.c_size_t, ctypes.c_float]
        cls.rmsnorm.restype = None

    def check_vector(self, values, scales, epsilon=1e-5, *, in_place=False):
        width = len(values)
        self.assertEqual(width, len(scales))
        vector = ctypes.c_float * width
        inputs = vector(*values)
        weights = vector(*scales)
        output = inputs if in_place else vector(*([math.nan] * width))

        # Start from the same FP32 values as C, but accumulate in Python's
        # higher precision. Save the reference before any in-place writes.
        mean_square = math.fsum(x * x for x in inputs) / width
        denominator = math.sqrt(mean_square + ctypes.c_float(epsilon).value)
        expected = [x / denominator * w for x, w in zip(inputs, weights)]

        self.rmsnorm(output, weights, inputs, width, epsilon)
        for i, (actual, target) in enumerate(zip(output, expected)):
            # The C sum and reciprocal round to FP32 at intermediate steps.
            self.assertTrue(math.isclose(actual, target, rel_tol=1e-6, abs_tol=1e-7),
                            f"coordinate {i}: got {actual}, expected {target}")

    def test_unit_scales(self):
        # [3, 4] has mean square 12.5 before adding epsilon.
        self.check_vector([3, 4], [1, 1])

    def test_learned_scales(self):
        self.check_vector([3, 4], [2, 0.5])

    def test_zero_vector(self):
        self.check_vector([0, 0, 0], [1, -2, 3])

    def test_epsilon_inside_square_root(self):
        # With mean square equal to epsilon, each magnitude becomes 1/sqrt(2).
        self.check_vector([0.5, -0.5], [1, 1], epsilon=0.25)

    def test_width_eight_in_place(self):
        self.check_vector([1, -2, 0, 4, 0.25, -0.5, 3, -1],
                          [1, 0.5, 2, -1, 0, 3, 1, 0.25], in_place=True)


if __name__ == "__main__":
    unittest.main()
