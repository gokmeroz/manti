"""Compile the scalar kernels and check RoPE against Python complex rotations."""

import cmath
import ctypes
import math
import unittest

from scalar_support import FLOAT_PTR, ScalarTestCase


class RopeTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        """Match the in-place C function's pointer, sizes, base and status."""
        super().setUpClass()
        cls.rope = cls.library.manti_rope_f32
        cls.rope.argtypes = [FLOAT_PTR, ctypes.c_size_t, ctypes.c_size_t,
                             ctypes.c_size_t, ctypes.c_float]
        cls.rope.restype = ctypes.c_int

    def rotate(self, values, position, head_dim=4, base=10000):
        """Return the modified FP32 buffer and fail if C rejected a valid row."""
        data = (ctypes.c_float * len(values))(*values)
        self.assertEqual(self.rope(data, len(data), head_dim, position, base), 0)
        return list(data)

    def test_position_zero(self):
        values = [3, -4, 0.5, 1]
        self.assertEqual(self.rotate(values, 0), values)

    def test_one_radian(self):
        # The first pair rotates one radian per token, counterclockwise.
        x, y = self.rotate([1, 0], 1, head_dim=2)
        self.assertAlmostEqual(x, math.cos(1), delta=1e-7)
        self.assertAlmostEqual(y, math.sin(1), delta=1e-7)

    def test_heads_restart_frequencies(self):
        # Two query heads must match two independent single-head calls.
        left, right = [1, 2, 3, 4], [-2, 0, 1, 0.5]
        self.assertEqual(self.rotate(left + right, 3),
                         self.rotate(left, 3) + self.rotate(right, 3))

    def test_python_parity(self):
        """Check every pair using complex multiplication as the reference."""
        for width, position, base in [(4, 3, 10000), (8, 17, 500),
                                      (64, 255, 10000), (64, 511, 10000)]:
            with self.subTest(width=width, position=position, base=base):
                values = [(i % 11 - 5) / 4 for i in range(width)]
                actual = self.rotate(values, position, width, base)
                for i in range(0, width, 2):
                    # Multiplying by a unit complex number rotates a pair.
                    angle = position / (base ** (i / width))
                    expected = complex(*values[i:i+2]) * cmath.exp(1j * angle)
                    # FP32 frequency rounding is magnified by position.
                    error = abs(complex(*actual[i:i+2]) - expected)
                    self.assertLessEqual(error, 3e-7 * (1 + angle) * max(1, abs(expected)))

    def test_pair_lengths(self):
        # Rotations preserve each pair's length, even at different frequencies.
        values = [3, 4, -5, 12]
        rotated = self.rotate(values, 123)
        for i in (0, 2):
            self.assertAlmostEqual(math.hypot(*rotated[i:i+2]),
                                   math.hypot(*values[i:i+2]), delta=2e-6)

    def test_relative_position(self):
        """Moving both positions by the same amount preserves the Q/K score."""
        query, key = [1, -2, 0.5, 3], [-1, 2, 4, 0.25]

        def score(q_pos, k_pos):
            q = self.rotate(query, q_pos)
            k = self.rotate(key, k_pos)
            return math.fsum(x * y for x, y in zip(q, k))

        self.assertAlmostEqual(score(3, 1), score(10, 8), delta=2e-6)

    def test_invalid_inputs(self):
        """Reject malformed rows before rotating any complete pairs."""
        for count, width, base in [(0, 4, 10000), (4, 0, 10000), (6, 3, 10000),
                                   (6, 4, 10000), (4, 4, 0), (4, 4, math.nan),
                                   (4, 4, math.inf)]:
            with self.subTest(count=count, width=width, base=base):
                data = (ctypes.c_float * count)(*range(count))
                self.assertEqual(self.rope(data, count, width, 1, base), -1)
                self.assertEqual(list(data), list(range(count)))
        self.assertEqual(self.rope(None, 4, 4, 1, 10000), -1)


if __name__ == "__main__":
    unittest.main()
