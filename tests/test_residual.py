"""Compile the residual kernel and compare in-place additions with Python FP32."""

import ctypes
import unittest

from scalar_support import FLOAT_PTR, ScalarTestCase


class ResidualTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        """Bind two float buffers and a platform-sized coordinate count."""
        super().setUpClass()
        cls.add = cls.library.manti_residual_add_f32
        cls.add.argtypes = [FLOAT_PTR, FLOAT_PTR, ctypes.c_size_t]
        cls.add.restype = ctypes.c_int

    def check_updates(self, initial, *updates):
        """Apply successive updates to one buffer, checking every intermediate sum."""
        width = len(initial)
        vector = ctypes.c_float * width
        hidden = vector(*initial)
        expected = list(hidden)

        for values in updates:
            self.assertEqual(len(values), width)
            update = vector(*values)
            original = bytes(update)
            # Round after each addition, just as C stores each sum in a float.
            expected = [ctypes.c_float(x + y).value for x, y in zip(expected, update)]
            self.assertEqual(self.add(hidden, update, width), 0)
            self.assertEqual(list(hidden), expected)
            self.assertEqual(bytes(update), original)
        return list(hidden)

    def test_walkthrough(self):
        # The second addition must start from the result of the first.
        result = self.check_updates([1, 2, 3, 4], [0.5, -0.2, 0.8, -1],
                                    [-0.3, 0.7, 0.2, 0.5])
        for actual, expected in zip(result, [1.2, 2.5, 4, 3.5]):
            self.assertAlmostEqual(actual, expected, delta=1e-6)

    def test_width_eight_two_branches(self):
        # Synthetic attention and SwiGLU outputs for the tiny decoder shape.
        self.check_updates([1, -2, 3, -4, 5, -6, 7, -8],
                           [0.5, 2, -3, 1, -0.25, 0, -2, 8],
                           [1, -1, 0, 0.5, -2, 6, 0.25, -1])

    def test_zero_branches_preserve_hidden(self):
        initial = [1, -2, 0.25, 3.5]
        self.assertEqual(self.check_updates(initial, [0] * 4, [0] * 4), initial)

    def test_cancellation(self):
        self.assertEqual(self.check_updates([3, -2, 0.5], [-3, 2, -0.5]), [0, 0, 0])

    def test_single_coordinate_rounds_between_updates(self):
        # At 2**24 the next larger FP32 number is two units away.
        self.assertEqual(self.check_updates([2**24], [1], [-2**24]), [0])

    def test_invalid_arguments_preserve_buffers(self):
        """Reject invalid pointers and counts before touching either buffer."""
        hidden = (ctypes.c_float * 1)(3)
        update = (ctypes.c_float * 1)(4)
        too_wide = ctypes.c_size_t(-1).value // ctypes.sizeof(ctypes.c_float) + 1
        for args in [(None, update, 1), (hidden, None, 1),
                     (hidden, update, 0), (hidden, update, too_wide)]:
            self.assertEqual(self.add(*args), -1)
            self.assertEqual((hidden[0], update[0]), (3, 4))


if __name__ == "__main__":
    unittest.main()
