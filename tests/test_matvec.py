"""Compare the portable C projection kernel against a Python reference."""

import ctypes
import math
import unittest

from scalar_support import FLOAT_PTR, ScalarTestCase


class MatvecTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.matvec = cls.library.manti_matvec_f32
        cls.matvec.argtypes = [FLOAT_PTR, FLOAT_PTR, FLOAT_PTR,
                               ctypes.c_size_t, ctypes.c_size_t]
        cls.matvec.restype = None

    def test_projection_matches_python(self):
        # Non-square shape catches a swapped input and output dimension.
        matrix = [[1.0, 2.0, 3.0], [0.5, -1.0, 0.0]]
        vector = [2.0, -1.0, 4.0]
        rows, cols = len(matrix), len(vector)
        weights = (ctypes.c_float * (rows * cols))(
            *(value for row in matrix for value in row)
        )
        inputs = (ctypes.c_float * cols)(*vector)
        output = (ctypes.c_float * rows)(*([math.nan] * rows))

        self.matvec(output, weights, inputs, rows, cols)

        expected = [math.fsum(w * x for w, x in zip(row, vector)) for row in matrix]
        self.assertEqual(expected, [12.0, 2.0])
        self.assertEqual(list(output), expected)  # These results are exact in FP32.


if __name__ == "__main__":
    unittest.main()
