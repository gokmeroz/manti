"""Verify INT8 weight reconstruction, projection order and argument checks."""

import ctypes
import json
import math
from pathlib import Path
import unittest

from scalar_support import FLOAT_PTR, ScalarTestCase


class Int8MatvecTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        """Bind both kernels so the existing dense projection can serve as a baseline."""
        super().setUpClass()
        dims = [ctypes.c_size_t, ctypes.c_size_t]
        cls.project = cls.library.manti_matvec_i8
        cls.project.argtypes = [FLOAT_PTR, ctypes.POINTER(ctypes.c_int8),
                                FLOAT_PTR, FLOAT_PTR, *dims]
        cls.project.restype = ctypes.c_int
        cls.dense = cls.library.manti_matvec_f32
        cls.dense.argtypes = [FLOAT_PTR, FLOAT_PTR, FLOAT_PTR, *dims]
        cls.dense.restype = None

    def test_step23_fixture(self):
        """Check every reconstructed weight and each independent dot product."""
        data = json.loads((Path(__file__).parent / "fixtures/int8.json").read_text())
        rows, cols = len(data["codes"]), len(data["vector"])
        codes = (ctypes.c_int8 * (rows * cols))(
            *(q for row in data["codes"] for q in row))
        scales = (ctypes.c_float * rows)(*data["scales"])
        output = (ctypes.c_float * rows)()
        vector = ctypes.c_float * cols

        # Selecting one column at a time removes accumulation error.
        for c in range(cols):
            unit = vector()
            unit[c] = 1
            self.assertEqual(self.project(output, codes, scales, unit, rows, cols), 0)
            self.assertEqual(list(output), [row[c] for row in data["weights"]])

        # Bound rounding by the absolute term sum even when signs cancel.
        x = vector(*data["vector"])
        self.assertEqual(self.project(output, codes, scales, x, rows, cols), 0)
        for r, expected in enumerate(data["outputs"]):
            magnitude = math.fsum(abs(w * v) for w, v in zip(data["weights"][r], x))
            self.assertAlmostEqual(output[r], expected,
                                   delta=(cols + 1) * 2**-24 * magnitude)

    def test_reconstructed_columns(self):
        """A one-hot input exposes one weight per row without a second C API."""
        weights = (ctypes.c_int8 * 12)(-128, 127, 0, 3, 3, 3,
                                       0, 0, 0, -1, 2, -3)
        scales = (ctypes.c_float * 4)(0.25, 0.5, 1, 2)
        output = (ctypes.c_float * 4)()
        # These binary fractions are exact, including both signed endpoints.
        columns = [[-32, 1.5, 0, -2], [31.75, 1.5, 0, 4], [0, 1.5, 0, -6]]
        for index, expected in enumerate(columns):
            vector = (ctypes.c_float * 3)()
            vector[index] = 1
            self.assertEqual(self.project(output, weights, scales, vector, 4, 3), 0)
            self.assertEqual(list(output), expected)

    def test_fractional_projection(self):
        """Compare with separately expanded FP32 weights and a Python dot product."""
        weights = (ctypes.c_int8 * 10)(127, -7, 6, -128, 3, -9, 12, 0, 1, 4)
        scales = (ctypes.c_float * 2)(0.03, 0.17)
        vector = (ctypes.c_float * 5)(0.2, -0.7, 1.5, -0.125, 0.01)
        expanded = (ctypes.c_float * 10)(
            *(q * scales[i // 5] for i, q in enumerate(weights)))
        expected = (ctypes.c_float * 2)()
        actual = (ctypes.c_float * 2)()
        self.dense(expected, expanded, vector, 2, 5)
        self.assertEqual(self.project(actual, weights, scales, vector, 2, 5), 0)
        # Identical FP32 operation order requires exact agreement.
        self.assertEqual(list(actual), list(expected))
        for r, value in enumerate(actual):
            row = expanded[r * 5:(r + 1) * 5]
            terms = [w * x for w, x in zip(row, vector)]
            # Five products and four additions give at most five rounding
            # steps per term. Allow six FP32 unit roundoffs for this fixture.
            bound = 6 * 2**-24 * math.fsum(map(abs, terms))
            self.assertAlmostEqual(value, math.fsum(terms), delta=bound)

    def test_accumulator_rounds_after_each_addition(self):
        # At 2**24 the FP32 spacing is two. A wider sum would retain the one.
        weights = (ctypes.c_int8 * 3)(1, 1, 1)
        scales = (ctypes.c_float * 1)(1)
        vector = (ctypes.c_float * 3)(2**24, 1, -2**24)
        output = (ctypes.c_float * 1)(math.nan)
        self.assertEqual(self.project(output, weights, scales, vector, 1, 3), 0)
        self.assertEqual(output[0], 0)

    def test_rejection_preserves_output(self):
        """Exercise each size limit independently before any buffer access."""
        output = (ctypes.c_float * 2)(41, 42)
        weights = (ctypes.c_int8 * 2)(1, 2)
        scales = (ctypes.c_float * 2)(1, 1)
        vector = (ctypes.c_float * 1)(3)
        buffers = [output, weights, scales, vector]
        limit = ctypes.c_size_t(-1).value // ctypes.sizeof(ctypes.c_float)
        for index in range(4):
            args = buffers.copy()
            args[index] = None
            self.assertEqual(self.project(*args, 2, 1), -1)
            self.assertEqual(list(output), [41, 42])
        for shape in [(0, 1), (1, 0), (limit + 1, 1), (1, limit + 1), (5, limit)]:
            self.assertEqual(self.project(*buffers, *shape), -1)
            self.assertEqual(list(output), [41, 42])
        # A bad second scale must also prevent the first output from changing.
        for invalid in (0, -1, math.inf, -math.inf, math.nan):
            scales[1] = invalid
            self.assertEqual(self.project(*buffers, 2, 1), -1)
            self.assertEqual(list(output), [41, 42])


if __name__ == "__main__":
    unittest.main()
