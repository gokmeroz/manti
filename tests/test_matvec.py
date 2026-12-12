"""Compare the portable C projection kernel against a Python reference."""

import ctypes
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
FLOAT_PTR = ctypes.POINTER(ctypes.c_float)


class MatvecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_dir = tempfile.TemporaryDirectory(prefix="manti-matvec-")
        cls.addClassCleanup(build_dir.cleanup)
        library = Path(build_dir.name) / "matvec.so"
        subprocess.run(
            [
                *shlex.split(os.environ.get("CC", "cc")),
                "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                "-ffp-contract=off", "-shared", "-fPIC",
                "-I", str(ROOT / "runtime/include"),
                str(ROOT / "runtime/kernels/scalar/matvec.c"),
                "-o", str(library),
            ],
            check=True,
        )
        cls.library = ctypes.CDLL(str(library))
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
