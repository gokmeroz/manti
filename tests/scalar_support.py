"""Build the portable decoder and scalar kernels for Python parity tests."""

import ctypes
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
FLOAT_PTR = ctypes.POINTER(ctypes.c_float)


class ScalarTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Compile the C kernels in a temporary directory for this test class."""
        # Register cleanup first so a failed compilation also releases the files.
        build_dir = tempfile.TemporaryDirectory(prefix="manti-scalar-")
        cls.addClassCleanup(build_dir.cleanup)
        library = Path(build_dir.name) / "scalar.so"
        # Match the scalar runtime's separate FP32 multiply and add operations.
        subprocess.run(
            [
                *shlex.split(os.environ.get("CC", "cc")),
                "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                "-ffp-contract=off", "-shared", "-fPIC",
                "-I", str(ROOT / "runtime/include"),
                str(ROOT / "runtime/kernels/scalar/matvec.c"),
                str(ROOT / "runtime/kernels/scalar/rmsnorm.c"),
                str(ROOT / "runtime/kernels/scalar/softmax.c"),
                str(ROOT / "runtime/kernels/scalar/rope.c"),
                str(ROOT / "runtime/kernels/scalar/attention.c"),
                str(ROOT / "runtime/kernels/scalar/swiglu.c"),
                str(ROOT / "runtime/kernels/scalar/embedding.c"),
                str(ROOT / "runtime/kernels/scalar/residual.c"),
                str(ROOT / "runtime/src/decoder.c"),
                str(ROOT / "runtime/src/greedy.c"),
                "-lm", "-o", str(library),
            ],
            check=True,
        )
        cls.library = ctypes.CDLL(str(library))
