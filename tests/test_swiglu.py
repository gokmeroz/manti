"""Compile the C SwiGLU kernel and compare fixed examples with Python."""

import ctypes
import math
import unittest

from scalar_support import FLOAT_PTR, ScalarTestCase


class Layer(ctypes.Structure):
    """Mirror the dimensions and three projection pointers in MantiSwiGLU."""
    _fields_ = [
        ("width", ctypes.c_size_t), ("intermediate", ctypes.c_size_t),
        ("w_gate", FLOAT_PTR), ("w_up", FLOAT_PTR), ("w_down", FLOAT_PTR),
        ("profile", ctypes.c_int),  # Zero for these dense reference fixtures.
    ]


def floats(values):
    """Round the fixture to the same FP32 values seen by the C kernel."""
    return (ctypes.c_float * len(values))(*values)


def example():
    """The hand-calculated 2 → 3 → 2 example, flattened row by row."""
    return Layer(2, 3, floats([1, 0, 0, 1, -1, 0]),
                 floats([2, 0, 0, 2, 1, 1]), floats([1, 1, 0, 0, 1, 1]))


def reference(layer, inputs):
    """Compute all three projections at Python precision for finite inputs."""
    def project(weights, vector, rows):
        """Use the input length as the stride of each row-major matrix."""
        return [math.fsum(weights[r * len(vector) + i] * x
                          for i, x in enumerate(vector)) for r in range(rows)]

    gate = project(layer.w_gate, inputs, layer.intermediate)
    up = project(layer.w_up, inputs, layer.intermediate)
    # Compute log(sigmoid(x)) independently of the C activation branches.
    gated = []
    for x, feature in zip(gate, up):
        log_sigmoid = min(x, 0.0) - math.log1p(math.exp(-abs(x)))
        gated.append(x * math.exp(log_sigmoid) * feature)
    return project(layer.w_down, gated, layer.width)


class SwiGLUTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        """Bind both C entry points with platform-sized dimension arguments."""
        super().setUpClass()
        cls.size = cls.library.manti_swiglu_scratch_f32
        cls.size.argtypes = [ctypes.POINTER(Layer)]
        cls.size.restype = ctypes.c_size_t
        cls.run_c = cls.library.manti_swiglu_f32
        cls.run_c.argtypes = [FLOAT_PTR, FLOAT_PTR, ctypes.POINTER(Layer),
                              FLOAT_PTR, ctypes.c_size_t]
        cls.run_c.restype = ctypes.c_int

    def check_forward(self, layer, values, abs_tol=1e-5):
        """Use exact-sized buffers and check each output against Python."""
        inputs = floats(values)
        expected = reference(layer, inputs)
        count = self.size(layer)
        self.assertEqual(count, 2 * layer.intermediate)
        # NaNs reveal any coordinate the kernel accidentally skips.
        scratch = floats([math.nan] * count)
        output = floats([math.nan] * layer.width)
        self.assertEqual(self.run_c(output, inputs, layer, scratch, count), 0)
        for i, (actual, target) in enumerate(zip(output, expected)):
            self.assertTrue(math.isclose(actual, target, rel_tol=1e-5, abs_tol=abs_tol),
                            f"coordinate {i}: got {actual}, expected {target}")
        return list(output)

    def test_hand_calculation(self):
        result = self.check_forward(example(), [1, 2])
        self.assertAlmostEqual(result[0], 8.5085, delta=0.00005)
        self.assertAlmostEqual(result[1], 6.2396, delta=0.00005)

    def test_zero_input(self):
        self.assertEqual(self.check_forward(example(), [0, 0]), [0, 0])

    def test_signed_and_small_values(self):
        for values in ([-1, -2], [-3, 4], [0.001, -0.002]):
            with self.subTest(values=values):
                self.check_forward(example(), values, abs_tol=1e-10)

    def test_extreme_gates(self):
        # A unit up projection isolates the activation for each gate.
        layer = Layer(1, 1, floats([1]), floats([1]), floats([1]))
        for gate in (-1000, -90, 1000):
            with self.subTest(gate=gate):
                layer.w_gate[0] = gate
                # At -90 a naive FP32 exp(90) overflows and loses the small tail.
                self.check_forward(layer, [1], abs_tol=0.0)

    def test_tiny_decoder_shape(self):
        """Use 384 deterministic weights across three non-square matrices."""
        weights = [floats([((i * seed + 3) % 31 - 15) / 32 for i in range(128)])
                   for seed in (7, 11, 13)]
        layer = Layer(8, 16, *weights)
        self.check_forward(layer, [0.5, -0.2, 0.8, 1, -0.4, 0.3, 0.7, -0.9])

    def test_invalid_shapes(self):
        """Exercise matrix and scratch byte limits without allocating huge arrays."""
        limit = ctypes.c_size_t(-1).value // ctypes.sizeof(ctypes.c_float)
        for width, intermediate in [(0, 3), (2, 0), (limit, 2), (1, limit)]:
            with self.subTest(width=width, intermediate=intermediate):
                self.assertEqual(self.size(Layer(width, intermediate)), 0)

    def test_reject_before_writing(self):
        """A short workspace or missing weights must leave buffers intact."""
        output = floats([42, 42])
        scratch = floats([17] * 6)
        layer = example()
        self.assertEqual(self.run_c(output, floats([1, 2]), layer, scratch, 5), -1)
        layer.w_down = None
        self.assertEqual(self.run_c(output, floats([1, 2]), layer, scratch, 6), -1)
        self.assertEqual(list(output), [42, 42])
        self.assertEqual(list(scratch), [17] * 6)


if __name__ == "__main__":
    unittest.main()
