"""Compile scalar attention and compare fixed prefixes against a Python reference."""

import cmath
import ctypes
import math
import unittest

from scalar_support import FLOAT_PTR, ScalarTestCase


class Layer(ctypes.Structure):
    """Mirror MantiAttention, including row-major projection pointers."""
    _fields_ = [
        ("width", ctypes.c_size_t), ("query_heads", ctypes.c_size_t),
        ("kv_heads", ctypes.c_size_t), ("rope_base", ctypes.c_float),
        ("wq", FLOAT_PTR), ("wk", FLOAT_PTR), ("wv", FLOAT_PTR), ("wo", FLOAT_PTR),
        ("profile", ctypes.c_int),  # Zero for these dense reference fixtures.
    ]


def floats(values):
    """Copy a sequence into contiguous FP32 storage for C."""
    return (ctypes.c_float * len(values))(*values)


def fixture(heads=2, groups=1):
    """Use distinct, exactly representable weights to expose layout mistakes."""
    kv_width = groups * (8 // heads)
    matrices = []
    for seed, rows in enumerate([8, kv_width, kv_width, 8], start=1):
        matrices.append(floats([((i * 7 + seed * 3) % 19 - 9) / 16
                                for i in range(rows * 8)]))
    return Layer(8, heads, groups, 10000, *matrices)


def dot(a, b):
    """Sum products at Python precision to check FP32 accumulation."""
    return math.fsum(x * y for x, y in zip(a, b))


def reference(layer, rows):
    """Compute the full sequence first, then mask future scores explicitly."""
    width = layer.width
    dim = width // layer.query_heads

    def project(matrix, row, count):
        """Apply a row-major projection with count output coordinates."""
        return [dot(matrix[i * width:(i + 1) * width], row) for i in range(count)]

    def heads(matrix, count, rotate):
        """Split projections by head and rotate Q/K pairs with complex numbers."""
        result = []
        for pos, row in enumerate(rows):
            vector = project(matrix, row, count * dim)
            token = []
            for start in range(0, len(vector), dim):
                head = vector[start:start + dim]
                if rotate:
                    for i in range(0, dim, 2):
                        angle = pos / layer.rope_base ** (i / dim)
                        pair = complex(*head[i:i + 2]) * cmath.exp(1j * angle)
                        head[i:i + 2] = [pair.real, pair.imag]
                token.append(head)
            result.append(token)
        return result

    queries = heads(layer.wq, layer.query_heads, True)
    keys = heads(layer.wk, layer.kv_heads, True)
    values = heads(layer.wv, layer.kv_heads, False)

    # Expand KV groups explicitly to check C's integer head mapping.
    repeats = layer.query_heads // layer.kv_heads
    mapping = [group for group in range(layer.kv_heads) for _ in range(repeats)]
    output = []
    for pos, token in enumerate(queries):
        combined = []
        for query, group in zip(token, mapping):
            scores = [dot(query, key[group]) / math.sqrt(dim) if t <= pos else -math.inf
                      for t, key in enumerate(keys)]
            peak = max(scores)
            terms = [math.exp(score - peak) for score in scores]
            total = math.fsum(terms)
            probabilities = [term / total for term in terms]
            combined.extend(dot(probabilities, [v[group][i] for v in values])
                            for i in range(dim))
        output.extend(project(layer.wo, combined, width))
    return output


class AttentionTest(ScalarTestCase):
    # Three normalized-input stand-ins, one per prompt position.
    rows = [[((i * 5 + t * 7) % 13 - 6) / 4 for i in range(8)] for t in range(3)]

    @classmethod
    def setUpClass(cls):
        """Bind both the sizing API and the forward pass."""
        super().setUpClass()
        cls.size = cls.library.manti_attention_scratch_f32
        cls.size.argtypes = [ctypes.POINTER(Layer), ctypes.c_size_t]
        cls.size.restype = ctypes.c_size_t
        cls.run_c = cls.library.manti_attention_f32
        cls.run_c.argtypes = [FLOAT_PTR, FLOAT_PTR, ctypes.c_size_t,
                              ctypes.POINTER(Layer), FLOAT_PTR, ctypes.c_size_t]
        cls.run_c.restype = ctypes.c_int

    def forward(self, layer, rows):
        """Poison scratch so accidental reads of unwritten positions are visible."""
        count = self.size(layer, len(rows))
        inputs = floats([x for row in rows for x in row])
        output = floats([math.nan] * len(inputs))
        scratch = floats([math.nan] * count)
        self.assertEqual(self.run_c(output, inputs, len(rows), layer, scratch, count), 0)
        return list(output)

    def test_projection_parity(self):
        """Check shared KV, multiple groups and one KV head per query."""
        for heads, groups in [(2, 1), (4, 2), (2, 2)]:
            for length in (1, 3):
                with self.subTest(heads=heads, groups=groups, length=length):
                    layer = fixture(heads, groups)
                    rows = self.rows[:length]
                    actual = self.forward(layer, rows)
                    expected = reference(layer, rows)
                    # Allow FP32 rounding across projections, RoPE and softmax.
                    for i, (a, b) in enumerate(zip(actual, expected)):
                        self.assertTrue(math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-5),
                                        f"coordinate {i}: got {a}, expected {b}")

    def test_future_token_cannot_change_prefix(self):
        layer = fixture()
        changed = self.rows[:2] + [[100] * 8]
        self.assertEqual(self.forward(layer, self.rows)[:16],
                         self.forward(layer, changed)[:16])

    def test_uniform_scores_average_visible_values(self):
        # Zero queries give equal scores. Identity output exposes both head sums.
        layer = fixture()
        layer.wq = floats([0] * 64)
        layer.wv = floats([int(i == j) for i in range(4) for j in range(8)])
        layer.wo = floats([int(i == j) for i in range(8) for j in range(8)])
        actual = self.forward(layer, [[1] * 8, [3] * 8, [8] * 8])
        self.assertEqual(actual, [1] * 8 + [2] * 8 + [4] * 8)

    def test_large_scores(self):
        # Equal large positive scores would overflow a naive exponential.
        layer = fixture()
        layer.wq = layer.wk = floats([100] * 64)
        actual = self.forward(layer, [[1] * 8] * 3)
        self.assertTrue(all(math.isfinite(x) for x in actual))

    def test_invalid_layouts_and_overflow(self):
        """Reject missing heads, uneven groups, odd head width and unsafe sizes."""
        for width, heads, groups in [(8, 0, 1), (8, 2, 0), (8, 3, 1), (8, 4, 3),
                                     (6, 2, 1), (ctypes.c_size_t(-2).value, 2, 1)]:
            self.assertEqual(self.size(Layer(width, heads, groups, 10000), 3), 0)
        self.assertEqual(self.size(fixture(), 0), 0)
        self.assertEqual(self.size(fixture(), ctypes.c_size_t(-1).value), 0)

    def test_short_workspace(self):
        """A one-float shortage must fail before the first output write."""
        layer = fixture()
        self.assertEqual(self.size(layer, 3), 43)
        output = floats([42] * 24)
        status = self.run_c(output, floats([1] * 24), 3, layer, floats([0] * 42), 42)
        self.assertEqual(status, -1)
        self.assertEqual(list(output), [42] * 24)


if __name__ == "__main__":
    unittest.main()
