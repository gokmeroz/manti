"""Compare full-prefix C decoder logits against an offline Python reference."""

import ctypes
import math
import random
import unittest

import test_attention as attention
import test_swiglu as swiglu
from scalar_support import FLOAT_PTR, ScalarTestCase


# Mirror the borrowed model views in manti/decoder.h.
class Block(ctypes.Structure):
    _fields_ = [
        ("attention_norm", FLOAT_PTR), ("attention", attention.Layer),
        ("ffn_norm", FLOAT_PTR), ("ffn", swiglu.Layer),
    ]


class Decoder(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_size_t), ("vocab_size", ctypes.c_size_t),
        ("layer_count", ctypes.c_size_t), ("context_limit", ctypes.c_size_t),
        ("epsilon", ctypes.c_float), ("embedding", FLOAT_PTR),
        ("final_norm", FLOAT_PTR), ("layers", ctypes.POINTER(Block)),
        ("profile", ctypes.c_int),  # Zero for these dense reference fixtures.
    ]


def fixture(depth=1):
    """Create deterministic synthetic weights and count each stored tensor once."""
    rng = random.Random(728)
    count = 0

    def weights(size, center=0):
        """Store exact binary fractions with normalization scales near one."""
        nonlocal count
        count += size
        return attention.floats([center + rng.randint(-8, 8) / 32 for _ in range(size)])

    # Two query heads share one four-coordinate KV head. SwiGLU expands 8 to 16.
    blocks = (Block * depth)()
    for i in range(depth):
        attn = attention.Layer(8, 2, 1, 10000, weights(64), weights(32),
                               weights(32), weights(64))
        ffn = swiglu.Layer(8, 16, weights(128), weights(128), weights(128))
        blocks[i] = Block(weights(8, 1), attn, weights(8, 1), ffn)
    model = Decoder(8, 16, depth, 3, 1e-5, weights(128), weights(8, 1), blocks)
    return model, count


def quantized_reference(model, *, int4=False):
    """Independently round the original matrices in place for Python inference."""
    def expand(weights, rows, cols):
        """Use ctypes for binary32 storage without reading any exporter output."""
        limit = 7 if int4 else 127
        stride = 32 if int4 else cols
        for r in range(rows):
            for col in range(0, cols, stride):
                start = r * cols + col
                block = weights[start:start + min(stride, cols - col)]
                peak = max(map(abs, block))
                scale = ctypes.c_float(peak / limit).value if peak else 1.0
                for i, value in enumerate(block):
                    code = min(limit, max(-limit, round(value / scale)))
                    weights[start + i] = code * scale

    # Follow the logical model views, independent of file offsets and padding.
    d = model.width
    expand(model.embedding, model.vocab_size, d)
    for block in model.layers[:model.layer_count]:
        a, f = block.attention, block.ffn
        k = d // a.query_heads * a.kv_heads
        for matrix in (a.wq, a.wo):
            expand(matrix, d, d)
        for matrix in (a.wk, a.wv):
            expand(matrix, k, d)
        for matrix in (f.w_gate, f.w_up):
            expand(matrix, f.intermediate, d)
        expand(f.w_down, d, f.intermediate)


def reference(model, ids):
    """Use Python arithmetic throughout, starting from the same FP32 weights."""
    width = model.width
    table = [model.embedding[i * width:(i + 1) * width] for i in range(model.vocab_size)]
    rows = [table[token] for token in ids]

    def norm(row, scale):
        """Apply the learned scale after computing the row's RMS denominator."""
        rms = math.sqrt(math.fsum(x * x for x in row) / width + model.epsilon)
        return [x * scale[j] / rms for j, x in enumerate(row)]

    # Evaluate each residual branch for the full sequence before the next one.
    for i in range(model.layer_count):
        block = model.layers[i]
        inputs = [norm(row, block.attention_norm) for row in rows]
        delta = attention.reference(block.attention, inputs)
        rows = [[x + delta[t * width + j] for j, x in enumerate(row)]
                for t, row in enumerate(rows)]
        updates = [swiglu.reference(block.ffn, norm(row, block.ffn_norm)) for row in rows]
        rows = [[x + y for x, y in zip(row, update)] for row, update in zip(rows, updates)]

    # Return raw scores in position-major order, sharing the input table.
    final = [norm(row, model.final_norm) for row in rows]
    return [attention.dot(row, embedding) for row in final for embedding in table]


class DecoderTest(ScalarTestCase):
    @classmethod
    def setUpClass(cls):
        """Bind the sizing and forward functions using native size_t capacities."""
        super().setUpClass()
        cls.size = cls.library.manti_decoder_scratch_f32
        cls.size.argtypes = [ctypes.POINTER(Decoder), ctypes.c_size_t]
        cls.size.restype = ctypes.c_size_t
        cls.forward = cls.library.manti_decoder_forward_f32
        cls.forward.argtypes = [FLOAT_PTR, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32),
                                ctypes.c_size_t, ctypes.POINTER(Decoder), FLOAT_PTR,
                                ctypes.c_size_t]
        cls.forward.restype = ctypes.c_int

    def setUp(self):
        """Poison fresh buffers so skipped writes become visible."""
        self.model, self.parameters = fixture()
        self.count = self.size(self.model, 3)
        self.scratch = attention.floats([math.nan] * self.count)

    def run_prompt(self, ids):
        """Run a valid prompt using the same workspace across calls."""
        tokens = (ctypes.c_uint32 * len(ids))(*ids)
        output = attention.floats([math.nan] * (16 * len(ids)))
        self.assertEqual(self.forward(output, len(output), tokens, len(ids), self.model,
                                      self.scratch, self.count), 0)
        return list(output)

    def test_all_logits(self):
        """Check every position, allowing for FP32 rounding across both branches."""
        self.assertEqual(self.parameters, 728)
        self.assertEqual(self.count, 3 * 3 * 8 + max(43, 32))
        ids = [1, 4, 7]
        expected = reference(self.model, ids)
        self.assertEqual(len(expected), 48)
        for i, (actual, target) in enumerate(zip(self.run_prompt(ids), expected)):
            self.assertAlmostEqual(actual, target, delta=1e-5 * (1 + abs(target)),
                                   msg=f"position {i // 16}, vocabulary ID {i % 16}")

    def test_causality_and_reuse(self):
        """Changing a future token must leave all earlier scores unchanged."""
        first = self.run_prompt([1, 4, 7])
        self.assertEqual(first[:32], self.run_prompt([1, 4]))
        changed = self.run_prompt([1, 4, 15])
        self.assertEqual(first[:32], changed[:32])
        self.assertNotEqual(first[32:], changed[32:])
        self.assertEqual(first, self.run_prompt([1, 4, 7]))

    def test_two_layers_share_workspace(self):
        """Distinct layers should compose without growing the scratch buffer."""
        self.model, _ = fixture(2)
        self.assertEqual(self.size(self.model, 3), self.count)
        ids = [0, 15, 0]
        for actual, target in zip(self.run_prompt(ids), reference(self.model, ids)):
            self.assertAlmostEqual(actual, target, delta=1e-5 * (1 + abs(target)))

    def test_invalid_inputs_preserve_logits(self):
        """Reject invalid IDs, empty or excessive context and short buffers."""
        output = attention.floats([-99] * 64)
        for ids, capacity, scratch in [([], 48, self.count), ([1, 4, 16], 48, self.count),
                                       ([1, 4, 7], 47, self.count), ([1, 4, 7], 48, self.count - 1),
                                       ([1, 4, 7, 0], 64, self.count)]:
            tokens = (ctypes.c_uint32 * len(ids))(*ids)
            self.assertEqual(self.forward(output, capacity, tokens, len(ids), self.model,
                                          self.scratch, scratch), -1)
            self.assertEqual(list(output), [-99] * 64)
        self.assertEqual(self.size(self.model, 0), 0)
        self.assertEqual(self.size(self.model, 4), 0)

    def test_invalid_configuration(self):
        """Reject mismatched layers, absent weights and overflowing byte sizes."""
        maximum = ctypes.c_size_t(-1).value
        for name, value in [('epsilon', math.nan), ('epsilon', 0), ('embedding', None),
                            ('layer_count', maximum), ('vocab_size', maximum)]:
            model, _ = fixture()
            setattr(model, name, value)
            self.assertEqual(self.size(model, 3), 0)
        self.model.context_limit = maximum
        self.assertEqual(self.size(self.model, maximum), 0)
        self.model.layers[0].ffn.width = 4
        self.assertEqual(self.size(self.model, 3), 0)


if __name__ == "__main__":
    unittest.main()
