"""Check ADR 0003 packing and compare native rows and projections with Python."""

import ctypes
import math
import struct
import subprocess
import tempfile
import unittest

from test_model import build_runner, stories260k


class Int4Test(unittest.TestCase):
    def test_codes(self):
        """Pin both signed endpoints, ties, low-first packing and odd padding."""
        scale, codes = stories260k.block_i4([-7, 7, -1.5, 2.5, -0.5, -3.5, -1])
        self.assertEqual(scale, 1)
        self.assertEqual(codes, bytes.fromhex('79 2e c0 0f') + bytes(12))
        self.assertEqual(stories260k.block_i4([0] * 32), (1, bytes(16)))
        for sign in (-1, 1):
            self.assertEqual(stories260k.encode_i4(sign * 100, 0.5), sign * 7)

    def test_invalid(self):
        """Reject nonfinite input, scale underflow and impossible block sizes."""
        for values in ([], [1] * 33, [math.inf], [-math.inf], [math.nan], [2**-149]):
            with self.assertRaises(ValueError):
                stories260k.block_i4(values)
        for scale in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                stories260k.encode_i4(1, scale)

    def test_projection(self):
        """Check 105 weights exactly and three sums against high precision."""
        rows = [[i % 15 - 7 for i in range(32)] + [-70, 10, 70],
                [0] * 32 + [-0.25] * 3,
                [i / 8 for i in range(32)] + [1, 0, -2]]
        blocks = [part for row in rows for part in (row[:32], row[32:])]
        scales, packed = zip(*(stories260k.block_i4(b) for b in blocks))
        data = struct.pack('=6f', *scales) + b''.join(packed)
        with tempfile.TemporaryDirectory() as folder:
            runner = build_runner(folder, 'tests/int4_runner.c')
            lines = subprocess.check_output([runner], input=data).decode().splitlines()
        self.assertEqual(len(lines), 36)
        results = [list(map(float.fromhex, line.split())) for line in lines]
        self.assertTrue(all(len(line) == 3 for line in results))

        # Compute the expected values from the source without unpacking any bytes.
        for r, row in enumerate(rows):
            weights = []
            for block in (row[:32], row[32:]):
                scale = ctypes.c_float(max(map(abs, block)) / 7).value or 1
                weights.extend(ctypes.c_float(round(v / scale) * scale).value for v in block)
            self.assertEqual([column[r] for column in results[:-1]], weights)
            terms = [w * (i % 7 - 3) / 8 for i, w in enumerate(weights)]
            self.assertAlmostEqual(results[-1][r], math.fsum(terms),
                                   delta=36 * 2**-24 * math.fsum(map(abs, terms)))


if __name__ == '__main__':
    unittest.main()
