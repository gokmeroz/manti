"""Check the Python quantizer against hand-calculated boundaries and saved data."""

import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import int8_reference as ref


class ReferenceTest(unittest.TestCase):
    def test_rows(self):
        self.assertEqual(ref.quantize_row([0, 0]), (1, [0, 0]))
        self.assertEqual(ref.quantize_row([-254] * 3), (2, [-127] * 3))
        self.assertEqual(ref.quantize_row([-63.5, 1, 63.5]), (0.5, [-127, 2, 127]))

    def test_rounding_and_saturation(self):
        # Adjacent FP32 values on either side of a tie must round differently.
        values = [0.5 - 2**-25, 0.5, 0.5 + 2**-24, 1.5, 2.5, 128, 500]
        for sign in (-1, 1):
            self.assertEqual([ref.encode(sign * x, 1) for x in values],
                             [0, 0, sign, 2 * sign, 2 * sign, 127 * sign, 127 * sign])

    def test_invalid_data(self):
        for x in (math.nan, math.inf, -math.inf, 1e40):
            with self.assertRaises(ValueError):
                ref.quantize_row([1, x])
        for scale in (0, -1, 1e-50, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                ref.encode(1, scale)
        # The smallest nonzero FP32 weight would yield a zero scale.
        for row in ([], [2**-149]):
            with self.assertRaises(ValueError):
                ref.quantize_row(row)

    def test_saved_fixture(self):
        path = ROOT / "tests/fixtures/int8.json"
        self.assertEqual(json.loads(path.read_text()), ref.fixture())
