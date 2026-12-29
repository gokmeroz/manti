"""Compare C distributions and random sequences with independent Python math."""
from itertools import accumulate
from math import exp, fsum
from struct import pack, unpack
import subprocess
import tempfile
import unittest

from test_model import build_runner


def f32(value):
    """Match API input precision before doing the reference math in double."""
    return unpack('f', pack('f', value))[0]


def reference(seed, temperature, k, p, scores):
    """Stable sort by score, truncate normalized probabilities and invert the CDF."""
    scores = list(map(f32, scores))
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k or None]
    probs = [0.] * len(scores)
    if temperature == 0:
        probs[order[0]] = 1.
        return probs, [order[0]] * 32, seed

    weights = [exp((scores[i] - max(scores)) / f32(temperature)) for i in order]
    if p < 1:
        cdf = accumulate(w / fsum(weights) for w in weights)
        weights = weights[:next(i + 1 for i, x in enumerate(cdf) if x >= f32(p))]
    for i, weight in zip(order, weights):
        probs[i] = weight / fsum(weights)

    # Compute each Mulberry32 input directly from its draw number. Python
    # integers need explicit reduction after arithmetic that wraps in C.
    modulus = 2**32
    ids = []
    for step in range(1, 33):
        state = (seed + step * 0x6d2b79f5) % modulus
        a = ((state ^ (state >> 15)) * (state | 1)) % modulus
        b = a ^ ((a + (a ^ (a >> 7)) * (a | 61)) % modulus)
        draw = (b ^ (b >> 14)) / modulus
        ids.append(next(i for i, x in zip(order, accumulate(probs[j] for j in order))
                        if x > draw))
    return probs, ids, state


class SamplingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Build a standalone executable with the suite's sanitizer flags."""
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.runner = build_runner(directory.name, 'tests/sampling_runner.c')

    def native(self, seed, temp, k, p, row):
        """Run the native sampler with one explicit set of inputs."""
        return subprocess.check_output([self.runner, *map(str, (seed, temp, k, p, *row))],
                                       text=True)

    def test_reference(self):
        """Exercise isolated filters, ties, exact cutoffs and extreme logits."""
        row = [0, 2, 2, -1, 1, -10]
        for seed in (0, 41, 2**32 - 1):
            for options in [(0, 0, 1, row), (1, 0, 1, row), (2, 3, 1, row),
                            (1, 0, .6, row), (.8, 4, .9, row), (1, 1, 1, row),
                            (1, 4, .5, [0]*4), (1, 0, .01, row),
                            (1e-30, 0, 1, [-3e38, 3e38]), (1, 1, 1, [-7])]:
                with self.subTest(seed=seed, options=options):
                    expected, ids, state = reference(seed, *options)
                    output = self.native(seed, *options)
                    self.assertEqual(output, self.native(seed, *options))
                    probs, actual, final = output.splitlines()
                    self.assertEqual(int(final), state)
                    self.assertEqual(list(map(int, actual.split())), ids)
                    for x, y in zip(map(float, probs.split()), expected, strict=True):
                        self.assertAlmostEqual(x, y, places=13)

    def test_reject(self):
        """Invalid filters and nonfinite losing scores must also fail in greedy mode."""
        for temp, k, p, row in [(-1, 0, 1, [1]), ('inf', 0, 1, [1]), ('nan', 0, 1, [1]),
                                (0, 2, 1, [1]), (1, 0, 0, [1]), (1, 0, 1.1, [1]),
                                (0, 0, 'nan', [1]), (1, 1, 1, [1, '-inf']),
                                (1, 0, 1, [1, 'nan']), (0, 0, 1, [1, 'inf'])]:
            self.assertEqual(self.native(42, temp, k, p, row), 'invalid\n')


if __name__ == '__main__':
    unittest.main()
