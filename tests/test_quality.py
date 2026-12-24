"""Check Step 28 next-token alignment, stable loss and saved report arithmetic."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import check_quality as quality
from test_model import ROOT, build_runner, decoder, serialize


class QualityTest(unittest.TestCase):
    def test_loss(self):
        """Large offsets cancel. Rows must select the corresponding target column."""
        scores = [1000, 1000, -1000, -1001]
        self.assertAlmostEqual(quality.loss(scores, [1, 1], 2),
                               math.log(2) + math.log1p(math.e))
        for data, targets in [(scores[:-1], [1, 1]), (scores, [0, 2]),
                              ([math.nan, 0], [1]), ([math.inf, 1], [0]), ([], [])]:
            with self.assertRaises(ValueError):
                quality.loss(data, targets, 2)

    def test_teacher_forcing(self):
        """Compare full causal rows with independent Python prefixes of unequal lengths."""
        model, _ = decoder.fixture()
        model.context_limit = 8
        corpus = [[1, 4, 7, 3], [1, 2]]
        with tempfile.TemporaryDirectory() as temp:
            runner = build_runner(temp)
            path = Path(temp) / 'fixture.manti'
            path.write_bytes(serialize(model))
            actual = quality.evaluate(runner, path, corpus, width=16)
        expected = []
        for ids in corpus:
            total = 0
            for i in range(1, len(ids)):
                row = decoder.reference(model, ids[:i])[-16:]
                total += math.log(sum(map(math.exp, row))) - row[ids[i]]
            expected.append(total)
        for a, b in zip(actual['nll_by_story'], expected):
            self.assertAlmostEqual(a, b, delta=1e-5)
        self.assertAlmostEqual(actual['nats_per_token'], sum(expected) / 4, delta=1e-5)

    def test_evidence(self):
        """Tie the report to the exact stories, three pinned exports and token counts."""
        folder = ROOT / 'benchmarks/results'
        record = json.loads((folder / '2026-12-24_desktop_quality.json').read_text())
        data = quality.FIXTURE.read_bytes()
        self.assertEqual(quality.stories260k.digest(data), record['fixture_sha256'])
        self.assertEqual(quality.DATA_HASH, record['fixture_sha256'])
        self.assertEqual(len(set(data.splitlines())), len(record['targets_by_story']))
        self.assertEqual(sum(record['targets_by_story']), record['targets'])
        for name, source in [('FP32', '2026-12-19_desktop_stories260k'),
                             ('INT8', '2026-12-23_desktop_int8'),
                             ('INT4', '2026-12-24_desktop_int4')]:
            run = record['runs'][name]
            manifest = json.loads((folder / (source + '.json')).read_text())['manifest']
            for key in ('sha256', 'bytes'):
                self.assertEqual(run[key], manifest[key])
            self.assertEqual(record['checkpoint_sha256'], manifest['source_sha256'])
            self.assertEqual(record['tokenizer_sha256'], manifest['tokenizer_sha256'])
            self.assertEqual(len(run['nll_by_story']), len(record['targets_by_story']))
            mean = math.fsum(run['nll_by_story']) / record['targets']
            self.assertAlmostEqual(mean, run['nats_per_token'])
            self.assertAlmostEqual(math.exp(mean), run['perplexity'])
            self.assertAlmostEqual(mean - record['runs']['FP32']['nats_per_token'],
                                   run['delta_nats'])


if __name__ == '__main__':
    unittest.main()
