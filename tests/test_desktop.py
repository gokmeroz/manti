"""Run the desktop app offline and verify its display and PSP reference data."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import zlib

import check_stories
import test_decoder
import test_detokenize
import test_greedy
import test_model
import test_vocab
from scalar_support import ROOT


def zero_model(context=8):
    """Build a one-layer tied model with 512 rows. All scores tie at zero."""
    # Width, head width and FFN width are two. Each of seven matrices has
    # four entries. Two layer scales and one final scale need six entries.
    payload = bytes(4 * (512 * 2 + 7 * 4 + 6))
    header = struct.pack('<4s14I', b'MNTI', 1, 1, 1, 2, 2, 1, 1, 1,
                         512, context, 64, len(payload), 0, 0)
    return header + struct.pack('<I', zlib.crc32(header + payload)) + payload


class DesktopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Build the real entry point with the same sanitizer option as the loader."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.app = test_model.build_runner(folder.name, 'apps/manti-desktop/main.c')
        cls.folder = Path(folder.name)

    def invoke(self, *args, error=None):
        """Require clean diagnostics and keep stdout separate from errors."""
        result = subprocess.run([self.app, *args], capture_output=True)
        if error:
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(error, result.stderr)
            self.assertEqual(result.stdout, b'')
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, b'')
        return result.stdout

    def test_synthetic(self):
        """Check the complete path without downloading any third-party files."""
        model, vocab = self.folder / 'zero', self.folder / 'vocab'
        model.write_bytes(zero_model())
        vocab.write_bytes(test_vocab.fixture())
        output = json.loads(self.invoke('--json', model, vocab))
        self.assertEqual(len(output['runs']), 2)
        for run, prompt in zip(output['runs'], ([1], [1, 4, 7])):
            self.assertEqual(run['prompt'], prompt)
            self.assertEqual(run['ids'], prompt + [0] * 4)
            self.assertEqual(run['logits'], [0] * (512 * len(prompt)))
            text = test_detokenize.reference(vocab.read_bytes(), run['ids']).encode()
            self.assertEqual(run['text_hex'], text.hex())
            self.assertEqual(run['byte_count'], len(text))
        self.assertEqual(self.invoke(model, vocab),
                         b'[1] -> <unk><unk><unk><unk>\n'
                         b'[1, 4, 7] -> \\x01\\x04<unk><unk><unk><unk>\n')

    def test_errors(self):
        """Exercise failures before and after each owner acquires memory."""
        model, vocab = self.folder / 'bad', self.folder / 'pieces'
        self.invoke('--json', model, error=b'Usage')
        self.invoke(model, vocab, error=b'Cannot load model')
        model.write_bytes(zero_model()[:-1])
        self.invoke(model, vocab, error=b'Cannot load model')
        model.write_bytes(zero_model())
        self.invoke(model, vocab, error=b'Cannot load vocabulary')
        vocab.write_bytes(test_vocab.fixture()[:-1])
        self.invoke(model, vocab, error=b'Cannot load vocabulary')
        vocab.write_bytes(test_vocab.fixture())
        model.write_bytes(zero_model(context=6))
        self.invoke(model, vocab, error=b'Insufficient context')

    def test_pinned_reference(self):
        """Compare saved and live results against the original weights in Python."""
        folder = ROOT / 'models/stories260K'
        source = folder / 'stories260K.bin'
        model, vocab = folder / 'stories260K.manti', folder / 'tok512.bin'
        if not all(path.exists() for path in (source, model, vocab)):
            self.skipTest('Prepare the optional files in docs/desktop-model.md')
        results = ROOT / 'benchmarks/results'
        baseline = json.loads((results / '2026-12-19_desktop_stories260k.json').read_text())
        for path, key in [(source, 'source_sha256'), (model, 'sha256'),
                          (vocab, 'tokenizer_sha256')]:
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             baseline['manifest'][key])

        # Derive the expected sequence and text independently of the saved JSON.
        original = check_stories.original(source.read_bytes())
        saved = json.loads((results / '2026-12-19_desktop_prompts.json').read_text())
        live = json.loads(self.invoke('--json', model, vocab))
        for record in (live, saved):
            self.assertEqual(record['eos'], 2)
            self.assertEqual(record['max_new_tokens'], 4)
            self.assertEqual([r['prompt'] for r in record['runs']], [[1], [1, 4, 7]])
        for current, stored in zip(live['runs'], saved['runs']):
            prompt = current['prompt']
            expected = test_decoder.reference(original, prompt)
            ids = test_greedy.reference(original, prompt, 4, 2)
            text = test_detokenize.reference(vocab.read_bytes(), ids).encode()
            for run in (current, stored):
                self.assertEqual(run['ids'], ids)
                self.assertEqual(run['text_hex'], text.hex())
                self.assertEqual(run['byte_count'], len(text))
                self.assertEqual(len(run['logits']), len(expected))
                for score, ref in zip(run['logits'], expected):
                    self.assertAlmostEqual(score, ref, delta=1e-5 * (1 + abs(ref)))
        self.assertEqual(self.invoke(model, vocab),
                         b'[1] -> Once upon a time\n[1, 4, 7] -> \\x01\\x04s, there was\n')


if __name__ == '__main__':
    unittest.main()
