"""Compare native text and failure behavior with Python using local vocabularies."""

import hashlib
import json
import struct
import subprocess
import tempfile
import unittest

from scalar_support import ROOT
from test_model import build_runner
from test_vocab import fixture


def reference(data, ids):
    """Parse marker spellings from disk and let Python validate joined UTF-8."""
    pieces = []
    offset = 4
    for _ in range(512):
        size = struct.unpack_from('<I', data, offset + 4)[0]
        offset += 8
        pieces.append(data[offset:offset + size])
        offset += size

    # Only an ordinary first piece can carry the tokenizer's dummy space.
    tokens = ids[:ids.index(2)] if 2 in ids else ids
    bos = tokens[:1] == [1]
    chunks = []
    for token in tokens[int(bos):]:
        if token == 1 or token >= len(pieces):
            raise ValueError('invalid ID or misplaced BOS')
        piece = pieces[token]
        if 3 <= token <= 258:
            piece = bytes.fromhex(piece[3:5].decode('ascii'))
        elif bos and not chunks:
            piece = piece.removeprefix(b' ')
        chunks.append(piece)
    return b''.join(chunks).decode('utf-8')


class DetokenizeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Compile once in a temporary folder, optionally under sanitizers."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.runner = build_runner(folder.name, 'tests/detokenize_runner.c')

    def check_ids(self, ids, data=None):
        """Compare exact bytes or require a clean, specific error with no output."""
        if data is None:
            data = fixture()
        expected = b''
        try:
            expected = reference(data, ids).encode()
            status = 0
        except UnicodeDecodeError:
            status = 2
        except ValueError:
            status = 1
        result = subprocess.run([self.runner, str(len(data)), *map(str, ids)],
                                input=data, capture_output=True)
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertEqual(result.stderr, b'')
        self.assertEqual(result.stdout, expected)
        return result.stdout

    def test_controls(self):
        """EOS ends the sequence even if the unused tail contains invalid IDs."""
        for ids in ([], [1], [2], [1, 2], [0], [1, 0, 259, 2, 512],
                    [1, 1], [259, 1], [259, 512], [2**32 - 1]):
            with self.subTest(ids=ids):
                self.check_ids(ids)

    def test_spaces(self):
        """Remove exactly one dummy space and keep literal fallback spaces."""
        data = fixture().replace(b' 259', b'  ab')
        self.assertEqual(self.check_ids([1, 259, 260], data), b' ab 260')
        self.assertEqual(self.check_ids([259], data), b'  ab')
        self.assertEqual(self.check_ids([1, 35, 259], data), b'   ab')

    def test_byte_spans(self):
        """Cover embedded NUL, raw UTF-8 pieces and all UTF-8 width boundaries."""
        text = '\0\n\x7f\x80\u07ff\u0800\ud7ff\ue000\uffff\U00010000\U0010ffff'
        self.check_ids([511] + [3 + byte for byte in text.encode()] + [0])
        self.check_ids([510] * 512)

    def test_invalid_utf8(self):
        """Reject bad continuations, overlong forms, surrogates and cutoffs."""
        for raw in ('80', 'c0 80', 'e0 9f bf', 'ed a0 80', 'f0 8f bf bf',
                    'f4 90 80 80', 'ff', 'c4 41', 'f0 90 80'):
            with self.subTest(raw=raw):
                self.check_ids([259] + [3 + b for b in bytes.fromhex(raw)])
        self.check_ids([199, 2, 180])
        self.check_ids([510], fixture().replace(b'abcdefg', b'abcdef\xff'))

    def test_pinned_vocabulary(self):
        """Replay both recorded greedy sequences with the verified vocabulary."""
        path = ROOT / 'models/stories260K/tok512.bin'
        if not path.exists():
            self.skipTest('See docs/desktop-model.md for the optional baseline')
        data = path.read_bytes()
        record = ROOT / 'benchmarks/results/2026-12-19_desktop_stories260k.json'
        baseline = json.loads(record.read_text())
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         baseline['manifest']['tokenizer_sha256'])
        outputs = [self.check_ids(run['c_ids'], data) for run in baseline['runs']]
        self.assertEqual(outputs[0], b'Once upon a time')


if __name__ == '__main__':
    unittest.main()
