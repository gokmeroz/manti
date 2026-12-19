"""Check native vocabulary lookup against Python bytes and reject malformed files."""

import hashlib
import json
import struct
import subprocess
import tempfile
import unittest

from scalar_support import ROOT
from test_model import build_runner


def fixture():
    """Include control pieces, byte fallback, leading spaces and UTF-8."""
    pieces = [b'<unk>', b'\n<s>\n', b'\n</s>\n']
    pieces += [f'<0x{i:02X}>'.encode() for i in range(256)]
    pieces += [f' {i}'.encode() for i in range(259, 510)]
    pieces += [b'abcdefg', 'ı'.encode()]
    return struct.pack('<I', 7) + b''.join(
        struct.pack('<fi', -i / 2, len(p)) + p for i, p in enumerate(pieces))


def reference(data):
    """Independently parse a valid file and preserve exact lengths and bytes."""
    output = bytearray()
    pos = 4
    for _ in range(512):
        _, length = struct.unpack_from('<fi', data, pos)
        pos += 8
        output.append(length)
        output.extend(data[pos:pos + length])
        pos += length
    if pos != len(data):
        raise ValueError('unexpected input length')
    return bytes(output)


class VocabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Reuse the host compiler flags and optional ASan/UBSan setup."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.runner = build_runner(folder.name, 'tests/vocab_runner.c')

    def check_file(self, data, valid=False, count=512, size=None):
        """Reject crashes, sanitizer findings and partially published output."""
        result = subprocess.run([self.runner, str(len(data) if size is None else size),
                                 str(count)], input=data, capture_output=True)
        self.assertEqual(result.returncode, 0 if valid else 2, result.stderr)
        self.assertEqual(result.stderr, b'')
        self.assertEqual(result.stdout, reference(data) if valid else b'')

    def test_fixture(self):
        """Compare all 512 synthetic entries, including IDs 0 and 511."""
        self.check_file(fixture(), valid=True)

    def test_pinned_vocabulary(self):
        """Run the external comparison when the ignored baseline is available."""
        path = ROOT / 'models/stories260K/tok512.bin'
        if not path.exists():
            self.skipTest('See docs/desktop-model.md for the optional baseline')
        record = ROOT / 'benchmarks/results/2026-12-19_desktop_stories260k.json'
        expected = json.loads(record.read_text())['manifest']['tokenizer_sha256']
        data = path.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
        self.check_file(data, valid=True)

    def test_bounds(self):
        """Test size caps, short reads, incomplete entries and extra bytes."""
        data = fixture()
        for end in (0, 3, 4, -10, -9, -1):
            self.check_file(data[:end])
        self.check_file(data[:-1], size=len(data))
        self.check_file(data + b'x')
        self.check_file(data, count=511)
        self.check_file(data, size=2**64 - 1)

    def test_fields(self):
        """Reject invalid limits, nonfinite scores and corrupt late lengths."""
        data = fixture()
        for offset, value in [(0, 0), (0, 8), (4, 0x7fc00000), (4, 0xff800000),
                              (-6, 0), (-6, 8), (-6, 0xffffffff), (-6, 3)]:
            changed = bytearray(data)
            struct.pack_into('<I', changed, offset, value)
            self.check_file(changed)

    def test_reserved_ids(self):
        """Wrong special IDs or fallback mappings would change decoded text."""
        data = fixture()
        for original, changed in [(b'<unk>', b'<bad>'), (b'<s>', b'<x>'),
                                  (b'</s>', b'</x>'), (b'<0xFF>', b'<0x00>'),
                                  (b'abcdefg', b'abc\0efg')]:
            self.check_file(data.replace(original, changed))


if __name__ == '__main__':
    unittest.main()
