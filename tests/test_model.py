"""Build a temporary native reader and compare serialized fixtures with Python."""

import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import test_decoder as decoder
import test_greedy as greedy
from scalar_support import ROOT

sys.path.insert(0, str(ROOT / 'tools'))
import stories260k


def serialize(model):
    """Construct the wire image independently from the C loader and exporter."""
    layers = model.layers[:model.layer_count]
    payload = bytearray()

    def append(pointer, count):
        """Write one row-major tensor without host alignment or padding."""
        payload.extend(struct.pack(f"<{count}f", *pointer[:count]))

    # The fixture uses width 8, KV width 4, FFN width 16 and a tied 16-row table.
    append(model.embedding, 128)
    for layer in layers:
        append(layer.attention_norm, 8)
    for name, count in [('wq', 64), ('wk', 32), ('wv', 32), ('wo', 64)]:
        for layer in layers:
            append(getattr(layer.attention, name), count)
    for layer in layers:
        append(layer.ffn_norm, 8)
    for name in ['w_gate', 'w_down', 'w_up']:
        for layer in layers:
            append(getattr(layer.ffn, name), 128)
    append(model.final_norm, 8)
    header = struct.pack('<4s14I', b'MNTI', 1, 1, 1, 8, 16, len(layers), 2, 1,
                         16, model.context_limit, 64, len(payload), 0, 0)
    return header + struct.pack('<I', zlib.crc32(header + payload)) + payload


def replace_word(data, offset, value):
    """Keep the CRC valid so structural tests cannot pass on checksum alone."""
    changed = bytearray(data)
    struct.pack_into('<I', changed, offset, value)
    struct.pack_into('<I', changed, 60, zlib.crc32(changed[:60] + changed[64:]))
    return changed


def build_runner(directory, source="tests/model_runner.c", extra_args=()):
    """Build a standalone process so sanitizers can initialize before C runs."""
    runner = Path(directory) / 'runner'
    flags = ['-std=c99', '-Wall', '-Wextra', '-Werror', '-pedantic', '-ffp-contract=off']
    if os.getenv('MANTI_SANITIZE'):
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                  '-fno-omit-frame-pointer', '-g']
    sources = sorted((ROOT / 'runtime/kernels/scalar').glob('*.c'))
    sources += sorted((ROOT / 'runtime/src').glob('*.c'))
    subprocess.run([*shlex.split(os.getenv('CC', 'cc')), *flags, '-Iruntime/include',
                    source, *extra_args, *sources, '-lm', '-o', runner],
                   cwd=ROOT, check=True)
    return runner


def run_model(runner, path, prompt, eos):
    """Return the native score matrix and the complete greedy sequence."""
    output = subprocess.check_output([runner, path, str(eos), *map(str, prompt)], text=True)
    scores, ids = output.splitlines()
    return list(map(float, scores.split())), list(map(int, ids.split()))


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Keep the executable and all mutated artifacts outside the checkout."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.runner = build_runner(folder.name)
        cls.path = Path(folder.name) / 'test.manti'
        cls.data = serialize(decoder.fixture()[0])

    def reject(self, data, short=False):
        """Require a clean loader rejection. Crashes and sanitizer errors fail."""
        self.path.write_bytes(data)
        env = os.environ.copy()
        if short:
            env['MANTI_TEST_SHORT'] = '1'
        result = subprocess.run([self.runner, self.path, '15', '1'], env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stderr, '')

    def test_parity(self):
        """A second layer catches group offsets that coincide at depth one."""
        for depth in (1, 2):
            model, count = decoder.fixture(depth)
            model.context_limit = 8
            data = serialize(model)
            self.assertEqual(len(data), 64 + 4 * count)
            self.path.write_bytes(data)
            for prompt in greedy.PROMPTS:
                actual, ids = run_model(self.runner, self.path, prompt, 15)
                expected = decoder.reference(model, prompt)
                self.assertEqual(len(actual), len(expected))
                for score, ref in zip(actual, expected):
                    self.assertAlmostEqual(score, ref, delta=1e-5 * (1 + abs(ref)))
                self.assertEqual(ids, greedy.reference(model, prompt, 4, 15))

    def test_int8_parity(self):
        self.check_quantized(False)

    def test_int4_parity(self):
        self.check_quantized(True)

    def check_quantized(self, int4):
        """Exercise the exporter, loader and decoder without optional assets."""
        model, _ = decoder.fixture(2)
        model.context_limit = 8
        shape = (8, 16, 2, 2, 1, 16, 8)
        payload = stories260k.quantize(serialize(model)[64:], shape, int4=int4)
        self.path.write_bytes(stories260k.pack(payload, int8=not int4, shape=shape, int4=int4))
        decoder.quantized_reference(model, int4=int4)
        for prompt in greedy.PROMPTS:
            actual, ids = run_model(self.runner, self.path, prompt, 15)
            expected = decoder.reference(model, prompt)
            self.assertEqual(len(actual), len(expected))
            for score, ref in zip(actual, expected):
                self.assertAlmostEqual(score, ref, delta=1e-5 * (1 + abs(ref)))
            self.assertEqual(ids, greedy.reference(model, prompt, 4, 15))

    def test_int8_validation(self):
        """Use a padded 3-by-2 embedding and odd FFN width to test alignment."""
        shape = (2, 3, 1, 1, 1, 3, 8)
        # Six embedding values, six norms, four 2x2 and three 2x3 matrices.
        source = struct.pack('<46f', *([1.0] * 46))
        payload = stories260k.quantize(source, shape)
        data = stories260k.pack(payload, int8=True, shape=shape)
        self.path.write_bytes(data)
        scores, ids = run_model(self.runner, self.path, [1], 2)
        self.assertEqual(len(scores), 3)
        self.assertEqual(ids, [1, 0, 0, 0, 0])

        # Recompute checksums to isolate shape, scale, code and padding errors.
        for offset, value in [(4, 1), (12, 1), (16, 0), (20, 0xffffffff),
                              (28, 2), (32, 3), (44, 68), (48, len(payload) - 4),
                              (52, 1), (76, 0x80808080), (80, 0x017f7f7f),
                              (84, 0x7fc00000), (len(data) - 4, 0x7f800000)]:
            with self.subTest(offset=offset):
                self.reject(replace_word(data, offset, value))
        # The last finite scale overflows when multiplied by code 127.
        for bits in (0, 0xbf800000, 0x7fc00000, 0x7f800000, 0x7f7fffff):
            self.reject(replace_word(data, 68, bits))
        self.reject(data[:-1])
        self.reject(data[:-1], short=True)
        self.reject(data + b'x')
        self.reject(data[:60] + bytes([data[60] ^ 1]) + data[61:])

    def test_int4_validation(self):
        """Exercise both nibble positions and odd down rows with valid CRCs."""
        shape = (2, 3, 1, 1, 1, 3, 8)
        payload = stories260k.quantize(struct.pack('<46f', *([1.0] * 46)), shape, int4=True)
        data = stories260k.pack(payload, shape=shape, int4=True)
        self.path.write_bytes(data)
        scores, ids = run_model(self.runner, self.path, [1], 2)
        self.assertEqual(len(scores), 3)
        self.assertEqual(ids, [1, 0, 0, 0, 0])

        # Three embedding scales precede 48 bytes of codes. The down matrix
        # starts at 360 and its first row ends halfway through byte 369.
        self.assertEqual(data[368:370], bytes.fromhex('77 07'))
        for offset, word in [(4, 2), (12, 1), (48, len(payload) - 1),
                             (76, 0x78), (76, 0x87), (76, 0x177),
                             (368, 0x1777), (380, 0x01000000),
                             (len(data) - 4, 0x7fc00000)]:
            with self.subTest(offset=offset, word=word):
                self.reject(replace_word(data, offset, word))
        for bits in (0, 0xbf800000, 0x7fc00000, 0x7f800000, 0x7f7fffff):
            self.reject(replace_word(data, 72, bits))
        for end in (67, 77, 369, -1):
            self.reject(data[:end])
        self.reject(data[:-1], short=True)
        self.reject(data + b'x')
        self.reject(data[:60] + bytes([data[60] ^ 1]) + data[61:])

    def test_lengths(self):
        """Exercise both size mismatch and an I/O failure after allocation."""
        for end in (0, 4, 63, 64, 65, -1):
            self.reject(self.data[:end])
        self.reject(self.data + b'x')
        self.reject(self.data[:-1], short=True)

    def test_header(self):
        """Reject invalid architecture, grouping and unsafe 32-bit dimensions."""
        for offset in range(0, 60, 4):
            with self.subTest(offset=offset):
                self.reject(replace_word(self.data, offset, 0xffffffff))
        for offset, value in [(16, 0), (20, 17), (28, 0), (28, 3), (28, 8),
                              (32, 0), (32, 3), (40, 0), (44, 60), (48, 4)]:
            self.reject(replace_word(self.data, offset, value))

    def test_integrity(self):
        """Reject stale checksums and nonfinite weights with correct checksums."""
        self.reject(self.data[:-1] + bytes([self.data[-1] ^ 1]))
        for bits in (0x7fc00000, 0x7f800000, 0xff800000):
            self.reject(replace_word(self.data, 64, bits))


if __name__ == '__main__':
    unittest.main()
