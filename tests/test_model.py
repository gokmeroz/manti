"""Build a temporary native reader and compare serialized fixtures with Python."""

import os
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile
import unittest
import zlib

import test_decoder as decoder
import test_greedy as greedy
from scalar_support import ROOT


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
