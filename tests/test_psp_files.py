"""Test the PSP loader, workspace and fixed prompts with local assets and simulated I/O failures."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

from scalar_support import ROOT
from test_model import build_runner, stories260k

sys.path.insert(0, str(ROOT))
from tools.export_merges import merges


def fixture(repeat_id=None, last_ids=(1, 7)):
    """Build a fixed-size synthetic model. Default scores tie at zero.

    With repeat_id, any prompt that ends in one of last_ids produces that
    token at every step.
    """
    payload = bytearray(260032 * 4)
    if repeat_id is not None:
        # Zero attention and FFN preserve the prompt embedding. Make the
        # target row win the tied output projection at every generation step.
        for token in (*last_ids, repeat_id):
            struct.pack_into('<f', payload, token * 64 * 4, 2 if token == repeat_id else 1)
        struct.pack_into('<f', payload, len(payload) - 64 * 4, 1)  # Final RMSNorm.
    header = struct.pack('<4s14I', b'MNTI', 1, 1, 1, 64, 172, 5, 8, 4,
                         512, 512, 64, len(payload), 0, 0)
    model = header + struct.pack('<I', zlib.crc32(header + payload)) + payload
    pieces = [b'<unk>', b'\n<s>\n', b'\n</s>\n']
    pieces += [f'<0x{i:02X}>'.encode() for i in range(256)]
    # Fill the remaining 575 bytes with 253 short pieces.
    pieces += [b'abc'] * 69 + [b'ab'] * 184
    vocab = struct.pack('<I', 7) + b''.join(
        struct.pack('<fi', 0, len(piece)) + piece for piece in pieces)
    return model, vocab


class PSPFilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Use the real loader and simulate SDK calls and workspace failures."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.runner = build_runner(folder.name, 'tests/psp_files_runner.c',
                                  ['-Itests/psp_stubs', '-Iapps/manti-psp',
                                   'apps/manti-psp/bench.c',
                                   'apps/manti-psp/timing.c', 'apps/manti-psp/parity.c',
                                   'apps/manti-psp/files.c', 'apps/manti-psp/ram.c',
                                   'apps/manti-psp/generate.c'])

    def setUp(self):
        """Reset both assets before each test."""
        self.model, self.vocab = self.folder / 'model', self.folder / 'vocab'
        model, vocab = fixture()
        self.model.write_bytes(model)
        self.vocab.write_bytes(vocab)

    def check_load(self, fault='none', error=None):
        """Check the status and diagnostics. Sanitizer reports must fail the test."""
        args = [self.runner, self.model, self.vocab, fault]
        if fault in ('benchmark', 'bad8', 'bad4'):
            # CI has no pretrained files. Quantize the same synthetic weights.
            quant = getattr(self, 'quant', None)
            if quant is None:
                quant = self.folder / 'int8'
                payload = stories260k.quantize(self.model.read_bytes()[64:], stories260k.SHAPE)
                quant.write_bytes(stories260k.pack(payload, int8=True))
            small = getattr(self, 'small', None)
            if small is None:
                small = self.folder / 'int4'
                payload = stories260k.quantize(self.model.read_bytes()[64:], stories260k.SHAPE,
                                               int4=True)
                small.write_bytes(stories260k.pack(payload, int4=True))
            args.extend([quant, small])
        result = subprocess.run(args,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if error else 0, result.stderr + result.stdout)
        self.assertEqual(result.stderr, '')
        if error:
            self.assertIn(error, result.stdout)
        else:
            self.assertIn('Loaded 1040192 bytes', result.stdout)
            self.assertIn('Loaded 6227 bytes', result.stdout)
        return result.stdout

    def test_story_rejects_old_assets(self):
        """The original deployment cannot silently substitute for Mantı."""
        self.check_load('story', 'Problem 2 manti-int8.manti')

    def test_story_assets(self):
        """Exercise short reads, progress and MP01 failure after model allocation."""
        folder = ROOT / 'models/manti-v0.1'
        self.model = folder / 'manti-int8.manti'
        table = folder / 'manti.pieces'
        if not self.model.exists() or not table.exists():
            self.skipTest('Prepare the optional files in docs/step35.md')
        # The third file can fail after both larger owners are resident.
        args = [self.runner, self.model, table, 'story']
        missing = subprocess.run(args, capture_output=True)
        self.assertEqual(missing.returncode, 2)
        self.assertIn(b'Problem 1 manti.merges', missing.stdout)
        path = self.folder / 'merges'
        for data, problem in [(b'bad', 2), (bytes(23544), 4), (merges(), 0)]:
            path.write_bytes(data)
            result = subprocess.run([*args, path], capture_output=True)
            self.assertEqual((result.returncode, result.stderr), (2 if problem else 0, b''), result.stdout)
            if problem:
                self.assertIn(f'Problem {problem} manti.merges'.encode(), result.stdout)
        self.check_load('story', 'Problem 2 manti.pieces')
        self.vocab.write_bytes(bytes(25408))
        self.check_load('story', 'Problem 4 manti.pieces')

    def test_reference_source(self):
        """The compiled comparison table must reproduce the pinned desktop file."""
        generated = subprocess.check_output([sys.executable, '-B', ROOT / 'tools/psp_reference.py'])
        self.assertEqual(generated, (ROOT / 'apps/manti-psp/reference.inc').read_bytes())

    def test_score_comparison(self):
        """Change a nonwinning score at row boundaries and test ID parity separately."""
        record = ROOT / 'benchmarks/results/2026-12-19_desktop_prompts.json'
        run = json.loads(record.read_text())['runs'][1]
        ids = run['ids'][3:]
        scores = run['logits']

        def check(values, tokens, passes):
            """Pass raw floats directly to the C checker without a model file."""
            data = struct.pack(f'=4I{len(values)}f', *tokens, *values)
            result = subprocess.run([self.runner, self.model, self.vocab, 'scores'],
                                    input=data, capture_output=True)
            self.assertEqual(result.stderr, b'')
            self.assertEqual(result.returncode, 0 if passes else 2, result.stdout)
            return result.stdout

        self.assertIn(b'1536/1536 logits OK', check(scores, ids, True))
        check(scores[:-1], ids, False)
        self.assertIn(b'IDs FAIL', check(scores, ids[:-1] + [0], False))
        for i in (0, 511, 512, 1023, 1024, 1535):
            limit = 1e-5 * (1 + abs(scores[i]))
            for scale in (0.9, 1.1, float('nan'), float('inf'), -float('inf')):
                values = scores.copy()
                values[i] += scale * limit
                output = check(values, ids, scale < 1 and scale > 0)
                self.assertIn(f'row {i // 512} token {i % 512}'.encode(), output)

    def test_wrong_precision(self):
        """Identical IDs must not hide use of the other model's scores."""
        for filename, mode in [('2026-12-19_desktop_prompts.json', 'scores'),
                               ('2026-12-23_desktop_int8_prompts.json', 'scores8'),
                               ('2026-12-24_desktop_int4_prompts.json', 'scores4')]:
            run = json.loads((ROOT / 'benchmarks/results' / filename).read_text())['runs'][1]
            data = struct.pack('=4I1536f', *run['ids'][3:], *run['logits'])
            for checker in ('scores', 'scores8', 'scores4'):
                result = subprocess.run([self.runner, self.model, self.vocab, checker],
                                        input=data, capture_output=True)
                self.assertEqual(result.stderr, b'')
                self.assertEqual(result.returncode, 0 if checker == mode else 2)

    def test_invalid_int8(self):
        """A wrong or corrupt second file must stop without another load."""
        self.quant = self.folder / 'bad8'
        for data, message in [(self.model.read_bytes(), 'expected 276256 bytes'),
                              (bytes(276256), 'File load: FAIL')]:
            self.quant.write_bytes(data)
            output = self.check_load('bad8')
            last = output.split('--- page ---')[-1]
            self.assertIn('stories260K-int8.manti', last)
            self.assertIn(message, last)
            self.assertIn('No timing summary', last)
            self.assertNotIn('tok/s', last)

    def test_invalid_int4(self):
        """Stop on wrong length or a corrupt third file without a fallback."""
        self.small = self.folder / 'bad4'
        for data, message in [(bytes(168959), 'expected 168960 bytes'),
                              (bytes(168960), 'File load: FAIL')]:
            self.small.write_bytes(data)
            last = self.check_load('bad4').split('--- page ---')[-1]
            self.assertIn('stories260K-int4.manti', last)
            self.assertIn(message, last)
            self.assertIn('No timing summary', last)
            self.assertNotIn('tok/s', last)

    def test_clock_change(self):
        """Reject a changed end clock without publishing a comparison."""
        output = self.check_load('clock')
        self.assertIn('Expected 222/111 MHz', output)
        self.assertIn('No timing summary', output)
        self.assertNotIn('tok/s', output)

    def test_timing_report(self):
        """Check timing boundaries and independent min, median and max values."""
        output = self.check_load('benchmark')
        self.assertEqual(output.count('Loaded 1040192 bytes'), 3)
        self.assertEqual(output.count('Loaded 276256 bytes'), 3)
        self.assertEqual(output.count('Loaded 168960 bytes'), 3)
        self.assertEqual(output.count('IDs:'), 18)
        # Repeatable synthetic IDs must not pass the desktop comparison.
        self.assertIn('Step 28: FAIL', output)
        self.assertNotIn('Step 28: PASS', output)
        pages = output.split('--- page ---\n')
        self.assertEqual(len(pages), 12)
        for i, precision in enumerate(('FP32', 'INT8', 'INT4')):
            summary = pages[4 * i + 3]
            self.assertIn('stories260K ' + precision, summary)
            for t in range(3):
                start = 100 + i * 6 + t * 2
                self.assertIn(f'{t+1} {start}/{start+2}  {start+2}  {998-start} / 8000 / 5000',
                              summary)
        for page in pages:
            self.assertLess(len(page.splitlines()), 34)
            self.assertLess(max(map(len, page.splitlines())), 68)
        report = pages[-1].splitlines()
        # Input samples have factors 2, 3, 1. Rate order reverses duration order.
        expected = {
            'Model ms': [40, 80, 120], 'Vocab ms': [1, 2, 3],
            'Total load ms': [41, 82, 123], 'Peak bytes': [114, 116, 118],
            'Arena free': [882, 884, 886], 'Part free': [8000] * 3, 'Largest free': [5000] * 3,
            'TTFT ms': [10.5, 21, 31.5, 30.5, 61, 91.5],
            'Prefill tok/s': [100/3, 50, 100] * 2,
            'Decode tok/s': [50/3, 25, 50, 40/3, 20, 40],
        }
        for label, values in expected.items():
            actual = [float(x) for row in report if row.startswith(label)
                      for x in row[len(label):].split()]
            self.assertEqual(len(actual), len(values))
            for value, ref in zip(actual, values):
                self.assertAlmostEqual(value, ref, delta=0.00051)
        self.assertIn('1 80000 2000 1 20000 21000 120000', [' '.join(row.split()) for row in report])

    def test_first_token_eos(self):
        """There is no subsequent decode rate if the first generated ID is EOS."""
        self.model.write_bytes(fixture(2)[0])
        output = self.check_load('benchmark')
        self.assertEqual(output.count('n/a (first ID was EOS)'), 6)
        self.assertEqual(output.count(' -> 2 (EOS)'), 18)

    def test_mismatched_ids(self):
        """Reject a changed last token before aggregating any trials."""
        result = subprocess.run([self.runner, self.model, self.vocab, 'mismatch'],
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stderr, '')
        self.assertIn('different IDs', result.stdout)
        self.assertNotIn('tok/s', result.stdout)

    def test_timer_errors(self):
        """Do not print rates for stopped or decreasing timer readings."""
        for fault in ('load_timer', 'timer', 'decode_timer'):
            with self.subTest(fault=fault):
                result = subprocess.run([self.runner, self.model, self.vocab, fault],
                                        text=True, capture_output=True, check=True)
                self.assertEqual(result.stderr, '')
                self.assertIn('timer error', result.stdout)
                self.assertIn('No timing summary', result.stdout)
                self.assertNotIn('tok/s', result.stdout)

    def test_generation(self):
        """Zero weights must produce different IDs from the pretrained model."""
        output = self.check_load()
        self.assertEqual([line for line in output.splitlines() if line.startswith('IDs:')],
                         ['IDs: 1 -> 0 0 0 0 (budget)', 'IDs: 1 4 7 -> 0 0 0 0 (budget)'])

    def test_display_bytes(self):
        """Exercise embedded zero, line breaks, backslashes and literal percent."""
        for byte, visible in [(0, r'\x00'), (10, r'\x0a'), (92, r'\x5c'),
                              (127, r'\x7f'), (37, '%')]:
            with self.subTest(byte=byte):
                self.model.write_bytes(fixture(3 + byte)[0])
                output = self.check_load()
                lines = [line for line in output.splitlines() if line.startswith('Text:')]
                self.assertEqual(lines, ['Text: ' + visible * 4,
                                         r'Text: \x01\x04' + visible * 4])

    def test_invalid_text(self):
        """Preserve IDs and show a diagnostic instead of stale text on failure."""
        self.model.write_bytes(fixture(3 + 255)[0])
        output = self.check_load('invalid_text')
        self.assertIn('IDs: 1 -> 258 258 258 258 (budget)', output)
        self.assertIn('Text error: invalid UTF-8', output)
        self.assertNotIn('Text: ', output)

    def test_short_scratch(self):
        """Never print stale IDs as a result after a decoder failure."""
        output = self.check_load('short_scratch')
        self.assertEqual(output.count('IDs:'), 1)
        self.assertEqual(output.count('Text: '), 1)
        self.assertIn('Decoder error after 0 new IDs', output)

    def test_partial_reads(self):
        """Load both synthetic assets through 53-byte reads."""
        self.check_load()

    def test_buffer_lifetime(self):
        """Check heap samples, column order and reuse on two synthetic prompts."""
        output = self.check_load()
        rows = [line.split() for line in output.splitlines()
                if line.startswith(('Model ', 'Vocab ', 'Buffers ', 'Files '))]
        self.assertEqual(rows, [
            [stage, used, free, '8000', '5000']
            for stage, used, free in [('Model', '100', '900'), ('Vocab', '100', '900'),
                                      ('Buffers', '700', '300'), ('Files', '100', '900')]])
        self.assertEqual(output.count('Host text '), 2)

    def test_workspace_failure(self):
        """A failed buffer request must still allow both file owners to close."""
        output = self.check_load('oom')
        self.assertNotIn('Host text ', output)

    def test_io_errors(self):
        """Exercise cleanup and 64-bit length checks before and after allocation."""
        for fault, message in [('open', 'Open error 0xFFFFFFF9'), ('seek', 'Seek end error'),
                               ('rewind', 'Rewind error'), ('read', 'Read error'),
                               ('eof', 'Unexpected EOF'), ('close', 'Close error'),
                               ('large', 'Size 4296007488')]:
            with self.subTest(fault=fault):
                self.check_load(fault, message)

    def test_problem_causes(self):
        """Each failure must select the message that tells the user what to do."""
        missing, size, read, damaged = 1, 2, 3, 4  # MantiFileProblem in files.h.
        for fault, problem, name, code in [
                ('missing', missing, 'tok512.bin', '0x80010002'),
                ('open', read, 'tok512.bin', '0xFFFFFFF9'),
                ('large', size, 'stories260K.manti', '0x00000000'),
                ('read', read, 'stories260K.manti', '0xFFFFFFF6'),
                ('eof', read, 'tok512.bin', '0x00000000'),
                ('close', read, 'tok512.bin', '0xFFFFFFF5')]:
            with self.subTest(fault=fault):
                self.check_load(fault, f'Problem {problem} {name} {code}')
        self.model.write_bytes(self.model.read_bytes()[:-1] + b'\x01')
        self.check_load(error=f'Problem {damaged} stories260K.manti 0x00000000')

    def test_bad_files(self):
        """Reject truncated input, a damaged model CRC and invalid byte markers."""
        model, vocab = fixture()
        self.model.write_bytes(model[:-1])
        self.check_load(error='Size 1040191')
        self.model.write_bytes(model[:-1] + b'\x01')
        self.check_load(error='stories260K.manti')
        self.model.write_bytes(model)
        self.vocab.write_bytes(vocab.replace(b'<0xFF>', b'<0x00>'))
        self.check_load(error='tok512.bin')

    def test_changed_text(self):
        """Altering a valid vocabulary piece must fail parity even with exact IDs."""
        folder = ROOT / 'models/stories260K'
        self.model = folder / 'stories260K.manti'
        self.quant = folder / 'stories260K-int8.manti'
        self.small = folder / 'stories260K-int4.manti'
        vocab = folder / 'tok512.bin'
        if not all(path.exists() for path in (self.model, self.quant, self.small, vocab)):
            self.skipTest('Prepare all three optional stories260K models and vocabulary')
        # Keep the modified vocabulary in the temporary directory.
        self.vocab.write_bytes(vocab.read_bytes().replace(b'Once', b'Only'))
        output = self.check_load('benchmark')
        self.assertEqual(output.count('Text: Only upon a time'), 9)
        self.assertEqual(output.count('logits OK, IDs PASS'), 6)
        self.assertEqual(output.count('Step 28: FAIL'), 3)

    def test_pinned_files(self):
        """Verify the actual inputs by SHA-256 on the host before loading."""
        folder = ROOT / 'models/stories260K'
        self.model, self.vocab = folder / 'stories260K.manti', folder / 'tok512.bin'
        if not self.model.exists() or not self.vocab.exists():
            self.skipTest('Prepare the optional files in docs/desktop-model.md')
        record = ROOT / 'benchmarks/results/2026-12-19_desktop_stories260k.json'
        manifest = json.loads(record.read_text())['manifest']
        for path, key in [(self.model, 'sha256'), (self.vocab, 'tokenizer_sha256')]:
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), manifest[key])
        output = self.check_load()
        # Verify all nine timed runs against the previously validated display.
        self.quant = folder / 'stories260K-int8.manti'
        self.small = folder / 'stories260K-int4.manti'
        if not self.quant.exists() or not self.small.exists():
            self.skipTest('Export the optional INT8 and INT4 models first')
        evidence = ROOT / 'benchmarks/results/2026-12-23_desktop_int8.json'
        self.assertEqual(hashlib.sha256(self.quant.read_bytes()).hexdigest(),
                         json.loads(evidence.read_text())['manifest']['sha256'])
        evidence = ROOT / 'benchmarks/results/2026-12-24_desktop_int4.json'
        self.assertEqual(hashlib.sha256(self.small.read_bytes()).hexdigest(),
                         json.loads(evidence.read_text())['manifest']['sha256'])
        benchmark = self.check_load('benchmark')
        display = [row for row in benchmark.splitlines() if row.startswith(('IDs:', 'Text:'))]
        record = ROOT / 'benchmarks/results/2026-12-19_psp_text.json'
        self.assertEqual(display, json.loads(record.read_text())['host_display_lines'] * 9)
        self.assertIn('IDs match across 3 trials', benchmark)
        self.assertIn('P1: 512/512 logits OK, IDs PASS', benchmark)
        self.assertIn('P3: 1536/1536 logits OK, IDs PASS', benchmark)
        self.assertEqual(benchmark.count('Step 28: PASS'), 3)
        for page in benchmark.split('--- page ---'):
            self.assertLess(len(page.strip().splitlines()), 34)
            self.assertLess(max(map(len, page.splitlines())), 68)
        prompts = ROOT / 'benchmarks/results/2026-12-19_desktop_prompts.json'
        runs = json.loads(prompts.read_text())['runs']
        lines = [line for line in output.splitlines() if line.startswith('IDs:')]
        self.assertEqual(len(lines), len(runs))
        text_lines = [line for line in output.splitlines() if line.startswith('Text:')]
        self.assertEqual(len(text_lines), len(runs))
        for line, text, run in zip(lines, text_lines, runs):
            # Compare the actual prompt and all four predictions separately.
            prompt = ' '.join(map(str, run['prompt']))
            new_ids = ' '.join(map(str, run['ids'][len(run['prompt']):]))
            self.assertEqual(line, f'IDs: {prompt} -> {new_ids} (budget)')
            self.assertIn('Host text ' + run['text_hex'] + '\n', output)
            # The pinned text has printable ASCII and two C0 control bytes.
            raw = bytes.fromhex(run['text_hex'])
            self.assertEqual(len(raw), run['byte_count'])
            self.assertEqual(text, 'Text: ' + raw.decode('ascii').encode('unicode_escape').decode())
            self.assertIn(line + '\n' + text + '\n', output)
            self.assertLess(len(text), 68)


if __name__ == '__main__':
    unittest.main()
