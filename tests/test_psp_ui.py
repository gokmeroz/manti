"""Test the PSP screens, buttons and story pacing with host rendering.

Synthetic weights cover the behavior in CI. Tests of the real openings need
the local Mantı INT8 files and skip without them. Host rendering uses the
device's drawing code but says nothing about PSP speed or the real display.
"""

import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from scalar_support import ROOT
from test_model import build_runner, stories260k

sys.path.insert(0, str(ROOT))
from tools.export_manti import FROZEN, pieces
from tools.export_merges import merges
from tools.psp_starters import STARTERS
from training.tokenizer.bpe import Tokenizer

APP = 'apps/manti-psp/'
MODELS = ROOT / 'models/manti-v0.1'
HOME, STORY, CHECK, PROBLEM, STATS = 1, 2, 3, 4, 5  # MantiScreen in app.h.
IDLE, REDRAW, LOAD, RUN_CHECK = range(4)  # MantiAction in app.h.
PAUSED, WRITING, ENDED, FULL, FAILED = range(5)  # MantiStoryState in story.h.
TYPE, INPUT_ERROR, OPENING_IDS = 4, 6, 7
LIMIT, PART, CLOSE = 128, 30, 100  # STORY_IDS, STORY_PART, STORY_CLOSE.


TOKENIZER = Tokenizer.from_file(FROZEN)


def fixture(repeat_id):
    """Zero attention and FFN preserve the last embedding. The strongest tied
    row wins after every opening and keeps winning as the model continues.
    """
    shape = (8, 16, 1, 2, 1, 4096, 256)
    # Embeddings plus three norms, Q/K/V/O and three FFN matrices.
    payload = bytearray(4 * (4096 * 8 + 24 + 192 + 384))
    for text in STARTERS:
        last = TOKENIZER.encode(text)[-1]
        struct.pack_into('<f', payload, last * 32, 1)
    struct.pack_into('<f', payload, repeat_id * 32, 2)
    struct.pack_into('<f', payload, len(payload) - 32, 1)
    return stories260k.pack(stories260k.quantize(payload, shape), int8=True, shape=shape)


class PSPInterfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Build once. The runner links the real loader-independent sources."""
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.table = cls.folder / "merges"
        cls.table.write_bytes(merges())
        cls.runner = build_runner(folder.name, 'tests/psp_ui_runner.c',
                                  # Long stories take minutes without -O2.
                                  ['-O2', '-I' + APP] + [APP + name for name in
                                                  ('app.c', 'canvas.c', 'story.c')])

    def run_script(self, script, repeat_id=None, real=False, images=False, drafts=()):
        """Return one dictionary per step and the last story. Text holds bytes."""
        if real:
            model, vocab = MODELS / 'manti-int8.manti', MODELS / 'manti.pieces'
            if not model.exists() or not vocab.exists():
                self.skipTest('Prepare the optional files in docs/step35.md')
        else:
            model, vocab = self.folder / 'model', self.folder / 'vocab'
            model.write_bytes(fixture(repeat_id if repeat_id is not None else TOKENIZER.encode("W")[0]))
            vocab.write_bytes(pieces(TOKENIZER))
        args = [self.runner, model, vocab, script] + ([self.folder] if images else [])
        # Send exact OSK code units, including malformed surrogate fixtures.
        data = ''.join(draft + '\0' for draft in drafts).encode('utf-16-le', 'surrogatepass')
        result = subprocess.run(args, capture_output=True, input=data,
                                env=dict(os.environ, MANTI_MERGES=str(self.table)))
        self.assertEqual((result.returncode, result.stderr), (0, b''), result.stdout)
        steps = []
        for row in result.stdout.decode().splitlines():
            fields = dict(field.split('=') for field in row.split()[1:])
            text = bytes.fromhex(fields.pop('text'))
            ids = [int(i) for i in fields.pop('opening').split(',') if i]
            steps.append({key: int(value) for key, value in fields.items()} |
                         {'text': text, 'opening': ids})
        return steps, steps[-1]['text']

    def test_typed_openings(self):
        """Compare the actual story prefix, including BOS and exact whitespace."""
        for draft in ('A blue kite', 'It was 7!', 'A  little fox', 'Mantı', 'Z' * 32,
                      'the ' * 16, "  It's here! ", '<|eos|>'):
            with self.subTest(draft=draft):
                steps, text = self.run_script('kiotxoo', drafts=[draft])
                self.assertEqual(steps[0]['action'], TYPE)
                self.assertEqual([s['screen'] for s in steps],
                                 [HOME, STORY, STORY, STATS, OPENING_IDS, STATS, STORY])
                self.assertEqual(text, draft.encode())
                self.assertEqual(steps[-1]['opening'], TOKENIZER.encode(draft, bos=True))
                self.assertEqual(steps[-1]['cached'], 0)

    def test_typed_rejections(self):
        """Retry rejected text, or cancel and preserve the selected preset."""
        for bad, code in [('', 1), ('    ', 1), ('x'*65, 2), ('x'*127, 2),
                          ('a\nb', 3), ('é', 3), ('\ud800', 3), ('🌲', 3), ('Z'*33, 4)]:
            with self.subTest(code=code, draft=bad):
                steps, text = self.run_script('kixi', drafts=[bad, 'Hi'])
                self.assertEqual((steps[1]['screen'], steps[1]['error']), (INPUT_ERROR, code))
                self.assertEqual(steps[1]['ids'], 0)
                self.assertEqual(steps[2]['action'], TYPE)
                self.assertEqual(text, b'Hi')
        steps, text = self.run_script('dkckexckeox')
        self.assertEqual([s['screen'] for s in steps],
                         [HOME, HOME, HOME, HOME, INPUT_ERROR, INPUT_ERROR, HOME,
                          HOME, INPUT_ERROR, HOME, STORY])
        self.assertEqual(steps[4]['error'], 5)
        self.assertEqual(text, STARTERS[1].encode())

    def test_typed_reference_prompts(self):
        """Use real INT8 weights to exercise prefill and the first sampled token."""
        for draft in ('A blue kite', 'It was 7!', 'A  little fox'):
            ids = TOKENIZER.encode(draft, bos=True)
            steps, text = self.run_script('rki' + '.' * len(ids), real=True, drafts=[draft])
            self.assertEqual(steps[-1]['opening'], ids)
            self.assertEqual(steps[-1]['cached'], len(ids))
            self.assertEqual(steps[-1]['ids'], len(ids) + 1)
            self.assertEqual(steps[-1]['state'], WRITING)
            self.assertTrue(text.startswith(draft.encode()))
            self.assertGreater(len(text), len(draft.encode()))

    def test_typed_generation(self):
        """Identical UTF-8 and seed yield identical tokens through the sampled path."""
        n = len(TOKENIZER.encode(STARTERS[0], bos=True))
        ticks = '.' * (n + 2)
        steps, text = self.run_script('rki' + ticks + 'otxoooki', real=True,
                                      drafts=[STARTERS[0], 'Next'])
        _, expected = self.run_script('rx' + ticks, real=True)
        self.assertEqual(steps[2 + len(ticks)]['text'], expected)
        self.assertGreater(len(expected), len(STARTERS[0]))
        self.assertEqual(steps[-1]['cached'], 0)
        self.assertEqual(text, b'Next')

    def test_story_details(self):
        """Separate forward-only timing from presentation and keep stats read-only."""
        for draft in ('A blue kite', 'A small bird flew over the hill and saw a boy with a red kite',
                      'The secret code was 1234567890123456789012345'):
            n = len(TOKENIZER.encode(draft, bos=True))
            self.assertIn(n, (4, 16, 32))
            # Seeded sampling also supports a synthetic prompt with zero logits.
            steps, _ = self.run_script('rki' + '.m' * n + 'otkooox',
                                       drafts=[draft])
            end = steps[2 + 2*n]
            self.assertEqual(end['ttft'], n * 1000000)
            self.assertEqual(end['prefill'], n * 250000)
            self.assertEqual([s['screen'] for s in steps[-7:-2]],
                             [STORY, STATS, 8, STATS, STORY])
            self.assertEqual(steps[-1]['prefill'], 0)
            self.assertEqual(steps[-1]['ttft'], 0)

    def test_partial_prefill_details(self):
        """Pause before the final prompt row. An invalid clock must not stop generation."""
        steps, _ = self.run_script('xf.motkoox.m')
        self.assertEqual(steps[6]['screen'], 8)
        self.assertEqual(steps[-1]['failed'], 1)
        self.assertEqual(steps[-1]['ttft'], 0)
        self.assertEqual(steps[-1]['cached'], 2)
        self.assertEqual(steps[-1]['state'], WRITING)

    def test_menu(self):
        """The selection wraps in both directions and idle frames do nothing."""
        steps, _ = self.run_script('uddddd.')
        self.assertEqual([s['selected'] for s in steps], [4, 0, 1, 2, 3, 4, 4])
        self.assertEqual([s['action'] for s in steps], [REDRAW] * 6 + [IDLE])

    def test_check_needs_confirmation(self):
        """Triangle alone must not start the long benchmark."""
        steps, _ = self.run_script('totx')
        self.assertEqual([s['screen'] for s in steps], [CHECK, HOME, CHECK, CHECK])
        self.assertEqual([s['action'] for s in steps], [REDRAW, REDRAW, REDRAW, RUN_CHECK])

    def test_problem_retry(self):
        """Every cause draws a message, and only X tries to load again."""
        steps, _ = self.run_script('0o1o2o3o4o5ox')
        self.assertTrue(all(s['screen'] == PROBLEM for s in steps))
        self.assertEqual([s['action'] for s in steps[1::2]], [IDLE] * 6)
        self.assertEqual(steps[-1]['action'], LOAD)

    def test_stop_and_continue(self):
        """Show the opening first, stop without another token, then resume."""
        steps, _ = self.run_script('x..o.x.oo')
        self.assertEqual([s['cached'] for s in steps], [0, 1, 2, 2, 2, 2, 3, 3, 3])
        self.assertEqual([s['state'] for s in steps],
                         [WRITING] * 3 + [PAUSED] * 2 + [WRITING] * 2 + [PAUSED] * 2)
        self.assertEqual(steps[-1]['screen'], HOME)
        self.assertTrue(all(s['text'] == STARTERS[0].encode() for s in steps))

    def test_cached_generation(self):
        """The final prefill row emits token one. Stats must not consume a row."""
        n = len(TOKENIZER.encode(STARTERS[0], bos=True))
        steps, _ = self.run_script('x' + '.' * n + 'otxox.oodx')
        self.assertEqual([s['ids'] for s in steps[:n]], [n] * n)
        self.assertEqual([s['screen'] for s in steps[n:n+6]],
                         [STORY, STORY, STATS, STATS, STORY, STORY])
        self.assertTrue(all(s['cached'] == n and s['ids'] == n+1 for s in steps[n:n+6]))
        self.assertEqual(steps[n+6]['cached'], n+1)
        self.assertEqual(steps[n+6]['text'], STARTERS[0].encode() + b'WW')
        self.assertEqual(steps[-1]['cached'], 0)
        self.assertEqual(steps[-1]['text'], STARTERS[1].encode())

    def test_word_and_speed_boundaries(self):
        """Use known intervals to check that punctuation is not a first word."""
        n = len(TOKENIZER.encode(STARTERS[0], bos=True))
        script = 'x' + '.m' * (n + 1) + 'oox'
        steps, _ = self.run_script(script)
        self.assertEqual(steps[-6]['first'], n * 1000000)
        self.assertEqual(steps[-4]['span'], 1000000)
        self.assertEqual((steps[-1]['first'], steps[-1]['span']), (0, 0))
        steps, _ = self.run_script(script, repeat_id=TOKENIZER.encode(',')[0])
        self.assertEqual(steps[-4]['first'], 0)
        self.assertEqual(steps[-4]['span'], 1000000)

    def test_unexpected_bos(self):
        """A misplaced BOS fails without showing invalid text. X returns home."""
        steps, text = self.run_script('xwx', repeat_id=0)
        self.assertEqual(steps[1]['state'], FAILED)
        self.assertEqual(steps[-1]['screen'], HOME)
        self.assertEqual(text, STARTERS[0].encode())

    def test_sentence_pauses(self):
        """A model that writes only periods pauses at each part, then ends."""
        steps, _ = self.run_script('xwxwxwxw', repeat_id=TOKENIZER.encode('.')[0])
        # The opening's length decides how many parts fit before the story ends.
        start = steps[0]['ids']
        expected = [(ids, PAUSED) for ids in range(start + PART, CLOSE, PART)] + [(CLOSE, FULL)]
        self.assertGreaterEqual(len(expected), 3)
        stops = [s for s in steps[1::2] if s['screen'] == STORY]
        self.assertEqual([(s['ids'], s['state']) for s in stops], expected)

    def test_open_quote(self):
        """A period inside quotation marks is not a place to pause."""
        steps, _ = self.run_script('xw', repeat_id=TOKENIZER.encode('"')[0])
        # Quotes alone never form a sentence, so only the limit stops this.
        self.assertEqual((steps[-1]['ids'], steps[-1]['state']), (LIMIT, FULL))

    def test_length_limit(self):
        """Without any sentence end, stop at the limit and return home on X."""
        steps, text = self.run_script('xwx')
        self.assertEqual((steps[1]['ids'], steps[1]['state']), (LIMIT, FULL))
        self.assertEqual(steps[2]['screen'], HOME)
        self.assertTrue(text)

    def test_end_of_text(self):
        """An immediate EOS keeps the opening and finishes the story."""
        steps, _ = self.run_script('xwo', repeat_id=1)
        self.assertEqual((steps[1]['ids'], steps[1]['state']), (steps[0]['ids'] + 1, ENDED))
        self.assertEqual(steps[2]['screen'], HOME)

    def test_incomplete_character(self):
        """Never show a partial UTF-8 character. Report one that cannot finish."""
        # 0xC3 starts a two-byte character that this model never completes.
        steps, text = self.run_script('xw', repeat_id=TOKENIZER.encode(bytes([0xC3]))[0])
        self.assertEqual(steps[-1]['state'], FAILED)
        self.assertEqual(steps[-1]['ids'], steps[0]['ids'] + 4)
        self.assertEqual(text, steps[0]['text'])
        text.decode('utf-8')

    def test_scroll(self):
        """Many line breaks overflow the page. Scrolling stops at both ends."""
        steps, text = self.run_script('xw' + 'u' * 130 + 'd' * 130, repeat_id=TOKENIZER.encode('\n')[0])
        # A trailing newline ends a line and does not start another.
        hidden = text.count(b'\n') - 8
        self.assertGreater(hidden, 0)
        self.assertEqual(max(s['scroll'] for s in steps), hidden)
        self.assertEqual(steps[131]['scroll'], hidden)
        self.assertEqual(steps[-1]['scroll'], 0)
        self.assertEqual(steps[-1]['action'], IDLE)

    def test_images(self):
        """Keep text inside the margins, and highlight the selection."""
        self.run_script('sdsxs.sowsxwstsos1s2s3s4s', repeat_id=TOKENIZER.encode('W')[0], images=True)
        pages = []
        for path in sorted(self.folder.glob('*.ppm')):
            data = path.read_bytes()
            self.assertEqual(data[:15], b'P6 480 272 255\n')
            pages.append(data[15:])
            for y in range(272):
                # Any text would differ from the row's flat background color.
                row = pages[-1][y * 1440:(y + 1) * 1440]
                self.assertEqual(len(set(row[i:i + 3] for i in range(0, 48, 3))), 1)
                self.assertEqual(row[1440 - 48:], row[:48])
        self.assertEqual(len(pages), 12)
        self.assertNotEqual(pages[0], pages[1])

    def test_starters_source(self):
        """The compiled IDs must match the vocabulary and decode to the menu text."""
        generated = subprocess.check_output([sys.executable, '-B', ROOT / 'tools/psp_starters.py'])
        self.assertEqual(generated, (ROOT / APP / 'starters.inc').read_bytes())
        for i, opening in enumerate(STARTERS):
            _, text = self.run_script('d' * i + 'x')
            self.assertEqual(text.decode(), opening)

    def test_sample_stops(self):
        """Sampling includes EOS and respects the same total length as greedy."""
        for piece, state in [(1, ENDED), (TOKENIZER.encode('W')[0], FULL)]:
            steps, _ = self.run_script('rxw', repeat_id=piece)
            self.assertEqual(steps[-1]['state'], state)
            self.assertEqual(steps[-1]['ids'], steps[1]['ids'] + 1 if piece == 1 else LIMIT)

    def test_sample_replay(self):
        """The same opening varies across starts. A mid-story pause keeps RNG state."""
        prefix = '.' * (len(TOKENIZER.encode(STARTERS[0], bos=True)) + 4)
        steps, second = self.run_script('rx' + prefix + 'oox' + prefix, real=True)
        first = steps[1 + len(prefix)]['text']
        self.assertNotEqual(first, second)
        _, replay = self.run_script('rx' + prefix[:-2] + 'otox..', real=True)
        self.assertEqual(first, replay)

    def test_real_stories(self):
        """Each real story pauses or ends on a complete sentence every time."""
        for i in range(5):
            with self.subTest(opening=i):
                # A finished story returns home on X, so w then does nothing.
                steps, _ = self.run_script('d' * i + 'xwxwxw', real=True)
                stops = [s for s in steps[i + 1::2] if s['screen'] == STORY]
                self.assertGreaterEqual(len(stops), 2)
                self.assertEqual(stops[-1]['state'], FULL)
                for stop in stops:
                    self.assertIn(stop['state'], (PAUSED, FULL))
                    self.assertLess(stop['ids'], LIMIT)
                    self.assertRegex(stop['text'].decode(), r'[.!?]"?$')
                    self.assertEqual(stop['text'].count(b'"') % 2, 0)


if __name__ == '__main__':
    unittest.main()
