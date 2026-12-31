"""Step 44 regression checks that need no private checkpoint."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import check_language as language
from test_psp_ui import fixture, STARTERS, TOKENIZER


class LanguageTest(unittest.TestCase):
    def test_model_identity(self):
        """A candidate must be explicit and its final digest must match its initial one."""
        with tempfile.TemporaryDirectory() as tmp, patch.object(language, 'OUT', Path(tmp)):
            model = Path(tmp) / 'manti-int8.manti'
            model.write_bytes(fixture(1))
            with self.assertRaisesRegex(ValueError, 'default model differs'):
                language.evaluate()
            result = language.evaluate(model)
            self.assertEqual(result['model_sha256'], language.digest(model))
            self.assertTrue(all(row['stop'] == 'eos' for row in result['cases']))

            # Simulate a replacement between the first and last prompt.
            def replace_model(command):
                model.write_bytes(b'replaced')
                return b'1\n'

            with patch.object(language, 'build_runner', return_value='runner'), \
                    patch.object(subprocess, 'check_output', side_effect=replace_model):
                with self.assertRaisesRegex(ValueError, 'model changed during evaluation'):
                    language.evaluate(model)

    def test_native_stops(self):
        """Force EOS and budget stops with synthetic weights, then reject malformed input."""
        with tempfile.TemporaryDirectory() as tmp:
            runner = language.build_runner(tmp, 'tests/language_runner.c', ['-O2'])
            model = Path(tmp) / 'model'
            ids = TOKENIZER.encode(STARTERS[0], bos=True)
            for winner, expected in [(1, [1]), (59, [59] * 4)]:
                model.write_bytes(fixture(winner))
                trace = subprocess.check_output([runner, model, '4', *map(str, ids)])
                self.assertEqual(list(map(int, trace.split())), expected)
            for args in ['0 0', '-1 0', '255 0 2', '2 2', '2 0 0', '2 0 1', '2 0 4096']:
                result = subprocess.run([runner, model, *args.split()], capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)

    def test_scoring(self):
        """Check full answers, strict instructions and unrated free text."""
        cases = {c['id']: c for c in json.loads(language.PLAN.read_text())['cases']}
        self.assertTrue(language.score(cases['fact01'], ' ANKARA.\n'))
        self.assertFalse(language.score(cases['fact01'], 'It is not Ankara.'))
        self.assertTrue(language.score(cases['do01'], ' green '))
        self.assertFalse(language.score(cases['do01'], 'green.'))
        self.assertIsNone(language.score(cases['explain01'], 'NLP'))
        self.assertIsNone(language.score(cases['story01'], 'Mert'))

    def test_invalid_plan(self):
        """Reject overflow, duplicate IDs and missing aliases before running the model."""
        for change in [dict(prompt=' x' * 300), dict(id='fact02'), dict(answers=[])]:
            plan = json.loads(language.PLAN.read_text())
            plan['cases'][0].update(change)
            with self.assertRaises(ValueError):
                language.prompts(plan, TOKENIZER)

    def test_record(self):
        """Recompute the saved baseline from public inputs and generated IDs."""
        results = language.ROOT / 'benchmarks/results'
        record = json.loads((results / '2026-12-30_step44_language.json').read_text())
        reference = json.loads((results / '2026-12-26_step35_desktop.json').read_text())
        self.assertEqual(record['model_sha256'], reference['profiles']['int8']['manifest']['sha256'])
        self.assertEqual(record['tokenizer_sha256'], language.digest(language.FROZEN))
        self.assertEqual(record['plan_sha256'], language.digest(language.PLAN))
        plan = json.loads(language.PLAN.read_text())
        cases = language.prompts(plan, TOKENIZER)
        self.assertEqual(len(cases), 24)
        self.assertEqual(len(record['cases']), len(cases))
        self.assertEqual(record['max_new_tokens'], plan['max_new_tokens'])
        for (case, ids), row in zip(cases, record['cases']):
            for key in ('id', 'task', 'prompt'):
                self.assertEqual(row[key], case[key])
            self.assertEqual(row['prompt_ids'], ids)
            generated = row['generated_ids']
            self.assertEqual(len(generated), 48)
            self.assertTrue(all(2 <= i < 4096 for i in generated))
            self.assertEqual(row['stop'], 'budget')
            self.assertEqual(row['output'], TOKENIZER.decode(generated).decode('utf-8'))
            self.assertIs(row['exact_match'], language.score(case, row['output']))
        for task in language.TASKS:
            rows = [r for r in record['cases'] if r['task'] == task]
            expected = None if task in ('explanation', 'continuation') else 0
            for row in rows:
                self.assertIs(row['exact_match'], None if expected is None else False)
            self.assertEqual(record['summary'][task], dict(cases=len(rows), exact_matches=expected))
