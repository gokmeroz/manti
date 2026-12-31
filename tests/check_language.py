"""Run the public Step 44 development prompts on a local Mantı export.

Print a deterministic JSON transcript. Only the temporary C runner is written.
Use the original frozen tokenizer and an explicit path for a different checkpoint.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

from test_model import ROOT, build_runner

sys.path.insert(0, str(ROOT))
from tools.export_manti import FROZEN, OUT
from training.tokenizer.bpe import Tokenizer

PLAN = ROOT / 'benchmarks/configs/step44.json'
TASKS = ('fact', 'reading', 'instruction', 'explanation', 'continuation')


def digest(path):
    """Identify input bytes independently of local paths."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    """Allow casing, whitespace and one terminal punctuation mark for short QA."""
    text = ' '.join(unicodedata.normalize('NFC', text).casefold().split())
    return text[:-1] if text.endswith(('.', '!', '?')) else text


def score(case, output):
    """Compare only generated text. Free-form tasks need separate review."""
    if case['task'] in ('explanation', 'continuation'):
        return None
    if case['task'] == 'instruction':
        return output.strip() in case['answers']
    return normalize(output) in {normalize(a) for a in case['answers']}


def prompts(plan, tokenizer):
    """Reject duplicate cases, missing criteria and context overflow before generation."""
    budget = plan['max_new_tokens']
    if plan['version'] != 1 or type(budget) is not int or not 0 < budget < 256:
        raise ValueError('invalid version or budget')
    seen, texts, tasks = set(), set(), set()
    result = []
    for case in plan['cases']:
        name, text, task = case['id'], case['prompt'], case['task']
        if not name or not text.strip() or name in seen or text in texts or task not in TASKS:
            raise ValueError('invalid or duplicate case')
        seen.add(name)
        texts.add(text)
        tasks.add(task)
        if task in ('explanation', 'continuation'):
            if not case.get('rubric', '').strip() or 'answers' in case:
                raise ValueError('expected a review rubric')
        else:
            answers = case.get('answers')
            if not isinstance(answers, list) or not answers or not all(normalize(a) for a in answers):
                raise ValueError('expected nonempty answers')
        ids = tokenizer.encode(text, bos=True)
        if len(ids) + budget > 256:
            raise ValueError(f'{name} exceeds the context')
        result.append((case, ids))
    if tasks != set(TASKS):
        raise ValueError('missing task')
    return result


def evaluate(model=None):
    """Run fresh native caches, keep raw IDs and separate exact scores from review."""
    plan = json.loads(PLAN.read_text())
    budget = plan['max_new_tokens']
    reference = json.loads((ROOT / 'benchmarks/results/2026-12-26_step35_desktop.json').read_text())
    manifest = reference['profiles']['int8']['manifest']
    if digest(FROZEN) != manifest['tokenizer_sha256']:
        raise ValueError('tokenizer differs from Step 35')
    # Only an explicit --model selects a candidate instead of the pinned baseline.
    baseline = model is None
    if baseline:
        model = OUT / 'manti-int8.manti'
    model_hash = digest(model)
    if baseline and model_hash != manifest['sha256']:
        raise ValueError('default model differs from Step 35 INT8, use --model for a candidate')
    tokenizer = Tokenizer.from_file(FROZEN)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        runner = build_runner(tmp, 'tests/language_runner.c', ['-O2'])
        for case, ids in prompts(plan, tokenizer):
            # Never pass the task, answer key or rubric to the decoder.
            data = subprocess.check_output([runner, model, str(budget), *map(str, ids)])
            # A short trace must end at EOS. Reject any tokens after EOS.
            generated = list(map(int, data.split()))
            if (not generated or len(generated) > budget or 1 in generated[:-1] or
                    0 in generated or (len(generated) < budget and generated[-1] != 1)):
                raise ValueError('invalid native stop')
            output = tokenizer.decode(generated).decode('utf-8', errors='backslashreplace')
            rows.append(dict(id=case['id'], task=case['task'], prompt=case['prompt'],
                             prompt_ids=ids, generated_ids=generated, output=output,
                             stop='eos' if generated[-1] == 1 else 'budget',
                             exact_match=score(case, output)))
    # Preserve null for tasks where an exact match would be misleading.
    summary = {}
    for task in TASKS:
        scores = [r['exact_match'] for r in rows if r['task'] == task]
        summary[task] = dict(cases=len(scores), exact_matches=None if None in scores else sum(scores))
    # Each prompt reopens the file. Reject a replacement during the run.
    if digest(model) != model_hash:
        raise ValueError('model changed during evaluation')
    return dict(step=44, environment='desktop', model_sha256=model_hash,
                tokenizer_sha256=digest(FROZEN), plan_sha256=digest(PLAN),
                decoding='greedy, BOS excluded after prompt', max_new_tokens=budget,
                summary=summary, cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='compatible candidate instead of Step 35 INT8')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.model), ensure_ascii=False, indent=2))
