"""Compare native cached and full losses on pinned Step 35 evaluation windows.

Reads private local assets, builds a temporary C probe and prints JSON only.
Use --all for the entire Step 35 evaluation stream.
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile

from check_cache import RESULTS, ROOT, build_runner, digest

sys.path.insert(0, str(ROOT))
from training.scripts.batches import packed
from training.tokenizer.bpe import Tokenizer
from training.tokenizer.train import FROZEN, verify_split


def compare(runner, path, ids, starts):
    """Reset per window and weight the partial final window by target count."""
    rows = []
    targets = 0
    for start in starts:
        window = ids[start:start + 257]
        proc = subprocess.run([runner, path, '--quality', *map(str, window)],
                              capture_output=True, text=True, check=True)
        row = json.loads(proc.stdout)
        if proc.stderr or row['logits'] != (len(window) - 1) * 4096:
            raise ValueError('incomplete native comparison')
        rows.append(row)
        targets += len(window) - 1
    losses = {key: math.fsum(row[key] for row in rows) / targets
              for key in ('cached_nll', 'full_nll')}
    if abs(losses['cached_nll'] - losses['full_nll']) > 1e-6:
        raise ValueError('cache changed held-out loss')
    return dict(targets=targets, logits=sum(row['logits'] for row in rows),
                max_abs_error=max(row['max_error'] for row in rows),
                mean_nats=losses, perplexity={k: math.exp(x) for k, x in losses.items()})


def check(all_windows):
    """Bind the exact packed evaluation stream and all three models to Step 35."""
    ref = json.loads((RESULTS / '2026-12-26_step35_desktop.json').read_text())
    source = verify_split('evaluation')
    if source['sha256'] != ref['evaluation_sha256']:
        raise ValueError('unexpected evaluation split')
    tokenizer_hash = digest(FROZEN)
    if tokenizer_hash != ref['profiles']['fp32']['manifest']['tokenizer_sha256']:
        raise ValueError('unexpected tokenizer')
    with source['path'].open(encoding='utf-8') as rows:
        ids = packed(rows, Tokenizer.from_file(FROZEN), ref['stories'], compact=True)
    if len(ids) - 1 != ref['targets']:
        raise ValueError('unexpected target count')
    # Sample six evenly spaced windows including both endpoints. Keep Step
    # 35 boundaries so the context preceding each target is unchanged.
    windows = list(range(0, len(ids) - 1, 256))
    starts = windows if all_windows else [windows[i * (len(windows)-1) // 5] for i in range(6)]
    profiles = {}
    with tempfile.TemporaryDirectory() as tmp:
        runner = build_runner(tmp, 'tests/cache_runner.c', ['-O2'])
        for name in ('fp32', 'int8', 'int4'):
            meta = ref['profiles'][name]['manifest']
            path = ROOT / 'models/manti-v0.1' / meta['file']
            if digest(path) != meta['sha256']:
                raise ValueError(f'unexpected {name} file')
            profiles[name] = dict(sha256=meta['sha256'], **compare(runner, path, ids, starts))
    return dict(step=43, environment='desktop', evaluation_sha256=source['sha256'],
                tokenizer_sha256=tokenizer_hash, window_start_offsets=starts,
                max_window_targets=256, profiles=profiles)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true')
    print(json.dumps(check(parser.parse_args().all), indent=2, allow_nan=False))
