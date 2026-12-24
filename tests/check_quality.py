"""Score the fixed Step 28 stories on three pinned local artifacts. Emit JSON only."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from test_model import ROOT, build_runner, stories260k
import psp_starters

FIXTURE = ROOT / 'benchmarks/fixtures/step28.txt'
DATA_HASH = 'e854c7ce365a5a0eec1503ba3649cf1e539c86f8f9ae85568689c31f4b80e5e3'


def sequences(path):
    """Encode once. Require a lossless round trip and a fresh BOS for each story."""
    data = FIXTURE.read_bytes()
    if stories260k.digest(data) != DATA_HASH or stories260k.digest(path.read_bytes()) != stories260k.TOKENIZER:
        raise ValueError('unexpected evaluation set or vocabulary')
    pieces = psp_starters.read_vocab(path)
    result = []
    for text in data.decode('ascii').splitlines():
        ids = psp_starters.encode(text, pieces)
        decoded = b''.join(pieces[token][0] for token in ids[1:])
        if not text or ids[0] != 1 or len(ids) > 512 or decoded != b' ' + text.encode():
            raise ValueError('invalid story encoding or context length')
        result.append(ids)
    return result


def loss(scores, targets, width):
    """Sum next-token negative log probabilities in nats with stable log-sum-exp."""
    if (not targets or len(scores) != len(targets) * width or
            not all(map(math.isfinite, scores))):
        raise ValueError('invalid score matrix')
    terms = []
    for index, token in enumerate(targets):
        if not 0 <= token < width:
            raise ValueError('invalid target')
        row = scores[index * width:(index + 1) * width]
        peak = max(row)
        terms.append((peak - row[token]) + math.log(math.fsum(math.exp(x - peak) for x in row)))
    return math.fsum(terms)


def evaluate(runner, model, corpus, width=512):
    """Feed true prefixes through C. Exclude BOS as a target and do not append EOS."""
    totals = []
    for ids in corpus:
        output = subprocess.check_output([runner, model, '--scores', *map(str, ids[:-1])],
                                         text=True)
        totals.append(loss(list(map(float.fromhex, output.split())), ids[1:], width))
    # Weight all tokens equally even though the stories differ in length.
    mean = math.fsum(totals) / sum(len(ids) - 1 for ids in corpus)
    return dict(nll_by_story=totals, nats_per_token=mean, perplexity=math.exp(mean))


def compare(folder):
    """Rebuild each expected file from the same source before trusting its scores."""
    corpus = sequences(folder / 'tok512.bin')
    runs = {}
    with tempfile.TemporaryDirectory() as temp:
        runner = build_runner(temp)
        for name, suffix in [('FP32', ''), ('INT8', '-int8'), ('INT4', '-int4')]:
            model = folder / f'stories260K{suffix}.manti'
            data = model.read_bytes()
            if data != stories260k.export(folder, int8=name == 'INT8', int4=name == 'INT4'):
                raise ValueError(f'unexpected {name} artifact')
            run = evaluate(runner, model, corpus)
            runs[name] = run
            run.update(bytes=len(data), sha256=stories260k.digest(data),
                       delta_nats=run['nats_per_token'] - runs['FP32']['nats_per_token'])
    return dict(step=28, environment='desktop', machine=platform.machine(),
                python=platform.python_version(), sanitizers=bool(os.getenv('MANTI_SANITIZE')),
                checkpoint_sha256=stories260k.SOURCE, tokenizer_sha256=stories260k.TOKENIZER,
                fixture=str(FIXTURE.relative_to(ROOT)), fixture_sha256=DATA_HASH,
                metric='mean next-token NLL in nats, BOS input only, no EOS',
                targets_by_story=[len(ids) - 1 for ids in corpus],
                targets=sum(len(ids) - 1 for ids in corpus), runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(compare(parser.parse_args().folder), indent=2, allow_nan=False))
