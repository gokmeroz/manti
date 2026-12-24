"""Compare a local deployment file with the original legacy weights and print JSON."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
from pathlib import Path
import struct
import tempfile

import test_attention
import test_decoder
import test_greedy
import test_model
import test_swiglu


def original(source):
    """Read the legacy tensor groups directly, independently of the exporter."""
    if struct.unpack_from('<7i', source) != (64, 172, 5, 8, 4, 512, 512):
        raise ValueError('unexpected model')
    offset = 28

    def take(count):
        """Keep native FP32 arrays alive via the ctypes model fields."""
        nonlocal offset
        values = struct.unpack_from(f'<{count}f', source, offset)
        offset += count * 4
        return (ctypes.c_float * count)(*values)

    embedding = take(512 * 64)
    blocks = (test_decoder.Block * 5)()
    # Read one projection for all five layers before advancing to the next.
    groups = [[take(size) for _ in blocks] for size in
              (64, 4096, 2048, 2048, 4096, 64, 11008, 11008, 11008)]
    for i, tensors in enumerate(zip(*groups)):
        norm, q, k, v, out, scale, gate, down, up = tensors
        attention = test_attention.Layer(64, 8, 4, 10000, q, k, v, out)
        ffn = test_swiglu.Layer(64, 172, gate, up, down)
        blocks[i] = test_decoder.Block(norm, attention, scale, ffn)
    return test_decoder.Decoder(64, 512, 5, 512, 1e-5, embedding, take(64), blocks)


def compare(runner, path, model, prompt, baseline=None):
    """Compare every prompt logit and require identical temperature-zero IDs."""
    actual, ids = test_model.run_model(runner, path, prompt, 2)
    expected = test_decoder.reference(model, prompt)
    reference_ids = test_greedy.reference(model, prompt, 4, 2)
    if len(expected) != len(actual) or ids != reference_ids:
        raise ValueError((ids, reference_ids))
    errors = [abs(a-b) for a, b in zip(actual, expected)]
    if any(not math.isfinite(e) or e > 1e-5*(1+abs(b)) for e, b in zip(errors, expected)):
        raise ValueError(f'logit mismatch, maximum error {max(errors)}')
    result = dict(prompt=prompt, logits=len(actual), max_absolute_error=max(errors),
                max_relative_error_nonzero=max(e/abs(b) for e, b in zip(errors, expected) if b),
                c_ids=ids, python_ids=reference_ids)

    # Compare the same C implementation on both files separately from parity.
    if baseline:
        scores, fp32_ids = test_model.run_model(runner, baseline, prompt, 2)
        delta = [abs(a-b) for a, b in zip(actual, scores)]
        if len(scores) != len(actual) or not all(map(math.isfinite, delta)):
            raise ValueError('invalid FP32 comparison')
        result.update(mean_absolute_error=math.fsum(errors) / len(errors),
                      vs_fp32=dict(ids=fp32_ids, ids_match=ids == fp32_ids,
                                   mean_absolute_error=math.fsum(delta) / len(delta),
                                   max_absolute_error=max(delta)))
    return result


def main(folder, int8=False, int4=False):
    """Verify the inputs against the export manifest before running native code."""
    baseline = folder / 'stories260K.manti'
    suffix = '-int4' if int4 else '-int8' if int8 else ''
    path = folder / f'stories260K{suffix}.manti'
    source = (folder / 'stories260K.bin').read_bytes()
    manifest = json.loads(path.with_suffix('.json').read_text())
    for data, key in [(source, 'source_sha256'), (path.read_bytes(), 'sha256'),
                      ((folder / 'tok512.bin').read_bytes(), 'tokenizer_sha256')]:
        if hashlib.sha256(data).hexdigest() != manifest[key]:
            raise ValueError(key)
    model = original(source)
    if int8 or int4:
        test_decoder.quantized_reference(model, int4=int4)
        # Pin the FP32 baseline as well so the reported comparison is reproducible.
        record = test_model.ROOT / 'benchmarks/results/2026-12-19_desktop_stories260k.json'
        fp32 = json.loads(record.read_text())['manifest']
        if hashlib.sha256(baseline.read_bytes()).hexdigest() != fp32['sha256']:
            raise ValueError('FP32 baseline mismatch')
    with tempfile.TemporaryDirectory() as temp:
        runner = test_model.build_runner(temp)
        runs = [compare(runner, path, model, prompt, baseline if int8 or int4 else None)
                for prompt in ([1], [1, 4, 7])]
    # Record the actual compiler and host alongside the measured differences.
    cc = shlex.split(os.getenv('CC', 'cc'))
    compiler = subprocess.check_output([*cc, '--version'], text=True).splitlines()[0]
    report = dict(environment='desktop', platform=platform.system(),
                          machine=platform.machine(), compiler=compiler,
                          python=platform.python_version(), manifest=manifest,
                          sanitizers=bool(os.getenv('MANTI_SANITIZE')),
                          tolerance='1e-5 * (1 + abs(reference))', eos=2,
                          max_new_tokens=4, runs=runs)
    if int8 or int4:
        report.update(fp32_sha256=fp32['sha256'], fp32_bytes=baseline.stat().st_size)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument('--int4', action='store_true')
    precision.add_argument('--int8', action='store_true')
    args = parser.parse_args()
    main(args.folder, args.int8, args.int4)
