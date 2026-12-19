"""Compare a local deployment file with the original legacy weights and print JSON."""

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
import sys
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


def compare(runner, path, model, prompt):
    """Compare every prompt logit and require identical temperature-zero IDs."""
    actual, ids = test_model.run_model(runner, path, prompt, 2)
    expected = test_decoder.reference(model, prompt)
    reference_ids = test_greedy.reference(model, prompt, 4, 2)
    if len(expected) != len(actual) or ids != reference_ids:
        raise ValueError((ids, reference_ids))
    errors = [abs(a-b) for a, b in zip(actual, expected)]
    if any(not math.isfinite(e) or e > 1e-5*(1+abs(b)) for e, b in zip(errors, expected)):
        raise ValueError(f'logit mismatch, maximum error {max(errors)}')
    return dict(prompt=prompt, logits=len(actual), max_absolute_error=max(errors),
                max_relative_error_nonzero=max(e/abs(b) for e, b in zip(errors, expected) if b),
                c_ids=ids, python_ids=reference_ids)


def main(folder):
    """Verify the inputs against the export manifest before running native code."""
    path = folder / 'stories260K.manti'
    source = (folder / 'stories260K.bin').read_bytes()
    manifest = json.loads(path.with_suffix('.json').read_text())
    for data, key in [(source, 'source_sha256'), (path.read_bytes(), 'sha256'),
                      ((folder / 'tok512.bin').read_bytes(), 'tokenizer_sha256')]:
        if hashlib.sha256(data).hexdigest() != manifest[key]:
            raise ValueError(key)
    model = original(source)
    with tempfile.TemporaryDirectory() as temp:
        runner = test_model.build_runner(temp)
        runs = [compare(runner, path, model, prompt) for prompt in ([1], [1, 4, 7])]
    # Record the actual compiler and host alongside the measured differences.
    cc = shlex.split(os.getenv('CC', 'cc'))
    compiler = subprocess.check_output([*cc, '--version'], text=True).splitlines()[0]
    print(json.dumps(dict(environment='desktop', platform=platform.system(),
                          machine=platform.machine(), compiler=compiler,
                          python=platform.python_version(), manifest=manifest,
                          sanitizers=bool(os.getenv('MANTI_SANITIZE')),
                          tolerance='1e-5 * (1 + abs(reference))', eos=2,
                          max_new_tokens=4, runs=runs), indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
