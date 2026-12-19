"""Export pinned local TinyLlamas assets or inspect the resulting FP32 file."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

# Only accept the reviewed legacy binary and its corresponding vocabulary.
REVISION = '0bd21da7698eaf29a0d7de3992de8a46ef624add'
SOURCE = 'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696'
TOKENIZER = '037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312'
SHAPE = (64, 172, 5, 8, 4, 512, 512)
PARAMETERS = 260032
HEADER = struct.pack('<4s14I', b'MNTI', 1, 1, 1, *SHAPE, 64, PARAMETERS * 4, 0, 0)


def digest(data):
    """Return the SHA-256 of the exact bytes read or written."""
    return hashlib.sha256(data).hexdigest()


def pack(payload):
    """Cover all header fields except the checksum itself and all weights."""
    return HEADER + struct.pack('<I', zlib.crc32(HEADER + payload)) + payload


def inspect(data):
    """Require the exact baseline layout and checksum."""
    if len(data) != 64 + PARAMETERS * 4 or data != pack(data[64:]):
        raise ValueError('invalid stories260K deployment file')
    return dict(source='karpathy/tinyllamas/stories260K/stories260K.bin',
                revision=REVISION, license='MIT', source_sha256=SOURCE,
                tokenizer='tok512.bin', tokenizer_sha256=TOKENIZER,
                architecture='tied Llama GQA', precision='FP32', parameters=PARAMETERS,
                dimensions=dict(zip('width ffn layers heads kv_heads vocab context'.split(), SHAPE)),
                format_version=1, bytes=len(data), sha256=digest(data))


def export(folder):
    """Replace the legacy header and discard two precomputed RoPE tables."""
    source = (folder / 'stories260K.bin').read_bytes()
    vocab = (folder / 'tok512.bin').read_bytes()
    if digest(source) != SOURCE or digest(vocab) != TOKENIZER:
        raise ValueError('unexpected checkpoint or tokenizer SHA-256')
    # Each cached position contains head_dim / 2 cosines and as many sines.
    if len(source) != 28 + 4 * (PARAMETERS + 512 * 8) or source[:28] != struct.pack('<7i', *SHAPE):
        raise ValueError('unexpected legacy layout')
    return pack(source[28:28 + PARAMETERS * 4])


def main():
    """With --export, create the model and JSON sidecar in the asset directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    path = args.folder / 'stories260K.manti'
    expected = export(args.folder)
    if args.export:
        path.write_bytes(expected)
    # Rebuild from pinned inputs so editing both file and sidecar cannot mask a change.
    data = path.read_bytes()
    if data != expected:
        raise ValueError('deployment does not match the pinned checkpoint')
    report = json.dumps(inspect(data), indent=2) + '\n'
    if args.export:
        path.with_suffix('.json').write_text(report)
    elif json.loads(report) != json.loads(path.with_suffix('.json').read_text()):
        raise ValueError('manifest mismatch')
    print(report, end='')


if __name__ == '__main__':
    main()
