"""Export pinned local TinyLlamas assets or inspect the FP32 or INT8 deployment."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

import int8_reference as i8

# Only accept the reviewed legacy binary and its corresponding vocabulary.
REVISION = '0bd21da7698eaf29a0d7de3992de8a46ef624add'
SOURCE = 'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696'
TOKENIZER = '037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312'
SHAPE = (64, 172, 5, 8, 4, 512, 512)
PARAMETERS = 260032


def digest(data):
    """Return the SHA-256 of the exact bytes read or written."""
    return hashlib.sha256(data).hexdigest()


def pack(payload, int8=False, shape=SHAPE):
    """Serialize the profile and cover header and payload with one CRC."""
    version = 2 if int8 else 1
    header = struct.pack('<4s14I', b'MNTI', version, 1, version, *shape,
                         64, len(payload), 0, 0)
    return header + struct.pack('<I', zlib.crc32(header + payload)) + payload


def quantize(payload, shape):
    """Convert legacy grouped FP32 tensors into the aligned ADR 0002 payload."""
    d, f, layers, heads, groups, vocab, _ = shape
    k = d // heads * groups
    offset = 0
    result = bytearray()

    def matrix(rows, cols):
        """Emit scales before contiguous signed codes, padding only at the end."""
        nonlocal offset
        codes = bytearray()
        for _ in range(rows):
            values = struct.unpack_from(f'<{cols}f', payload, offset)
            offset += cols * 4
            scale, row = i8.quantize_row(values)
            # Reject a scale whose largest stored weight overflows on expansion.
            i8.fp32(scale * max(map(abs, row)))
            result.extend(struct.pack('<f', scale))
            codes.extend(struct.pack(f'<{cols}b', *row))
        result.extend(codes)
        result.extend(bytes(-len(codes) % 4))

    def norms(count):
        """Keep finite normalization vectors in the original FP32 representation."""
        nonlocal offset
        for value in struct.unpack_from(f'<{count}f', payload, offset):
            i8.fp32(value)
        result.extend(payload[offset:offset + count * 4])
        offset += count * 4

    # Each projection group contains all layers. Down precedes up on disk.
    matrix(vocab, d)
    norms(layers * d)
    for rows in (d, k, k, d):
        for _ in range(layers):
            matrix(rows, d)
    norms(layers * d)
    for rows, cols in ((f, d), (d, f), (f, d)):
        for _ in range(layers):
            matrix(rows, cols)
    norms(d)
    if offset != len(payload):
        raise ValueError('unexpected tensor lengths')
    return result


def inspect(data, int8=False):
    """Check pinned sizes and CRC after comparison with the rebuilt export."""
    if len(data) != (276256 if int8 else 64 + PARAMETERS * 4) or data != pack(data[64:], int8):
        raise ValueError('invalid stories260K deployment file')
    report = dict(source='karpathy/tinyllamas/stories260K/stories260K.bin',
                revision=REVISION, license='MIT', source_sha256=SOURCE,
                tokenizer='tok512.bin', tokenizer_sha256=TOKENIZER,
                architecture='tied Llama GQA', precision='FP32', parameters=PARAMETERS,
                dimensions=dict(zip('width ffn layers heads kv_heads vocab context'.split(), SHAPE)),
                format_version=1, bytes=len(data), sha256=digest(data))
    if int8:
        report.update(format_version=2, precision='INT8', norms='FP32',
                      scales='FP32 per output row', code_range=[-127, 127],
                      rounding='nearest, ties to even')
    return report


def export(folder, int8=False):
    """Replace the legacy header and discard two precomputed RoPE tables."""
    source = (folder / 'stories260K.bin').read_bytes()
    vocab = (folder / 'tok512.bin').read_bytes()
    if digest(source) != SOURCE or digest(vocab) != TOKENIZER:
        raise ValueError('unexpected checkpoint or tokenizer SHA-256')
    # Each cached position contains head_dim / 2 cosines and as many sines.
    if len(source) != 28 + 4 * (PARAMETERS + 512 * 8) or source[:28] != struct.pack('<7i', *SHAPE):
        raise ValueError('unexpected legacy layout')
    payload = source[28:28 + PARAMETERS * 4]
    return pack(quantize(payload, SHAPE) if int8 else payload, int8)


def main():
    """With --export, create the model and JSON sidecar in the asset directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--export', action='store_true')
    parser.add_argument('--int8', action='store_true', help='use the separate v2 artifact')
    args = parser.parse_args()
    path = args.folder / ('stories260K-int8.manti' if args.int8 else 'stories260K.manti')
    expected = export(args.folder, args.int8)
    if args.export:
        path.write_bytes(expected)
    # Rebuild from pinned inputs so editing both file and sidecar cannot mask a change.
    data = path.read_bytes()
    if data != expected:
        raise ValueError('deployment does not match the pinned checkpoint')
    report = json.dumps(inspect(data, args.int8), indent=2) + '\n'
    if args.export:
        path.with_suffix('.json').write_text(report)
    elif json.loads(report) != json.loads(path.with_suffix('.json').read_text()):
        raise ValueError('manifest mismatch')
    print(report, end='')


if __name__ == '__main__':
    main()
