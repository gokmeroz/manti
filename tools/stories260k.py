"""Export pinned local TinyLlamas assets or inspect the FP32, INT8 or INT4 deployment."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

# Support both the legacy script entry point and the Mantı package exporter.
if __package__:
    from . import int8_reference as i8
else:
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


def pack(payload, int8=False, shape=SHAPE, *, int4=False):
    """Serialize the profile and cover header and payload with one CRC."""
    if int8 and int4:
        raise ValueError('select one deployment profile')
    version = 3 if int4 else 2 if int8 else 1
    header = struct.pack('<4s14I', b'MNTI', version, 1, version, *shape,
                         64, len(payload), 0, 0)
    return header + struct.pack('<I', zlib.crc32(header + payload)) + payload


def encode_i4(value, scale):
    """Round in binary64 after FP32 storage and saturate to the symmetric range."""
    return min(7, max(-7, round(i8.fp32(value) / i8.checked_scale(scale))))


def block_i4(values):
    """Encode 1–32 weights. Pad with zero codes and put even indices low."""
    if not 1 <= len(values) <= 32:
        raise ValueError('invalid INT4 block length')
    values = list(map(i8.fp32, values))
    peak = max(map(abs, values))
    scale = i8.checked_scale(peak / 7) if peak else 1.0
    codes = [encode_i4(x, scale) for x in values]
    i8.fp32(scale * max(map(abs, codes)))
    codes.extend([0] * (32 - len(values)))
    return scale, bytes((lo & 15) | ((hi & 15) << 4)
                        for lo, hi in zip(codes[::2], codes[1::2]))


def quantize(payload, shape, *, int4=False):
    """Convert legacy grouped FP32 tensors into the aligned ADR 0002 or 0003 payload."""
    d, f, layers, heads, groups, vocab, _ = shape
    k = d // heads * groups
    offset = 0
    result = bytearray()

    def matrix(rows, cols):
        """Emit all scales before codes. INT4 pads each partial block."""
        nonlocal offset
        codes = bytearray()
        for _ in range(rows):
            values = struct.unpack_from(f'<{cols}f', payload, offset)
            offset += cols * 4
            if int4:
                for start in range(0, cols, 32):
                    scale, packed = block_i4(values[start:start + 32])
                    result.extend(struct.pack('<f', scale))
                    codes.extend(packed)
                continue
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


def inspect(data, int8=False, *, int4=False):
    """Check pinned sizes and CRC after comparison with the rebuilt export."""
    size = 168960 if int4 else 276256 if int8 else 64 + PARAMETERS * 4
    if len(data) != size or data != pack(data[64:], int8, int4=int4):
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
    if int4:
        report.update(format_version=3, precision='INT4', norms='FP32',
                      scales='FP32 per row block', block_size=32, code_range=[-7, 7],
                      nibble_order='low first', padding='zero to 32 per row',
                      rounding='nearest, ties to even')
    return report


def export(folder, int8=False, *, int4=False):
    """Replace the legacy header and discard two precomputed RoPE tables."""
    source = (folder / 'stories260K.bin').read_bytes()
    vocab = (folder / 'tok512.bin').read_bytes()
    if digest(source) != SOURCE or digest(vocab) != TOKENIZER:
        raise ValueError('unexpected checkpoint or tokenizer SHA-256')
    # Each cached position contains head_dim / 2 cosines and as many sines.
    if len(source) != 28 + 4 * (PARAMETERS + 512 * 8) or source[:28] != struct.pack('<7i', *SHAPE):
        raise ValueError('unexpected legacy layout')
    payload = source[28:28 + PARAMETERS * 4]
    if int8 or int4:
        payload = quantize(payload, SHAPE, int4=int4)
    return pack(payload, int8, int4=int4)


def main():
    """With --export, create the model and JSON sidecar in the asset directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--export', action='store_true')
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument('--int4', action='store_true', help='use the separate v3 artifact')
    precision.add_argument('--int8', action='store_true', help='use the separate v2 artifact')
    args = parser.parse_args()
    suffix = '-int4' if args.int4 else '-int8' if args.int8 else ''
    path = args.folder / f'stories260K{suffix}.manti'
    expected = export(args.folder, args.int8, int4=args.int4)
    if args.export:
        path.write_bytes(expected)
    # Rebuild from pinned inputs so editing both file and sidecar cannot mask a change.
    data = path.read_bytes()
    if data != expected:
        raise ValueError('deployment does not match the pinned checkpoint')
    report = json.dumps(inspect(data, args.int8, int4=args.int4), indent=2) + '\n'
    if args.export:
        path.with_suffix('.json').write_text(report)
    elif json.loads(report) != json.loads(path.with_suffix('.json').read_text()):
        raise ValueError('manifest mismatch')
    print(report, end='')


if __name__ == '__main__':
    main()
