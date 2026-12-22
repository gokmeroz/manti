"""Generate deterministic INT8 projection fixtures on stdout using Python only."""

import json
import math
import struct


def fp32(value):
    """Round to finite binary32, rejecting unrepresentable model values."""
    try:
        result, = struct.unpack("<f", struct.pack("<f", value))
    except OverflowError as error:
        raise ValueError("FP32 overflow") from error
    if not math.isfinite(result):
        raise ValueError("non-finite FP32 value")
    return result


def checked_scale(value):
    """Validate the stored precision, including underflow to zero."""
    scale = fp32(value)
    if scale <= 0:
        raise ValueError("scale must be positive")
    return scale


def encode(value, scale):
    """Round the binary64 quotient to nearest even and saturate symmetrically."""
    return max(-127, min(127, round(fp32(value) / checked_scale(scale))))


def quantize_row(row):
    """Return one FP32 scale and the signed codes for a nonempty row."""
    values = [fp32(x) for x in row]
    peak = max(map(abs, values))
    # Give an all-zero row a valid divisor and an exact reconstruction.
    scale = checked_scale(peak / 127) if peak else 1.0
    return scale, [encode(x, scale) for x in values]


def fixture():
    """Include exact ties, a zero row, a constant row and fractional scales."""
    rows = [[127, -127, 0.5, -1.5, 2.5], [0] * 5, [-0.25] * 5,
            [0.3, -0.77, 1.1, -0.01, 2.2]]
    vector = list(map(fp32, [0.2, -0.7, 1.5, -0.125, 0.01]))
    scales, codes = zip(*(quantize_row(row) for row in rows))
    # Expand the matrix independently of C and sum in high precision so
    # kernel accumulation error is separate from quantization error.
    weights = [[fp32(q * s) for q in row] for s, row in zip(scales, codes)]
    outputs = [math.fsum(w * x for w, x in zip(row, vector)) for row in weights]
    return dict(source=rows, scales=list(scales), codes=list(codes),
                weights=weights, vector=vector, outputs=outputs)


if __name__ == "__main__":
    print(json.dumps(fixture(), indent=2, allow_nan=False))
