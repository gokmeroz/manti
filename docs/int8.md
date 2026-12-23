# Symmetric INT8 reference

Each row of the weight matrix has one positive FP32 scale. Store codes in
row-major order and scales in row order. Inputs and outputs remain FP32.
See [ADR 0002](decisions/0002-int8-model-format.md) for the version 2
deployment layout and FP32 compatibility rules.

Round finite source weights to FP32. For each nonempty row take the largest
absolute value and divide by 127 in binary64, then round the scale to FP32.
Use scale 1 for an all-zero row. Reject nonfinite values, FP32 overflow and
scales that are zero or negative after conversion.

Divide each FP32 weight by its stored scale in binary64, round to the nearest
integer with ties to even, then clamp to [-127, 127]. Zero maps to zero.
The exporter reserves -128 for symmetry. The C arithmetic kernel accepts
the entire signed byte range. Reconstruct each weight as FP32(code × scale).

Regenerate the saved inputs, codes, scales, reconstructed weights and
high-precision dot products from the repository root.

```sh
python3 -B tools/int8_reference.py > tests/fixtures/int8.json
python3 -B -m unittest discover -s tests -p test_int8_reference.py
python3 -B tests/test_matvec_i8.py -v
```

The C test requires exact agreement for every reconstructed weight. For
the five-term fixture, each product passes through at most five FP32 rounding
steps including accumulation. Allow six unit roundoffs (6 × 2⁻²⁴) times
the sum of absolute products against Python's high-precision sum. This bound
is specific to the fixture and measures arithmetic error after quantization.
