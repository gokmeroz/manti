# ADR 0003 · Blockwise INT4 for issue #41

2026-12-24 · Step 27 · Desktop

## Context

With seven positive levels, one scale per row can leave small weights near
zero when another part of the row contains a large value. Smaller groups
let each part use its own range. The loader still needs to predict the full
allocation before reading the payload and keep the tied table compressed.

## Decision

Use the [ADR 0002](0002-int8-model-format.md) header, CRC, shape bounds,
32 MiB payload cap, group order and finite FP32 norms. The new tuple at
offsets 4, 8 and 12 is (3, 1, 3). Keep v1 and v2 byte-compatible. Export
v3 from the original FP32 source. Earlier readers reject v3.

For each R × C matrix, split each row into groups of 32 consecutive columns.
Let B = ceil(C / 32) and N = R × B. Write N little-endian IEEE binary32
scales, then N groups of 16 bytes each. Both arrays use row-major block
order. Block b of row r has index r × B + b. Each matrix consumes 20N bytes
and ends on a four-byte boundary. There are no extra alignment bytes.

1. Reject nonfinite FP32 inputs. For each block take the largest absolute
   weight m. Store s = FP32(m / 7), or 1 for a zero block. Reject a
   nonpositive or nonfinite stored scale, including underflow to zero.
2. Divide each weight by the stored scale in binary64. Round to nearest
   integer with ties to even and saturate to [−7, 7].
3. Store each signed code in four-bit two's complement. Even positions
   take bits 0–3 and odd positions take bits 4–7. Fill every unused nibble
   in the last block of each row with zero, including the high half of an
   odd final byte. For example, [−7, 7, −1] uses scale bytes
   `00 00 80 3f` and code bytes `79 0f` followed by fourteen zero bytes.
4. Reconstruct each weight as FP32(s × code). Reject reserved nibble 8
   (−8), nonzero padding, invalid scales and nonfinite reconstructions.
   Validate every block after the CRC and before publishing any view.
   Short reads and incorrect lengths follow the existing cleanup path.

The embedding kernel expands only the requested row. Projections multiply
each reconstructed weight by its activation and accumulate left to right
in FP32. The public C views now use `profile` in place of `int8`.
Use MANTI_FP32, MANTI_INT8 or MANTI_INT4 for borrowed views. The caller
must validate borrowed storage before invoking the scalar kernels.

## Alternatives and consequences

FP32 scales avoid a half-precision conversion path on PSP. Each full block
costs five bits per weight including its scale. Compact tails could reduce
padding but would complicate addressing. For stories260K the 172-column
down projections leave 20 unused codes per row. The 8,304 blocks include
3,200 bytes of padding. Together with 2,816 norm bytes and a 64-byte header,
the [file](../../benchmarks/results/2026-12-24_desktop_int4.json) totals
168,960 bytes. Short rows can cost more than FP32.

See the [desktop checks](../desktop-model.md#step-27--verify-int4-on-desktop)
for the independent reference, tolerances and observed differences.
Hardware performance and held-out quality remain open for Step 28.
