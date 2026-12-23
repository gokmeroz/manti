# ADR 0002 · Row-scaled INT8 models for issue #39

2026-12-23 · Step 25 · Implemented on desktop

## Context

The PSP reads sequentially. Its loader needs to bound the entire allocation
from a small header and keep the model compressed while decoding. The scalar
kernel takes a contiguous signed matrix and a separate array of FP32 scales.
The tied output projection and embedding lookup must share the same storage.

## Decision

Keep [ADR 0001](0001-model-format.md) byte-for-byte for FP32. Add a second
format version for this specific mix of INT8 matrices and FP32 vectors.
The new reader accepts only the two tuples below. The existing v1 reader
rejects v2 during header validation. To migrate, export again from the
verified original checkpoint. Keep the FP32 artifact for comparison.

### Header

Use the same 64 bytes as v1. Decode fields explicitly as little-endian
uint32 values except for the four magic bytes. Offsets are zero-based.

| Byte offset | Field | Required value |
|---|---|---|
| 0 | Magic | ASCII `MNTI` |
| 4, 8, 12 | Version, architecture, precision profile | (1, 1, 1) for FP32 or (2, 1, 2) for row-scaled INT8 |
| 16, 20, 24, 28, 32, 36, 40 | D, F, L, H, G, V, T | Width, FFN width, layers, query heads, KV heads, vocabulary, context |
| 44 | Payload offset | 64 |
| 48 | Payload bytes | Exact derived size, including padding |
| 52, 56 | Reserved | Both zero |
| 60 | CRC-32 | zlib CRC of bytes 0–59 followed by the entire payload, including padding |

### Version 2 payload

Let K = (D / H) × G. Write each group across all L layers in increasing
layer order before starting the next group. Each matrix, including each
layer's projection, has its own scale array.

| Group in file order | Shape per occurrence | Occurrences |
|---|---|---|
| Tied embedding and output | V × D | 1 |
| Attention RMSNorm | D | L |
| Query | D × D | L |
| Key | K × D | L |
| Value | K × D | L |
| Attention output | D × D | L |
| FFN RMSNorm | D | L |
| Gate | F × D | L |
| Down | D × F | L |
| Up | F × D | L |
| Final RMSNorm | D | 1 |

Every RMSNorm vector contains D finite little-endian IEEE binary32 values.
For each R × C matrix beginning at byte B, use the following layout.

| Start | Bytes | Contents |
|---|---:|---|
| B | 4R | R positive finite little-endian binary32 scales in row order |
| B + 4R | RC | Two's complement signed bytes in row-major order, no gaps between rows |
| B + 4R + RC | (4 − (RC mod 4)) mod 4 | Zero bytes to align the next group or matrix to four bytes |

Follow the [Step 23 reference](../int8.md) for rounding and saturation.
Use scale 1 for a zero source row. Reject code −128 on disk even though
the general C kernel accepts it. Reconstruct weight (r, c) as
`FP32(scale[r] × code[r*C+c])`. Reject scales that produce nonfinite
weights with the stored codes. Keep activations and accumulation in FP32.
Embedding lookup reconstructs only the selected row. The output head uses
the same codes and scales through the INT8 matvec kernel.

For example, a 2 × 3 down projection with scales 0.5 and 0.25 and rows
[-127, 0, 127] and [1, -2, 127] occupies 16 bytes. The last two bytes
are padding. The second row begins immediately after the first.

```text
00 00 00 3f  00 00 80 3e  81 00 7f  01 fe 7f  00 00
```

### Loading and failure behavior

1. Check the header and v1 bounds before division or allocation. Require
   positive dimensions, D ≤ 1024, F ≤ 4096, L ≤ 32, V ≤ 32768 and T ≤ 512.
   H divides D, D/H is even and G divides H.
2. Derive all spans using checked 64-bit arithmetic. Reject a mismatched
   payload length, payload over 32 MiB, a file length other than exactly
   64 + payload bytes, or any allocation that exceeds SIZE_MAX. Check
   layer view storage separately. No file-supplied tensor offsets exist.
3. Stream into bounded, privately owned storage. Validate scales, codes,
   reconstruction range, norms and padding while reading. Check the CRC
   over serialized bytes. Publish decoder views only after all checks pass.
   On error, including a short read or allocation failure, release partial
   storage and leave the caller's empty model reusable.
4. Test malformed payloads with recomputed CRCs to exercise semantic checks
   independently of checksum failure. Retain v1 regression tests.

### Export and verification

Write `stories260K-int8.manti` and a sibling `stories260K-int8.json`.
Preserve the v1 manifest's source ID, revision, license, source and tokenizer
hashes, tokenizer name, architecture, dimensions and parameter count. Record
version 2, matrix and norm precisions, scale type and axis, code range,
rounding rule, actual file length and SHA-256 of the complete artifact.
The vocabulary stays external. Keep third-party assets out of Git.

For stories260K the calculated size is 64 header bytes + 259,328 codes +
14,048 scale bytes + 2,816 norm bytes + zero padding = **276,256 bytes**.
The [desktop export](../../benchmarks/results/2026-12-23_desktop_int8.json) matches this size. Compare both fixed prompts against
independent Python INT8 logits and greedy IDs, then report differences
from FP32 separately. PSP memory and speed require Step 26 measurements.

## Alternatives and consequences

* A GGUF subset offers named tensors and existing tooling. Supporting this
  exact per-row FP32 scale convention would require an agreed encoding
  and additional metadata parsing. We make no GGUF compatibility claim.
* A tensor directory permits arbitrary precision choices but adds offset,
  overlap and shape checks. The fixed profile gives up that flexibility
  and derives all spans from the header.
* Interleaving scales with rows would break the existing kernel's contiguous
  code layout. Separate arrays let the loader expose both views directly.
  INT4 will require its own explicit layout decision.
