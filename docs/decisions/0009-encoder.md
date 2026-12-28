# ADR 0009 · Frozen byte-pair merges for Mantı v0.1

[Step 37](../step37.md) · 2026-12-28

## Context

[MP01](0008-deployment-pieces.md) gives the bytes of each ID. Multiple
segmentations can produce the same bytes. Encoding needs the training
split rule and ranked pairs to select the correct sequence.

## Decision

Keep MP01 and the model files unchanged. Generate a separate
`manti.merges` from the SHA-256-pinned tokenizer with
[export_merges.py](../../tools/export_merges.py). MB01 has exactly 23,544
bytes. All integer fields are unsigned 16-bit little-endian without padding.

| Offset | Contents |
| ---: | --- |
| 0 | Four ASCII bytes `MB01` |
| 4 | 256 IDs indexed by raw byte, a permutation of 2 through 257 |
| 516 | 3,838 triples of left ID, right ID and result ID, strictly sorted by numeric (left, right) |

The exporter verifies that result ID equals 258 plus the zero-based
training rank. The reader checks the magic, file length, vocabulary size
(4,096), complete read, alphabet permutation and pair order. Each result
from 258 through 4095 occurs once. Each operand must be at least 2 and
less than its result. A pinned whole-file CRC-32 of `5486d02f` detects
accidental changes. Verify deployment identity separately with the
[recorded SHA-256](../../benchmarks/results/2026-12-28_step37_encoder.json).
A different tokenizer requires a reviewed reader identity. A change to
the format or ranking rule requires a new version.

## Alternatives and consequences

A combined table would require replacing the decoder files on existing
installations. Parsing tokenizer JSON on the device would add a parser
and string conversion. MB01 lets the encoder binary-search the file bytes
directly with one allocation. Repeated pair scans favor short prompts
and can cost more on long runs. The caller reserves two scratch bytes per
input byte. It sets the output limit and handles BOS and EOS explicitly.
