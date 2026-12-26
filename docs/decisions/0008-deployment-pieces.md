# ADR 0008 · Mantı v0.1 desktop deployment and byte pieces

Accepted for [Step 35](../step35.md) on 2026-12-26.

## Context

The trained checkpoint uses the tied decoder and tensor order already
supported by [FP32](0001-model-format.md), INT8 and INT4. Its 66,086,400
FP32 payload bytes exceed the original 32 MiB parser cap. The external
stories260K vocabulary has different special IDs, dummy-space rules and
byte markers. Reusing its decoder would change Mantı text.

## Decision

Keep the three model formats unchanged. Permit up to 64 MiB of FP32
payload when `size_t` is wider than 32 bits. Retain the 32 MiB cap on all
32-bit targets and all quantized models. Dimensions, CRC and finite-value
checks still apply. A parser bound says nothing about physical headroom.

Use a separate, decode-only file called `manti.pieces` with magic
`MP01` (four ASCII bytes). IDs 0 and 1 are BOS and EOS. For IDs 2 through
4095 in order, write one unsigned length byte followed by 1–15 raw bytes.
There is no terminator or padding. The reader checks the exact file size
(25,408 bytes), every span, complete consumption and the frozen CRC-32
`3039430b`. Each manifest also pins the SHA-256 of this file and the
original tokenizer JSON. Changing the vocabulary requires a new reviewed
table and reader identity.

Skip a leading BOS, reject misplaced BOS, stop at EOS and preserve all
other bytes, including leading spaces, NUL and invalid UTF-8. The raw
API reports length separately. Text display is a caller responsibility.

## Alternatives and consequences

Embedding the training JSON parser and merge rules in the runtime would
bring forward Step 37. This indexed table needs 8,188 bytes for offsets
plus the file, with one allocation. It supports fixed IDs and generated
text. It lacks merge ranks and cannot encode typed prompts. The desktop
app selects the appropriate reader by vocabulary size. Each reader
validates its own format. The PSP app still runs the external baseline.
