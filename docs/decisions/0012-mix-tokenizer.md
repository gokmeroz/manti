# ADR 0012 · Tokenizer for the standard-mix checkpoint

**Status:** Proposed on 2026-12-30. Comparison reviewed 2027-01-01. The owner has not chosen a tokenizer. Measurements are in [Step 46](../step46.md).

## Context

[ADR 0005](0005-tokenizer.md) froze a 4,096-piece byte-level BPE trained on
SimpleStories alone. It chose 4,096 over 8,192 because 8,192 saved only
4.2% of story tokens. The owner has since chosen the broader standard mix
([ADR 0011](0011-general-training-data.md)). On that mix, v0.1 spends 0.373
tokens per byte, and 0.481 on Simple English Wikipedia.

## Decision (proposed)

Consider the **8,192-piece candidate trained on the standard-mix corpus**
(SHA-256 `6b660047016e662c1fc58029af0f1a30c4be1ccff97ef9fd14c52a73ffab47c3`)
as `manti-v0.2` pending the owner's choice. Keep the Step 30 split rule,
byte alphabet and specials.

The [Step 47 desktop pilot](../step47.md) on 2027-01-02 found 10.2% higher
median source bytes/s for Mix 8,192 at a cost of 53.25 MiB more median
peak RSS. Pooled throughput favored Mix 4,096. The short trials leave
sustained training speed uncertain.

## Alternatives

- **Keep v0.1.** No runtime work, but 37% more tokens across the mix than
  the 8,192 candidate (0.373 against 0.272 tokens per byte), and 27,619
  SQuAD pairs fit compared with 63,399 for Mix 8,192.
- **Mix 4,096** (`f5b0fa6a…0505c0`). Keeps the parameter count and the
  MB01 size. It uses 18% fewer tokens than v0.1, but 5.9% more on stories, and the
  pieces table still needs a new pin and a 16-byte limit.
- **Larger vocabularies.** Untested. Each additional piece adds 384
  parameters to the tied embedding table.

## Consequences

- The decoder grows from 16,521,600 to 18,094,464 parameters.
- `runtime/src/pieces.c` and `runtime/src/encoder.c` need new sizes, a
  32-byte piece limit and new CRC pins, with parity tests like Step 37.
- PSP memory and decode speed must be measured again with the new export.
- Every token count, perplexity and Step 44 comparison after this change
  is relative to the new tokenizer. Use bits per byte across tokenizers.
- The v0.1 tokenizer, checkpoint and PSP app stay unchanged.
