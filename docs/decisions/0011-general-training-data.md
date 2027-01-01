# ADR 0011 · Training data for general-language Mantı

**Status:** Accepted on 2026-12-30. The owner chose the standard plan and
asked for a separate tokenizer comparison. No training split has been
prepared and no training is authorized. Measurements are in
[Step 45](../step45.md).

## Context

The owner expects Mantı to give direct answers, explain simple ideas,
follow instructions and continue stories. The first checkpoint
([ADR 0004](0004-training-data.md)) saw only SimpleStories and scored 0 of
24 on the [Step 44](../step44.md) development prompts. The next checkpoint
keeps the 16,521,600-parameter decoder ([ADR 0006](0006-decoder.md)) and its
256-position context, so data must fit a small model and short windows.

## Decision

1. Use the **standard plan** in
   [step45_mix.json](../../benchmarks/configs/step45_mix.json). The owner
   accepted its share-alike sources. The permissive plan stays in the file
   for reference only.
2. Pin every source to the revision and file hashes in
   [step45_survey.py](../../tools/step45_survey.py).
3. Pack documents into 256-position windows. Keep a question-answer or
   instruction pair only if it fits whole.
4. Repeat no source more than three times. Recompute available tokens
   after exclusions and holdouts. The [January audit](../../benchmarks/results/2027-01-01_step45_overlap.json)
   found a 777-token gap in the initial pair allocation before the Dolly holdout.
5. Drop every training document that matches a protected prompt under
   [decontaminate.py](../../training/data/decontaminate.py). Protect the
   Step 44 prompts now, and the private test set once it exists.
6. Never train on the held-out splits listed in Step 45. Leave questions
   repeated from training out of scores.

## Alternatives

- **Stories only (ADR 0004).** Measured at 0 of 24 in Step 44.
- **Broad web text only (FineWeb-Edu).** Plenty of text under an
  attribution license. Adult web vocabulary costs 0.364 tokens per byte,
  and it has no question-answer pairs.
- **Large synthetic instruction mixtures (SmolTalk, Tulu 3, Alpaca).**
  Excluded by non-commercial terms, the Llama 3.1 naming clause or
  third-party model outputs.
- **Retrain the tokenizer first.** Probably needed, since the v0.1 tokenizer
  spends 0.35–0.47 tokens per byte on these sources against 0.239 on
  stories. Kept as a separate decision so its effect can be measured alone.

## Consequences

- The standard plan includes CC BY-SA sources. Review licensing and
  attribution requirements before any release.
- Both plans keep SimpleStories. The OpenAI terms question in ADR 0004
  still applies.
- Fitting human instruction pairs total 1.68M tokens. Instruction following
  will likely stay weak unless the context grows or an approved teacher
  experiment adds data.
- All raw data stays in the ignored `data/` directory. Git holds scripts,
  pins, records and tests only.
