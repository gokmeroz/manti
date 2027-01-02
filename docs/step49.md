# Step 49 — Recount the standard training mix

**Three passes over the remaining data cannot supply 2,226,258 of the
330,432,000 planned targets.** NQ-Open is short by 2,012,862 and ARC by
213,396. Under the frozen manti-v0.2 tokenizer, all other sources can
meet their planned targets. Simple English Wikipedia needs 1.54 passes
and Khan Academy 1.48, where the plan assumed one. The
[Step 45 plan](../benchmarks/configs/step45_mix.json) is unchanged. The
adjustments below are options for the owner, not decisions.

[Issue #103](https://github.com/gokmeroz/manti/issues/103) ·
[Counting tool](../tools/step49_mix.py) · [Tests](../tests/test_step49_mix.py) ·
[Record](../benchmarks/results/2027-01-02_step49_mix.json)

This step is planning and accounting only. No training split was written,
no model was trained and nothing was downloaded or published.

## Pair format

Each question-answer or instruction example becomes one row:

```text
BOS  prompt  "\n"  answer  EOS
```

- BOS is ID 0 and EOS is ID 1, added by ID only. A typed `<|eos|>` stays
  ordinary text, as in [Step 48](step48.md).
- The separator is one newline, ID 200 in manti-v0.2. This is the plain
  format left open in [Step 45](step45.md), and the one Steps 45 and 46
  already measured. It needs no new special tokens.
- A row is kept only if it has at most 256 IDs. Longer rows are dropped,
  never cut. Empty prompts or answers would be rejected; none occurred.
- Encoding the prompt and answer separately gave exactly the IDs of the
  joined text for every kept row. The boundary between them is exact.

| Source | Prompt | Answer |
| --- | --- | --- |
| SQuAD | passage, question | first reference answer |
| NQ-Open | question | first reference answer |
| BoolQ | passage, question + `?` | `yes` or `no` |
| ARC | question, lettered choices | text of the correct choice |
| Dolly | instruction, context if any | response |
| OASST2 | English prompt | first-ranked English reply |

Prompt parts are joined with newlines, as in Step 45.

**Which positions predict targets.** Position *i* predicts ID *i* + 1, so
a row of *n* IDs has *n* − 1 predictions. The record counts two policies:

- **All positions.** Every prediction is trained: prompt, separator,
  answer and EOS. This is how Step 45 budgeted pairs, so the reconciliation
  below uses it.
- **Answer only.** The prompt is masked. The positions from the separator
  onward predict the answer and EOS, so each row offers its answer length
  plus one.

Documents stay as in Step 34: BOS, text and EOS packed end to end into
256-position windows, about one target per framed ID. Pair rows must not
be split across windows. A future packer must pad or fill around them and
must not train on padding or on predictions across a row boundary. This
step did not build that packer.

**Evaluation prompts.** Under this format the model answers after a
newline. The [Step 44 harness](step44.md) feeds BOS and the prompt
without one. Compare a new checkpoint with and without the trailing
newline, or decide the evaluation format before training.

## Held-out data and removals

All held-out rows were rebuilt from the pinned Step 45 downloads and
matched the saved [Step 46](step46.md) corpus row for row. These are the
official validation and test splits, a 2% salted holdout of Dolly
(320 rows), 1% salted holdouts of Wikipedia (2,432) and Khan Academy
(233), and the Step 29 SimpleStories validation split (21,281). The
660 Cosmopedia v2 held-out rows come from a remote shard, so they were
taken from the Step 46 corpus file instead.

Before any new removal, the pair counts matched Step 46's Mix 8,192
figures exactly: 179,631 fitting pairs and 16,806,076 framed tokens.

Step 49 then removed training rows in this order. Each row counts once,
under the first rule it meets.

1. **Step 44 prompt.** It copies one of the 24 public prompts under
   [decontaminate.py](../training/data/decontaminate.py).
2. **Held-out text.** Its normalized words equal those of any held-out
   row, from any source. This also makes the six held-out rows Step 46 had
   to drop usable again.
3. **Held-out question.** Its question, Dolly instruction or OASST2
   prompt equals a held-out one from the same source after normalization.

| Source | Step 44 prompt | Held-out text | Held-out question | Too long | Kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| SQuAD | 1 | 0 | 8 | 24,194 | 63,396 |
| NQ-Open | 0 | 1 | 1 | 0 | 87,923 |
| BoolQ | 0 | 1 | 0 | 1,273 | 8,153 |
| ARC | 0 | 2 | 14 | 1 | 3,353 |
| Dolly | 0 | 0 | 53 | 3,714 | 10,924 |
| OASST2 | 2 | 0 | 72 | 6,476 | 5,755 |
| Cosmopedia v2 sample | 0 | 2 | — | — | 46,937 documents |

Wikipedia, Khan Academy and SimpleStories lost no training rows. The
record holds counts and Step 44 case IDs only, no held-out text.

Most Dolly and OASST2 question removals are repeated short instructions
and greetings. The rule removes them because the held-out copy would
otherwise be scored on a prompt seen in training.

**Private test set.** It has not been written. Apply the same three
rules to it before any training split is prepared.

## Counts under manti-v0.2

| Source | Fitting pairs | Framed tokens | Targets, all positions | Targets, answer only |
| --- | ---: | ---: | ---: | ---: |
| SQuAD | 63,396 | 11,745,740 | 11,682,344 | 455,288 |
| NQ-Open | 87,923 | 1,749,427 | 1,661,504 | 516,900 |
| BoolQ | 8,153 | 1,184,823 | 1,176,670 | 16,306 |
| ARC | 3,353 | 241,373 | 238,020 | 26,650 |
| Dolly | 10,924 | 1,145,481 | 1,134,557 | 710,884 |
| OASST2 | 5,755 | 731,524 | 725,769 | 591,390 |
| **All pairs** | **179,504** | **16,798,368** | **16,618,864** | **2,317,418** |
| Human instructions (Dolly + OASST2) | 16,679 | 1,877,005 | 1,860,326 | 1,302,274 |

Framed tokens include BOS, the separator and EOS. Each row has one more
framed token than all-position targets.

Answer-only training would keep 13.9% of the all-position pair targets.
Reading-comprehension sources lose the most, because their passages sit
in the prompt. BoolQ answers are one token.

| Document source | Documents | Tokens per byte | Targets per pass |
| --- | ---: | ---: | ---: |
| Simple English Wikipedia | 239,355 | 0.305 | 81,612,656 |
| Cosmopedia Khan Academy | 23,890 | 0.268 | 23,618,284 |
| SimpleStories | 2,094,387 | 0.237 | 616,990,703 |
| Cosmopedia v2, local sample | 46,937 | 0.237 | 34,520,808 |

The Cosmopedia v2 row is only the Step 46 sample of shard 0. The source is
far larger, so its figure is a floor and no pass limit was applied.

The standard-library reference `bpe.py` matched Hugging Face on 200 rows
per source.

## Plan against supply

The plan's targets are unchanged. One pass supplies the all-position
targets above. The cap is three passes.

| Source | Planned targets | Passes needed | Shortfall at 3 passes |
| --- | ---: | ---: | ---: |
| SQuAD | 17,144,028 | 1.47 | 0 |
| NQ-Open | 6,997,374 | 4.21 | 2,012,862 |
| BoolQ | 3,051,573 | 2.59 | 0 |
| ARC | 927,456 | 3.90 | 213,396 |
| Dolly | 3,244,605 | 2.86 | 0 |
| OASST2 | 1,798,650 | 2.48 | 0 |
| Simple English Wikipedia | 125,923,188 | 1.54 | 0 |
| Cosmopedia Khan Academy | 35,042,039 | 1.48 | 0 |
| SimpleStories | 90,000,000 | 0.15 | 0 |
| Cosmopedia v2 | 46,303,087 | 1.34 of the sample | not capped |
| **Total** | **330,432,000** | | **2,226,258** |

Why the plan no longer fits:

- The plan set pair targets at three passes of v0.1 framed tokens.
  manti-v0.2 encodes the same short NQ-Open and ARC pairs in fewer tokens,
  so three passes now supply less. SQuAD gains, because 35,777 more
  passages fit.
- The plan gave Wikipedia and Khan Academy one pass of v0.1 tokens. The
  same text is now 35% and 33% shorter, so the same targets need about
  1.5 passes.
- The plan expected 0.001 passes over Cosmopedia v2. The local sample
  would need 1.34. Preparing the split should read more rows from the
  pinned shard instead of repeating the sample.

## Options for the owner

None of these has been adopted.

1. **Keep 330,432,000 and move the shortfall.** The record includes one
   mechanical version: NQ-Open and ARC stop at three passes, and the
   2,226,258 targets go to every other source in proportion to its plan.
   Each gains about 0.7%. Wikipedia rises to 1.55 passes and Dolly to 2.88.
2. **Lower the budget by the shortfall** to 328,205,742 targets, keeping
   every other source's targets as planned.
3. **Budget for the larger decoder.** 20 targets per parameter at
   18,094,464 parameters is 361,889,280. Scaled in the plan's proportions,
   three passes would miss 3,130,527 targets: NQ-Open, ARC and now Dolly.
   The record shows the same mechanical adjustment for this budget.
4. **Revisit the loss policy for pairs.** Under answer-only training, the
   pair sources would supply 2.32M targets per pass against the 33.16M
   the plan allots them. That would need a different allocation.
5. **Revisit the pass cap or the pair sources.** More passes over NQ-Open
   and ARC increase memorization risk. Other sources need a new license
   review under [ADR 0011](decisions/0011-general-training-data.md).

The M1 training time follows the budget. Step 47 measured 3,036 targets/s
for Mix 8,192 on short trials only, so a 330M-target run would take
roughly 30 update hours. Treat this as a rough planning estimate, not a
measurement.

## Limitations

- Only the Cosmopedia v2 sample is local. Its pool size comes from the
  Step 45 estimate.
- Normalized-word matching finds copies and exact repeats, not
  paraphrases. The private test set does not exist yet.
- Document targets ignore one prediction per packed stream and any
  unfilled final window. Pair padding depends on the future packer.
- The counts describe data supply, not whether an 18M model can learn
  from it. Only a trained checkpoint compared with Step 44 can show that.

## Reproduce

With the Step 45 downloads, the Step 29 splits, the Step 46 corpus and the
[pinned tokenizer environment](../training/requirements-tokenizer.txt),
run the tool twice and compare. Each run takes about nine minutes on the
M1 and downloads nothing.

```sh
out=$(mktemp -d)
for run in 1 2; do
  .venv/bin/python -I -B tools/step49_mix.py > "$out/$run.json" || exit 1
  cmp "$out/$run.json" benchmarks/results/2027-01-02_step49_mix.json || exit 1
done
python3 -B -m unittest tests.test_step49_mix
```

The unit tests need only the committed files and the standard library.

Two local runs produced byte-identical JSON with SHA-256
`665484e0e5366e0427c9b4c5c8cf5d08ce62be8a274d713ccf0e2824154b6f8f`.
Both full local suites passed 295 tests with zero skips. MantiBench
helpers and whitespace checks passed.

```sh
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```
