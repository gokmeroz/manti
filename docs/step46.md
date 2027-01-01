# Step 46 — Compare tokenizers for the standard mix

**Mix 8,192 fits 179,631 training pairs in 256 positions**, up from
139,078 with v0.1. Its plan-weighted token count per byte falls by 27.1%.
It adds 1,572,864 embedding parameters. The next decision depends on
measuring how much time the larger output layer costs.

[Issue #100](https://github.com/gokmeroz/manti/issues/100) compares two
existing byte-level BPE candidates trained on sources from the
[standard plan](decisions/0011-general-training-data.md) with the
SimpleStories tokenizer. The January review reused the December candidates.
No language model was trained. The frozen tokenizer, native tables and
installed PSP app stay unchanged.

[Record](../benchmarks/results/2027-01-01_step46_tokenizers.json) ·
[Tool](../tools/step46_tokenizers.py) ·
[Tests](../tests/test_step46_tokenizers.py) ·
[ADR 0012 (proposed)](decisions/0012-mix-tokenizer.md)

## Method

**Corpus.** The two candidates used the same 904,277,683 bytes of text
from 753,460 rows. This sample uses the standard sources without repeating
the training pairs three times. The comparison weights come from the
plan separately.

- 14.5% of SimpleStories training stories, chosen by salted hash.
- all of Simple English Wikipedia and Cosmopedia Khan Academy except a
  1% salted-hash holdout.
- Cosmopedia v2 from shard 0, filtered to the children, young children,
  middle school and general audiences, up to the plan's 46.3M v0.1 tokens.
- training pairs that fit 256 positions under v0.1 after exclusions and holdouts.

The three Step 44 prompt copies (one SQuAD, two OASST2) were dropped.
The January rescan of train, holdout and pair files found zero remaining
matches under the Step 45 prompt exclusion rule. Two corpus builds gave
identical files. The [Step 45 audit](../benchmarks/results/2027-01-01_step45_overlap.json)
left 11,054,303 fitting pair tokens before holding out Dolly. The salted
split holds out 320 Dolly pairs. Of those, 214 fit under v0.1 and account
for 24,692 framed tokens. This leaves 11,029,611. To measure how many
additional pairs would fit, all three tokenizers also process the same
215,314 eligible training pairs, including those too long for v0.1.
The counts include BOS and EOS. They describe capacity before any
repetition or further filtering for checkpoint training.

**Held-out text.** The initial 46,586 rows include Step 29 validation
stories, the salted holdouts, official validation or test splits for pairs,
and one row group from Cosmopedia v2 shard 103. The January review checked
each entire row against both tokenizer training corpora, including the
full Step 29 training split. The check ignores source boundaries.

Six rows matched after Step 45 word normalization. Four were byte-identical
(two ARC, one Cosmopedia Khan Academy and one Cosmopedia v2). One BoolQ
and one NQ-Open row matched only after normalization. All three tokenizers
were scored on the same remaining **46,580 rows** (45,424,297 UTF-8 bytes).
The raw corpus files remain intact. The record's `corpus.holdout` counts
precede filtering. Subtract `holdout_overlap.excluded` per source to obtain
the scoring counts. The exact matches are included in the six exclusions.

**Candidates.** Both use the Step 30 ASCII split rule, byte alphabet,
BOS and EOS with `tokenizers` 0.23.3. Repeat files for both candidates
matched their respective originals byte for byte. The standard-library
reference in `bpe.py` matched Hugging Face on all 4,552 texts checked per
tokenizer (up to the first 500 retained rows per source).

## Results

Each source rate divides unframed token count by UTF-8 bytes.
The plan-weighted score is the arithmetic mean of those rates weighted
by the target counts in the [standard plan](../benchmarks/configs/step45_mix.json).
Lower is better. The separate coverage estimate divides each source's
target count by its rate, then sums bytes. It ignores framing, context
packing and the pair shortfall, so it describes a hypothetical budget.

| Source | v0.1 | Mix 4,096 | Mix 8,192 |
| --- | ---: | ---: | ---: |
| Simple English Wikipedia | 0.481 | 0.349 | 0.309 |
| Cosmopedia Khan Academy | 0.399 | 0.319 | 0.273 |
| Cosmopedia v2 | 0.318 | 0.275 | 0.237 |
| SimpleStories | 0.239 | 0.253 | 0.237 |
| SQuAD | 0.374 | 0.308 | 0.264 |
| NQ-Open | 0.398 | 0.327 | 0.291 |
| BoolQ | 0.380 | 0.317 | 0.275 |
| ARC | 0.352 | 0.312 | 0.272 |
| Dolly | 0.381 | 0.320 | 0.280 |
| OASST2 | 0.370 | 0.318 | 0.280 |
| **Plan-weighted** | **0.373** | **0.306 (−18.0%)** | **0.272 (−27.1%)** |

| Measure | v0.1 | Mix 4,096 | Mix 8,192 |
| --- | ---: | ---: | ---: |
| Text covered by 330,432,000 targets | 960 MB | 1,100 MB | 1,232 MB |
| Training pairs that fit 256 positions | 139,078 | 163,818 | 179,631 |
| Their tokens | 11,029,611 | 14,970,381 | 16,806,076 |
| Of which human instructions | 1,656,311 | 1,779,817 | 1,882,979 |
| SQuAD training pairs that fit | 27,619 | 49,677 | 63,399 |
| Decoder parameters (ADR 0006) | 16,521,600 | 16,521,600 | 18,094,464 |
| Embedding share | 9.5% | 9.5% | 17.4% |
| Parameters touched per text byte (proxy) | 6.16M | 5.05M | 4.92M |
| Longest piece | 15 bytes | 16 bytes | 32 bytes |
| MP01 piece table | 25,408 B | 23,344 B | 52,429 B |
| MB01 encoder table | 23,544 B | 23,544 B | 48,120 B |

The MP01 estimate counts four header bytes plus a length byte and raw
bytes per ordinary piece. MB01 uses 516 header and alphabet bytes plus
six bytes per merge. No native table was exported.

The proxy multiplies parameters by plan-weighted tokens per byte. It
assumes each token reads every weight once. It is not a speed measurement.

## What the numbers mean

- **Both candidates compress the mix better than v0.1.** Encyclopedia text drops 27% at
  4,096 pieces and 36% at 8,192. Across all six pair sources,
  fitting framed tokens increase by 36% and 52% respectively.
- **Mix 4,096 needs more story tokens.** SimpleStories needs 5.9% more tokens than
  under v0.1. Mix 8,192 uses 0.8% fewer tokens on stories.
- **Mix 8,192 has a larger embedding table.** It adds 1,572,864
  embedding parameters. By the proxy, weights read per byte of text are
  similar to Mix 4,096. PSP throughput with either candidate is unknown.
- **Instruction data stays scarce.** Even at 8,192 pieces only 1.88M tokens
  of human instruction pairs fit.

## Runtime consequences

Neither candidate loads in the current native runtime as is. Both need a
tokenizer freeze, new parity fixtures and native changes like Step 37's:

- `runtime/src/pieces.c` pins the MP01 size and CRC and rejects pieces
  longer than 15 bytes. Mix 4,096 has one 16-byte piece. Mix 8,192 has five
  pieces over 15 bytes, the longest 32.
- `runtime/src/encoder.c` pins 4,096 tokens and the MB01 CRC. Mix 4,096
  keeps the table size. Mix 8,192 needs 48,120 bytes.
- Mix 8,192 doubles the logits row to 32 KiB in FP32 and adds about 1.6 MB
  to an INT8 export. The existing
  22 MiB PSP heap must be checked again with the larger model, runtime
  buffers and sampler. Memory fit has not been established.

The ASCII split rule did not change, so the encoder's algorithm still
applies. A new tokenizer also requires a new checkpoint. The v0.1 model
and the installed PSP app are unaffected.

## Recommendation

Take **Mix 8,192** into the proposed [desktop pilot](https://github.com/gokmeroz/manti/issues/101)
alongside Mix 4,096. Its higher pair coverage must be weighed against
the larger output projection. The pilot requires owner approval.
[ADR 0012](decisions/0012-mix-tokenizer.md) remains proposed until
the owner [chooses a tokenizer](https://github.com/gokmeroz/manti/issues/102).

## Limitations

- Held-out sets are small for Khan Academy (232 documents), Cosmopedia v2
  (659) and Dolly (320).
- The Cosmopedia v2 audience filter was applied to two shards only.
- Normalized whole-row checks can miss paraphrases, copied passages or
  repeated questions with changed answers. Apply the [Step 45](step45.md)
  question exclusions separately before scoring answers.
- Compression alone cannot establish answer quality. Compare future
  checkpoints on [Step 44](step44.md) and independent held-out cases.

## Reproduce

From the repository root with the saved candidates, corpus, Step 29
training split and pinned Step 30 tokenizer environment, run the offline
comparison. It checks hashes and reads both training corpora. The unit
tests work without the private files or optional packages.

```sh
P=.venv/bin/python
out=$(mktemp -d)
$P -I tools/step46_tokenizers.py compare \
  data/step46/mix4096/tokenizer.json data/step46/mix8192/tokenizer.json \
  --repeat data/step46/mix4096-repeat/tokenizer.json data/step46/mix8192-repeat/tokenizer.json \
  > "$out/tokenizers.json"
cmp "$out/tokenizers.json" benchmarks/results/2027-01-01_step46_tokenizers.json
python3 -B -m unittest tests.test_step46_tokenizers
```

Two offline comparisons produced byte-identical corrected records.
Both full local suites passed 267 tests with zero skips. MantiBench
helpers and whitespace checks passed. Reproduce the local checks with

```sh
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```

The corrected record has SHA-256 `64fc8768…286e25`. Candidate hashes
start with `f5b0fa6a` (4,096) and `6b660047` (8,192).

### Rebuilding the tokenizer candidates from scratch

For a fresh checkout without candidate files, the original procedure below
requires the Step 29 splits, Step 45 downloads, network access for pinned
Cosmopedia v2 ranges and about 1.1 GB for the corpus. It creates local
files under ignored `data/`. Use fresh paths to preserve existing inputs.
Then run the comparison above.

```sh
P=.venv/bin/python
$P -I tools/step46_tokenizers.py corpus --out data/step46/corpus
for v in 4096 8192; do
  $P -I tools/step46_tokenizers.py train --vocab $v --out data/step46/mix$v/tokenizer.json
  $P -I tools/step46_tokenizers.py train --vocab $v --out data/step46/mix$v-repeat/tokenizer.json
done
```
