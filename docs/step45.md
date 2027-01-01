# Step 45 — Review training data for general language

Mantı should answer short questions, explain simple ideas, follow
instructions and continue stories. The [Step 44 baseline](step44.md) missed all
16 closed cases and failed all eight rubric reviews. That checkpoint saw
only SimpleStories. The evaluation did not isolate the effect of the dataset.
This survey measured candidate sources without preparing a training split,
training a model or spending money.

[Source record](../benchmarks/results/2026-12-30_step45_sources.json) ·
[Selected mix and alternative](../benchmarks/configs/step45_mix.json) ·
[ADR 0011](decisions/0011-general-training-data.md) ·
[Survey tool](../tools/step45_survey.py) ·
[Prompt exclusion rule](../training/data/decontaminate.py)

## What was measured

All figures use the frozen Step 30 tokenizer and Mantı's 256 positions.
Licenses are as declared on each dataset card at the pinned revision.
They have not been reviewed by a lawyer.

| Source | Kind | Declared license | Written by | Train examples | Tokens | Tokens per byte | Fit 256 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| SimpleStories (Step 30) | Stories | MIT | gpt-4o-mini | 2,094,387 | 617,734,116 | 0.239 | 45.4% ‡ |
| Simple English Wikipedia | Encyclopedia | CC BY-SA 3.0, GFDL | People | 241,787 | 125,439,614 | 0.466 | 54.0% |
| Cosmopedia Khan Academy | Explanations | Apache 2.0 | Mixtral-8x7B-Instruct | 24,123 | 34,993,793 | 0.395 | 2.8% |
| Cosmopedia v2 † | Explanations | ODC-By | Mixtral-8x7B-Instruct | ≈39.1M | ≈50.9B | 0.343 | 0.5% |
| FineWeb-Edu sample-10BT † | Web pages | ODC-By + Common Crawl terms | People | ≈10.2M | ≈18.2B | 0.364 | 4.4% |
| SQuAD v1.1 | Reading | CC BY-SA 4.0 | Crowdworkers | 87,599 | 27,676,497 | 0.377 | 31.5% |
| NQ-Open | Short facts | CC BY-SA 3.0 | Search users, annotators | 87,925 | 2,156,608 | 0.403 | 100% |
| BoolQ | Yes/no reading | CC BY-SA 3.0 | Search users, annotators | 9,427 | 2,204,348 | 0.380 | 64.3% |
| ARC (Easy + Challenge) | Science questions | CC BY-SA 4.0 | Exam writers | 3,370 | 304,445 | 0.352 | 99.8% |
| Dolly 15k | Instructions | CC BY-SA 3.0 | Databricks staff | 15,011 | 4,443,260 | 0.377 | 64.3% |
| OASST2, English pairs | Instructions | Apache 2.0 | Volunteers | 12,305 | 5,332,439 | 0.367 | 38.0% |

† Estimated from the first 1,000-row group of the first shard, multiplied
by the shard count. These are planning figures, not counts. Cosmopedia
stories (≈4.1B tokens) and WikiHow (≈0.29B) were sampled the same way.
‡ Step 30 measured this on the validation stories.

Questions and answers were joined with newlines to count them. The real
training format is still open. Pairs count BOS and EOS when testing fit.

## Findings

**Token usage varies by source.** The tokenizer learned from English stories.
Simple English Wikipedia takes 0.466 tokens per byte, nearly double
SimpleStories. The other sources take 0.30–0.41. The same 256 positions
therefore hold about half as much encyclopedia text as story text. 43% of
Wikipedia articles contain non-ASCII characters, and those bytes cost
about one token each.

**Question-answer and instruction data is scarce.** Long pairs must be
excluded to keep answers intact. Before removing prompt copies or
reserving a Dolly test set, 11,054,562 framed tokens fit.

| Source | Fitting examples | Fitting tokens |
| --- | ---: | ---: |
| SQuAD | 27,620 of 87,599 | 5,714,676 |
| NQ-Open | 87,925 of 87,925 | 2,332,458 |
| Dolly | 9,656 of 15,011 | 1,081,535 |
| BoolQ | 6,060 of 9,427 | 1,017,191 |
| OASST2 English | 4,671 of 12,305 | 599,550 |
| ARC | 3,363 of 3,370 | 309,152 |

Human instruction pairs initially total 1,681,085 fitting tokens. That is about 0.5%
of a 330M-target run. Expect weak instruction following from this data alone.

**Three documents copy Step 44 prompts.** One SQuAD question asks “What
does CPU stand for?” (fact07). Two OASST2 prompts ask for the capitals of
Turkey (fact01) and Japan (fact03). Preparation must drop them. No copies
were found in the 2,094,387 SimpleStories training stories, the 241,787
Wikipedia articles, the other full sources or the 1,000-row samples.

**The pair allocation exceeds the available data after exclusions.**
The [offline audit](../benchmarks/results/2027-01-01_step45_overlap.json)
found that all three matches fit. SQuAD fact07 contributes 177 framed
tokens, OASST2 fact01 contributes 53 and fact03 contributes 29.
Removing those 259 tokens leaves **11,054,303** fitting pair tokens,
including 1,681,003 instruction tokens, before the Dolly holdout.
The standard plan allocates three passes over the original pair totals.
At the three-pass cap, that leaves a shortfall of 531 SQuAD and 246
OASST2 tokens. Recalculate allocations after selecting a tokenizer,
format and holdout. Keep the excluded rows out of training.

**Official held-out splits repeat some training questions.** After
normalizing words, 8 SQuAD validation questions, 2 NQ-Open validation
questions and 1 BoolQ validation question also appear in training.
Leave them out of scores.

**Long synthetic text needs packing.** Cosmopedia and FineWeb-Edu documents
have median lengths of 800–1,600 tokens. As in Step 34, documents would be
packed into 256-position windows. Cosmopedia v2 audiences in the sample:
419 middle school, 326 college, 137 general, 61 children, 22 young
children and 35 other. A filter for children, young children, middle
school and general would keep about 64% of it. The filter itself is not
measured beyond the sample.

## Excluded sources

| Source | Reason |
| --- | --- |
| Alpaca | CC BY-NC 4.0. Written by OpenAI text-davinci-003 |
| No Robots | CC BY-NC 4.0 |
| SciQ | CC BY-NC 3.0 |
| TriviaQA, WebQuestions, OpenBookQA | License listed as unknown on the card |
| SmolTalk, Smol-SmolTalk | Includes Llama 3.1 405B outputs. The Llama 3.1 license requires a model trained on its outputs to put “Llama” at the beginning of its name. Also includes OpenHermes 2.5 (GPT-4 outputs) |
| Tulu 3 SFT mixture | The card says some parts are non-commercial and some contain third-party model outputs |
| TinyStoriesInstruct | No license on the card. Written by OpenAI models |

Cosmopedia stories and WikiHow were measured but left out of both plans.
The stories subset was seeded from UltraChat and OpenHermes prompts, and
SimpleStories already covers stories. WikiHow articles never fit 256
positions in the sample.

## Selected mix and alternative

Both plans keep the 16,521,600-parameter decoder and propose 330,432,000
targets, the 20-per-parameter budget planned in [Step 33](step33.md). At the
Step 33 pilot speed of 2,741 targets/s, that is about 33.5 update hours on
the local M1 CPU. This estimate excludes evaluation, checkpointing and stalls.
The owner chose the standard mix on 2026-12-30. Training remains
unauthorized. Shares below describe the original allocation before
exclusions. Three passes per source is the planning limit.

| Share | Standard plan (accepts share-alike) | Permissive plan (no share-alike) |
| ---: | --- | --- |
| Stories | SimpleStories 27.2% | SimpleStories 27.2% |
| Facts and explanations | Simple English Wikipedia 38.1%, Cosmopedia Khan Academy 10.6%, Cosmopedia v2 14.0% | FineWeb-Edu 30.3%, Cosmopedia v2 31.4%, Cosmopedia Khan Academy 10.6% |
| Question answering | SQuAD 5.2%, NQ-Open 2.1%, BoolQ 0.9%, ARC 0.3% | None |
| Instructions | Dolly 1.0%, OASST2 0.5% | OASST2 0.5% |

The standard plan includes question-answer data from four sources.
The alternative avoids the listed share-alike sources and omits all four.
Neither plan is evidence that a 16.5M model will answer correctly. Only a
trained checkpoint compared against Step 44 can show that.

## Independent evaluation

1. **Held out by the publisher.** Never train on NQ-Open validation (3,610),
   BoolQ validation (3,270), SQuAD validation (10,570), ARC test (3,548) or
   OASST2 validation (662 English pairs). Score only examples that fit 256
   positions: all 3,610 NQ-Open, 2,170 BoolQ, 3,151 SQuAD, 3,534 ARC and 260
   OASST2. Drop the 11 repeated questions above.
2. **Held out by us.** Dolly has no official split. Hold out about 2% by a
   salted hash of its text, as Step 29 did for stories.
3. **Public development set.** Keep the 24 Step 44 prompts out of training
   with the rule below. They stay useful for comparing checkpoints, but
   they are public and small.
4. **Private test set.** Write new questions, instructions and openings
   before training and keep them out of the data pipeline until scoring.
   The owner decides who writes them and when to publish them.

Report each part separately. Keep answers produced by the model. Never
add stored answers to the app.

## Prompt exclusion rule

[decontaminate.py](../training/data/decontaminate.py) normalizes text with
NFKC, case folding and Unicode word runs. “TÜRKİYE” and “Türkiye” match.
Each prompt uses windows of up to 8 words, or the whole prompt if it is
shorter. A document matches when it contains at least half of a prompt's
windows. The rule targets copies of the question, not the fact: “Ankara is
the capital of Turkey.” does not match “What is the capital of Turkey?”
[Tests](../tests/test_decontaminate.py) compare it with a direct
brute-force check on 2,000 random texts.

The prefilter checks each window's word set against the document. That is
fast for 24 prompts. Protecting tens of thousands of held-out questions
needs an inverted index first.

## Decisions and open questions

1. **Share-alike — decided 2026-12-30.** Wikipedia, SQuAD, NQ-Open, BoolQ,
   ARC and Dolly use CC BY-SA. The owner chose the standard plan. Review attribution and
   licensing requirements before releasing any weights.
2. **OpenAI terms.** Both plans keep SimpleStories. The question from ADR
   0004 remains open before any public weights.
3. **Tokenizer.** The owner requested a separate comparison of v0.1 and
   4,096- and 8,192-piece candidates trained on the chosen mix. A new tokenizer
   changes the exported MP01 and MB01 tables and needs new parity checks.
4. **Instruction data.** Accept weak instruction following, raise the
   context to 512 so more pairs fit, or approve a separate experiment with
   an open-licensed local teacher (AGENTS.md §7).
5. **Format.** Plain “prompt, newline, answer, EOS”, which the Step 44
   harness can already feed, or new special tokens, which change the
   tokenizer.
6. **Private test set.** Authorship and publication timing remain open.

## Limitations

- Licenses and origins come from dataset cards. Read the full terms before
  any release. FineWeb-Edu was filtered by a classifier trained on
  Llama-3-70B annotations. Its text is not Llama output.
- Sampled sources contribute one row group each. Their totals, audience
  shares and overlap checks are not complete.
- OASST2 pairs use only the first-ranked reply to an English prompt.
  Later turns appear without earlier conversation.
- All token counts change if the tokenizer changes.

## Reproduce

From the repository root with the Step 29/30 data environment, network
access and about 315 MB of free space in `data/step45/raw/`, run the
following. Each run takes about three and a half minutes on the M1.
SimpleStories must be prepared as in [Step 29](step29.md).

```sh
out=$(mktemp -d)
.venv/bin/python -I tools/step45_survey.py \
  --prompts benchmarks/configs/step44.json \
  --simplestories data/simplestories/splits/train.jsonl > "$out/sources.json"
cmp "$out/sources.json" benchmarks/results/2026-12-30_step45_sources.json
python3 -B -m unittest tests.test_decontaminate tests.test_step45_sources
```

Two local runs produced byte-identical JSON (SHA-256 `2c51afa0…6df6a4`).
The offline tests check pins, arithmetic, the mix and the Step 44 prompt hash.
The separate [overlap audit](../tools/step45_overlap.py) needs only the
cached SQuAD and OASST2 training files plus the committed records and
the same Python environment. It prints counts without copying source text.

```sh
out=$(mktemp -d)
.venv/bin/python -B tools/step45_overlap.py > "$out/overlap.json"
cmp "$out/overlap.json" benchmarks/results/2027-01-01_step45_overlap.json
```
