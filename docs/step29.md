# Step 29 · Prepare the SimpleStories splits

[Issue #43](https://github.com/gokmeroz/manti/issues/43). The owner chose
SimpleStories in [ADR 0004](decisions/0004-training-data.md). This step
prepares data only. No tokenizer or model is trained.

## Source

| Item | Value |
|---|---|
| Dataset | [`SimpleStories/SimpleStories`](https://huggingface.co/datasets/SimpleStories/SimpleStories) |
| Revision | `e63b8adc3b1a1bdc7cac5b500d150b71346b0628` |
| Declared license | MIT |
| Written by | `gpt-4o-mini-2024-07-18`, according to the dataset's `model` column |
| Files | Seven train parquet files and one test parquet file. Their sizes and SHA-256 values are pinned in the script |
| Column used | `story`. The metadata columns are ignored |

## Method

1. **Verify.** The script stops unless all eight files match the pinned
   sizes and SHA-256 values from the Hugging Face API.
2. **Normalize.** Apply Unicode NFC, convert line endings to LF, remove
   trailing spaces on each line, trim the story and shrink runs of blank
   lines to one. Words and punctuation are never changed.
3. **Remove duplicates.** Two stories count as duplicates when their
   lowercase words match, ignoring punctuation and spacing. The
   evaluation split is processed first, so a duplicate is always removed
   from training rather than from evaluation.
4. **Split.**
   - **Evaluation:** the publisher's test split.
   - **Validation:** a training story goes here when the SHA-256 of a fixed
     salt plus its duplicate key falls in the lowest 1%. File order has no
     effect.
   - **Training:** all remaining training stories.
5. **Remove near copies.** Validation and training stories are split into
   13-word phrases. A story is dropped if at least half of its phrases
   appear in held-out text. For validation, held-out text is evaluation
   plus our [12-story fixture](../benchmarks/fixtures/step28.txt). For
   training, held-out text is evaluation, validation and the fixture.

## Results

Two full runs on 2026-12-25 produced byte-identical files. Each took
about 13 minutes on an Apple Silicon Mac (Python 3.14.2, pyarrow 27.0.0)
and peaked at 1.16–1.28 GB of memory. The second run wrote the
[record](../benchmarks/results/2026-12-25_step29_simplestories.json),
which lists counts that were zero.

| Split | Stories | Text bytes | SHA-256 of JSONL |
|---|---:|---:|---|
| Training | 2,094,387 | 2,586,961,206 | `1410847c0843819dd126b61748badc18ddf3197b0fcc6b41eaa058648791be44` |
| Validation | 21,281 | 26,372,990 | `2bed3487ac12708ca9d097450e781138c6255ce5bbc660ea93a218f0e78b95c1` |
| Evaluation | 21,371 | 26,396,193 | `b19f33061b558b0068862dbc37fdff3cf6208fe0283813c4025251c0a0a121ef` |

- **Clean source.** All 2,137,067 source stories were non-empty ASCII.
- **Duplicates.** 28 extra copies were removed from 26 groups. Two
  groups paired a training story with a test story. Those training copies were
  removed and the evaluation stories kept.
- **No near copies.** None crossed the 50% threshold. The highest share
  of a story's 13-word phrases found in held-out text was 20.6% for
  training and 9.1% for validation. 70,896 training and 444 validation
  stories shared at least one phrase, which is typical of common
  phrasing.
- **Fixture.** No story shared a 13-word phrase with the fixture.
- **Independent audit.** A separate script reread the three files and
  recomputed the duplicate keys with SHA-256 rather than BLAKE2b. It
  found unique IDs, no key in two splits, normalized ASCII text and
  exactly one kept story in each duplicate group.

The 2.59 GB of training text is enough for the roughly 330M-token
heuristic in [ADR 0004](decisions/0004-training-data.md) under any
plausible tokenizer. Step 30 measures the actual token count.

## Reproduce

```sh
python3 -m venv .venv
.venv/bin/pip install -r training/requirements-data.txt
mkdir -p data/simplestories/raw
R=https://huggingface.co/datasets/SimpleStories/SimpleStories/resolve/e63b8adc3b1a1bdc7cac5b500d150b71346b0628/data
for f in test-00000-of-00001 train-0000{0,1,2,3,4,5,6}-of-00007; do
  curl -fL -o data/simplestories/raw/$f.parquet "$R/$f.parquet"
done
.venv/bin/python -I training/data/simplestories.py \
  --record benchmarks/results/2026-12-25_step29_simplestories.json
```

The outputs go to `data/simplestories/splits/`, which Git ignores. Each
line is a JSON object with the source `id` (file and zero-based row)
and the normalized `text`. Compare the printed SHA-256 values with the
[record](../benchmarks/results/2026-12-25_step29_simplestories.json).
The host tests in `tests/test_simplestories.py` need neither pyarrow nor
the data.

## Limits

- Duplicates are matched only on identical words. Near copies are checked
  only against held-out text, not between two training stories.
- The near-copy check looks at the share of the candidate story's own
  phrases. A long training story that contains a short held-out story
  could pass. The record shows the largest observed share.
- Stories are kept in source order. Shuffling belongs to Step 32.
