# Step 48 — Tokenizer for the next checkpoint

[Issue #102](https://github.com/gokmeroz/manti/issues/102) ·
[ADR 0012](decisions/0012-mix-tokenizer.md) ·
[Step 46 comparison](step46.md) · [Step 47 pilot](step47.md)

On 2027-01-02 the owner selected **Mix 8,192** for the next checkpoint.
The [frozen tokenizer](../training/tokenizer/manti-v0.2/tokenizer.json)
is byte-identical to both Step 46 runs. Its [configuration](../training/tokenizer/manti-v0.2/tokenizer_config.json)
and vocabulary have separate SHA-256 pins in the [parity record](../benchmarks/results/2027-01-02_step48_tokenizer.json).
The version identifies the tokenizer only. The current checkpoint, native
runtime and PSP app continue to use v0.1. No model was trained or exported.

## Evidence for the choice

| Measure | SimpleStories v0.1 | Mix 4,096 | Mix 8,192 |
| --- | ---: | ---: | ---: |
| Plan-weighted tokens per UTF-8 byte | 0.373 | 0.306 | 0.272 |
| Training pairs fitting 256 positions | 139,078 | 163,818 | 179,631 |
| Decoder parameters at Step 31 dimensions | 16,521,600 | 16,521,600 | 18,094,464 |
| Median training targets/s | Unmeasured | 3,118 | 3,036 |
| Median training source bytes/s | Unmeasured | 10,025 | 11,047 |
| Pooled source bytes/s | Unmeasured | 9,925 | 9,713 |
| Median worker peak RSS, MiB | Unmeasured | 701.61 | 754.86 |
| MP01 bytes | 25,408 | 23,344 | 52,429 |
| Longest piece, bytes | 15 | 16 | 32 |
| MB01 bytes | 23,544 | 23,544 | 48,120 |

Step 46 counted unframed tokens on held-out text and separately counted
eligible training pairs including BOS and EOS. Pair counts precede repetition.
The two Mix table sizes are calculated from the layouts. Step 47 used three
Apple M1 trials per Mix candidate on equal byte shares from ten sources.
It did not benchmark the original tokenizer. Mix 8,192 fit 15,813 more pairs
than Mix 4,096 and used 53.25 MiB more median peak process memory. One slow
8,192 trial reversed the throughput ranking when pooling elapsed time.
These results leave sustained training speed and model quality uncertain.

## Encoding contract

Use the [Step 30 byte mapping and split expression](../training/tokenizer/bpe.py).
Encode text as UTF-8 without normalization. Map bytes 33–126, 161–172 and
174–255 to their corresponding code points. Assign the remaining bytes
successive code points from U+0100 in byte order. This covers all 256 byte
values without an unknown token.

Split before merging. Recognize case-sensitive English contractions, then
ASCII letter runs, digit runs and other non-whitespace runs, each with an
optional leading space. Whitespace covers bytes 9–13 and 32. A whitespace
run before a word can leave its final space attached to that word.
Apply BPE merges by rank within each span. Preserve punctuation, case,
leading and trailing spaces and newlines.

Use BOS (ID 0, `<|bos|>`) and EOS (ID 1, `<|eos|>`) only by ID. With
Hugging Face `tokenizers`, set `encode_special_tokens = True` and call
`encode(text, add_special_tokens=False)` to keep typed literals ordinary.
The library default alone can treat a literal as a control token.
Add both IDs around a training row. A 256-position row fits 254 text IDs.
A prompt with BOS and 255 text IDs fills the context. Budget additional
positions explicitly for continuation. Encoding returns all IDs even
when a sequence exceeds the budget.

## Desktop verification

The [verifier](../tools/step48_tokenizer.py) compares the complete vocabulary
and runs each input twice. The [offline tests](../tests/test_step48_tokenizer.py)
replay the saved IDs using only the standard library. Of 39 inputs, 35 valid
UTF-8 strings matched Hugging Face Tokenizers 0.23.3 in both directions.
Four binary inputs including every byte value round-tripped through the
Python reference alone. Coverage includes Unicode, contractions, punctuation,
whitespace, literal special-token names, the longest piece and 253–256
text IDs. The Transformers AutoTokenizer wrapper was not tested.

## Native follow-up

The current [MP01 reader](../runtime/src/pieces.c) pins the v0.1 length,
vocabulary, CRC and 15-byte maximum. The [MB01 reader](../runtime/src/encoder.c)
pins the vocabulary, derived merge count and CRC. Even equal vocabulary
sizes do not imply equal ID meanings. Keep v0.1 paired with its original
checkpoint. For any new vocabulary, bind the checkpoint, both native tables
and tokenizer by version and digest. Regenerate the tables and CRCs, check
piece limits and offsets, and reject mismatched combinations.

Before claiming native support, repeat desktop encoding and byte decoding
parity, malformed-file and sanitizer tests, export verification, per-format
logits, greedy sequences, cache checks and held-out quality measurements.
Compare bits per byte across tokenizers. On the physical PSP repeat typed
opening IDs, displayed text, full-context checks, peak heap and remaining
partition headroom, load time, prefill, first-token latency and decode
throughput. Desktop worker RSS cannot predict PSP fit.

For Mix 8,192 the MP01 limit must accommodate 32-byte pieces. MB01 needs
7,934 merge rows. The FP32 logits row grows from 16 to 32 KiB, and the
additional 1,572,864 tied weights alone cost 1.5 MiB at one byte each.
Recheck the 22 MiB application heap with sampler and cache allocated.

## Reproduce

Use the [pinned Tokenizers environment](../training/requirements-tokenizer.txt).
The verifier reads only tracked files. The original Step 46 corpus and
candidate directories are unnecessary.

```sh
out=$(mktemp -d)
for run in 1 2; do
  .venv/bin/python -I -B tools/step48_tokenizer.py > "$out/$run.json" || exit 1
  cmp "$out/$run.json" benchmarks/results/2027-01-02_step48_tokenizer.json || exit 1
done
.venv/bin/python -B -m unittest tests.test_step48_tokenizer
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```

Both verifier runs reproduced the saved JSON byte for byte. Both local
suites passed 276 tests with zero skips. MantiBench helpers and whitespace
checks passed. PyTorch warned about missing NumPy during regression tests.
