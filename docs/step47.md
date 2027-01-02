# Step 47 — Desktop training cost of the two Mix tokenizers

**Mix 8,192 processed 10.2% more text per second at the median, with
53.25 MiB higher median peak memory.** The result varied across trials.
Pooling all three elapsed times puts Mix 4,096 ahead. This short pilot
leaves the [tokenizer decision](decisions/0012-mix-tokenizer.md) open.

[Issue #101](https://github.com/gokmeroz/manti/issues/101) ·
[Runner](../tools/step47_pilot.py) · [Tests](../tests/test_step47_pilot.py) ·
[Raw timings, settings and hashes](../benchmarks/results/2027-01-02_step47_pilot.json)

## Results on Apple M1

Each trial processed the same 24,200 UTF-8 bytes. Rates exclude warm-up.
Ranges show the minimum and maximum across three fresh processes per candidate.

| Measure | Mix 4,096 | Mix 8,192 |
| --- | ---: | ---: |
| Tied decoder parameters | 16,521,600 | 18,094,464 |
| Next-token targets per trial | 7,526 | 6,650 |
| Measured updates | 15 | 13 |
| Ignored padding positions | 154 | 6 |
| Median seconds (range) | 2.414 (2.385–2.516) | 2.191 (2.177–3.107) |
| Median targets/s (range) | 3,118 (2,992–3,155) | 3,036 (2,140–3,055) |
| Median source bytes/s (range) | 10,025 (9,620–10,145) | 11,047 (7,789–11,116) |
| Pooled source bytes/s | 9,925 | 9,713 |
| Median peak RSS, MiB | 701.61 | 754.86 |

Mix 8,192 trained on 2.6% fewer targets per second at the median. Its
larger output layer scores twice as many pieces at each position. It
needed 11.6% fewer targets for this text, saving two full optimizer
updates. Both the token count and final batch utilization affect bytes/s.

Mix 8,192 finished first in two of three pairs. Its first trial took
3.107 s, including two updates over 390 ms. We retained every update.
The cause of the delay is unknown. Dividing 72,600 bytes by total measured
seconds for each candidate gives 2.1% lower throughput for Mix 8,192.
Three short trials cannot establish a sustained speed advantage.

## Protocol and limits

The owner approved this local CPU pilot on 2027-01-02. Each trial uses
fresh, disposable weights. There are no checkpoints, exports, network
calls or changes to v0.1.

1. Verify SHA-256 against the [Step 46 record](../benchmarks/results/2027-01-01_step46_tokenizers.json)
   for the training corpus and both candidates. Take the first 2,420
   text bytes per source in file order across all ten sources, trimming
   the last row at a UTF-8 boundary. The cap was chosen during input
   preparation to limit padding. These 91 rows or fragments give equal
   byte shares, unlike the planned training mix. Hash the ordered text
   list serialized with Python's default JSON settings.
2. Use the Step 30 Python BPE reference to frame each row with BOS and EOS.
   Concatenate, shift by one ID and pack two 256-position windows per
   update. Count transitions between rows. Ignore padded labels in the
   loss and target count. Source bytes exclude special tokens and padding.
3. Run pairs in 4K/8K, 8K/4K, 4K/8K order on macOS 26.2 with Python
   3.14.2, PyTorch 2.16.0, one intra-op thread, deterministic algorithms,
   FP32 and seed 47. Only vocabulary size changes in the [decoder](../training/configs/manti-v0.1.json).
   Use one AdamW step per batch at a fixed 0.0005 learning rate, betas
   (0.9, 0.95), epsilon 1e-8 and weight decay 0.01.
4. Warm up on the first two batches, then replay from the beginning
   without resetting the optimizer. Stop at the end of the sample.
   Reject samples needing more than 16 measured updates per trial.
   The six trials used 96 of 108 approved updates including warm-up.
   Abort on nonfinite loss, errors or exhaustion of the shared 300 s
   budget. Workers use the time remaining after input preparation.
5. Sum perf_counter_ns intervals from gradient clearing through forward,
   cross-entropy, finite loss check, backward and optimizer step.
   Divide targets or source bytes by this sum in seconds. Exclude imports,
   tokenization, tensor preparation and warm-up. Peak resident memory is
   the fresh worker's lifetime getrusage(RUSAGE_SELF).ru_maxrss, in bytes
   on macOS, including Python, PyTorch, warm-up and optimizer state.
   Parent preparation memory is excluded.

This measures local training cost on a small prefix sample. It does
not assess answer quality, full training time, PSP memory or inference
speed. [Step 48](https://github.com/gokmeroz/manti/issues/102) requires
the owner's choice before versioning either candidate.

## Reproduce

From the repository root, the unit tests use only the standard library.
Preparation requires the saved [Step 46](step46.md) corpus and candidates.

```sh
.venv/bin/python -B -m unittest tests.test_step47_pilot
.venv/bin/python -I -B tools/step47_pilot.py --prepare
```

The following command runs training and requires approval for a new pilot.
Use the pinned [model dependencies](../training/requirements-model.txt).
Timing and RSS vary. Compare the input hashes and counts first.

```sh
out=$(mktemp -d)
.venv/bin/python -I -B tools/step47_pilot.py --run > "$out/pilot.json"
```

Local regression checks use the existing model and PSP build assets.

```sh
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```

On 2027-01-02 both local suites passed 272 tests with zero skips.
MantiBench helpers and whitespace checks passed. PyTorch warned that
NumPy was absent. The pilot completed using PyTorch tensors alone.
An independent Hugging Face Tokenizers check reproduced the sample hash
and both framed target counts. No PSP check is required for this desktop pilot.
