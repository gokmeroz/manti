# Step 28 · Compare the three stories260K formats

[Issue #42](https://github.com/gokmeroz/manti/issues/42) stays open until a
physical PSP-3006 run supplies all nine trials. The desktop quality results
and [PSP build record](../benchmarks/results/2026-12-24_step28_build.json)
cover the preparation. No Step 26 readings are reused as Step 28 data.

## Quality on desktop

All three artifacts come from the same external stories260K checkpoint.
The [12 original English stories](../benchmarks/fixtures/step28.txt) were
written for evaluation after the checkpoint and quantization formats were
fixed. The set was frozen by SHA-256 before scoring. It was never used for
training, selecting openings or calibrating scales. We cannot independently
check every phrase against the external model's training corpus.

The [scorer](../tests/check_quality.py) verifies each artifact by exporting
again from the pinned checkpoint. It encodes each line once using the same
512-piece vocabulary and merge rule as the PSP openings, verifies the
leading space and decoded bytes, and resets context for every line.
For a sequence with BOS followed by N text tokens, feed BOS and the first
N−1 true tokens to the C decoder. Each causal row predicts the next actual
token. Exclude BOS from the targets and do not add EOS. No generated text
is fed back. Python reads exact FP32 logits and computes the loss with
binary64 arithmetic.

For each row of scores z, let m be its maximum and y the target ID.
The loss in nats is `m - z[y] + log(sum(exp(z[i] - m)))`. Add all losses
and divide by 534 targets, giving every token equal weight. Perplexity is
the exponential of this mean. Lower values are better for both metrics.

| Format | File bytes | Nats per token | Change from FP32 | Perplexity |
|---|---:|---:|---:|---:|
| FP32 | 1,040,192 | 2.311245 | 0 | 10.087 |
| INT8 | 276,256 | 2.312423 | +0.001178 | 10.099 |
| INT4 | 168,960 | 2.498156 | +0.186912 | 12.160 |

The [per-story results](../benchmarks/results/2026-12-24_desktop_quality.json)
show higher loss for INT4 on all 12 stories. INT8 stayed close to FP32.
Both quantized formats matched the two fixed four-token continuations.
These short samples measure next-token prediction on this set only.
They cannot establish broader language ability or the quality of a future
Mantı checkpoint.

## Reproduce offline

From the repository root, prepare the [three desktop exports](desktop-model.md)
once. The following commands check the artifacts, independent Python parity,
quality and the host tests. The saved quality JSON includes environment
metadata. Exact file comparison assumes the same platform and tools.

```sh
python3 -B tools/stories260k.py models/stories260K
python3 -B tools/stories260k.py --int8 models/stories260K
python3 -B tools/stories260k.py --int4 models/stories260K
MANTI_SANITIZE=1 python3 -B tests/check_stories.py models/stories260K
MANTI_SANITIZE=1 python3 -B tests/check_stories.py --int8 models/stories260K
MANTI_SANITIZE=1 python3 -B tests/check_stories.py --int4 models/stories260K
MANTI_SANITIZE=1 python3 -B tests/check_quality.py models/stories260K | cmp - benchmarks/results/2026-12-24_desktop_quality.json
python3 -B -m unittest discover -s tests
MANTI_SANITIZE=1 python3 -B -m unittest discover -s tests
make -C apps/mantibench/tests check
```

The [metric tests](../tests/test_quality.py) compare causal rows with
independently evaluated Python prefixes. See the [INT8](../tests/test_matvec_i8.py)
and [INT4](../tests/test_int4.py) kernel comparisons, [malformed models](../tests/test_model.py)
and [PSP adapter tests](../tests/test_psp_files.py). The host runs real
inference with simulated file calls, clocks, timers, memory and buttons.
See the [PSP guide](../apps/manti-psp/README.md) for reference regeneration,
cross-build and on-device instructions. The isolated build procedure in
[the desktop guide](desktop-model.md#step-27-regression-checks) also works
with a fresh temporary directory for Step 28.

## Physical evidence still needed

Use the Step 28 package and verify the five hashes in the build record.
Keep firmware and clocks unchanged. Take two photos per format, one of
trial 3 with the verdict and one of the timing page. Record failures too.
A timing table alone cannot establish parity.

Save the dated physical record under `benchmarks/results/`. Include device,
firmware, source revision and any local changes, package and input hashes,
clock readings, both prompts, EOS and budget. Preserve the raw times,
heap start/end, peak, free-space minima, generated IDs, displayed text,
per-prompt logit counts and maximum errors. Report minimum, median and
maximum per format for memory, file loads, and each prompt's TTFT, prefill
and decode rates. Compare the three formats before deciding G3. Keep the
208-byte cleanup change from earlier tests visible if it recurs.
