# Step 28 · Compare the three stories260K formats

**G3 passed on 2026-12-25.** The [physical record](../benchmarks/results/2026-12-25_psp3006_step28.json)
covers all nine trials for [issue #42](https://github.com/gokmeroz/manti/issues/42).
The owner confirmed firmware 6.60 PRO-B9 on the PSP-3006. All start and
end readings were 222/111 MHz. The five installed files matched the
[build record](../benchmarks/results/2026-12-24_step28_build.json).

## Physical comparison

Each format passed all 2,048 prompt logits against its own desktop
reference in a replay after trial 3. Greedy IDs and decoded bytes matched
in all 18 generations. The largest absolute logit errors were 1.14440918e-5
for FP32, 8.58306885e-6 for INT8 and 9.53674316e-6 for INT4. The per-score
tolerance was `1e-5 * (1 + abs(reference))`.

The table gives medians of three trials. Paired figures correspond to
prompts `[1]` and `[1, 4, 7]` respectively. The physical record includes
raw microseconds, minimum, median and maximum for each metric.

| Measurement | FP32 | INT8 | INT4 |
|---|---:|---:|---:|
| Model load (ms) | 796.653 | 229.662 | 161.133 |
| Vocabulary load (ms) | 13.568 | 12.876 | 13.795 |
| Combined load (ms) | 810.221 | 242.538 | 174.864 |
| First token (ms) | 22.122 / 66.553 | 34.724 / 104.349 | 48.045 / 144.195 |
| Prefill (tokens/s) | 45.335 / 45.121 | 28.850 / 28.767 | 20.840 / 20.814 |
| Decode (tokens/s) | 15.019 / 8.942 | 9.583 / 5.730 | 6.930 / 4.149 |
| Sampled peak heap (bytes) | 1,067,368 | 303,640 | 196,344 |
| Minimum free heap arena (bytes) | 1,640 | 767,720 | 875,016 |

First-token latency includes prefill and excludes loading and display.
Decode covers three more tokens with full-prefix recomputation. INT4
loaded fastest and used the least heap. FP32 decoded fastest on both
prompts. The order was always FP32, INT8, INT4. Cache state was uncontrolled.
These short runs cannot predict long-story throughput or larger-model fit.

Minimum free partition memory was 50,309,376 bytes and the smallest
reported largest block was 50,051,328 bytes in every trial. Keep these
separate from allocator space. The highest sampled FP32 heap use was
1,067,576 bytes in trial 3. After cleanup the heap rose from 552 to 760
bytes in that trial and stayed at 760 through all six quantized trials.
The same 208-byte change appeared in Step 26. Its cause remains unknown.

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

## Repeat the physical check

Follow the [PSP guide](../apps/manti-psp/README.md) with the verified
Step 28 package. Keep clocks unchanged and record firmware. For each
format photograph the trial 3 verdict and timing page, including failures.
A timing summary alone cannot establish parity. Preserve the raw readings
and hashes in a new dated record. For each trial add model and vocabulary
times before sorting. Divide prompt length by prefill seconds and three
by decode seconds, then sort each metric separately.
