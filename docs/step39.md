# Step 39 · Physical KV cache diagnostic

[Issue #82](https://github.com/gokmeroz/manti/issues/82) ·
[Build and transfer](../benchmarks/results/2026-12-28_step39_build.json) ·
[Physical measurements](../benchmarks/results/2026-12-28_psp3006_step39.json)

**All six trials passed on 2026-12-28.** The owner confirmed the PSP-3006
and 6.60 PRO-B9. All six photos show 222/111 MHz before and after
inference. Commit `db74742` contains the diagnostic source matching the
build hashes. The physical record identifies the six original result
photos by SHA-256. The photos remain local.

## Results

The cache made the three predictions after the first **6.99–9.99×
faster** than [full recomputation](step36.md) on the same prompts.
INT8 took about 2.06 s per subsequent token and INT4 about 2.93 s.
First-token medians changed by less than 3 ms because every prompt
position still needs its first forward pass. Model loading is separate.

All 491,520 prompt logit comparisons passed. The largest displayed
absolute error was 7.6293945e-6. All 18 four-token continuations and
displayed strings matched the corresponding [Step 35](step35.md)
references. All six P1 sweeps reached 256 positions and rejected one
more input. The ID fingerprints matched the host in every trial
(INT8 `A01A6997`, INT4 `A6917169`). The sweep checks a fingerprint.
Individual long-run logits and text quality remain unmeasured.

Each Step 39 cell gives the median and minimum–maximum range across
three trials. Speedup divides the two median decode rates before
rounding. The second table shows checkpoints in one growing sequence
per trial. The final step at 256 includes a discarded prediction.

| Profile | Prompt | Prefill (s) | First token (s) | Step 36 tok/s | Step 39 tok/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| INT8 | P1 (5 IDs) | 10.299313 (10.299164–10.299380) | 10.299803 (10.299651–10.299870) | 0.06933 | 0.484735 (0.484731–0.484736) | 6.991× |
| INT8 | P2 (8 IDs) | 16.486530 (16.486464–16.486533) | 16.487016 (16.486950–16.487019) | 0.04851 | 0.484259 (0.484249–0.484263) | 9.983× |
| INT8 | P3 (7 IDs) | 14.423558 (14.423512–14.423608) | 14.424045 (14.423999–14.424095) | 0.05391 | 0.484411 (0.484410–0.484411) | 8.986× |
| INT4 | P1 (5 IDs) | 14.625540 (14.625389–14.625721) | 14.626027 (14.625876–14.626210) | 0.04883 | 0.341492 (0.341489–0.341494) | 6.993× |
| INT4 | P2 (8 IDs) | 23.408683 (23.408575–23.408746) | 23.409210 (23.409061–23.409233) | 0.03417 | 0.341265 (0.341263–0.341268) | 9.987× |
| INT4 | P3 (7 IDs) | 20.480459 (20.480345–20.480509) | 20.480945 (20.480833–20.480996) | 0.03797 | 0.341342 (0.341342–0.341342) | 8.990× |

| Profile | Positions | Forward sum (s) | Plus final pick (s) | Last three steps/s |
| --- | ---: | ---: | ---: | ---: |
| INT8 | 32 | 66.216280 (66.216278–66.216902) | 66.216765 (66.216763–66.217386) | 0.480694 (0.480693–0.480698) |
| INT8 | 128 | 269.178995 (269.178995–269.179414) | 269.179480 (269.179480–269.179898) | 0.465799 (0.465796–0.465799) |
| INT8 | 256 | 549.751626 (549.751619–549.752375) | 549.752111 (549.752103–549.752859) | 0.447240 (0.447239–0.447241) |
| INT4 | 32 | 93.903702 (93.903535–93.904490) | 93.904187 (93.904019–93.904976) | 0.339498 (0.339493–0.339499) |
| INT4 | 128 | 379.928127 (379.927496–379.928345) | 379.928612 (379.927981–379.928830) | 0.331988 (0.331982–0.331989) |
| INT4 | 256 | 771.250947 (771.249169–771.251027) | 771.251433 (771.249653–771.251575) | 0.322440 (0.322439–0.322444) |

## Loading and memory

| Format | Model load, median (range) in ms | Pieces load, median (range) in ms | Sampled peak heap, bytes |
| --- | ---: | ---: | ---: |
| INT8 | 13,111.458 (13,111.413–13,200.919) | 25.222 (25.009–26.717) | 18,847,912 |
| INT4 | 9,199.019 (9,197.126–9,199.804) | 25.103 (25.038–25.223) | 12,511,400 |

Both formats used 2,097,152 KV bytes and a 16,384-byte logit buffer.
Sampled peak heap rose by 1,883,136 bytes over Step 36 for each format.
The allocator's minimum free arena was 2,776 bytes on the first INT8
trial, 13,400 on later INT8 trials and 6,349,912 on INT4. The minimum
free partition and largest block were 29,273,344 and 29,015,296 bytes
respectively. These are separate measurements. Heap use after cleanup
rose from 552 to 760 bytes once, then stayed at 760 through trial six.
The cause of the repeated 208-byte increase remains unknown.

INT8 is the faster option to try in Step 40. The story app still runs
stories260K and needs its own memory and responsiveness checks.

## On the PSP

Use AC power. Open Game → Memory Stick → Manti Check 39. Press X to
start. Each trial loads one model and checks the three Step 36 prompts,
then grows the first prompt to 256 positions. Hold O to stop at a token
boundary or use HOME to quit. The diagnostic reads local files only.
It checks 222/111 MHz at entry and exit without changing clocks.

Take a clear photo of each result before pressing X. Trials alternate
INT8 and INT4 three times. Report the firmware and any errors. On FAIL,
photograph the page and stop. Keep the original photos outside Git.

## Reading the results

The [shared diagnostic](../apps/manti-check/check.c) uses CHECK39 for
incremental decoding. Each prompt starts with an empty cache. Compare
all 81,920 logits per trial against the Step 35 profile using the same
tolerance as [Step 36](step36.md). The four greedy IDs and full decoded
bytes must match. Compare short-prompt times with the corresponding
[Step 36 trial data](../benchmarks/results/2026-12-26_psp3006_step36.json).
Load times are separate. Prefill sums prompt forward intervals. First
token adds the final argmax. Divide 3,000,000 by the next three steps'
total microseconds to get tokens/s.

The longer run starts again from P1. It generates 251 IDs after the
five input IDs, consumes position 256, discards the final prediction
and checks that another call fails without changing the cache length.
The host ID fingerprint starts at 2166136261 and applies
`(value XOR id) × 16777619` modulo 2^32 to each consumed ID. This is
a compact consistency check. Exact per-ID and byte checks apply to the
three short prompts.

At 32, 128 and 256, the screen shows cumulative forward microseconds,
that sum plus the last argmax, and the last three forward-plus-argmax
intervals combined. These are checkpoints within one growing sequence.
The second number estimates compute time to the first prediction for
that prefix, excluding earlier selections, progress and comparisons.
It does not measure three independent prompt submissions. Use the last
three intervals for local decode rate. Report median and range across
three trials per format. Keep sampled peak heap, heap after cleanup,
minimum free partition bytes and largest block separate.

## Reproduce locally

Use the Step 35 local files and verified Step 36 reference.inc. The
container writes only to apps/manti-cache. Two builds must match.
The report command regenerates the timing tables from the two records.

```sh
.venv/bin/python -B -m tools.step39_report
.venv/bin/python -B -m unittest discover -s tests -p test_check36.py -v
docker run --rm --pull=never --network none --platform linux/amd64 -v "$PWD/runtime:/source/runtime:ro" -v "$PWD/apps/manti-check:/source/apps/manti-check:ro" -v "$PWD/apps/manti-cache:/source/apps/manti-cache" -w /source/apps/manti-cache pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945 sh -ec 'make -Bs; psp-nm check39.elf | grep " T manti_cache_step"; if psp-nm check39.elf | grep " sceNet"; then exit 1; fi; cp EBOOT.PBP /tmp/a.pbp; make -Bs; cmp EBOOT.PBP /tmp/a.pbp; sha256sum EBOOT.PBP'
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```

The SDK repeated its PSP_LARGE_MEMORY warning. The package test checks
MEMSIZE=1. The host runner uses synthetic time and verifies cancellation,
short buffers, all fixed outputs and the two long-run fingerprints.
No host timings establish physical performance.

After adding the [physical evidence tests](../tests/test_step39_evidence.py),
both local suites passed 214 tests with zero skips. The build record retains
the original 211-test count from before the physical run. MantiBench helpers
and the whitespace check passed. PyTorch emitted its existing missing NumPy
warning.

## Transfer

The owner approved a new Manti39 directory. The four payloads matched
by byte comparison and SHA-256 after sync. macOS also created four
AppleDouble files. Spotlight blocked normal ejection. The owner reported
a forced eject and the mount disappeared. File checks preceded ejection.
The PSP subsequently loaded both models and pieces successfully.
No post-eject host readback or filesystem integrity check was performed.
