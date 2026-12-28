# Step 39 · Physical KV cache diagnostic

[Issue #82](https://github.com/gokmeroz/manti/issues/82) remains open.
The [build record](../benchmarks/results/2026-12-28_step39_build.json)
covers local verification and transfer. Physical results are pending.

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

```sh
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

## Transfer

The owner approved a new Manti39 directory. The four payloads matched
by byte comparison and SHA-256 after sync. macOS also created four
AppleDouble files. Spotlight blocked normal ejection. The owner reported
a forced eject and the mount disappeared. File checks preceded ejection.
No post-eject readback or filesystem integrity check has been performed.
