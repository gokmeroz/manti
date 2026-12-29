# Step 41 · Seeded story sampling

[Issue #84](https://github.com/gokmeroz/manti/issues/84) adds variation at
inference time. The checkpoint, tokenizer and Step 28 greedy hardware check
are unchanged. The [host record](../benchmarks/results/2026-12-29_step41_sampling.json)
covers desktop checks and a PSP cross-build. The [first PSP run](../benchmarks/results/2026-12-29_psp3006_step41.json)
shows one paused story and its stats. The second run is pending.

## Physical observation on 2026-12-29

At 222/111 MHz the first opening reached a 32-word paused screen.
Loading took 13.799 s and the first word appeared 23.173 s after selection.
The next 32 tokens took 70.520 s. The display truncates the rate to
0.453 tokens/s. Sampled peak heap was 18,915,720 bytes. Re-encoding the
transcript gives 43 IDs including the 10 opening IDs, consistent with
33 new tokens. This is one observation. The switch between “he” and
“she” in the same sentence illustrates the continuing coherence problem.

## Drawing one token

Pass a finite FP32 logit row, settings and a caller-owned 32-bit state to
[manti_sample_f32](../runtime/include/manti/sampling.h). Keep the same
state and scratch array across tokens. The caller controls stopping.
Invalid inputs return -1 without consuming a draw or publishing an ID.

1. A finite temperature of zero calls the existing greedy argmax, resolving
   ties by lowest ID. Negative temperatures are invalid. Validate both
   filters even in greedy mode.
2. For positive temperature, rank by descending logit then ascending ID.
   Keep the first k entries. Zero disables top-k and k cannot exceed the
   row length. Compute exp((score − maximum) / temperature) in double.
3. Keep the shortest prefix reaching fraction p of the remaining weight,
   including the crossing token. Require 0 < p ≤ 1. At 1 keep all k.
   Normalize again and give excluded entries probability zero.
4. Take one Mulberry32 draw, even with a single candidate. Select the first
   cumulative probability strictly above the draw. Repeatability assumes
   the same inputs, settings and backend. Differences in logits or math
   libraries can move a draw across a cutoff.

Mulberry32 accepts all seeds including zero. Each operation below uses
32-bit unsigned arithmetic with wraparound and logical right shifts.
Only state persists. The final division uses double precision.

```
state += 0x6d2b79f5
z = state
z = (z XOR (z >> 15)) * (z OR 1)
z = z XOR (z + (z XOR (z >> 7)) * (z OR 61))
draw = (z XOR (z >> 14)) / 4294967296.0
```

## Story behavior

The PSP uses temperature 0.8, k 32 and p 0.9 as an initial preset.
The first seed comes from the low 32 bits of the system microsecond timer
after loading. Each new opening increments the starting seed for the next
story. Pausing, reading stats and resuming preserve the current stream.
Prefill consumes no draws until its final row. Story mode excludes BOS by
passing IDs 1 through 4095 and restoring the offset after sampling.
EOS counts toward the 128-ID limit including the opening. Sentence pauses
and early finishing from ID count 100 follow Step 40.

The workspace adds 4,096 candidate slots, each holding a double and a
32-bit ID plus any alignment padding. It is allocated with the story and
released before the hardware check. More trials are needed to compare
heap and speed with the earlier greedy run.

On the host the first opening reached different first pauses with seeds
0 and 1. One continuation introduced Alex, the other a girl. Seed 0 later
switched to Mia. Variation does not establish a gain in coherence.

## Reproduce on the host

Run from the repository root with the Step 35 assets for real stories.
The Python probability tests and synthetic EOS and budget tests need no
model download. The runner's r selects seed zero. Omitting r keeps greedy
regression coverage. The two w commands below each run to the first stop.

```sh
.venv/bin/python -B tests/test_sampling.py
.venv/bin/python -B tests/test_psp_ui.py -k sample
OUT=$(mktemp -d)
cc -std=c99 -O2 -Iruntime/include -Iapps/manti-psp tests/psp_ui_runner.c \
  apps/manti-psp/{app,canvas,story}.c runtime/src/*.c runtime/kernels/scalar/*.c -lm -o "$OUT/ui"
"$OUT/ui" models/manti-v0.1/manti-int8.manti models/manti-v0.1/manti.pieces rxwsoxws "$OUT"
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```

Use the [pinned build and package checks](../apps/manti-psp/README.md#build-and-check-the-package).
On the PSP, try the same opening twice, photograph both pauses and Story
stats, and check O to pause, X to resume and HOME while writing. Record
firmware, clocks, package hash and observations before closing #84.
