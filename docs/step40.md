# Step 40 · Mantı in the PSP story app

[Issue #83](https://github.com/gokmeroz/manti/issues/83) ·
[Local build and opening review](../benchmarks/results/2026-12-28_step40_build.json) ·
[Controls and installation](../apps/manti-psp/README.md)

**Physical verification pending.** V0.3 ran stories260K. Manti Check 39
was a separate application. V0.4 uses the first Mantı checkpoint with
the same incremental decoder tested in [Step 39](step39.md). Only the
home screen hardware check loads stories260K, after releasing the story
cache, weights and MP01 table.

## Why INT8

At 222/111 MHz the Step 39 diagnostic measured about 0.484 tokens/s
after the first token with INT8 and 0.341 with INT4 on the short prompts.
INT8 took longer to load. Its sampled heap peak was 18,847,912 bytes.
V0.4 keeps the diagnostic's 22 MiB heap for the model, cache, pieces,
one 4,096-float score row and story state. The canvas and line wrapping
table are static. The old 2 MiB heap could not hold the weights alone.
The speedup over Step 36 concerns the same Mantı checkpoint. It does
not establish a speedup over the smaller stories260K model.

## Review the openings

The five V0.3 openings were re-encoded with the frozen 4,096-piece
tokenizer. BOS is 0 and EOS is 1. The cache consumes one ID per update,
including during opening preparation. Its last opening row selects the
first generated ID. Each new story resets the cache. Pausing retains it.
The 128-ID cap leaves room in the 256-position context. Text storage
allows 15 bytes per ID and only complete UTF-8 reaches the screen.

All five full greedy stories were read on the host. Each reached a
sentence end before the cap. The checkpoint repeatedly switches to Mia
and reuses phrases such as “a spark of hope”. Keeping the openings makes
comparison possible without implying a quality improvement. The build
record lists each opening, input IDs, pause and finish positions, and
the SHA-256 of the final text including the opening.

## Reproduce locally

Start with the [Step 35 export](step35.md) and the original
[hardware check assets](step28.md). Run the pinned double build and
package inspection in the [app guide](../apps/manti-psp/README.md#build-and-check-the-package).
Then run these commands from the repository root in zsh or Bash.

```sh
OUT=$(mktemp -d)
.venv/bin/python -B tools/psp_starters.py > "$OUT/starters.inc"
cmp "$OUT/starters.inc" apps/manti-psp/starters.inc
cc -std=c99 -O2 -ffp-contract=off -Iruntime/include -Iapps/manti-psp \
  tests/psp_ui_runner.c apps/manti-psp/{app,canvas,story}.c \
  runtime/src/*.c runtime/kernels/scalar/*.c -lm -o "$OUT/ui"
"$OUT/ui" models/manti-v0.1/{manti-int8.manti,manti.pieces} \
  lsvshstsosxs.....s.......swstsoxwsxwsus0s1s2s3s4s "$OUT"
for f in "$OUT"/*.ppm; do sips -s format png "$f" --out "${f%.ppm}.png"; done
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```

The host runner uses the PSP drawing code. It leaves hardware readings
blank. The load and validation images exercise the two loading states.
The SDK warns about PSP_LARGE_MEMORY. The package test reads MEMSIZE
directly. The SDK links its default four sceNetInet symbols. Story mode
and the hardware check use only read-only local file calls.

## Physical trial

1. After backup, transfer, hash verification and safe ejection, launch
   **Manti V0.4** from MantiTestUI. Record the PSP model and firmware.
   Leave CPU and bus clocks unchanged.
2. Choose the first opening, “Spider-Man lost his mask”. Let it reach
   its first automatic pause. Photograph the story, then press Triangle
   and photograph the full **Story stats** page including the clocks.
3. Press O to return, X to continue and O during writing. Check that it
   stops after the current step. Resume and check scrolling when available.
   Start another opening and check that stopping during reading and
   resuming work. HOME should quit even while writing.
4. Save the physical results separately in benchmarks/results with the
   prompts, source revision, package and asset hashes, readings, photo
   hashes and any failures. Keep #83 open until the trial is verified.

Load includes file reads, validation, MP01 parsing and cache creation.
First word runs from selection through the first frame displaying a new
ASCII letter or digit. Leading punctuation alone does not count.
Writing speed divides the number of generated tokens after the first
by active time between the first and last displayed generation steps.
Paused time and EOS are excluded. A dash indicates a missing sample.

Memory figures are sampled after model load, piece load, cache creation
and active frames, across the current load. The peak heap use and minima
for allocator free space, user partition free space and largest block
can occur at different times. Keep them separate. Samples may miss
temporary allocations.
