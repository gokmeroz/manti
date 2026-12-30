# Step 43 · Interactive text review

[Issue #86](https://github.com/gokmeroz/manti/issues/86) ·
[Host checks and PSP build](../benchmarks/results/2026-12-30_step43_build.json) ·
[Held-out comparison](../benchmarks/results/2026-12-30_step43_quality.json)

**v0.2 remains open.** Step 39 verified the [cache diagnostic](step39.md)
at 32, 128 and 256 positions. Step 41 recorded [one sampled story](step41.md).
Neither run measured the current app with the keyboard and encoder loaded.
On 2026-12-30 the owner typed `A blue kitty` and photographed a
[26-word paused story and Story stats](../benchmarks/results/2026-12-30_psp3006_step43.json).
At 222/111 MHz the PSP loaded in 13.808 s and displayed the first word
after 12.745 s. The next 29 tokens took 63.696 s (0.455 tokens/s).
Peak sampled heap was 18,939,288 bytes. Python and host C returned
`0 34 1522 2080 2699`. The PSP ID and details screens remain unverified.
This additional prompt is separate from the planned four-ID kite trial.

## Second typed opening on 2026-12-30

[The PSP](../benchmarks/results/2026-12-30_psp3006_step43_run2.json)
processed `A boy named Mert from Istanbul` in 26.808 s (13 IDs).
The first token and first word both appeared at 27.243 s. The next
46 tokens took 101.701 s. The app displayed 0.452 tokens/s. Startup heap
and peak story heap both measured 18,939,288 bytes.

A host replay of seed 19779308 reproduced the 42 visible words and
59 cached positions. The continuation began with `oomor` without a space,
then switched to Mia. Only the count of opening IDs is visible in the
photos. This run is separate from the planned timing trials.

```sh
OUT=$(mktemp -d)
sed 's/manti_story_vary(app.story, 0);/manti_story_vary(app.story, 19779308);/' tests/psp_ui_runner.c > "$OUT/replay.c"
cc -std=c99 -O2 -ffp-contract=off -Iruntime/include -Iapps/manti-psp "$OUT/replay.c" apps/manti-psp/{app,canvas,story}.c runtime/src/*.c runtime/kernels/scalar/*.c -lm -o "$OUT/ui"
.venv/bin/python -B -c 'import sys; sys.stdout.buffer.write("A boy named Mert from Istanbul\0".encode("utf-16-le"))' | "$OUT/ui" models/manti-v0.1/{manti-int8.manti,manti.pieces} rkiw
```

## Regression checks

| Area | Tests | Coverage |
| --- | --- | --- |
| Encoder | [BPE](../tests/test_encoder.py), [PSP input](../tests/test_psp_ui.py) | Frozen vocabulary, malformed inputs, UTF-16 conversion, typed IDs |
| KV cache | [Cache](../tests/test_cache.py), [held-out probe](../tests/check_step43.py) | Reset, bounds, logits and next-token loss |
| Selection | [Sampler](../tests/test_sampling.py), [greedy](../tests/test_greedy.py) | Fixed seeds, filters, invalid options, EOS and budgets |
| Quantization | [INT8](../tests/test_matvec_i8.py), [INT4](../tests/test_int4.py) | Reconstruction, dot products, packing and rejection |
| PSP | [Files](../tests/test_psp_files.py), [package](../tests/test_psp_package.py), [screens](../tests/test_psp_ui.py) | Loading and cleanup, package metadata, navigation and simulated clocks |

The [base CI run](https://github.com/gokmeroz/manti/actions/runs/52728619407)
passed Host suite, Sanitized runners and MantiBench helpers at 454124e.
Step 43 CI is pending. CI lacks local weights and the PSP package.
Both local suites passed all 230 tests with zero skips. The MantiBench
helpers, three package tests and whitespace check passed. PyTorch warned
that NumPy was unavailable. Both offline builds matched, including the
263,752-byte package. The SDK repeated its PSP_LARGE_MEMORY warning and
the package metadata test verified MEMSIZE=1.
The full local commands and the separate quality probe appear below.

## Does the KV cache change held-out quality?

On the measured sample both native paths produced identical logits and
loss within each precision. Each path scored 1,498 next-token targets
per profile. The probe checked 6,135,808 logits per profile and observed
zero maximum absolute error.

| Precision | Full perplexity | Cached perplexity |
| --- | ---: | ---: |
| FP32 | 51.466644 | 51.466644 |
| INT8 | 51.447543 | 51.447543 |
| INT4 | 51.642183 | 51.642183 |

The [runner](../tests/cache_runner.c) passes the same ground-truth IDs
through one full causal forward pass and one cache step per ID. It
computes both negative log likelihoods using double-precision log-sum-exp.
The comparison requires absolute logit error at most
`1e-5 * (1 + abs(full))` and mean loss difference at most 1e-6 nats.
No sampler is involved. Loss is weighted by target count before exponentiation.

The split, tokenizer and model hashes come from [Step 35](step35.md).
The default probe selects six evenly spaced windows from its packed
evaluation stream, including the short final window. The cache starts
empty at each original 256-target boundary. Step 35 scored 76,250 targets.
The samples differ, so their perplexities cannot establish a change over
time. The optional full run has not been measured.

This checkpoint still repeats and loses track of characters. Even valid
openings can produce awkward continuations. On the host with seed 0,
`A blue kite` continued with `al named a small`. The gate concerns
interactive text, not factual question answering.

## Planned physical trials · pending

Use the [five-file installation procedure](../apps/manti-psp/README.md#expected-operation-on-the-psp)
and verify the Step 43 hashes. Keep the existing Manti hardware-check
assets in place. Record device, firmware, source revision, package and
model hashes. Run the [Step 42 keyboard checks](step42.md) as well.
The first prompt below overlaps that checklist.

| Opening to type with SELECT | IDs including BOS |
| --- | ---: |
| A blue kite | 4 |
| A small bird flew over the hill and saw a boy with a red kite | 16 |
| The secret code was 1234567890123456789012345 | 32 |

1. Start from a fresh launch per trial. Keep clocks unchanged. Repeat
   each prompt three times for medians and minimum–maximum ranges.
   The last prompt exercises length, not reasoning about numbers.
2. Let writing run to its first automatic pause or end. Photograph the
   story, then press Triangle for **Story stats**. Photograph that page
   with the clock readings. Press SELECT and photograph **Story details**.
   Press O, then X to photograph **Opening IDs**. Check them against the
   host record. Note any early EOS, interruption or failure.
3. Record observations under benchmarks/results with photo hashes. Report
   individual trials and ranges per prompt. Compare rates using each
   trial's counts and span. Keep missing readings unavailable. Record the
   seed and cached positions since different stories can stop at different
   lengths. Do not combine different builds or clock settings.

### Reading the two stats pages

- Load includes validation, encoder and cache setup. The four after-load
  fields are a single sample once the model, tables and cache are ready.
- Story stats reports maximum heap use and minimum free arena, free
  partition and largest block sampled at active frames for this story.
  Compare used bytes with the 23,068,672-byte heap budget. Arena space
  is only unused space already held by the allocator. The kernel partition
  is separate. Sampling can miss transient peaks and keyboard allocations.
- First token is active time from starting the opening through presentation
  of the first non-EOS prediction. Loading, keyboard time and idle pauses
  are excluded. First word waits for a visible ASCII letter or digit.
- Prefill sums the cache forward times for the opening, including BOS.
  The rate divides opening IDs by those seconds. It excludes sampling,
  frame swaps and decoding text. Incomplete prefill or an invalid timer
  shows a dash. The host runner injects a synthetic clock.
- Decode counts subsequent non-EOS tokens through the last token frame.
  The rate includes sampling and display. The app truncates rates and
  seconds to three decimals. The story cap is 128 IDs including the
  opening. A 256-position diagnostic cannot substitute for this trial.

## Reproduce locally

Prepare the Step 35 models, Step 29 evaluation split and frozen tokenizer.
Use the [pinned two-build command](../apps/manti-psp/README.md#build-and-check-the-package)
after exporting the merge table. Run from the repository root.

```sh
.venv/bin/python -B -m tools.export_merges
.venv/bin/python -B tests/check_step43.py
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```

Use `--all` with check_step43.py for all Step 35 windows. To inspect
the stats pages before and after prefill with simulated frame times:

```sh
OUT=$(mktemp -d)
cc -std=c99 -O2 -Iruntime/include -Iapps/manti-psp tests/psp_ui_runner.c apps/manti-psp/{app,canvas,story}.c runtime/src/*.c runtime/kernels/scalar/*.c -lm -o "$OUT/ui" || exit 1
.venv/bin/python -B -c 'import sys; sys.stdout.buffer.write("A blue kite\0".encode("utf-16-le"))' | "$OUT/ui" models/manti-v0.1/{manti-int8.manti,manti.pieces} rki.motsksoox.m.m.m.motsks "$OUT" > "$OUT/log"
for f in "$OUT"/*.ppm; do sips -s format png "$f" --out "${f%.ppm}.png" >/dev/null; done
echo "$OUT"
```
