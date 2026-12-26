# Step 36 · Physical Mantı check

[Issue #50](https://github.com/gokmeroz/manti/issues/50) ·
[Build and deployment](../benchmarks/results/2026-12-26_step36_build.json) ·
[Desktop reference](step35.md)

**G4 passed on 2026-12-26.** The owner confirmed a physical PSP-3006
running 6.60 PRO-B9. All [six photographed trials](../benchmarks/results/2026-12-26_psp3006_step36.json)
showed PASS and 222/111 MHz before and after inference. The record
identifies each original result photo by SHA-256. The photos stay local.

The [16,521,600-parameter checkpoint](step34.md) was trained from scratch
and evaluated on CPU. See the [tokenizer checks](step30.md) and
[export and native decoding checks](step35.md). This diagnostic takes
fixed input IDs. Native encoding remains Step 37. The story menu still
uses external stories260K.

## Results

All 491,520 prompt logit comparisons passed across the six runs.
The largest displayed absolute error was 7.6293945e-6. All 18 sets
of four generated IDs and all displayed lines matched their respective
desktop references. INT8 and INT4 differed on P1 and P3 as expected.
For P2 both displayed `The little bird looked down and saw a small village.`

Each row gives medians across three trials. Parentheses give the minimum
and maximum first-token times. The three-token decode totals varied by
at most 413 µs within each row. The JSON retains every timing in µs.

| Format | Prompt (IDs) | Prefill (µs) | First token (µs) | Decode (tokens/s) |
| --- | --- | ---: | ---: | ---: |
| INT8 | P1 (5) | 10,298,147 | 10,298,632 (10,298,554–10,298,690) | 0.06933 |
| INT8 | P2 (8) | 16,485,635 | 16,486,186 (16,486,111–16,486,217) | 0.04851 |
| INT8 | P3 (7) | 14,422,161 | 14,422,646 (14,422,633–14,422,767) | 0.05391 |
| INT4 | P1 (5) | 14,625,383 | 14,625,869 (14,625,804–14,625,893) | 0.04883 |
| INT4 | P2 (8) | 23,405,840 | 23,406,327 (23,406,297–23,406,395) | 0.03417 |
| INT4 | P3 (7) | 20,479,556 | 20,480,041 (20,479,997–20,480,084) | 0.03797 |

| Format | Model load, median (range) in ms | Pieces load, median (range) in ms | Sampled peak heap (bytes) |
| --- | ---: | ---: | ---: |
| INT8 | 13,141.716 (13,127.451–13,243.345) | 25.095 (24.867–25.155) | 16,964,776 |
| INT4 | 9,155.695 (9,154.482–9,167.855) | 25.142 (25.114–25.224) | 10,628,264 |

INT4 saved 37.4% of sampled peak heap. INT8 decoded about 42% more
tokens per second on each prompt. Full-prefix recomputation took
14–21 seconds per subsequent token on average with INT8 and 20–30
seconds with INT4. These short runs do not measure full-story speed.

All trials used a 245,292-byte workspace. Minimum free partition memory
was 29,276,672 bytes with a minimum largest block of 29,018,624 bytes.
Free space inside the allocator arena fell to 2,008 bytes on the first
INT8 trial, 7,512 on subsequent INT8 trials and 6,344,024 on INT4.
Heap use rose from 552 to 760 bytes after the first cleanup and stayed
at 760 after the next five. The cause and longer-term behavior are unknown.

## Deployment

On 2026-12-26 the owner authorized a
separate installation at `ms0:/PSP/GAME/Manti36/`. Both prior Mantı
executables were backed up and left in place. All four files matched
their local copies byte for byte and by SHA-256. macOS created four
AppleDouble sidecars despite `cp -Xn`. They were left alone. The volume
ejected successfully.

## On the PSP

Launch **Manti Check 36** from Game → Memory Stick with PRO-B active.
Press X to start. Photograph the entire result screen before pressing
X again. The order is INT8 then INT4, repeated three times. Keep all
six screens, including any mismatch or error, and confirm device and
firmware. HOME quits. Hold O to stop at the next token boundary.

The [diagnostic](../apps/manti-check/main.c) uses a 22 MiB heap and
reads only its own files. Each trial loads one model and the MP01
pieces, generates four tokens per prompt and frees its allocations.
It reads clocks before and after and requires 222/111 MHz. No settings
are changed. The displayed text comes from the generated IDs.

The [comparison](../apps/manti-check/check.c) checks all 81,920 prompt
scores per trial within `1e-5 * (1 + abs(reference))`, then IDs and raw
bytes against that profile's desktop output. The three input lengths
are 5, 8 and 7. Times are microseconds. Prefill measures the initial
forward pass. First-token time includes the first argmax and excludes
loading. Decode sums the next three forward and argmax intervals,
excluding display and reference checks. Divide 3,000,000 by that sum
for tokens/s. Compare heap start, sampled peak and end separately
from minimum free arena, partition and largest block. Report medians
and ranges across trials.

## Rebuild and verify on the Mac

Use the ignored Step 35 files, including the two desktop JSON references.
The [generator](../tools/check36_reference.py) checks their hashes before
emitting local C tables. The SDK warns about PSP_LARGE_MEMORY. Check
the embedded MEMSIZE value and the final imports.

```sh
python3 -B tools/check36_reference.py > apps/manti-check/reference.inc
docker run --rm --pull=never --network none --platform linux/amd64 -v "$PWD/runtime:/source/runtime:ro" -v "$PWD/apps/manti-check:/source/apps/manti-check" -w /source/apps/manti-check pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945 sh -ec 'make -Bs; psp-nm check36.elf | grep " T manti_"; if psp-nm check36.elf | grep " sceNet"; then exit 1; fi; cp EBOOT.PBP /tmp/a.pbp; make -Bs; cmp EBOOT.PBP /tmp/a.pbp; sha256sum EBOOT.PBP'
python3 -B -m unittest discover -s tests -p test_check36.py -v
set -e
B=$(mktemp -d)
D=models/manti-v0.1
cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -Iruntime/include -Iapps/manti-check tests/check36_runner.c apps/manti-check/check.c runtime/src/*.c runtime/kernels/scalar/*.c -lm -o "$B/check"
for p in int8 int4; do "$B/check" "$D/manti-$p.manti" "$D/manti.pieces"; done
```

The host test uses a synthetic clock. Only physical photos can establish
timing, memory headroom, actual device parity and stability.

## Local regression checks

On 2026-12-26 both suites passed 201 tests with zero skips, including
the [record comparison](../tests/test_step36_evidence.py). PyTorch
warned that NumPy was unavailable. MantiBench helpers passed and
the tracked diff had no whitespace errors.

```sh
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```
