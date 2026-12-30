# Hardware evidence log: PSP-3006

Each entry is labelled as **measured** (from hardware output), **verified** (checked by the agent on the host)
or **hypothesis**. Machine-readable results are in `benchmarks/results/`.

## 2026-12-30 · Typed opening on the PSP-3006 (measured)

[One Step 43 run](../benchmarks/results/2026-12-30_psp3006_step43.json)
with `A blue kitty` reached a 26-word pause at 222/111 MHz. The minimum
free partition was 29,282,304 bytes and the minimum largest block was
29,024,256 bytes. See [Step 43](step43.md) for remaining checks.

[The second typed story](../benchmarks/results/2026-12-30_psp3006_step43_run2.json)
reached 59 cached positions at 222/111 MHz. Heap use after loading and
the sampled story peak both measured 18,939,288 bytes. The PSP displayed
0.484 tokens/s for prefill and 0.452 tokens/s after the first token.
The identical load readings may describe a single launch.

## 2026-12-10: Source provenance resolved (verified)

- The owner's build directory `~/Desktop/MantiBench` contains `EBOOT.PBP` with SHA-256 `5fa07384…`,
  which is identical to the hash recorded for the binary that ran on the PSP.
- Its `main.c` (5,507 B, `704202bc…`) and `Makefile` (351 B, `316e3a38…`) are byte-identical to
  `~/Downloads/MantiBench-v0.1-source.zip`. They are **not** the same as `mantibench-source.zip` (5,447/299 B), which
  AGENTS.md had already flagged as unconfirmed.
- Rebuilding that source with `pspdev/pspdev@sha256:197b0f4e…` (psp-gcc 15.2.0) on 2026-12-10 reproduced
  `EBOOT.PBP`, `PARAM.SFO`, `mantibench.elf` and `main.o` **bit-for-bit**. The source is committed as `e2752a2`.
- `PARAM.SFO` contains `MEMSIZE = 1`.
- Known-good copies with SHA256SUMS are in `backups/mantibench-v0.1-known-good/` (git-ignored).

## 2026-12-10: Storage `0x80010002` root cause (verified in source; hardware confirmation pending)

v0.1 opens `ms0:/PSP/GAME/MantiBench/read-test.bin` (with a hyphen, from the v0.1 README that called for a 128 MiB file).
The fixture that was deployed is `readtest.bin` (no hyphen, 64 MiB). `0x80010002` is the PSP kernel's
ENOENT code, which matches a missing file. This is the most likely cause. It is **confirmed only when v0.2 opens
`readtest.bin` successfully on the device**: v0.2 prints every attempted path with its return code, so the
result will confirm or refute this. If the legacy name is ever present with the wrong size, v0.2 reports a size mismatch and skips it.

## 2026-12-09: First baseline (measured, transcribed from photo)

222/111 MHz. Partition-2 allocation ≥ 50.00 MiB; largest block ≥ 49.75 MiB.
Scalar dot 50.09 and VFPU dot 70.14 nominal MFLOP/s (1.40×). Dot check PASS (exact reference −23/64 = −0.359375, verified on host).
Storage failed as described above; microphone pending. Full record:
`benchmarks/results/2026-12-09_psp3006_mantibench-v0.1.json`.

## v0.2 diagnostics

| Area | Change |
|---|---|
| Storage | Path probe described above; size check by lseek; distinct errors for open, seek, size mismatch, short read, I/O error and timer failure; 3 trials, 256 KiB buffer; MiB/s with binary units; median |
| RAM | `sceKernelTotalFreeMemSize`/`MaxFreeMemSize` printed separately from the unchanged v0.1 partition probe; the largest block is touched (one pattern word per 4 KiB page), verified, then freed; the C heap is stated as a fixed 256 KiB |
| Compute | Unchanged v0.1 workload, now run as 3 trials with median; an independent LCG input set is checked against a double-precision reference (host value −6.278004); tolerance abs 1e-5 + rel 1e-5; checksum printed. Disassembly verified: scalar loop keeps 4×`mul.s` + 4×`add.s` (no fused MAC) and the VFPU path keeps `lv.q`/`vdot.q` |
| Mic | Same 3 s captures (64 × 1024 samples at 22,050 Hz). The init code is printed and the requested format (mono s16) is labelled "requested", because the actual rate is not verified |
| UX | Output split into 4 pages (the debug screen holds 34 rows); a HOME exit callback was added; CPU/bus clock is printed at the start and the end |

## 2026-12-11 — v0.2 physical retest (transcribed from owner photos)

- **RAM:** 50.06 MiB free in the user partition, 49.81 MiB largest free block. Allocation lower bounds were 49.75 MiB for total and largest block. The 49.75 MiB touch test passed with 12,736 pages checked and zero mismatches.
- **Compute:** 222 MHz CPU and 111 MHz bus at start and end. Both dot input sets passed. Median scalar and VFPU throughput was 50.13 and 70.11 nominal MFLOP/s, respectively (1.40×).
- **Microphone:** Initialization and both captures succeeded. Quiet RMS was 286.2 and speech RMS was 898.0. Each capture returned 65,536 samples with zero clipping at the configured threshold. The requested rate was 22,050 Hz. The actual sampling rate is unverified.
- **Storage:** The PSP successfully opened `ms0:/PSP/GAME/MantiBench/readtest.bin` and confirmed 67,108,864 bytes. The follow-up photo shows three complete reads with a 256 KiB buffer. Throughput was 15.75, 15.74, and 15.74 MiB/s, with a 15.74 MiB/s median. First-read cache state was unverified.
- The displayed timings and open-code output match source commit `5c1e0af`. The local build hash was checked. The on-card hash is unavailable.

[Machine-readable retest record](../benchmarks/results/2026-12-11_psp3006_mantibench-v0.2.json)

The follow-up compute screen again passed both input checks and showed 50.13 scalar and 70.14 VFPU nominal MFLOP/s. Together with the reproducible v0.1 build and the v0.2 hardware evidence, these results satisfy Phase 0 (G0).

## 2026-12-19 — PSP-3006 physical memory check

Both applications initially gave the same launch error with System Software
6.60. The owner reported a reinstall and confirmed 6.60 PRO-B9. Both
applications then ran. The cause of the earlier error remains unconfirmed.

The [transfer record](../benchmarks/results/2026-12-19_psp_transfer.json)
identifies the three verified files. The [physical record](../benchmarks/results/2026-12-19_psp3006_step18.json)
contains the readings from all seven photos. IMG_9329 shows the Mantı
v0.0 memory check. Scalar selection, file loading and buffer allocation
passed. The model had five layers, width 64 and 512 vocabulary entries.

| Stage | Heap used (bytes) | Free in heap arena (bytes) |
| --- | ---: | ---: |
| Start | 552 | 216 |
| Model | 1,041,000 | 4,248 |
| Vocab | 1,048,264 | 5,176 |
| Buffers | 1,067,320 | 6,600 |
| Files | 1,048,264 | 25,656 |
| End | 552 | 4,312 |

Every row showed 50,914,048 bytes free in the user partition and a
largest block of 50,651,904 bytes. These readings do not establish the
maximum C heap allocation. Heap use increased by 1,066,768 bytes at
Buffers, 37 bytes above the calculated requests. After cleanup the
allocator reported the initial usage again. The sampled peak excludes
the program image, stack and any peaks between samples.

IMG_9323 through IMG_9328 show MantiBench v0.2. It reported 222/111 MHz
at the start and end. The 49.75 MiB touch test passed. The median of three
64 MiB reads was 15.71 MiB/s. Median scalar and VFPU dot rates were
50.13 and 70.14 nominal MFLOP/s. Both numerical checks passed. Quiet
and voice RMS were 174.3 and 334.7 with no clipped samples.

Mantı did not report clocks or generate text in this test. G2 remains open.

## 2026-12-19 — Step 19 offline Transformer inference

The owner photographed Mantı v0.0 running stories260K FP32 on the
physical PSP-3006 (IMG_9330.HEIC). The [Step 19 record](../benchmarks/results/2026-12-19_psp_generation.json)
includes the build and transfer hashes, both outputs and all seven
memory readings. The owner last reported 6.60 PRO-B9.

| Prompt IDs | Generated IDs on PSP | Match with desktop |
| --- | --- | --- |
| `1` | `403 407 261 378` | Exact |
| `1 4 7` | `419 432 383 286` | Exact |

Both runs reached the four-token budget. The PSP reported 222 MHz CPU
and 111 MHz bus before and after generation. Sampled heap use was
1,067,320 bytes before and after the two runs. Cleanup returned heap
use to 552 bytes. The user partition had 50,913,024 bytes free and a
largest free block of 50,650,880 bytes at every sample.

The [desktop reference](../benchmarks/results/2026-12-19_desktop_prompts.json)
and independent host decoding agree. The first sequence reads
`Once upon a time`. The PSP screen showed only token IDs. The run did
not measure speed or compare full logits. G2 remains open.

## 2026-12-19 — Step 20 offline text display

The owner supplied IMG_9331.HEIC from the PSP-3006. The
[Step 20 record](../benchmarks/results/2026-12-19_psp_text.json) includes
the verified file hashes, build settings, transfer checks and all seven
memory samples. The last owner-reported firmware was 6.60 PRO-B9.

| Prompt IDs | Generated IDs | PSP display |
| --- | --- | --- |
| `1` | `403 407 261 378` | `Once upon a time` |
| `1 4 7` | `419 432 383 286` | `\x01\x04s, there was` |

Both runs used the external stories260K FP32 model and stopped at the
four-token budget. All eight generated IDs and both text lines matched the
[desktop reference](../benchmarks/results/2026-12-19_desktop_prompts.json).
The second prompt supplies the two escaped control bytes.

The CPU and bus read 222 and 111 MHz before and after generation.
Sampled heap use peaked at 1,067,320 bytes and returned to the starting
552 bytes. The user partition had 50,912,768 bytes free and a largest
block of 50,650,624 bytes at each sample. The run did not measure latency
or throughput. Matching greedy IDs do not establish full logit parity.

## 2026-12-20 — Step 21 timing on PSP-3006

The [three trials](../benchmarks/results/2026-12-20_psp3006_step21.json)
used external stories260K FP32 at 222/111 MHz. Model and vocabulary
loads took a median 818.125 ms and 13.587 ms respectively. Each trial
loaded both files once. Cache state is unknown.

| Input IDs | Median prefill (tokens/s) | Median first token (ms) | Median decode (tokens/s) |
| --- | ---: | ---: | ---: |
| `[1]` | 45.595 | 21.997 | 15.025 |
| `[1, 4, 7]` | 45.149 | 66.511 | 8.949 |

First-token time includes prefill and excludes loading and display.
Decode counts the three subsequent IDs. The decoder recomputes the
full prefix each time, so these short runs cannot establish sustained
speed for longer text. All 24 summary values matched recalculation from
the photographed times at display precision.

IDs repeated across trials. Both final text lines and all eight IDs
matched the desktop reference. Sampled heap use peaked at 1,067,320
bytes and returned to 552 bytes in trial three. Step 21 did not compare logits.

## 2026-12-20 — Step 22 passed G2 on PSP-3006

The [physical record](../benchmarks/results/2026-12-20_psp3006_step22.json)
pairs IMG_9344 with IMG_9345. IMG_9338 shows an earlier timing report.
The record keeps its trials separate. All 48 displayed summary values
matched recalculation from the raw microseconds at display precision.

The [Step 22 build](../benchmarks/results/2026-12-20_psp_parity.json)
ran external stories260K FP32 offline at 222/111 MHz. All eight greedy IDs
matched the desktop in each of three trials. Both final text lines matched.
After trial 3 the PSP replayed both prompts and compared all 2,048 scores
with the [desktop reference](../benchmarks/results/2026-12-19_desktop_prompts.json).
Each score passed the limit `1e-5 * (1 + abs(reference))`. The photos
show aggregate results. The PSP did not export individual scores.

| Input IDs | Scores passed | Maximum absolute error | Row, token | Median first token | Median decode |
| --- | ---: | ---: | --- | ---: | ---: |
| `[1]` | 512/512 | 4.76837158e-6 | 0, 106 | 22.140 ms | 15.021 tokens/s |
| `[1, 4, 7]` | 1,536/1,536 | 1.14440918e-5 | 1, 28 | 66.560 ms | 8.943 tokens/s |

Median model and vocabulary loads took 819.169 ms and 13.633 ms.
First-token timing excludes loading and display. Decode covers three
subsequent tokens per prompt. Sampled heap use peaked at 1,067,528 bytes.
For reproduction, follow the [PSP procedure](../apps/manti-psp/README.md).

## 2026-12-23 — Step 26 passed on PSP-3006

The [physical record](../benchmarks/results/2026-12-23_psp3006_step26.json)
covers three FP32 trials followed by three INT8 trials of external stories260K
at 222/111 MHz. Each format passed all 2,048 logits against its own desktop
reference after trial 3. IDs and decoded bytes matched in every trial.

| Measurement | FP32 | INT8 |
|---|---:|---:|
| Model bytes | 1,040,192 | 276,256 |
| Sampled peak heap bytes | 1,067,576 | 303,640 |
| Median model load (ms) | 804.310 | 229.747 |
| Median first token (ms), 1 / 3 input IDs | 22.125 / 66.589 | 34.740 / 104.340 |
| Median decode (tokens/s), 1 / 3 input IDs | 15.015 / 8.939 | 9.581 / 5.725 |

INT8 reduced sampled peak heap by 71.6% and loaded faster. Decode throughput
fell by about 36% on these prompts. First-token times exclude loading and
display. The [protocol](../apps/manti-psp/README.md) measures three tokens
after the first. Step 28 adds held-out quality and INT4 measurements.

## 2026-12-25 — Step 28 passed on PSP-3006

All nine trials of external stories260K matched desktop IDs and text
on 6.60 PRO-B9 at 222/111 MHz. Each format passed 2,048 logits on replay.
INT4 reduced the maximum sampled heap to 196,344 bytes and loaded fastest.
Median decode for the one-ID prompt fell from 15.019 tokens/s in FP32 to
9.583 in INT8 and 6.930 in INT4. See the [comparison](step28.md) and
[physical record](../benchmarks/results/2026-12-25_psp3006_step28.json).

## 2026-12-26 · First Mantı checkpoint on PSP-3006

[Step 36](step36.md) passed all six fixed-prompt trials at 222/111 MHz
on 6.60 PRO-B9. INT8 peaked at 16,964,776 sampled heap bytes and INT4
at 10,628,264. The [record](../benchmarks/results/2026-12-26_psp3006_step36.json)
includes all load and generation times. The first INT8 cleanup left
208 extra bytes allocated. The next five cleanups showed no further growth.

## 2026-12-28 · KV cache on PSP-3006 (measured)

[Step 39](step39.md) passed six trials on 6.60 PRO-B9 at 222/111 MHz.
All 491,520 prompt logits passed and each 256-position sweep matched
the host ID fingerprint. INT8 produced about 0.484 tokens/s on short
prompts and INT4 about 0.341. Sampled peak heap reached 18,847,912 and
12,511,400 bytes respectively. The first cleanup left 208 extra bytes
and the next five showed no further growth. See the
[physical record](../benchmarks/results/2026-12-28_psp3006_step39.json).

## Open items

- FP32 cleanup returned to 552 bytes twice, then rose to 760 bytes during
  trial 3, which includes the score comparison. All six subsequent INT8 and INT4 trials began
  and ended at 760 bytes. The cause and longer-term behavior remain unknown.

- Battery health is unmeasured.
- 333 MHz runs require owner approval and are not planned yet.
- An FP32 matrix-vector workload larger than the cache is deferred to the runtime work (AGENTS.md Task D, "future workload").
- The fixture's integrity on the card is not checked by the PSP (no on-device hash). Compare SHA-256 on the host instead.

**2026-12-29 physical Step 41 observation (measured).** The first opening
produced a 32-word paused story on the PSP-3006 at 222/111 MHz.
The app displayed 0.453 tokens/s after the first token. See the
[physical record](../benchmarks/results/2026-12-29_psp3006_step41.json).
A second run with the same opening is pending.
