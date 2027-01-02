# Mantı — Project specification and coding-agent instructions

**Status:** G0–G4 passed / Two typed stories observed on PSP, ID checks and timing trials pending / Step 49 mix recount awaits owner review

**Last updated:** 2027-01-02

**Primary target:** Sony PSP-3006 (real hardware)  
**Project name:** Mantı (ASCII repository/package slug: `manti`)  
**Owner:** Göktuğ Mert Özdoğan

> Small in size. Rich in capability.

Mantı is an open-weight, offline generative AI project inspired by Turkish mantı: small parcels with a surprisingly rich filling. Its identity is not tied to a particular console. The PSP is the first and deliberately difficult deployment target, not a restriction on where the models may run.

This file is the source of truth for initial coding-agent work. Treat measured hardware facts, assumptions, design proposals and future goals as separate categories. Update this document and the evidence log when new measurements invalidate an assumption. Do not claim a milestone has been achieved until its acceptance criteria are met.

## 1. Mission and non-negotiable constraints

Build a small, useful language model and a portable native inference runtime that can run completely offline on severely resource-constrained hardware. Train and evaluate the model on a development computer or rented GPU, then transfer the trained artifact to the PSP. Publish reproducible training recipes, open weights and inference software so other people can use and fine-tune the model on other platforms.

- **Offline inference is mandatory, not a fallback mode.** No API calls, network requests, remote inference, cloud fallback, telemetry, authentication or server dependency in the deployed runtime. Training, development, downloading and publication may use the internet. An optional online mode is out of scope, including for future releases unless the owner explicitly changes the requirements.
- **Text generation first.** v0 is a real native text-generation system. Do not implement speech, image generation, MoE or an elaborate UI before the text runtime has passed its hardware gates.
- **Real hardware matters.** PPSSPP is useful for functional tests, not authoritative for RAM, timing, battery or storage results on physical hardware.
- **No wrappers masquerading as models.** An external model may be used to validate the runtime, but the Mantı model release must contain an independently trained checkpoint, a documented architecture and a reproducible recipe. Clearly distinguish pre-training from scratch, fine-tuning and distillation.
- **No unnecessary spending.** GPU rental is not authorized until the hardware and end-to-end inference proof of concept pass. Do not create paid cloud resources, launch paid jobs, or make purchases without explicit approval.
- **Preserve the device.** Do not flash firmware, reformat the Memory Stick, modify existing games, change clock settings without approval, or write to `flash0:`/`flash1:`. Work within Mantı's own application directory. Do not install a permanent bootloader or firmware flasher.
- **Keep the runtime portable.** The model format and scalar inference core must not depend on PSP headers, types or system calls. Isolate platform-specific code.
- **Do not fabricate progress.** No invented quality, latency, speed, maximum parameter count, costs, novelty claims or research results. Publish measured results with provenance.

## 2. Current hardware facts and evidence

### 2.1 Target inventory

| Item | Value | Evidence / status |
|---|---|---|
| Device | Sony PSP-3006 | Owner confirmed |
| CPU | MIPS Allegrex, 32-bit | Hardware specification |
| Maximum CPU clock | 333 MHz | Hardware specification; not benchmarked yet |
| Physical main RAM | 64 MiB | Hardware specification |
| Firmware | 6.60 PRO-B9 | Owner confirmed this version for the successful 2026-12-19 retest. The exact revision for earlier runs remains unverified. |
| Memory Stick reported capacity | 14 GB | Owner reported; exact units/card model unknown |
| Available storage | 5,147 MB | Owner reported; enough for initial releases |
| Screen | 480 × 272 | Hardware specification |
| Microphone | Integrated | Basic capture passed on 2026-12-11 and 2026-12-19 |
| Host | Apple Silicon Mac (ARM64) | Docker manifest error and successful AMD64 emulation |
| Toolchain | PSPSDK in `pspdev/pspdev:latest` (linux/amd64) | Successful build reported by owner |
| Battery health | Unknown | Not yet measured |

### 2.2 First real MantiBench results

The owner supplied a photograph of MantiBench v0.1 executing on the physical PSP after activating PRO-B. This is the current baseline, not the target performance of the language model.

| Measurement | Observed result |
|---|---:|
| Firmware value printed by benchmark | `0x06060010` |
| CPU clock | 222 MHz |
| Bus clock | 111 MHz |
| User RAM allocatable | ≥ 50.00 MiB |
| Largest block | ≥ 49.75 MiB |
| Scalar dot-product throughput | approximately 50.09 nominal MFLOP/s |
| VFPU dot-product throughput | 70.14 nominal MFLOP/s |
| VFPU speedup | 1.40× |
| Numerical dot-product check | PASS; displayed values approximately −0.35938 and −0.35938 |
| Storage test | `open failed 0x80010002` — unresolved |
| Microphone test | Awaiting X; screen requests 3 seconds of silence; no final results supplied |

Interpretation:

- The CPU/VFPU numbers describe a particular floating-point dot-product microbenchmark, likely with cache-resident vectors. They are **not** sustained memory bandwidth, quantized matrix-vector performance or LLM tokens/sec. Do not extrapolate a guaranteed LLM speed from them.
- The RAM measurements are lower bounds under the benchmark's particular executable, firmware, heap, thread and memory partition configuration. They do not imply that `malloc()` can return a 50 MiB block, that all 64 MiB are available, or that a larger inference executable will have the same allocation headroom.
- The 333 MHz configuration must be measured separately, with owner approval and a stable power supply. Do not assume proportional speedup.
- Storage capacity is adequate. Storage **read throughput and reliability** have not been established. The file-open error does not prove the Memory Stick is faulty.

### 2.3 Build and deployment history

The original build failed because Docker was not running, then because the image had no ARM64 manifest. Running the AMD64 image under emulation succeeded. The successful build generated an EBOOT.PBP containing a stripped ELF payload; the build log included `mksfoex -d MEMSIZE=1` and a warning that `PSP_LARGE_MEMORY` is unnecessary when targeting firmware above 3.90. Record this warning; verify the actual generated metadata rather than assuming a flag's behavior from its name.

The transferred `EBOOT.PBP` was approximately 139 KB; the PBP magic was `00 50 42 50`. The local and transferred SHA-256 hashes matched:

```
5fa07384818f5155b9ec5ca395371f6e871ee1304838b84664f6c9a12a513b33
```

This proves the compared files matched byte-for-byte, not that the program was valid for every PSP firmware. It subsequently ran after custom firmware activation. Earlier symptoms included a corrupted-data launch error and an improperly ejected disk warning. macOS AppleDouble files (`._*`) were present. Keep future deployments minimal and safely eject the disk.

**Update 2026-12-10 — provenance gap resolved:** the running binary's source is `~/Downloads/MantiBench-v0.1-source.zip` (identical to `~/Desktop/MantiBench`), committed as `apps/mantibench` at `e2752a2`; rebuilding it with the pinned image reproduces `5fa07384…` bit-for-bit. It opens `read-test.bin` (hyphen) while `readtest.bin` was deployed — the probable cause of `0x80010002`, pending hardware confirmation. See `docs/hardware.md`. The original note follows for history.

**Original source provenance gap:** The previously supplied `mantibench-source.zip` contains `main.c` (5,447 bytes) and a 299-byte Makefile. Its source opens `ms0:/PSP/GAME/MantiBench/readtest.bin`, uses `BUILD_PRX = 1`, and prints different benchmark messages from the actual photograph/build log (including a two-second microphone test instead of three). The real build log includes `-ffp-contract=off`, a different Makefile size, and packaging of a stripped ELF. Therefore the archive is not confirmed to be the exact source of the running binary. Retrieve/inspect the owner's actual working source and record its commit or hashes before changing it. Do not silently substitute the archived version or assume the storage bug is caused by a specific line in it.

**2026-12-11 v0.2 physical retest:** RAM touch, scalar/VFPU numerical checks and basic microphone capture passed at 222/111 MHz. The PSP opened the corrected storage path and verified the 64 MiB fixture size. The follow-up storage photo shows three complete reads with a median of 15.74 MiB/s. Together with the verified build, these results satisfy Phase 0 (G0). See `docs/hardware.md` and the v0.2 record in `benchmarks/results/`.

**2026-12-19 physical Step 18 check:** Mantı started, loaded stories260K
and its vocabulary, and allocated the 19,052-byte workspace. Sampled heap
use peaked at 1,067,320 bytes and returned to the starting 552 bytes.
See [the physical record](benchmarks/results/2026-12-19_psp3006_step18.json).

**2026-12-19 physical Step 19 check:** The PSP generated four token IDs
per prompt using the external stories260K FP32 model at 222/111 MHz.
All eight IDs matched the desktop reference. See the
[Step 19 record](benchmarks/results/2026-12-19_psp_generation.json).
The PSP displayed IDs only. G2 remains open.

**2026-12-19 physical Step 20 check:** The PSP generated and displayed
`Once upon a time` offline. Both fixed prompts matched the desktop token
sequences and displayed text at 222/111 MHz. See the
[Step 20 record](benchmarks/results/2026-12-19_psp_text.json).
Issue #13 remains open for timing and full logit comparison.

**2026-12-20 physical Step 21 check:** At 222/111 MHz the median decode
rates were 15.025 and 8.949 tokens/s for one and three input IDs
respectively with external stories260K FP32. See the
[three trials](benchmarks/results/2026-12-20_psp3006_step21.json).
Issue #13 remains open for Step 22 comparison of all 2,048 prompt logits.

**2026-12-20 physical Step 22 check — G2 passed:** The PSP checked all
2,048 prompt logits within tolerance. Greedy IDs matched in all three
trials and both displayed lines matched the desktop. The sampled heap
peak was 1,067,528 bytes. Trial 3 ended 208 bytes above its initial heap
use. See the [physical record](benchmarks/results/2026-12-20_psp3006_step22.json).
These results apply to external stories260K FP32 at 222/111 MHz.

**2026-12-23 physical Step 26 check:** External stories260K FP32 and INT8
each passed all 2,048 logits, IDs and text at 222/111 MHz. INT8 reduced
sampled peak heap from 1,067,576 to 303,640 bytes and decoded more slowly.
The 208-byte increase in FP32 trial 3 persisted without further growth
over three INT8 trials. See the [physical record](benchmarks/results/2026-12-23_psp3006_step26.json).

**2026-12-23 story interface:** A menu and story screen replaced the
benchmark log as the first thing the PSP application shows. The owner ran
it on the PSP-3006 and reported that it works. No timings, photos or
hardware check results were recorded for this build. This does not change
any gate. See the [application README](apps/manti-psp/README.md).

**2026-12-24 desktop Step 28 comparison:** On the same 534 held-out
next-token targets, external stories260K perplexity was 10.087 for FP32,
10.099 for INT8 and 12.160 for INT4. Both fixed continuations still
matched. See the [quality record](benchmarks/results/2026-12-24_desktop_quality.json)
and [method](docs/step28.md).

**2026-12-25 physical Step 28 check — G3 passed:** The PSP-3006 on
6.60 PRO-B9 at 222/111 MHz passed all 6,144 prompt logits across three
formats. IDs and text matched in all nine trials. INT4 loaded fastest,
used the least heap and decoded slowest. The 208-byte increase in FP32
trial 3 persisted without further growth through six quantized trials.
See the [physical record](benchmarks/results/2026-12-25_psp3006_step28.json).

**2026-12-25 desktop Step 29 data:** The owner chose SimpleStories
(MIT, written by gpt-4o-mini) in [ADR 0004](docs/decisions/0004-training-data.md).
From the pinned revision, 28 duplicate copies were removed and no near
copies were found. The splits hold 2,094,387 training, 21,281 validation
and 21,371 evaluation stories. Raw and split text stay in ignored `data/`.
See the [method](docs/step29.md) and [record](benchmarks/results/2026-12-25_step29_simplestories.json).

**2026-12-25 desktop Step 30 tokenizer:** The owner chose Hugging Face
`tokenizers` (0.23.3) and 4,096 pieces in [ADR 0005](docs/decisions/0005-tokenizer.md).
Byte-level BPE was trained on the training split only. An 8,192-piece
candidate saved 4.2% of validation tokens and doubled the embedding table.
The frozen file `training/tokenizer/manti-v0.1/tokenizer.json` gives
617,734,116 training tokens. A standard-library reference matched
Hugging Face on all 21,281 validation stories and 29 parity cases.
See the [method](docs/step30.md) and [record](benchmarks/results/2026-12-25_step30_tokenizer.json).
No model has been trained.

**2026-12-26 desktop Step 31 decoder:** The PyTorch prototype has
16,521,600 unique parameters. CPU shape, tying, causality, scalar parity
and repeatable gradient tests passed. See [ADR 0006](docs/decisions/0006-decoder.md)
and the [record](benchmarks/results/2026-12-26_step31_decoder.json).
No weights were trained. G4 remains open.

**2026-12-26 desktop Step 32 training and resume:** A 140,384-parameter
test model overfit one training story. After a pause at update 37, all
checkpoint fields at update 100 matched the uninterrupted CPU run exactly.
The 16.52M prototype remains untrained and G4 is open. See the
[method](docs/step32.md) and [record](benchmarks/results/2026-12-26_step32_resume.json).

**2026-12-26 desktop Step 33 pilot:** The 16,521,600-parameter decoder
trained for 32 updates on the M1 CPU. Validation loss on eight stories
fell from 8.419 to 6.289 nats per target. Checkpoint resume matched
exactly. Greedy generation repeated a period 24 times. The full training
budget remains undecided and G4 is open. See the [pilot](docs/step33.md)
and [measurements](benchmarks/results/2026-12-26_step33_pilot.json).

**2026-12-26 desktop Step 34 checkpoint:** The 16,521,600-parameter
decoder trained from scratch for 1,048,576 targets on the local M1 CPU.
Perplexity was 50.386 over 76,250 targets from the first 256 evaluation
stories. Greedy outputs repeat phrases and change characters. The weights
remain local. G4 is open pending export and verification. See the
[method and examples](docs/step34.md) and [record](benchmarks/results/2026-12-26_step34_checkpoint.json).

**2026-12-26 desktop Step 35 export:** The native desktop app matched
all 245,760 prompt logits within tolerance across FP32, INT8 and INT4.
Greedy IDs and bytes matched each profile's reference. Perplexity on the
Step 34 sample was 50.386, 50.389 and 50.663 respectively. Native decoding
passed all 33 fixtures. Native encoding remains Step 37. G4 awaits the
physical test. See [Step 35](docs/step35.md) and the
[record](benchmarks/results/2026-12-26_step35_desktop.json).

**2026-12-26 physical Step 36 check — G4 passed:** The PSP-3006 on
6.60 PRO-B9 at 222/111 MHz ran the first Mantı checkpoint offline.
INT8 and INT4 matched desktop IDs and text in all six trials. All
491,520 prompt logit comparisons passed. Heap use after cleanup rose
208 bytes once and stayed flat. See [Step 36](docs/step36.md) and the
[physical record](benchmarks/results/2026-12-26_psp3006_step36.json).

**2026-12-28 desktop Step 37 encoding:** Portable C matched all 33
fixtures and 6,296,307 IDs across 21,281 validation stories. The MB01
table is 23,544 bytes. The encoder cross-compiled for PSP. Physical input
remains Step 42. See [Step 37](docs/step37.md) and the
[desktop record](benchmarks/results/2026-12-28_step37_encoder.json).

**2026-12-28 desktop Step 38 KV cache:** Incremental decoding matched all
371,712 fixed-run logits and all 15 greedy ID sequences and decoded byte
strings across Mantı and stories260K in FP32, INT8 and INT4. Mantı uses
2,097,152 KV bytes at 256 positions. Both apps cross-built. Physical cache
verification remains Step 39. See [Step 38](docs/step38.md) and the
[desktop record](benchmarks/results/2026-12-28_step38_cache.json).

**2026-12-28 physical Step 39 cache check:** All six trials on the PSP-3006
with 6.60 PRO-B9 at 222/111 MHz passed the fixed prompts and the 256-position
fingerprint and capacity checks. Decode rates after the first token improved
6.99–9.99× over Step 36 on the three short prompts. Heap after cleanup
rose 208 bytes once and remained flat. See [Step 39](docs/step39.md) and
the [physical record](benchmarks/results/2026-12-28_psp3006_step39.json).

**2026-12-29 physical Step 41 observation (measured).** The first opening
produced a 32-word paused story on the PSP-3006 at 222/111 MHz.
The app displayed 0.453 tokens/s after the first token. See the
[physical record](benchmarks/results/2026-12-29_psp3006_step41.json).
A second run with the same opening is pending.

**2026-12-30 desktop Step 42 typed openings.** The host UI runner matched
the Python IDs for eight typed inputs. Both local suites passed 227 tests.
Two builds matched. The [physical checklist](docs/step42.md) remains open.
See the [host record](benchmarks/results/2026-12-30_step42_openings.json).

**2026-12-30 desktop Step 43 review.** Cached and full native inference
matched exactly on 1,498 held-out targets per precision across FP32,
INT8 and INT4. See the [quality sample](benchmarks/results/2026-12-30_step43_quality.json)
and [trial checklist](docs/step43.md). The v0.2 gate remains open.

**2026-12-30 physical Step 43 observation.** The PSP generated a story from
the typed opening `A blue kitty`. [Story and stats](benchmarks/results/2026-12-30_psp3006_step43.json)
show 0.455 tokens/s after the first token. The [second run](benchmarks/results/2026-12-30_psp3006_step43_run2.json)
processed 13 input IDs in 26.808 s. The desktop replay matched the visible
story and cache length. Individual PSP opening IDs remain unverified.

## 3. Project phases and release boundaries

| Phase | Scope | Gate before advancing |
|---|---|---|
| Phase 0 | MantiBench diagnostics; toolchain and repeatable deployment | RAM, storage, scalar/VFPU and microphone diagnostic results or explicit documented unresolved issues; reproducible source/build provenance |
| v0.0 | Portable native scalar runtime, known tiny pretrained model, fixed prompts | Correct logits/token sequence on desktop and physical PSP; offline operation; benchmark log |
| v0.1 | Own small trained Mantı text model (~16M), FP32 reference and quantized artifact | Reproducible export; native PSP inference; documented quality and memory use |
| v0.2 | INT8/INT4 optimization, KV cache, tokenizer, interactive text input | Numerical regression suite; RAM headroom; measured throughput, latency and quality |
| v0.x / text release | Scale toward ~64M, optimize real hardware, publish open weights and runtime | Fits verified memory budget or explicitly labeled streaming mode; public evaluation and installation guide |
| v1 | Offline speech-to-text + Mantı Text | Separate speech model, measurable WER/latency and working local audio pipeline |
| v2 | Offline text-to-speech / voice interaction | Separate lightweight TTS; measured latency and intelligibility |
| v3 | Offline image generation | Small conditional pixel-art generator, e.g. 32×32 or 64×64; actual hardware generation demonstrated |
| v4+ | Unified offline multimodal runtime and experimental sparse models | Safe model lifecycle, measured load/switch latency, no network dependency |

Versions after text are roadmap candidates, not parallel development commitments. The order of speech and pixel generation can be revisited with owner approval. A text release is valuable without any future modality.

The PSP menu title `Manti V0.4` is a label chosen by the owner for the application. It does not mean that phases v0.1 or v0.2 are complete. Use the gates to describe progress.

## 4. Repository layout (proposed)

Use a monorepo initially, with a dedicated diagnostics application. If the owner has already created a repository structure, inspect it first and make minimal compatible changes. Do not overwrite an existing README, license or workflow without review.

```text
manti/
├── AGENTS.md                    # this file
├── README.md                    # public overview and verified quickstart
├── .gitignore
├── docs/
│   ├── architecture.md
│   ├── hardware.md
│   ├── decisions/               # ADRs for consequential decisions
│   └── deployment-psp.md
├── apps/
│   ├── mantibench/              # existing diagnostic application
│   └── manti-psp/               # native PSP story app and hardware check
├── runtime/
│   ├── include/manti/           # public C interfaces
│   ├── src/                     # portable inference, model loading, tokenizer
│   ├── kernels/scalar/          # correct portable baseline
│   ├── kernels/vfpu/            # PSP-only optimized kernels
│   └── platform/               # desktop and PSP file/time/alloc abstractions
├── training/
│   ├── configs/                 # versioned experiment configurations
│   ├── data/                    # dataset scripts, not raw training corpora
│   ├── tokenizer/
│   ├── model/
│   └── scripts/                 # train, resume, evaluate
├── tools/                       # checkpoint export, quantization, inspection
├── tests/                       # numerical, parser, tokenizer and integration tests
├── benchmarks/
│   ├── configs/
│   └── results/                 # small machine-readable result files
└── .github/workflows/           # host tests; cross-build smoke tests
```

Prefer C99/C11 for the portable runtime, C and PSPSDK for the PSP platform, Python and PyTorch for the training/reference implementation. Use Make for PSP builds and a simple host build (Make or CMake). Avoid introducing a general framework, package manager or infrastructure service merely for elegance. Pick and document dependency versions; pin toolchain image digests once reproducibility is established.

## 5. Immediate coding-agent assignment — Phase 0 only

### Task A: Recover actual source and create reproducible builds

1. Inspect the owner's actual `~/Downloads/MantiBench` or supplied repository contents. Identify the exact `main.c`, Makefile, `EBOOT.PBP` and build flags. The agent may not have access to the local Mac: if not, ask the owner to provide the working source directory, not private files or an entire home directory.
2. Record source hashes, compiler version, PSPSDK version or image digest, build flags, firmware target and PBP packaging mode. Preserve the known-working executable as a locally backed-up artifact before rebuilding.
3. Import source into `apps/mantibench/` with a clear build README. Do not commit unrelated executables, personal files or the 64 MiB random fixture.
4. Build using the proven ARM64-host workaround:

```bash
# From the directory containing MantiBench's Makefile and main.c:
docker pull --platform linux/amd64 pspdev/pspdev:latest
docker run --rm --platform linux/amd64 \
  -v "$PWD:/source" -w /source pspdev/pspdev:latest make
ls -lh EBOOT.PBP
xxd -l 16 EBOOT.PBP
```

The previously pulled image digest was `sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945`. Verify before pinning; tag contents can change. A successful cross-build is not a hardware pass.

### Task B: Repair storage benchmark

Prior observed error: `0x80010002` (file/directory not found). The test file was previously present at `/Volumes/PSP/PSP/GAME/MantiBench/readtest.bin` and had size 64 MiB. This does not establish that the runtime used that path or that the file remains there.

Owner-side checks (read-only; PSP connected in USB mode, verify volume name first):

```bash
ls -lh /Volumes/PSP/PSP/GAME/MantiBench/readtest.bin
cd ~/Downloads/MantiBench
grep -nE 'sceIoOpen|readtest|ms0:|ef0:' main.c
shasum -a 256 readtest.bin /Volumes/PSP/PSP/GAME/MantiBench/readtest.bin
```

Implement a diagnostic path probe in the actual working source:

- Print the exact attempted path and return code. Verify PSP path prefix `ms0:/` on this Memory Stick installation. Inspect the launch argument or working directory if the platform supplies one; validate any derived path before use.
- Try only explicit documented candidate paths within our app directory. Prefer a resolved path relative to the installed executable when reliable, with a known absolute fallback. Do not scan the entire user's Memory Stick or read game files.
- Distinguish open failure, size mismatch, short read, EOF, I/O error and timer failure. Confirm exactly 67,108,864 bytes for the 64 MiB fixture. Handle partial reads and close handles on all paths.
- Use monotonic hardware timing and a correctly sized integer or floating-point calculation. Compute MiB/s = bytes / (2^20 × elapsed seconds). Avoid arithmetic overflow; keep units explicit.
- Run three sequential trials, report individual values and median. Distinguish first read from repeated reads; do not label a read as cold if caching is unverified. Begin with a 256 KiB aligned buffer. Optionally compare 64, 256 and 1,024 KiB buffers once the basic test works.
- Do not write to the card from the benchmark unless the owner separately approves a scoped write test. Use a host-generated fixture.

Fixture and minimal deployment on macOS:

```bash
dd if=/dev/urandom of=readtest.bin bs=1m count=64
# Verify PSP is mounted as /Volumes/PSP before executing these.
DEST=/Volumes/PSP/PSP/GAME/MantiBench
mkdir -p "$DEST"
cp EBOOT.PBP readtest.bin "$DEST/"
shasum -a 256 EBOOT.PBP "$DEST/EBOOT.PBP"
shasum -a 256 readtest.bin "$DEST/readtest.bin"
sync
diskutil eject /Volumes/PSP
```

If the volume has another name, adapt the path explicitly. Back up any prior Mantı binary before overwriting it. Do not transfer source files, `.elf`, `.o`, standalone `PARAM.SFO` or macOS metadata; EBOOT.PBP contains its own packaging metadata. Inspect and remove only Mantı-related AppleDouble files if necessary and approved. Do not perform recursive cleanup on unrelated game directories. Disconnect only after successful ejection.

### Task C: Finish microphone test

The current device screen requests X followed by three seconds of silence. Complete that test and the following speech prompt before exiting if the application is still running. Follow the actual displayed duration; do not assume the archive's two-second version matches.

Record initialization and capture status, actual sample rate, channel count, sample format, samples captured, quiet RMS, voice RMS, peak amplitude and clipped-sample count if supported. A successful capture with speech energy above quiet energy establishes basic microphone functionality, not recognition quality. If the capture API fails, log the exact signed/hex error, verify the PSPSDK API contract and supported sample block sizes/rates, and preserve the other benchmark results. Do not record, retain or upload personal audio by default.

### Task D: Harden RAM and compute diagnostics

- Report total free user-partition memory and largest free block separately. Distinguish partition allocation from C heap allocation. Touch allocated blocks using a documented pattern, free them immediately and handle allocation failures cleanly. Avoid probing kernel or volatile partitions without a verified, safe use case.
- Preserve the existing dot-product baseline. Repeat with independent inputs and a high-precision host reference. Ensure the compiler cannot optimize away the measured workload; validate assembly or disassembly and output checksum. Compare within documented absolute/relative tolerances, not exact floating-point equality by default.
- Add a future workload representative of inference: FP32 matrix-vector multiplication over arrays exceeding small caches, then INT8/INT4 kernels after those formats are implemented. Keep the existing dot benchmark results comparable.
- Report elapsed time, operation definition (e.g. two nominal FLOPs per multiply-add), clock, vector length, repetitions, compiler flags and median of repeated trials. Report errors separately, never as zero throughput.
- The 333 MHz benchmark is a later owner-approved experiment. First document the 222/111 MHz baseline; do not change firmware settings automatically. Record the actual clocks before and after any permitted test, and restore original settings afterward.

### Task E: Evidence and acceptance

Write a small JSON or CSV results artifact (or copy manually from the screen if needed) and a short human-readable hardware report. A proposed result record:

```json
{
  "schema_version": 1,
  "device": "PSP-3006",
  "environment": "physical",
  "firmware": "6.60 PRO-B (revision unverified)",
  "source_commit": null,
  "cpu_mhz": 222,
  "bus_mhz": 111,
  "ram_allocatable_mib_lower_bound": 50.0,
  "largest_block_mib_lower_bound": 49.75,
  "scalar_dot_nominal_mflops": 50.09,
  "vfpu_dot_nominal_mflops": 70.14,
  "dot_check_pass": true,
  "storage_read_mib_s": null,
  "storage_error": "0x80010002",
  "microphone": {"status": "pending"}
}
```

This example transcribes the first observed hardware baseline; it is not a newly executed benchmark. `null` means unmeasured, not zero. Include date, source digest, executable digest and raw observations when available. Do not replace measured results with projections.

**Phase 0 gate:** known-working source and reproducible build, storage throughput result or documented blocker, RAM allocation evidence, CPU/VFPU validation, microphone result or documented blocker. Do not declare the storage or microphone tests passed until the owner supplies actual results. An incomplete microphone test need not block text-only development once explicitly documented. Storage throughput is required before evaluating streaming designs, but a RAM-resident proof of concept may proceed without it after basic file loading is verified.

## 6. v0 text runtime architecture (start after Phase 0 gate)

### 6.1 End-to-end flow

```text
Development / training (Mac or approved GPU)
  licensed dataset -> tokenizer -> PyTorch reference -> training checkpoint
  -> offline exporter / quantizer -> model artifact + manifest
                                      |
                               one-time file transfer
                                      v
Physical PSP or desktop (no internet)
  local model file -> safe loader -> tokenizer -> token IDs
  -> embedding -> Transformer layers + KV cache -> logits
  -> sampler -> next token -> detokenizer -> display / stdout
  -> repeat until EOS, context limit, cancel or token budget
```

A desktop reference must work before PSP-specific optimization. Test with a tiny deterministic synthetic model, then a known compatible pretrained checkpoint. Possible external reference: Karpathy's `llama2.c` and TinyStories-style checkpoints; verify architecture, licenses and file formats before adoption. Do not simply claim another project's model as Mantı. Keep third-party baselines separate and attributed.

### 6.2 Proposed architecture

Use a conventional LLaMA-style decoder-only Transformer with causal attention, RoPE, RMSNorm, SwiGLU, grouped-query attention (GQA), bias-free projections and tied input/output embeddings. Prefer standard architectures supported by Hugging Face Transformers so desktop users do not need arbitrary remote code. Step 31 verified the small architecture on CPU with untrained weights. The base candidate remains a proposal. Validate tensor shapes and parameter counts against actual framework instantiation.

| Hyperparameter | Small prototype (Step 31 CPU) | Base candidate (proposal) |
|---|---:|---:|
| Hidden width | 384 | 768 |
| Layers | 8 | 10 |
| Query heads | 6 | 12 |
| KV heads | 2 | 4 |
| Head dimension | 64 | 64 |
| SwiGLU intermediate width | 1,280 | 1,792 |
| Vocabulary | 4,096 | 8,192 |
| Context target | 256 | 256 initially; 512 stretch |
| Embedding/output tying | Yes | Yes |
| Biases | No | No |
| Approximate parameter count | 16.52M | 63.32M |
| Deployment | INT8 then INT4 | INT4 candidate |

For standard bias-free GQA with query width equal to hidden width, define `d = hidden size`, `L = layers`, `h = query heads`, `k = KV heads`, `f = FFN width`, `V = vocab size`, `d_h = d/h`. Tied embeddings and final/layer RMSNorm give:

```
P = V*d + L*(2*d*d + 2*d*k*d_h + 3*d*f + 2*d) + d
```

The base candidate contains exactly 63,323,904 parameters under these assumptions. Actual checkpoint tensor counts may differ with architecture choices. Do not mistake parameter count for training token count. Aim for useful capability and quality per resource, not the largest number printed on a model card. Compare a smaller INT8 checkpoint against a larger INT4 checkpoint at similar memory budgets.

### 6.3 Memory budget

Use decimal MB for raw parameter storage and binary MiB for physical memory. One MiB is 1,048,576 bytes. Measure allocations in bytes and convert at presentation time.

```
raw_weight_bytes = ceil(P * bits_per_weight / 8)
KV_bytes = 2 * L * context_tokens * k * d_h * bytes_per_cache_value
peak = executable/runtime allocations + resident weights + quantization metadata
       + KV cache + activations/scratch + tokenizer + I/O/UI buffers
       + alignment/allocator overhead
```

Base candidate at 63,323,904 parameters:

- Ideal packed INT4 weights: ~31.66 MB (~30.20 MiB).
- Ideal INT8 weights: ~63.32 MB (~60.39 MiB), beyond the measured application-memory lower bound.
- Example Q4 format with a 2-byte scale per 32 weights: about 4.5 bits/weight before other overhead, ~33.97 MiB if every weight used that format. Real tensors, scales, alignment, normalization and higher-precision exceptions change the total.
- FP16 KV cache at context 256: 2.5 MiB; at 512: 5 MiB. FP32 doubles these values. FP16 is storage precision here; native PSP compute support must be verified and conversion costs measured.

Use the measured ≥50 MiB user allocation only as a starting reference. Aim to reserve approximately 10 MiB for runtime/cache/etc. and leave explicit unallocated safety headroom (initially 5 MiB as a planning target, adjustable after measurement). Do not count the same reservation twice; measure the real runtime's free memory after initialization and each allocation. This makes the base candidate tight once mixed precision and a longer context are included; use a smaller configuration or shorter context if needed. Do not promise 64M, 90M or 128M fit until the actual artifact and runtime have been measured.

Allocate scratch space once and reuse it. Validate total lengths and allocation overflow before loading. Use fixed-width integer types, explicit little-endian serialization and documented alignment. PSP hardware is 32-bit; use checked `size_t`/64-bit file offset calculations when validating file structures. Avoid unbounded stack buffers and fragmentation. Clean up partial initialization safely.

### 6.4 Quantization design

Start with an FP32 desktop reference. Implement simple symmetric weight-only INT8, then blockwise INT4 (e.g. 32 weights per block with explicit scale). Specify signed range, rounding, zero handling, nibble order, padding, scale representation, endian order and exact reconstruction formula. Do not assume that all formats named Q4 are compatible. Keep scale and block metadata accounted for. Store accumulators in a precision validated against the reference; INT4 storage does not imply INT4 arithmetic on VFPU.

Tests must cover zero weights, extrema, negative nibbles, odd lengths/padding, constant vectors, saturation, non-finite data, incorrect scale and truncated/corrupted blocks. Compare dequantized weights and kernel outputs against an independent Python implementation. Use per-layer sensitivity experiments before mixed precision, quantization-aware training or extreme 2/3-bit formats. No low-bit format is automatically faster or more intelligent.

### 6.5 Runtime components and API boundaries

Implement in small, testable modules:

- Model/config parser: validate magic, format version, architecture, tensor names/shapes, offsets, sizes, checksums if available, and supported dtypes before allocating. Never execute code embedded in an artifact. Reject unsupported formats and malformed input gracefully.
- Tensor and quantized matvec kernels: scalar reference first; VFPU implementation behind a platform/feature switch with same semantics. No PSP headers in portable code.
- Transformer forward pass: embedding, RMSNorm, Q/K/V, RoPE, causal GQA, softmax, attention output, residual, SwiGLU, final norm and tied LM head. Use numerically stable softmax and handle context limits explicitly.
- KV cache: incremental decoding, bounds checking, reset and deterministic comparison against full recomputation. Do not silently truncate the user's context; document policy.
- Tokenizer: export one versioned tokenizer from training, implement matching encoding/decoding, BOS/EOS and special tokens. Test whitespace, Unicode/UTF-8, empty input, unknown bytes and merges. Initially use a fixed token-ID prompt to isolate inference correctness before porting full tokenizer support.
- Sampler: greedy first, then seeded temperature, top-k and top-p. Handle invalid settings, EOS and maximum generation length. Temperature zero should follow an explicitly documented greedy path. Compare identical seed/settings within a backend; cross-platform floating-point differences may change sampled outputs.
- Platform: file I/O, monotonic time, logging and aligned allocation abstractions. PSP exit callback/controller input/UI live outside the model core.

Start with desktop command-line usage, e.g. `manti-run --model model.manti --prompt "Once upon a time" --max-new-tokens 32 --temperature 0`, then PSP text UI. The CLI is a proposed interface, not an existing executable.

### 6.6 Model format and interoperability

Keep the original research checkpoint in standard Hugging Face-compatible safetensors with configuration and tokenizer assets, where possible. A compact versioned PSP-native binary is a separate deployment artifact. Agents should write an ADR comparing a minimal custom format against supporting a well-documented GGUF subset before choosing. Do not promise GGUF compatibility if only a custom binary is supported.

One exporter should convert the trained reference checkpoint into the supported native format and create a manifest with source model ID/revision, architecture, parameter count, tensor precisions, byte count, tokenizer hash, license, format version and SHA-256. Include an inspection tool and reject incompatible artifacts in the runtime. Do not rely on native compiler struct layout for serialization. Keep format changes backward-compatible or bump the version with an explicit migration path.

## 7. Training and evaluation strategy

The PSP performs inference only. Training uses the Mac or approved cloud GPU. The first owned model can specialize in coherent short English text generation; conversational instruction following is a later training/evaluation goal. Turkish or multilingual support is optional and needs a separate data/tokenizer experiment; the Turkish name does not imply trained Turkish capability.

- Use licensed or otherwise appropriately usable datasets. Record source, exact revision, license, preprocessing, deduplication, split and token counts. Do not commit large corpora, redistribute restricted datasets or assume a public URL grants training/redistribution rights. Keep validation and evaluation examples out of training.
- Train a byte-capable BPE or another compact tokenizer using only training data. Compare 4K/8K vocabulary coverage, tokens per byte and generation quality; smaller embeddings can increase sequence length. Freeze and hash tokenizer assets before training each model version.
- Implement reproducible configs: seeds, architecture, sequence length, batch size, accumulation, optimizer, LR schedule, precision, token budget, eval interval, checkpoint interval and resume behavior. Use PyTorch reference code; support CPU smoke tests without optional GPU dependencies. Do not mandate Colab.
- Begin with tiny overfit tests and a small pilot corpus. Check loss, gradients, numerical stability, training throughput, GPU utilization and checkpoint reload before scaling. Approximate training tokens per parameter (e.g. 20–50) are a budgeting heuristic, not an optimal recipe or guarantee of capability. For ~16M and ~64M models, 20 tokens/parameter is ~320M and ~1.28B tokens respectively; use pilot results before choosing a full run.
- Distillation and instruction fine-tuning are separate experiments. Record teacher model/license, synthetic data provenance, filtering, leakage checks and any teacher API costs. No paid teacher API without approval. Prefer open local teachers if practical. Do not require online services during inference.
- Compare baseline and Mantı models on held-out cross-entropy/perplexity (same tokenizer and split for direct perplexity comparisons; use normalized bits/byte for cross-tokenizer comparison where appropriate), deterministic text prompts, instruction-task accuracy when applicable and human review. Report failure examples and limitations. A small model is not a reliable factual assistant by default.

**2026-12-30 desktop Step 44 language baseline.** The Step 35 INT8 export
matched 0/8 factual answers, 0/4 reading answers and 0/4 instructions.
Agent review found 0/4 satisfactory explanations and 0/4 coherent continuations.
See the [method and review](docs/step44.md) and [transcript](benchmarks/results/2026-12-30_step44_language.json).
The physical verification requirements remain open.

**2026-12-30 desktop Step 45 data review (standard mix selected).** Twelve pinned sources
were measured with the frozen tokenizer. Encyclopedia text costs 0.466
tokens per byte against 0.239 for stories. Only 11.05M tokens of
question-answer and instruction pairs fit 256 positions. Three documents
copy Step 44 prompts. The owner chose the standard mix in
[ADR 0011](docs/decisions/0011-general-training-data.md). See [Step 45](docs/step45.md) and
the [record](benchmarks/results/2026-12-30_step45_sources.json).
The [2027-01-01 overlap audit](benchmarks/results/2027-01-01_step45_overlap.json)
leaves 11,054,303 framed pair tokens before the Dolly holdout. Recalculate
the allocation before training. No training is authorized.

**2027-01-01 desktop Step 46 tokenizer comparison.** After excluding six
overlapping rows, all three tokenizers matched the Python reference on
4,552 checked texts each. Plan-weighted tokens per byte fell from 0.373 (v0.1) to 0.306 at
4,096 pieces and 0.272 at 8,192. Both need native table changes before
deployment. [ADR 0012](docs/decisions/0012-mix-tokenizer.md) proposes 8,192
and awaits the owner. See [Step 46](docs/step46.md) and the
[record](benchmarks/results/2027-01-01_step46_tokenizers.json).

**2027-01-02 desktop Step 47 training pilot.** The owner approved six
disposable M1 CPU trials. On the same 24,200 bytes, Mix 8,192 had 10.2%
higher median source bytes/s, 2.6% lower median targets/s and 53.25 MiB
higher median peak RSS than Mix 4,096. Pooled bytes/s favored Mix 4,096.
See the [method](docs/step47.md) and [record](benchmarks/results/2027-01-02_step47_pilot.json).
The tokenizer choice remains open. No further training is authorized.

**2027-01-02 desktop Step 48 tokenizer decision.** The owner selected
Mix 8,192 as `manti-v0.2` for the next checkpoint in [ADR 0012](docs/decisions/0012-mix-tokenizer.md).
All 35 UTF-8 cases matched Hugging Face and four binary cases round-tripped
in Python. See [Step 48](docs/step48.md) and the [record](benchmarks/results/2027-01-02_step48_tokenizer.json).
Keep v0.1 with the existing checkpoint and PSP app. Native v0.2 support,
physical checks and model training remain pending.

**2027-01-02 desktop Step 49 mix recount.** Pairs use BOS, prompt, a
newline, answer and EOS, kept whole within 256 positions. After held-out
protection, 179,504 pairs fit with 16,618,864 all-position targets, but
only 2,317,418 answer targets. Three passes leave the unchanged 330,432,000
plan short by 2,226,258 targets (NQ-Open and ARC). See [Step 49](docs/step49.md)
and the [record](benchmarks/results/2027-01-02_step49_mix.json).
The budget adjustment and pair loss policy await the owner. No training is authorized.

### Cost control

Planning estimates from prior discussion: initial small custom model $5–15, text model experiments around $25–100, broader multimodal experiments $50–230 or more. These are unverified estimates, not budget authorization or provider quotes. Oracle Free Tier may support CPU preprocessing/builds, but free GPU access/trial credit eligibility must be verified before use; Kaggle or other free resources may be quota-limited. Prefer local/free infrastructure until a measured pilot demonstrates the need for paid GPU time.

```
GPU_hours = planned_training_tokens / measured_training_tokens_per_second / 3600
estimated_compute_cost = GPU_hours * verified_hourly_rate * planned_runs
```

Include storage, idle time, checkpointing, data transfer, taxes and teacher cost if applicable. Present a spending estimate and stop condition to owner before starting any paid job.

## 8. Benchmarking and release gates for v0

Functional correctness is more important than early performance. Every implementation milestone must have tests and a reproducible command. Use host sanitizers where available (ASan/UBSan) for model parser and kernels, compiler warnings, deterministic fixtures, and host CI. Cross-compile in CI when practical. PSP hardware tests require the owner; agents without access must report them as pending, not passed.

| Gate | Required evidence |
|---|---|
| G0 | Phase 0 hardware/source evidence and working deployment |
| G1 | Desktop tiny model forward pass matches Python reference logits within documented tolerances; greedy token IDs match for fixed prompts |
| G2 | The same reference-compatible tiny model actually generates text offline on physical PSP; model/hash/prompt/clock recorded |
| G3 | Quantized kernels validated independently; FP32 vs quantized quality results; malformed artifact handling |
| G4 | Own small Mantı checkpoint exported and loaded; tokenizer parity; evaluation and training recipe documented |
| G5 | Larger candidate measured with free/peak RAM, context lengths, TTFT, prefill speed and generation speed; failure cases documented |
| G6 | Release artifacts, model card, build/deploy instructions, checksums, tests and reproducible benchmark logs |

For performance, record prompt length, generated token count, context, precision, model hash, device, firmware, CPU/bus clock, runtime commit, compiler/flags and platform. Separate model loading time, prefill throughput, TTFT and decode throughput. Specify whether TTFT includes loading. Report median and spread across repeated runs. Test multiple prompts and context lengths (e.g. 32, 128, 256 tokens; 512 only if feasible). Measure peak allocation and remaining headroom; characterize long-generation stability. Future battery/energy tests need instrumentation or clearly labeled proxies. No invented wattage or battery lifetime.

Initial research goal: achieve at least one generated token per second at a documented configuration while retaining useful language quality. This is an ambition, not a gate that blocks publishing a slower honest proof of concept. Current dot benchmarks do not establish that goal is achievable. Publish a quality–memory–latency Pareto comparison, not just the largest parameter count.

## 9. Later research, explicitly deferred

### Weight streaming

Memory Stick capacity does not expand physical RAM. If all weights fit in RAM, load once. If they do not fit, keep a fixed cache and read remaining blocks/layers from storage. Dense decoding generally revisits most layer weights per token. A simplified storage-only lower bound on per-token time is `uncached_weight_bytes / measured_read_bytes_per_second`, assuming those bytes must be read each token; real I/O seeks, caching and compute alter latency. Measure before claiming feasibility. Do not start by targeting a billion-parameter model.

Consider prefetch/double buffering only after measuring read throughput and accounting for extra buffers. A larger card helps capacity only; faster reads may help streaming subject to the PSP interface. Store multiple separately loadable models on the existing card for future multimodal features. A MoE experiment may reduce active compute relative to total parameters, but routing and expert-cache misses can increase I/O. Treat sparse models as research, not a guaranteed solution.

### Audio and image modalities

A modular architecture allows sequential loading/unloading of independent models. Persist only necessary small intermediate outputs; release model buffers before loading the next model. This is distinct from end-to-end joint multimodal training. Do not market a modular pipeline as a single multimodal foundation model.

- STT: investigate compact CNN/CTC or similar small speech architectures. Start with microphone capture and keyword/short phrase recognition; measure word error rate and real-time factor for transcription. Full open-vocabulary speech recognition on PSP remains unproven.
- TTS: start with lightweight conventional synthesis if acceptable, then investigate neural TTS. Measure intelligibility and latency; do not claim natural speech without evidence.
- Pixel: investigate conditional GAN or compact diffusion for limited 32×32/64×64 sprites and game assets. Class-conditioned generation is not unrestricted text-to-image; if free-form prompt conditioning is added, evaluate it separately. Measure actual image generation time, memory and quality. Do not promise photorealism.

All future inference remains offline. Each component gets its own model card, license and reproducible evaluation if released.

## 10. Open-source deliverables and public positioning

The owner intends to create the GitHub repository. Proposed slug `gokmeroz/manti`; proposed Hugging Face IDs such as `gokmeroz/Manti-16M` and `gokmeroz/Manti-64M`. These names are not verified as available or created. Do not create or publish repositories, upload checkpoints, make public claims, or choose a license on the owner's behalf without approval. Code and weight licenses may differ; review compatibility with all third-party code, data, checkpoints and teacher models before choosing.

Deliverables:

1. GitHub source: portable runtime, PSP application, diagnostics, training configs, exporter, tests and benchmark methodology.
2. Hugging Face: standard checkpoint where compatible, tokenizer, model card, native deployment artifact(s), checksums, license, exact parameter count, training details, supported devices, evaluation and limitations. Provide standard `AutoTokenizer` / `AutoModelForCausalLM` examples only after testing them; avoid requiring `trust_remote_code=True` if a standard architecture suffices.
3. PSP release: `EBOOT.PBP`, compatible model files, manifest/checksums and minimal installation instructions. Do not distribute Sony firmware, games or unrelated proprietary files.
4. Research report: hardware-aware small-model design, quantization, native runtime correctness, reproducible quality–memory–latency trade-offs, limitations and comparisons against relevant published baselines. The PSP novelty is not running the first LLM ever; prior PSP inference projects exist. Verify novelty before using words like first, fastest or state-of-the-art.
5. Physical demo: disconnected/offline PSP generating text, with actual measured metrics. No simulated responses presented as real inference.

Potential hackathon/research submissions are optional; verify event rules, eligibility and deadlines independently before shaping a release around them. Do not introduce a cloud dependency solely to satisfy a competition unless the owner explicitly revises the offline requirement.

## 11. Agent working agreement

- Read this file and inspect existing code before edits. Preserve the user's changes. Work on one milestone at a time with focused, reviewable diffs. Do not scaffold the entire future project in the first commit.
- Keep `README.md` user-facing and `AGENTS.md` agent-facing. Record significant architecture/format changes in ADRs (context, decision, alternatives, consequences). Keep evidence in `benchmarks/results/`, not solely in prose.
- Never commit `.env`, API keys, SSH keys, private data, training caches, device dumps, random benchmark files or large generated weights to Git. Use `.gitignore`, secret scanning and a safe sample config without credentials. **The owner has previously exposed API keys in a terminal transcript; treat them as compromised and have the owner rotate them. Do not copy those values into code, logs or documentation.**
- Ask before destructive operations, firmware changes, paid resources, uploads/publication, major scope or license changes. Local code implementation and non-destructive tests are the default authorized work. Do not touch unrelated files or global Mac configuration.
- Never assume an agent can access the owner's physical PSP, desktop path or cloud account. Provide exact commands for owner-side execution and record returned output. Do not say a physical test ran if it did not.
- For every task report: changes made, tests actually executed and outcomes, unresolved blockers, relevant measured results, exact reproduction commands and the next smallest step. Clearly label proposed results and estimates.

### Pull requests and CI (since 2026-12-22)

- `main` accepts changes only through a pull request. Direct pushes are rejected for everyone, including the owner. Start each task on a new branch from the latest `origin/main`, and do not reuse a merged branch for unrelated work.
- Three checks must pass before merging: `Host suite`, `Sanitized runners` and `MantiBench helpers`. They are defined in `.github/workflows/host-tests.yml`. Run the same commands locally before pushing:

```sh
python3 -B -m unittest discover -s tests
MANTI_SANITIZE=1 python3 -B -m unittest discover -s tests
make -C apps/mantibench/tests check
```

- If a check fails, fix the cause. Do not skip or weaken tests, or change the workflow or ruleset, to get a pull request merged without the owner's approval.
- Renaming a check in the workflow also requires updating the "Protect main" ruleset. Otherwise pull requests wait for a check that never reports. Ask the owner first.
- CI skips tests that need the stories260K files or a built `EBOOT.PBP`, and it does not cross-build the PSP app. Run those locally when your change affects them, and report skipped tests. A green check is not a hardware pass.

### Helping the owner write pull request descriptions

- The owner writes PR descriptions. Provide brief factual notes at handoff. Only draft or edit a description, open a PR, or merge one when the owner explicitly requests that action.
- Summarize the problem, what changed, why it matters, and any limitations or follow-up work. Link the relevant issue and evidence files.
- List the exact verification commands and outcomes, including failures and skips. Separate local results, GitHub CI and physical PSP measurements. Mark pending checks clearly.
- When the PR completes a dedicated issue, suggest including its number in the title and `Closes #N` in the description. For partial work, suggest `Refs #N` and explain what remains. Use the actual issue number.
- When asked to review a draft, flag factual errors, missing evidence and unintended issue closures. Preserve the owner's wording unless asked to rewrite it.

### PSP interface (since 2026-12-23)

The PSP application is a story app for ordinary users. Development output belongs in the hardware check, not on the main screens. See [apps/manti-psp/README.md](apps/manti-psp/README.md) for its controls, limits and source layout. Follow these rules when you change it:

**What the user sees**

- Write short, plain sentences. Keep token IDs, logits, byte counts and step numbers out of the home and story screens.
- Every screen lists its available buttons in the footer. X confirms or continues. O stops or goes back. Triangle opens the hardware check from the home screen and Story stats from a paused or finished story. HOME always quits, even during generation.
- Show progress for anything slow. Display text as it is generated, and let the user stop it.
- An error names the problem, the file involved and what to do next. Keep the raw code in small text for bug reports.
- Never show simulated output. Name the external test model on screen until Mantı's own checkpoint replaces it.
- Keep the palette, the Nunito font and the 28-pixel side margins. Text must stay readable at 480 × 272.

**How the code is divided**

- `app.c` holds screens and button behavior, `story.c` holds pacing and stopping, `canvas.c` draws into memory. These three stay free of PSP headers so the host can render the real screens. PSP display, controller and HOME calls stay in `main.c`.
- Generation uses the portable runtime. Do not put model logic in the interface.
- `bench.c` runs the Step 28 comparison of FP32, INT8 and INT4. Keep its measurements comparable with earlier records. Release the story model before it runs.
- The debug text screen owns video page 0. The interface uses pages 1 and 2.
- `font.inc` and `starters.inc` are generated by `tools/psp_font.py` and `tools/psp_starters.py`. Do not edit them by hand. Distribute `FONT-LICENSE.txt` with the app.
- Adding a story opening means checking its full greedy output first. Many openings make the test model repeat itself.

**How to check a change**

- Add button and state cases to `tests/test_psp_ui.py`. Then render every affected screen and look at it before handoff. This example saves the home, paused story and missing file screens. The script letters are listed in `tests/psp_ui_runner.c`.

```sh
OUT=$(mktemp -d)
cc -std=c99 -O2 -Iruntime/include -Iapps/manti-psp tests/psp_ui_runner.c \
  apps/manti-psp/{app,canvas,story}.c runtime/src/*.c runtime/kernels/scalar/*.c -lm -o "$OUT/ui"
"$OUT/ui" models/manti-v0.1/manti-int8.manti models/manti-v0.1/manti.pieces sxws1s "$OUT"
for f in "$OUT"/*.ppm; do sips -s format png "$f" --out "${f%.ppm}.png"; done
```

- Host images do not show device colors, speed or button response. Ask the owner to try the build on the PSP before committing an interface change.
- Copy a trial build only when the owner asks. Put it in its own folder under `ms0:/PSP/GAME/`, currently `MantiTestUI`, so the last verified app stays installed. The Step 42 trial reads Mantı INT8, MP01 and MB01 (manti.merges) from `MantiTestUI`. Keep the original `ms0:/PSP/GAME/Manti/` assets for the separate hardware check. Compare SHA-256 hashes after copying and eject the card.
- The menu title is set in `apps/manti-psp/Makefile` and also appears in `bench.c`, the application README and `tests/test_psp_package.py`. Change all four together.

### Required code comments

Apply these rules to every hand-written script and source file you add or modify, including shell scripts, Python tools, tests, C sources and headers, and build scripts. Follow the file's existing comment syntax and placement conventions.

- Start each file with a short comment describing its purpose and role in the project. For executable scripts, summarize the expected inputs, outputs, and side effects where applicable. Keep any shebang or required file directive in its required position.
- Add a comment above each major stage and document each nontrivial function. Explain its contract, important assumptions, and relevant failure behavior so a reader can understand how to use or change it safely.
- Add comments near non-obvious logic, especially validation, error recovery, cleanup, platform workarounds, and numerical operations. Explain why the code takes that approach and what must remain true. Include units, limits, file-format details, or hardware constraints where they affect correctness.
- Keep comments specific to the code they describe. Update them in the same change as the behavior, and review every touched script or source file for coverage and accuracy before handing off.

### First assignment to execute now

**Do not start training, build the full language model, or implement multimodal features yet.** Inspect/import the actual MantiBench source, reproduce its known-working build, diagnose and fix the storage file-open failure, and prepare the minimal physical-device retest. Preserve the existing 222 MHz results. Request final microphone results from the owner if unavailable. Commit the diagnostic changes and documentation only after host/cross-build tests pass; leave hardware verification explicitly pending until the owner runs the binary. Once Phase 0 is satisfied, begin the portable reference runtime with a tiny deterministic model and host-side parity tests.

### Reference entry points (verify current versions before use)

- PSPSDK: https://github.com/pspdev/pspsdk
- PSP toolchain: https://github.com/pspdev/pspdev
- PPSSPP: https://github.com/hrydgard/ppsspp
- Minimal Transformer reference: https://github.com/karpathy/llama2.c
- Prior PSP inference implementation: https://github.com/thatblend/LLMPSP
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- PyTorch: https://pytorch.org/docs/stable/index.html

These are starting points, not a verified dependency list or permission to reuse code without complying with licenses.
