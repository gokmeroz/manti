# Hardware evidence log: PSP-3006

Each entry is labelled as **measured** (from hardware output), **verified** (checked by the agent on the host)
or **hypothesis**. Machine-readable results are in `benchmarks/results/`.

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

## v0.2 diagnostics added (cross-built, NOT run on hardware)

| Area | Change |
|---|---|
| Storage | Path probe described above; size check by lseek; distinct errors for open, seek, size mismatch, short read, I/O error and timer failure; 3 trials, 256 KiB buffer; MiB/s with binary units; median |
| RAM | `sceKernelTotalFreeMemSize`/`MaxFreeMemSize` printed separately from the unchanged v0.1 partition probe; the largest block is touched (one pattern word per 4 KiB page), verified, then freed; the C heap is stated as a fixed 256 KiB |
| Compute | Unchanged v0.1 workload, now run as 3 trials with median; an independent LCG input set is checked against a double-precision reference (host value −6.278004); tolerance abs 1e-5 + rel 1e-5; checksum printed. Disassembly verified: scalar loop keeps 4×`mul.s` + 4×`add.s` (no fused MAC) and the VFPU path keeps `lv.q`/`vdot.q` |
| Mic | Same 3 s captures (64 × 1024 samples at 22,050 Hz). The init code is printed and the requested format (mono s16) is labelled "requested", because the actual rate is not verified |
| UX | Output split into 4 pages (the debug screen holds 34 rows); a HOME exit callback was added; CPU/bus clock is printed at the start and the end |

## Open items

- Run v0.2 on hardware: storage MiB/s, touch test, LCG check and microphone (owner).
- The exact PRO-B revision is unverified.
- Battery health is unmeasured.
- 333 MHz runs require owner approval and are not planned yet.
- An FP32 matrix-vector workload larger than the cache is deferred to the runtime work (AGENTS.md Task D, "future workload").
- The fixture's integrity on the card is not checked by the PSP (no on-device hash). Compare SHA-256 on the host instead.
