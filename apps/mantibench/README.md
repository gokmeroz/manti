# MantiBench

Phase 0 hardware diagnostics for Mantı on a physical PSP. It probes user RAM, sequential
Memory Stick read throughput, a scalar vs VFPU FP32 dot product and the microphone.

MantiBench is **read-only** towards the Memory Stick (it never writes files). It never changes
CPU/bus clocks, and it never touches `flash0:` or `flash1:`. Microphone audio is analysed in memory and never saved.

## Versions

| Version | Source | EBOOT.PBP SHA-256 | Status |
|---|---|---|---|
| v0.1 | git commit `e2752a2` (`main.c` `704202bc…`, `Makefile` `316e3a38…`) | `5fa07384818f5155b9ec5ca395371f6e871ee1304838b84664f6c9a12a513b33` | Ran on PSP-3006; storage failed `0x80010002` |
| v0.2 | this directory | `b3f9f61136f0ae138d5b153e22e99b279abb215dff5a89b635e7b3b87d770c96` | Cross-built; **hardware run pending** |

The v0.1 hash reproduces exactly from the committed source with the pinned image below.

## Build (Apple Silicon or x86 host, Docker)

```bash
cd apps/mantibench
IMG=pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945
docker run --rm --platform linux/amd64 -v "$PWD:/source" -w /source "$IMG" sh -c 'make clean && make'
shasum -a 256 EBOOT.PBP
xxd -l 16 EBOOT.PBP   # must start 00 50 42 50
```

The image contains `psp-gcc (GCC) 15.2.0`. The flags are `-O2 -G0 -Wall -Wextra -fno-fast-math -ffp-contract=off` and `PSP_FW_VERSION=660`.
`PSP_LARGE_MEMORY=1` makes the build write `MEMSIZE=1` into PARAM.SFO (verified in the v0.1 binary), and `build.mak` then warns
that the flag is unnecessary above FW 3.90. The flag is kept so v0.2 matches the configuration that is known to work.

Host unit tests for the portable helpers (ASan + UBSan):

```bash
make -C apps/mantibench/tests check
```

## Layout

- `src/main.c`: PSP program (PSPSDK)
- `src/benchcore.[ch]`: portable helpers (path candidates, unit maths, median, references). They use no PSP headers.
- `tests/`: host tests for `benchcore`

## Storage fixture

The storage test requires `readtest.bin`, exactly 67,108,864 bytes (64 MiB), in the app directory.
It tries these paths in order and prints the return code for each one:

1. `<directory of argv[0]>/readtest.bin`, only for an `EBOOT.PBP` launch under `ms0:/PSP/GAME/MantiBench/` or its uppercase spelling
2. `ms0:/PSP/GAME/MantiBench/readtest.bin`
3. `ms0:/PSP/GAME/MantiBench/read-test.bin`: the name v0.1 opened. It is diagnostic only and must also be exactly 64 MiB.

It then runs three sequential read trials with a 256 KiB aligned buffer and reports MiB/s = bytes / (2^20 × s)
for each trial, plus the median. Trial 1 is labelled "first read this boot; cache unverified". It is not claimed to be a cold read.

See `docs/deployment-psp.md` for deployment.
