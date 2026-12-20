# Mantı

> Small in size. Rich in capability.

Mantı is an open-weight generative AI project that runs **fully offline** on severely resource-constrained hardware.
Like Turkish mantı, it aims to pack a lot into a very small parcel.

The first deployment target is deliberately hard: a **Sony PSP-3006** (333 MHz MIPS, 64 MiB RAM).
Models are trained on a desktop or GPU. The trained file is then copied to the device and runs there with no network at all.

## Status

**Hardware diagnostics (G0), desktop decoder checks (G1) and offline PSP generation (G2) have passed.**
The portable C runtime loads an external FP32 TinyStories checkpoint and
matches Python on fixed prompts. [Reproduce the desktop checks](docs/desktop-model.md).
The [physical PSP generated text offline](docs/hardware.md) with the
external model. All [2,048 prompt scores](benchmarks/results/2026-12-20_psp3006_step22.json)
were within tolerance. Greedy token IDs matched the desktop in all three
trials. Mantı has no independently trained checkpoint yet.

### Measured on a physical PSP-3006

These were measured with MantiBench v0.2 on 2026-12-11 at the stock 222 MHz CPU / 111 MHz bus clock.

| Measurement | Result |
|---|---|
| Free user RAM / largest free block | 50.06 MiB / 49.81 MiB |
| RAM touch test (49.75 MiB) | Pass: 12,736 pages, 0 errors |
| Memory Stick sequential read (64 MiB, 256 KiB buffer) | 15.74 MiB/s median of 3 |
| FP32 dot product, scalar / VFPU | 50.13 / 70.11 nominal MFLOP/s (1.40×) |
| Microphone, quiet / speech RMS | 286.2 / 898.0, no clipping |

The dot-product figures come from a hot-cache microbenchmark. They are **not** a prediction of language-model speed.
Full records with provenance are in [`benchmarks/results/`](benchmarks/results/) and [`docs/hardware.md`](docs/hardware.md).

## Principles

- **Offline inference, always.** The deployed runtime makes no API calls, has no telemetry and has no cloud fallback.
- **Real hardware decides.** Emulators are used for functional tests only. Performance claims come from the physical device.
- **Measured, not projected.** Every published number has a source, a date and the build it came from.
- **A real model.** The Mantı release will be an independently trained checkpoint with a reproducible recipe, not a wrapper around someone else's model.
- **Portable core.** The model format and the scalar runtime do not depend on the PSP. Platform code is kept separate.

## Roadmap

| Stage | Goal |
|---|---|
| Phase 0 ✅ | Hardware diagnostics and a reproducible build |
| v0.0 | Portable C runtime that matches a Python reference, running a known tiny model on the PSP |
| v0.1 | First Mantı model (~16M parameters), trained from scratch |
| v0.2 | INT8/INT4 quantization, KV cache, tokenizer, interactive input |
| Text release | Scale toward ~64M parameters; publish open weights and the runtime |
| Later candidates | Offline speech-to-text, text-to-speech, small pixel-art generation |

Later stages are candidates, not commitments. A stage starts only after the one before it passes its gate with evidence.

## Repository layout

```text
apps/mantibench/      PSP hardware diagnostics (C, PSPSDK) with host unit tests
benchmarks/results/   Machine-readable hardware results
docs/                 Hardware evidence log and deployment guide
AGENTS.md             Full technical specification
```

## Build MantiBench

You need Docker. Apple Silicon works through amd64 emulation.

```bash
cd apps/mantibench
IMG=pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945
docker run --rm --platform linux/amd64 -v "$PWD:/source" -w /source "$IMG" sh -c 'make clean && make'
```

To run the host unit tests (with ASan and UBSan):

```bash
make -C apps/mantibench/tests check
```

To install it on a PSP, follow [`docs/deployment-psp.md`](docs/deployment-psp.md).
Running homebrew requires custom firmware. MantiBench only reads from the Memory Stick. It never changes clocks or firmware.

## License

Not chosen yet. Until a license is added, no rights are granted to reuse the code.

## Acknowledgements

- [PSPSDK / pspdev](https://github.com/pspdev) toolchain
- [llama2.c](https://github.com/karpathy/llama2.c) as a reference for minimal Transformer inference
- [LLMPSP](https://github.com/thatblend/LLMPSP), an earlier LLM inference project on the PSP
