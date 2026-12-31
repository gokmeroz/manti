# Mantı

> Small in size. Rich in capability.

Mantı is an open-weight generative AI project that runs **fully offline** on severely resource-constrained hardware.
Like Turkish mantı, it aims to pack a lot into a very small parcel.

The first deployment target is deliberately hard: a **Sony PSP-3006** (333 MHz MIPS, 64 MiB RAM).
Models are trained on a desktop or GPU. The trained file is then copied to the device and runs there with no network at all.

[![Mantı home screen with five story openings](brag-output-2026-12-24-043501/brag.jpg)](brag-output-2026-12-24-043501/brag.mp4)

[Watch the earlier 25-second stories260K demo](brag-output-2026-12-24-043501/brag.mp4). The screens and story text come from the app code running on a Mac.
The writing is sped up and the handheld is a drawing, not footage of a real PSP.

## Status

**Mantı’s own 16.52M model generated text offline on a physical PSP-3006.**
In the [KV cache diagnostic](docs/step39.md), INT8 and INT4 matched desktop
results on three fixed prompts. The first token took 10–23 seconds after loading.
The next three tokens averaged about 2.06 seconds each with INT8 and 2.93
seconds each with INT4. Both formats reached the 256-position context limit.
The [V0.4 story app](apps/manti-psp/README.md) now runs the Mantı INT8
checkpoint with the same cache. In its [first PSP run](docs/step40.md) the
first word took 23 seconds, then writing ran at 0.474 tokens per second.
The text matched the desktop. The separate hardware check still uses Andrej
Karpathy’s [stories260K](https://huggingface.co/karpathy/tinyllamas).

The current checkpoint still answers questions with story fragments. In the
[desktop language evaluation](docs/step44.md) it missed all eight factual
questions and all four reading comprehension questions.

| Part | State |
| --- | --- |
| Hardware diagnostics (G0) | Passed on the PSP |
| Desktop runtime matches Python (G1) | Passed. [Reproduce the checks](docs/desktop-model.md) |
| Offline text generation (G2) | [Passed on the PSP](benchmarks/results/2026-12-20_psp3006_step22.json) |
| Quantization (G3) | [Passed on the PSP](benchmarks/results/2026-12-25_psp3006_step28.json) for FP32, INT8 and INT4 |
| [Story app](apps/manti-psp/README.md) | V0.4 [ran on the PSP](docs/step40.md) with Mantı INT8 for one opening. All five ran on the host |
| First Mantı model (G4) | Passed. [Training and evaluation](docs/step34.md), [desktop exports](docs/step35.md) and [physical results](docs/step36.md) |

Choose one of five openings or press SELECT to type your own in the
[Step 42 trial build](docs/step42.md). The [Step 43 trial](docs/step43.md) generated a story
from a typed opening on the PSP. [Seeded sampling](docs/step41.md) can vary the
continuation. This early checkpoint often repeats phrases and changes characters.
Press Triangle during a pause to see how long the first word took and how fast the PSP is writing.

### stories260K on a physical PSP-3006

Measured with stories260K on 2026-12-25 at the stock 222 MHz CPU / 111 MHz bus clock. Values are medians of three trials.

| Measurement | FP32 | INT8 | INT4 |
| --- | ---: | ---: | ---: |
| Model file | 1,040,192 bytes | 276,256 bytes | 168,960 bytes |
| Peak heap use (sampled) | 1,067,368 bytes | 303,640 bytes | 196,344 bytes |
| Model and vocabulary load | 810 ms | 243 ms | 175 ms |
| First token, 1-token prompt | 22.1 ms | 34.7 ms | 48.0 ms |
| Generation, 1-token prompt | 15.0 tokens/s | 9.6 tokens/s | 6.9 tokens/s |
| Generation, 3-token prompt | 8.9 tokens/s | 5.7 tokens/s | 4.1 tokens/s |
| Perplexity on 12 held-out stories (desktop) | 10.09 | 10.10 | 12.16 |

Smaller formats need less memory and load faster, but generate more slowly. INT4 also loses some quality.
In every format all 2,048 prompt scores were within tolerance of the desktop reference, and the generated tokens and text matched it.
Each trial generated four tokens per prompt, so these speeds do not describe a full story.
See the [PSP record](benchmarks/results/2026-12-25_psp3006_step28.json) and the [quality method](docs/step28.md).

### Hardware diagnostics on a physical PSP-3006

These were measured with MantiBench v0.2 on 2026-12-11 at the same clocks.

| Measurement | Result |
| --- | --- |
| Free user RAM / largest free block | 50.06 MiB / 49.81 MiB |
| RAM touch test (49.75 MiB) | Pass: 12,736 pages, 0 errors |
| Memory Stick sequential read (64 MiB, 256 KiB buffer) | 15.74 MiB/s median of 3 |
| FP32 dot product, scalar / VFPU | 50.13 / 70.11 nominal MFLOP/s (1.40×) |
| Microphone, quiet / speech RMS | 286.2 / 898.0, no clipping |

The dot-product figures come from a hot-cache microbenchmark. They are **not** a prediction of language-model speed.
Full records with provenance are in [`benchmarks/results/`](benchmarks/results/) and [`docs/hardware.md`](docs/hardware.md).

### Mantı's first checkpoint

| Piece | State |
| --- | --- |
| Training data | [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories), MIT. 2,094,387 training, 21,281 validation and 21,371 evaluation stories after removing duplicates. See [ADR 0004](docs/decisions/0004-training-data.md) |
| Tokenizer | Byte-level BPE with 4,096 pieces, trained on the training split only. 617,734,116 training tokens. See [ADR 0005](docs/decisions/0005-tokenizer.md) |
| Model | [16,521,600 parameters](docs/step31.md), [trained from scratch](docs/step34.md) on 1,048,576 targets. Perplexity 50.386 on 256 reserved stories. Repetition and inconsistent characters remain common |

## Principles

- **Offline inference, always.** The deployed runtime makes no API calls, has no telemetry and has no cloud fallback.
- **Real hardware decides.** Emulators are used for functional tests only. Performance claims come from the physical device.
- **Measured, not projected.** Every published number has a source, a date and the build it came from.
- **A real model.** The Mantı release will be an independently trained checkpoint with a reproducible recipe, not a wrapper around someone else's model.
- **Portable core.** The model format and the scalar runtime do not depend on the PSP. Platform code is kept separate.

## Roadmap

| Stage | Goal |
| --- | --- |
| Phase 0 ✅ | Hardware diagnostics and a reproducible build |
| v0.0 ✅ | Portable C runtime that matches a Python reference, running a known tiny model on the PSP |
| v0.1 ✅ | First Mantı model trained from scratch and verified on desktop and PSP with fixed prompts |
| v0.2 | INT8/INT4 quantization (passed with the test model), KV cache, tokenizer on the PSP, interactive input |
| Text release | Scale toward ~64M parameters; publish open weights and the runtime |
| Later candidates | Offline speech-to-text, text-to-speech, small pixel-art generation |

Later stages are candidates, not commitments. Quantization was moved ahead of v0.1 and tested with the external model.
Each stage counts as done only when its gate passes with evidence.

## Repository layout

```text
apps/manti-psp/       Story app and hardware check for the PSP
apps/manti-desktop/   Command-line runner for fixed prompts
apps/mantibench/      PSP hardware diagnostics (C, PSPSDK) with host unit tests
runtime/              Portable C runtime: model loading, decoder, scalar kernels
training/             Data preparation, tokenizer, PyTorch decoder and training
tools/                Model export, quantization and generated PSP assets (Python)
tests/                Host tests that compare the C runtime with Python
benchmarks/results/   Machine-readable desktop and PSP results
docs/                 Hardware evidence log, design decisions and guides
AGENTS.md             Full technical specification
```

## Run it on a desktop

The [Mantı desktop checks](docs/step35.md) use local FP32, INT8 and
INT4 exports of the first checkpoint. Those weights have not been
published. The quickstart below uses the external stories260K model.

You need Python 3, Make and a C compiler. First download the test model and export it by following
[`docs/desktop-model.md`](docs/desktop-model.md). Then run from the repository root:

```bash
make -C apps/manti-desktop
apps/manti-desktop/manti-run models/stories260K/stories260K.manti models/stories260K/tok512.bin
```

Run the host tests. The [decoder](docs/step31.md), [training](docs/step32.md) and [pilot](docs/step33.md) suites skip PyTorch checks when PyTorch is absent. Tests that need the model or a built PSP package skip when those files are missing.

```bash
python3 -B -m unittest discover -s tests
```

## Build the PSP story app

You need Docker. Running the app also requires the unpublished [INT8 export and MP01 pieces](docs/step35.md). Apple Silicon works through amd64 emulation. Run from the repository root:

```bash
IMG=pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945
docker run --rm --platform linux/amd64 -v "$PWD:/source" -w /source/apps/manti-psp "$IMG" make -B
```

This creates `apps/manti-psp/EBOOT.PBP`. The [application README](apps/manti-psp/README.md) covers the model files, installation and controls.
Running homebrew requires custom firmware. The app never changes clocks or firmware.

## Build MantiBench

MantiBench uses the same Docker image.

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
- [stories260K](https://huggingface.co/karpathy/tinyllamas) by Andrej Karpathy, the external test model (labelled MIT)
- [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories), the training data for Mantı's first model (MIT). Its stories were written by `gpt-4o-mini`
- [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers), used to train the tokenizer
- [Nunito](https://github.com/googlefonts/nunito), the font in the PSP app, under the [SIL Open Font License](apps/manti-psp/FONT-LICENSE.txt)
- [LLMPSP](https://github.com/thatblend/LLMPSP), an earlier LLM inference project on the PSP
