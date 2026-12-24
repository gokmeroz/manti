# Verify the v0.0 desktop model

Use [Karpathy's MIT-labelled TinyLlamas baseline](https://huggingface.co/karpathy/tinyllamas)
for runtime verification. Mantı has no independently trained weights yet.
See [ADR 0001](decisions/0001-model-format.md) for the layout and alternatives.

## Prepare local inputs once

Run from the repository root. Skip the download if the two files already exist.
The exporter needs only Python's standard library. Keep the assets in the
ignored models directory.

```sh
mkdir -p models/stories260K
base=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K
curl -fL "$base/stories260K.bin" -o models/stories260K/stories260K.bin
curl -fL "$base/tok512.bin" -o models/stories260K/tok512.bin
```

## Reproduce the checks offline

```sh
python3 -B -m unittest discover -s tests
MANTI_SANITIZE=1 python3 -B tests/test_model.py -v
python3 -B tools/stories260k.py --export models/stories260K
python3 -B tools/stories260k.py models/stories260K
MANTI_SANITIZE=1 python3 -B tests/check_stories.py models/stories260K
```

The first command runs the host suite. The second builds a separate C process
with AddressSanitizer and UndefinedBehaviorSanitizer for the loader, decoder,
greedy generation and kernels. It checks one and two layers, four prompts,
malformed input and a short read after allocation. The 2026-12-19 run passed
61 host tests and all four sanitizer test methods.

Export verifies both SHA-256 values and writes stories260K.manti and
stories260K.json. Inspection compares the artifact and manifest with a fresh
conversion. The final check reads the original binary in Python and the
deployment file in C. Both use the same fixed IDs. No text encoding is needed.
See the [measured results](../benchmarks/results/2026-12-19_desktop_stories260k.json)
for hashes, compiler, errors and token sequences.

For example, prompt `[1]` produces 512 scores. The C runner selects the largest
score and appends its ID. Four steps gave `[1, 403, 407, 261, 378]` including
the prompt. The second prompt `[1, 4, 7]` exercises three positions. Compare
each absolute error with `1e-5 * (1 + abs(reference))`. Require exact token IDs.
These checks establish numerical agreement for these inputs only.

## Step 25 · Verify INT8 on desktop

Prepare the v1 baseline above first. The same exporter with `--int8` writes
`stories260K-int8.manti` and `stories260K-int8.json` beside it. Omit
`--export` to check both files against a fresh conversion of the pinned
source. The desktop app selects the precision from the header.

```sh
python3 -B tools/stories260k.py --int8 --export models/stories260K
python3 -B tools/stories260k.py --int8 models/stories260K
make -C apps/manti-desktop
apps/manti-desktop/manti-run models/stories260K/stories260K-int8.manti models/stories260K/tok512.bin
MANTI_SANITIZE=1 python3 -B tests/check_stories.py --int8 models/stories260K
```

The [desktop record](../benchmarks/results/2026-12-23_desktop_int8.json)
covers 2,048 scores. Python independently quantizes the original weights
in memory. C reads the [v2 artifact](decisions/0002-int8-model-format.md).
The same per-score tolerance as v1 applies. The separate `vs_fp32` fields
compare the two C runs and quantify changes introduced by quantization.

| Prompt | Maximum absolute error vs Python INT8 | Mean absolute difference vs C FP32 | Maximum absolute difference vs C FP32 |
|---|---:|---:|---:|
| `[1]` | 0.00000440 | 0.04994 | 0.15683 |
| `[1, 4, 7]` | 0.00001045 | 0.05383 | 0.22905 |

Both four-token continuations matched FP32 for these prompts. The file
shrank from 1,040,192 to 276,256 bytes (73.44%). The subsequent
[Step 26 run](../benchmarks/results/2026-12-23_psp3006_step26.json)
measured FP32 and INT8 on the physical PSP.

## Step 27 · Verify INT4 on desktop

Prepare the v1 baseline first. Export the separate [v3 file](decisions/0003-int4-model-format.md)
and JSON manifest from the original checkpoint. The second command verifies
both against a fresh conversion. Run from the repository root.

```sh
python3 -B tools/stories260k.py --int4 --export models/stories260K
python3 -B tools/stories260k.py --int4 models/stories260K
make -C apps/manti-desktop
apps/manti-desktop/manti-run models/stories260K/stories260K-int4.manti models/stories260K/tok512.bin
MANTI_SANITIZE=1 python3 -B tests/test_int4.py -v
MANTI_SANITIZE=1 python3 -B tests/test_model.py -v
MANTI_SANITIZE=1 python3 -B tests/check_stories.py --int4 models/stories260K
```

[Kernel tests](../tests/test_int4.py) require exact reconstruction for 105
weights and compare three dot products against Python with tolerance
`36 × 2^-24 × sum(abs(weight × input))` for 35 columns. The
[loader tests](../tests/test_model.py) exercise malformed payloads with
recomputed checksums and compare two synthetic layers against Python.
The [independent reference](../tests/test_decoder.py) quantizes the source
matrices directly without reading the exported scales or codes.

The [desktop run](../benchmarks/results/2026-12-24_desktop_int4.json)
passed all 2,048 comparisons within `1e-5 × (1 + abs(Python INT4 logit))`.
Both four-token continuations matched Python INT4 and C FP32 exactly.

| Prompt | Maximum absolute error vs Python INT4 | Mean absolute difference vs C FP32 | Maximum absolute difference vs C FP32 |
|---|---:|---:|---:|
| `[1]` | 0.00000477 | 0.83382 | 1.92887 |
| `[1, 4, 7]` | 0.00000655 | 0.70062 | 3.72144 |

The file occupies 168,960 bytes. INT4 changed scores more than INT8 on
both prompts. Held-out quality and physical INT4 performance remain open.

### Step 27 regression checks

On 2026-12-24, using `cb9e7b4` plus the local Step 27 changes, both
host suites passed 126 tests without skips and the MantiBench helpers
passed. The host suites saw the existing V0.3 package. The separate
cross-build below checks the new package without replacing that copy.

```sh
python3 -B -m unittest discover -s tests
MANTI_SANITIZE=1 python3 -B -m unittest discover -s tests
make -C apps/mantibench/tests check
```

Run the isolated build from the repository root in a fresh shell with
the pinned image already installed. The temporary directory holds the
build outputs.

```sh
set -e
OUT=$(mktemp -d /private/tmp/manti27.XXXXXXXX)
echo "$OUT"
mkdir -p "$OUT/apps"
cp -R apps/manti-psp "$OUT/apps/"
cp -R tests "$OUT/"
docker run --rm --pull=never --network none --platform linux/amd64 \
  -v "$PWD/runtime:/source/runtime:ro" \
  -v "$OUT/apps/manti-psp:/source/apps/manti-psp" \
  -w /source/apps/manti-psp \
  pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945 \
  sh -ec '
    make -Bs
    psp-strip manti.elf -o /tmp/payload.elf
    sha256sum /tmp/payload.elf EBOOT.PBP
    cp EBOOT.PBP /tmp/first.pbp
    make -Bs
    cmp /tmp/first.pbp EBOOT.PBP
    sha256sum EBOOT.PBP'
python3 -B "$OUT/tests/test_psp_package.py" -v
```

Both builds produced a 224,112-byte package with SHA-256
`48f3aa68999977351009df241bf3fa88de5246fe4e70259396dbf59f6d77f1bf`.
All three package checks passed. The stripped ELF and embedded DATA.PSP
shared SHA-256 `baf74a3a60ec83c61fada2f604e178f0a1602d834b4d02c4cb2d883e8d87810a`.
The SDK repeated its existing PSP_LARGE_MEMORY warning. The metadata test
confirmed MEMSIZE=1. The Step 27 build selected only FP32 and INT8 on PSP.
[Step 28](step28.md) adds INT4 and measures desktop quality.

## Loader lifetime

Start with `MantiModel model = {0}`. Supply the actual file length and a
sequential read callback to `manti_model_load`. The callback must fill each
request or report failure. The caller closes the file on either outcome.
The parser checks the header before allocation, then reads up to 4096 bytes
at a time and checks the CRC and finite weights. On success, use
`&model.decoder` for inference. Call `manti_model_free(&model)` after the last
decoder call. See [the host runner](../tests/model_runner.c) for an example.

## PSP compiler smoke test

With the pinned image available locally, run from the repository root.

```sh
docker run --rm --pull=never --network none --platform linux/amd64 -v "$PWD/runtime:/runtime:ro" -w /tmp pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945 sh -ec 'psp-gcc --version; psp-gcc -std=c99 -Wall -Wextra -Werror -pedantic -ffp-contract=off -I/runtime/include -c /runtime/src/*.c /runtime/kernels/scalar/*.c; ls *.o'
```

On 2026-12-19 psp-gcc 15.2.0 compiled all 11 runtime objects including model.o.
This check stops before linking. Physical PSP generation remains pending.

## Step 13 · Load the vocabulary

Use the verified tok512.bin from the same revision as the model. The file
starts with a 32-bit maximum piece length of 7 bytes. Each record contains
a binary32 score, a 32-bit length and the bytes of one piece. All numbers use
little-endian order. The record position gives the token ID.

1. Verify the local files with the inspection command above.
2. Call `manti_vocab_load(read_exact, file, file_bytes, model.decoder.vocab_size)`.
3. Close the file. Stop if the function returns NULL.
4. Call `manti_vocab_piece(vocab, id, &length)`. Check for NULL before use.
5. Use only the specified number of bytes. The piece has no string terminator.
6. Call `manti_vocab_free(vocab)` after the last lookup.

For example, ID 403 gives five bytes, including the space before `Once`.
The loader keeps special tokens and byte markers in their original form.
Step 14 converts token sequences to UTF-8.

The loader requests the complete file once. A callback can require several
device reads to fill the buffer. The 512 offsets require 1,024 bytes.
The file requires 6,227 bytes. These figures exclude allocator overhead.
Another vocabulary can have the same layout. Verify the hash before transfer.

Run the following checks from the repository root. The real-file test skips
when the local vocabulary is absent. The synthetic tests require no download.

```sh
MANTI_SANITIZE=1 python3 -B tests/test_vocab.py -v
python3 -B -m unittest discover -s tests
```

See the [Step 13 record](../benchmarks/results/2026-12-19_desktop_vocab.json).
At Step 13 the PSP command compiled 12 objects including vocab.o.

## Step 14 · Convert IDs to UTF-8

The [portable detokenizer](../runtime/include/manti/detokenize.h) accepts
a complete sequence. For example, the verified greedy IDs
`[1, 403, 407, 261, 378]` yield the 16 bytes of `Once upon a time`.
Initial BOS (1) removes one space from the next ordinary piece. Without
BOS, ID 403 keeps its leading space. Another BOS is invalid. EOS (2)
stops decoding and ignores the tail. ID 0 emits the literal `<unk>`.

IDs 3 through 258 emit the byte equal to the ID minus three. This preserves
literal spaces, NUL and control bytes. The second parity prompt starts with
`[1, 4, 7]`, so its first two output bytes are 0x01 and 0x04. Escape controls
at display time. Always use the returned byte length. No terminator is added.

Keep the vocabulary alive and the IDs unchanged during the call. Pass NULL
and zero for the output buffer and capacity to measure first, or reuse a
buffer sized for seven bytes per ID (3,584 bytes for 512 IDs). The function
checks UTF-8 across tokens before copying. Invalid IDs before EOS, malformed
or incomplete UTF-8 and insufficient space leave the output and length
unchanged. If generation stops mid-character, retain the IDs and retry with
the complete sequence when more tokens arrive.

Run from the repository root. Synthetic tests work offline without assets.
The pinned comparison runs when the local vocabulary is present.

```sh
MANTI_SANITIZE=1 python3 -B tests/test_detokenize.py -v
python3 -B -m unittest discover -s tests
```

The [Step 14 record](../benchmarks/results/2026-12-19_desktop_detokenize.json)
includes both decoded sequences. The pinned PSP command above compiled
13 objects including detokenize.o. Linking and hardware tests remain pending.

## Step 15 · Run the desktop application

Use the local stories260K files from the preparation procedure. The
[desktop application](../apps/manti-desktop/main.c) uses the portable C
runtime. It loads the model and vocabulary once for both prompts.
The application does not need a network connection.

Run these commands from the repository root. The first command checks
the file hashes. The application checks the file formats during loading.

```sh
python3 -B tools/stories260k.py models/stories260K
make -C apps/manti-desktop
app=apps/manti-desktop/manti-run
model=models/stories260K/stories260K.manti
vocab=models/stories260K/tok512.bin
"$app" "$model" "$vocab"
```

The application shows the prompt IDs and the complete decoded text.

```text
[1] -> Once upon a time
[1, 4, 7] -> \x01\x04s, there was
```

The first prompt contains only the start token. The second prompt tests
three input positions. IDs 4 and 7 give control bytes 01 and 04 in
hexadecimal. The application shows each control byte as an escape sequence.

### Check the PSP reference file

Use the same shell for these commands. Keep the new output in a temporary
file. Use the output only if the application exits successfully.

```sh
capture=$(mktemp)
"$app" --json "$model" "$vocab" > "$capture" &&
    cmp "$capture" benchmarks/results/2026-12-19_desktop_prompts.json
MANTI_SANITIZE=1 python3 -B tests/test_desktop.py -v
python3 -B -m unittest discover -s tests
```

The [reference file](../benchmarks/results/2026-12-19_desktop_prompts.json)
contains both prompts. Each run includes the prompt and generated IDs in
`ids`. The `byte_count` field gives the length of the decoded text.
Each pair of digits in `text_hex` gives one original byte.

The application selects the highest score at each step. It stops at EOS
(ID 2) or after four new tokens. In JSON mode, it calculates the prompt
scores again after generation. The `logits` array contains 512 scores per
prompt position, in token ID order. For example, indices 1024 through 1535
give the scores after the third input token of the second prompt.

The file comparison checks for identical output on the same build.
Other compilers can give small differences in scores. The Python test
checks each score against the original model with the G1 tolerance
`1e-5 * (1 + abs(reference))`. Token IDs and decoded bytes must match
exactly. The test skips the pretrained comparison if local files are missing.

### Desktop test record

On 2026-12-19, the test used Darwin arm64, Apple clang 17.0.0
(`clang-1700.6.3.2`), Python 3.14.2 and the default
[Makefile](../apps/manti-desktop/Makefile) flags. The source was commit
`73bcac6` with local Step 15 changes. See the
[model manifest](../benchmarks/results/2026-12-19_desktop_stories260k.json)
for the FP32 model and vocabulary hashes.

| Prompt | Scores | Maximum absolute error against Python | Decoded bytes |
| --- | ---: | ---: | ---: |
| `[1]` | 512 | 5.232115 × 10⁻⁶ | 16 |
| `[1, 4, 7]` | 1,536 | 7.869752 × 10⁻⁶ | 14 |

All 74 host tests passed. All three desktop tests passed with ASan and
UBSan. Both runs matched the existing C model runner and the Step 14
decoded bytes. Physical PSP verification remains open.
