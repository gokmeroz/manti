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
