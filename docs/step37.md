# Step 37 · Native byte-level encoding

[Issue #80](https://github.com/gokmeroz/manti/issues/80) ·
[MB01 layout](decisions/0009-encoder.md) ·
[Desktop evidence](../benchmarks/results/2026-12-28_step37_encoder.json)

The [portable C encoder](../runtime/src/encoder.c) matched the
[Python reference](../training/tokenizer/bpe.py) on all 33 fixtures and
all 6,296,307 IDs in 21,281 validation stories, both normally and with
ASan/UBSan. The comparison used the complete Step 29 validation split,
including 11,542 stories longer than 256 IDs. All three Step 35 prompts
matched the saved inputs for FP32, INT8 and INT4 after adding BOS.

## Using the encoder

Load MB01 with the actual file length and model vocabulary size. Pass
raw bytes and their length to [manti_encode](../runtime/include/manti/encoder.h).
The function splits ASCII contractions, words, digits, punctuation and
whitespace before applying ranked merges within each span. Embedded NUL
and invalid UTF-8 are valid input. Literal `<|eos|>` stays ordinary text.

For example, `Once upon a time` yields `[2033, 1681, 260, 640]`.
For generation, reserve one slot for BOS and prepend 0. Reserve space
for new tokens when choosing the prompt budget. A short output buffer
returns -1 and leaves the destination and count unchanged. To measure
first, pass NULL and zero for the output and capacity. Empty input
produces zero IDs. The runtime allocates nothing during encoding.

## Desktop measurements

On macOS arm64 with Apple Clang 17 at -O2, five separate processes
opened, read, validated and closed the 23,544-byte MB01 file. The median
was 0.235 ms (range 0.226–0.662 ms). The file was read
during setup. No cold-load claim is made.

The final process encoded the full split and reported 1,851,392 bytes
peak resident memory via getrusage, including the runner and libraries.
The encoder requested 23,544 heap bytes for the table. The longest input
(3,481 bytes) required 6,962 bytes of caller scratch, for 30,506 bytes
combined. This allocation count excludes input, output, stack, allocator
overhead and I/O. Loading uses a temporary 512-byte stack bitmap.
The measurements above come from the unsanitized run.

## Reproduce

From the repository root, with the local Step 29 validation split and
the existing training environment, run the following. The exporter
creates or verifies the ignored file under `models/manti-v0.1/`.
The fixture tests also run in CI without the corpus or weights.

```sh
.venv/bin/python -B -m tools.export_merges
.venv/bin/python -B tests/check_encoder.py
MANTI_SANITIZE=1 .venv/bin/python -B tests/check_encoder.py
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
docker run --rm --pull=never --network none --platform linux/amd64 -v "$PWD/runtime:/runtime:ro" pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945 psp-gcc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -I/runtime/include -c /runtime/src/encoder.c -o /tmp/encoder.o
```

The encoder cross-compiled as a PSP object. No physical run was performed.
The story app still uses stories260K. Typed PSP input is Step 42.

Both local suites passed 206 tests with zero skips. MantiBench helpers
and the whitespace check passed. The first sandboxed suite aborted during
PyTorch initialization in Xbyak. Both suites ran outside the sandbox with
the existing missing NumPy warning.
