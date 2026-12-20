# Mantı PSP score comparison and performance test

Step 22 runs three trials offline. Each trial loads stories260K and its
vocabulary once, allocates a shared workspace, runs the two fixed prompts
in order, then releases the workspace and both files. The application
reads the CPU and bus clocks before and after generation in each trial.
It does not change them.

## Build and check the package

Use the pinned local PSPSDK image. Run these commands from the repository
root. Docker mounts the runtime for reading only. The build writes its
output to `apps/manti-psp/`. Save any previous build that you need first.

```sh
IMG=pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945
docker run --rm --pull=never --network none --platform linux/amd64 \
  -v "$PWD/runtime:/source/runtime:ro" \
  -v "$PWD/apps/manti-psp:/source/apps/manti-psp" \
  -w /source/apps/manti-psp "$IMG" sh -ec '
    make -Bs
    psp-nm manti.elf | grep " T manti_"
    psp-nm manti.elf | grep " sceNet" || true
    psp-strip manti.elf -o /tmp/payload.elf
    sha256sum /tmp/payload.elf EBOOT.PBP
    cp EBOOT.PBP /tmp/first.pbp
    make -Bs
    cmp /tmp/first.pbp EBOOT.PBP
    sha256sum EBOOT.PBP'
python3 -B tests/test_psp_package.py -v
MANTI_SANITIZE=1 python3 -B tests/test_psp_files.py -v
python3 -B -m unittest discover -s tests
```

The command builds the package twice. The first copy stays in the
temporary container. A successful `cmp` gives no output. Compare the
`/tmp/payload.elf` hash with the `DATA.PSP` hash from the Python test.
The package tests skip if the local PBP file is absent.

The [Step 22 record](../../benchmarks/results/2026-12-20_psp_parity.json)
gives the expected hashes for this source version. The package contains
the menu information and a stripped 32-bit MIPS executable. Keep the
generated files out of Git.

### SDK settings

The firmware target is 6.60. The SDK warns that `PSP_LARGE_MEMORY` is
unnecessary above firmware 3.90. The default build gave `MEMSIZE=2`.
The explicit setting `PSP_LARGE_MEMORY=1` gave `MEMSIZE=1` in the package.
This matches the MantiBench configuration. The setting does not measure
available RAM.

The SDK links four network symbols by default. The application and
portable runtime do not call network functions. The build uses no network
connection.

## Check the local files

Prepare the [desktop inputs](../../docs/desktop-model.md) first. Run the
following commands from the repository root. Compare the hashes with the
Step 22 record before transfer. The inspection command needs the original
model and manifest on the host.

```sh
python3 -B tools/stories260k.py models/stories260K
shasum -a 256 apps/manti-psp/EBOOT.PBP models/stories260K/stories260K.manti models/stories260K/tok512.bin
```

The host tests substitute file calls for PSP system calls. They limit
reads to 53 bytes and simulate file errors. The test with the original
deployment files skips if either file is absent. The host test reuses
the workspace to decode both prompts and checks the output against
the Step 15 reference. The host and PSP use the same prompt routine.
The host tests simulate the timer, clocks, controller and memory readings.
They check all six results, the timing arithmetic and both page layouts.
These tests cannot measure PSP performance.

## Expected operation on the PSP

Keep MantiBench separate. Use only these three files for a physical test.

```text
ms0:/PSP/GAME/Manti/
    EBOOT.PBP
    stories260K.manti
    tok512.bin
```

Before transfer, verify the mounted volume and back up any existing Mantı
files. Compare the three destination hashes with the host hashes. Eject
the volume safely before disconnecting. On a verified Step 21 installation, replace only
`EBOOT.PBP` after checking that both data files still match.

The menu title is `Manti v0.0`. The startup check expects token ID 1 for
scores `[-2, 3, 3, 0]`. If the check passes, the application opens each file
for reading. It shows the path before each attempt. Expect these results
for the verified files. Memory rows are omitted from this example.

```text
Scalar token selection: PASS
ms0:/PSP/GAME/Manti/stories260K.manti
Loaded 1040192 bytes
ms0:/PSP/GAME/Manti/tok512.bin
Loaded 6227 bytes
File load: PASS
Layers 5, width 64, vocabulary 512
Buffers: PASS  19052 bytes (4742 scratch floats)
```

Look for `Step 22` on the first line. The first two trials clear the
screen automatically. Wait for `trial 3/3` and the page 1 photo message.
Each arrow separates the input from the generated output. Compare the
photograph with these [desktop results](../../benchmarks/results/2026-12-19_desktop_prompts.json).

```text
IDs: 1 -> 403 407 261 378 (budget)
Text: Once upon a time
Prompt 3: running...
IDs: 1 4 7 -> 419 432 383 286 (budget)
Text: \x01\x04s, there was
```

The four-token budget is a normal stop. EOS or a context limit can
stop generation earlier. The decoder selects the highest logit at each
step. Only the comparison code reads reference IDs and scores. Generation
uses the loaded model. Compare the displayed text separately.

The application decodes the complete sequence before it reuses the 49-byte
text buffer. The first prompt starts with BOS. The second prompt also
contains IDs 4 and 7. The screen shows these control bytes as `\x01\x04`.
The debug screen shows printable ASCII and uses hexadecimal escapes for
backslashes, control bytes and non-ASCII bytes. If decoding fails, the
screen keeps the ID line and shows the error. Photograph the complete
first page, including both clock readings and all memory rows.
Press X once to see the timing report. Photograph the complete second
page before pressing X again to exit.

The loaders check file sizes, the model format and CRC, and the vocabulary
structure. SHA-256 verification takes place on the host. A load failure
can also indicate insufficient heap space. Photograph the entire screen
if a check fails. Release X and press X again to exit.

## Read the Step 22 result on page 1

After trial 3 ends, the PSP reuses the workspace to run both prompts
again outside the timing intervals. Each input position has 512 scores.
The program checks one row for prompt 1 and three rows for prompt 3.
It checks all four generated IDs per prompt in each timed trial.

Each finite score must satisfy
`abs(actual - reference) <= 1e-5 * (1 + abs(reference))`, as in the
desktop tests. The reference is the Step 15 desktop output rounded
back to FP32. The screen gives the number within tolerance and the
maximum absolute difference per prompt. Rows and token IDs start at
zero. The largest absolute difference can occur at a different index
from a tolerance failure.

Photograph the entire first page, including both maximum errors and
the Step 22 verdict. Press X for the second photo. Even if the timing
page reports consistent IDs, a failed comparison on page 1 stays failed.

The comparison data is part of the executable. Check the generated
table from the repository root before building.

```sh
python3 -B tools/psp_reference.py | cmp - apps/manti-psp/reference.inc
```

## Read the timing report

The second page shows clock readings and raw times in microseconds
(`us`). Read the rows in trial order. The two rows for each trial share
one model load and one vocabulary load. Do not count these loads twice.
Prompt 1 has one input ID. Prompt 3 has three input IDs.

| Measurement | Start and end | Summary |
| --- | --- | --- |
| Model and vocabulary | Each file open through close, including validation, allocation and reads | ms per file |
| Prefill | Start of the forward pass through completion of prompt logits | input IDs × 1,000,000 / prefill us |
| TTFT | Same start through selection of the first new ID | ms to first token |
| Decode | First ID available through return of greedy generation | subsequent IDs × 1,000,000 / decode us |

TTFT includes prefill. Do not add prefill to TTFT. The benchmark excludes
file loading, workspace setup, prompt copy, text conversion and screen
output from TTFT and decode time. It uses the PSP system timer. The
intermediate timestamp adds a small, uncorrected cost to TTFT.

Both prompts normally generate four IDs. Decode counts the last three.
The baseline recomputes the full prefix on each step. These short runs
do not predict speed for longer contexts or larger models. The application
does not flush caches. Treat the first trial as the first observed load.

The summary shows the minimum, median and maximum of the three values
for each metric. The benchmark computes each rate before sorting. If the
first ID is EOS, the decode rate is unavailable. An invalid timer interval,
a failed trial or a change in generated IDs prevents a timing summary.
Photograph the error if this occurs. Matching trial IDs establishes
repeatability only. Compare them separately with the desktop reference.

## Read the memory report

The first page shows the last trial. Record the device,
firmware, file hashes and all rows, including the sampled peak. If an
operation fails, include the error code or message. The application does
not write files or change clocks.

Each value is in bytes. The first two columns come from `mallinfo()`.
They show the space in use and the unused space in the current allocator
arena. The configured 2 MiB heap can include additional space outside
that arena. The free space need not be contiguous.

The last two columns show the total free user partition memory and its
largest free block. The kernel can reserve the C heap in advance. Do not
add these columns to the heap values or subtract the heap a second time.

| Row | Allocations held at the time of the reading |
| --- | --- |
| Start | Application initialized, before file loading |
| Model | Weights and layer views |
| Vocab | Model and vocabulary |
| Buffers | Model, vocabulary and shared workspace |
| Decoded | Model, vocabulary and workspace after the generation attempt |
| Files | Model and vocabulary after workspace release |
| End | After cleanup |
| Failed | Before cleanup of any remaining owners on a failed load or allocation |

The sampled peak is the highest heap use sampled across all three trials. It can miss
temporary allocations between readings. It excludes the stack and program
image. The [Step 18 physical test](../../benchmarks/results/2026-12-19_psp3006_step18.json)
showed a peak of 1,067,320 bytes. Heap use started and ended at 552 bytes.

### Check the requested sizes

The largest prompt has three IDs. Generation can add four IDs. The last
ID needs storage only. Six positions need scores. The greedy scratch
function returns 4,742 floats for this model.

| Allocation | Requested bytes on PSP | Lifetime on success |
| --- | ---: | --- |
| FP32 weights | 1,040,128 | Model through Files |
| Five layer views | 300 | Model through Files |
| Vocabulary data and 512 offsets | 7,251 | Vocab through Files |
| Workspace | 19,052 | Buffers through Decoded |
| **Total requested at Buffers** | **1,066,731** | |

The workspace contains 18,968 bytes of FP32 scratch and an 84-byte
header. The header includes seven IDs, 49 text bytes, the scratch count
and alignment padding. These calculated sizes exclude allocator overhead
and other library allocations. Compare them with the measured rows only
after the hardware test.

To check the target structure sizes, run this command after setting
`IMG` in the build procedure. The second column gives the decimal size.

```sh
docker run --rm --pull=never --network none --platform linux/amd64 \
  -v "$PWD/runtime:/runtime:ro" -v "$PWD/apps/manti-psp:/app:ro" \
  -w /tmp "$IMG" sh -ec '
    printf "%s\n" "#include \"ram.h\"" "char workspace_header[sizeof(MantiBuffers)];" "char layer_view[sizeof(MantiDecoderLayer)];" |
      psp-gcc -std=gnu99 -I/runtime/include -I/app -x c -c -o sizes.o -
    psp-nm -S -t d sizes.o'
```
