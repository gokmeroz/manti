# Mantı for PSP

**Manti V0.4** writes stories offline with the first Mantı checkpoint
(16.52M parameters, INT8). This is the application label. The weights are
still local. The [Step 40 trial](../../docs/step40.md) used greedy generation.
The [Step 41 sampling build](../../docs/step41.md) ran once on the PSP. A repeat with the same opening is pending.

## Use the application

1. Choose one of five openings with Up and Down and press X, or press
   **SELECT** for the PSP keyboard. Type an opening and confirm it using
   the system controls. Cancel to return to the menu.
2. Watch the bar while Mantı reads the opening. Then the bar tracks story
   length. The opening stays gold and the generated words appear in cream.
3. Press O to pause during reading or writing. The current calculation
   finishes first. Press X to continue or O to choose a new story.
4. When paused or finished, press Triangle for **Story stats**. Press O
   to return. Use Up and Down to scroll long stories. X at the end returns
   to the menu.

HOME quits at any time. Triangle **on the home screen** opens the separate
stories260K hardware check. A missing or damaged story file shows its
name and destination. Press X to retry after correcting the problem.

Choose the same opening again for a chance at a different continuation.
Each new story gets a fresh seed. Pausing and continuing keeps the same
sequence. Stories can repeat phrases or lose track of characters.
For [typed openings](../../docs/step42.md), use up to 64 characters.
The font supports English letters, digits, spaces, basic punctuation and
dotless ı. Some short strings still need too many pieces. If the app asks
you to shorten the opening, press X to edit or O for the menu.

After pausing a typed story, press Triangle then X to see **Opening IDs**.
Press O twice to get back to the story. From Story stats, SELECT opens
[Story details](../../docs/step43.md) for timing, seed and memory after
loading. Press O to return. Story stats tracks memory per story. Two typed openings ran on the PSP.
The on-device ID comparison is pending.

The app pauses at sentence boundaries after
30 new tokens and finishes at a sentence boundary from position 100,
at end of text, or at 128 tokens including the opening. The cache holds
up to 256 positions. It survives pauses and resets for each new story.

The physical test on 2026-12-23 used the earlier stories260K interface.
The [Step 39 measurements](../../docs/step39.md) came from a separate
Mantı diagnostic. Neither measures V0.4 story speed.

## Source layout

| File | Purpose |
| --- | --- |
| `main.c` | System keyboard, display, buttons, HOME, loading and clock readings |
| `app.c` | Screens and what each button does |
| `story.c` | Generates one token at a time and decides where to pause |
| `canvas.c` | Text, icons and shapes drawn in memory |
| `bench.c` | Step 28 hardware check with the Step 26 timing boundaries |
| `files.c` | Reads each mode’s own model and tokenizer files and reports errors |

`tests/test_psp_ui.py` runs the real screens and story code on the host. To
save screens as images, build its runner and pass a script. The letters are
listed at the top of `tests/psp_ui_runner.c`.

`font.inc` and `starters.inc` are generated. Rebuild them only to change the
font or the openings:

```sh
python3 tools/psp_font.py Nunito.ttf > apps/manti-psp/font.inc  # Needs Pillow.
python3 -B tools/psp_starters.py > apps/manti-psp/starters.inc
```

The font is Nunito under the SIL Open Font License. Keep
[FONT-LICENSE.txt](FONT-LICENSE.txt) with any distribution.

## Hardware check: score comparison and performance test

Press Triangle, then X. The check releases the story model first.
It runs three trials each of FP32, INT8 and INT4, in that order.
Each trial loads stories260K and its
vocabulary once, allocates a shared workspace, runs the two fixed prompts
in order, then releases the workspace and both files. The application
reads the CPU and bus clocks before and after generation in each trial.
It does not change them. If any reading differs from 222/111 MHz,
the comparison stops. See the [Step 28 evaluation](../../docs/step28.md)
for the desktop quality results and physical evidence checklist.

The Step 26 record used an application that started directly in this check.
Compare new readings of partition memory with care. The interface adds a
522,240-byte canvas and an exit thread outside the C heap. V0.4
reserves 22 MiB for the heap, up from 2 MiB. Compare the same prompt,
profile and clock readings when looking at timings.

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

The [Step 26 build record](../../benchmarks/results/2026-12-23_psp_int8_build.json)
gives the hashes of the version before the story interface. Both formats passed the [physical test](../../benchmarks/results/2026-12-23_psp3006_step26.json). The package contains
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

For story mode use the [Step 35 exports](../../docs/step35.md) and the [Step 37 encoder table](../../docs/step37.md).
Compare the package and model hashes with the [Step 43 record](../../benchmarks/results/2026-12-30_step43_build.json).

```sh
.venv/bin/python -B -m tools.export_merges
shasum -a 256 apps/manti-psp/{EBOOT.PBP,FONT-LICENSE.txt} models/manti-v0.1/{manti-int8.manti,manti.pieces,manti.merges}
```

For the hardware check, prepare the [desktop inputs](../../docs/desktop-model.md) first. Run the
following commands from the repository root. Compare the hashes with the
[Step 28 build record](../../benchmarks/results/2026-12-24_step28_build.json) before transfer. The inspection command needs the original
model and manifest on the host.

```sh
python3 -B tools/stories260k.py models/stories260K
python3 -B tools/stories260k.py --int8 models/stories260K
python3 -B tools/stories260k.py --int4 models/stories260K
shasum -a 256 apps/manti-psp/EBOOT.PBP models/stories260K/stories260K{,-int8,-int4}.manti models/stories260K/tok512.bin
```

The host tests substitute file calls for PSP system calls. They limit
reads to 53 bytes and simulate file errors. The test with the original
deployment files skips if any required file is absent. The host test reuses
the workspace to decode both prompts and checks the output against
the matching desktop reference for each precision. The host and PSP use the same prompt routine.
The host tests simulate the timer, clocks, controller and memory readings.
They check all eighteen results, the timing arithmetic and both page layouts.
These tests cannot measure PSP performance.

## Expected operation on the PSP

Keep the existing Manti folder intact for the hardware check. The trial
app uses only the first folder below for story mode.

```text
ms0:/PSP/GAME/MantiTestUI/
    EBOOT.PBP
    FONT-LICENSE.txt
    manti-int8.manti
    manti.pieces
    manti.merges
ms0:/PSP/GAME/Manti/
    stories260K.manti
    stories260K-int8.manti
    stories260K-int4.manti
    tok512.bin
```

Before an owner-requested transfer, verify the volume and back up any
existing MantiTestUI files on the Mac. Verify the four hardware check
assets against Step 28. Copy only the five trial files to MantiTestUI,
compare their SHA-256 hashes, sync and eject safely. Keep firmware and
clock settings unchanged.

### What to expect after confirming the hardware check

The startup check expects token ID 1 for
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

Look for `Step 28` on the first line. The first two trials clear the
screen automatically. Wait for `trial 3/3` and the results photo message.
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
uses the loaded model. The checker also compares decoded bytes across
all trials. Verify the visible text separately.

The application decodes the complete sequence before it reuses the 49-byte
text buffer. The first prompt starts with BOS. The second prompt also
contains IDs 4 and 7. The screen shows these control bytes as `\x01\x04`.
The debug screen shows printable ASCII and uses hexadecimal escapes for
backslashes, control bytes and non-ASCII bytes. If decoding fails, the
screen keeps the ID line and shows the error. Photograph the complete
first page, including both clock readings and all memory rows.
Press X once to see the timing report. Photograph the complete second
page. Press X to start INT8. Repeat both photos for INT8 and INT4.
Press X after the last page to return. Save six photos total.
Record all nine start and end heap
readings from the timing pages to check whether the 208-byte increase
seen in Step 22 grows. Save physical observations in `benchmarks/results/`
with firmware, clocks, revision, prompts and file hashes.

The loaders check file sizes, the model format and CRC, and the vocabulary
structure. SHA-256 verification takes place on the host. A load failure
can also indicate insufficient heap space. Photograph the entire screen
if a check fails. Release X and press X again to return.

## Read the Step 28 result on page 1

After trial 3 ends, the PSP reuses the workspace to run both prompts
again outside the timing intervals. Each input position has 512 scores.
The program checks one row for prompt 1 and three rows for prompt 3.
It checks all four generated IDs per prompt in each timed trial.

Each finite score must satisfy
`abs(actual - reference) <= 1e-5 * (1 + abs(reference))`, as in the
desktop tests. The reference for each profile uses its own desktop scores
([FP32](../../benchmarks/results/2026-12-19_desktop_prompts.json),
[INT8](../../benchmarks/results/2026-12-23_desktop_int8_prompts.json),
[INT4](../../benchmarks/results/2026-12-24_desktop_int4_prompts.json)),
rounded back to FP32. The screen gives the number within tolerance and the
maximum absolute difference per prompt. Rows and token IDs start at
zero. The largest absolute difference can occur at a different index
from a tolerance failure.

Photograph the entire first page, including both maximum errors and
the Step 28 verdict. Press X for the second photo. Even if the timing
page reports consistent IDs, a failed comparison on page 1 stays failed.

The comparison data is part of the executable. Check the generated
table from the repository root before building.

```sh
make -B -C apps/manti-desktop
apps/manti-desktop/manti-run --json models/stories260K/stories260K-int8.manti models/stories260K/tok512.bin | cmp - benchmarks/results/2026-12-23_desktop_int8_prompts.json
apps/manti-desktop/manti-run --json models/stories260K/stories260K-int4.manti models/stories260K/tok512.bin | cmp - benchmarks/results/2026-12-24_desktop_int4_prompts.json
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
| Total load | Add the model and vocabulary durations within each trial before sorting | ms per pair |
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
arena. The configured 22 MiB heap can include additional space outside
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

Page 1 reports trial 3 only. Page 2 preserves each trial’s heap start,
end and peak, minimum arena free bytes, minimum partition free bytes and
minimum largest free block. These extrema can occur at different samples.
Each summary uses the minimum, median and maximum of the three trial
values. Use the maximum of the three peaks to compare with Step 26.
Sampling can miss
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
| INT8 payload (instead of FP32 weights) | 276,192 | Model through Files |
| INT4 payload (instead of FP32 weights) | 168,896 | Model through Files |
| Five layer views | 340 | Model through Files |
| Vocabulary data and 512 offsets | 7,251 | Vocab through Files |
| Workspace | 19,052 | Buffers through Decoded |
| **Total FP32 at Buffers** | **1,066,771** | |
| **Total INT8 at Buffers** | **302,835** | |
| **Total INT4 at Buffers** | **195,539** | |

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
