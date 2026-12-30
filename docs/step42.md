# Step 42 · Type a story opening

[Issue #85](https://github.com/gokmeroz/manti/issues/85) ·
[Host and build evidence](../benchmarks/results/2026-12-30_step42_openings.json) ·
[Installation and pinned build](../apps/manti-psp/README.md)

## From the keyboard to the story

Press SELECT on the home screen. The PSP utility owns the keyboard and
uses the system language and confirmation button. When it closes, the app
discards pending button presses and excludes typing time from generation
timing. Cancel returns to the menu without starting a story.

One line may contain printable ASCII and dotless ı, the characters available
in the story font. Each accepted UTF-16 unit becomes one or two UTF-8 bytes.
The app preserves spaces and punctuation. Blank text, control characters,
surrogates and unsupported glyphs trigger an error with an edit option.
The keyboard has a 127-unit field so that the app can report an opening
longer than 64 characters. No accepted opening is silently shortened.

The [native encoder](step37.md) loads the 23,544-byte MB01 table from
`manti.merges`. The app accepts up to 32 encoded IDs plus BOS 0. This
leaves at least 95 positions in the existing 128-ID story budget and
bounds prefill time. No new speed measurement is available yet. Rejected
openings leave the cache and sampler untouched. Accepted ones start the
same incremental generation as the presets. The app writes no prompt
files and makes no network calls.

## Physical checklist · pending

Use the [five trial files](../apps/manti-psp/README.md#expected-operation-on-the-psp)
in MantiTestUI. Preserve the Manti folder for the separate greedy check.
Back up the previous trial, compare all five hashes and safely eject.
Record firmware and CPU/bus clocks, build revision and hashes. Check
that cancelling the keyboard returns to the selected opening. Try a
blank entry and a long line, then edit and resubmit.

For each prompt, allow at least one new word, press O to pause and
photograph the story. Press Triangle to photograph Story stats, then X
for Opening IDs. Read left to right across each row. Compare every ID,
including the initial 0. Press O twice to return to the paused story,
then O for the menu. Check X to resume and HOME while writing as well.

| Type exactly | Expected IDs from Python and host C |
| --- | --- |
| `A blue kite` | 0 34 1522 1934 |
| `It was 7!` | 0 1346 317 222 24 2 |
| `A  little fox` (two spaces after A) | 0 34 222 859 1413 |

Save physical observations separately in `benchmarks/results/`. Host
tests supply UTF-16 at the keyboard boundary. They do not exercise the
PSP utility, controller timing or physical graphics buffers.

## Reproduction

From the repository root, prepare the Step 35 assets, run the export
below and follow the [two-build procedure](../apps/manti-psp/README.md#build-and-check-the-package)
before running package and model tests. The UI tests generate a temporary
MB01 table from the frozen tokenizer even without local weights.

```sh
.venv/bin/python -B -m tools.export_merges
.venv/bin/python -B tests/test_psp_ui.py -k typed
.venv/bin/python -B tests/test_psp_files.py -k story
.venv/bin/python -B tests/test_psp_package.py -v
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```

The host runner takes one zero-terminated UTF-16LE field per i command.
This script renders the menu, five error states, reading, writing, pause,
stats and ID screens. The last input fills the ID grid.

```sh
OUT=$(mktemp -d)
cc -std=c99 -O2 -Iruntime/include -Iapps/manti-psp tests/psp_ui_runner.c apps/manti-psp/{app,canvas,story}.c runtime/src/*.c runtime/kernels/scalar/*.c -lm -o "$OUT/ui" || exit 1
.venv/bin/python -B -c 'import sys; sys.stdout.buffer.write(("\0".join(["","a"*65,"é","Z"*33,"A blue kite","Z"*32])+"\0").encode("utf-16-le"))' | "$OUT/ui" models/manti-v0.1/{manti-int8.manti,manti.pieces} srkesxisxisxisxisxis.......sostsxsooookiotsxs "$OUT" > "$OUT/log" || exit 1
for f in "$OUT"/*.ppm; do sips -s format png "$f" --out "${f%.ppm}.png" >/dev/null; done
echo "$OUT"
```
