# Step 35 · Desktop export and parity

[Issue #49](https://github.com/gokmeroz/manti/issues/49) ·
[Deployment decision](decisions/0008-deployment-pieces.md) ·
[Manifests and evidence](../benchmarks/results/2026-12-26_step35_desktop.json)

The [Step 34 checkpoint](step34.md) runs offline in the native desktop
app in three formats. INT8 preserved all three four-token continuations
and used about a quarter of the FP32 file size. INT4 changed two
continuations. **G4 remains open** until physical verification in Step 36.

## Results

| Profile | File bytes | Maximum absolute logit error | Nats per target | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 66,086,464 | 1.00136e-5 | 3.919704 | 50.386 |
| INT8 | 16,684,608 | 1.04904e-5 | 3.919770 | 50.389 |
| INT4 | 10,348,096 | 1.14441e-5 | 3.925204 | 50.663 |

Logit errors compare C with the corresponding PyTorch reference for
each format. For each of 81,920 scores per profile, require absolute
error at most `1e-5 + 1e-5 * abs(reference)`. All 245,760 passed.
Every generated ID and decoded byte matched that format's reference.

| Prompt | FP32 and INT8 continuation | INT4 continuation |
| --- | --- | --- |
| Once upon a time | ` of a small village` | ` of light, a` |
| The little bird looked down and saw | ` a small village.` | ` a small village.` |
| Lily opened the box. Inside | `, a girl named` | `, a boy named` |

The [checker](../tools/check_manti.py) independently computes scales
and codes from the trained tensors with PyTorch. It unpacks the actual
deployment bytes and requires exact equality for all 74 reconstructed
tensors per profile. The quality scores use those verified weights in
PyTorch on the same 76,250 next-token targets from the first 256 reserved
stories as Step 34. FP32 reproduced Step 34 exactly. Loss increased by
0.000065 nats for INT8 and 0.005500 for INT4. The native comparisons use
the three short prompts. They do not measure long-context parity, speed
or PSP memory use.

## Tokenizer scope

The frozen tokenizer JSON and its IDs are unchanged. The new
`tokenizer_config.json` names BOS and EOS. The training library
(`tokenizers` 0.23.3) reproduced the 29 valid UTF-8 cases. The Python
byte-level reference encoded all 33 fixtures, including four invalid
UTF-8 inputs. The portable [MP01 reader](../runtime/src/pieces.c)
decoded every fixture byte for byte and returned the correct spans for
all 4,094 ordinary IDs. Tests also cover BOS, EOS and malformed tables.

The app uses pre-encoded IDs checked against the frozen reference.
Interactive C encoding and merge parity are Step 37. These checks do
not establish Transformers model compatibility.

## Reproduce offline

Use the pinned dependencies from Steps 30 and 31, the Step 29 split
files and the original local `data/runs/step34/run/latest.pt`. The
[exporter](../tools/export_manti.py) verifies the exact archive hash
before loading and checks the separate weight digest. It writes only
to a new output directory. For an existing export, skip the first
command and run the read-only rebuild check.

```sh
.venv/bin/python -B -m tools.export_manti --export
.venv/bin/python -B -m tools.export_manti
make -B -C apps/manti-desktop CFLAGS=-O2
.venv/bin/python -B -m tools.check_manti
```

With the local files present, C inference needs neither Python nor the
training corpus. To regenerate the desktop references for Step 36, run

```sh
D=models/manti-v0.1
for profile in fp32 int8 int4; do
  apps/manti-desktop/manti-run --json "$D/manti-$profile.manti" "$D/manti.pieces" > "$D/$profile-prompts.json"
done
```

Omit `--json` and the redirection for readable output. The old
[stories260K commands](desktop-model.md) still work. The model files,
piece table, sidecars and full logits stay in ignored `models/`. The
versioned sidecars give the Step 34 record SHA-256 as `source_revision`,
plus checkpoint, weight, tokenizer, piece and model hashes. SimpleStories
is MIT-licensed. Weight licensing and the [data terms review](decisions/0004-training-data.md)
remain with the owner. No weights were published.

## Tests

```sh
.venv/bin/python -B -m unittest discover -s tests -p test_export_manti.py -v
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
```

Both local host suites passed 197 tests with no skips. MantiBench helpers passed.
Five of the seven [new tests](../tests/test_export_manti.py) run with
only the standard library and a host C compiler. The remaining two
use PyTorch and Hugging Face Tokenizers respectively. The production
desktop runner also produced byte-identical JSON with ASan and UBSan
on all three exports.

The pinned offline PSPSDK cross-build reproduced the previous Step 28
package. The new piece reader also compiled separately with `psp-gcc`.
The PSP app still uses stories260K. FP32 exceeds the 32-bit reader cap.
Test a quantized profile on the physical device in [Step 36](https://github.com/gokmeroz/manti/issues/50).
