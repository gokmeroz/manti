# Step 31 · Verify the PyTorch decoder

[Issue #45](https://github.com/gokmeroz/manti/issues/45) ·
[Architecture decision](decisions/0006-decoder.md) ·
[Desktop record](../benchmarks/results/2026-12-26_step31_decoder.json)

The [decoder](../training/model/decoder.py) takes integer IDs shaped
`[batch, time]` and returns raw next-token scores for every position.
Pass BOS (0) explicitly. The caller handles EOS (1), target shifting
and any story boundaries. Inputs must contain 1–256 positions.

## Parameter accounting

The [configuration](../training/configs/manti-v0.1.json) sets width 384,
eight blocks and six query heads of width 64. Two KV heads give K and V
each 128 output coordinates. Linear weights use output rows and input columns.

| Component | Calculation | Parameters |
| --- | --- | ---: |
| Shared embedding and output | 4,096 × 384 | 1,572,864 |
| Q and O | 8 × 2 × 384 × 384 | 2,359,296 |
| K and V | 8 × 2 × 128 × 384 | 786,432 |
| SwiGLU gate, up and down | 8 × 3 × 1,280 × 384 | 11,796,480 |
| RMSNorm scales | (8 × 2 + 1) × 384 | 6,528 |
| **Total** | **74 unique tensors** | **16,521,600** |

The [formula](../training/model/config.py) and PyTorch parameter count
agree. The two vocabulary operations reference the same parameter object.
RoPE tables are derived buffers. The shared table starts with normal
weights of standard deviation 0.02. The other layers use the pinned
PyTorch defaults.

## Reproduce on CPU

From the repository root with a Python virtual environment at `.venv`,
run the following commands. No training corpus or pretrained weights
are needed for the eight [decoder tests](../tests/test_pytorch_decoder.py).

```sh
.venv/bin/pip install -r training/requirements-model.txt
.venv/bin/python -B -m unittest discover -s tests -p test_pytorch_decoder.py -v
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
```

Without PyTorch, three checks still verify the frozen tokenizer hash and
IDs, dimensions, count formula and invalid configurations. Five tests skip.
The sanitizer flag applies to supported C runners only.

## What passed locally

All eight Step 31 tests passed with PyTorch 2.16.0 on Apple Silicon.
Both host runs passed 170 tests with no skips. MantiBench helpers passed.
A separate run without PyTorch passed three Step 31 checks and skipped five.

- The full model produced finite FP32 scores shaped `[1, 256, 4096]`
  for IDs 0 through 255. Tests checked every parameter shape.
- A two-block, width-16 model with four query heads and two KV heads
  matched the [scalar Python reference](../tests/test_decoder.py) on all
  64 scores for `[0, 4, 7, 15]` within absolute and relative tolerances
  of 0.00001. Changing the suffix preserved earlier scores.
- Two fresh CPU runs with seed 31 produced identical logits, cross-entropy
  and gradients for two synthetic sequences. Every parameter tensor had
  finite gradients with at least one nonzero entry. No optimizer ran.

No checkpoint was trained or exported. G4 remains open. [Step 32](https://github.com/gokmeroz/manti/issues/46)
covers training configuration, validation and reproducible resume.
