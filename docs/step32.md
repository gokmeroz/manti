# Step 32 · Reproducible CPU training and resume

[Issue #46](https://github.com/gokmeroz/manti/issues/46) ·
[Recipe](../training/configs/step32.json) · [Packing and resume](decisions/0007-training-resume.md) ·
[Results](../benchmarks/results/2026-12-26_step32_resume.json)

A 140,384-parameter decoder trained on one SimpleStories story for 100
optimizer updates. A second run paused at update 37 and resumed in a new
process. At update 100 all saved tensors and metadata matched exactly.
The 16,521,600-parameter prototype remains untrained.

## Inputs and method

[Batch preparation](../training/scripts/batches.py) checks the train and
validation files against Step 29 and the 4,096-piece tokenizer against
Step 30. It takes the first story of each split. The final evaluation
file is never opened.

The tiny decoder uses one layer of width 32, four query heads, two KV
heads and an FFN width of 64. Each window supplies 16 next-token targets.
The 119 framed training IDs give seven complete windows and six unused
targets. The 150 validation IDs give 149 targets, including five in the
last window.

The [runner](../training/scripts/train.py) uses one CPU thread, deterministic
PyTorch operations and FP32. Seed 32 initializes both the model and the
independent shuffle generator. Two microbatches of two windows yield 64
targets per AdamW update. The cosine schedule starts at 0.01 and reaches
0.001 after 100 updates. The budget counts 6,400 predictions including
repeats. Validation runs initially and every 20 updates. Checkpoints are
written every 25 updates and on pause or completion.

## Results

Mean cross-entropy in nats per target on the same windows at each check.

| Update | Training | Validation |
| ---: | ---: | ---: |
| 0 | 8.3214 | 8.3252 |
| 20 | 3.8972 | 8.0184 |
| 100 | 0.4616 | 9.7011 |

The widening gap shows overfitting. One validation story cannot establish
generalization. Step 33 covers the pilot, throughput and memory measurements.
No PSP code changed.

## Reproduce

Run from the repository root with the [Step 29 splits](step29.md) present.
Each fresh run creates a new directory. Use the same configuration and
directory for resume. The optional stop is an absolute update number.

```sh
.venv/bin/pip install -r training/requirements-model.txt
D=$(mktemp -d)
.venv/bin/python -B -m training.scripts.train --out "$D/full"
.venv/bin/python -B -m training.scripts.train --out "$D/paused" --stop-after 37
.venv/bin/python -B -m training.scripts.train --out "$D/paused" --resume
.venv/bin/python -B -m training.scripts.check_resume "$D/full/latest.pt" "$D/paused/latest.pt"
```

The [comparison](../training/scripts/check_resume.py) checks checkpoint
contents with zero tolerance. It ignores container serialization details.
Use only local trusted checkpoints. Without an output argument, training
writes to ignored `data/runs/step32/latest.pt`.

## Tests

All eight new tests passed locally. Both full host runs passed 178 tests
with no skips. MantiBench helpers passed.

The [tests](../tests/test_training.py) use synthetic inputs and the frozen
tokenizer. Four tests run without PyTorch. Four more require it. The
sanitizer setting applies to supported C runners.

```sh
.venv/bin/python -B -m unittest discover -s tests -p test_training.py -v
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
```
