# Step 33 · Local training pilot

[Issue #47](https://github.com/gokmeroz/manti/issues/47) ·
[Recipe](../training/configs/step33.json) ·
[Measurements and hashes](../benchmarks/results/2026-12-26_step33_pilot.json)

The [16,521,600-parameter decoder](step31.md) trained from scratch for
32 AdamW updates on an Apple M1 with 16 GiB RAM. Validation loss fell,
but the greedy continuation of `Once upon a time` was **24 periods**.
The model predicted ID 15 at every step and never reached EOS within
the 24-token budget. This checkpoint is suitable for testing the training
pipeline. It cannot demonstrate useful story generation.

## Data and recipe

The [runner](../training/scripts/pilot.py) used PyTorch 2.16.0, Python
3.14.2 and macOS 26.2 with one PyTorch CPU thread, deterministic
algorithms and FP32. Seed 33 initialized the model and window shuffle.
The cosine schedule decayed from 0.0005 to 0.00005 over the run.
Each update used two windows of 256 targets. No gradient clipping was used.

The [Step 29 splits](step29.md) come from SimpleStories revision
`e63b8adc3b1a1bdc7cac5b500d150b71346b0628`. The runner verified the
training and validation hashes and [frozen tokenizer](step30.md).
It kept the final evaluation file closed.

- The first 40 training stories supplied 39 complete windows, or 9,984
  target positions. [Packing](decisions/0007-training-resume.md) dropped
  162 trailing targets. The 16,384 predictions include repeated positions.
- The first eight validation stories supplied 2,501 targets including
  the short final window. This small prefix cannot measure generalization.
- A second run stopped after update 16 and resumed in a new process.
  Both runs used the same data and settings. The second run was a replay.

## Measured results

Cross-entropy is in nats per next-token target. Each row scores the same
retained training and validation windows.

| Update | Targets processed | Training loss | Validation loss |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 8.4149 | 8.4195 |
| 16 | 8,192 | 6.3683 | 6.4595 |
| 32 | 16,384 | 6.1475 | 6.2892 |

All 32 gradient norms were finite and nonzero. Global L2 ranged from
0.967 to 5.394 with median 1.314. The maximum occurred at update 2.
Each norm combines all parameter gradients before the optimizer step.
These observations cover only this short run.

| Process | Update time | Targets/s during updates | Wall time | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Uninterrupted | 5.977 s | 2,741 | 13.144 s | 684.7 MiB |
| Through update 16 | 3.206 s | 2,555 | 8.226 s | 712.3 MiB |
| Resumed updates 17–32 | 3.425 s | 2,392 | 7.101 s | 637.9 MiB |

Update timing includes batching, forward, backward, gradient checks and
optimizer and scheduler work. Across the uninterrupted run the median
update took 178.6 ms, ranging from 175.7 to 303.1 ms. Wall time also
includes input verification, packing, setup, loss evaluation and checkpoint
writes. It excludes interpreter startup and imports. This gives 1,246
targets/s overall for the uninterrupted run. Peak RSS is the process high
water mark from `getrusage`. These are desktop training measurements.

The [reload check](../training/scripts/check_pilot.py) reproduced the
final validation loss exactly. The final model, optimizer, schedule,
window position, RNG states, history and metadata matched with zero
tolerance. Per-update losses, learning rates and gradient norms also
matched. Timings vary and are stored outside the checkpoint.

## Planning estimates and limits

Dividing targets by 2,741.24 targets/s and then by 3,600 gives **33.5
update hours** for 330,432,000 predictions (20 per parameter) or **63.0
update hours** for 621,922,890 predictions (roughly one framed corpus).
Both assume sustained pilot speed. Neither includes validation, input
preparation, checkpoint writes or thermal effects. No GPU estimate was made.

The [Step 32 runner](step32.md) holds the selected IDs in Python lists
and rescans the whole training sample at each validation. Before scaling,
use bounded token storage and a fixed-size training probe. The measured
RSS covers only the pilot. Each checkpoint used 198,350,334 bytes.
Atomic replacement needs room for two files per active run.
[Step 34](https://github.com/gokmeroz/manti/issues/48) selects a budget
and stop conditions. No paid job or PSP test ran.

## Reproduce

Use the Step 29 splits and a fresh output directory. The commands below
run both trajectories and the greedy check. Local weights stay outside Git.

```sh
.venv/bin/pip install -r training/requirements-model.txt
D=$(mktemp -d)
.venv/bin/python -B -m training.scripts.pilot --out "$D/full"
.venv/bin/python -B -m training.scripts.pilot --out "$D/split" --stop-after 16
.venv/bin/python -B -m training.scripts.pilot --out "$D/split" --resume
.venv/bin/python -B -m training.scripts.check_pilot "$D"
```

Each segment writes `latest.pt` and a `through-<update>.json` report.
Use only trusted local checkpoints. The [tests](../tests/test_pilot.py)
cover timing arithmetic, RSS units, budget, invalid gradient norms and
exact replay with profiling enabled. All five passed locally. Three run without PyTorch. Both host
suites passed 183 tests with no skips and MantiBench helpers passed.

```sh
.venv/bin/python -B -m unittest discover -s tests -p test_pilot.py -v
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
```
