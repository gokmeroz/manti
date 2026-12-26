# Step 34 · First Mantı checkpoint trained from scratch

[Issue #48](https://github.com/gokmeroz/manti/issues/48) ·
[Recipe](../training/configs/step34.json) ·
[Evaluation plan](../training/configs/step34-evaluation.json) ·
[Run log and hashes](../benchmarks/results/2026-12-26_step34_checkpoint.json)

The first independent Mantı checkpoint scored **3.9197 nats per target**
and **50.386 perplexity** on 76,250 reserved targets. It produces short
sentences but repeats phrases and loses track of characters. This is a
desktop research checkpoint. Export, PSP verification and public release
remain pending.

## Budget and stopping rules

The [pilot](step33.md) measured 2,741 training targets/s on a local M1.
We chose 64 pilot budgets, or 1,048,576 next-token predictions. At pilot
speed this implied about 6.4 minutes of updates plus setup, validation
and checkpoint writes. This first run tests whether a short local budget
produces a checkpoint suitable for the desktop export and parity work.
It covers about 0.063 predictions per parameter. The 20-per-parameter
planning heuristic would take about 33.5 update hours on this CPU.

We selected the final update before training. Stop at 2,048 updates.
Abort on non-finite training or validation loss, missing or non-finite
gradients, or a data verification failure. Save every 256 updates so an
interruption can resume from the last complete update. Neither validation
nor evaluation selects among checkpoints.

## Training

- Initialize all 16,521,600 [decoder](step31.md) parameters from scratch.
  Seed 34 controls CPU initialization and a separate Python window shuffle.
  No pilot weights, teacher model or external checkpoint are loaded.
- Use Python 3.14.2 and PyTorch 2.16.0 on macOS 26.2, Apple M1, 16 GiB
  RAM. Use deterministic algorithms, one CPU thread and FP32.
- Verify [SimpleStories](step29.md) revision
  `e63b8adc3b1a1bdc7cac5b500d150b71346b0628` through the split hashes
  and use the [frozen tokenizer](step30.md). Take the first 4,096
  training stories and first 32 validation stories in split file order.
- [Pack](decisions/0007-training-resume.md) BOS, text and EOS into
  unsigned 16-bit ID arrays. Shuffle complete 256-target training windows.
  Each AdamW update uses two windows, without gradient accumulation or
  clipping. The cosine learning rate starts at 0.0005 and reaches
  0.00005 after the last update. Betas are 0.9 and 0.95, epsilon is
  1e-8 and weight decay is 0.01.
- Score the same first 16 training windows (4,096 targets) and all
  selected validation targets before training and every 256 updates.
  The training column measures this fixed sample. Using a small probe
  avoids a full pass over the training prefix at every checkpoint.

## Evaluation method

The [evaluator](../training/scripts/evaluate.py) requires the completed
recipe, matching data and tokenizer hashes, and an exact replay of the
last validation loss after loading the weights. Only then does it open
the reserved evaluation split. It scores the first 256 of 21,371 stories
in file order, with the same framing and a short final window. Each
next-token target contributes once. Attention resets every 256 positions
and can cross EOS within a window. Perplexity is the exponential of mean
cross-entropy in nats per target.

The prompts and 48-token greedy limit were fixed before training.
Generation starts with BOS and stops at EOS or the budget. The record
includes prompt IDs, generated IDs and decoded continuations. The small
prefix sample may be unrepresentative. Different tokenizers and data
prevent direct comparisons with the stories260K perplexities in Step 28.

## Results

The training prefix contained 1,222,656 complete target positions plus
85 unused trailing targets. Training consumed 4,096 of 4,776 shuffled
windows. The probe includes positions that may still be unseen during
training. Validation covered 9,519 targets. Reloading the final checkpoint
reproduced the last validation loss exactly.

| Update | Training probe loss | Validation loss |
| ---: | ---: | ---: |
| 0 | 8.3899 | 8.3753 |
| 1,024 | 4.2417 | 4.2210 |
| 2,048 | 3.8802 | 3.9156 |

Each bold prompt below is followed by the complete greedy continuation.
All three reached the 48-token limit without EOS.

**Once upon a time** of a small village, a girl named Mia sat on the old tree. She loved to find a small box. "I will find a big tree!" she said. "I will find a big, but I will help you." The

**The little bird looked down and saw** a small village. He had a small map. He had a small map. "I will help you!" he said. "I will help you!" The girl nodded, feeling a strange glow. "I will help you!" he said

**Lily opened the box. Inside**, a girl named Mia found a small box. He had a small box. "I will find a treasure!" he said. "I will find a hidden treasure!" The girl nodded, "I am a small idea. It is a

The second example repeats the map sentence and the offer of help.
The third switches from Lily to Mia and then changes pronouns.
The outputs do not establish reliable story coherence. The open
[training data question](decisions/0004-training-data.md) still needs
owner review before any public weight release.

## Reproduce

Start with the [Step 29 splits](step29.md) and the pinned model dependency.
Use a new directory for each fresh run. The original checkpoint stays in
ignored `data/runs/step34/run/latest.pt` on the training machine.

```sh
.venv/bin/pip install -r training/requirements-model.txt
D=$(mktemp -d)
.venv/bin/python -B -m training.scripts.train --config training/configs/step34.json --out "$D/run" > "$D/training.json"
shasum -a 256 "$D/run/latest.pt"
.venv/bin/python -B -m training.scripts.evaluate "$D/run/latest.pt" > "$D/evaluation.json"
```

After an interruption with a valid saved update, add `--resume` to the
training command and reuse the same directory. Only load trusted local
checkpoints. The file hash identifies the entire PyTorch archive,
including optimizer and shuffle state. The weight hash covers unique
parameters sorted by name. Each UTF-8 name and Python shape list string
ends with a NUL byte, followed by row-major little-endian FP32 values.
Archive bytes and floating-point results may vary across environments.

The [regression tests](../tests/test_checkpoint.py) require no split
files or trained weights. All seven passed locally. Three run without PyTorch.
Both host runs passed 190 tests without skips. MantiBench helpers passed.

```sh
.venv/bin/python -B -m unittest discover -s tests -p test_checkpoint.py -v
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
```
