# Mantı session handoff

Updated 2026-12-20 · v0.0 portable inference · G0, G1 and G2 passed · Step 22 verified on PSP

Read [AGENTS.md](AGENTS.md) in full first. It governs technical decisions and acceptance criteria. This file records where work stopped. Check the current checkout and open issues before relying on this snapshot.

## Resume here

**Next up is Step 23 on the Mac.** Define symmetric weight-only INT8
quantization and implement an independent Python reference. Document the
signed range, scale layout, rounding, zero handling and reconstruction
formula. Test zero and constant vectors, extrema, rounding boundaries,
saturation, invalid scales and non-finite inputs. Save deterministic test
cases for the C kernel in Step 24.

**The next planned PSP test is Step 26.** Steps 23–25 can run on the Mac.
Before replacing the Step 22 executable, back it up and verify its hash
against the [build record](benchmarks/results/2026-12-20_psp_parity.json).
Repeat the FP32 comparison and record heap use after each cleanup.
Step 22 trial 3 ended at 760 bytes, up from 552. Check whether the
208-byte difference grows across repetitions.

## Verified baseline

**G2 passed on the physical PSP.** The [Step 22 record](benchmarks/results/2026-12-20_psp3006_step22.json)
in `47a6c9e` documents the build from `06b2273`. The PSP ran the external
stories260K FP32 model offline at 222/111 MHz. All 2,048 prompt logits
were within tolerance. All greedy IDs and both final text lines matched.

The PSP ran the Step 21 build from `4012c5d`. The
[physical record](benchmarks/results/2026-12-20_psp3006_step21.json)
includes three trials with median decode rates of 15.025 and 8.949 tok/s
for one and three input IDs respectively. The verified Step 21 backup is in `backups/manti-step21/`.

The [desktop application](apps/manti-desktop/main.c) runs prompts `[1]`
and `[1, 4, 7]` with EOS 2 and a four-token budget. Use the
[Step 15 reference](benchmarks/results/2026-12-19_desktop_prompts.json)
for later PSP comparisons. The second prompt starts with control bytes
`0x01` and `0x04`. Escape them for display only.

[ADR 0001](docs/decisions/0001-model-format.md) defines the FP32 deployment format.
[Desktop instructions](docs/desktop-model.md) cover export, inspection, sanitizer
tests and pretrained verification. The ignored assets are in `models/stories260K/`.

```sh
git status --short --branch
git log -3 --oneline
gh issue list --repo gokmeroz/manti --state open
```

## Proposed roadmap after G2

These are development steps. Their order can change with test results.
Bold step numbers mark planned physical PSP tests. No paid training is authorized.

### G3 — Quantization

| Step | Work |
| --- | --- |
| 23 | Specify INT8 weights and test the Python reference. |
| 24 | Implement scalar INT8 matrix-vector multiplication in C and compare it with Python. |
| 25 | Export and load INT8 models. Test malformed files and compare desktop inference with FP32. |
| **26** | Run INT8 stories260K on the PSP. Compare with desktop INT8 results and measure memory and speed. |
| 27 | Specify blockwise INT4 packing and implement export, loading and kernels. Test against Python. |
| **28** | Compare FP32, INT8 and INT4 on the PSP using identical prompts. Record memory, latency and throughput. Evaluate quality on held-out data before declaring G3 passed. |

### G4 — First independently trained Mantı checkpoint

| Step | Work |
| --- | --- |
| 29 | Check dataset licenses and revisions. Deduplicate and separate training, validation and evaluation data. |
| 30 | Train the tokenizer on the training split. Freeze and hash its files. |
| 31 | Implement the proposed 16M-parameter model in PyTorch and verify its parameter count. |
| 32 | Implement reproducible training, evaluation, checkpoint saving and resume. |
| 33 | Run a small pilot. Check loss, gradients, throughput and checkpoint reload. |
| 34 | Use pilot results to select a training budget. Train and evaluate the first Mantı checkpoint. |
| 35 | Export FP32 and quantized artifacts. Verify tokenizer and model outputs on the desktop. |
| **36** | Run the independently trained model on the PSP. Compare fixed prompts with desktop results and document the training recipe. |

### Interactive text generation

| Step | Work |
| --- | --- |
| 37 | Implement native text-to-token encoding and check it against the training tokenizer. |
| 38 | Implement the KV cache and compare incremental decoding with full-prefix recomputation. |
| 39 | Add seeded temperature, top-k and top-p sampling. Preserve greedy decoding. |
| 40 | Integrate the PSP on-screen keyboard. |
| 41 | Connect typed prompts to generation, text display, cancellation and reset. |
| **42** | Type arbitrary prompts on the PSP and verify offline generation, including context limits. |

### Question answering

| Step | Work |
| --- | --- |
| 43 | Prepare licensed instruction and question-answer data. Reserve unseen evaluation questions. |
| 44 | Fine-tune the checkpoint for question answering. |
| 45 | Measure factual accuracy and document incorrect or unsupported answers. |
| **46** | Test interactive question answering offline on the PSP. |

Step 42 tests whether a typed prompt produces text. Step 46 tests whether
the model can answer questions correctly. For example, type “What is the
real name of Spider-Man?” and check whether the model identifies Peter
Parker. This is a proposed demonstration. Keep the response model-generated
and evaluate accuracy across additional questions.

### G5 and G6 — Optimization and release

Evaluate VFPU acceleration, longer contexts and larger candidates such
as 64M parameters against measured RAM and latency limits. Prepare open
weights, a model card, the PSP package, checksums and reproducible build,
evaluation and installation instructions for owner review.

## Evidence at handoff

| Milestone | Evidence at handoff |
| --- | --- |
| G0 passed on physical PSP-3006 | [MantiBench v0.2](benchmarks/results/2026-12-11_psp3006_mantibench-v0.2.json) at 222/111 MHz touched at least 49.75 MiB and read 64 MiB three times at a median 15.74 MiB/s. Scalar/VFPU checks and basic microphone capture passed. See [hardware report](docs/hardware.md). |
| G1 synthetic desktop parity passed | [Desktop record](benchmarks/results/2026-12-17_desktop_g1.json) reports maximum absolute error 1.725 × 10⁻⁷ across 48 logits for prompt `[1, 4, 7]`. Greedy IDs matched Python exactly for all four prompts. |
| G1 pretrained desktop parity passed | [External stories260K record](benchmarks/results/2026-12-19_desktop_stories260k.json) covers 2,048 logits and two exact greedy sequences. ASan/UBSan passed on the loader suite and pretrained runs. |
| Step 13 vocabulary verified | [Vocabulary record](benchmarks/results/2026-12-19_desktop_vocab.json) shows 512 pieces matched Python. All 66 host tests and five vocabulary sanitizer tests passed. The PSP compiler produced 12 object files. |
| Step 14 detokenization verified | [Text record](benchmarks/results/2026-12-19_desktop_detokenize.json) covers both pinned sequences. C and Python matched byte for byte. All 71 host tests and five detokenizer sanitizer tests passed. The PSP compiler produced 13 objects. |
| Step 15 desktop application verified | [Fixed prompts](benchmarks/results/2026-12-19_desktop_prompts.json) contain 2,048 scores within Python tolerance. IDs and decoded bytes matched exactly. All 74 host tests and three desktop sanitizer tests passed. |
| Step 16 PSP package verified | [Build record](benchmarks/results/2026-12-19_psp_build.json) covers two identical 159,968-byte packages. All 77 host tests passed, including three package tests. |
| Step 17 PSP file loading implemented | [File record](benchmarks/results/2026-12-19_psp_files.json) covers two identical 161,344-byte builds, 81 host tests and four file tests with sanitizers. PSP file calls were simulated on the host. |
| Step 18 memory diagnostics implemented | [Memory record](benchmarks/results/2026-12-19_psp_memory.json) covers two identical 163,112-byte builds, 83 host tests and six tests with sanitizers. The PSP workspace request is 19,052 bytes. The physical run passed. Sampled heap use peaked at 1,067,320 bytes and returned to 552 bytes. |
| Step 19 verified on physical PSP | Both four-token outputs matched the desktop IDs at 222/111 MHz. The sampled heap peak was 1,067,320 bytes. |
| Step 20 verified on physical PSP | Both text lines and all eight generated IDs matched the desktop at 222/111 MHz. Sampled heap use peaked at 1,067,320 bytes. |
| Step 21 verified on physical PSP | Both builds matched. All 91 host tests and 14 PSP adapter sanitizer tests passed. Both photos were checked against desktop outputs and timing calculations. |
| Step 22 verified on physical PSP | Two identical builds, 93 host tests and 16 sanitizer tests passed. All 2,048 logits passed on PSP. Median decode rates were 15.021 and 8.943 tokens/s. |

The synthetic fixture exercises arithmetic and control flow. It has no learned language ability. Hardware diagnostics do not establish model fit or speed. The proposed 16M and 64M models and vocabulary sizes remain unverified design candidates.

### Issue status

On Dec 20, GitHub showed issues #1–#12 closed. [#11](https://github.com/gokmeroz/manti/issues/11)
and [#12](https://github.com/gokmeroz/manti/issues/12) were closed after verification.
[PR #22 records the reproduction commands and results](https://github.com/gokmeroz/manti/pull/22#issuecomment-7858719672).

[Issue #13](https://github.com/gokmeroz/manti/issues/13) was the only open
issue on Dec 20. Its physical checks passed. Include the Step 22 evidence,
[reproduction commands](apps/manti-psp/README.md) and test results in the
completion PR. Leave Git and GitHub changes to the owner.

## Where the code lives

- Steps 1–8 in [scalar kernels](runtime/kernels/scalar/) cover matrix–vector multiplication, RMSNorm, softmax, RoPE, causal grouped-query attention, SwiGLU, embedding lookup and residual addition.
- Step 9 in [decoder.c](runtime/src/decoder.c) recomputes the full prefix in FP32. [MantiDecoder](runtime/include/manti/decoder.h) borrows weight pointers, ties the embedding and output tables, and uses caller-provided scratch space. Loaded weights must stay alive throughout inference.
- Step 10 in [greedy.c](runtime/src/greedy.c) selects the highest-scoring next token. [Decoder tests](tests/test_decoder.py) define the deterministic 728-parameter fixture. [Greedy tests](tests/test_greedy.py) use a context limit of 8, EOS ID 15 and up to four new tokens.

Run from the repository root to reproduce parity and the full host suite.

```sh
python3 -B tests/test_decoder.py -v
python3 -B tests/test_greedy.py -v
MANTI_SANITIZE=1 python3 -B tests/test_model.py -v
MANTI_SANITIZE=1 python3 -B tests/test_vocab.py -v
MANTI_SANITIZE=1 python3 -B tests/test_detokenize.py -v
MANTI_SANITIZE=1 python3 -B tests/test_desktop.py -v
MANTI_SANITIZE=1 python3 -B tests/test_psp_files.py -v
python3 -B -m unittest discover -s tests
```

With the pinned local assets present, verify the manifest and pretrained outputs.

```sh
python3 -B tools/stories260k.py models/stories260K
make -C apps/manti-desktop
apps/manti-desktop/manti-run models/stories260K/stories260K.manti models/stories260K/tok512.bin
MANTI_SANITIZE=1 python3 -B tests/check_stories.py models/stories260K
```

[model.c](runtime/src/model.c) owns weights and layer views through MantiModel.
The caller provides file I/O. Keep the owner alive until decoding ends.
[stories260k.py](tools/stories260k.py) checks the original binary and vocabulary
hashes before conversion. No third-party weights belong in Git.

## Working agreement

- Explain each step with concrete inputs and outputs. When implementing, add frequent teaching comments and independent Python reference tests. Distinguish measured results from proposals and record reproduction commands.
- Leave Git operations and GitHub changes to the owner unless explicitly requested.
- Check the actual issue number before preparing a PR. The reused branch name points to closed issue #5. The [workflow](.github/workflows/close-step.yml) can infer an incorrect issue from the branch.
- For a PR that completes a dedicated issue, include its number in the title and an explicit closing reference in the description. Include commands and results. Verify the GitHub link before merging.
- For partial G2 work, use `Refs #13` in the description. Keep `#13` out of the title because the workflow can append `Closes #13`. Check the final description before merge.
- Keep inference entirely local. No training or later-phase work until the relevant gates pass. No paid resources without explicit approval.
- Follow [PSP deployment instructions](docs/deployment-psp.md). Stay inside Mantı's application directory. Preserve firmware, games, storage and clock settings.
- Refresh this handoff at milestones with the current commit, evidence, open issues and next action. Keep raw measurements in [benchmark results](benchmarks/results/).
