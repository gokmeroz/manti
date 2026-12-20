# Mantı session handoff

Updated 2026-12-20 · v0.0 portable inference · G0 and G1 passed · Step 21 verified on PSP · Step 22 built

Read [AGENTS.md](AGENTS.md) in full first. It governs technical decisions and acceptance criteria. This file records where work stopped. Check the current checkout and open issues before relying on this snapshot.

## Resume here

**Deploy Step 22 for physical verification.** The [build and host checks](benchmarks/results/2026-12-20_psp_parity.json)
passed. Follow the [PSP instructions](apps/manti-psp/README.md).
Verify the Step 21 installation, transfer only EBOOT.PBP, verify all three
hashes and eject safely. Request photographs of both pages. Compare all 2,048 prompt logits on the physical PSP
against the desktop reference and recheck greedy IDs. Keep
[issue #13](https://github.com/gokmeroz/manti/issues/13) open until verified.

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

## Evidence and remaining work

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
| Step 22 built | Two identical packages. All 93 host tests and 16 sanitizer tests passed. Hardware results pending. |
| G2 follow-up | Offline generation and display are verified. Issue #13 still requires comparison of PSP logits with the desktop reference. |

The synthetic fixture exercises arithmetic and control flow. It has no learned language ability. Hardware diagnostics do not establish model fit or speed. The proposed 16M and 64M models and vocabulary sizes remain unverified design candidates.

### Issue status and proposed v0.0 sequence

On Dec 20, GitHub showed issues #1–#12 closed. [#11](https://github.com/gokmeroz/manti/issues/11)
and [#12](https://github.com/gokmeroz/manti/issues/12) were closed after verification.
[PR #22 records the reproduction commands and results](https://github.com/gokmeroz/manti/pull/22#issuecomment-7858719672).

**The only open issue is [#13](https://github.com/gokmeroz/manti/issues/13).**
The numbers below are development steps. Separate GitHub issues for these
steps have yet to be created.

| Step | Work |
| --- | --- |
| 21 | Complete. Load time, first-token latency, prefill and decode speed recorded. |
| 22 | Have the owner run the physical test. Compare logits and greedy IDs with desktop results. |

Keep #13 open until the physical results satisfy its acceptance criteria.
Record prompts, outputs, build provenance, hashes, firmware, clocks, memory,
timings and physical evidence per AGENTS.md §8.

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
