# Mantı session handoff

Updated 2026-12-19 · v0.0 portable inference · Step 13 vocabulary loader · next Step 14

Read [AGENTS.md](AGENTS.md) in full first. It governs technical decisions and acceptance criteria. This file records where work stopped. Check the current checkout and open issues before relying on this snapshot.

## Resume here

Step 13 is the vocabulary loader within GitHub issue #13. Base commit
`83f0701` contains the prior model work. The vocabulary changes are local.
[The loader](runtime/include/manti/vocab.h) returns raw pieces by ID.
[Step 13 results](benchmarks/results/2026-12-19_desktop_vocab.json) cover all
512 pieces, 66 host tests, five sanitizer tests and 12 PSP object files.
Next, implement Step 14 detokenization. Test leading spaces, special IDs,
byte fallback and UTF-8 with the pinned vocabulary before PSP integration.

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
| G1 synthetic desktop parity passed | [Desktop record](benchmarks/results/2026-12-17_desktop_g1.json) reports maximum absolute error 1.725 × 10⁻⁷ across 48 logits for prompt `[1, 4, 7]`. Greedy IDs matched Python exactly for all four prompts. The last recorded full host run passed 57 tests. |
| G1 pretrained desktop parity passed locally | [External stories260K record](benchmarks/results/2026-12-19_desktop_stories260k.json) covers 2,048 logits and two exact greedy sequences. All 61 host tests passed. ASan/UBSan passed on the loader suite and pretrained runs. |
| G2 pending | The runtime has had a PSP compiler smoke test. Physical offline text generation, runtime memory headroom and tokens per second remain unmeasured. |

The synthetic fixture exercises arithmetic and control flow. It has no learned language ability. Hardware diagnostics do not establish model fit or speed. The proposed 16M and 64M models and vocabulary sizes remain unverified design candidates.

### Open GitHub issues checked on Dec 19

1. [#11 Load and validate a tiny pretrained checkpoint offline](https://github.com/gokmeroz/manti/issues/11). Local implementation and evidence await review.
2. [#12 Verify desktop parity](https://github.com/gokmeroz/manti/issues/12). Both local verification records are available. The issue remains open.
3. [#13 Demonstrate physical PSP generation](https://github.com/gokmeroz/manti/issues/13). Use the same verified baseline and fixed prompts offline. Record the model hash, outputs, clocks, build provenance, memory and timings per AGENTS.md §8. The owner runs the physical test.

## Where the code lives

- Steps 1–8 in [scalar kernels](runtime/kernels/scalar/) cover matrix–vector multiplication, RMSNorm, softmax, RoPE, causal grouped-query attention, SwiGLU, embedding lookup and residual addition.
- Step 9 in [decoder.c](runtime/src/decoder.c) recomputes the full prefix in FP32. [MantiDecoder](runtime/include/manti/decoder.h) borrows weight pointers, ties the embedding and output tables, and uses caller-provided scratch space. Loaded weights must stay alive throughout inference.
- Step 10 in [greedy.c](runtime/src/greedy.c) selects the highest-scoring next token. [Decoder tests](tests/test_decoder.py) define the deterministic 728-parameter fixture. [Greedy tests](tests/test_greedy.py) use a context limit of 8, EOS ID 15 and up to four new tokens.

Run from the repository root to reproduce parity and the full host suite.

```sh
python3 -B tests/test_decoder.py -v
python3 -B tests/test_greedy.py -v
python3 -B -m unittest discover -s tests
```

[model.c](runtime/src/model.c) owns weights and layer views through MantiModel.
The caller provides file I/O. Keep the owner alive until decoding ends.
[stories260k.py](tools/stories260k.py) checks the original binary and vocabulary
hashes before conversion. No third-party weights belong in Git.

## Working agreement

- Explain each step with concrete inputs and outputs. When implementing, add frequent teaching comments and independent Python reference tests. Distinguish measured results from proposals and record reproduction commands.
- Leave Git operations to the owner unless explicitly requested. For an authorized PR to main, include one issue number such as `(#11)` in the title. [The workflow](.github/workflows/close-step.yml) links eligible PRs for automatic closure on merge. Verify the link before merging.
- Keep inference entirely local. No training or later-phase work until the relevant gates pass. No paid resources without explicit approval.
- Follow [PSP deployment instructions](docs/deployment-psp.md). Stay inside Mantı's application directory. Preserve firmware, games, storage and clock settings.
- Refresh this handoff at milestones with the current commit, evidence, open issues and next action. Keep raw measurements in [benchmark results](benchmarks/results/).
