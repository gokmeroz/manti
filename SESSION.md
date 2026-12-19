# Mantı session handoff

Updated 2026-12-19 · v0.0 portable inference · next step [#11](https://github.com/gokmeroz/manti/issues/11)

Read [AGENTS.md](AGENTS.md) in full first. It governs technical decisions and acceptance criteria. This file records where work stopped. Check the current checkout and open issues before relying on this snapshot.

## Resume here

The owner asked for an explanation of the model loader. Implementation has **not started**. The first design task is to compare a minimal versioned binary with a documented GGUF subset in an architecture decision record under `docs/decisions/`. No format or pretrained checkpoint has been chosen. Check the candidate checkpoint's license and architecture against the existing decoder before committing to a format.

At handoff, HEAD was `b190102` (greedy decoding, Dec 18) on `feature/5-causal-attention`. The branch name predates several completed steps. The working tree was clean before adding this file.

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
| G2 pending | The runtime has had a PSP compiler smoke test. Physical offline text generation, runtime memory headroom and tokens per second remain unmeasured. |

The synthetic fixture exercises arithmetic and control flow. It has no learned language ability. Hardware diagnostics do not establish model fit or speed. The proposed 16M and 64M models and vocabulary sizes remain unverified design candidates.

### Open GitHub issues checked on Dec 19

1. [#11 Load and validate a tiny pretrained checkpoint offline](https://github.com/gokmeroz/manti/issues/11). After the format decision, document the baseline revision, license, tokenizer, tensor layout and hashes. Test the loader on the deterministic fixture first, then verify the pretrained model against its reference.
2. [#12 Verify desktop parity](https://github.com/gokmeroz/manti/issues/12) remains open despite the synthetic result. Record reproducible sanitizer commands and results, then verify the selected pretrained baseline on desktop before the PSP demo.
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

For #11, follow AGENTS.md §§6.3–6.6. Keep file I/O separate from portable parsing. Use explicit little-endian fields and checked 32-bit allocation bounds. Validate the header, architecture, tensor shapes, types, offsets and lengths before allocation. Clean up partial failures. Test valid, truncated, corrupt and overflowing inputs under ASan/UBSan. Include export, manifest and inspection instructions with the chosen format.

## Working agreement

- Explain each step with concrete inputs and outputs. When implementing, add frequent teaching comments and independent Python reference tests. Distinguish measured results from proposals and record reproduction commands.
- Leave Git operations to the owner unless explicitly requested. For an authorized PR to main, include one issue number such as `(#11)` in the title. [The workflow](.github/workflows/close-step.yml) links eligible PRs for automatic closure on merge. Verify the link before merging.
- Keep inference entirely local. No training or later-phase work until the relevant gates pass. No paid resources without explicit approval.
- Follow [PSP deployment instructions](docs/deployment-psp.md). Stay inside Mantı's application directory. Preserve firmware, games, storage and clock settings.
- Refresh this handoff at milestones with the current commit, evidence, open issues and next action. Keep raw measurements in [benchmark results](benchmarks/results/).
