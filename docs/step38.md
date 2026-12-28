# Step 38 · Incremental decoding on desktop

[Issue #81](https://github.com/gokmeroz/manti/issues/81) ·
[Cache decision](decisions/0010-kv-cache.md) ·
[Measurements](../benchmarks/results/2026-12-28_step38_cache.json)

## From a prompt to a continuation

Create a cache with `manti_cache_create` and keep the model alive.
For example, feed the Step 35 prompt `[0, 2033, 1681, 260, 640]` one
ID at a time to `manti_cache_step`. The fifth call returns 4,096 scores.
For INT8 the highest score selects ID 301. Feed 301 to get the next
row. The four generated IDs are `[301, 260, 561, 943]`, giving
`Once upon a time of a small village` with the prompt.

The [API](../runtime/include/manti/decoder.h) accepts any valid ID.
The caller handles EOS and the generation budget. To match the existing
greedy policy, stop appending IDs when the sequence fills the context.
After 256 successful calls for Mantı, a further call returns -1 and
preserves the prefix. Call `manti_cache_reset` before a different prompt
and `manti_cache_free` before unloading the model.

## Memory accounting

The runner checked the KV payload reported by `manti_cache_bytes` for
every profile against the following calculations. Weight quantization
leaves the cached activations in FP32.

| Model | Keys and values × layers × positions × KV width × float bytes | KV bytes |
| --- | --- | ---: |
| Mantı v0.1 | 2 × 8 × 256 × 128 × 4 | 2,097,152 |
| stories260K | 2 × 5 × 512 × 32 × 4 | 655,360 |

Mantı also reserves `3 × 384 + max(2 × 384 + 256, 2 × 1280)` floats
(14,848 bytes) for scratch in the same allocation. The caller needs
16,384 bytes for one output row. These figures exclude metadata,
allocator overhead, model storage and test buffers. The desktop probe
keeps every output row for comparison. Production callers can reuse one.

## Correctness

For each model and precision, the [runner](../tests/cache_runner.c)
generates four greedy IDs from each fixed prompt. One full causal pass
over the prompt and first three generated IDs gives the reference rows.
It checks each finite score within `1e-5 × (1 + abs(full))`, then checks
each greedy winner exactly. The [checker](../tests/check_cache.py)
verifies the model and vocabulary hashes and compares full ID sequences
and native decoded bytes with the committed Step 35 and stories260K
records. INT4 uses its own reference.

All 15 runs matched, including 251,904 prompt logits and 119,808
continuation logits. The largest observed absolute difference was zero.
The sanitizer run repeated the fixed comparisons. The [fixture tests](../tests/test_cache.py)
also cover independent Python arithmetic, reset, a full cache, invalid
IDs, short output, allocation overflow and long attention scratch.

## Desktop timings

Each trial repeats the first fixed prompt, including BOS, to the stated
length. This synthetic workload measures one next-token prediction.
After filling the first N−1 positions, the runner times the Nth cache
step. It then times one full forward pass over N IDs, including all N
output rows, as used by the existing decoder. Both measurements exclude
model loading, cache creation, sampling and text decoding. Each trial
also checks every score across the full input. The final position at
256 tests capacity even though the Mantı caller must stop there.

The table gives the median and range in milliseconds across three
trials on Apple Silicon with Apple Clang 17 at -O2. Other local checks
ran during part of the benchmark. Treat these as desktop observations.
The full and cached paths share attention arithmetic, so speed differences
include avoiding repeated FFN and vocabulary projections as well as KV reuse.

| Model and weights | Positions | Cached step, ms | Full prefix, ms |
| --- | ---: | ---: | ---: |
| manti-fp32 | 32 | 11.362 (11.314–11.378) | 363.091 (363.012–379.692) |
| manti-fp32 | 128 | 11.931 (11.556–12.145) | 1466.707 (1464.269–1508.529) |
| manti-fp32 | 256 | 12.100 (11.923–12.895) | 3022.604 (2977.923–3083.055) |
| manti-int8 | 32 | 12.200 (12.141–12.670) | 389.609 (389.079–390.398) |
| manti-int8 | 128 | 12.768 (12.631–13.139) | 1677.838 (1641.732–1800.364) |
| manti-int8 | 256 | 13.464 (13.118–13.599) | 3474.438 (3363.552–3507.609) |
| manti-int4 | 32 | 16.467 (16.229–16.617) | 534.577 (529.285–543.011) |
| manti-int4 | 128 | 17.246 (17.100–17.624) | 2118.975 (2116.265–2163.788) |
| manti-int4 | 256 | 16.516 (16.447–16.629) | 4237.184 (4229.802–4254.269) |
| stories260K-fp32 | 32 | 0.119 (0.119–0.124) | 3.582 (3.468–3.756) |
| stories260K-fp32 | 128 | 0.206 (0.205–0.212) | 18.849 (18.452–18.970) |
| stories260K-fp32 | 256 | 0.297 (0.295–0.298) | 49.414 (49.115–49.739) |
| stories260K-int8 | 32 | 0.140 (0.139–0.140) | 4.158 (4.127–4.214) |
| stories260K-int8 | 128 | 0.222 (0.219–0.233) | 21.140 (21.075–21.766) |
| stories260K-int8 | 256 | 0.312 (0.311–0.313) | 55.393 (54.432–55.529) |
| stories260K-int4 | 32 | 0.247 (0.245–0.248) | 7.479 (7.421–7.585) |
| stories260K-int4 | 128 | 0.329 (0.325–0.333) | 35.063 (34.856–35.479) |
| stories260K-int4 | 256 | 0.425 (0.418–0.432) | 82.529 (82.331–82.613) |

## Reproduce offline

Run from the repository root with the existing Step 35 and stories260K
exports, MP01 pieces and tok512.bin. The standalone checker prints JSON
to stdout. The sanitized checker runs the fixed prompts without timing.
The regular test suite uses a generated fixture without private weights.

```sh
.venv/bin/python -B tests/check_cache.py
MANTI_SANITIZE=1 .venv/bin/python -B tests/check_cache.py
.venv/bin/python -B -m unittest discover -s tests
MANTI_SANITIZE=1 .venv/bin/python -B -m unittest discover -s tests
make -C apps/mantibench/tests check
git diff --check
```

Both applications cross-built in a disposable container with the local
Step 36 reference include. The SDK repeated its existing PSP_LARGE_MEMORY
warning. No build was installed. Both applications still use their
previous generation paths. Physical cache verification is Step 39.

```sh
docker run --rm --pull=never --network none --platform linux/amd64 -v "$PWD/runtime:/source/runtime:ro" -v "$PWD/apps/manti-psp:/input/manti-psp:ro" -v "$PWD/apps/manti-check:/input/manti-check:ro" pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945 sh -ec 'mkdir -p /source/apps; for a in manti-psp manti-check; do cp -R /input/$a /source/apps/; cd /source/apps/$a; make -Bs; psp-nm decoder.o | grep " T manti_cache_step"; sha256sum EBOOT.PBP; done'
```

Both local suites passed 209 tests with zero skips. PyTorch warned about
missing NumPy. MantiBench helpers and the whitespace check passed. GitHub
CI and physical tests are separate checks.
