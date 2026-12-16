# Mantı system design

This document describes **how Mantı works as a system**: the lifecycle from training to an offline PSP, runtime data flow, memory and storage budgets, and the gates that control progress. For the static structure (modules, model, formats) see [`architecture.md`](architecture.md).

Status marks: ✅ implemented · 🧪 measured on hardware · 📐 proposal.

---

## 1. Context

```mermaid
flowchart LR
    OWNER(("Owner"))
    subgraph DEV["Development side (internet allowed)"]
        MAC["Apple Silicon Mac<br/>Docker pspdev (amd64 emulated)"]
        GPU["Rented GPU 📐<br/>(needs approval)"]
        HF["Hugging Face / GitHub 📐<br/>(publication needs approval)"]
    end
    subgraph DEVICE["Deployment side (offline only)"]
        PSP["PSP-3006<br/>6.60 PRO-B · 222/111 MHz"]
        MS["Memory Stick<br/>ms0:/PSP/GAME/..."]
    end
    OWNER --> MAC
    MAC -. "train (later)" .-> GPU
    MAC -- "USB copy + SHA-256 check" --> MS
    MS --> PSP
    MAC -. "release" .-> HF
    PSP -. "✗ no network, no telemetry" .-x HF
```

The boundary is hard: nothing on the right side may open a network connection.

---

## 2. End-to-end lifecycle

```mermaid
flowchart LR
    D["Licensed dataset<br/>+ provenance"] --> TK["Tokenizer training<br/>(frozen + hashed)"]
    TK --> TR["PyTorch training<br/>configs, seeds"]
    TR --> CK["Checkpoint<br/>safetensors"]
    CK --> EX["Exporter / quantizer"]
    EX --> ART["model.manti<br/>+ manifest (SHA-256)"]
    ART --> DESK["Desktop runtime<br/>parity tests"]
    DESK -- "G1 pass" --> XFER["Copy to Memory Stick"]
    XFER --> RUN["PSP runtime<br/>offline generation"]
    RUN --> LOG["benchmarks/results/*.json"]
```

Before Mantı's own checkpoint exists, a known tiny pretrained model (e.g. llama2.c / TinyStories, licence verified) stands in for `CK` to prove the runtime (v0.0).

---

## 3. Inference sequence 📐

```mermaid
sequenceDiagram
    autonumber
    participant U as User / CLI
    participant L as Loader
    participant T as Tokenizer
    participant S as Session
    participant K as Kernels
    participant SM as Sampler

    U->>L: load(model.manti)
    L->>L: validate header, tensor table, sizes, checksum
    L-->>U: Model or error
    U->>T: encode(prompt)
    T-->>U: token IDs
    U->>S: prefill(IDs)
    loop each prompt token
        S->>K: embed → L × (norm, attn, ffn) → KV append
    end
    loop until EOS / budget / context limit / cancel
        S->>K: forward(last token)
        K-->>S: logits
        S->>SM: next(logits)
        SM-->>S: token
        S-->>U: decode(token) → screen/stdout
    end
```

Timing points recorded separately: **load**, **prefill**, **TTFT** (stated with or without load), **decode tok/s**.

---

## 4. Decode step state machine

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Loading: open model
    Loading --> Error: invalid / truncated / too large
    Loading --> Ready: validated + allocated
    Ready --> Prefill: prompt
    Prefill --> Decoding
    Decoding --> Decoding: token emitted
    Decoding --> Done: EOS or max tokens
    Decoding --> ContextFull: pos == ctx
    Decoding --> Done: user cancel
    ContextFull --> Done: documented policy (no silent truncation)
    Done --> Ready: reset KV
    Error --> [*]
```

---

## 5. Memory budget

Measured lower bound on the PSP 🧪: **≥ 50.00 MiB** allocatable, largest block **≥ 49.75 MiB** (MantiBench, 222 MHz). A larger executable may get less; the real runtime must re-measure.

Planning split for the base candidate at INT4 (📐, Q4 ≈ 4.5 bits/weight, ctx 256, FP16 KV):

```mermaid
pie showData title Planned use of ~50 MiB (MiB)
    "Weights Q4 (~33.97)" : 33.97
    "KV cache FP16 ctx256" : 2.5
    "Runtime / scratch / tokenizer reserve" : 8.5
    "Safety headroom" : 5
```

```mermaid
flowchart LR
    subgraph RAM["≥ 50 MiB user memory (measured lower bound)"]
        direction LR
        W["Weights<br/>~34 MiB"]
        KVC["KV<br/>2.5"]
        SC["Runtime + scratch<br/>~8.5"]
        H["Headroom<br/>5"]
    end
```

| Item | Formula | Base, ctx 256 |
|---|---|---:|
| INT4 ideal weights | `P × 4 / 8` | 30.20 MiB |
| Q4 + scales | `P × 4.5 / 8` | ~33.97 MiB |
| INT8 weights | `P` bytes | 60.39 MiB ✗ does not fit |
| KV FP16 | `2·L·ctx·k·d_h·2` | 2.5 MiB (5 MiB at 512) |

This is tight. Fallbacks in order: shorter context → small 16M model → streaming (research).

---

## 6. Storage and streaming

Measured 🧪: sequential read median **15.74 MiB/s** (64 MiB fixture, 256 KiB buffer, 3 trials).

```mermaid
flowchart TD
    Q{"Do all weights fit<br/>in RAM with headroom?"}
    Q -- yes --> RES["Load once at start<br/>(load time ≈ size / 15.74 MiB/s)"]
    Q -- no --> STR["Streaming mode 📐 (research)"]
    STR --> LB["Lower bound per token ≈<br/>uncached_bytes / 15.74 MiB/s"]
    LB --> EX["e.g. 20 MiB uncached → ≥ 1.27 s/token<br/>from I/O alone"]
```

Load-time estimate for ~34 MiB of weights: ≈ 2.2 s of raw reads (arithmetic from the measured median, not a measured load time).

---

## 7. Build and deployment pipeline

```mermaid
flowchart LR
    SRC["Source (git commit)"] --> DOCKER["docker run --platform linux/amd64<br/>pspdev/pspdev (pinned digest)"]
    DOCKER --> EBOOT["EBOOT.PBP"]
    EBOOT --> HASH1["shasum -a 256"]
    HASH1 --> COPY["cp EBOOT.PBP [+ model] to<br/>/Volumes/PSP/PSP/GAME/&lt;app&gt;/"]
    COPY --> HASH2["shasum on device copy"]
    HASH2 --> EJECT["sync + diskutil eject"]
    EJECT --> RUNP["Owner runs on PSP<br/>photo / log → results JSON"]

    SRC --> HOST["Host build + pytest<br/>ASan/UBSan"]
    HOST -. "must pass first" .-> DOCKER
```

Never copied: source, `.elf`, `.o`, standalone `PARAM.SFO`, `._*` files. Never touched: `flash0:`, `flash1:`, other games, clock settings (without approval).

---

## 8. Verification strategy

```mermaid
flowchart TB
    PY["Python / NumPy reference<br/>(independent implementation)"]
    C["C scalar kernels"]
    PY -- "pytest parity within tolerance ✅" --> C
    C --> FWD["Full forward pass"]
    PYT["PyTorch model"] -- "logits + greedy IDs (G1)" --> FWD
    FWD --> PSPR["PSP run: same token IDs (G2)"]
    C --> VF["VFPU kernels"] 
    C -- "same inputs, tolerance" --> VF
```

| Layer | Test | Status |
|---|---|---|
| Kernels | `tests/test_*.py` parity vs NumPy | ✅ |
| Parser | malformed / truncated artifacts, sanitizers | 📐 |
| Quantization | zeros, extrema, odd lengths, corrupt blocks vs Python | 📐 |
| KV cache | incremental == full recompute | 📐 |
| End to end | fixed prompts, greedy IDs, desktop vs PSP | 📐 |

---

## 9. Roadmap and gates

```mermaid
flowchart LR
    P0["Phase 0<br/>MantiBench"]:::done --> V00["v0.0<br/>runtime + tiny known model"]:::now
    V00 --> V01["v0.1<br/>own ~16M model"]
    V01 --> V02["v0.2<br/>INT8/INT4 · KV · tokenizer · input"]
    V02 --> VX["v0.x<br/>~64M text release"]
    VX --> V1["v1 STT"]
    V1 --> V2["v2 TTS"]
    V2 --> V3["v3 pixel gen"]
    classDef done fill:#2e7d32,color:#fff
    classDef now fill:#f9a825,color:#000
```

| Gate | Evidence | Status |
|---|---|---|
| G0 | Hardware + source provenance | 🧪 passed 2026-12-11 |
| G1 | Desktop logits match Python reference; greedy IDs match | in progress (kernels ✅) |
| G2 | Same model generates offline on physical PSP | pending |
| G3 | Quantized kernels validated; malformed artifact handling | pending |
| G4 | Own Mantı checkpoint, tokenizer parity, recipe | pending |
| G5 | Larger candidate: RAM, TTFT, prefill, decode measured | pending |
| G6 | Release artifacts, model card, checksums | pending |

---

## 10. Measured baseline (222/111 MHz) 🧪

```mermaid
xychart-beta
    title "Dot-product throughput (nominal MFLOP/s, cache-resident)"
    x-axis ["Scalar", "VFPU"]
    y-axis "MFLOP/s" 0 --> 80
    bar [50.09, 70.14]
```

These are microbenchmarks on small vectors, **not** LLM tokens/sec. Matrix-vector performance over cache-exceeding weights is still unmeasured.
