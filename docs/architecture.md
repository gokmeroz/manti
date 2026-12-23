# Mantı architecture

> Small in size. Rich in capability.

This document describes **what Mantı is made of**: the model, the runtime modules and how they depend on each other. For how the pieces run together end to end (data flow, memory, deployment, gates), see [`system-design.md`](system-design.md).

**Status legend** used throughout:

| Mark | Meaning |
|---|---|
| ✅ | Implemented and tested on the host |
| 🧪 | Measured on physical hardware |
| 📐 | Proposal from `AGENTS.md`; not built or measured yet |

Current state (2026-12-16): Phase 0 (G0) passed 🧪. Scalar FP32 kernels exist with Python parity tests ✅. Model loader, tokenizer, KV cache, sampler, PSP app and training code are 📐.

---

## 1. Layered view

```mermaid
flowchart TB
    subgraph APP["Applications"]
        CLI["manti-run (desktop CLI) 📐"]
        PSPAPP["apps/manti-psp (EBOOT) 📐"]
        BENCH["apps/mantibench 🧪"]
    end

    subgraph CORE["Portable runtime core (C99, no PSP headers)"]
        LOADER["Model / config parser 📐"]
        TOK["Tokenizer 📐"]
        FWD["Transformer forward pass 📐"]
        KV["KV cache 📐"]
        SAMP["Sampler 📐"]
    end

    subgraph KERN["Kernels"]
        SCALAR["kernels/scalar ✅<br/>matvec · rmsnorm · softmax · rope<br/>attention · swiglu · embedding"]
        VFPU["kernels/vfpu 📐<br/>(PSP only, same semantics)"]
    end

    subgraph PLAT["Platform abstraction"]
        PDESK["desktop: stdio, clock, malloc 📐"]
        PPSP["psp: sceIo, RTC tick, partition alloc 📐"]
    end

    CLI --> CORE
    PSPAPP --> CORE
    LOADER --> FWD
    TOK --> FWD
    FWD --> KV
    FWD --> SAMP
    FWD --> SCALAR
    FWD -.feature switch.-> VFPU
    CORE --> PLAT
    BENCH --> PPSP
```

**Rule:** arrows only point downward. Nothing in `CORE` or `kernels/scalar` may include PSP headers or call PSP system functions; PSP-specific code lives in `kernels/vfpu` and `platform/psp`.

---

## 2. Repository map

```mermaid
flowchart LR
    ROOT((manti/))
    ROOT --> APPS[apps/]
    ROOT --> RT[runtime/]
    ROOT --> TR[training/ 📐]
    ROOT --> TOOLS[tools/ 📐]
    ROOT --> TESTS[tests/ ✅]
    ROOT --> BM[benchmarks/]
    ROOT --> DOCS[docs/]

    APPS --> A1[mantibench 🧪]
    APPS --> A2[manti-psp 📐]
    RT --> R1[include/manti/scalar.h ✅]
    RT --> R2[kernels/scalar/*.c ✅]
    RT --> R3[kernels/vfpu 📐]
    RT --> R4[src/ + platform/ 📐]
    TESTS --> T1[test_*.py parity tests ✅]
    BM --> B1[results/ 🧪]
    TR --> TR1[configs · data · tokenizer · model · scripts]
    TOOLS --> TO1[export · quantize · inspect]
```

---

## 3. Model architecture 📐

A conventional LLaMA-style decoder-only Transformer, chosen so desktop users can load it with standard Hugging Face classes.

```mermaid
flowchart TB
    IDS["token IDs"] --> EMB["Embedding lookup<br/>V × d (tied)"]
    EMB --> BLK

    subgraph BLK["× L decoder blocks"]
        direction TB
        N1["RMSNorm"] --> QKV["Q / K / V projections<br/>h query heads · k KV heads (GQA)"]
        QKV --> ROPE["RoPE on Q, K"]
        ROPE --> ATT["Causal attention<br/>+ KV cache"]
        ATT --> WO["Output projection"]
        WO --> R1(("+"))
        R1 --> N2["RMSNorm"]
        N2 --> FFN["SwiGLU FFN<br/>gate · up · down (width f)"]
        FFN --> R2(("+"))
    end

    BLK --> NF["Final RMSNorm"]
    NF --> HEAD["LM head<br/>(= embedding matrixᵀ)"]
    HEAD --> LOG["logits (V)"]
```

Residual connections: the block input feeds `R1`, and `R1`'s output feeds `R2`. No biases anywhere.

### Kernel ↔ model mapping

| Model step | Scalar kernel | Status |
|---|---|---|
| Embedding | `manti_embedding_f32` | ✅ |
| RMSNorm | `manti_rmsnorm_f32` | ✅ |
| Q/K/V/O, LM head | `manti_project` | ✅ |
| RoPE | `manti_rope_f32` | ✅ |
| Attention (incl. softmax) | `manti_attention_f32`, `manti_softmax_f32` | ✅ |
| FFN | `manti_swiglu_f32` | ✅ |
| INT8 matvec | `manti_matvec_i8` · [v2 layout](decisions/0002-int8-model-format.md) | ✅ Desktop |
| INT4 matvec | — | 📐 |

### Size candidates 📐

| | Small prototype | Base candidate |
|---|---:|---:|
| Hidden `d` | 384 | 768 |
| Layers `L` | 8 | 10 |
| Q heads / KV heads | 6 / 2 | 12 / 4 |
| Head dim | 64 | 64 |
| FFN `f` | 1,280 | 1,792 |
| Vocab `V` | 4,096 | 8,192 |
| Parameters | 16.52M | 63,323,904 |
| Deployment | INT8 → INT4 | INT4 |

```
P = V·d + L·(2·d² + 2·d·k·d_h + 3·d·f + 2·d) + d
```

Where the parameters go (base candidate, computed from the formula):

```mermaid
pie showData title Base candidate parameters (63.32M)
    "Embedding (tied)" : 6291456
    "Attention Q,O (L·2d²)" : 11796480
    "Attention K,V (L·2·d·k·d_h)" : 3932160
    "SwiGLU FFN (L·3·d·f)" : 41287680
    "RMSNorm weights" : 16128
```

The FFN dominates, so FFN width and its quantization are the biggest memory levers.

---

## 4. Runtime module contracts

```mermaid
classDiagram
    class ModelFile {
        magic, format_version
        architecture config
        tensor table (name, dtype, shape, offset, size)
        checksum
    }
    class Model {
        +load(path) status
        +validate() status
        +free()
    }
    class Tokenizer {
        +encode(utf8) ids
        +decode(ids) utf8
        BOS / EOS / specials
    }
    class Session {
        scratch buffers (allocated once)
        KVCache
        +prefill(ids)
        +step() logits
        +reset()
    }
    class KVCache {
        L × ctx × k × d_h (K and V)
        +append(layer, pos)
        bounds checked
    }
    class Sampler {
        greedy (temp = 0)
        seeded temperature / top-k / top-p
        +next(logits) id
    }
    class Platform {
        +read_file()
        +now_monotonic()
        +aligned_alloc()
        +log()
    }
    ModelFile <.. Model : parses
    Model --> Session
    Session *-- KVCache
    Session --> Sampler
    Model ..> Platform
    Session ..> Platform
    Tokenizer ..> Platform
```

Invariants every module keeps:

- Validate sizes, offsets and overflow **before** allocating. Reject unknown formats; never execute artifact contents.
- Fixed-width integers, explicit little-endian; no native struct layout for serialization.
- Scratch and KV buffers allocated once and reused; partial initialization cleans up.
- Errors are returned as status codes, never as zero results.

---

## 5. Quantization formats 📐

```mermaid
flowchart LR
    F32["FP32 reference<br/>(desktop)"] --> I8["INT8 symmetric<br/>weight-only"]
    I8 --> I4["INT4 blockwise<br/>32 weights + scale"]
    I4 -.research.-> MIX["Mixed precision<br/>after sensitivity tests"]
```

INT4 block layout (example; exact spec to be fixed in an ADR):

```
┌────────────┬──────────────────────────────────────────┐
│ scale (2B) │ 32 × 4-bit signed weights = 16 bytes      │  → 18 B / 32 w ≈ 4.5 bits/weight
└────────────┴──────────────────────────────────────────┘
w_i = scale × q_i      (nibble order, range, rounding: to be specified)
```

INT4 is a storage format; accumulation precision is validated against the FP32 reference.

---

## 6. Platform boundary

```mermaid
flowchart LR
    subgraph portable["Portable (host + PSP)"]
        C[core + scalar kernels]
    end
    subgraph psp_only["PSP only"]
        V[VFPU kernels]
        IO[sceIo file I/O]
        UI[controller / screen / exit callback]
    end
    subgraph host_only["Host only"]
        T[pytest parity tests<br/>ASan / UBSan]
    end
    C -- "manti_platform_* API" --> IO
    C -- "same signature + tolerance" --> V
    T -- "ctypes / build" --> C
```

---

## 7. Decisions still open

| Topic | Options | Where it will be decided |
|---|---|---|
| Deployment file format | minimal custom binary vs GGUF subset | ADR in `docs/decisions/` |
| Tokenizer | byte-level BPE 4K vs 8K | training pilot |
| KV cache precision | FP16 storage vs FP32 | PSP measurement |
| Model size | 16M INT8 vs 64M INT4 | quality–memory–latency comparison |
