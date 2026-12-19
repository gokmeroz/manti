# ADR 0001 · Offline FP32 model files for #11

## Context

The decoder borrows row-major tensors. A PSP loader must check lengths before
allocation and avoid a second resident copy. We need one synthetic fixture and
one independent pretrained baseline for fixed token IDs.

[Andrej Karpathy's TinyLlamas](https://huggingface.co/karpathy/tinyllamas)
lists MIT for the TinyStories models. The [training notes](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/readme.md)
and downloaded legacy binary agree on five layers, width 64, eight query
heads, four KV heads, vocabulary 512 and context 512. The header gives FFN
width 172 and a positive vocabulary size (tied output). The decoder supports
these shapes, adjacent RoPE pairs, bias-free SwiGLU and RMSNorm. Use the
matching custom tok512.bin. Keep third-party assets local.

## Alternatives

* A [GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
  subset could accept little-endian llama FP32 tensors and reject quantization.
  It provides named tensors and tokenizer metadata. Even this subset must bound
  variable strings, arrays, tensor descriptors, alignment and offsets. We would
  still need a converter for this source and tests for Q/K layout.
* A fixed binary can derive every tensor boundary from seven integers. It
  needs a separate vocabulary and loses general tooling support. It lets us
  check the complete layout before reading any weights.

## Decision and consequences

Use the fixed format below for v0.0. No GGUF support. Revisit GGUF before
adding other architectures or precision types. Re-export from the original
source for future versions. Readers reject unknown versions.

All fields are little-endian. The 64-byte header contains ASCII MNTI followed
by fifteen uint32 words in order. Version, architecture and dtype must each
equal 1 (tied decoder, IEEE binary32). Next come D, F, L, H, G, V, T (width,
FFN width, layers, query heads, KV heads, vocabulary, context), payload offset
64, payload byte count, two reserved zeros and CRC-32 (zlib) over bytes 0–59
followed by the payload. CRC detects accidents. Check SHA-256 separately for
provenance. Require positive dimensions, D divisible by H, even D/H and H
divisible by G. The initial reader limits D,F,L,V,T to 1024,4096,32,32768,512
and weights to 32 MiB. These are parser limits, not measurements.

Use the [legacy export order](https://github.com/karpathy/llama2.c/blob/master/export.py)
without the 28-byte source header or trailing cached RoPE tables. Let K = G × D/H.
Store V×D embeddings, then each group below across **all** layers in order,
then the final D normalization scales.

| Group | Shape per layer |
|---|---|
| Attention norm | D |
| Q, K, V, output | D×D, K×D, K×D, D×D |
| FFN norm | D |
| Gate, down, up | F×D, D×F, F×D |

No gaps, padding, trailing bytes or nonfinite values. Matrices are row-major
with four-byte alignment. All offsets after byte 64 are implicit. Use RoPE
base 10000 and epsilon 1e-5. The file contains no executable code.
