# ADR 0006 · Use a full-prefix PyTorch decoder for Mantı v0.1

Accepted for the Step 31 desktop reference on 2026-12-26.

## Context

The frozen tokenizer has 4,096 pieces. The scalar runtime already handles
pre-normalized residual blocks, adjacent-pair RoPE and tied embeddings.
The first model needs a differentiable version that we can compare with
the same independent arithmetic tests.

## Decision

Use the [small prototype](../../training/configs/manti-v0.1.json) from
AGENTS.md with 256 positions, the upper end of its initial range. Each
group of three query heads shares a key and value head. Use PyTorch's
causal scaled dot-product attention, RMSNorm with epsilon 0.00001 and
SwiGLU. Rotate adjacent Q and K coordinates with base 10,000. Tie the
output projection to the input table. Omit biases and dropout.

## Alternatives and consequences

- A 128-token window would cut more stories. Even at 256, only 45.4% of
  framed validation stories fit. Step 32 needs an explicit packing policy.
- A standard Transformers model could simplify distribution. A small local
  implementation makes the C tensor layout explicit and needs only PyTorch.
  A reader that rotates split halves needs a per-head permutation of Q and
  K projection rows. Step 35 must verify any conversion before publication.
- Full-prefix evaluation keeps the reference simple for training and
  comparison. Incremental decoding and cache parity remain Step 38.

The [CPU checks](../step31.md) establish shape and arithmetic behavior.
Model quality and PSP resource use remain unmeasured.
