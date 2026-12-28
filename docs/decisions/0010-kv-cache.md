# ADR 0010 · Keep FP32 keys and values for one sequence

[Step 38](../step38.md) · 2026-12-28

## Context

The full decoder projects and scores every earlier position again for
each new token. Causal attention leaves those positions unchanged as
the sequence grows. On the [Step 36 PSP run](../step36.md), generation
already took seconds per token for short prompts.

## Decision

Keep the full forward pass and greedy generator as references. Add an
optional opaque [cache](../../runtime/include/manti/decoder.h) for one
sequence, tied to an immutable borrowed decoder. The caller creates it
once, feeds one ID per step, and frees it before releasing the model.
Independent sequences require separate caches. No model file changes.

For each layer, store two contiguous FP32 arrays with dimensions
`[context_limit, kv_heads, head_dim]`. Store keys after RoPE at the
absolute position and values without rotation. Adjacent query heads
share a KV head. The [scalar attention code](../../runtime/kernels/scalar/attention.c)
computes the new query and reads only rows through the current position.
The full and incremental paths share this arithmetic. Independent Python
fixture tests check both paths against a separate implementation.

The allocation contains metadata, KV arrays and reusable single-row
scratch. Check each layer's contribution and the combined byte count
before allocating. The caller supplies the output logits. The cache
length advances only after the final projection. A retry overwrites
any incomplete row. Reset sets length to zero and leaves the storage
allocated. It does not securely erase earlier inputs.

## Alternatives and consequences

Storing FP16 or quantized activations would save memory and require
separate numerical validation. FP32 preserves the existing arithmetic
for all three weight formats. Reserving the full context up front avoids
allocation during generation. Attention still reads a growing prefix.
A sliding window would discard context and change position semantics.
At capacity the caller must stop or explicitly reset and submit a fresh
prompt. There is no automatic eviction.
