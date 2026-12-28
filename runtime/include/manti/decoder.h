/* Portable full-prefix and incremental decoding with FP32 activations. */
#ifndef MANTI_DECODER_H
#define MANTI_DECODER_H

#include "manti/scalar.h"
#include <stdint.h>

/* Each residual branch has its own learned RMSNorm scale of length width. */
typedef struct {
    const float *attention_norm;
    MantiAttention attention;
    const float *ffn_norm;
    MantiSwiGLU ffn;
} MantiDecoderLayer;

/* Borrowed, finite weights. The embedding table doubles as the output head. */
typedef struct {
    size_t width, vocab_size, layer_count, context_limit;
    float epsilon;
    const float *embedding;  // vocab_size x width, row-major
    const float *final_norm; // width
    const MantiDecoderLayer *layers;
    int profile;  // MANTI_FP32, MANTI_INT8 or MANTI_INT4 for the tied table.
} MantiDecoder;

/* Required scratch in floats, or zero for invalid configuration or length. */
size_t manti_decoder_scratch_f32(const MantiDecoder *model, size_t tokens);

/*
 * Recompute a nonempty prefix from position zero. Row t of logits holds
 * vocab_size raw next-token scores after consuming ids[0] through ids[t].
 * Supply tokens IDs, correctly sized weights and disjoint writable buffers.
 * Both capacities count floats. Scratch can be reused without clearing.
 * Return 0 on success or -1 on invalid arguments or kernel failure.
 * Discard scratch contents and ignore logits on failure.
 */
int manti_decoder_forward_f32(float *logits, size_t logits_count,
                              const uint32_t *ids, size_t tokens,
                              const MantiDecoder *model, float *scratch,
                              size_t scratch_count);

/* One independent sequence per cache. The borrowed model and its weights
 * must remain alive and unchanged until free. Creation allocates the KV
 * planes and reusable workspace once. NULL indicates invalid size or OOM. */
typedef struct MantiCache MantiCache;
MantiCache *manti_cache_create(const MantiDecoder *model);
void manti_cache_free(MantiCache *cache);

/* Payload bytes exclude scratch and metadata. Return zero for NULL. */
size_t manti_cache_bytes(const MantiCache *cache);
size_t manti_cache_length(const MantiCache *cache);

/* Start a new prompt at position zero. Old storage is reused, not erased. */
void manti_cache_reset(MantiCache *cache);

/* Consume one ID and return one row of vocab_size logits in disjoint caller
 * storage. Return 0 on success or -1 on invalid arguments, kernel failure or
 * full context. On failure ignore logits. The committed prefix is unchanged.
 * At context_limit stop or explicitly reset. No eviction or wraparound. */
int manti_cache_step(MantiCache *cache, uint32_t id, float *logits, size_t logits_count);

#endif
