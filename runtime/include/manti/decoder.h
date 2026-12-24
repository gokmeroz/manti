/* Portable full-prefix decoder with FP32 activations interface for offline inference. */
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

#endif
