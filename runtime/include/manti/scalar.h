/* Portable scalar operations for Mantı decoder inference. */
#ifndef MANTI_SCALAR_H
#define MANTI_SCALAR_H

#include <stddef.h>
#include <stdint.h>

/*
 * Compute output = weights * input with FP32 accumulation.
 * weights contains rows * cols floats in row-major order.
 * input contains cols floats. output contains rows floats and must not
 * overlap the inputs. The caller provides correctly sized buffers.
 */
void manti_matvec_f32(float *output, const float *weights, const float *input,
                     size_t rows, size_t cols);

/*
 * Project cols FP32 inputs onto rows outputs using a row-major matrix of
 * rows * cols signed bytes. Each row has one finite, positive FP32 scale.
 * Reconstruct each weight as scales[row] * q, then multiply and accumulate
 * left to right in FP32. All int8_t values are supported.
 *
 * The caller supplies sufficient storage, keeps output separate from all
 * inputs and ensures the arithmetic stays in FP32 range. Return 0 on success
 * or -1 before writing for null pointers, zero dimensions, byte counts that
 * overflow size_t or invalid scales.
 */
int manti_matvec_i8(float *output, const int8_t *weights, const float *scales,
                    const float *input, size_t rows, size_t cols);

/*
 * Normalize one token's hidden vector, then apply one learned scale per
 * coordinate. All buffers hold width floats. The caller supplies width > 0
 * and finite epsilon > 0. Output may equal input for in-place normalization.
 * Otherwise output must be separate from input, and always from weights.
 */
void manti_rmsnorm_f32(float *output, const float *weights, const float *input,
                      size_t width, float epsilon);

/*
 * Convert count scores into probabilities. Negative infinity masks a score.
 * Buffers hold count floats and may be identical or completely disjoint.
 * Return 0 on success, or -1 without writing output for an empty or fully
 * masked row, NaN, or positive infinity.
 */
int manti_softmax_f32(float *output, const float *scores, size_t count);

/*
 * Rotate adjacent pairs in one token's query or key buffer in place.
 * count is the number of floats across all contiguous heads. Each head
 * has head_dim coordinates. position is zero-based. Use the model's
 * frequency base (10000 for the tiny fixture).
 * Return 0 on success or -1 before writing for a null buffer, empty or
 * incomplete heads, zero or odd head_dim, or a nonfinite base or base < 1.
 */
int manti_rope_f32(float *vectors, size_t count, size_t head_dim,
                   size_t position, float base);

/* Runtime profiles retain zero for dense, zero-initialized model views. */
enum { MANTI_FP32, MANTI_INT8, MANTI_INT4 };
enum { MANTI_BLOCK = 32, MANTI_PACKED = MANTI_BLOCK / 2 };

/* Decode one two's complement nibble without signed right shifts. */
static inline int manti_code_i4(const unsigned char *codes, size_t index)
{
    int nibble = (codes[index / 2] >> (4 * (index % 2))) & 15;
    return nibble < 8 ? nibble : nibble - 16;
}

/* Expand only one embedding from a validated ADR 0003 matrix. The caller
 * supplies cols output floats disjoint from the matrix. Reject invalid
 * dimensions, pointers and row indices before writing. */
int manti_embedding_i4(float *output, const float *matrix, size_t rows,
                       size_t cols, size_t id);

/* Matrix points to dense weights or the leading FP32 scales in ADR 0002/0003.
 * Caller supplies validated storage (including codes, padding and scales)
 * and disjoint output. Return -1 for invalid dimensions or unknown profile. */
int manti_project(float *output, const float *matrix, const float *input,
                  size_t rows, size_t cols, int profile);

/* One layer's row-major projections. D = width, K = kv_heads * (D/query_heads). */
typedef struct {
    size_t width, query_heads, kv_heads;
    float rope_base;
    const float *wq;  // D x D
    const float *wk;  // K x D
    const float *wv;  // K x D
    const float *wo;  // D x D
    int profile;  // All four projections use the same storage profile.
} MantiAttention;

/* Required scratch capacity in floats, or zero for invalid shapes or overflow. */
size_t manti_attention_scratch_f32(const MantiAttention *layer, size_t tokens);

/*
 * Causal self-attention over a complete prefix starting at position zero.
 * Input is already normalized. Input and output each hold tokens x D floats.
 * The caller supplies correctly sized matrices and disjoint writable buffers.
 * Returns 0 on success or -1 on invalid arguments or softmax failure.
 * Discard partial output on failure. Scratch is reusable between calls.
 */
int manti_attention_f32(float *output, const float *input, size_t tokens,
                        const MantiAttention *layer, float *scratch,
                        size_t scratch_count);

/* Bias-free row-major projections for one SwiGLU feed-forward layer. */
typedef struct {
    size_t width, intermediate;
    const float *w_gate;  // intermediate x width
    const float *w_up;    // intermediate x width
    const float *w_down;  // width x intermediate
    int profile;  // Applies to gate, up and down.
} MantiSwiGLU;

/* Return the required number of scratch floats, or zero for invalid dimensions. */
size_t manti_swiglu_scratch_f32(const MantiSwiGLU *layer);

/*
 * Process one normalized token. Input and output hold width floats each.
 * The caller supplies correctly sized matrices and disjoint writable buffers.
 * Return 0 on success or -1 before writing for missing pointers, invalid
 * dimensions, or insufficient scratch space. All counts are in floats.
 */
int manti_swiglu_f32(float *output, const float *input, const MantiSwiGLU *layer,
                     float *scratch, size_t scratch_count);

/*
 * Copy one token's embedding into a writable hidden vector of width floats.
 * The caller supplies a row-major vocab_size x width table and a separate
 * output buffer. Return 0 on success or -1 without writing for a null
 * pointer, empty or oversized table, or token ID outside the vocabulary.
 */
int manti_embedding_f32(float *output, const float *table, size_t vocab_size,
                        size_t width, size_t token_id);

/*
 * Add one attention or SwiGLU update to the unnormalized hidden vector.
 * The caller supplies two non-overlapping buffers of width floats each.
 * Return 0 on success or -1 before writing for a null pointer, zero width,
 * or a vector whose byte size cannot be represented by size_t.
 */
int manti_residual_add_f32(float *hidden, const float *update, size_t width);

#endif
