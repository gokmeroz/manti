/* Portable scalar operations for Mantı decoder inference. */
#ifndef MANTI_SCALAR_H
#define MANTI_SCALAR_H

#include <stddef.h>

/*
 * Compute output = weights * input with FP32 accumulation.
 * weights contains rows * cols floats in row-major order.
 * input contains cols floats. output contains rows floats and must not
 * overlap the inputs. The caller provides correctly sized buffers.
 */
void manti_matvec_f32(float *output, const float *weights, const float *input,
                     size_t rows, size_t cols);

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

#endif
