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

#endif
