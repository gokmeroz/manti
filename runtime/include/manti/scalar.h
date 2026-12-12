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

#endif
