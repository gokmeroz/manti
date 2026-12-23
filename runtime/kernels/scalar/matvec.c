/* Scalar projections for dense FP32 and row-scaled INT8 weight matrices. */
#include "manti/scalar.h"

#include <math.h>

/* Each output is the dot product of one contiguous row with the input. */
void manti_matvec_f32(float *output, const float *weights, const float *input,
                     size_t rows, size_t cols)
{
    for (size_t row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (size_t col = 0; col < cols; ++col) {
            sum += weights[row * cols + col] * input[col];
        }
        output[row] = sum;
    }
}

/* Keep the matrix compressed throughout inference. Only the weight for
 * the current multiply needs to exist as a float. */
int manti_matvec_i8(float *output, const int8_t *weights, const float *scales,
                    const float *input, size_t rows, size_t cols)
{
    if (!output || !weights || !scales || !input || !rows || !cols) {
        return -1;
    }

    // On the 32-bit PSP even valid individual dimensions can overflow when
    // multiplied. Each weight takes one byte. Scales and output share a length.
    if (rows > SIZE_MAX / cols || rows > SIZE_MAX / sizeof(float) ||
        cols > SIZE_MAX / sizeof(float)) {
        return -1;
    }

    // Check every scale first so a bad final row leaves all outputs intact.
    for (size_t r = 0; r < rows; ++r) {
        if (!isfinite(scales[r]) || scales[r] <= 0.0f) {
            return -1;
        }
    }

    for (size_t r = 0; r < rows; ++r) {
        const int8_t *row = weights + r * cols;
        const float scale = scales[r];
        float sum = 0.0f;

        // Applying the scale after the dot product would round differently
        // from manti_matvec_f32 operating on reconstructed weights.
        for (size_t c = 0; c < cols; ++c) {
            const float weight = scale * (float)row[c];
            sum += weight * input[c];
        }
        output[r] = sum;
    }
    return 0;
}

/* Dispatch once per projection. The scale prefix lets both paths borrow
 * the model allocation without expanding an entire matrix into scratch. */
int manti_project(float *output, const float *matrix, const float *input,
                  size_t rows, size_t cols, int int8)
{
    // Check the prefix length before deriving a pointer to the codes.
    if (!output || !matrix || !input || !rows || !cols ||
        rows > SIZE_MAX / sizeof(float) || cols > SIZE_MAX / sizeof(float) ||
        rows > SIZE_MAX / cols)
        return -1;
    if (int8) {
        if (rows * cols > SIZE_MAX - rows * sizeof(float))
            return -1;
        const int8_t *codes = (const int8_t *)(matrix + rows);
        return manti_matvec_i8(output, codes, matrix, input, rows, cols);
    }
    if (rows * cols > SIZE_MAX / sizeof(float))
        return -1;
    manti_matvec_f32(output, matrix, input, rows, cols);
    return 0;
}
