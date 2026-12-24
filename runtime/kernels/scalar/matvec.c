/* Scalar projections for FP32, row-scaled INT8 and blockwise INT4 weight matrices. */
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

/* One row occupies ceil(cols / 32) complete blocks. Check the combined
 * scale and code span before pointer arithmetic, even for borrowed views. */
static size_t blocks_per_row(size_t rows, size_t cols)
{
    if (!rows || !cols || cols > SIZE_MAX / sizeof(float))
        return 0;
    size_t blocks = 1 + (cols - 1) / MANTI_BLOCK;
    return rows <= SIZE_MAX / (sizeof(float) + MANTI_PACKED) / blocks ? blocks : 0;
}

/* The scale array covers the entire matrix. Each row restarts on a block
 * boundary, even when its final block contains only one real coordinate. */
int manti_embedding_i4(float *output, const float *matrix, size_t rows,
                       size_t cols, size_t id)
{
    size_t blocks = blocks_per_row(rows, cols);
    if (!output || !matrix || !blocks || id >= rows)
        return -1;
    const unsigned char *codes = (const unsigned char *)(matrix + rows * blocks);
    codes += id * blocks * MANTI_PACKED;
    for (size_t c = 0; c < cols; ++c)
        output[c] = matrix[id * blocks + c / MANTI_BLOCK] * manti_code_i4(codes, c);
    return 0;
}

/* Use validated blocks directly. Apply the scale before multiplying by
 * the activation to match the dense FP32 accumulation order. */
static int matvec_i4(float *output, const float *matrix, const float *input,
                     size_t rows, size_t cols)
{
    size_t blocks = blocks_per_row(rows, cols);
    if (!blocks)
        return -1;
    const unsigned char *codes = (const unsigned char *)(matrix + rows * blocks);
    for (size_t r = 0; r < rows; ++r) {
        float sum = 0;
        for (size_t c = 0; c < cols; ++c) {
            float weight = matrix[r * blocks + c / MANTI_BLOCK] * manti_code_i4(codes, c);
            sum += weight * input[c];
        }
        output[r] = sum;
        codes += blocks * MANTI_PACKED;
    }
    return 0;
}

/* Dispatch once per projection without expanding a matrix into scratch. */
int manti_project(float *output, const float *matrix, const float *input,
                  size_t rows, size_t cols, int profile)
{
    // Check the prefix length before deriving a pointer to the codes.
    if (!output || !matrix || !input || !rows || !cols ||
        rows > SIZE_MAX / sizeof(float) || cols > SIZE_MAX / sizeof(float) ||
        rows > SIZE_MAX / cols)
        return -1;
    if (profile == MANTI_INT4)
        return matvec_i4(output, matrix, input, rows, cols);
    if (profile == MANTI_INT8) {
        if (rows * cols > SIZE_MAX - rows * sizeof(float))
            return -1;
        const int8_t *codes = (const int8_t *)(matrix + rows);
        return manti_matvec_i8(output, codes, matrix, input, rows, cols);
    }
    if (profile != MANTI_FP32 || rows * cols > SIZE_MAX / sizeof(float))
        return -1;
    manti_matvec_f32(output, matrix, input, rows, cols);
    return 0;
}
