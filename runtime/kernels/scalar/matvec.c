#include "manti/scalar.h"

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
