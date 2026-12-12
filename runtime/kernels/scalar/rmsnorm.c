#include "manti/scalar.h"

#include <math.h>

void manti_rmsnorm_f32(float *output, const float *weights, const float *input,
                      size_t width, float epsilon)
{
    // Squaring makes positive and negative coordinates contribute equally.
    float sum_squares = 0.0f;
    for (size_t i = 0; i < width; ++i) {
        sum_squares += input[i] * input[i];
    }

    // Epsilon keeps the denominator positive even for an all-zero vector.
    // Every coordinate shares this divisor, so compute its reciprocal once.
    float mean_square = sum_squares / (float)width;
    float inverse_rms = 1.0f / sqrtf(mean_square + epsilon);

    // The first pass has read the whole vector, so we can overwrite input
    // here if the caller wants to reuse its buffer. Each weight scales only
    // its own coordinate after normalization.
    for (size_t i = 0; i < width; ++i) {
        output[i] = (input[i] * inverse_rms) * weights[i];
    }
}
