#include "manti/scalar.h"

#include <math.h>

int manti_softmax_f32(float *output, const float *scores, size_t count)
{
    // Find the largest allowed score before writing anything. This also
    // lets the caller reuse the score buffer for the probabilities.
    float maximum = -INFINITY;
    for (size_t i = 0; i < count; ++i) {
        if (isnan(scores[i]) || scores[i] == INFINITY) {
            return -1;
        }
        if (scores[i] > maximum) {
            maximum = scores[i];
        }
    }

    // An empty or fully masked attention row has no valid choice.
    if (maximum == -INFINITY) {
        return -1;
    }

    // Shifting every score by the same amount preserves probability ratios.
    // The largest exponential is now exp(0) = 1, so none can overflow.
    // A masked score contributes exp(-infinity) = 0.
    double total = 0.0;
    for (size_t i = 0; i < count; ++i) {
        output[i] = expf(scores[i] - maximum);
        // Sum in double to keep small contributions in long rows.
        total += output[i];
    }

    // At least one term is 1. Reuse the reciprocal for every probability.
    float inverse_total = (float)(1.0 / total);
    for (size_t i = 0; i < count; ++i) {
        output[i] *= inverse_total;
    }
    return 0;
}
