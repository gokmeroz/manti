/* Filter one decoder row and draw from its normalized distribution. */
#include "manti/sampling.h"
#include "manti/greedy.h"
#include <math.h>
#include <stdlib.h>

/* Mulberry32 uses unsigned wraparound and logical shifts. The increment
 * also moves a zero seed away from zero. Convert to [0, 1) exactly. */
static double uniform32(uint32_t *state)
{
    uint32_t z = (*state += 0x6d2b79f5u);
    z = (z ^ (z >> 15)) * (z | 1u);
    z ^= z + (z ^ (z >> 7)) * (z | 61u);
    return (z ^ (z >> 14)) * 0x1p-32;
}

/* Sort logits before exponentiation. Break ties by ID even at a cutoff. */
static int ranked(const void *a, const void *b)
{
    const MantiCandidate *x = a, *y = b;
    if (x->probability != y->probability)
        return x->probability > y->probability ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

/* Validate the entire row before drawing. A rejected call is safe to retry. */
int manti_sample_f32(uint32_t *token, const float *scores, size_t n,
                     MantiSampling options, uint32_t *state,
                     MantiCandidate *work, size_t capacity)
{
    if (!isfinite(options.temperature) || options.temperature < 0 ||
        options.top_k > n || !(options.top_p > 0 && options.top_p <= 1))
        return -1;
    if (options.temperature == 0)
        return manti_argmax_f32(token, scores, n);
    if (!token || !scores || !state || !work || capacity < n || !n ||
        n > SIZE_MAX / sizeof *work || n - 1 > UINT32_MAX)
        return -1;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(scores[i]))
            return -1;
        work[i] = (MantiCandidate){scores[i], (uint32_t)i};
    }
    qsort(work, n, sizeof *work, ranked);

    // Subtract in double before scaling so even opposite FP32 extremes
    // cannot overflow. The highest weight is always exactly one.
    size_t k = options.top_k ? options.top_k : n;
    double peak = work[0].probability, total = 0;
    for (size_t i = 0; i < k; ++i) {
        work[i].probability = exp((work[i].probability - peak) / options.temperature);
        total += work[i].probability;
    }

    // Include the token crossing the threshold. At p=1, retain even tiny
    // weights lost to rounding when summing the full distribution.
    size_t keep = 0;
    double mass = 0;
    do {
        mass += work[keep++].probability;
    } while (keep < k && (options.top_p == 1 || mass < total * options.top_p));
    for (size_t i = keep; i < n; ++i)
        work[i].probability = 0;

    // Normalize the entire retained prefix for inspection. A rounding gap
    // at the end of the CDF goes to the last positive candidate.
    double draw = uniform32(state), cumulative = 0;
    for (size_t i = 0; i < keep; ++i) {
        work[i].probability /= mass;
        if (cumulative <= draw && work[i].probability > 0)
            *token = work[i].id;
        cumulative += work[i].probability;
    }
    return 0;
}
