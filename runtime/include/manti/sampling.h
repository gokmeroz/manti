/* Portable next-token sampling with caller-owned state and workspace. */
#ifndef MANTI_SAMPLING_H
#define MANTI_SAMPLING_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    float temperature;  // Finite, nonnegative. Zero selects greedy.
    size_t top_k;       // 0 disables the count limit. Otherwise at most n.
    float top_p;        // (0, 1], applied after top-k.
} MantiSampling;

typedef struct {
    double probability;
    uint32_t id;
} MantiCandidate;

/* Sample one finite row of n scores. Keep all buffers separate. For positive
 * temperatures provide n scratch entries and a seed (any uint32_t). On success
 * work holds descending candidates, discarded entries have zero probability,
 * and state advances once. Greedy ignores work and state. Return -1 on invalid
 * input without changing token or state. The caller stops at EOS or budget. */
int manti_sample_f32(uint32_t *token, const float *scores, size_t n,
                     MantiSampling options, uint32_t *state,
                     MantiCandidate *work, size_t capacity);

#endif
