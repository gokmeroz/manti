/* Read seed, temperature, k, p and logits from argv. Print the first
 * distribution and 32 consecutive draws for the Python reference. */
#include "manti/sampling.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

/* Invalid requests must leave both the caller's ID and RNG intact. */
int main(int argc, char **argv)
{
    assert(argc >= 6);
    uint32_t state = (uint32_t)strtoul(argv[1], NULL, 10), initial = state;
    MantiSampling opt = {strtof(argv[2], NULL), strtoul(argv[3], NULL, 10),
                         strtof(argv[4], NULL)};
    size_t n = (size_t)argc - 5;
    float scores[64];
    MantiCandidate work[64];
    assert(n <= 64);
    for (size_t i = 0; i < n; ++i)
        scores[i] = strtof(argv[i + 5], NULL);

    uint32_t token = UINT32_MAX;
    assert(manti_sample_f32(&token, scores, 0, opt, &state, work, n) == -1);
    if (opt.temperature > 0)
        assert(manti_sample_f32(&token, scores, n, opt, &state, work, n - 1) == -1);
    assert(token == UINT32_MAX && state == initial);

    // Repeat with the same row to isolate RNG advancement from model drift.
    for (int step = 0; step < 32; ++step) {
        if (manti_sample_f32(&token, scores, n, opt, &state, work, n)) {
            assert(!step && token == UINT32_MAX && state == initial);
            puts("invalid");
            return 0;
        }
        if (!step) {
            double probabilities[64] = {0};
            if (opt.temperature == 0)
                probabilities[token] = 1;
            else
                for (size_t i = 0; i < n; ++i)
                    probabilities[work[i].id] = work[i].probability;
            for (size_t i = 0; i < n; ++i)
                printf("%.17g ", probabilities[i]);
            putchar('\n');
        }
        printf("%u ", (unsigned)token);
    }
    printf("\n%u\n", (unsigned)state);
    return 0;
}
