/* Apply rotary position embeddings to one token's query or key heads. */
#include "manti/scalar.h"

#include <math.h>

/* Rotate complete heads in place. Reject invalid layouts before any writes. */
int manti_rope_f32(float *vectors, size_t count, size_t head_dim,
                   size_t position, float base)
{
    // Each head must end on a pair boundary. Check head_dim before division.
    if (!vectors || count == 0 || head_dim == 0 || head_dim % 2 != 0 ||
        count % head_dim != 0 || !isfinite(base) || base < 1.0f) {
        return -1;
    }

    // Pair i starts at coordinate 2*i. The frequency depends on that
    // coordinate within a head, so all heads can reuse the same rotation.
    for (size_t coord = 0; coord < head_dim; coord += 2) {
        float frequency = powf(base, -(float)coord / (float)head_dim);
        float angle = (float)position * frequency;  // radians
        float cosine = cosf(angle);
        float sine = sinf(angle);

        // Both new coordinates depend on both original values. Read them
        // first so writing the rotated x cannot affect the calculation of y.
        for (size_t head = 0; head < count; head += head_dim) {
            float *pair = vectors + head + coord;
            float x = pair[0];
            float y = pair[1];
            pair[0] = x * cosine - y * sine;
            pair[1] = x * sine + y * cosine;
        }
    }
    return 0;
}
