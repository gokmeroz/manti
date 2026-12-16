/* Update the decoder's residual stream after attention or SwiGLU. */
#include "manti/scalar.h"

#include <stdint.h>

/* Add one sublayer's output in place. The caller keeps the original hidden
 * vector separate from the normalized input used to compute the update. */
int manti_residual_add_f32(float *hidden, const float *update, size_t width)
{
    // Reject invalid arguments before changing any part of the hidden vector.
    if (!hidden || !update || !width || width > SIZE_MAX / sizeof(float)) {
        return -1;
    }

    // Each sum depends only on its own coordinate. Reusing hidden avoids
    // allocating another vector and leaves the separate update buffer intact.
    for (size_t i = 0; i < width; ++i) {
        hidden[i] += update[i];
    }
    return 0;
}
