/* Portable, allocation-free SwiGLU feed-forward pass for one token. */
#include "manti/scalar.h"

#include <math.h>
#include <stdint.h>

/* Compute x * sigmoid(x). Keep the exponent nonpositive on both branches
 * so a large negative gate cannot overflow expf(-x). */
static float silu(float x)
{
    if (x >= 0.0f) {
        return x / (1.0f + expf(-x));
    }

    // Multiply the numerator and denominator by exp(x) for negative x.
    float e = expf(x);
    return (x * e) / (1.0f + e);
}

/* Check byte limits before multiplying dimensions, including on 32-bit PSP.
 * All three matrices contain width * intermediate elements each. */
size_t manti_swiglu_scratch_f32(const MantiSwiGLU *layer)
{
    size_t limit = SIZE_MAX / sizeof(float);
    if (!layer || !layer->width || !layer->intermediate ||
        layer->intermediate > limit / 2 ||
        layer->width > limit / layer->intermediate) {
        return 0;
    }
    return 2 * layer->intermediate;
}

/* Validate the workspace before either projection writes to it. The caller
 * can reuse this workspace for the next token or layer after we return. */
int manti_swiglu_f32(float *output, const float *input, const MantiSwiGLU *layer,
                     float *scratch, size_t scratch_count)
{
    size_t required = manti_swiglu_scratch_f32(layer);
    if (!required || !input || !output || !scratch || scratch_count < required ||
        !layer->w_gate || !layer->w_up || !layer->w_down) {
        return -1;
    }

    // Project the same input twice using different learned weights.
    // The first half holds gates, the second holds intermediate features.
    size_t width = layer->width;
    size_t intermediate = layer->intermediate;
    float *gate = scratch;
    float *up = scratch + intermediate;
    if (manti_project(gate, layer->w_gate, input, intermediate, width, layer->profile) ||
        manti_project(up, layer->w_up, input, intermediate, width, layer->profile))
        return -1;

    // Each activated gate scales its matching feature. Reuse the gate
    // buffer because the original projection is no longer needed.
    for (size_t i = 0; i < intermediate; ++i) {
        gate[i] = silu(gate[i]) * up[i];
    }

    // Combine the gated features back into the decoder's hidden width.
    return manti_project(output, layer->w_down, gate, width, intermediate, layer->profile);
}
