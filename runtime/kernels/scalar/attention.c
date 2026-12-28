/* Portable causal grouped-query attention for one normalized sequence. */
#include "../../src/attention_row.h"

#include <math.h>
#include <stdint.h>

/* Check element counts against the byte limit before multiplying on 32-bit hosts. */
size_t manti_attention_scratch_f32(const MantiAttention *layer, size_t tokens)
{
    if (!layer || !layer->width || !layer->query_heads || !layer->kv_heads ||
        layer->width % layer->query_heads || layer->query_heads % layer->kv_heads ||
        !isfinite(layer->rope_base) || layer->rope_base < 1.0f) {
        return 0;
    }

    // RoPE needs complete pairs. The largest matrix is width by width.
    size_t dim = layer->width / layer->query_heads;
    size_t limit = SIZE_MAX / sizeof(float);
    if (dim % 2 || layer->width > limit / layer->width ||
        !tokens || tokens > limit / layer->width) {
        return 0;
    }

    // Keep one query and one combined output, plus K, V and one score per token.
    // KV width cannot exceed model width because each group has at least one query.
    size_t fixed = 2 * layer->width;
    size_t per_token = 2 * layer->kv_heads * dim + 1;
    if (tokens > (limit - fixed) / per_token) {
        return 0;
    }
    return fixed + tokens * per_token;
}

/* Mix one head's visible values. Adjacent tokens are kv_width floats apart
 * because all KV heads for a token are stored together. */
static int attend_head(float *result, const float *query, const float *keys,
                       const float *values, size_t visible, size_t kv_width,
                       size_t dim, float *scores)
{
    // Scale by the head width, not the full embedding width.
    float scale = 1.0f / sqrtf((float)dim);
    for (size_t t = 0; t < visible; ++t) {
        const float *key = keys + t * kv_width;
        float dot = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            dot += query[i] * key[i];
        }
        scores[t] = dot * scale;
    }

    // Reuse the scores as probabilities. Future positions never enter the sum.
    if (manti_softmax_f32(scores, scores, visible) != 0) {
        return -1;
    }

    // Each probability weights the entire value vector at that token.
    for (size_t i = 0; i < dim; ++i) {
        result[i] = 0.0f;
    }
    for (size_t t = 0; t < visible; ++t) {
        const float *value = values + t * kv_width;
        for (size_t i = 0; i < dim; ++i) {
            result[i] += scores[t] * value[i];
        }
    }
    return 0;
}

/* Project one normalized row at its absolute position. Both paths use the
 * same arithmetic and apply RoPE exactly once to each stored key. */
int manti_attention_row(float *output, const float *row, size_t pos,
                        const MantiAttention *layer, float *keys, float *values,
                        float *work)
{
    size_t width = layer->width;
    size_t dim = width / layer->query_heads;
    size_t kv_width = layer->kv_heads * dim;
    size_t group_size = layer->query_heads / layer->kv_heads;
    float *query = work;
    float *combined = query + width;
    float *scores = combined + width;

    // Project this token once. Keep its rotated key and unrotated value
    // available for later positions in the same forward pass.
    float *key = keys + pos * kv_width;
    if (manti_project(query, layer->wq, row, width, width, layer->profile) ||
        manti_project(key, layer->wk, row, kv_width, width, layer->profile) ||
        manti_project(values + pos * kv_width, layer->wv, row,
                      kv_width, width, layer->profile))
        return -1;
    if (manti_rope_f32(query, width, dim, pos, layer->rope_base) ||
        manti_rope_f32(key, kv_width, dim, pos, layer->rope_base)) {
        return -1;
    }

    // Consecutive query heads share a KV head but compute separate scores.
    // Passing pos + 1 includes the current token and excludes future tokens.
    for (size_t h = 0; h < layer->query_heads; ++h) {
        size_t offset = (h / group_size) * dim;
        if (attend_head(combined + h * dim, query + h * dim, keys + offset,
                        values + offset, pos + 1, kv_width, dim, scores)) {
            return -1;
        }
    }

    // Head outputs already occupy consecutive slices of combined.
    if (manti_project(output, layer->wo, combined,
                      width, width, layer->profile))
        return -1;
    return 0;
}

/* Process tokens in order so each row sees only its prefix. The caller owns
 * the workspace, allowing the decoder to reuse it across layers. */
int manti_attention_f32(float *output, const float *input, size_t tokens,
                        const MantiAttention *layer, float *scratch,
                        size_t scratch_count)
{
    size_t required = manti_attention_scratch_f32(layer, tokens);
    if (!required || !input || !output || !scratch || scratch_count < required ||
        !layer->wq || !layer->wk || !layer->wv || !layer->wo) {
        return -1;
    }

    // Full recomputation uses temporary KV planes after the row workspace.
    size_t width = layer->width;
    size_t kv_width = layer->kv_heads * (width / layer->query_heads);
    float *keys = scratch + 2 * width + tokens;
    float *values = keys + tokens * kv_width;
    for (size_t pos = 0; pos < tokens; ++pos) {
        if (manti_attention_row(output + pos * width, input + pos * width, pos,
                                layer, keys, values, scratch))
            return -1;
    }
    return 0;
}
