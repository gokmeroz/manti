/* Assemble the scalar kernels into a pre-normalized causal decoder. */
#include "manti/decoder.h"

#include "attention_row.h"
#include <math.h>
#include <stdlib.h>

/* Check all products against the byte limit before forming offsets on PSP. */
size_t manti_decoder_scratch_f32(const MantiDecoder *model, size_t tokens)
{
    const size_t limit = SIZE_MAX / sizeof(float);
    if (!model || !model->embedding || !model->final_norm || !model->layers ||
        !model->layer_count || model->layer_count > SIZE_MAX / sizeof(MantiDecoderLayer) ||
        !isfinite(model->epsilon) || model->epsilon <= 0.0f ||
        !tokens || tokens > model->context_limit || !model->width ||
        !model->vocab_size || model->vocab_size > limit / model->width ||
        tokens > limit / model->vocab_size || tokens > limit / 3 / model->width) {
        return 0;
    }

    // Attention and SwiGLU run sequentially, so one workspace fits every layer.
    size_t workspace = 0;
    for (size_t i = 0; i < model->layer_count; ++i) {
        const MantiDecoderLayer *layer = &model->layers[i];
        const MantiAttention *a = &layer->attention;
        const MantiSwiGLU *f = &layer->ffn;
        size_t attention = manti_attention_scratch_f32(a, tokens);
        size_t ffn = manti_swiglu_scratch_f32(f);
        if (!layer->attention_norm || !layer->ffn_norm ||
            a->width != model->width || f->width != model->width ||
            !a->wq || !a->wk || !a->wv || !a->wo ||
            !f->w_gate || !f->w_up || !f->w_down || !attention || !ffn) {
            return 0;
        }
        if (attention > workspace) {
            workspace = attention;
        }
        if (ffn > workspace) {
            workspace = ffn;
        }
    }

    // Preserve the residual stream alongside normalized inputs and updates.
    size_t buffers = 3 * tokens * model->width;
    return workspace > limit - buffers ? 0 : buffers + workspace;
}

/* The flexible array holds all layer KV planes, then one reusable row workspace. */
struct MantiCache {
    const MantiDecoder *model;
    size_t length, kv_count, work_count;
    float data[];
};

/* The model has already passed attention shape checks. Each KV head stores
 * one vector, independent of the number of query heads sharing it. */
static size_t kv_width(const MantiAttention *a)
{
    return a->kv_heads * (a->width / a->query_heads);
}

/* Validate the model once, then check the combined allocation in floats
 * before converting to bytes. Layers may have different KV widths. */
MantiCache *manti_cache_create(const MantiDecoder *model)
{
    if (!manti_decoder_scratch_f32(model, 1))
        return NULL;
    size_t limit = (SIZE_MAX - sizeof(MantiCache)) / sizeof(float);
    size_t width = model->width, context = model->context_limit;
    if (context > limit - 2 * width)
        return NULL;

    // One query, combined output and score per visible position. SwiGLU
    // reuses that space after attention, as in the full-prefix decoder.
    size_t work = 2 * width + context;
    size_t kv = 0;
    for (size_t i = 0; i < model->layer_count; ++i) {
        const MantiDecoderLayer *layer = &model->layers[i];
        size_t stride = 2 * kv_width(&layer->attention);
        if (context > (limit - kv) / stride)
            return NULL;
        kv += context * stride;
        size_t ffn = manti_swiglu_scratch_f32(&layer->ffn);
        if (ffn > work)
            work = ffn;
    }
    // Include hidden, normalized and update vectors outside kernel space.
    if (work > limit - kv || 3 * width > limit - kv - work)
        return NULL;
    work += 3 * width;
    MantiCache *cache = malloc(sizeof *cache + (kv + work) * sizeof(float));
    if (cache) {
        cache->model = model;
        cache->length = 0;
        cache->kv_count = kv;
        cache->work_count = work;
    }
    return cache;
}

/* Report persistent keys and values separately from the decoder workspace. */
size_t manti_cache_bytes(const MantiCache *cache)
{
    return cache ? cache->kv_count * sizeof(float) : 0;
}

/* Only fully processed positions count toward the prefix. */
size_t manti_cache_length(const MantiCache *cache)
{
    return cache ? cache->length : 0;
}

/* Every new row overwrites both planes before reading its visible prefix. */
void manti_cache_reset(MantiCache *cache)
{
    if (cache)
        cache->length = 0;
}

/* The model remains owned by the caller. */
void manti_cache_free(MantiCache *cache)
{
    free(cache);
}

/* Share embedding, normalization, residuals, FFN and scoring. The cached
 * path processes exactly one row, with the absolute position supplied by
 * the cache. Both callers validate the layout and capacities first. */
static int forward(float *logits, const uint32_t *ids, size_t tokens,
                   const MantiDecoder *model, float *scratch, size_t required,
                   MantiCache *cache)
{
    float *keys = cache ? cache->data : NULL;
    // Split the caller's scratch into three sequence buffers and kernel space.
    const size_t width = model->width;
    const size_t span = tokens * width;
    float *hidden = scratch;
    float *normalized = hidden + span;
    float *update = normalized + span;
    float *work = update + span;
    size_t available = required - 3 * span;

    // Copy each embedding so residual additions leave the tied weights intact.
    for (size_t t = 0; t < tokens; ++t) {
        if (model->profile == MANTI_INT4) {
            if (manti_embedding_i4(hidden + t * width, model->embedding,
                                   model->vocab_size, width, ids[t]))
                return -1;
        } else if (model->profile == MANTI_INT8) {
            // Only expand the selected row. The output head shares this table.
            size_t id = ids[t];
            if (id >= model->vocab_size)
                return -1;
            const int8_t *codes = (const int8_t *)(model->embedding + model->vocab_size);
            for (size_t c = 0; c < width; ++c)
                hidden[t * width + c] = model->embedding[id] * codes[id * width + c];
        } else if (model->profile != MANTI_FP32 ||
                   manti_embedding_f32(hidden + t * width, model->embedding,
                                model->vocab_size, width, ids[t]) != 0) {
            return -1;
        }
    }

    for (size_t i = 0; i < model->layer_count; ++i) {
        const MantiDecoderLayer *layer = &model->layers[i];
        // Attention reads normalized rows across the prefix and masks the future.
        for (size_t p = 0; p < span; p += width) {
            manti_rmsnorm_f32(normalized + p, layer->attention_norm,
                              hidden + p, width, model->epsilon);
        }
        if (cache) {
            // Each layer owns two contiguous [context, kv_width] planes.
            size_t plane = model->context_limit * kv_width(&layer->attention);
            if (manti_attention_row(update, normalized, cache->length,
                                    &layer->attention, keys, keys + plane, work))
                return -1;
            keys += 2 * plane;
        } else if (manti_attention_f32(update, normalized, tokens, &layer->attention,
                                       work, available) != 0) {
            return -1;
        }

        // Add attention first. Then each token can reuse its own row for SwiGLU.
        for (size_t p = 0; p < span; p += width) {
            if (manti_residual_add_f32(hidden + p, update + p, width) != 0) {
                return -1;
            }
            manti_rmsnorm_f32(normalized + p, layer->ffn_norm,
                              hidden + p, width, model->epsilon);
            if (manti_swiglu_f32(update + p, normalized + p, &layer->ffn,
                                 work, available) != 0 ||
                manti_residual_add_f32(hidden + p, update + p, width) != 0) {
                return -1;
            }
        }
    }

    // Score every vocabulary row with the same table used for input lookup.
    for (size_t t = 0; t < tokens; ++t) {
        manti_rmsnorm_f32(normalized, model->final_norm, hidden + t * width,
                          width, model->epsilon);
        if (manti_project(logits + t * model->vocab_size, model->embedding,
                          normalized, model->vocab_size, width, model->profile))
            return -1;
    }
    return 0;
}

/* Run a whole prompt without allocating memory or retaining state across calls. */
int manti_decoder_forward_f32(float *logits, size_t logits_count,
                              const uint32_t *ids, size_t tokens,
                              const MantiDecoder *model, float *scratch,
                              size_t scratch_count)
{
    size_t required = manti_decoder_scratch_f32(model, tokens);
    if (!required || !ids || !logits || !scratch || scratch_count < required ||
        logits_count < tokens * model->vocab_size) {
        return -1;
    }

    return forward(logits, ids, tokens, model, scratch, required, NULL);
}

/* Commit only after the final projection. On failure a retry will overwrite
 * every partially written row at this position before it can be observed. */
int manti_cache_step(MantiCache *cache, uint32_t id, float *logits, size_t logits_count)
{
    if (!cache || !logits || logits_count < cache->model->vocab_size ||
        id >= cache->model->vocab_size || cache->length >= cache->model->context_limit)
        return -1;
    if (forward(logits, &id, 1, cache->model, cache->data + cache->kv_count,
                cache->work_count, cache))
        return -1;
    ++cache->length;
    return 0;
}
