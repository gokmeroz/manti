/* Assemble the scalar kernels into a pre-normalized causal decoder. */
#include "manti/decoder.h"

#include <math.h>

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
        if (manti_attention_f32(update, normalized, tokens, &layer->attention,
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
