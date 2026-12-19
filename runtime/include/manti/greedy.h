/* Deterministic, offline next-token selection for the portable FP32 decoder. */
#ifndef MANTI_GREEDY_H
#define MANTI_GREEDY_H

#include "manti/decoder.h"

/* A successful stop tells the caller why generation ended. */
typedef enum {
    MANTI_GREEDY_ERROR = -1,
    MANTI_GREEDY_BUDGET = 0,
    MANTI_GREEDY_EOS = 1,
    MANTI_GREEDY_CONTEXT = 2
} MantiGreedyStop;

/* Pick the lowest ID with the highest finite score. Return 0 on success.
 * Reject empty rows, nonfinite scores or invalid pointers with -1 and
 * leave the caller's token unchanged. */
int manti_argmax_f32(uint32_t *token, const float *scores, size_t vocab_size);

/* Scratch in floats for the largest prefix to evaluate, or 0 on error.
 * Passing model->context_limit covers every prompt that fits the model. */
size_t manti_greedy_scratch_f32(const MantiDecoder *model, size_t max_prefix);

/*
 * Temperature zero. Start with *length prompt IDs in ids and append up to
 * max_new_tokens in place. Reserve min(context_limit, prompt + budget) IDs.
 * Keep ids, length, scratch and weights separate. Scratch counts floats.
 *
 * EOS is a valid vocabulary ID. A trailing EOS ends the prompt immediately.
 * A generated EOS is included in *length. EOS takes priority over context,
 * then budget. No prefix is silently truncated or evicted.
 *
 * A no-op needs no scratch. Otherwise size for the longest prefix evaluated
 * (maximum final length minus one). On error, *length still describes the
 * original prompt plus any successfully appended IDs.
 */
MantiGreedyStop manti_greedy_f32(uint32_t *ids, size_t capacity, size_t *length,
                                size_t max_new_tokens, uint32_t eos,
                                const MantiDecoder *model, float *scratch,
                                size_t scratch_count);

#endif
