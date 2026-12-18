/* Generate token IDs by repeatedly scoring the prefix and taking its best ID. */
#include "manti/greedy.h"

#include <math.h>

/* Find the largest logit directly. Softmax preserves the ranking, so greedy
 * decoding can skip exponentiation and normalization at the output head. */
int manti_argmax_f32(uint32_t *token, const float *scores, size_t vocab_size)
{
    // Check both the score array's byte size and the largest possible token ID.
    if (!token || !scores || !vocab_size || vocab_size > SIZE_MAX / sizeof(float) ||
        vocab_size - 1 > UINT32_MAX) {
        return -1;
    }

    // Start with a real score so an entirely negative row still has a winner.
    size_t best = 0;
    for (size_t i = 0; i < vocab_size; ++i) {
        // Reject a broken row even if the bad value would lose the comparison.
        if (!isfinite(scores[i])) {
            return -1;
        }

        // Strict comparison keeps the earliest (lowest) ID when scores tie.
        if (scores[i] > scores[best]) {
            best = i;
        }
    }

    // Publish only after every score has passed validation.
    *token = (uint32_t)best;
    return 0;
}

/* Reserve the decoder's temporary vectors and its full matrix of logits.
 * Both grow with prefix length, so the largest step covers earlier steps. */
size_t manti_greedy_scratch_f32(const MantiDecoder *model, size_t max_prefix)
{
    // Decoder validation also checks max_prefix * vocab_size for overflow.
    size_t work = manti_decoder_scratch_f32(model, max_prefix);
    if (!work || model->vocab_size - 1 > UINT32_MAX) {
        return 0;
    }

    // Two individually valid arrays can still exceed the PSP's address space.
    size_t logits = max_prefix * model->vocab_size;
    if (logits > SIZE_MAX / sizeof(float) - work) {
        return 0;
    }
    return logits + work;
}

/* Extend a nonempty prompt in place. Recompute the prefix from position zero
 * each time so this baseline needs no persistent KV cache or heap allocations. */
MantiGreedyStop manti_greedy_f32(uint32_t *ids, size_t capacity, size_t *length,
                                size_t max_new_tokens, uint32_t eos,
                                const MantiDecoder *model, float *scratch,
                                size_t scratch_count)
{
    // Validate the original prefix before reading even its last token.
    if (!ids || !length || *length > capacity || capacity > SIZE_MAX / sizeof(*ids) ||
        !manti_greedy_scratch_f32(model, *length) || eos >= model->vocab_size) {
        return MANTI_GREEDY_ERROR;
    }

    // Invalid prompt IDs must fail even when no new tokens were requested.
    for (size_t i = 0; i < *length; ++i) {
        if (ids[i] >= model->vocab_size) {
            return MANTI_GREEDY_ERROR;
        }
    }

    // A completed prompt can be handed back to this function safely.
    if (ids[*length - 1] == eos) {
        return MANTI_GREEDY_EOS;
    }

    // Subtract first. Adding a very large budget directly could wrap size_t.
    size_t room = model->context_limit - *length;
    size_t steps = max_new_tokens < room ? max_new_tokens : room;
    if (!steps) {
        return room ? MANTI_GREEDY_BUDGET : MANTI_GREEDY_CONTEXT;
    }

    // The last appended token needs storage but no further forward pass.
    size_t end = *length + steps;
    size_t max_prefix = end - 1;
    size_t required = manti_greedy_scratch_f32(model, max_prefix);
    if (capacity < end || !scratch || !required || scratch_count < required) {
        return MANTI_GREEDY_ERROR;
    }

    // Split scratch once. Keep the decoder workspace after the largest logits
    // matrix so neither region can overwrite the other as the prompt grows.
    size_t rows_capacity = max_prefix * model->vocab_size;
    float *logits = scratch;
    float *work = scratch + rows_capacity;

    while (*length < end) {
        // Step 1. Score the complete sequence, including all tokens just added.
        if (manti_decoder_forward_f32(logits, rows_capacity, ids, *length, model,
                                      work, required - rows_capacity) != 0) {
            return MANTI_GREEDY_ERROR;
        }

        // Step 2. Only the last row predicts what comes after the entire prompt.
        // With 3 tokens and 16 scores per token, that row starts at index 32.
        const float *last = logits + (*length - 1) * model->vocab_size;
        uint32_t next;
        if (manti_argmax_f32(&next, last, model->vocab_size) != 0) {
            return MANTI_GREEDY_ERROR;
        }

        // Step 3. Append the ID, then count it as part of the next input.
        ids[*length] = next;
        ++(*length);

        // Step 4. Keep EOS in the result but never generate beyond it.
        if (next == eos) {
            return MANTI_GREEDY_EOS;
        }
    }

    // Distinguish a full context from a caller-imposed generation limit.
    return *length == model->context_limit ? MANTI_GREEDY_CONTEXT : MANTI_GREEDY_BUDGET;
}
