/* Measure full-prefix or incremental inference and compare actual outputs to Step 35. */
#include "check.h"
#include <math.h>
#include <string.h>

typedef struct {
    size_t length;
    uint32_t prompt[8], generated[GENERATED];
    size_t bytes;
    unsigned char text[64];
    size_t offset;
} Reference;

#include "reference.inc"

/* Never modify or use the expected logits to pick the next token. */
static void compare(Result *r, const float *actual, const float *expected, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        double delta = fabs((double)actual[i] - expected[i]);
        if (!isfinite(delta))
            delta = INFINITY;
        if (delta > r->max_error)
            r->max_error = delta;
        if (delta > 1e-5 * (1.0 + fabs((double)expected[i])))
            ++r->bad;
    }
    r->checked += n;
}

/* Each timed step includes forward and argmax. Step zero also measures
 * prefill separately. Compare the prompt before its scratch is reused. */
int check_prompt(const MantiDecoder *m, const MantiPieces *pieces,
                 unsigned index,
#ifdef CHECK39
                 MantiCache *cache,
#endif
                 float *work, size_t count, Result *r,
                 uint64_t (*now)(void), int (*progress)(unsigned))
{
    if (!m || !pieces || !work || !r || !now || !progress || index >= PROMPTS ||
        m->vocab_size != 4096 || (m->profile != MANTI_INT8 && m->profile != MANTI_INT4))
        return -1;
    const Reference *ref = (m->profile == MANTI_INT8 ? int8_refs : int4_refs) + index;
    const float *expected = m->profile == MANTI_INT8 ? int8_scores : int4_scores;
    size_t length = ref->length;
    uint32_t ids[12];
    memcpy(ids, ref->prompt, length * sizeof *ids);
    *r = (Result){0};
#ifdef CHECK39
    // Compare each prompt row before reusing it. Keep reference comparisons,
    // progress and cancellation outside the measured inference intervals.
    if (!cache || count < m->vocab_size)
        return -1;
    manti_cache_reset(cache);
    for (size_t pos = 0; pos < ref->length + GENERATED - 1; ++pos) {
        if (progress((unsigned)pos))
            return -2;
        uint64_t start = now();
        if (manti_cache_step(cache, ids[pos], work, count))
            return -1;
        uint64_t end = now();
        if (end <= start)
            return -1;
        if (pos < ref->length)
            r->prefill_us += end - start;
        if (pos + 1 >= ref->length) {
            if (manti_argmax_f32(&ids[length], work, m->vocab_size))
                return -1;
            uint64_t selected = now();
            if (selected < end)
                return -1;
            if (pos + 1 == ref->length)
                r->first_us = r->prefill_us + (selected - end);
            else
                r->decode_us += selected - start;
            r->ids[length - ref->length] = ids[length];
            ++length;
        }
        if (pos < ref->length)
            compare(r, work, expected + ref->offset + pos * m->vocab_size, m->vocab_size);
        if (ids[length - 1] == 1)
            break;
    }
#else
    for (unsigned i = 0; i < GENERATED; ++i) {
        if (progress(i))
            return -2;
        size_t scores = length * m->vocab_size;
        if (count <= scores)
            return -1;
        uint64_t start = now();
        if (manti_decoder_forward_f32(work, scores, ids, length, m,
                                      work + scores, count - scores))
            return -1;
        uint64_t prefill = now();
        if (manti_argmax_f32(&ids[length], work + scores - m->vocab_size, m->vocab_size))
            return -1;
        uint64_t end = now();
        if (prefill <= start || end < prefill)
            return -1;
        if (!i) {
            r->prefill_us = prefill - start;
            r->first_us = end - start;
            compare(r, work, expected + ref->offset, scores);
        } else {
            r->decode_us += end - start;
        }
        r->ids[i] = ids[length++];
        if (r->ids[i] == 1)
            break;
    }
#endif
    if (manti_pieces_decode(pieces, ids, length, r->text, sizeof r->text - 1, &r->bytes))
        return -1;
    r->ids_ok = length == ref->length + GENERATED &&
                !memcmp(r->ids, ref->generated, sizeof r->ids);
    r->text_ok = r->bytes == ref->bytes && !memcmp(r->text, ref->text, r->bytes);
    return r->bad || !r->ids_ok || !r->text_ok;
}

#ifdef CHECK39
/* Grow a single actual sequence. Checkpoints reuse its generated IDs as
 * prefix data. Never append a 257th ID or feed a reference continuation. */
int check_sweep(const MantiDecoder *m, MantiCache *cache, float *row,
                Sweep *r, uint64_t (*now)(void), int (*progress)(unsigned))
{
    if (!m || !cache || !row || !r || !now || !progress ||
        m->context_limit != 256 || m->vocab_size != 4096)
        return -1;
    const Reference *ref = m->profile == MANTI_INT8 ? int8_refs : int4_refs;
    uint64_t total = 0, recent[3] = {0};
    uint32_t id = 0;
    *r = (Sweep){0};
    r->fingerprint = 2166136261u;
    manti_cache_reset(cache);
    for (unsigned n = 1; n <= 256; ++n) {
        if (progress(n - 1))
            return -2;
        if (n <= ref->length)
            id = ref->prompt[n - 1];
        else if (id == 1)
            return -3;
        // Order-sensitive diagnostic over all input IDs, including BOS.
        r->fingerprint = (r->fingerprint ^ id) * 16777619u;
        uint64_t start = now();
        if (manti_cache_step(cache, id, row, 4096))
            return -1;
        uint64_t end = now();
        if (end <= start || manti_argmax_f32(&id, row, 4096))
            return -1;
        uint64_t selected = now();
        if (selected < end)
            return -1;
        total += end - start;
        recent[n % 3] = selected - start;
        if (n == 32 || n == 128 || n == 256) {
            unsigned i = n == 32 ? 0 : n == 128 ? 1 : 2;
            r->forward_us[i] = total;
            r->first_us[i] = total + (selected - end);
            r->last_three_us[i] = recent[0] + recent[1] + recent[2];
        }
    }
    // Check rejection even on hardware. The final prediction is discarded.
    return manti_cache_length(cache) == 256 &&
           manti_cache_step(cache, id, row, 4096) == -1 &&
           manti_cache_length(cache) == 256 ? 0 : -1;
}
#endif
