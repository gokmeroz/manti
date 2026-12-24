/* Compare real decoder outputs against read-only desktop data.
 * No reference values enter generation or the timed intervals. */
#include "parity.h"
#include <math.h>
#include <pspdebug.h>
#include <string.h>
#include "reference.inc"

/* The first prompt occupies one row. The second occupies three rows.
 * Count every discrepancy, even after a failure in an earlier row. */
int manti_check_prompt(int int8, unsigned index, const float *scores, size_t count,
                       const PromptTiming *actual)
{
    if (index >= PROMPTS || !scores || !actual || count != (index ? 1536u : 512u))
        return -1;
    const float *ref = (int8 ? int8_logits : expected_logits) + (index ? 512 : 0);
    double peak = 0;
    unsigned bad = 0, worst = 0;
    for (size_t i = 0; i < count; ++i) {
        // Widen before subtraction. NaN would evade a plain > comparison.
        double error = fabs((double)scores[i] - ref[i]);
        if (!isfinite(error))
            error = INFINITY;
        if (error > peak) {
            peak = error;
            worst = (unsigned)i;
        }
        if (error > 1e-5 * (1.0 + fabs((double)ref[i])))
            ++bad;
    }
    int ids = actual->generated == NEW_TOKENS &&
              !memcmp(actual->ids, expected_ids[index], sizeof expected_ids[index]);
    pspDebugScreenPrintf("P%u: %u/%u logits OK, IDs %s\n", index ? 3u : 1u,
                         (unsigned)count - bad, (unsigned)count, ids ? "PASS" : "FAIL");
    pspDebugScreenPrintf("Max abs %.8e at row %u token %u\n",
                         peak, worst / 512, worst % 512);
    return bad || !ids ? -1 : 0;
}

/* Compare raw bytes, including control characters, before display escapes.
 * Both precisions have identical IDs and text in the pinned desktop runs. */
static int matches_output(unsigned p, const PromptTiming *s)
{
    return s->generated == NEW_TOKENS &&
           !memcmp(s->ids, expected_ids[p], sizeof expected_ids[p]) &&
           s->bytes == expected_bytes[p] &&
           !memcmp(s->text, expected_text[p], expected_bytes[p]);
}

/* Replay after the last trial while its weights and scratch are live.
 * Never compare stale data if the decoder rejects a prompt. */
void manti_check_parity(const MantiDecoder *model, MantiBuffers *b,
                        const MantiTrial trials[TRIALS])
{
    static const uint32_t prompt[] = {1, 4, 7};
    int ok = 1;
    for (unsigned p = 0; p < PROMPTS; ++p) {
        size_t n = p ? MAX_PROMPT : 1;
        size_t count = n * 512;
        if (model->vocab_size != 512 || b->count <= count ||
            manti_decoder_forward_f32(b->scratch, count, prompt, n, model,
                                      b->scratch + count, b->count - count)) {
            pspDebugScreenPrintf("Step 26 FAIL: prefill error P%u\n", (unsigned)n);
            return;
        }
        if (manti_check_prompt(model->profile, p, b->scratch, count, &trials[TRIALS-1].prompts[p]))
            ok = 0;
        for (int t = 0; t < TRIALS; ++t) {
            const PromptTiming *s = &trials[t].prompts[p];
            if (trials[t].int8 != model->profile || !matches_output(p, s))
                ok = 0;
        }
    }
    pspDebugScreenPrintf("Step 26: %s (2048 logits, IDs + text x3)\n",
                         ok ? "PASS" : "FAIL");
}
