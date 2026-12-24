/* Summarize three complete PSP runs without allocating or changing clocks. */
#include "timing.h"
#include <pspdebug.h>
#include <string.h>

/* Shared by the live trial banner and the photographable summary. */
const char *manti_profile_name(int profile)
{
    static const char *const names[] = {"FP32", "INT8", "INT4"};
    return profile >= MANTI_FP32 && profile <= MANTI_INT4 ? names[profile] : "unknown";
}

/* Sort a local copy. A fixed three-way comparison avoids summing durations
 * and leaves raw samples in their original order for the photograph. */
static void summary(const char *label, double a, double b, double c)
{
    double tmp;
    if (a > b) { tmp = a; a = b; b = tmp; }
    if (b > c) { tmp = b; b = c; c = tmp; }
    if (a > b) { tmp = a; a = b; b = tmp; }
    pspDebugScreenPrintf("%-14s %12.3f %12.3f %12.3f\n", label, a, b, c);
}

/* Use the actual number of subsequent tokens. An immediate EOS has no
 * decode interval. Never turn an invalid measurement into zero throughput. */
static int valid_trials(const MantiTrial *trials)
{
    for (int t = 0; t < TRIALS; ++t) {
        if (trials[t].profile < MANTI_FP32 || trials[t].profile > MANTI_INT4 ||
            trials[t].profile != trials[0].profile || !trials[t].model_us || !trials[t].vocab_us)
            return 0;
        for (int p = 0; p < PROMPTS; ++p) {
            const PromptTiming *s = &trials[t].prompts[p];
            const PromptTiming *first = &trials[0].prompts[p];
            if (!s->prefill_us || s->first_us < s->prefill_us ||
                !s->generated || s->generated > NEW_TOKENS ||
                (s->generated > 1) != (s->decode_us > 0) ||
                s->generated != first->generated ||
                memcmp(s->ids, first->ids, s->generated * sizeof *s->ids))
                return 0;
        }
    }
    return 1;
}

/* Print elapsed microseconds in run order, followed by min/median/max.
 * Convert to double before multiplication to avoid 32-bit overflow. */
int manti_timing_report(const MantiTrial trials[TRIALS])
{
    if (!valid_trials(trials)) {
        pspDebugScreenPrintf("Invalid timing or different IDs. No summary.\n");
        return -1;
    }
    pspDebugScreenPrintf("Step 28 | stories260K %s | IDs match across 3 trials\n",
                         manti_profile_name(trials[0].profile));
    // Retain the raw extrema after earlier trial screens have cleared.
    pspDebugScreenPrintf("Run heap start/end  peak  min free: arena / partition / largest\n");
    for (int t = 0; t < TRIALS; ++t) {
        const MantiRam *m = &trials[t].memory;
        pspDebugScreenPrintf("%d %u/%u  %u  %u / %u / %u\n", t + 1,
                             (unsigned)trials[t].heap_start, (unsigned)trials[t].heap_end,
                             (unsigned)m->peak_used, m->min_arena, m->min_free, m->min_largest);
    }
    for (int t = 0; t < TRIALS; ++t)
        pspDebugScreenPrintf("Run %d CPU/bus MHz: %d/%d -> %d/%d\n", t + 1,
                             trials[t].cpu_start, trials[t].bus_start,
                             trials[t].cpu_end, trials[t].bus_end);
    pspDebugScreenPrintf("Raw us: run  model  vocab  prompt  prefill  TTFT  decode\n");
    for (int t = 0; t < TRIALS; ++t) {
        for (int p = 0; p < PROMPTS; ++p) {
            const PromptTiming *s = &trials[t].prompts[p];
            pspDebugScreenPrintf(" %d %9llu %7llu %4u %9llu %9llu ", t + 1,
                (unsigned long long)trials[t].model_us,
                (unsigned long long)trials[t].vocab_us, p ? MAX_PROMPT : 1u,
                (unsigned long long)s->prefill_us, (unsigned long long)s->first_us);
            if (s->generated > 1)
                pspDebugScreenPrintf("%10llu\n", (unsigned long long)s->decode_us);
            else
                pspDebugScreenPrintf("n/a\n");
        }
    }
    pspDebugScreenPrintf("Metric                  min       median          max\n");
    summary("Model ms", trials[0].model_us / 1000.0, trials[1].model_us / 1000.0,
            trials[2].model_us / 1000.0);
    summary("Vocab ms", trials[0].vocab_us / 1000.0, trials[1].vocab_us / 1000.0,
            trials[2].vocab_us / 1000.0);
    // Sum paired durations before sorting. The two medians need not add.
    summary("Total load ms", (trials[0].model_us + (double)trials[0].vocab_us) / 1000,
            (trials[1].model_us + (double)trials[1].vocab_us) / 1000,
            (trials[2].model_us + (double)trials[2].vocab_us) / 1000);
    const MantiRam *x = &trials[0].memory, *y = &trials[1].memory, *z = &trials[2].memory;
    summary("Peak bytes", x->peak_used, y->peak_used, z->peak_used);
    summary("Arena free", x->min_arena, y->min_arena, z->min_arena);
    summary("Part free", x->min_free, y->min_free, z->min_free);
    summary("Largest free", x->min_largest, y->min_largest, z->min_largest);
    for (int p = 0; p < PROMPTS; ++p) {
        const PromptTiming *a = &trials[0].prompts[p];
        const PromptTiming *b = &trials[1].prompts[p];
        const PromptTiming *c = &trials[2].prompts[p];
        unsigned n = p ? MAX_PROMPT : 1;
        pspDebugScreenPrintf("Prompt %u | %u new IDs\n", n, (unsigned)a->generated);
        summary("TTFT ms", a->first_us / 1000.0, b->first_us / 1000.0, c->first_us / 1000.0);
        double units = 1e6 * n;
        summary("Prefill tok/s", units / a->prefill_us, units / b->prefill_us,
                units / c->prefill_us);
        if (a->generated > 1) {
            units = 1e6 * (a->generated - 1);
            summary("Decode tok/s", units / a->decode_us, units / b->decode_us,
                    units / c->decode_us);
        } else {
            pspDebugScreenPrintf("Decode tok/s   n/a (first ID was EOS)\n");
        }
    }
    return 0;
}
