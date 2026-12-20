/* Fixed-size results for the PSP benchmark. All timestamps are microseconds. */
#ifndef MANTI_PSP_TIMING_H
#define MANTI_PSP_TIMING_H

#include "ram.h"

enum { TRIALS = 3, PROMPTS = 2 };

/* Keep actual generated IDs for checking repeatability across file reloads. */
typedef struct {
    uint64_t prefill_us, first_us, decode_us;
    size_t generated;
    uint32_t ids[NEW_TOKENS];
} PromptTiming;

typedef struct {
    int cpu_start, bus_start, cpu_end, bus_end;
    uint64_t model_us, vocab_us;
    PromptTiming prompts[PROMPTS];
} MantiTrial;

/* Reject missing or inconsistent samples before printing aggregate rates. */
int manti_timing_report(const MantiTrial trials[TRIALS]);

#endif
