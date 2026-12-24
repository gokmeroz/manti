/* Fixed-size results for the PSP benchmark. All timestamps are microseconds. */
#ifndef MANTI_PSP_TIMING_H
#define MANTI_PSP_TIMING_H

#include "ram.h"

enum { TRIALS = 3, PROMPTS = 2 };

/* Keep actual generated IDs and decoded bytes for checking repeatability across file reloads. */
typedef struct {
    uint64_t prefill_us, first_us, decode_us;
    size_t generated;
    uint32_t ids[NEW_TOKENS];
    size_t bytes;
    unsigned char text[ID_CAPACITY * 7];
} PromptTiming;

typedef struct {
    int profile;  // Select one fixed model per group of three trials.
    MantiRam memory;  // Independent extrema for this reload.
    size_t heap_start, heap_end;
    int cpu_start, bus_start, cpu_end, bus_end;
    uint64_t model_us, vocab_us;
    PromptTiming prompts[PROMPTS];
} MantiTrial;

/* Return a display label for a validated runtime profile. */
const char *manti_profile_name(int profile);

/* Reject missing or inconsistent samples before printing aggregate rates. */
int manti_timing_report(const MantiTrial trials[TRIALS]);

#endif
