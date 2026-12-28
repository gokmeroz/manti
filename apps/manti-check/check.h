/* Portable Step 36 and 39 prompt verification. Caller owns weights, pieces and scratch. */
#ifndef MANTI_CHECK36_H
#define MANTI_CHECK36_H

#include "manti/greedy.h"
#include "manti/pieces.h"

enum { PROMPTS = 3, GENERATED = 4, MAX_PREFIX = 11 };

typedef struct {
    uint32_t ids[GENERATED];
    unsigned char text[12 * 15 + 1];
    size_t bytes, checked, bad;
    double max_error;
    uint64_t prefill_us, first_us, decode_us;
    int ids_ok, text_ok;
} Result;

#ifdef CHECK39
/* At each checkpoint keep cumulative forward time, time including the
 * final selection, and the last three forward-plus-selection intervals. */
typedef struct {
    uint64_t forward_us[3], first_us[3], last_three_us[3];
    uint32_t fingerprint;
} Sweep;

/* Consume P1 and greedy outputs through position 256. Reject early EOS. */
int check_sweep(const MantiDecoder *model, MantiCache *cache, float *row,
                Sweep *result, uint64_t (*now)(void), int (*progress)(unsigned));
#endif

/* The progress callback runs outside the timer and can stop at token boundaries.
 * Return 0 for a match, 1 for a mismatch, -1 for failure and -2 for cancellation. */
int check_prompt(const MantiDecoder *model, const MantiPieces *pieces,
                 unsigned index,
#ifdef CHECK39
                 MantiCache *cache,
#endif
                 float *scratch, size_t count, Result *result,
                 uint64_t (*now)(void), int (*progress)(unsigned));

#endif
