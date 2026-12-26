/* Portable Step 36 prompt verification. Caller owns weights, pieces and scratch. */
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

/* The progress callback runs outside the timer and can stop at token boundaries.
 * Return 0 for a match, 1 for a mismatch, -1 for failure and -2 for cancellation. */
int check_prompt(const MantiDecoder *model, const MantiPieces *pieces,
                 unsigned index, float *scratch, size_t count, Result *result,
                 uint64_t (*now)(void), int (*progress)(unsigned));

#endif
