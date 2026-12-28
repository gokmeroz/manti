/* Buffer ownership and memory readings for the two fixed PSP prompts. */
#ifndef MANTI_PSP_RAM_H
#define MANTI_PSP_RAM_H

#include "manti/greedy.h"

enum { MAX_PROMPT = 3, NEW_TOKENS = 4, ID_CAPACITY = MAX_PROMPT + NEW_TOKENS };

/* The vocabulary loader accepts pieces of at most seven bytes. Keep IDs,
 * decoded bytes and aligned FP32 scratch in one reusable heap allocation. */
typedef struct {
    size_t count;
    uint32_t ids[ID_CAPACITY];
    unsigned char text[ID_CAPACITY * 7];
    float scratch[];
} MantiBuffers;

/* Return a touched block or NULL on invalid dimensions or allocation failure.
 * The caller frees the block after the last prompt. Count is in floats. */
MantiBuffers *manti_buffers_create(const MantiDecoder *model);

/* One zero-initialized record per run. The peak includes C library use. */
typedef struct {
    size_t peak_used;
    unsigned min_arena, min_free, min_largest;
    int sampled;  // Zero free bytes is a valid observation.
} MantiRam;

/* Print a row if stage is non-NULL and update the peak. Return current heap use. */
size_t manti_ram_sample(MantiRam *ram, const char *stage);

#endif
