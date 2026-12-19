/* Own the storage behind a borrowed offline decoder view. */
#ifndef MANTI_MODEL_H
#define MANTI_MODEL_H

#include "manti/decoder.h"

typedef struct {
    MantiDecoder decoder;
    MantiDecoderLayer *layers;
    float *weights;
} MantiModel;

/* Sequential reader. Return zero only after filling the entire destination. */
typedef int (*MantiRead)(void *source, unsigned char *dst, size_t bytes);

/* Supply an empty, zero-initialized owner and the actual file length.
 * Return zero on success or -1 on failure. The caller closes the source. */
int manti_model_load(MantiModel *out, MantiRead read_bytes, void *source,
                     uint64_t file_bytes);

/* Invalidate all borrowed views. Safe to repeat on an empty owner. */
void manti_model_free(MantiModel *model);

#endif
