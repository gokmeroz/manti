/* Internal scalar attention shared by the full and incremental decoders. */
#ifndef MANTI_ATTENTION_ROW_H
#define MANTI_ATTENTION_ROW_H

#include "manti/scalar.h"

/* Call only with validated dimensions. Each KV plane has space through pos,
 * with earlier rows populated. Work holds two width vectors and pos+1 scores.
 * Failure may dirty the current row but never modifies earlier positions. */
int manti_attention_row(float *output, const float *row, size_t pos,
                        const MantiAttention *layer, float *keys, float *values,
                        float *work);

#endif
