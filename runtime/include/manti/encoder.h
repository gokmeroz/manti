/* Portable byte-level BPE for the frozen Mantı v0.1 vocabulary. */
#ifndef MANTI_ENCODER_H
#define MANTI_ENCODER_H

#include "manti/reader.h"
#include <stdint.h>

typedef struct MantiEncoder MantiEncoder;

/* Load one complete MB01 file. Return NULL on read, format or allocation error. */
MantiEncoder *manti_encoder_load(MantiRead read_bytes, void *source,
                                 uint64_t bytes, size_t vocab_size);
void manti_encoder_free(MantiEncoder *encoder);

/* Encode ordinary bytes only. The caller adds BOS/EOS and sets the available
 * token budget. Supply one uint16_t scratch slot per input byte. Buffers must
 * be disjoint. NULL ids with zero capacity measures the full count. Return -1
 * on invalid input or insufficient space, leaving ids and count unchanged. */
int manti_encode(const MantiEncoder *encoder, const unsigned char *data, size_t bytes,
                 uint16_t *scratch, size_t slots, uint32_t *ids, size_t capacity,
                 size_t *count);

#endif
