/* Load and decode the frozen Mantı v0.1 byte pieces without a BPE encoder. */
#ifndef MANTI_PIECES_H
#define MANTI_PIECES_H

#include "manti/reader.h"
#include <stdint.h>

typedef struct MantiPieces MantiPieces;

/* Read a complete MP01 file. Return NULL on errors or vocabulary mismatch. */
MantiPieces *manti_pieces_load(MantiRead read_bytes, void *source,
                               uint64_t bytes, size_t vocab_size);

/* Drop initial BOS and stop at EOS. Preserve arbitrary bytes, including NUL.
 * Use NULL output and zero capacity to measure. Return -1 without changing
 * output or length on invalid input or short space. Buffers must not overlap. */
int manti_pieces_decode(const MantiPieces *pieces, const uint32_t *ids, size_t count,
                        unsigned char *output, size_t capacity, size_t *length);

void manti_pieces_free(MantiPieces *pieces);

#endif
