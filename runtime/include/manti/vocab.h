/* Load the stories260K vocabulary and borrow raw token pieces by ID. */
#ifndef MANTI_VOCAB_H
#define MANTI_VOCAB_H

#include "manti/reader.h"
#include <stdint.h>

typedef struct MantiVocab MantiVocab;

/* Pass the actual file size and decoder.vocab_size. Return NULL on failure.
 * The caller can close the source immediately after this call. */
MantiVocab *manti_vocab_load(MantiRead read_bytes, void *source,
                             uint64_t file_bytes, size_t vocab_size);

/* Return exactly *length bytes, without a terminator or text conversion.
 * Invalid arguments return NULL and leave the supplied length unchanged. */
const unsigned char *manti_vocab_piece(const MantiVocab *vocab, uint32_t id,
                                       size_t *length);

/* Release the table and invalidate all borrowed pieces. NULL is safe. */
void manti_vocab_free(MantiVocab *vocab);

#endif
