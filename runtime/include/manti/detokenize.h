/* Validate UTF-8 spans and decode stories260K tokens. */
#ifndef MANTI_DETOKENIZE_H
#define MANTI_DETOKENIZE_H

#include "manti/vocab.h"

typedef enum {
    MANTI_TEXT_OK = 0,
    MANTI_TEXT_INVALID = 1,
    MANTI_TEXT_UTF8 = 2,
    MANTI_TEXT_SPACE = 3
} MantiTextStatus;

/* Return one for a complete sequence of Unicode scalar values. */
int manti_utf8_valid(const unsigned char *text, size_t bytes);

/* Optional initial BOS strips one space from the following ordinary piece.
 * Stop at the first EOS. Preserve <unk> and literal fallback bytes, even NUL.
 * Output has no terminator. Use *length in bytes, never strlen().
 *
 * Keep vocab and IDs live and separate from output and length. NULL ids is
 * allowed for count zero. Pass NULL output with zero capacity to measure.
 * Return UTF8 for malformed or incomplete text, INVALID for bad arguments,
 * misplaced BOS or unknown IDs, SPACE for insufficient capacity. On failure
 * both output and *length remain unchanged. */
MantiTextStatus manti_detokenize(const MantiVocab *vocab, const uint32_t *ids,
                                 size_t count, unsigned char *output,
                                 size_t capacity, size_t *length);

#endif
