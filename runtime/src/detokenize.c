/* Assemble stories260K pieces without heap allocation or platform I/O. */
#include "manti/detokenize.h"
#include <string.h>

/* One character can span several byte fallback tokens. Track the legal
 * range of the next continuation byte across piece boundaries. */
typedef struct {
    unsigned remaining, low, high;
} Utf8;

/* Accept only shortest-form encodings of Unicode scalar values. */
static int accept_byte(Utf8 *state, unsigned byte)
{
    if (state->remaining) {
        if (byte < state->low || byte > state->high)
            return 0;
        --state->remaining;
        state->low = 0x80;
        state->high = 0xbf;
        return 1;
    }
    if (byte < 0x80)
        return 1;
    if (byte < 0xc2 || byte > 0xf4)
        return 0;

    // E0 and F0 need a higher minimum to exclude overlong encodings.
    // ED excludes surrogates and F4 stops at U+10FFFF.
    state->remaining = byte < 0xe0 ? 1 : byte < 0xf0 ? 2 : 3;
    state->low = byte == 0xe0 ? 0xa0 : byte == 0xf0 ? 0x90 : 0x80;
    state->high = byte == 0xed ? 0x9f : byte == 0xf4 ? 0x8f : 0xbf;
    return 1;
}

/* MP01 may split one UTF-8 character across several generated tokens. */
int manti_utf8_valid(const unsigned char *text, size_t bytes)
{
    Utf8 state = {0};
    for (size_t i = 0; i < bytes; ++i)
        if (!accept_byte(&state, text[i]))
            return 0;
    return !state.remaining;
}

/* First validate and measure, then replay the same immutable pieces to
 * copy them. A late invalid token cannot publish a partial character. */
MantiTextStatus manti_detokenize(const MantiVocab *vocab, const uint32_t *ids,
                                 size_t count, unsigned char *output,
                                 size_t capacity, size_t *length)
{
    if (!vocab || (!ids && count) || (!output && capacity) || !length)
        return MANTI_TEXT_INVALID;

    size_t start = count && ids[0] == 1 ? 1 : 0;
    for (int copy = 0; copy <= 1; ++copy) {
        Utf8 state = {0};
        size_t used = 0;
        for (size_t i = start; i < count && ids[i] != 2; ++i) {
            uint32_t id = ids[i];
            size_t n;
            const unsigned char *piece = manti_vocab_piece(vocab, id, &n);
            if (!piece || id == 1)
                return MANTI_TEXT_INVALID;

            // The loader checked all 256 markers. A literal space from
            // <0x20> is data, unlike the dummy prefix in " Once".
            unsigned char byte;
            if (id >= 3 && id <= 258) {
                byte = (unsigned char)(id - 3);
                piece = &byte;
                n = 1;
            } else if (start && i == start && piece[0] == ' ') {
                ++piece;
                --n;
            }

            if (copy) {
                memcpy(output + used, piece, n);
            } else {
                if (n > SIZE_MAX - used)
                    return MANTI_TEXT_INVALID;
                for (size_t j = 0; j < n; ++j)
                    if (!accept_byte(&state, piece[j]))
                        return MANTI_TEXT_UTF8;
            }
            used += n;
        }
        if (state.remaining)
            return MANTI_TEXT_UTF8;
        if (!output || copy) {
            *length = used;
            return MANTI_TEXT_OK;
        }
        if (used > capacity)
            return MANTI_TEXT_SPACE;
    }
    return MANTI_TEXT_INVALID;
}
