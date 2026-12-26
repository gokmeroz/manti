/* Validate the frozen MP01 byte table and assemble ID sequences without text coercion. */
#include "manti/pieces.h"
#include "crc.h"
#include <stdlib.h>
#include <string.h>

enum { TOKENS = 4096, FILE_BYTES = 25408, FIRST = 2 };

/* The entire file fits in 16-bit offsets, including the length byte. */
struct MantiPieces {
    uint16_t offsets[TOKENS - FIRST];
    unsigned char data[FILE_BYTES];
};

/* Pin the checksum for this specific vocabulary. The deployment manifest
 * separately identifies the original tokenizer and MP01 bytes by SHA-256. */
MantiPieces *manti_pieces_load(MantiRead read_bytes, void *source,
                               uint64_t bytes, size_t vocab_size)
{
    if (!read_bytes || bytes != FILE_BYTES || vocab_size != TOKENS)
        return NULL;
    MantiPieces *p = malloc(sizeof *p);
    if (!p)
        return NULL;
    if (read_bytes(source, p->data, FILE_BYTES) || memcmp(p->data, "MP01", 4))
        goto fail;

    size_t pos = 4;
    for (size_t id = FIRST; id < TOKENS; ++id) {
        if (pos >= FILE_BYTES)
            goto fail;
        p->offsets[id - FIRST] = (uint16_t)pos;
        size_t n = p->data[pos++];
        if (!n || n > 15 || n > FILE_BYTES - pos)
            goto fail;
        pos += n;
    }
    if (pos == FILE_BYTES &&
        (update_crc(UINT32_MAX, p->data, pos) ^ UINT32_MAX) == 0x3039430bu)
        return p;
fail:
    free(p);
    return NULL;
}

/* Validate all IDs and the total space before publishing any bytes.
 * Unlike stories260K, an initial space is always literal data here. */
int manti_pieces_decode(const MantiPieces *p, const uint32_t *ids, size_t count,
                        unsigned char *output, size_t capacity, size_t *length)
{
    if (!p || (!ids && count) || (!output && capacity) || !length)
        return -1;
    size_t start = count && ids[0] == 0 ? 1 : 0;
    for (int copy = 0; copy <= 1; ++copy) {
        size_t used = 0;
        for (size_t i = start; i < count && ids[i] != 1; ++i) {
            if (ids[i] < FIRST || ids[i] >= TOKENS)
                return -1;
            const unsigned char *piece = p->data + p->offsets[ids[i] - FIRST];
            size_t n = *piece;
            if (n > SIZE_MAX - used)
                return -1;
            if (copy)
                memcpy(output + used, piece + 1, n);
            used += n;
        }
        if (!output || copy) {
            *length = used;
            return 0;
        }
        if (used > capacity)
            return -1;
    }
    return -1;
}

/* Release the index and all raw pieces together. NULL is safe. */
void manti_pieces_free(MantiPieces *pieces)
{
    free(pieces);
}
