/* Index the bounded little-endian tok512.bin format for offline ID lookup. */
#include "manti/vocab.h"
#include <stdlib.h>
#include <string.h>

enum { TOKENS = 512, MAX_PIECE = 7, HEADER = 4, RECORD = 8 };

/* Even the largest accepted file is 7684 bytes. Each offset fits in 16 bits.
 * Keep the records in one allocation to avoid hundreds of small heap blocks. */
struct MantiVocab {
    uint16_t offsets[TOKENS];
    unsigned char data[];
};

/* Records have variable lengths, so 32-bit fields can be unaligned. */
static uint32_t word(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/* Check the baseline's reserved IDs before a future detokenizer uses them. */
static int valid_piece(size_t id, const unsigned char *p, size_t n)
{
    static const char *const special[] = {"<unk>", "\n<s>\n", "\n</s>\n"};
    if (id < 3)
        return n == strlen(special[id]) && !memcmp(p, special[id], n);
    if (id < 259) {
        // Byte fallback uses six ASCII characters, including for byte zero.
        static const char hex[] = "0123456789ABCDEF";
        size_t byte = id - 3;
        return n == 6 && !memcmp(p, "<0x", 3) && p[3] == hex[byte >> 4] &&
               p[4] == hex[byte & 15] && p[5] == '>';
    }
    return !memchr(p, 0, n);
}

/* Reject a mismatched model or impossible file length before allocating.
 * The file has no token count. Exactly 512 records must consume all bytes. */
MantiVocab *manti_vocab_load(MantiRead read_bytes, void *source,
                             uint64_t file_bytes, size_t vocab_size)
{
    if (!read_bytes || vocab_size != TOKENS ||
        file_bytes < HEADER + TOKENS * (RECORD + 1) ||
        file_bytes > HEADER + TOKENS * (RECORD + MAX_PIECE))
        return NULL;

    size_t bytes = (size_t)file_bytes;
    MantiVocab *v = malloc(sizeof *v + bytes);
    if (!v)
        return NULL;
    if (read_bytes(source, v->data, bytes) || word(v->data) != MAX_PIECE)
        goto fail;

    size_t pos = HEADER;
    for (size_t id = 0; id < TOKENS; ++id) {
        if (bytes - pos < RECORD)
            goto fail;
        // A binary32 exponent of all ones indicates infinity or NaN.
        // Scores are only needed for encoding. Lookup uses the raw pieces.
        uint32_t score = word(v->data + pos);
        uint32_t n = word(v->data + pos + 4);
        pos += RECORD;
        if ((score & 0x7f800000u) == 0x7f800000u ||
            !n || n > MAX_PIECE || n > bytes - pos ||
            !valid_piece(id, v->data + pos, n))
            goto fail;
        v->offsets[id] = (uint16_t)pos;
        pos += n;
    }
    if (pos == bytes)
        return v;

fail:
    free(v);
    return NULL;
}

/* Use the validated length immediately before the piece. No scan or copy. */
const unsigned char *manti_vocab_piece(const MantiVocab *v, uint32_t id,
                                       size_t *length)
{
    if (!v || id >= TOKENS || !length)
        return NULL;
    const unsigned char *p = v->data + v->offsets[id];
    *length = word(p - 4);
    return p;
}

/* The index and the source bytes have the same lifetime. */
void manti_vocab_free(MantiVocab *vocab)
{
    free(vocab);
}
