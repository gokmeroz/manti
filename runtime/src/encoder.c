/* Validate MB01 and reproduce the frozen ASCII split and ranked byte merges. */
#include "manti/encoder.h"
#include "crc.h"
#include <stdlib.h>
#include <string.h>

enum { FIRST = 258, TOKENS = 4096, ROWS = TOKENS - FIRST,
       HEADER = 4 + 256 * 2, FILE_BYTES = HEADER + ROWS * 6 };

struct MantiEncoder {
    unsigned char table[FILE_BYTES];
};

/* Decode little-endian fields without alignment or native layout assumptions. */
static unsigned field(const unsigned char *p)
{
    return p[0] | ((unsigned)p[1] << 8);
}

/* A single bit per ID checks both permutations without a second heap buffer. */
static int duplicate(unsigned char *seen, unsigned id)
{
    unsigned mask = 1u << (id % 8);
    if (seen[id / 8] & mask)
        return 1;
    seen[id / 8] |= mask;
    return 0;
}

/* Every rule consumes earlier symbols. Strict pair ordering makes lookup
 * unambiguous. The pinned CRC also rejects valid layouts from other runs. */
MantiEncoder *manti_encoder_load(MantiRead read_bytes, void *source,
                                 uint64_t bytes, size_t vocab_size)
{
    if (!read_bytes || bytes != FILE_BYTES || vocab_size != TOKENS)
        return NULL;
    MantiEncoder *e = malloc(sizeof *e);
    if (!e)
        return NULL;
    unsigned char seen[TOKENS / 8] = {0};
    if (read_bytes(source, e->table, sizeof e->table) || memcmp(e->table, "MB01", 4))
        goto fail;
    for (size_t i = 0; i < 256; ++i) {
        unsigned id = field(e->table + 4 + 2 * i);
        if (id < 2 || id >= FIRST || duplicate(seen, id))
            goto fail;
    }
    unsigned prev_a = 0, prev_b = 0;
    for (size_t i = 0; i < ROWS; ++i) {
        const unsigned char *row = e->table + HEADER + 6 * i;
        unsigned a = field(row), b = field(row + 2), result = field(row + 4);
        if (result < FIRST || result >= TOKENS || duplicate(seen, result) ||
            a < 2 || b < 2 || a >= result || b >= result ||
            a < prev_a || (a == prev_a && b <= prev_b))
            goto fail;
        prev_a = a;
        prev_b = b;
    }
    if ((update_crc(UINT32_MAX, e->table, sizeof e->table) ^ UINT32_MAX) == 0x5486d02fu)
        return e;
fail:
    free(e);
    return NULL;
}

/* The file bytes are the lookup index. NULL is safe. */
void manti_encoder_free(MantiEncoder *e)
{
    free(e);
}

enum Kind { SPACE, LETTER, DIGIT, OTHER };

/* Locale-independent classes keep raw bytes and UTF-8 in the same path. */
static enum Kind kind(unsigned char c)
{
    if (c == ' ' || (c >= 9 && c <= 13))
        return SPACE;
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))
        return LETTER;
    return c >= '0' && c <= '9' ? DIGIT : OTHER;
}

/* Consume one nonempty regex match in training/tokenizer/bpe.py order. */
static size_t span(const unsigned char *p, size_t n)
{
    if (p[0] == '\'' && n >= 2) {
        if (p[1] == 's' || p[1] == 'd' || p[1] == 'm' || p[1] == 't')
            return 2;
        if (n >= 3 && ((p[1] == 'l' && p[2] == 'l') ||
                       ((p[1] == 'v' || p[1] == 'r') && p[2] == 'e')))
            return 3;
    }
    /* Only an ASCII space can prefix a non-whitespace run. */
    size_t i = p[0] == ' ' && n > 1 && kind(p[1]) != SPACE ? 1 : 0;
    enum Kind group = kind(p[i]);
    while (i < n && kind(p[i]) == group)
        ++i;
    /* The negative lookahead backtracks one byte before non-whitespace. */
    return group == SPACE && i < n && i > 1 ? i - 1 : i;
}

/* Search the sorted numeric pair index. TOKENS sorts after every real rank. */
static unsigned lookup(const MantiEncoder *e, unsigned left, unsigned right)
{
    size_t low = 0, high = ROWS;
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        const unsigned char *row = e->table + HEADER + 6 * mid;
        unsigned a = field(row), b = field(row + 2);
        if (a == left && b == right)
            return field(row + 4);
        if (a < left || (a == left && b < right))
            low = mid + 1;
        else
            high = mid;
    }
    return TOKENS;
}

/* Compact all non-overlapping occurrences of the best pair left to right
 * before searching again. An output never overwrites an unread symbol. */
static size_t merge(const MantiEncoder *e, uint16_t *s, size_t n)
{
    while (n > 1) {
        unsigned best = TOKENS, left = 0, right = 0;
        for (size_t i = 1; i < n; ++i) {
            unsigned id = lookup(e, s[i - 1], s[i]);
            if (id < best) {
                best = id;
                left = s[i - 1];
                right = s[i];
            }
        }
        if (best == TOKENS)
            break;
        size_t out = 0;
        for (size_t i = 0; i < n; ++i) {
            if (i + 1 < n && s[i] == left && s[i + 1] == right) {
                s[out++] = (uint16_t)best;
                ++i;
            } else {
                s[out++] = s[i];
            }
        }
        n = out;
    }
    return n;
}

/* Stage the entire result so a short context never publishes a partial prompt. */
int manti_encode(const MantiEncoder *e, const unsigned char *data, size_t bytes,
                 uint16_t *scratch, size_t slots, uint32_t *ids, size_t capacity,
                 size_t *count)
{
    if (!e || !count || (!ids && capacity) || (bytes && (!data || !scratch)) ||
        slots < bytes || bytes > SIZE_MAX / sizeof *scratch)
        return -1;
    size_t used = 0;
    while (bytes) {
        size_t n = span(data, bytes);
        for (size_t i = 0; i < n; ++i)
            scratch[used + i] = (uint16_t)field(e->table + 4 + 2 * data[i]);
        used += merge(e, scratch + used, n);
        data += n;
        bytes -= n;
    }
    if (ids) {
        if (used > capacity || used > SIZE_MAX / sizeof *ids)
            return -1;
        for (size_t i = 0; i < used; ++i)
            ids[i] = scratch[i];
    }
    *count = used;
    return 0;
}
