/* Read a vocabulary from stdin and token IDs from argv after the file size.
 * Emit raw decoded bytes on success or exit with the native text status. */
#include "manti/detokenize.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Match the loader's all-or-error read contract. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, source) == bytes ? 0 : -1;
}

/* Exercise sizing, short buffers and exact fits for each Python example. */
int main(int argc, char **argv)
{
    uint32_t ids[512];
    unsigned char out[512 * 7 + 1];
    assert(argc >= 2 && argc <= 514);
    size_t count = (size_t)(argc - 2);
    for (size_t i = 0; i < count; ++i)
        ids[i] = (uint32_t)strtoul(argv[i + 2], NULL, 10);
    MantiVocab *v = manti_vocab_load(read_exact, stdin, strtoull(argv[1], NULL, 10), 512);
    assert(v);

    // Sentinel values detect partial writes, including an extra terminator.
    memset(out, 0xa5, sizeof out);
    size_t n = SIZE_MAX, needed = SIZE_MAX;
    assert(manti_detokenize(NULL, ids, count, out, 1, &n) == MANTI_TEXT_INVALID);
    assert(manti_detokenize(v, NULL, 1, out, 1, &n) == MANTI_TEXT_INVALID);
    assert(manti_detokenize(v, ids, count, NULL, 1, &n) == MANTI_TEXT_INVALID);
    assert(manti_detokenize(v, ids, count, out, 1, NULL) == MANTI_TEXT_INVALID);

    const uint32_t *input = count ? ids : NULL;
    MantiTextStatus status = manti_detokenize(v, input, count, NULL, 0, &needed);
    if (status != MANTI_TEXT_OK) {
        assert(needed == SIZE_MAX);
        assert(manti_detokenize(v, input, count, out, sizeof out, &n) == status);
    } else if (needed) {
        assert(manti_detokenize(v, input, count, out, needed - 1, &n) == MANTI_TEXT_SPACE);
    }
    assert(n == SIZE_MAX);
    for (size_t i = 0; i < sizeof out; ++i)
        assert(out[i] == 0xa5);

    // Free the vocabulary before printing to check that output is independent.
    if (status == MANTI_TEXT_OK) {
        assert(needed < sizeof out);
        assert(manti_detokenize(v, input, count, out, needed, &n) == MANTI_TEXT_OK);
        assert(n == needed && out[n] == 0xa5);
    }
    manti_vocab_free(v);
    if (status == MANTI_TEXT_OK)
        assert(fwrite(out, 1, n, stdout) == n);
    return status;
}
