/* Read a test vocabulary from stdin and emit each length and piece in ID order.
 * Arguments give the reported file length and model vocabulary size. */
#include "manti/vocab.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

/* Let the driver simulate a short read by reporting more bytes than it sends. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, source) == bytes ? 0 : -1;
}

/* Exit 2 only for clean loader rejection. Assertions signal API violations. */
int main(int argc, char **argv)
{
    assert(argc == 3);
    uint64_t bytes = strtoull(argv[1], NULL, 10);
    size_t count = (size_t)strtoul(argv[2], NULL, 10);
    MantiVocab *v = manti_vocab_load(read_exact, stdin, bytes, count);
    if (!v)
        return 2;

    // Invalid lookups must preserve the caller's length.
    size_t length = 99;
    assert(!manti_vocab_piece(NULL, 0, &length));
    assert(!manti_vocab_piece(v, 0, NULL));
    assert(!manti_vocab_piece(v, 512, &length));
    assert(!manti_vocab_piece(v, UINT32_MAX, &length));
    assert(length == 99);

    // Output binary spans so whitespace and multi-byte characters survive.
    for (uint32_t i = 0; i < 512; ++i) {
        const unsigned char *p = manti_vocab_piece(v, i, &length);
        assert(p && length && length <= 7);
        putchar((int)length);
        fwrite(p, 1, length, stdout);
    }
    manti_vocab_free(v);
    manti_vocab_free(NULL);
    return ferror(stdout) ? 3 : 0;
}
