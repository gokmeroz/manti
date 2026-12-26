/* Load MP01 on stdin and print the decoded bytes for argv IDs or all entries. */
#include "manti/pieces.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Report short reads as a single failure, just like the desktop loader. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, source) == bytes ? 0 : -1;
}

/* Check sizing, exact fit and atomic short-buffer failure on the same IDs. */
static int decode(MantiPieces *pieces, const uint32_t *ids, size_t count, int frame)
{
    unsigned char text[512 * 15 + 1];
    memset(text, 0xa5, sizeof text);
    size_t needed = SIZE_MAX, n = SIZE_MAX;
    if (manti_pieces_decode(pieces, ids, count, NULL, 0, &needed)) {
        assert(needed == SIZE_MAX);
        return 3;
    }
    assert(needed < sizeof text);
    if (needed) {
        assert(manti_pieces_decode(pieces, ids, count, text, needed - 1, &n) == -1);
        assert(n == SIZE_MAX && text[0] == 0xa5);
    }
    assert(!manti_pieces_decode(pieces, ids, count, text, needed, &n));
    assert(n == needed && text[n] == 0xa5);
    if (frame)
        putchar((int)n);
    return fwrite(text, 1, n, stdout) == n ? 0 : 4;
}

/* Exit 2 on loader errors and 3 on invalid sequences. */
int main(int argc, char **argv)
{
    assert(argc >= 3 && argc <= 515);
    MantiPieces *p = manti_pieces_load(read_exact, stdin, strtoull(argv[1], NULL, 10),
                                       (size_t)strtoul(argv[2], NULL, 10));
    if (!p)
        return 2;
    int status = 0;
    if (argc == 4 && !strcmp(argv[3], "--all")) {
        for (uint32_t id = 2; id < 4096 && !status; ++id)
            status = decode(p, &id, 1, 1);
    } else {
        uint32_t ids[512];
        for (int i = 3; i < argc; ++i)
            ids[i - 3] = (uint32_t)strtoul(argv[i], NULL, 10);
        status = decode(p, ids, (size_t)(argc - 3), 0);
    }
    manti_pieces_free(p);
    return status;
}
