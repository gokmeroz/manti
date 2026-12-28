/* Desktop MB01 probe. Read length-prefixed bytes on stdin and print one ID
 * line per input. Optional benchmark mode reports load ns and peak RSS. */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include "manti/encoder.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>

/* Match the runtime's all-or-error reader contract. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, source) == bytes ? 0 : -1;
}

/* Time open, read, validation and close together on the desktop. */
static uint64_t now_ns(void)
{
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

/* Exercise sizing, exact fit and atomic rejection independently of parity. */
static void check_bounds(MantiEncoder *e, unsigned char *data, size_t n,
                         uint16_t *scratch, uint32_t *ids)
{
    size_t count = SIZE_MAX, needed;
    assert(!manti_encode(e, data, n, scratch, n, NULL, 0, &needed));
    assert(needed <= n);
    ids[0] = UINT32_MAX;
    if (n) {
        assert(needed);
        assert(manti_encode(e, data, n, scratch, n - 1, ids, n, &count) == -1);
        assert(manti_encode(e, data, n, scratch, n, ids, needed - 1, &count) == -1);
        if (needed > 256)
            assert(manti_encode(e, data, n, scratch, n, ids, 256, &count) == -1);
        assert(manti_encode(e, NULL, n, scratch, n, ids, n, &count) == -1);
        assert(manti_encode(e, data, n, NULL, n, ids, n, &count) == -1);
        assert(manti_encode(e, data, SIZE_MAX, scratch, SIZE_MAX, ids, n, &count) == -1);
    }
    assert(count == SIZE_MAX && ids[0] == UINT32_MAX);
    ids[needed] = UINT32_MAX;
    assert(!manti_encode(e, data, n, scratch, n, ids, needed, &count));
    assert(count == needed && ids[count] == UINT32_MAX);
}

/* The host test protocol uses native uint32 lengths. Limit allocations to
 * 1 MiB of input per record. Only the runtime table has a deployment format. */
int main(int argc, char **argv)
{
    assert(argc == 4 || argc == 5);
    int bench = argc == 5;
    uint64_t bytes = strtoull(argv[2], NULL, 10);
    size_t vocab = (size_t)strtoul(argv[3], NULL, 10);
    uint64_t start = now_ns();
    FILE *f = fopen(argv[1], "rb");
    assert(f);
    MantiEncoder *e = manti_encoder_load(read_exact, f, bytes, vocab);
    assert(!fclose(f));
    if (!e)
        return 2;
    if (bench)
        printf("%llu\n", (unsigned long long)(now_ns() - start));
    uint32_t n;
    while (fread(&n, sizeof n, 1, stdin) == 1) {
        assert(n <= 1048576);
        unsigned char *raw = n ? malloc(n) : NULL;
        uint16_t *scratch = n ? malloc(n * sizeof *scratch) : NULL;
        uint32_t *ids = malloc((n + 1) * sizeof *ids);
        assert(ids && (!n || (raw && scratch && fread(raw, 1, n, stdin) == n)));
        if (!bench)
            check_bounds(e, raw, n, scratch, ids);
        size_t count;
        assert(!manti_encode(e, raw, n, scratch, n, ids, n, &count));
        for (size_t i = 0; i < count; ++i)
            printf("%u ", (unsigned)ids[i]);
        putchar('\n');
        free(ids);
        free(scratch);
        free(raw);
    }
    assert(!ferror(stdin));
    manti_encoder_free(e);
    if (bench) {
        struct rusage usage;
        assert(!getrusage(RUSAGE_SELF, &usage));
        printf("%ld\n", usage.ru_maxrss);
    }
    return 0;
}
