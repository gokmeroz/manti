/* Exercise the PSP cache diagnostic on real local exports with synthetic ticks. */
#include "check.h"
#include "manti/model.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

/* Require complete reads from each pinned local file. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, source) == bytes ? 0 : -1;
}

/* Deterministic intervals verify that timing excludes comparisons and UI. */
static uint64_t tick(void)
{
    static uint64_t t;
    return ++t;
}

/* Catch loops processing more than the context limit. */
static int proceed(unsigned token)
{
    return token >= 256;
}

/* Stop before processing the first position. */
static int cancel(unsigned token)
{
    return token == 0;
}

/* Load one profile, check three prompts, then grow P1 to the limit. */
int main(int argc, char **argv)
{
    assert(argc == 3);
    FILE *file = fopen(argv[1], "rb");
    assert(file && !fseek(file, 0, SEEK_END));
    long size = ftell(file);
    rewind(file);
    MantiModel model = {0};
    assert(!manti_model_load(&model, read_exact, file, (uint64_t)size));
    fclose(file);
    file = fopen(argv[2], "rb");
    assert(file);
    MantiPieces *pieces = manti_pieces_load(read_exact, file, 25408, 4096);
    fclose(file);
    MantiCache *cache = manti_cache_create(&model.decoder);
    assert(pieces && cache && manti_cache_bytes(cache) == 2097152);
    float row[4096];
    Result r;
    assert(check_prompt(&model.decoder, pieces, 0, cache, row, 4096, &r, tick, cancel) == -2);
    assert(check_prompt(&model.decoder, pieces, 0, cache, row, 1, &r, tick, proceed) == -1);
    size_t total = 0;
    for (unsigned i = 0; i < PROMPTS; ++i) {
        assert(!check_prompt(&model.decoder, pieces, i, cache, row, 4096, &r, tick, proceed));
        assert(r.prefill_us == r.checked / 4096 && r.first_us == r.prefill_us + 1);
        assert(r.decode_us == 6 && !r.bad && r.ids_ok && r.text_ok);
        total += r.checked;
        puts((char *)r.text);
    }
    assert(total == 81920);
    Sweep sweep;
    assert(check_sweep(&model.decoder, cache, row, &sweep, tick, cancel) == -2);
    assert(!check_sweep(&model.decoder, cache, row, &sweep, tick, proceed));
    for (unsigned i = 0; i < 3; ++i) {
        assert(sweep.forward_us[i] == (i == 0 ? 32 : i == 1 ? 128 : 256));
        assert(sweep.first_us[i] == sweep.forward_us[i] + 1 && sweep.last_three_us[i] == 6);
    }
    printf("%zu logits, 256 IDs: %08X\n", total, (unsigned)sweep.fingerprint);
    manti_cache_free(cache);
    manti_pieces_free(pieces);
    manti_model_free(&model);
    return 0;
}
