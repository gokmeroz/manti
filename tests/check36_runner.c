/* Run the physical check's arithmetic on local assets. Synthetic time is test-only. */
#include "check.h"
#include "manti/model.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

/* Host equivalent of the PSP reader contract. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, source) == bytes ? 0 : -1;
}

/* Each successful step reads three timestamps. */
static uint64_t tick(void)
{
    static uint64_t t;
    return ++t;
}

static int proceed(unsigned token)
{
    return token >= GENERATED;
}

static int cancel(unsigned token)
{
    return token == 0;
}

/* Load the real model and pieces, then verify every prompt and cancellation. */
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
    MantiPieces *pieces = manti_pieces_load(read_exact, file, 25408, model.decoder.vocab_size);
    fclose(file);
    assert(pieces);
    size_t count = manti_greedy_scratch_f32(&model.decoder, MAX_PREFIX);
    float *work = malloc(count * sizeof(float));
    Result r;
    assert(work && count);
    assert(check_prompt(&model.decoder, pieces, 0, work, count, &r, tick, cancel) == -2);
    assert(check_prompt(&model.decoder, pieces, 0, work, 1, &r, tick, proceed) == -1);
    size_t total = 0;
    for (unsigned i = 0; i < PROMPTS; ++i) {
        assert(!check_prompt(&model.decoder, pieces, i, work, count, &r, tick, proceed));
        assert(r.prefill_us == 1 && r.first_us == 2 && r.decode_us == 6);
        assert(!r.bad && r.ids_ok && r.text_ok);
        total += r.checked;
        puts((char *)r.text);
    }
    assert(total == 81920);
    printf("%zu logits, %zu workspace bytes on host\n", total, count * sizeof(float));
    free(work);
    manti_pieces_free(pieces);
    manti_model_free(&model);
    return 0;
}
