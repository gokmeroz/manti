/* Local evaluation probe. Read a deployment file, budget and BOS-prefixed
 * IDs from argv. Emit only newly generated IDs. No references enter inference. */
#include "manti/model.h"
#include "manti/greedy.h"
#include <stdio.h>
#include <stdlib.h>

/* Match the loader's exact-read contract on regular host files. */
static int read_bytes(void *file, unsigned char *dst, size_t n)
{
    return fread(dst, 1, n, file) == n ? 0 : -1;
}

/* Parse only unsigned decimal values within the current model's limits. */
static int number(const char *s, unsigned limit, unsigned *value)
{
    char *end;
    unsigned long n = strtoul(s, &end, 10);
    if (*s < '0' || *s > '9' || *end || n > limit)
        return -1;
    *value = (unsigned)n;
    return 0;
}

/* Run a single independent prompt. The first prediction comes from the last
 * prompt row. Exclude BOS from generation and include EOS in the trace. */
int main(int argc, char **argv)
{
    if (argc < 4)
        return 2;
    FILE *file = fopen(argv[1], "rb");
    if (!file)
        return 2;
    MantiModel owner = {0};
    MantiCache *cache = NULL;
    int status = 2;
    if (fseek(file, 0, SEEK_END))
        goto done;
    /* Supply the exact file length so the loader can reject truncated data. */
    long bytes = ftell(file);
    if (bytes < 0 || fseek(file, 0, SEEK_SET) ||
        manti_model_load(&owner, read_bytes, file, (uint64_t)bytes))
        goto done;
    const MantiDecoder *m = &owner.decoder;
    unsigned budget;
    size_t prompt = (size_t)argc - 3;
    if (m->vocab_size != 4096 || m->context_limit != 256 ||
        number(argv[2], 256, &budget) || !budget || prompt > 256 - budget)
        goto done;
    cache = manti_cache_create(m);
    if (!cache)
        goto done;
    /* Prefill the cache once per prompt, including its initial BOS. */
    float row[4096];
    for (int i = 3; i < argc; ++i) {
        unsigned id;
        if (number(argv[i], 4095, &id) || (i == 3 ? id != 0 : id < 2) ||
            manti_cache_step(cache, id, row, 4096))
            goto done;
    }
    /* Argmax starts at row 1. Restore the vocabulary offset before decoding. */
    for (unsigned step = 0; step < budget; ++step) {
        uint32_t next;
        if (manti_argmax_f32(&next, row + 1, 4095))
            goto done;
        ++next;
        printf("%u\n", (unsigned)next);
        if (next == 1 || step + 1 == budget)
            break;
        if (manti_cache_step(cache, next, row, 4096))
            goto done;
    }
    status = 0;
done:
    manti_cache_free(cache);
    manti_model_free(&owner);
    fclose(file);
    return status;
}
