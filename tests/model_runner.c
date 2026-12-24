/* Load a local test file and print prompt logits and four greedy IDs to stdout.
 * With --scores instead of EOS, emit exact hexadecimal logits only.
 * Exit 2 for rejected files and 3 for other failures, including inference errors. */
#include "manti/model.h"
#include "manti/greedy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A short read after the file size check must also fail. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, source) == bytes ? 0 : -1;
}

/* The test driver supplies a file, EOS or --scores, and up to 512 IDs. */
int main(int argc, char **argv)
{
    if (argc < 4 || argc > 515)
        return 3;
    FILE *file = fopen(argv[1], "rb");
    if (!file)
        return 3;
    MantiModel model = {0};
    int result = 3;
    float *work = NULL;
    long bytes = -1;
    if (!fseek(file, 0, SEEK_END))
        bytes = ftell(file);
    if (bytes < 0 || fseek(file, 0, SEEK_SET))
        goto done;

    // Simulate a source that ends early after reporting a valid file length.
    if (getenv("MANTI_TEST_SHORT"))
        ++bytes;
    if (manti_model_load(&model, read_exact, file, (uint64_t)bytes)) {
        // Rejection must leave ownership empty before the caller cleans up.
        if (!model.weights && !model.layers && !model.decoder.embedding)
            result = 2;
        goto done;
    }

    // The greedy workspace includes space for the prefix logits.
    const MantiDecoder *m = &model.decoder;
    int scores_only = !strcmp(argv[2], "--scores");
    uint32_t ids[516], eos = scores_only ? 0 : (uint32_t)strtoul(argv[2], NULL, 10);
    size_t length = (size_t)argc - 3;
    for (size_t i = 0; i < length; ++i)
        ids[i] = (uint32_t)strtoul(argv[i+3], NULL, 10);
    size_t prefix = length + 3 < m->context_limit ? length + 3 : m->context_limit;
    if (length > m->context_limit)
        goto done;
    size_t count = manti_greedy_scratch_f32(m, scores_only ? length : prefix);
    size_t scores = length * m->vocab_size;
    if (count <= scores || !(work = malloc(count * sizeof(float))) ||
        manti_decoder_forward_f32(work, scores, ids, length, m,
                                  work + scores, count - scores))
        goto done;
    // Row i predicts the token following input i. Avoid an extra greedy
    // pass and decimal rounding when measuring held-out log loss.
    if (scores_only) {
        for (size_t i = 0; i < scores; ++i)
            printf("%a ", work[i]);
        puts("");
        result = 0;
        goto done;
    }
    for (size_t i = 0; i < scores; ++i)
        printf("%.9g ", work[i]);
    puts("");

    if (manti_greedy_f32(ids, sizeof ids / sizeof *ids, &length, 4, eos, m, work, count) < 0)
        goto done;
    for (size_t i = 0; i < length; ++i)
        printf("%u ", (unsigned)ids[i]);
    puts("");
    result = 0;

done:
    free(work);
    manti_model_free(&model);
    manti_model_free(&model);
    fclose(file);
    return result;
}
