/* Desktop cache probe. Load a local model, compare each cached row with
 * full recomputation and emit JSON for a fixture, prompt or timing trial. */
#define _POSIX_C_SOURCE 200809L
#include "manti/greedy.h"
#include "manti/model.h"
#include "manti/pieces.h"
#include "manti/detokenize.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Measure the actual file size and rewind before the portable loader runs. */
static FILE *open_file(const char *name, uint64_t *bytes)
{
    FILE *file = fopen(name, "rb");
    assert(file && !fseek(file, 0, SEEK_END));
    long size = ftell(file);
    assert(size > 0 && !fseek(file, 0, SEEK_SET));
    *bytes = (uint64_t)size;
    return file;
}

/* A short file is always an error. */
static int read_exact(void *file, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, file) == bytes ? 0 : -1;
}

/* Use wall time without including file reads, allocation or parity checks. */
static uint64_t now_ns(void)
{
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

/* Decode actual greedy IDs through the matching native vocabulary reader. */
static void print_text(const char *path, size_t vocab, const uint32_t *ids, size_t n)
{
    uint64_t bytes;
    FILE *file = open_file(path, &bytes);
    unsigned char text[1024];
    size_t length;
    if (vocab == 4096) {
        MantiPieces *p = manti_pieces_load(read_exact, file, bytes, vocab);
        assert(p && !manti_pieces_decode(p, ids, n, text, sizeof text, &length));
        manti_pieces_free(p);
    } else {
        MantiVocab *v = manti_vocab_load(read_exact, file, bytes, vocab);
        assert(v && !manti_detokenize(v, ids, n, text, sizeof text, &length));
        manti_vocab_free(v);
    }
    fclose(file);
    printf(",\"text_hex\":\"");
    for (size_t i = 0; i < length; ++i)
        printf("%02x", (unsigned)text[i]);
    putchar('"');
}

/* Leave a different prefix behind, then verify reset and invalid inputs
 * do not expose it. The following full comparison checks every fresh row. */
static void bounds(MantiCache *cache, const MantiDecoder *m, float *row)
{
    MantiDecoder bad = *m;
    bad.context_limit = SIZE_MAX;
    assert(!manti_cache_create(&bad));
    bad.context_limit = 0;
    assert(!manti_cache_create(&bad) && !manti_cache_create(NULL));
    assert(!manti_cache_step(cache, 0, row, m->vocab_size));
    assert(manti_cache_step(cache, 1, row, m->vocab_size - 1) == -1);
    assert(manti_cache_step(cache, 1, NULL, m->vocab_size) == -1);
    assert(manti_cache_step(cache, UINT32_MAX, row, m->vocab_size) == -1);
    assert(manti_cache_step(NULL, 1, row, m->vocab_size) == -1);
    assert(manti_cache_length(cache) == 1);
    manti_cache_reset(cache);
    assert(!manti_cache_length(cache));
}

/* Score each next ID with a max-shifted log-sum-exp in double. Both
 * paths use identical target alignment and include the window's last ID. */
static double nll(const float *scores, const uint32_t *ids, size_t n, size_t v)
{
    double total = 0;
    for (size_t i = 0; i < n; ++i) {
        const float *row = scores + i * v;
        uint32_t best;
        assert(ids[i + 1] < v && !manti_argmax_f32(&best, row, v));
        double peak = row[best], sum = 0;
        for (size_t j = 0; j < v; ++j)
            sum += exp(row[j] - peak);
        total += log(sum) + (peak - row[ids[i + 1]]);
    }
    return total;
}

/* --quality takes n+1 teacher-forced IDs for n targets.
 * Modes: --fixture prints all scores, --time repeats the prompt to the
 * requested length, and a vocabulary path generates four greedy tokens. */
int main(int argc, char **argv)
{
    assert(argc >= 4);
    uint64_t bytes;
    FILE *file = open_file(argv[1], &bytes);
    MantiModel owner = {0};
    assert(!manti_model_load(&owner, read_exact, file, bytes));
    fclose(file);
    const MantiDecoder *m = &owner.decoder;
    MantiCache *cache = manti_cache_create(m);
    assert(cache && !manti_cache_length(cache));
    int timing = !strcmp(argv[2], "--time");
    int fixture = !strcmp(argv[2], "--fixture");
    int quality = !strcmp(argv[2], "--quality");
    int generate = !timing && !fixture && !quality;
    int first = timing ? 4 : 3;
    size_t prompt = (size_t)(argc - first - quality);
    size_t n = timing ? strtoul(argv[3], NULL, 10) : prompt + (generate ? 3 : 0);
    assert(prompt && prompt <= n && n + (size_t)generate <= m->context_limit);
    size_t v = m->vocab_size, work = manti_decoder_scratch_f32(m, n);
    assert(work && v <= UINT32_MAX);
    float *scratch = malloc(work * sizeof(float));
    float *full = malloc(n * v * sizeof(float));
    float *rows = malloc(n * v * sizeof(float));
    uint32_t *ids = malloc((n + 1) * sizeof *ids);
    assert(scratch && full && rows && ids);
    for (size_t i = 0; i < n; ++i)
        ids[i] = (uint32_t)strtoul(argv[first + i % prompt], NULL, 10);
    if (quality)
        ids[n] = (uint32_t)strtoul(argv[argc - 1], NULL, 10);
    if (fixture)
        bounds(cache, m, rows);

    // Time only the final step with the first n-1 positions already cached.
    uint64_t step = 0;
    for (size_t i = 0; i < n; ++i) {
        assert(manti_cache_length(cache) == i);
        if (i == n - 1)
            step = now_ns();
        assert(!manti_cache_step(cache, ids[i], rows + i * v, v));
        if (i == n - 1)
            step = now_ns() - step;
        if (generate && i + 1 >= prompt)
            assert(!manti_argmax_f32(&ids[i + 1], rows + i * v, v));
    }
    if (n == m->context_limit)
        assert(manti_cache_step(cache, 0, full, v) == -1);
    assert(manti_cache_length(cache) == n);

    // One full causal pass produces every reference row, including those
    // used to select the generated IDs. Check winners separately from error.
    uint64_t start = now_ns();
    assert(!manti_decoder_forward_f32(full, n * v, ids, n, m, scratch, work));
    uint64_t elapsed = now_ns() - start;
    double maximum = 0;
    for (size_t i = 0; i < n * v; ++i) {
        double error = fabs((double)rows[i] - full[i]);
        assert(isfinite(error) && error <= 1e-5 * (1 + fabs(full[i])));
        if (error > maximum)
            maximum = error;
    }
    printf("{\"kv_bytes\":%zu,\"logits\":%zu,\"max_error\":%.9g",
           manti_cache_bytes(cache), n * v, maximum);
    if (quality) {
        printf(",\"cached_nll\":%.17g,\"full_nll\":%.17g",
               nll(rows, ids, n, v), nll(full, ids, n, v));
    } else if (generate) {
        printf(",\"ids\":[");
        for (size_t i = 0; i <= n; ++i) {
            if (i >= prompt) {
                uint32_t winner;
                assert(!manti_argmax_f32(&winner, full + (i - 1) * v, v));
                assert(winner == ids[i]);
            }
            printf("%s%u", i ? "," : "", (unsigned)ids[i]);
        }
        putchar(']');
        print_text(argv[2], v, ids, n + 1);
    } else if (fixture) {
        // A reset from a full cache must restore position zero.
        manti_cache_reset(cache);
        assert(!manti_cache_step(cache, ids[0], full, v));
        assert(!memcmp(full, rows, v * sizeof(float)));
        printf(",\"scores\":[");
        for (size_t i = 0; i < n * v; ++i)
            printf("%s%.9g", i ? "," : "", rows[i]);
        putchar(']');
    } else {
        printf(",\"cached_ns\":%llu,\"full_ns\":%llu",
               (unsigned long long)step, (unsigned long long)elapsed);
    }
    puts("}");
    free(ids);
    free(rows);
    free(full);
    free(scratch);
    manti_cache_free(cache);
    manti_model_free(&owner);
    return 0;
}
