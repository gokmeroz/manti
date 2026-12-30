/* Run the PSP benchmark and file adapter against local host files and an optional fault.
 * Verify path, access, cleanup and the lifetime of both loaded objects. */
#include <pspkernel.h>
#include "bench.h"
#include "files.h"
#include "generate.h"
#include "parity.h"
#include <pspiofilemgr.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <malloc.h>
#undef malloc
#include <pspsysmem.h>
#include "manti/detokenize.h"

static FILE *file;
static int opened, closed;
static const char *paths[4], *fault;

/* Inject a clock change after generation without touching hardware. */
int scePowerGetCpuClockFrequencyInt(void)
{
    static int readings;
    return !strcmp(fault, "clock") && readings++ ? 221 : 222;
}

/* Each trial measures two loads and four timestamps per prompt. Start
 * near the 32-bit boundary and vary durations out of order across trials. */
uint64_t sceKernelGetSystemTimeWide(void)
{
    static const unsigned delta[] = {1, 40000, 1, 1000, 1, 10000, 500, 60000,
                                      1, 30000, 500, 75000};
    static const unsigned factor[] = {2, 3, 1};
    static unsigned call;
    static uint64_t now = UINT32_MAX - 100;
    unsigned i = call % 12;
    unsigned multiplier = factor[(call / 12) % 3];
    ++call;
    if (i == 1 && !strcmp(fault, "load_timer"))
        return now;
    if (i == 5 && !strcmp(fault, "timer"))
        return now - 1;
    if (i == 7 && !strcmp(fault, "decode_timer"))
        return now;
    now += delta[i] * multiplier;
    return now;
}

/* Simulate a high heap reading followed by a lower one. Partition
 * figures stay constant so the test can detect swapped columns. */
static size_t heap_used = 100;
struct mallinfo mallinfo(void)
{
    // Give each reload a distinct reading to detect stale cleanup reports.
    if (!strcmp(fault, "benchmark"))
        heap_used = 100 + closed;
    return (struct mallinfo){heap_used, 1000 - heap_used};
}

unsigned sceKernelTotalFreeMemSize(void) { return 8000; }
unsigned sceKernelMaxFreeMemSize(void) { return 5000; }

/* Fail only the workspace request, after the real files are resident. */
static unsigned requests;
void *test_buffer_malloc(size_t bytes)
{
    ++requests;
    assert(bytes == sizeof(MantiBuffers) + 4742 * sizeof(float));
    return !strcmp(fault, "oom") ? NULL : malloc(bytes);
}

/* Reject writes, path changes, unexpected retries and simultaneous handles. */
SceUID sceIoOpen(const char *path, int flags, int mode)
{
    const char *expected[3] = {"ms0:/PSP/GAME/Manti/stories260K.manti",
                              "ms0:/PSP/GAME/Manti/tok512.bin"};
    // Enforce three pairs per precision with no retries or fallback.
    int quant = opened / (2 * TRIALS);
    if (quant == 1)
        expected[0] = "ms0:/PSP/GAME/Manti/stories260K-int8.manti";
    if (quant == 2)
        expected[0] = "ms0:/PSP/GAME/Manti/stories260K-int4.manti";
    int story = !strcmp(fault, "story");
    if (story) {
        expected[0] = "ms0:/PSP/GAME/MantiTestUI/manti-int8.manti";
        expected[1] = "ms0:/PSP/GAME/MantiTestUI/manti.pieces";
        expected[2] = "ms0:/PSP/GAME/MantiTestUI/manti.merges";
        assert(opened < 3);
    }
    assert(!file && opened < 6 * TRIALS && !strcmp(path, expected[story ? opened : opened % 2]));
    assert(flags == PSP_O_RDONLY && !mode);
    if (opened == 1 && !strcmp(fault, "open"))
        return -7;
    if (opened == 1 && !strcmp(fault, "missing"))
        return (int)0x80010002;
    const char *local = paths[story ? opened : opened % 2 ? 1 : quant ? quant + 1 : 0];
    if (!local)
        return (int)0x80010002;
    file = fopen(local, "rb");
    assert(file);
    return ++opened;
}

/* Simulate an invalid offset larger than 32 bits and failures in both seeks. */
SceOff sceIoLseek(SceUID fd, SceOff offset, int whence)
{
    assert(file && fd == opened && !offset);
    assert(whence == PSP_SEEK_END || whence == PSP_SEEK_SET);
    if (whence == PSP_SEEK_END && !strcmp(fault, "seek"))
        return -8;
    if (whence == PSP_SEEK_SET && !strcmp(fault, "rewind"))
        return -9;
    assert(!fseek(file, 0, whence == PSP_SEEK_END ? SEEK_END : SEEK_SET));
    SceOff position = ftell(file);
    if (whence == PSP_SEEK_END && !strcmp(fault, "large"))
        position += INT64_C(1) << 32;
    return position;
}

/* Force multiple reads for every long span, including the model header. */
int sceIoRead(SceUID fd, void *dst, unsigned size)
{
    assert(file && fd == opened && size && size <= 4096);
    if (ftell(file) > 0) {
        if (fd == 1 && !strcmp(fault, "read"))
            return -10;
        if (fd == 2 && !strcmp(fault, "eof"))
            return 0;
    }
    return (int)fread(dst, 1, size > 53 ? 53 : size, file);
}

/* Fail after parsing to exercise cleanup of fully allocated owners. */
int sceIoClose(SceUID fd)
{
    assert(file && fd == opened);
    assert(!fclose(file));
    file = NULL;
    ++closed;
    return fd == 2 && !strcmp(fault, "close") ? -11 : 0;
}

/* Run both prompts on the host with one allocation. Verify the last
 * possible ID and byte are writable before decoding shorter outputs. */
static void check_buffers(MantiFiles *pair, MantiRam *ram)
{
    MantiDecoder model = pair->model.decoder;
    assert(!manti_buffers_create(NULL));
    model.context_limit = ID_CAPACITY - 1;
    assert(!manti_buffers_create(&model));
    model = pair->model.decoder;
    model.width = SIZE_MAX;
    assert(!manti_buffers_create(&model));
    assert(!requests);

    MantiBuffers *b = manti_buffers_create(&pair->model.decoder);
    assert(requests == 1);
    if (!strcmp(fault, "oom")) {
        assert(!b);
        return;
    }
    // 6 rows of 512 scores, 3 residual arrays and attention workspace.
    assert(b && b->count == 6 * 512 + 3 * 6 * 64 + 128 + 6 * 65);
    assert(sizeof b->text == 49 && sizeof b->ids == 28);
    assert(!b->ids[6] && !b->text[48] && b->scratch[b->count - 1] == 0);
    heap_used = 700;
    manti_ram_sample(ram, "Buffers");
    MantiTrial trial = {0};
    // Exercise the same entry point as the PSP. A one-float shortfall
    // still fits the first prompt, but the second must stop with an error.
    assert(manti_generate_prompts(NULL, pair->vocab, b, &trial) < 0);
    assert(manti_generate_prompts(&pair->model.decoder, NULL, b, &trial) < 0);
    assert(manti_generate_prompts(&pair->model.decoder, pair->vocab, NULL, &trial) < 0);
    if (!strcmp(fault, "invalid_text")) {
        assert(manti_generate_prompts(&pair->model.decoder, pair->vocab, b, &trial) < 0);
        free(b);
        return;
    }
    if (!strcmp(fault, "short_scratch")) {
        --b->count;
        assert(manti_generate_prompts(&pair->model.decoder, pair->vocab, b, &trial) < 0);
        free(b);
        return;
    }
    assert(!manti_generate_prompts(&pair->model.decoder, pair->vocab, b, &trial));

    // Retain the separate Step 18 check of decoded bytes after buffer reuse.
    for (size_t n = 1; n <= 3; n += 2) {
        const uint32_t prompt[] = {1, 4, 7};
        size_t length = n, bytes;
        memcpy(b->ids, prompt, n * sizeof *prompt);
        assert(manti_greedy_f32(b->ids, ID_CAPACITY, &length, NEW_TOKENS, 2,
                                &pair->model.decoder, b->scratch, b->count)
               == MANTI_GREEDY_BUDGET);
        assert(length == n + NEW_TOKENS);
        assert(!manti_detokenize(pair->vocab, b->ids, length,
                                 b->text, sizeof b->text, &bytes));
        printf("Host text ");
        for (size_t i = 0; i < bytes; ++i)
            printf("%02x", (unsigned)b->text[i]);
        putchar('\n');
    }
    assert(requests == 1);
    free(b);
    heap_used = 100;
    manti_ram_sample(ram, "Files");
    assert(ram->peak_used == 700);
}

/* A progress repaint must advance and refer only to the model. */
static unsigned progress_bytes;
static void story_progress(unsigned done, unsigned total)
{
    assert(total == 16684608 && progress_bytes < done && done <= total);
    progress_bytes = done;
}

/* Exit 2 for an expected rejection. A crash or assertion is a test failure. */
int main(int argc, char **argv)
{
    assert(argc >= 4 && argc <= 6);
    paths[2] = argc >= 5 ? argv[4] : NULL;
    paths[3] = argc == 6 ? argv[5] : NULL;
    paths[0] = argv[1];
    paths[1] = argv[2];
    fault = argv[3];
    // Read native host floats and IDs from the independent Python fixture.
    // Keep the measured count so a truncated last row cannot pass.
    if (!strcmp(fault, "scores") || !strcmp(fault, "scores8") || !strcmp(fault, "scores4")) {
        float scores[1536];
        PromptTiming sample = {0};
        sample.generated = fread(sample.ids, sizeof(uint32_t), NEW_TOKENS, stdin);
        size_t count = fread(scores, sizeof(float), 1536, stdin);
        int profile = !strcmp(fault, "scores4") ? MANTI_INT4 :
                      !strcmp(fault, "scores8") ? MANTI_INT8 : MANTI_FP32;
        return manti_check_prompt(profile, 1, scores, count, &sample) ? 2 : 0;
    }
    // Disagree on just the last ID. A mixed result must have no rates.
    if (!strcmp(fault, "mismatch")) {
        MantiTrial trials[TRIALS] = {0};
        for (int i = 0; i < TRIALS; ++i) {
            trials[i].model_us = trials[i].vocab_us = 1;
            for (int p = 0; p < PROMPTS; ++p)
                trials[i].prompts[p] = (PromptTiming){1, 2, 3, 4, {1, 2, 3, 4}, 0, {0}};
        }
        trials[2].prompts[1].ids[3] = 5;
        assert(manti_timing_report(trials) < 0);
        return 0;
    }
    // Run the complete application, including reloads, page changes and
    // cleanup. Faults must stop the benchmark before the second trial.
    if (!strcmp(fault, "benchmark") || !strcmp(fault, "bad8") || !strcmp(fault, "bad4") ||
        !strcmp(fault, "clock") || strstr(fault, "timer")) {
        manti_bench_run();
        assert(!file && opened == closed);
        assert(opened == (!strcmp(fault, "benchmark") ? 18 :
                          !strcmp(fault, "bad4") ? 13 :
                          !strcmp(fault, "bad8") ? 7 :
                          !strcmp(fault, "load_timer") ? 1 : 2));
        return 0;
    }
    MantiTrial trial = {0};
    MantiFiles pair = {0};
    MantiRam ram = {0};
    if (!strcmp(fault, "story")) {
        int result = manti_story_load(&pair, &ram, story_progress);
        assert(!file && opened == closed && pair.name);
        if (!result) {
            assert(opened == 3 && pair.encoder && pair.pieces && !pair.vocab && ram.sampled);
            assert(progress_bytes == 16684608 && pair.model.decoder.profile == MANTI_INT8);
            manti_files_free(&pair);
        } else {
            printf("Problem %d %s\n", (int)pair.problem, pair.name);
        }
        assert(!pair.encoder && !pair.pieces && !pair.model.weights && !pair.model.layers);
        return result ? 2 : 0;
    }
    int result = manti_files_load(&pair, &ram, &trial);
    assert(!file && opened == closed);
    if (!result) {
        size_t length;
        assert(opened == 2 && pair.model.decoder.width == 64);
        assert(pair.model.decoder.embedding == pair.model.weights);
        assert(pair.model.decoder.layers[0].attention_norm);
        assert(manti_vocab_piece(pair.vocab, 403, &length) && length);
        check_buffers(&pair, &ram);
        manti_files_free(&pair);
    }
    // The problem screen needs a cause exactly when the load failed.
    assert(!result == (pair.problem == FILES_OK) && pair.name);
    if (result)
        printf("Problem %d %s 0x%08X\n", (int)pair.problem, pair.name, (unsigned)pair.code);
    assert(!pair.vocab && !pair.model.weights && !pair.model.layers);
    assert(!pair.model.decoder.embedding);
    return result ? 2 : 0;
}
