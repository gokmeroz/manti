/* Drive the PSP interface on the host with real drawing and generation code.
 * Usage: runner MODEL PIECES SCRIPT [FOLDER]. Each script letter is one step:
 * x o t u d press a button, . waits, w writes until the story stops,
 * s saves the screen to FOLDER as a numbered PPM image, 0-5 show a problem.
 * k presses SELECT. i reads a zero-terminated UTF-16LE response from stdin,
 * c cancels and e simulates an SDK error. MANTI_MERGES overrides the table.
 * r enables the PSP sampling preset with seed zero for replay.
 * l and v render reading and validation, h returns to the menu.
 * f freezes the synthetic prompt clock to simulate a timer failure.
 * m checks timing arithmetic with a test interval, without using a host clock.
 * After each step, print the screen, selection, scroll, state, ID count and
 * the story bytes in hexadecimal. */
#include "app.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Simulate 250 ms per forward. Never use host timings as PSP evidence. */
static int frozen;
static uint64_t test_clock(void)
{
    static uint64_t now;
    if (!frozen)
        now += 250000;
    return now;
}

static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, source) == bytes ? 0 : -1;
}

static FILE *open_input(const char *path, uint64_t *bytes)
{
    FILE *file = fopen(path, "rb");
    assert(file && !fseek(file, 0, SEEK_END));
    *bytes = (uint64_t)ftell(file);
    rewind(file);
    return file;
}

/* Draw every step, even when it is not saved, so sanitizers see all pages. */
static void save(const MantiCanvas *canvas, const char *folder, int index)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%02d.ppm", folder, index);
    FILE *file = fopen(path, "wb");
    assert(file);
    fprintf(file, "P6 %d %d 255\n", CANVAS_WIDTH, CANVAS_HEIGHT);
    for (int i = 0; i < CANVAS_WIDTH * CANVAS_HEIGHT; ++i) {
        uint32_t p = canvas->pixels[i];
        unsigned char rgb[] = {p & 255, p >> 8 & 255, p >> 16 & 255};
        assert(p >> 24 == 255 && fwrite(rgb, 1, 3, file) == 3);
    }
    assert(!fclose(file));
}

int main(int argc, char **argv)
{
    assert(argc == 4 || argc == 5);
    MantiFiles files = {0};
    uint64_t bytes;
    FILE *file = open_input(argv[1], &bytes);
    assert(!manti_model_load(&files.model, read_exact, file, bytes));
    fclose(file);
    file = open_input(argv[2], &bytes);
    files.pieces = manti_pieces_load(read_exact, file, bytes, files.model.decoder.vocab_size);
    assert(files.pieces);
    fclose(file);

    const char *merges = getenv("MANTI_MERGES");
    file = open_input(merges ? merges : "models/manti-v0.1/manti.merges", &bytes);
    files.encoder = manti_encoder_load(read_exact, file, bytes, files.model.decoder.vocab_size);
    fclose(file);
    assert(files.encoder);

    // A context below the story limit must fail before allocation.
    MantiDecoder small = files.model.decoder;
    small.context_limit = STORY_IDS - 1;
    assert(!manti_story_create(&small, files.pieces));

    MantiApp app = {0};
    app.files = &files;
    app.story = manti_story_create(&files.model.decoder, files.pieces);
    assert(app.story);
    app.story->now_us = test_clock;
    // An exact heap allocation lets the sanitizer catch drawing outside it.
    MantiCanvas canvas = {malloc(CANVAS_WIDTH * CANVAS_HEIGHT * sizeof(uint32_t))};
    assert(canvas.pixels);
    manti_app_draw(&app, &canvas);
    app.screen = SCREEN_HOME;

    static const char keys[] = "xotudk";
    int images = 0;
    for (const char *step = argv[3]; *step; ++step) {
        const char *key = strchr(keys, *step);
        MantiAction action = APP_IDLE;
        if (key) {
            action = manti_app_update(&app, 1u << (key - keys));
        } else if (*step == 'i' || *step == 'c' || *step == 'e') {
            // Simulate only the OSK boundary. All validation and encoding are real.
            uint16_t response[OSK_UNITS] = {0};
            if (*step == 'i') {
                for (size_t i = 0; i < OSK_UNITS; ++i) {
                    int low = getchar(), high = getchar();
                    assert(low >= 0 && high >= 0);
                    response[i] = (uint16_t)(low | high << 8);
                    if (!response[i])
                        break;
                }
            }
            manti_app_typed(&app, *step == 'c' ? 1 : *step == 'e' ? -42 : 0, response);
            action = APP_REDRAW;
        } else if (*step == '.') {
            action = manti_app_update(&app, 0);
        } else if (*step == 'r') {
            manti_story_vary(app.story, 0);
        } else if (*step == 'w') {
            while (app.story->state == STORY_WRITING)
                action = manti_app_update(&app, 0);
        } else if (*step == 'f') {
            frozen = 1;
        } else if (*step == 'm') {
            manti_app_presented(&app, 1000000);
        } else if (*step == 'l' || *step == 'v') {
            app.screen = SCREEN_LOADING;
            app.load_percent = *step == 'l' ? 40 : 100;
        } else if (*step == 'h') {
            app.screen = SCREEN_HOME;
        } else if (*step >= '0' && *step <= '5') {
            app.screen = SCREEN_PROBLEM;
            files.problem = (MantiFileProblem)(*step - '0');
            files.name = files.problem == FILES_MISSING ? "manti.pieces" : "manti-int8.manti";
            files.code = files.problem == FILES_MISSING ? (int)0x80010002 : 0;
        } else {
            assert(*step == 's' && argc == 5);
        }
        manti_app_draw(&app, &canvas);
        if (*step == 's')
            save(&canvas, argv[4], images++);
        printf("%c action=%d screen=%d selected=%u scroll=%u state=%d ids=%u cached=%u first=%u span=%u error=%d ttft=%u prefill=%u failed=%d opening=", *step,
               (int)action, (int)app.screen, app.selected, (unsigned)app.scroll,
               (int)app.story->state, (unsigned)app.story->length,
               (unsigned)manti_cache_length(app.story->cache),
               (unsigned)app.times.first_word_us,
               (unsigned)(app.times.last_token_us - app.times.first_token_us), (int)app.input_error,
               (unsigned)app.times.first_token_us, (unsigned)app.story->prefill_us,
               app.story->timer_failed);
        for (size_t i = 0; i < app.story->opening_ids; ++i)
            printf("%s%u", i ? "," : "", (unsigned)app.story->ids[i]);
        printf(" text=");
        for (size_t i = 0; i < app.story->bytes; ++i)
            printf("%02x", app.story->text[i]);
        putchar('\n');
    }
    free(canvas.pixels);
    manti_story_free(app.story);
    manti_encoder_free(files.encoder);
    manti_pieces_free(files.pieces);
    manti_model_free(&files.model);
    return 0;
}
