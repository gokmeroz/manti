/* The home, story, hardware check and problem screens. Each screen shows its
 * available buttons in the footer, in the same place and order. */
#include "app.h"
#include <stdio.h>
#include <string.h>

/* Colors follow the project artwork: dark browns, dough and saffron. */
#define DOUGH    MANTI_RGB(246, 234, 210)
#define TAN      MANTI_RGB(224, 194, 150)
#define SAFFRON  MANTI_RGB(242, 170, 52)
#define MUTED    MANTI_RGB(166, 143, 114)
#define PANEL    MANTI_RGB(58, 38, 24)
#define INK      MANTI_RGB(34, 20, 10)

enum {
    MARGIN = 28, TEXT_WIDTH = CANVAS_WIDTH - 2 * MARGIN,
    FOOTER_Y = 240, STORY_Y = 44, STORY_LINES = 8,
    MAX_LINES = STORY_BYTES
};

/* Shared scratch for wrapping. Every byte could be a newline. */
static MantiLine lines[MAX_LINES];

static size_t wrap_story(const MantiStory *s)
{
    return manti_wrap(&manti_font_body, (const char *)s->text, s->bytes, TEXT_WIDTH,
                      lines, MAX_LINES);
}

/* Count only active writing time. Keyboard time is never part of prefill. */
static void start_story(MantiApp *app, int typed)
{
    app->typed = typed;
    app->times = (StoryTimes){0};
    app->ram = (MantiRam){0};  // Exclude loading and any earlier stories.
    app->scroll = 0;
    app->screen = SCREEN_STORY;
}

/* Cancellation returns directly to the menu. An invalid draft is retained
 * for retry but cannot affect the cache, sampler or selected preset. */
void manti_app_typed(MantiApp *app, int result, const uint16_t input[OSK_UNITS])
{
    if (result > 0) {
        app->screen = SCREEN_HOME;
        return;
    }
    app->keyboard_code = result;
    app->input_error = INPUT_KEYBOARD;
    if (!result) {
        memcpy(app->draft, input, sizeof app->draft);
        app->draft[OSK_UNITS - 1] = 0;
        app->input_error = manti_story_type(app->story, app->files->encoder, app->draft);
    }
    if (app->input_error == INPUT_OK)
        start_story(app, 1);
    else
        app->screen = SCREEN_INPUT_ERROR;
}

/* Move through the menu in a loop, as the PSP system menus do not require
 * the user to find the end of a list. */
static MantiAction update_home(MantiApp *app, unsigned pressed)
{
    if (pressed & PRESS_CROSS) {
        // Show the opening before the first forward pass delays the display.
        manti_story_begin(app->story, app->selected);
        start_story(app, 0);
    } else if (pressed & PRESS_SELECT) {
        memset(app->draft, 0, sizeof app->draft);
        return APP_TYPE;
    } else if (pressed & PRESS_TRIANGLE) {
        app->screen = SCREEN_CHECK;
    } else if (pressed & PRESS_UP) {
        app->selected = (app->selected + MANTI_STARTERS - 1) % MANTI_STARTERS;
    } else if (pressed & PRESS_DOWN) {
        app->selected = (app->selected + 1) % MANTI_STARTERS;
    } else {
        return APP_IDLE;
    }
    return APP_REDRAW;
}

/* Handle a press before generating, so Stop never costs another token. */
static MantiAction update_story(MantiApp *app, unsigned pressed)
{
    MantiStory *s = app->story;
    if (s->state == STORY_WRITING) {
        if (pressed & PRESS_CIRCLE)
            manti_story_stop(s);
        else
            manti_story_step(s);
        return APP_REDRAW;
    }
    if (pressed & PRESS_TRIANGLE) {
        app->screen = SCREEN_STATS;
        return APP_REDRAW;
    }
    if (pressed & PRESS_CIRCLE || (pressed & PRESS_CROSS && s->state != STORY_PAUSED)) {
        app->screen = SCREEN_HOME;
        return APP_REDRAW;
    }
    if (pressed & PRESS_CROSS) {
        app->scroll = 0;  // Follow the new text.
        manti_story_continue(s);
        return APP_REDRAW;
    }
    size_t count = wrap_story(s);
    size_t limit = count > STORY_LINES ? count - STORY_LINES : 0;
    if (pressed & PRESS_UP && app->scroll < limit)
        ++app->scroll;
    else if (pressed & PRESS_DOWN && app->scroll)
        --app->scroll;
    else
        return APP_IDLE;
    return APP_REDRAW;
}

MantiAction manti_app_update(MantiApp *app, unsigned pressed)
{
    switch (app->screen) {
    case SCREEN_HOME:
        return update_home(app, pressed);
    case SCREEN_STORY:
        return update_story(app, pressed);
    case SCREEN_CHECK:
        if (pressed & PRESS_CROSS)
            return APP_CHECK;
        if (!(pressed & PRESS_CIRCLE))
            return APP_IDLE;
        app->screen = SCREEN_HOME;
        return APP_REDRAW;
    case SCREEN_INPUT_ERROR:
        if (pressed & PRESS_CROSS)
            return APP_TYPE;
        if (!(pressed & PRESS_CIRCLE))
            return APP_IDLE;
        app->screen = SCREEN_HOME;
        return APP_REDRAW;
    case SCREEN_METRICS:
    case SCREEN_OPENING_IDS:
        if (!(pressed & PRESS_CIRCLE))
            return APP_IDLE;
        app->screen = SCREEN_STATS;
        return APP_REDRAW;
    case SCREEN_STATS:
        if (pressed & PRESS_SELECT) {
            app->screen = SCREEN_METRICS;
            return APP_REDRAW;
        }
        if (app->typed && (pressed & PRESS_CROSS)) {
            app->screen = SCREEN_OPENING_IDS;
            return APP_REDRAW;
        }
        if (!(pressed & PRESS_CIRCLE))
            return APP_IDLE;
        app->screen = SCREEN_STORY;
        return APP_REDRAW;
    case SCREEN_PROBLEM:
        return pressed & PRESS_CROSS ? APP_LOAD : APP_IDLE;
    default:
        return APP_IDLE;
    }
}

/* Count only newly displayed output. The openings often continue with a
 * comma, so time the first visible letter or digit separately from token 1. */
void manti_app_presented(MantiApp *app, uint64_t elapsed_us)
{
    StoryTimes *t = &app->times;
    const MantiStory *s = app->story;
    t->active_us += elapsed_us;
    unsigned tokens = (unsigned)(s->length - s->opening_ids);
    if (tokens == t->tokens || s->state == STORY_ENDED || s->state == STORY_FAILED)
        return;
    if (!t->tokens)
        t->first_token_us = t->active_us;
    t->tokens = tokens;
    t->last_token_us = t->active_us;
    for (size_t i = s->opening_bytes; !t->first_word_us && i < s->bytes; ++i) {
        unsigned ch = s->text[i];
        if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
            (ch >= '0' && ch <= '9'))
            t->first_word_us = t->active_us;
    }
}

static int put(MantiCanvas *c, const MantiFont *font, int x, int y, const char *text,
               uint32_t color)
{
    return manti_text(c, font, x, y, text, strlen(text), color);
}

static void put_right(MantiCanvas *c, int y, const char *text, uint32_t color)
{
    int width = manti_text_width(&manti_font_small, text, strlen(text));
    put(c, &manti_font_small, CANVAS_WIDTH - MARGIN - width, y, text, color);
}

/* Wrap a fixed message and return the y below it. */
static int paragraph(MantiCanvas *c, int y, const char *text, uint32_t color)
{
    size_t count = manti_wrap(&manti_font_body, text, strlen(text), TEXT_WIDTH,
                              lines, MAX_LINES);
    for (size_t i = 0; i < count; ++i, y += manti_font_body.line_height)
        manti_text(c, &manti_font_body, MARGIN, y, text + lines[i].start,
                   lines[i].length, color);
    return y;
}

/* One footer entry. Return the x where the next entry starts. */
static int hint(MantiCanvas *c, int x, MantiIcon icon, const char *label)
{
    static const uint32_t colors[] = {
        MANTI_RGB(143, 178, 235), MANTI_RGB(238, 128, 120),
        MANTI_RGB(120, 205, 170), TAN
    };
    x = manti_icon(c, x, FOOTER_Y + 6, icon, colors[icon]);
    return put(c, &manti_font_small, x + 7, FOOTER_Y + 6, label, DOUGH) + 22;
}

/* A slight vertical gradient, then a separate band for the buttons. */
static void background(MantiCanvas *c)
{
    for (int y = 0; y < CANVAS_HEIGHT; ++y)
        manti_fill(c, 0, y, CANVAS_WIDTH, 1,
                   MANTI_RGB(22 + y * 20 / CANVAS_HEIGHT, 14 + y * 11 / CANVAS_HEIGHT,
                             10 + y * 5 / CANVAS_HEIGHT));
    manti_fill(c, 0, FOOTER_Y, CANVAS_WIDTH, CANVAS_HEIGHT - FOOTER_Y, INK);
}

static void draw_home(const MantiApp *app, MantiCanvas *c)
{
    put(c, &manti_font_title, MARGIN - 2, 2, "Mant\xC4\xB1", DOUGH);
    put_right(c, 15, "Mantı 16.52M  /  INT8", TAN);
    put_right(c, 33, "Offline  /  V0.4", MUTED);
    put(c, &manti_font_body, MARGIN, 61, "How should the story begin?", TAN);
    for (unsigned i = 0; i < MANTI_STARTERS; ++i) {
        int y = 90 + (int)i * 29, chosen = i == app->selected;
        manti_fill_round(c, MARGIN - 10, y, TEXT_WIDTH + 20, 26, 8, chosen ? SAFFRON : PANEL);
        int x = put(c, &manti_font_body, MARGIN + 4, y + 1, manti_starter_text(i),
                    chosen ? INK : DOUGH);
        put(c, &manti_font_body, x, y + 1, "...", chosen ? INK : MUTED);
    }
    int x = hint(c, MARGIN, ICON_CROSS, "Write");
    x = hint(c, x, ICON_DPAD, "Choose");
    x = hint(c, x, ICON_TRIANGLE, "Check");
    put(c, &manti_font_small, x, FOOTER_Y + 6, "SELECT  Type opening", DOUGH);
}

/* Color the chosen opening differently from the generated continuation. */
static void draw_story(const MantiApp *app, MantiCanvas *c)
{
    static const char *const status[] = {
        "Paused", "Writing...", "The end", "The end (longest story for now)",
        "Something went wrong while writing"
    };
    const MantiStory *s = app->story;
    char words[24];
    int reading = s->state == STORY_WRITING && s->length == s->opening_ids;
    size_t read = manti_cache_length(s->cache);
    if (reading)
        snprintf(words, sizeof words, "%u%%", (unsigned)(100 * read / s->opening_ids));
    else
        snprintf(words, sizeof words, "%u words", manti_story_words(s));
    put(c, &manti_font_small, MARGIN, 10,
        reading ? "Reading your opening..." : status[s->state], SAFFRON);
    put_right(c, 10, words, MUTED);
    // The bar shows how much of the maximum length has been used. A finished
    // story fills it, even if it ended before the limit.
    size_t used = s->state == STORY_ENDED || s->state == STORY_FULL ? STORY_IDS : s->length;
    // During prefill, progress measures the opening instead of story length.
    int width = reading ? (int)(TEXT_WIDTH * read / s->opening_ids) :
                          (int)(TEXT_WIDTH * used / STORY_IDS);
    manti_fill(c, MARGIN, 32, TEXT_WIDTH, 3, PANEL);
    manti_fill(c, MARGIN, 32, width, 3, SAFFRON);

    size_t count = wrap_story(s);
    size_t top = count > STORY_LINES ? count - STORY_LINES : 0;
    top -= app->scroll < top ? app->scroll : top;
    int x = MARGIN, y = STORY_Y;
    for (size_t i = top; i < count && i < top + STORY_LINES; ++i) {
        const char *text = (const char *)s->text + lines[i].start;
        size_t length = lines[i].length, opening = 0;
        if (lines[i].start < s->opening_bytes) {
            opening = s->opening_bytes - lines[i].start;
            if (opening > length)
                opening = length;
        }
        y = STORY_Y + (int)(i - top) * manti_font_body.line_height;
        x = manti_text(c, &manti_font_body, MARGIN, y, text, opening, SAFFRON);
        x = manti_text(c, &manti_font_body, x, y, text + opening, length - opening, DOUGH);
    }
    if (s->state == STORY_WRITING) {
        manti_fill(c, x + 2, y + 5, 7, 15, SAFFRON);
        hint(c, MARGIN, ICON_CIRCLE, "Stop");
        return;
    }
    x = MARGIN;
    if (s->state == STORY_PAUSED) {
        x = hint(c, x, ICON_CROSS, "Keep going");
        x = hint(c, x, ICON_CIRCLE, "New story");
    } else {
        x = hint(c, x, ICON_CROSS, "New story");
    }
    x = hint(c, x, ICON_TRIANGLE, "Stats");
    if (count > STORY_LINES)
        hint(c, x, ICON_DPAD, "Scroll");
}

/* Keep measurements off the reading page. A dash means no sample yet. */
static void stat(MantiCanvas *c, int row, const char *name, const char *value)
{
    int y = 45 + row * 23;
    put(c, &manti_font_small, MARGIN, y, name, TAN);
    put_right(c, y, value, DOUGH);
}

/* Load and first word are displayed in seconds, with millisecond resolution. */
static void duration(MantiCanvas *c, int row, const char *label, uint64_t us)
{
    char value[40];
    snprintf(value, sizeof value, "%u.%03u s", (unsigned)(us / 1000000),
             (unsigned)(us / 1000 % 1000));
    stat(c, row, label, us ? value : "-");
}

/* Keep allocator and partition readings separate. Report the post-first
 * token count alongside its elapsed time to allow independent rate checks. */
static void draw_stats(const MantiApp *app, MantiCanvas *c)
{
    char value[64];
    const StoryTimes *t = &app->times;
    put(c, &manti_font_body, MARGIN, 10, "Mantı INT8  /  Story stats", SAFFRON);
    snprintf(value, sizeof value, "%d / %d MHz", app->cpu, app->bus);
    put_right(c, 14, app->cpu > 0 && app->bus > 0 ? value : "-", MUTED);
    duration(c, 0, "Load", app->load_us);
    duration(c, 1, "First word", t->first_word_us);
    uint64_t span = t->last_token_us - t->first_token_us;
    if (t->tokens > 1 && span) {
        unsigned rate = (unsigned)((t->tokens - 1) * 1000000000ULL / span);
        snprintf(value, sizeof value, "%u token%s at %u.%03u tokens/s",
                 t->tokens - 1, t->tokens == 2 ? "" : "s", rate / 1000, rate % 1000);
        stat(c, 2, "After first token", value);
    } else {
        stat(c, 2, "After first token", "-");
    }
    duration(c, 3, "Writing time after first token", span);
    const MantiRam *ram = &app->ram;
    unsigned readings[] = {(unsigned)ram->peak_used, ram->min_arena,
                           ram->min_free, ram->min_largest};
    const char *labels[] = {"Peak heap used", "Least free in heap arena",
                            "Least free in user partition", "Largest free block (minimum)"};
    for (int i = 0; i < 4; ++i) {
        snprintf(value, sizeof value, "%u bytes", readings[i]);
        stat(c, 4 + i, labels[i], ram->sampled ? value : "-");
    }
    int x = hint(c, MARGIN, ICON_CIRCLE, "Back to story");
    if (app->typed)
        x = hint(c, x, ICON_CROSS, "Opening IDs");
    put(c, &manti_font_small, x, FOOTER_Y + 6, "SELECT  Details", DOUGH);
}

/* The first stats page reports the current story. This page adds the
 * post-load baseline and timing boundaries needed for a physical trial. */
static void draw_metrics(const MantiApp *app, MantiCanvas *c)
{
    const MantiStory *s = app->story;
    const MantiRam *ready = &app->ready;
    char value[64];
    put(c, &manti_font_body, MARGIN, 10, "Story details", SAFFRON);
    snprintf(value, sizeof value, "Seed %u", (unsigned)(s->next_seed - 1u));
    put_right(c, 14, value, TAN);
    snprintf(value, sizeof value, "%u / %u", (unsigned)s->opening_ids,
             (unsigned)manti_cache_length(s->cache));
    stat(c, 0, "Opening IDs / cached positions", value);
    duration(c, 1, "First token", app->times.first_token_us);
    // Do not publish partial prefill or treat a failed timer as zero speed.
    int complete = !s->timer_failed && s->prefill_us &&
                   manti_cache_length(s->cache) >= s->opening_ids;
    duration(c, 2, "Prefill", complete ? s->prefill_us : 0);
    if (complete) {
        uint64_t rate = s->opening_ids * 1000000000ULL / s->prefill_us;
        snprintf(value, sizeof value, "%u.%03u tokens/s",
                 (unsigned)(rate / 1000), (unsigned)(rate % 1000));
    }
    stat(c, 3, "Prefill rate", complete ? value : "-");
    unsigned readings[] = {(unsigned)ready->peak_used, ready->min_arena,
                           ready->min_free, ready->min_largest};
    const char *labels[] = {"Heap used after load", "Free arena after load",
                            "Free partition after load", "Largest block after load"};
    for (int i = 0; i < 4; ++i) {
        snprintf(value, sizeof value, "%u bytes", readings[i]);
        stat(c, 4 + i, labels[i], ready->sampled ? value : "-");
    }
    hint(c, MARGIN, ICON_CIRCLE, "Back to stats");
}

/* Show actual encoder output only in the diagnostic view. Six columns fit
 * the largest four-digit ID and six rows cover 32 tokens plus BOS. */
static void draw_ids(const MantiStory *s, MantiCanvas *c)
{
    put(c, &manti_font_body, MARGIN, 12, "Opening IDs", SAFFRON);
    put_right(c, 15, "Includes start ID 0", TAN);
    for (size_t i = 0; i < s->opening_ids; ++i) {
        char id[12];
        snprintf(id, sizeof id, "%u", (unsigned)s->ids[i]);
        put(c, &manti_font_body, MARGIN + 72 * (int)(i % 6),
            52 + 29 * (int)(i / 6), id, DOUGH);
    }
    hint(c, MARGIN, ICON_CIRCLE, "Back to stats");
}

/* Explain each rejection without exposing tokenizer details on story screens. */
static void draw_input_error(const MantiApp *app, MantiCanvas *c)
{
    static const char *const reasons[] = {
        [INPUT_EMPTY] = "The opening is empty.",
        [INPUT_LONG] = "The opening is too long.",
        [INPUT_UNSUPPORTED] = "Some characters cannot be shown.",
        [INPUT_DENSE] = "This opening needs too much space.",
        [INPUT_KEYBOARD] = "The keyboard could not open."
    };
    static const char *const help[] = {
        [INPUT_EMPTY] = "Type a few words to begin your story.",
        [INPUT_LONG] = "Shorten it to 64 characters or fewer.",
        [INPUT_UNSUPPORTED] = "Use English letters, numbers, spaces and basic punctuation.",
        [INPUT_DENSE] = "Try fewer words or simpler spelling.",
        [INPUT_KEYBOARD] = "Try again or choose an opening from the menu."
    };
    paragraph(c, 40, reasons[app->input_error], SAFFRON);
    paragraph(c, 94, help[app->input_error], DOUGH);
    if (app->keyboard_code) {
        char code[32];
        snprintf(code, sizeof code, "Error code 0x%08X", (unsigned)app->keyboard_code);
        put(c, &manti_font_small, MARGIN, 188, code, MUTED);
    }
    int x = hint(c, MARGIN, ICON_CROSS, app->keyboard_code ? "Try again" : "Edit opening");
    hint(c, x, ICON_CIRCLE, "Back to menu");
}

static void draw_check(MantiCanvas *c)
{
    put(c, &manti_font_body, MARGIN, 24, "Hardware check", SAFFRON);
    int y = paragraph(c, 58, "Tests speed, memory and accuracy on this PSP. "
                      "The results are technical and meant for development.", DOUGH);
    paragraph(c, y + 10, "Your story will be cleared. Nothing is saved or changed "
              "on the Memory Stick.", TAN);
    int x = hint(c, MARGIN, ICON_CROSS, "Run the check");
    hint(c, x, ICON_CIRCLE, "Back");
}

/* Say what happened, how to fix it, and keep the code for a bug report. */
static void draw_problem(const MantiApp *app, MantiCanvas *c)
{
    static const char *const causes[] = {
        [FILES_OK] = "The story could not be prepared.",
        [FILES_MISSING] = "A file is missing from the Memory Stick:",
        [FILES_SIZE] = "A file was not copied completely:",
        [FILES_READ] = "A file could not be read:",
        [FILES_DAMAGED] = "A file could not be loaded and may be damaged:",
        [FILES_MEMORY] = "There is not enough free memory."
    };
    const MantiFiles *f = app->files;
    int about_file = f->problem != FILES_OK && f->problem != FILES_MEMORY;
    put(c, &manti_font_body, MARGIN, 24, "Mant\xC4\xB1 can't start yet", SAFFRON);
    int y = paragraph(c, 58, causes[f->problem], DOUGH);
    if (about_file) {
        y = paragraph(c, y, f->name, SAFFRON);
        paragraph(c, y + 10, "Connect the PSP to your computer, copy this file to "
                  "PSP/GAME/MantiTestUI, then try again.", DOUGH);
    } else {
        paragraph(c, y + 10, "Press HOME to quit, then start Mant\xC4\xB1 again.", DOUGH);
    }
    if (f->code) {
        char code[40];
        snprintf(code, sizeof code, "Error code 0x%08X", (unsigned)f->code);
        put(c, &manti_font_small, MARGIN, 212, code, MUTED);
    }
    hint(c, MARGIN, ICON_CROSS, "Try again");
}

void manti_app_draw(const MantiApp *app, MantiCanvas *c)
{
    background(c);
    switch (app->screen) {
    case SCREEN_HOME:
        draw_home(app, c);
        break;
    case SCREEN_STORY:
        draw_story(app, c);
        break;
    case SCREEN_CHECK:
        draw_check(c);
        break;
    case SCREEN_METRICS:
        draw_metrics(app, c);
        break;
    case SCREEN_STATS:
        draw_stats(app, c);
        break;
    case SCREEN_INPUT_ERROR:
        draw_input_error(app, c);
        break;
    case SCREEN_OPENING_IDS:
        draw_ids(app->story, c);
        break;
    case SCREEN_PROBLEM:
        draw_problem(app, c);
        break;
    default:
        put(c, &manti_font_title, MARGIN - 2, 84, "Mant\xC4\xB1", DOUGH);
        put(c, &manti_font_body, MARGIN, 140,
            app->load_percent == 100 ? "Checking the model..." : "Loading the story model...", TAN);
        manti_fill(c, MARGIN, 181, TEXT_WIDTH, 4, PANEL);
        manti_fill(c, MARGIN, 181, (int)(TEXT_WIDTH * app->load_percent / 100), 4, SAFFRON);
        put(c, &manti_font_small, MARGIN, 246, "HOME   Quit", DOUGH);
        break;
    }
}
