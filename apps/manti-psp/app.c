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
    MAX_LINES = STORY_IDS * 7
};

/* Shared scratch for wrapping. Every byte could be a newline. */
static MantiLine lines[MAX_LINES];

static size_t wrap_story(const MantiStory *s)
{
    return manti_wrap(&manti_font_body, (const char *)s->text, s->bytes, TEXT_WIDTH,
                      lines, MAX_LINES);
}

/* Move through the menu in a loop, as the PSP system menus do not require
 * the user to find the end of a list. */
static MantiAction update_home(MantiApp *app, unsigned pressed)
{
    if (pressed & PRESS_CROSS) {
        // Show the opening before the first forward pass delays the display.
        manti_story_begin(app->story, app->selected);
        app->scroll = 0;
        app->screen = SCREEN_STORY;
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
    case SCREEN_PROBLEM:
        return pressed & PRESS_CROSS ? APP_LOAD : APP_IDLE;
    default:
        return APP_IDLE;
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
    // Name the external model. It is not Mantı's own checkpoint.
    put_right(c, 17, "Test model: stories260K", MUTED);
    put_right(c, 33, "by Andrej Karpathy", MUTED);
    put(c, &manti_font_body, MARGIN, 61, "How should the story begin?", TAN);
    for (unsigned i = 0; i < MANTI_STARTERS; ++i) {
        int y = 90 + (int)i * 29, chosen = i == app->selected;
        manti_fill_round(c, MARGIN - 10, y, TEXT_WIDTH + 20, 26, 8, chosen ? SAFFRON : PANEL);
        int x = put(c, &manti_font_body, MARGIN + 4, y + 1, manti_starter_text(i),
                    chosen ? INK : DOUGH);
        put(c, &manti_font_body, x, y + 1, "...", chosen ? INK : MUTED);
    }
    int x = hint(c, MARGIN, ICON_CROSS, "Write this story");
    x = hint(c, x, ICON_DPAD, "Choose");
    hint(c, x, ICON_TRIANGLE, "Hardware check");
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
    snprintf(words, sizeof words, "%u words", manti_story_words(s));
    put(c, &manti_font_small, MARGIN, 10, status[s->state], SAFFRON);
    put_right(c, 10, words, MUTED);
    // The bar shows how much of the maximum length has been used. A finished
    // story fills it, even if it ended before the limit.
    size_t used = s->state == STORY_ENDED || s->state == STORY_FULL ? STORY_IDS : s->length;
    manti_fill(c, MARGIN, 32, TEXT_WIDTH, 3, PANEL);
    manti_fill(c, MARGIN, 32, (int)(TEXT_WIDTH * used / STORY_IDS), 3, SAFFRON);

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
    if (count > STORY_LINES)
        hint(c, x, ICON_DPAD, "Scroll");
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
                  "PSP/GAME/Manti, then try again.", DOUGH);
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
    case SCREEN_PROBLEM:
        draw_problem(app, c);
        break;
    default:
        put(c, &manti_font_title, MARGIN - 2, 84, "Mant\xC4\xB1", DOUGH);
        put(c, &manti_font_body, MARGIN, 140, "Getting ready...", TAN);
        break;
    }
}
