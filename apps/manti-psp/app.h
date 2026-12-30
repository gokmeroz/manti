/* Screens and button handling for the PSP application.
 * Portable: main.c supplies buttons and copies the canvas to the display. */
#ifndef MANTI_PSP_APP_H
#define MANTI_PSP_APP_H

#include "canvas.h"
#include "files.h"
#include "story.h"

/* Newly pressed buttons only. A held button must not repeat an action. */
enum {
    PRESS_CROSS = 1, PRESS_CIRCLE = 2, PRESS_TRIANGLE = 4, PRESS_UP = 8, PRESS_DOWN = 16,
    PRESS_SELECT = 32
};

typedef enum {
    SCREEN_LOADING, SCREEN_HOME, SCREEN_STORY, SCREEN_CHECK, SCREEN_PROBLEM, SCREEN_STATS,
    SCREEN_INPUT_ERROR, SCREEN_OPENING_IDS, SCREEN_METRICS
} MantiScreen;

/* What main.c must do after an update. LOAD and CHECK need the platform. */
typedef enum { APP_IDLE, APP_REDRAW, APP_LOAD, APP_CHECK, APP_TYPE } MantiAction;

/* Times are microseconds of active writing. Zero denotes an absent reading. */
typedef struct {
    uint64_t active_us, first_word_us, first_token_us, last_token_us;
    unsigned tokens;
} StoryTimes;

/* Zero-initialize. Story is borrowed and must be set on the home and story
 * screens. Files also owns the encoder used for keyboard input. */
typedef struct {
    MantiScreen screen;
    unsigned selected;     // Highlighted opening. Kept when returning home.
    size_t scroll;         // Lines above the end of the story.
    MantiStory *story;
    const MantiFiles *files;
    unsigned load_percent;
    uint64_t load_us;
    int cpu, bus;
    MantiRam ready;  // Single sample after loading all assets and the cache.
    MantiRam ram;    // Extrema since starting this story, including pauses at frame boundaries.
    StoryTimes times;
    MantiInput input_error;
    int keyboard_code, typed;
    uint16_t draft[OSK_UNITS];  // Keep rejected input available for editing.
} MantiApp;

/* Apply one set of presses. While a story is being written, also process
 * one ID, so this call can take about two seconds at any story length. */
MantiAction manti_app_update(MantiApp *app, unsigned pressed);

/* Complete APP_TYPE with a negative SDK error, 1 for cancel or 0 for OK.
 * Only OK reads the output field. */
void manti_app_typed(MantiApp *app, int result, const uint16_t input[OSK_UNITS]);

/* Record the interval through the frame swap, excluding time spent paused. */
void manti_app_presented(MantiApp *app, uint64_t elapsed_us);

/* Paint the complete current screen. */
void manti_app_draw(const MantiApp *app, MantiCanvas *canvas);

#endif
