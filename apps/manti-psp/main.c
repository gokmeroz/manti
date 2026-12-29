/* PSP entry point: display, buttons, HOME and the lifetime of the model.
 * Screens live in app.c and the hardware check in bench.c. The application
 * reads only local files. It writes nothing and changes no clocks. */
#include <pspkernel.h>
#include <pspctrl.h>
#include <pspdisplay.h>
#include <pspge.h>
#include <psppower.h>
#include <stdlib.h>
#include <string.h>
#include "app.h"
#include "bench.h"

PSP_MODULE_INFO("Manti", PSP_MODULE_USER, 0, 0);
PSP_MAIN_THREAD_ATTR(PSP_THREAD_ATTR_USER);
/* Step 39 INT8 peaked at 18,847,912 bytes. Retain its 22 MiB heap for the
 * weights, pieces, cache, story and libc. The canvas lives outside the heap. */
PSP_HEAP_SIZE_KB(22528);
static MantiApp app;

/* The display needs rows of 512 pixels. The debug screen owns page 0 of
 * video memory, so the interface alternates between pages 1 and 2. */
enum { STRIDE = 512, PAGE_BYTES = STRIDE * CANVAS_HEIGHT * 4 };
static uint32_t pixels[CANVAS_WIDTH * CANVAS_HEIGHT];

static int exit_requested(int arg1, int arg2, void *common)
{
    (void)arg1;
    (void)arg2;
    (void)common;
    sceKernelExitGame();
    return 0;
}

/* Handle HOME in its own thread. The main thread can spend seconds in one
 * forward pass and could not answer the request during that time. */
static int exit_thread(SceSize args, void *argp)
{
    (void)args;
    (void)argp;
    int id = sceKernelCreateCallback("MantiExit", exit_requested, NULL);
    if (id >= 0 && sceKernelRegisterExitCallback(id) >= 0)
        sceKernelSleepThreadCB();
    return 0;
}

/* Collect presses since the last call. The driver latches them on each
 * display frame, so a tap during a forward pass is not lost. */
static unsigned read_presses(void)
{
    static const struct { unsigned psp, press; } map[] = {
        {PSP_CTRL_CROSS, PRESS_CROSS}, {PSP_CTRL_CIRCLE, PRESS_CIRCLE},
        {PSP_CTRL_TRIANGLE, PRESS_TRIANGLE}, {PSP_CTRL_UP, PRESS_UP},
        {PSP_CTRL_DOWN, PRESS_DOWN}
    };
    SceCtrlLatch latch;
    unsigned pressed = 0;
    if (sceCtrlReadLatch(&latch) <= 0)
        return 0;
    for (size_t i = 0; i < sizeof map / sizeof *map; ++i)
        if (latch.uiMake & map[i].psp)
            pressed |= map[i].press;
    return pressed;
}

/* Copy to the hidden page through its uncached address, then swap at the
 * next vertical blank. Wait for the swap before the old page is reused. */
static void present(const MantiApp *app)
{
    static int page;
    MantiCanvas canvas = {pixels};
    manti_app_draw(app, &canvas);
    page = !page;
    unsigned char *target = (unsigned char *)
        ((uintptr_t)sceGeEdramGetAddr() | 0x40000000) + (1 + page) * PAGE_BYTES;
    for (int y = 0; y < CANVAS_HEIGHT; ++y)
        memcpy(target + y * STRIDE * 4, pixels + y * CANVAS_WIDTH, CANVAS_WIDTH * 4);
    sceDisplaySetFrameBuf(target, STRIDE, PSP_DISPLAY_PIXEL_FORMAT_8888,
                          PSP_DISPLAY_SETBUF_NEXTVSYNC);
    sceDisplayWaitVblankStart();
}

/* The story borrows the model, so release it first. */
static void unload(MantiApp *app, MantiFiles *files)
{
    manti_story_free(app->story);
    app->story = NULL;
    manti_files_free(files);
}

/* The PSP runs a single foreground load. Only repaint at read milestones. */
static void progress(unsigned done, unsigned total)
{
    app.load_percent = (unsigned)((uint64_t)done * 100 / total);
    present(&app);
}

/* Include validation, pieces and cache construction in startup time. */
static void load(MantiFiles *files)
{
    app.screen = SCREEN_LOADING;
    app.load_percent = 0;
    app.ram = (MantiRam){0};
    present(&app);
    uint64_t start = sceKernelGetSystemTimeWide();
    memset(files, 0, sizeof *files);
    if (manti_story_load(files, &app.ram, progress)) {
        app.screen = SCREEN_PROBLEM;
    } else if (!(app.story = manti_story_create(&files->model.decoder, files->pieces))) {
        unload(&app, files);
        files->problem = FILES_MEMORY;
        app.screen = SCREEN_PROBLEM;
    } else {
        // Only story mode uses the timer seed. The hardware check stays greedy.
        manti_story_vary(app.story, (uint32_t)sceKernelGetSystemTimeWide());
        app.screen = SCREEN_HOME;
        manti_ram_sample(&app.ram, NULL);
        app.load_us = sceKernelGetSystemTimeWide() - start;
    }
    read_presses();  // Ignore presses made while loading.
}

/* HOME has its own callback. Measure only active intervals, through display
 * of each new frame, so leaving a story paused never lowers its rate. */
int main(void)
{
    static MantiFiles files;
    app.files = &files;

    SceUID thread = sceKernelCreateThread("MantiExit", exit_thread, 0x11, 4096,
                                          PSP_THREAD_ATTR_USER, NULL);
    if (thread >= 0)
        sceKernelStartThread(thread, 0, NULL);
    sceCtrlSetSamplingCycle(0);
    sceCtrlSetSamplingMode(PSP_CTRL_MODE_DIGITAL);
    sceDisplaySetMode(PSP_DISPLAY_MODE_LCD, CANVAS_WIDTH, CANVAS_HEIGHT);

    // HOME ends the process, so this loop has no exit of its own.
    load(&files);
    present(&app);
    SceInt64 last_frame = 0;
    for (;;) {
        unsigned pressed = read_presses();
        SceInt64 start = last_frame ? last_frame : sceKernelGetSystemTimeWide();
        MantiAction action = manti_app_update(&app, pressed);
        if (action == APP_IDLE) {
            sceDisplayWaitVblankStart();
            continue;
        }
        if (action == APP_CHECK) {
            // The benchmark measures heap use from an empty start.
            unload(&app, &files);
            manti_bench_run();
        }
        if (action == APP_CHECK || action == APP_LOAD)
            load(&files);
        // Keep the screen on while a story is written without button presses.
        int writing = app.screen == SCREEN_STORY && app.story->state == STORY_WRITING;
        if (writing)
            scePowerTick(PSP_POWER_TICK_ALL);
        present(&app);
        if (last_frame || writing) {
            SceInt64 now = sceKernelGetSystemTimeWide();
            if (now > start)
                manti_app_presented(&app, (uint64_t)(now - start));
            manti_ram_sample(&app.ram, NULL);
            app.cpu = scePowerGetCpuClockFrequencyInt();
            app.bus = scePowerGetBusClockFrequencyInt();
            last_frame = writing ? now : 0;
        }
    }
}
