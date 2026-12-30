/* PSP entry point: display, buttons, HOME and the lifetime of the model.
 * Screens live in app.c and the hardware check in bench.c. The application
 * reads only local files. It writes nothing and changes no clocks. */
#include <pspkernel.h>
#include <pspctrl.h>
#include <pspdisplay.h>
#include <pspge.h>
#include <pspgu.h>
#include <psputility.h>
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
        {PSP_CTRL_DOWN, PRESS_DOWN}, {PSP_CTRL_SELECT, PRESS_SELECT}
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

static int page;

/* The system keyboard draws through GU. Lend it only the two app pages,
 * keeping the hardware check's page zero untouched. No depth buffer needed. */
static void keyboard_display(unsigned int *list)
{
    sceGuStart(GU_DIRECT, list);
    sceGuDrawBuffer(GU_PSM_8888, (void *)PAGE_BYTES, STRIDE);
    sceGuDispBuffer(CANVAS_WIDTH, CANVAS_HEIGHT, (void *)(2 * PAGE_BYTES), STRIDE);
    sceGuOffset(2048 - CANVAS_WIDTH / 2, 2048 - CANVAS_HEIGHT / 2);
    sceGuViewport(2048, 2048, CANVAS_WIDTH, CANVAS_HEIGHT);
    sceGuScissor(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    sceGuEnable(GU_SCISSOR_TEST);
    sceGuFinish();
    sceGuSync(GU_SYNC_FINISH, GU_SYNC_WHAT_DONE);
    sceDisplayWaitVblankStart();
    sceGuDisplay(GU_TRUE);
}

/* Run the SDK dialog through shutdown before handing display and input
 * back to the story. Static storage keeps all async OSK pointers valid. */
static int keyboard(uint16_t *draft, uint16_t *output)
{
    static unsigned int list[4096] __attribute__((aligned(16)));
    static SceUtilityOskParams params;
    static SceUtilityOskData field;
    static unsigned short label[64];
    const char *title = "Story opening (up to 64 characters)";
    for (size_t i = 0; title[i]; ++i)
        label[i] = (unsigned short)title[i];
    memset(&params, 0, sizeof params);
    memset(&field, 0, sizeof field);
    memset(output, 0, OSK_UNITS * sizeof *output);
    field.language = PSP_UTILITY_OSK_LANGUAGE_DEFAULT;
    field.lines = 1;
    field.unk_24 = 1;  // Single field, as in the pinned SDK OSK sample.
    field.inputtype = PSP_UTILITY_OSK_INPUTTYPE_ALL;
    field.desc = label;
    field.intext = draft;
    field.outtext = output;
    field.outtextlength = OSK_UNITS;
    field.outtextlimit = OSK_UNITS - 1;
    params.base.size = sizeof params;
    params.base.graphicsThread = 17;
    params.base.accessThread = 19;
    params.base.fontThread = 18;
    params.base.soundThread = 16;
    params.datacount = 1;
    params.data = &field;
    int rc = sceUtilityGetSystemParamInt(PSP_SYSTEMPARAM_ID_INT_LANGUAGE, &params.base.language);
    if (rc < 0)
        return rc;
    rc = sceUtilityGetSystemParamInt(PSP_SYSTEMPARAM_ID_INT_BUTTON_SWAP, &params.base.buttonSwap);
    if (rc < 0)
        return rc;

    rc = sceGuInit();
    if (rc < 0)
        return rc;
    keyboard_display(list);
    page = 1;
    rc = sceUtilityOskInitStart(&params);
    int closing = 0, update_error = 0;
    while (rc >= 0) {
        int status = sceUtilityOskGetStatus();
        if (status <= PSP_UTILITY_DIALOG_NONE) {
            rc = status < 0 ? status : params.base.result;
            break;
        }
        sceGuStart(GU_DIRECT, list);
        sceGuClearColor(MANTI_RGB(34, 20, 10));
        sceGuClear(GU_COLOR_BUFFER_BIT);
        sceGuFinish();
        sceGuSync(GU_SYNC_FINISH, GU_SYNC_WHAT_DONE);
        if (status == PSP_UTILITY_DIALOG_VISIBLE && !closing)
            rc = sceUtilityOskUpdate(1);
        if ((status == PSP_UTILITY_DIALOG_QUIT || rc < 0) && !closing) {
            update_error = rc;
            rc = sceUtilityOskShutdownStart();
            closing = 1;
        }
        sceDisplayWaitVblankStart();
        sceGuSwapBuffers();
        page = !page;
    }
    sceGuTerm();
    if (update_error < 0)
        return update_error;
    if (rc < 0)
        return rc;
    if (field.result == PSP_UTILITY_OSK_RESULT_CANCELLED || rc > 0)
        return 1;
    // An unchanged retry still refers to the initial input.
    if (field.result == PSP_UTILITY_OSK_RESULT_UNCHANGED)
        memcpy(output, draft, OSK_UNITS * sizeof *output);
    return 0;
}

/* Copy to the hidden page through its uncached address, then swap at the
 * next vertical blank. Wait for the swap before the old page is reused. */
static void present(const MantiApp *app)
{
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

/* Adapt the signed SDK timer to the portable story clock. */
static uint64_t story_clock(void)
{
    return (uint64_t)sceKernelGetSystemTimeWide();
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
        app.story->now_us = story_clock;
        app.ready = (MantiRam){0};
        manti_ram_sample(&app.ready, NULL);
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
        if (action == APP_TYPE) {
            static uint16_t output[OSK_UNITS];
            int result = keyboard(app.draft, output);
            read_presses();  // Never interpret OSK confirmation as a story button.
            manti_app_typed(&app, result, output);
            start = sceKernelGetSystemTimeWide();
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
