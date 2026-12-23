/* Benchmark the fixed stories260K prompts offline on the PSP.
 * Leave clock settings and Memory Stick contents unchanged. */
#include <pspkernel.h>
#include <pspdebug.h>
#include <pspctrl.h>
#include <psppower.h>
#include <stdlib.h>
#include "generate.h"
#include "files.h"
#include "parity.h"

PSP_MODULE_INFO("Manti", PSP_MODULE_USER, 0, 0);
PSP_MAIN_THREAD_ATTR(PSP_THREAD_ATTR_USER);
/* Request 2 MiB for the 1,040,128 weight bytes, layer views, vocabulary
 * and C library allocations. Actual headroom requires a device test. */
PSP_HEAP_SIZE_KB(2048);

/* The main thread waits in callback mode so HOME can request an exit. */
static int exit_requested(int arg1, int arg2, void *common)
{
    (void)arg1;
    (void)arg2;
    (void)common;
    sceKernelExitGame();
    return 0;
}

/* Require a release before accepting X. A held launch button must not
 * skip a page. Wait 20 ms between polls to avoid a busy loop. */
static int wait_for_cross(void)
{
    int released = 0;
    for (;;) {
        SceCtrlData pad;
        sceKernelDelayThreadCB(20000);
        int result = sceCtrlPeekBufferPositive(&pad, 1);
        if (result < 0) {
            pspDebugScreenPrintf("Controller error 0x%08X\n", (unsigned)result);
            return -1;
        }
        if (!result)
            continue;
        if (!(pad.Buttons & PSP_CTRL_CROSS))
            released = 1;
        else if (released)
            return 0;
    }
}

/* Release all inputs between trials. Keep the peak across all samples. */
static int run_trial(MantiTrial trials[TRIALS], int index, MantiRam *ram)
{
    MantiTrial *trial = &trials[index];
    int result = -1;
    const float scores[] = {-2.0f, 3.0f, 3.0f, 0.0f};
    uint32_t token;
    int ok = !manti_argmax_f32(&token, scores, 4) && token == 1;
    pspDebugScreenPrintf("Scalar token selection: %s\n", ok ? "PASS" : "FAIL");
    pspDebugScreenPrintf("Bytes    Heap used Heap free  Part free    Largest\n");
    trial->heap_start = manti_ram_sample(ram, "Start");
    MantiFiles files = {0};
    if (!ok) {
        pspDebugScreenPrintf("File check skipped.\n");
    } else if (manti_files_load(&files, ram, trial)) {
        pspDebugScreenPrintf("File load: FAIL\n");
    } else {
        const MantiDecoder *model = &files.model.decoder;
        pspDebugScreenPrintf("File load: PASS\nLayers %u, width %u, vocabulary %u\n",
                             (unsigned)model->layer_count, (unsigned)model->width,
                             (unsigned)model->vocab_size);
        // Both owners stay live while the shared workspace is in use.
        MantiBuffers *buffers = manti_buffers_create(model);
        if (buffers) {
            manti_ram_sample(ram, "Buffers");
            pspDebugScreenPrintf("Buffers: PASS  %u bytes (%u scratch floats)\n",
                                 (unsigned)(sizeof *buffers + buffers->count * sizeof(float)),
                                 (unsigned)buffers->count);
            // Read the clocks outside the measured intervals. Retain all
            // readings because the first two trial screens are cleared.
            trial->cpu_start = scePowerGetCpuClockFrequencyInt();
            trial->bus_start = scePowerGetBusClockFrequencyInt();
            pspDebugScreenPrintf("Start CPU %d MHz, bus %d MHz\n",
                                 trial->cpu_start, trial->bus_start);
            result = manti_generate_prompts(model, files.vocab, buffers, trial);
            trial->cpu_end = scePowerGetCpuClockFrequencyInt();
            trial->bus_end = scePowerGetBusClockFrequencyInt();
            pspDebugScreenPrintf("End CPU %d MHz, bus %d MHz\n",
                                 trial->cpu_end, trial->bus_end);
            if (result)
                pspDebugScreenPrintf("Prompt check failed.\n");
            // Check scores only after collecting every timed sample.
            if (!result && index == TRIALS - 1)
                manti_check_parity(model, buffers, trials);
            manti_ram_sample(ram, "Decoded");
            free(buffers);
            manti_ram_sample(ram, "Files");
        } else {
            manti_ram_sample(ram, "Failed");
            pspDebugScreenPrintf("Buffers: FAIL (size, context or allocation)\n");
        }
        manti_files_free(&files);
    }
    trial->heap_end = manti_ram_sample(ram, "End");
    pspDebugScreenPrintf("Sampled heap peak: %u bytes\n", (unsigned)ram->peak_used);
    return result;
}

/* Run all three trials without user delays. Keep the last complete report
 * visible for a photo, then display the timing table on a separate page. */
int main(void)
{
    pspDebugScreenInit();
    SceUID cb = sceKernelCreateCallback("MantiExit", exit_requested, NULL);
    int status = cb < 0 ? cb : sceKernelRegisterExitCallback(cb);
    if (status < 0)
        pspDebugScreenPrintf("HOME callback error 0x%08X\n", (unsigned)status);

    // Reload in sequence so only one model occupies the heap at a time.
    for (int int8 = 0; int8 <= 1; ++int8) {
        MantiRam ram = {0};
        MantiTrial trials[TRIALS] = {0};
        for (int i = 0; i < TRIALS; ++i) {
            if (i || int8)
                pspDebugScreenClear();
            trials[i].int8 = int8;
            pspDebugScreenPrintf("Manti v0.0 | stories260K %s | Step 26 | trial %d/%d\n",
                                 int8 ? "INT8" : "FP32", i + 1, TRIALS);
            if (run_trial(trials, i, &ram)) {
                pspDebugScreenPrintf("Trial failed. No timing summary.\n");
                goto done;
            }
        }
        pspDebugScreenPrintf("Photograph results. Press X for timings.\n");
        if (wait_for_cross())
            goto done;
        pspDebugScreenClear();
        if (manti_timing_report(trials))
            goto done;
        if (!int8) {
            pspDebugScreenPrintf("Photograph timings. Press X for INT8.\n");
            if (wait_for_cross())
                goto done;
        }
    }
done:
    pspDebugScreenPrintf("Photograph this screen. Press X to exit.\n");
    wait_for_cross();
    sceKernelExitGame();
    return 0;
}
