/* Benchmark the fixed stories260K prompts offline on the PSP. The interface
 * opens this report as the hardware check. It uses the debug text screen.
 * Leave clock settings and Memory Stick contents unchanged. */
#include "bench.h"
#include <pspkernel.h>
#include <pspdebug.h>
#include <pspctrl.h>
#include <psppower.h>
#include <stdlib.h>
#include "generate.h"
#include "files.h"
#include "parity.h"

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

/* Release all inputs between trials. Start a fresh memory record for each reload. */
static int run_trial(MantiTrial trials[TRIALS], int index)
{
    MantiTrial *trial = &trials[index];
    MantiRam *ram = &trial->memory;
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
            // A different clock invalidates comparisons across reloads and
            // precisions. Never adjust system settings to force a match.
            if (trial->cpu_start != 222 || trial->cpu_end != 222 ||
                trial->bus_start != 111 || trial->bus_end != 111) {
                pspDebugScreenPrintf("Expected 222/111 MHz. Comparison stopped.\n");
                result = -1;
            }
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
 * visible for a photo, then display the timing table on a separate page.
 * The caller must release its own model first, so heap readings start low. */
void manti_bench_run(void)
{
    pspDebugScreenInit();
    // Reload in sequence so only one model occupies the heap at a time.
    for (int profile = MANTI_FP32; profile <= MANTI_INT4; ++profile) {
        MantiTrial trials[TRIALS] = {0};
        for (int i = 0; i < TRIALS; ++i) {
            if (i || profile)
                pspDebugScreenClear();
            trials[i].profile = profile;
            pspDebugScreenPrintf("Manti V0.3 | stories260K %s | Step 28 | trial %d/%d\n",
                                 manti_profile_name(profile), i + 1, TRIALS);
            if (run_trial(trials, i)) {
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
        if (profile < MANTI_INT4) {
            pspDebugScreenPrintf("Photograph timings. Press X for %s.\n",
                                 manti_profile_name(profile + 1));
            if (wait_for_cross())
                goto done;
        }
    }
done:
    pspDebugScreenPrintf("Photograph this screen. Press X to return.\n");
    wait_for_cross();
}
