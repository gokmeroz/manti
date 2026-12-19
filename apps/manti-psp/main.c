/* Run the fixed stories260K prompts offline on the PSP.
 * Leave clock settings and Memory Stick contents unchanged. */
#include <pspkernel.h>
#include <pspdebug.h>
#include <pspctrl.h>
#include <psppower.h>
#include <stdlib.h>
#include "generate.h"
#include "files.h"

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
 * dismiss the result. Wait 20 ms between polls to avoid a busy loop. */
static void wait_for_exit(void)
{
    int released = 0;
    for (;;) {
        SceCtrlData pad;
        sceKernelDelayThreadCB(20000);
        int result = sceCtrlPeekBufferPositive(&pad, 1);
        if (result < 0) {
            pspDebugScreenPrintf("Controller error 0x%08X\n", (unsigned)result);
            return;
        }
        if (!result)
            continue;
        if (!(pad.Buttons & PSP_CTRL_CROSS))
            released = 1;
        else if (released)
            return;
    }
}

/* Record actual clocks on both sides of generation. Never change them. */
static void show_clocks(const char *stage)
{
    pspDebugScreenPrintf("%s CPU %d MHz, bus %d MHz\n", stage,
                         scePowerGetCpuClockFrequencyInt(), scePowerGetBusClockFrequencyInt());
}

/* Keep file owners and scratch live through both prompts, then release
 * them even if the decoder rejects the input or a numerical result. */
int main(void)
{
    pspDebugScreenInit();
    pspDebugScreenPrintf("Manti v0.0 | stories260K FP32 | Step 20\n");
    SceUID cb = sceKernelCreateCallback("MantiExit", exit_requested, NULL);
    int status = cb < 0 ? cb : sceKernelRegisterExitCallback(cb);
    if (status < 0)
        pspDebugScreenPrintf("HOME callback error 0x%08X\n", (unsigned)status);

    const float scores[] = {-2.0f, 3.0f, 3.0f, 0.0f};
    uint32_t token;
    int ok = !manti_argmax_f32(&token, scores, 4) && token == 1;
    pspDebugScreenPrintf("Scalar token selection: %s\n", ok ? "PASS" : "FAIL");
    // Show all measurements on one screen for the owner's photograph.
    MantiRam ram = {0};
    pspDebugScreenPrintf("Bytes    Heap used Heap free  Part free    Largest\n");
    manti_ram_sample(&ram, "Start");
    MantiFiles files = {0};
    if (!ok) {
        pspDebugScreenPrintf("File check skipped.\n");
    } else if (manti_files_load(&files, &ram)) {
        pspDebugScreenPrintf("File load: FAIL\n");
    } else {
        const MantiDecoder *model = &files.model.decoder;
        pspDebugScreenPrintf("File load: PASS\nLayers %u, width %u, vocabulary %u\n",
                             (unsigned)model->layer_count, (unsigned)model->width,
                             (unsigned)model->vocab_size);
        // Both owners stay live while the shared workspace is in use.
        MantiBuffers *buffers = manti_buffers_create(model);
        if (buffers) {
            manti_ram_sample(&ram, "Buffers");
            pspDebugScreenPrintf("Buffers: PASS  %u bytes (%u scratch floats)\n",
                                 (unsigned)(sizeof *buffers + buffers->count * sizeof(float)),
                                 (unsigned)buffers->count);
            show_clocks("Start");
            int result = manti_generate_prompts(model, files.vocab, buffers);
            show_clocks("End");
            if (result)
                pspDebugScreenPrintf("Prompt check failed.\n");
            manti_ram_sample(&ram, "Decoded");
            free(buffers);
            manti_ram_sample(&ram, "Files");
        } else {
            manti_ram_sample(&ram, "Failed");
            pspDebugScreenPrintf("Buffers: FAIL (size, context or allocation)\n");
        }
        manti_files_free(&files);
    }
    manti_ram_sample(&ram, "End");
    pspDebugScreenPrintf("Sampled heap peak: %u bytes\n", (unsigned)ram.peak_used);
    pspDebugScreenPrintf("Photograph this screen. Press X to exit.\n");
    wait_for_exit();
    sceKernelExitGame();
    return 0;
}
