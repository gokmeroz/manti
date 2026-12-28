/* Read-only physical Mantı check. Never change clocks or write to the card. */
#include <pspkernel.h>
#include <pspdebug.h>
#include <pspctrl.h>
#include <psppower.h>
#include <pspiofilemgr.h>
#include <malloc.h>
#include <stdlib.h>
#include <string.h>
#include "check.h"
#include "manti/model.h"

#ifdef CHECK39
#define STEP "39"
#else
#define STEP "36"
#endif
PSP_MODULE_INFO("MantiCheck" STEP, PSP_MODULE_USER, 1, 0);
PSP_MAIN_THREAD_ATTR(PSP_THREAD_ATTR_USER);
/* The 22 MiB heap covers INT8, pieces, a 2 MiB cache and scratch. */
PSP_HEAP_SIZE_KB(22528);

#define DIR "ms0:/PSP/GAME/Manti" STEP "/"
#define print pspDebugScreenPrintf

/* HOME must work even during a long Allegrex forward pass. */
static int quit(int a, int b, void *ctx)
{
    (void)a; (void)b; (void)ctx;
    sceKernelExitGame();
    return 0;
}

/* Register HOME independently of token generation. */
static int exit_thread(SceSize size, void *arg)
{
    (void)size; (void)arg;
    int cb = sceKernelCreateCallback("Exit", quit, NULL);
    if (cb >= 0 && sceKernelRegisterExitCallback(cb) >= 0)
        sceKernelSleepThreadCB();
    return 0;
}

/* A held launch or advance button cannot skip a result page. */
static int advance(void)
{
    int ready = 0;
    for (;;) {
        SceCtrlData pad;
        sceKernelDelayThreadCB(20000);
        int rc = sceCtrlPeekBufferPositive(&pad, 1);
        if (rc < 0)
            return 0;
        if (!rc)
            continue;
        if (pad.Buttons & PSP_CTRL_CIRCLE)
            return 0;
        if (!(pad.Buttons & PSP_CTRL_CROSS))
            ready = 1;
        else if (ready)
            return 1;
    }
}

/* Monotonic microseconds for load and inference intervals. */
static uint64_t now(void)
{
    return sceKernelGetSystemTimeWide();
}

/* Progress is printed before the timer starts. Keep the display awake. */
static int progress(unsigned token)
{
    SceCtrlData pad;
    scePowerTick(0);
    print(" %u", token + 1);
    return sceCtrlPeekBufferPositive(&pad, 1) > 0 && (pad.Buttons & PSP_CTRL_CIRCLE);
}

#ifdef CHECK39
/* Update one line without scrolling away the short-prompt results. */
static int sweep_progress(unsigned token)
{
    SceCtrlData pad;
    scePowerTick(0);
    pspDebugScreenSetXY(0, 10);
    print("Growing P1: position %3u/256   Hold O to stop", token + 1);
    return sceCtrlPeekBufferPositive(&pad, 1) > 0 && (pad.Buttons & PSP_CTRL_CIRCLE);
}
#endif

/* Collect partial reads and reject early EOF. The loader checks content CRC. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    while (bytes) {
        int got = sceIoRead(*(SceUID *)source, dst, bytes > 4096 ? 4096 : bytes);
        if (got <= 0) {
            print("Read failed: 0x%08X\n", (unsigned)got);
            return -1;
        }
        dst += got;
        bytes -= (size_t)got;
    }
    return 0;
}

/* Time open through close. Pin size before allowing any large allocation. */
static int load(const char *path, unsigned bytes, MantiModel *m,
                MantiPieces **pieces, uint64_t *elapsed)
{
    print("Loading %s\n", path);
    uint64_t start = now();
    SceUID fd = sceIoOpen(path, PSP_O_RDONLY, 0);
    if (fd < 0) {
        print("Open failed: 0x%08X\n", (unsigned)fd);
        return -1;
    }
    int rc = -1;
    SceOff size = sceIoLseek(fd, 0, PSP_SEEK_END);
    if (size != (SceOff)bytes || sceIoLseek(fd, 0, PSP_SEEK_SET) != 0) {
        print("Size/seek error. Expected %u bytes.\n", bytes);
    } else if (pieces) {
        *pieces = manti_pieces_load(read_exact, &fd, bytes, m->decoder.vocab_size);
        rc = *pieces ? 0 : -1;
    } else {
        rc = manti_model_load(m, read_exact, &fd, bytes);
    }
    int close_rc = sceIoClose(fd);
    uint64_t end = now();
    if (close_rc < 0 || rc || end <= start) {
        print("Load failed. Check file, memory and timer.\n");
        return -1;
    }
    *elapsed = end - start;
    return 0;
}

typedef struct {
    unsigned peak, free_min, largest_min, arena_min;
} Memory;

/* Keep heap usage and partition headroom separate. All values are bytes. */
static unsigned sample(Memory *mem)
{
    struct mallinfo heap = mallinfo();
    unsigned available = sceKernelTotalFreeMemSize();
    unsigned largest = sceKernelMaxFreeMemSize();
    if ((unsigned)heap.uordblks > mem->peak)
        mem->peak = heap.uordblks;
    if ((unsigned)heap.fordblks < mem->arena_min)
        mem->arena_min = heap.fordblks;
    if (available < mem->free_min)
        mem->free_min = available;
    if (largest < mem->largest_min)
        mem->largest_min = largest;
    return heap.uordblks;
}

/* Each trial owns exactly one profile. Release it before pausing for a photo. */
static int trial(int profile, unsigned number)
{
    MantiModel m = {0};
    MantiPieces *pieces = NULL;
    Memory mem = {0, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    Result rows[PROMPTS];
    float *work = NULL;
#ifdef CHECK39
    MantiCache *cache = NULL;
    Sweep sweep;
#endif
    uint64_t model_us, pieces_us;
    int eight = profile == MANTI_INT8, status = -1;
    const char *name = eight ? "INT8" : "INT4";
    pspDebugScreenClear();
    print("Manti Check " STEP "   %s   trial %u/3    HOME: quit\n", name, number);
    print("Hold O to stop after a token. Each token may take time.\n");
    int cpu = scePowerGetCpuClockFrequencyInt(), bus = scePowerGetBusClockFrequencyInt();
    unsigned start = sample(&mem);
    if (cpu != 222 || bus != 111) {
        print("Expected 222/111 MHz. Found %d/%d. No change made.\n", cpu, bus);
        goto cleanup;
    }
    if (load(eight ? DIR "manti-int8.manti" : DIR "manti-int4.manti",
             eight ? 16684608 : 10348096, &m, NULL, &model_us))
        goto cleanup;
    sample(&mem);
    if (m.decoder.profile != profile || m.decoder.width != 384 ||
        m.decoder.context_limit != 256 || m.decoder.layer_count != 8 ||
        m.decoder.vocab_size != 4096) {
        print("Wrong model profile or shape.\n");
        goto cleanup;
    }
    if (load(DIR "manti.pieces", 25408, &m, &pieces, &pieces_us))
        goto cleanup;
#ifdef CHECK39
    // Reserve one logit row. The cache owns its own single-token workspace.
    cache = manti_cache_create(&m.decoder);
    if (!cache || manti_cache_bytes(cache) != 2097152) {
        print("Cache allocation or size failed.\n");
        goto cleanup;
    }
    size_t count = m.decoder.vocab_size;
#else
    size_t count = manti_greedy_scratch_f32(&m.decoder, MAX_PREFIX);
#endif
    if (!count || count > SIZE_MAX / sizeof(float) || !(work = calloc(count, sizeof(float)))) {
        print("Workspace allocation failed.\n");
        goto cleanup;
    }
    sample(&mem);
    int failed = 0;
    for (unsigned i = 0; i < PROMPTS; ++i) {
        print("Prompt %u/3   token", i + 1);
        int rc = check_prompt(&m.decoder, pieces, i,
#ifdef CHECK39
                              cache,
#endif
                              work, count, rows + i, now, progress);
        if (rc < 0) {
            print(rc == -2 ? "\nStopped.\n" : "\nDecoder or timer failed.\n");
            goto cleanup;
        }
        failed |= rc;
        print("   %s\n", rc ? "Mismatch" : "OK");
        sample(&mem);
    }
#ifdef CHECK39
    // Avoid a long run when the fixed references already disagree.
    if (!failed) {
        int rc = check_sweep(&m.decoder, cache, work, &sweep, now, sweep_progress);
        if (rc) {
            print(rc == -2 ? "\nStopped.\n" : rc == -3 ? "\nEarly EOS.\n" :
                  "\nCache, limit or timer failure.\n");
            goto cleanup;
        }
        sample(&mem);
        // Host fingerprints cover the 256 consumed IDs, not the unused prediction.
        failed = sweep.fingerprint != (eight ? 0xA01A6997u : 0xA6917169u);
    } else {
        sweep = (Sweep){0};
    }
#endif
    int end_cpu = scePowerGetCpuClockFrequencyInt(), end_bus = scePowerGetBusClockFrequencyInt();
    status = failed || cpu != end_cpu || bus != end_bus;

    // Fit a complete trial on a single 68-column debug screen.
    pspDebugScreenClear();
    print("Manti Check " STEP "  %s  %u/3  %s   MHz %d/%d -> %d/%d\n",
          name, number, status ? "FAIL" : "PASS", cpu, bus, end_cpu, end_bus);
    print("Load us: model %llu   pieces %llu   buffer %u B\n",
          (unsigned long long)model_us, (unsigned long long)pieces_us,
          (unsigned)(count * sizeof(float)));
    print("Times in us: prefill / first token / next 3 total\n");
    for (unsigned i = 0; i < PROMPTS; ++i) {
        Result *r = rows + i;
        print("P%u %u/%u logits  max %.7e  IDs %s  text %s\n", i + 1,
              (unsigned)(r->checked - r->bad), (unsigned)r->checked, r->max_error,
              r->ids_ok ? "OK" : "FAIL", r->text_ok ? "OK" : "FAIL");
        print("   %llu / %llu / %llu\n", (unsigned long long)r->prefill_us,
              (unsigned long long)r->first_us, (unsigned long long)r->decode_us);
        print("   IDs %u %u %u %u\n", (unsigned)r->ids[0], (unsigned)r->ids[1],
              (unsigned)r->ids[2], (unsigned)r->ids[3]);
        // Only matched ASCII output may be printed directly as a string.
        if (r->text_ok)
            print("   %s\n", (char *)r->text);
        else
            print("   Unexpected bytes (%u)\n", (unsigned)r->bytes);
    }
#ifdef CHECK39
    print("KV %u B   P1 ID check %08X   expected %08X\n",
          (unsigned)manti_cache_bytes(cache), (unsigned)sweep.fingerprint,
          eight ? 0xA01A6997u : 0xA6917169u);
    print("N: forward sum / plus final pick / last 3 steps (us)\n");
    for (unsigned i = 0; i < 3; ++i)
        print("%3u: %llu / %llu / %llu\n", i == 0 ? 32u : i == 1 ? 128u : 256u,
              (unsigned long long)sweep.forward_us[i],
              (unsigned long long)sweep.first_us[i],
              (unsigned long long)sweep.last_three_us[i]);
#endif
cleanup:
    sample(&mem);
#ifdef CHECK39
    manti_cache_free(cache);
#endif
    free(work);
    manti_pieces_free(pieces);
    manti_model_free(&m);
    unsigned end = sample(&mem);
    print("Heap B: start %u  peak %u  end %u\n", start, mem.peak, end);
    print("Min B: arena %u  partition %u  largest %u\n",
          mem.arena_min, mem.free_min, mem.largest_min);
    return status;
}

/* Alternate formats so the first two photos already cover both. */
int main(void)
{
    pspDebugScreenInit();
    sceCtrlSetSamplingCycle(0);
    sceCtrlSetSamplingMode(PSP_CTRL_MODE_DIGITAL);
    SceUID thread = sceKernelCreateThread("CheckExit", exit_thread, 0x11, 4096,
                                          PSP_THREAD_ATTR_USER, NULL);
    if (thread < 0 || sceKernelStartThread(thread, 0, NULL) < 0) {
        print("Exit thread failed. O: quit\n");
        advance();
    } else {
        print("Manti Check " STEP "  /  Offline 16.52M model\n\n");
        print("INT8 then INT4, repeated three times.\n");
#ifdef CHECK39
        print("Long test: 256 positions per trial. Use AC power.\n");
#endif
        print("Photograph each result before continuing.\n");
        print("X: start INT8    O / HOME: quit\n");
        for (unsigned i = 0; i < 6 && advance(); ++i) {
            int rc = trial(i % 2 ? MANTI_INT4 : MANTI_INT8, i / 2 + 1);
            if (rc || i == 5) {
                print(rc ? "Check stopped. Photo please. X / O: quit\n" :
                           "All six complete. Photo please. X / O: quit\n");
                advance();
                break;
            }
            print("Photo please. X: next %s    O / HOME: quit\n", i % 2 ? "INT8" : "INT4");
        }
    }
    sceKernelExitGame();
    return 0;
}
