/*
 * MantiBench v0.2 - Phase 0 hardware diagnostics for the physical PSP.
 *
 * Read-only with respect to the Memory Stick: this program never writes files.
 * It does not change CPU/bus clocks or touch flash0:/flash1:.
 *
 * The v0.1 baseline workloads (RAM probe, 1024-element dot product x 4096
 * reps, 3 s microphone captures) are preserved unchanged so results stay
 * comparable. v0.2 adds diagnostics around them.
 */
/* PSPSDK headers provide system calls for the console hardware and debug screen. */
#include <pspkernel.h>
#include <pspdebug.h>
#include <pspctrl.h>
#include <psppower.h>
#include <pspaudio.h>
#include <pspsysmem.h>
#include <pspiofilemgr.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

/* Portable helpers handle path validation, reference math and result calculations. */
#include "benchcore.h"

/* Register a user-mode app, enable the vector unit on the main thread and
 * reserve a 256 KiB C heap for allocations such as malloc(). */
PSP_MODULE_INFO("MantiBench", PSP_MODULE_USER, 1, 0);
PSP_MAIN_THREAD_ATTR(PSP_THREAD_ATTR_USER | PSP_THREAD_ATTR_VFPU);
PSP_HEAP_SIZE_KB(256);

/* Workload sizes for RAM, storage, dot products and microphone capture. */
#define MiB (1024u * 1024u)
#define N 1024
#define REPS 4096
#define TRIALS 3
#define SAMPLES 1024
#define RATE 22050
#define MIC_FRAMES 64 /* 64 * 1024 / 22050 Hz = 2.97 s */
#define IOBUF (256 * 1024)
#define MAX_CANDIDATES 4
#define print pspDebugScreenPrintf

/* Static buffers keep the vectors, read buffer and audio samples off the stack.
 * The VFPU quad loads below need the dot-product vectors aligned to 16 bytes. */
static float a[N] __attribute__((aligned(16)));
static float b[N] __attribute__((aligned(16)));
static unsigned char iobuf[IOBUF] __attribute__((aligned(64)));
static short pcm[SAMPLES] __attribute__((aligned(64)));
/* Keep each timed dot-product result observable to the compiler. */
static volatile float sink;

/* ---------- exit callback so HOME -> Exit works at any point ---------- */
static int exit_cb(int arg1, int arg2, void *common) {
    (void)arg1; (void)arg2; (void)common;
    sceKernelExitGame();
    return 0;
}
/* Sleep in callback mode so the system can deliver HOME menu exit requests
 * while the main thread is waiting for input or running a test. */
static int callback_thread(SceSize args, void *argp) {
    (void)args; (void)argp;
    int cbid = sceKernelCreateCallback("MantiExit", exit_cb, NULL);
    sceKernelRegisterExitCallback(cbid);
    sceKernelSleepThreadCB();
    return 0;
}
static void setup_callbacks(void) {
    int th = sceKernelCreateThread("MantiCb", callback_thread, 0x11, 0xFA0, 0, 0);
    if (th >= 0) sceKernelStartThread(th, 0, 0);
}

static void wait_cross(void) {
    /* Wait for release first so holding X cannot skip the next prompt. */
    SceCtrlData pad;
    do { sceCtrlReadBufferPositive(&pad, 1); } while (pad.Buttons & PSP_CTRL_CROSS);
    do { sceCtrlReadBufferPositive(&pad, 1); } while (!(pad.Buttons & PSP_CTRL_CROSS));
}
static void next_page(const char *title) {
    print("\n-- X: next page --\n");
    wait_cross();
    pspDebugScreenClear();
    print("MantiBench v0.2 | %s\n\n", title);
}

/* ------------------------------- RAM ---------------------------------- */
static void ram_test(void) {
    /* Total free memory can span several blocks. The maximum is a single block. */
    print("Kernel free (user part.): %.2f MiB\n",
          (double)sceKernelTotalFreeMemSize() / MiB);
    print("Kernel max free block:    %.2f MiB\n",
          (double)sceKernelMaxFreeMemSize() / MiB);

    /* v0.1 baseline, unchanged: partition 2 only, 256 KiB units. */
    SceUID ids[256]; int count = 0;
    unsigned total = 0, lo = 0, hi = 64 * 4;
    /* Binary search for the largest allocatable block, freeing each successful probe. */
    while (lo < hi) {
        unsigned mid = (lo + hi + 1) / 2;
        SceUID id = sceKernelAllocPartitionMemory(2, "MantiProbe", PSP_SMEM_Low, mid * (MiB / 4), NULL);
        if (id >= 0) { sceKernelFreePartitionMemory(id); lo = mid; }
        else hi = mid - 1;
    }
    /* Hold as many 1 MiB chunks as possible, then fill gaps with 256 KiB chunks. */
    for (unsigned sz = MiB; sz >= MiB / 4; sz /= 4) {
        while (count < 256) {
            SceUID id = sceKernelAllocPartitionMemory(2, "MantiChunk", PSP_SMEM_Low, sz, NULL);
            if (id < 0) break;
            ids[count++] = id; total += sz;
        }
    }
    while (count) sceKernelFreePartitionMemory(ids[--count]);
    print("Partition alloc total: >= %.2f MiB\n", (double)total / MiB);
    print("Largest block:         >= %.2f MiB\n", lo / 4.0);

    /* Touch test: write one pattern word per 4 KiB page of the largest
     * block, read it back, free immediately. */
    if (lo == 0) { print("Touch test: skipped (no block)\n"); return; }
    SceSize sz = (SceSize)lo * (MiB / 4);
    SceUID id = sceKernelAllocPartitionMemory(2, "MantiTouch", PSP_SMEM_Low, sz, NULL);
    if (id < 0) { print("Touch test: alloc error 0x%08X\n", (unsigned)id); return; }
    /* Turn the block handle into an address. Volatile forces the actual writes
     * and readbacks through that pointer. */
    volatile uint32_t *p = (volatile uint32_t *)sceKernelGetBlockHeadAddr(id);
    if (!p) {
        print("Touch test: no head address\n");
        sceKernelFreePartitionMemory(id);
        return;
    }
    uint32_t words = sz / 4, step = 4096 / 4, bad = 0, pages = 0;
    for (uint32_t i = 0; i < words; i += step) p[i] = bc_touch_pattern(i);
    for (uint32_t i = 0; i < words; i += step, pages++)
        if (p[i] != bc_touch_pattern(i)) bad++;
    sceKernelFreePartitionMemory(id);
    print("Touch test %.2f MiB: %s (%u pages, %u bad)\n",
          (double)sz / MiB, bad ? "FAIL" : "PASS", (unsigned)pages, (unsigned)bad);
    print("C heap: fixed 256 KiB (PSP_HEAP_SIZE_KB);\n  not a measure of malloc headroom.\n");
}

/* ----------------------------- storage -------------------------------- */
typedef struct {
    bc_io_status status;
    int rc;             /* raw PSP return code for the failing call */
    uint64_t bytes;
    uint64_t elapsed_us;
} read_result;

static read_result read_trial(const char *path) {
    read_result res = {BC_IO_OK, 0, 0, 0};
    SceUID fd = sceIoOpen(path, PSP_O_RDONLY, 0);
    if (fd < 0) { res.status = BC_IO_OPEN_FAILED; res.rc = fd; return res; }

    /* Time the fixture reads in microseconds. A positive short read still counts
     * as progress, and a zero return means end of file. */
    uint64_t t0 = sceKernelGetSystemTimeWide();
    while (res.bytes < BC_FIXTURE_BYTES) {
        unsigned remaining = BC_FIXTURE_BYTES - (unsigned)res.bytes;
        unsigned request = remaining < IOBUF ? remaining : IOBUF;
        int r = sceIoRead(fd, iobuf, request);
        if (r < 0) { res.status = BC_IO_READ_ERROR; res.rc = r; break; }
        if (r == 0) break;
        res.bytes += (unsigned)r;
    }
    uint64_t t1 = sceKernelGetSystemTimeWide();
    /* Check for extra data after the expected 64 MiB, outside the timed region. */
    if (res.status == BC_IO_OK && res.bytes == BC_FIXTURE_BYTES) {
        int eof = sceIoRead(fd, iobuf, 1);
        if (eof != 0) {
            res.status = eof < 0 ? BC_IO_READ_ERROR : BC_IO_SIZE_MISMATCH;
            res.rc = eof;
        }
    }
    sceIoClose(fd);

    if (res.status != BC_IO_OK) return res;
    if (res.bytes != BC_FIXTURE_BYTES) { res.status = BC_IO_SHORT_READ; return res; }
    if (t1 <= t0) { res.status = BC_IO_TIMER_FAILED; return res; }
    res.elapsed_us = t1 - t0;
    return res;
}

static void storage_test(const char *argv0) {
    /* Try the validated launch directory and known Memory Stick paths for MantiBench. */
    char cands[MAX_CANDIDATES][BC_PATH_MAX];
    size_t n = bc_storage_candidates(argv0, cands, MAX_CANDIDATES);
    print("argv[0]: %s\n", argv0 ? argv0 : "(none)");

    const char *chosen = NULL;
    for (size_t i = 0; i < n && !chosen; i++) {
        print("[%u] %s\n", (unsigned)i + 1, cands[i]);
        SceUID fd = sceIoOpen(cands[i], PSP_O_RDONLY, 0);
        print("    open %d (0x%08X)\n", fd, (unsigned)fd);
        if (fd < 0) continue;
        /* Seeking to the end gives the size in bytes before we try to time a read. */
        SceOff sz = sceIoLseek(fd, 0, PSP_SEEK_END);
        sceIoClose(fd);
        if (sz < 0) {
            print("    seek failed 0x%08X\n", (unsigned)sz);
            continue;
        }
        print("    size %lld bytes", (long long)sz);
        if (sz != (SceOff)BC_FIXTURE_BYTES) {
            print(" -> %s (need %u)\n", bc_io_status_name(BC_IO_SIZE_MISMATCH),
                  (unsigned)BC_FIXTURE_BYTES);
            continue;
        }
        print(" -> OK\n");
        chosen = cands[i];
    }
    if (!chosen) { print("Storage: NO USABLE FIXTURE (see codes above)\n"); return; }

    print("Sequential read, %u KiB buffer, %d trials:\n", IOBUF / 1024, TRIALS);
    /* Reopen the fixture for every trial and calculate the median from successful reads. */
    double v[TRIALS]; int ok = 0;
    for (int t = 0; t < TRIALS; t++) {
        read_result r = read_trial(chosen);
        const char *tag = t == 0 ? "first read this boot; cache unverified" : "repeat";
        if (r.status != BC_IO_OK) {
            print(" T%d ERROR %s rc=0x%08X bytes=%llu\n", t + 1, bc_io_status_name(r.status),
                  (unsigned)r.rc, (unsigned long long)r.bytes);
            continue;
        }
        v[ok] = bc_mib_per_s(r.bytes, r.elapsed_us);
        print(" T%d %.2f MiB/s (%llu B, %llu us) [%s]\n", t + 1, v[ok],
              (unsigned long long)r.bytes, (unsigned long long)r.elapsed_us, tag);
        ok++;
    }
    if (ok) print("Median of %d ok trials: %.2f MiB/s\n", ok, bc_median(v, (size_t)ok));
    else print("Storage: all trials failed\n");
}

/* ----------------------------- compute -------------------------------- */
/* A dot product multiplies matching elements and adds all the products.
 * This scalar loop groups four products per iteration, like the VFPU version. */
static __attribute__((noinline, noclone)) float scalar_dot(const float *x, const float *y) {
    float s = 0;
    for (int i = 0; i < N; i += 4) s += ((x[i] * y[i] + x[i + 1] * y[i + 1]) + x[i + 2] * y[i + 2]) + x[i + 3] * y[i + 3];
    return s;
}
static __attribute__((noinline, noclone)) float vfpu_dot(const float *x, const float *y) {
    float sum = 0;
    for (int i = 0; i < N; i += 4) {
        float part;
        /* Load four floats from each vector, compute their dot product in the
         * VFPU, then store that partial sum for the C loop to accumulate. */
        __asm__ volatile("lv.q C000, 0(%1)\n\t"
                         "lv.q C010, 0(%2)\n\t"
                         "vdot.q S020, C000, C010\n\t"
                         "sv.s S020, 0(%0)\n\t"
                         : : "r"(&part), "r"(x + i), "r"(y + i) : "memory");
        sum += part;
    }
    return sum;
}
/* Returns elapsed microseconds (0 = timer failure). */
static uint64_t bench_us(float (*fn)(const float *, const float *)) {
    uint64_t start = sceKernelGetSystemTimeWide();
    /* The compiler barrier and volatile store keep the repeated workload in the loop. */
    for (int j = 0; j < REPS; j++) { __asm__ volatile("" ::: "memory"); sink = fn(a, b); }
    uint64_t end = sceKernelGetSystemTimeWide();
    return end > start ? end - start : 0;
}
static int check_pair(const char *label, double ref) {
    float s = scalar_dot(a, b), v = vfpu_dot(a, b);
    int ok_s = bc_within_tol(s, ref, 1e-5, 1e-5), ok_v = bc_within_tol(v, ref, 1e-5, 1e-5);
    print("%s ref %.6f\n  scalar %.6f %s | vfpu %.6f %s\n", label, ref,
          (double)s, ok_s ? "PASS" : "FAIL", (double)v, ok_v ? "PASS" : "FAIL");
    return ok_s && ok_v;
}
static void compute_test(void) {
    print("Dot: N=%d, reps=%d, 2 FLOP per MAC, hot cache\n", N, REPS);
    print("Tolerance: abs 1e-5 + rel 1e-5\n");

    /* Independent inputs (LCG) checked against a double-precision reference. */
    bc_fill_lcg(a, N, 1u);
    bc_fill_lcg(b, N, 2u);
    int ok_lcg = check_pair("LCG(1,2)", bc_dot_ref(a, b, N));

    /* v0.1 baseline inputs; exact value is -23/64 = -0.359375. */
    for (int i = 0; i < N; i++) { a[i] = (i % 13 - 6) * 0.125f; b[i] = (i % 17 - 8) * 0.0625f; }
    int ok_base = check_pair("Baseline", -0.359375);

    /* Time both implementations on the same small baseline vectors. These rates
     * describe this repeated dot product and its nominal operation count. */
    double sc[TRIALS], vf[TRIALS]; int ns = 0, nv = 0;
    for (int t = 0; t < TRIALS; t++) {
        uint64_t us = bench_us(scalar_dot);
        if (us) print(" scalar T%d: %llu us\n", t + 1, (unsigned long long)us);
        if (us) sc[ns++] = bc_nominal_mflops(N, REPS, us);
        else print(" scalar T%d: timer failed\n", t + 1);
        us = bench_us(vfpu_dot);
        if (us) print(" vfpu T%d: %llu us\n", t + 1, (unsigned long long)us);
        if (us) vf[nv++] = bc_nominal_mflops(N, REPS, us);
        else print(" vfpu T%d: timer failed\n", t + 1);
    }
    print("Scalar MFLOP/s:");
    for (int i = 0; i < ns; i++) print(" %.2f", sc[i]);
    print("\nVFPU   MFLOP/s:");
    for (int i = 0; i < nv; i++) print(" %.2f", vf[i]);
    print("\n");
    if (ns && nv) {
        double ms = bc_median(sc, (size_t)ns), mv = bc_median(vf, (size_t)nv);
        print("Median scalar %.2f | VFPU %.2f | %.2fx\n", ms, mv, mv / ms);
    }
    print("Checksum (last result): %.6f\n", (double)sink);
    print("Numerical check: %s\n", (ok_lcg && ok_base) ? "PASS" : "FAIL");
}

/* ---------------------------- microphone ------------------------------ */
static void mic_capture(const char *label) {
    unsigned peak = 0, clipped = 0, count = 0;
    double squares = 0;
    uint64_t start = sceKernelGetSystemTimeWide();
    for (int frame = 0; frame < MIC_FRAMES; frame++) {
        /* Wait for a block of microphone samples and reuse the buffer on each call. */
        int r = sceAudioInputBlocking(SAMPLES, RATE, pcm);
        if (r < 0) {
            print("%s: capture error 0x%08X (%d) after %u samples\n", label, (unsigned)r, r, count);
            return;
        }
        /* Track the loudest sample, count samples near the 16-bit limits and
         * accumulate squared amplitudes for the root mean square (RMS). */
        for (int j = 0; j < SAMPLES; j++) {
            int v = pcm[j];
            unsigned absval = (unsigned)(v < 0 ? -v : v);
            if (absval > peak) peak = absval;
            if (absval >= 32760) clipped++;
            squares += (double)v * v;
            count++;
        }
    }
    uint64_t elapsed = sceKernelGetSystemTimeWide() - start;
    print("%s RMS %.1f, peak %u\n", label, sqrt(squares / count), peak);
    print("  samples %u, clipped(>=32760) %u, %.2f s\n", count, clipped, elapsed / 1e6);
}
static void mic_test(void) {
    print("Requested: %d Hz, mono, signed 16-bit, %d x %d samples\n", RATE, MIC_FRAMES, SAMPLES);
    print("Audio is analysed in memory only; nothing is saved.\n\n");
    int r = sceAudioInputInit(0, 20, 0);
    print("sceAudioInputInit: 0x%08X (%d)\n", (unsigned)r, r);
    if (r < 0) return;
    /* The quiet and voice RMS values show whether speech registers above background noise. */
    print("Press X, then stay SILENT for 3 s\n"); wait_cross();
    mic_capture("Quiet");
    print("Press X, then SPEAK for 3 s\n"); wait_cross();
    mic_capture("Voice");
}

/* Entry point. Show one diagnostic at a time so each result can be photographed. */
int main(int argc, char **argv) {
    setup_callbacks();
    pspDebugScreenInit();
    print("MantiBench v0.2 - physical PSP (read-only)\n");
    print("Firmware: 0x%08X\n", (unsigned)sceKernelDevkitVersion());
    print("CPU: %d MHz; bus: %d MHz\n\n", scePowerGetCpuClockFrequencyInt(), scePowerGetBusClockFrequencyInt());
    print("[RAM]\n");
    ram_test();
    next_page("Storage");
    storage_test(argc > 0 ? argv[0] : NULL);
    next_page("Compute");
    compute_test();
    next_page("Microphone");
    mic_test();
    /* Report the clocks again so the start and end readings can be compared. */
    print("\nCPU: %d MHz; bus: %d MHz (end)\n", scePowerGetCpuClockFrequencyInt(), scePowerGetBusClockFrequencyInt());
    print("Done. Photograph each page. X to exit.\n");
    wait_cross();
    sceKernelExitGame();
    return 0;
}
