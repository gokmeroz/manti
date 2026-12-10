#include "benchcore.h"

#include <string.h>

const char *bc_io_status_name(bc_io_status s) {
    switch (s) {
    case BC_IO_OK: return "ok";
    case BC_IO_OPEN_FAILED: return "open failed";
    case BC_IO_SEEK_FAILED: return "seek failed";
    case BC_IO_SIZE_MISMATCH: return "size mismatch";
    case BC_IO_SHORT_READ: return "short read (early EOF)";
    case BC_IO_READ_ERROR: return "read I/O error";
    case BC_IO_TIMER_FAILED: return "timer failed";
    }
    return "unknown";
}

int bc_dirname(const char *path, char *out, size_t cap) {
    if (!path || !out || cap == 0) return -1;
    const char *slash = strrchr(path, '/');
    if (!slash) return -1;
    size_t len = (size_t)(slash - path) + 1;
    if (len + 1 > cap) return -1;
    memcpy(out, path, len);
    out[len] = '\0';
    return 0;
}

int bc_is_safe_app_dir(const char *dir) {
    static const char *const prefixes[] = {"ms0:/PSP/GAME/", "ef0:/PSP/GAME/"};
    if (!dir) return 0;
    for (size_t p = 0; p < sizeof prefixes / sizeof prefixes[0]; p++) {
        size_t plen = strlen(prefixes[p]);
        if (strncmp(dir, prefixes[p], plen) != 0) continue;
        const char *app = dir + plen;
        size_t alen = strlen(app);
        if (alen < 2 || app[alen - 1] != '/') return 0;
        for (size_t i = 0; i + 1 < alen; i++) {
            char c = app[i];
            if (c == '/' || c == ':' || c == '\\' || (unsigned char)c < 0x20) return 0;
        }
        if (strstr(app, "..")) return 0;
        return 1;
    }
    return 0;
}

int bc_join(char *out, size_t cap, const char *dir, const char *name) {
    if (!out || !dir || !name || cap == 0) return -1;
    size_t a = strlen(dir), b = strlen(name);
    if (a > cap - 1 || b > cap - 1 - a) return -1;
    memcpy(out, dir, a);
    memcpy(out + a, name, b + 1);
    return 0;
}

static size_t add_unique(char out[][BC_PATH_MAX], size_t n, size_t max, const char *p) {
    if (n >= max) return n;
    for (size_t i = 0; i < n; i++)
        if (strcmp(out[i], p) == 0) return n;
    if (strlen(p) >= BC_PATH_MAX) return n;
    strcpy(out[n], p);
    return n + 1;
}

size_t bc_storage_candidates(const char *argv0, char out[][BC_PATH_MAX], size_t max) {
    size_t n = 0;
    char dir[BC_PATH_MAX], path[BC_PATH_MAX];
    /* 1. Directory of the running EBOOT.PBP, only if it is a safe app dir. */
    if (argv0 && bc_dirname(argv0, dir, sizeof dir) == 0 && bc_is_safe_app_dir(dir) &&
        bc_join(path, sizeof path, dir, BC_FIXTURE_NAME) == 0)
        n = add_unique(out, n, max, path);
    /* 2. Documented absolute fallback for this installation. */
    n = add_unique(out, n, max, "ms0:/PSP/GAME/MantiBench/" BC_FIXTURE_NAME);
    /* 3. The name the v0.1 binary actually opened (diagnostic only). */
    n = add_unique(out, n, max, "ms0:/PSP/GAME/MantiBench/read-test.bin");
    return n;
}

double bc_mib_per_s(uint64_t bytes, uint64_t elapsed_us) {
    if (elapsed_us == 0) return -1.0;
    return ((double)bytes / (double)BC_MIB) / ((double)elapsed_us / 1e6);
}

double bc_nominal_mflops(uint32_t vec_len, uint32_t reps, uint64_t elapsed_us) {
    if (elapsed_us == 0) return -1.0;
    /* FLOPs / us == MFLOP/s */
    return (2.0 * (double)vec_len * (double)reps) / (double)elapsed_us;
}

double bc_median(const double *v, size_t n) {
    double t[16];
    if (n == 0) return 0.0;
    if (n > 16) n = 16;
    memcpy(t, v, n * sizeof *t);
    for (size_t i = 1; i < n; i++) {
        double x = t[i];
        size_t j = i;
        while (j > 0 && t[j - 1] > x) { t[j] = t[j - 1]; j--; }
        t[j] = x;
    }
    return (n & 1) ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}

void bc_fill_lcg(float *x, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        /* top 24 bits -> exact float in [-1, 1) */
        x[i] = (float)((int32_t)(s >> 8) - 8388608) / 8388608.0f;
    }
}

double bc_dot_ref(const float *x, const float *y, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += (double)x[i] * (double)y[i];
    return s;
}

int bc_within_tol(double got, double ref, double abs_tol, double rel_tol) {
    double d = got - ref, r = ref;
    if (d < 0) d = -d;
    if (r < 0) r = -r;
    if (d != d) return 0; /* NaN */
    return d <= abs_tol + rel_tol * r;
}

uint32_t bc_touch_pattern(uint32_t index) {
    return 0xA5C3E10Fu ^ (index * 2654435761u);
}
