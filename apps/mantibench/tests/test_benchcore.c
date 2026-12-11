/* Host tests for benchcore. Build: make -C apps/mantibench/tests */
#include "benchcore.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* Collect failures so each test can run and report the expression and line that failed. */
static int failures;
#define CHECK(c) do { if (!(c)) { failures++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

/* Check directory extraction and rejection of invalid or undersized inputs. */
static void test_dirname(void) {
    char d[BC_PATH_MAX];
    CHECK(bc_dirname("ms0:/PSP/GAME/MantiBench/EBOOT.PBP", d, sizeof d) == 0);
    CHECK(strcmp(d, "ms0:/PSP/GAME/MantiBench/") == 0);
    CHECK(bc_dirname("EBOOT.PBP", d, sizeof d) == -1);
    CHECK(bc_dirname(NULL, d, sizeof d) == -1);
    char tiny[4];
    CHECK(bc_dirname("ms0:/x/y", tiny, sizeof tiny) == -1);
}

/* Check that path probing stays inside the supported install directory. */
static void test_safe_dir(void) {
    CHECK(bc_is_safe_app_dir("ms0:/PSP/GAME/MantiBench/"));
    CHECK(!bc_is_safe_app_dir("ef0:/PSP/GAME/MantiBench/"));
    CHECK(!bc_is_safe_app_dir("ms0:/PSP/GAME/"));
    CHECK(!bc_is_safe_app_dir("ms0:/PSP/GAME/MantiBench"));      /* no slash */
    CHECK(!bc_is_safe_app_dir("ms0:/PSP/GAME/a/b/"));             /* nested */
    CHECK(!bc_is_safe_app_dir("ms0:/PSP/GAME/../"));
    CHECK(!bc_is_safe_app_dir("ms0:/PSP/GAME/x..y/"));
    CHECK(!bc_is_safe_app_dir("flash0:/vsh/"));
    CHECK(!bc_is_safe_app_dir("ms0:/ISO/"));
    CHECK(!bc_is_safe_app_dir("disc0:/PSP_GAME/SYSDIR/"));
    CHECK(!bc_is_safe_app_dir("ms0:/PSP/GAME/OtherGame/"));
    CHECK(!bc_is_safe_app_dir(NULL));
}

/* Check concatenation at the boundary where the string terminator still needs room. */
static void test_join(void) {
    char o[16];
    CHECK(bc_join(o, sizeof o, "ab/", "cd") == 0 && strcmp(o, "ab/cd") == 0);
    CHECK(bc_join(o, sizeof o, "0123456789", "abcde") == 0);   /* 15 chars fits */
    CHECK(bc_join(o, sizeof o, "0123456789", "abcdef") == -1); /* 16 chars does not */
}

/* Check path order, duplicate removal, fallbacks and output capacity. */
static void test_candidates(void) {
    char c[4][BC_PATH_MAX];
    size_t n = bc_storage_candidates("ms0:/PSP/GAME/MantiBench/EBOOT.PBP", c, 4);
    CHECK(n == 2); /* derived == fallback, de-duplicated */
    CHECK(strcmp(c[0], "ms0:/PSP/GAME/MantiBench/readtest.bin") == 0);
    CHECK(strcmp(c[1], "ms0:/PSP/GAME/MantiBench/read-test.bin") == 0);

    n = bc_storage_candidates("ms0:/PSP/GAME/MANTIBENCH/EBOOT.PBP", c, 4);
    CHECK(n == 3);
    CHECK(strcmp(c[0], "ms0:/PSP/GAME/MANTIBENCH/readtest.bin") == 0);

    n = bc_storage_candidates("flash0:/vsh/module/x.prx", c, 4); /* rejected */
    CHECK(n == 2 && strcmp(c[0], "ms0:/PSP/GAME/MantiBench/readtest.bin") == 0);

    n = bc_storage_candidates(NULL, c, 4);
    CHECK(n == 2);
    n = bc_storage_candidates(NULL, c, 1);
    CHECK(n == 1);
}

/* Check unit conversions and error handling for an elapsed time of zero. */
static void test_rates(void) {
    CHECK(bc_mib_per_s(BC_FIXTURE_BYTES, 1000000) == 64.0);
    CHECK(bc_mib_per_s(BC_FIXTURE_BYTES, 0) == -1.0);
    CHECK(fabs(bc_mib_per_s(1048576, 500000) - 2.0) < 1e-12);
    /* no overflow for large byte counts */
    CHECK(fabs(bc_mib_per_s(UINT64_C(1) << 40, 1000000) - 1048576.0) < 1e-6);
    /* v0.1 formula: 2*1024*4096 FLOP in 167,488 us ~= 50.09 MFLOP/s */
    CHECK(fabs(bc_nominal_mflops(1024, 4096, 167488) - 50.09) < 0.01);
    CHECK(bc_nominal_mflops(1024, 4096, 0) == -1.0);
}

/* Check both odd and even trial counts and confirm the inputs keep their order. */
static void test_median(void) {
    double a[] = {3, 1, 2};
    CHECK(bc_median(a, 3) == 2);
    double b[] = {4, 1, 3, 2};
    CHECK(bc_median(b, 4) == 2.5);
    CHECK(a[0] == 3); /* input not modified */
}

/* Use the known baseline and seeded inputs to check the reference and float math. */
static void test_dot(void) {
    float a[1024], b[1024];
    for (int i = 0; i < 1024; i++) { a[i] = (i % 13 - 6) * 0.125f; b[i] = (i % 17 - 8) * 0.0625f; }
    CHECK(bc_dot_ref(a, b, 1024) == -0.359375); /* exact: -23/64 */

    bc_fill_lcg(a, 1024, 1u);
    bc_fill_lcg(b, 1024, 2u);
    for (int i = 0; i < 1024; i++) CHECK(a[i] >= -1.0f && a[i] < 1.0f);
    double ref = bc_dot_ref(a, b, 1024);
    /* float accumulation in the same blocked order as the device kernel */
    float s = 0;
    for (int i = 0; i < 1024; i += 4)
        s += ((a[i] * b[i] + a[i + 1] * b[i + 1]) + a[i + 2] * b[i + 2]) + a[i + 3] * b[i + 3];
    CHECK(bc_within_tol(s, ref, 1e-5, 1e-5));
    printf("host LCG(1,2) dot reference: %.6f (float blocked: %.6f)\n", ref, (double)s);

    CHECK(bc_within_tol(1.0, 1.0, 0, 0));
    CHECK(!bc_within_tol(NAN, 1.0, 1, 1));
    CHECK(!bc_within_tol(1.1, 1.0, 1e-5, 1e-5));
}

/* Spot-check the RAM pattern and diagnostic labels. */
static void test_misc(void) {
    CHECK(bc_touch_pattern(0) != bc_touch_pattern(1024));
    CHECK(strcmp(bc_io_status_name(BC_IO_SHORT_READ), "short read (early EOF)") == 0);
    CHECK(strcmp(bc_io_status_name((bc_io_status)99), "unknown") == 0);
}

/* Run every group and return a nonzero exit code if any check failed. */
int main(void) {
    test_dirname();
    test_safe_dir();
    test_join();
    test_candidates();
    test_rates();
    test_median();
    test_dot();
    test_misc();
    if (failures) { fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    puts("benchcore: all host tests passed");
    return 0;
}
