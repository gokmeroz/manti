/*
 * benchcore: portable helpers for MantiBench.
 * No PSP headers or system calls here; compiled and tested on the host.
 */
/* The include guard keeps these declarations available once per translation unit. */
#ifndef MANTI_BENCHCORE_H
#define MANTI_BENCHCORE_H

#include <stddef.h>
#include <stdint.h>

/* Shared constants define binary units and the storage fixture contract. */
#define BC_MIB 1048576u
#define BC_FIXTURE_NAME "readtest.bin"
#define BC_FIXTURE_BYTES 67108864u /* exactly 64 MiB */
#define BC_PATH_MAX 256u

/* Outcome of one storage read attempt. Errors are never reported as 0 MiB/s. */
typedef enum {
    BC_IO_OK = 0,
    BC_IO_OPEN_FAILED,
    BC_IO_SEEK_FAILED,
    BC_IO_SIZE_MISMATCH,
    BC_IO_SHORT_READ,   /* EOF before the expected byte count */
    BC_IO_READ_ERROR,   /* read returned a negative code */
    BC_IO_TIMER_FAILED  /* elapsed time was zero or went backwards */
} bc_io_status;

/* Returns a display label for a storage result code. */
const char *bc_io_status_name(bc_io_status s);

/* Copies the directory part of path (including the trailing '/') into out.
 * Returns 0 on success, -1 if path has no '/', or out is too small. */
int bc_dirname(const char *path, char *out, size_t cap);

/* Returns 1 for the MantiBench install directory on ms0: in either
 * supported spelling (MantiBench or MANTIBENCH), with a trailing slash. */
int bc_is_safe_app_dir(const char *dir);

/* out = dir + name. Returns 0 on success, -1 on overflow or NULL input. */
int bc_join(char *out, size_t cap, const char *dir, const char *name);

/* Builds the ordered, de-duplicated candidate fixture paths.
 * argv0 may be NULL. Returns the number of candidates written (<= max). */
size_t bc_storage_candidates(const char *argv0, char out[][BC_PATH_MAX], size_t max);

/* MiB/s = bytes / (2^20 * seconds). Returns -1.0 when elapsed_us is 0. */
double bc_mib_per_s(uint64_t bytes, uint64_t elapsed_us);

/* Nominal MFLOP/s for a multiply-add workload counted as 2 FLOPs.
 * Returns -1.0 when elapsed_us is 0. */
double bc_nominal_mflops(uint32_t vec_len, uint32_t reps, uint64_t elapsed_us);

/* Median of n values (n >= 1); sorts a copy of up to 16 values. */
double bc_median(const double *v, size_t n);

/* Deterministic inputs independent of the v0.1 baseline pattern.
 * Values in [-1, 1), generated from a 32-bit LCG. */
void bc_fill_lcg(float *x, size_t n, uint32_t seed);

/* Double-precision reference dot product. */
double bc_dot_ref(const float *x, const float *y, size_t n);

/* |got - ref| <= abs_tol + rel_tol * |ref| */
int bc_within_tol(double got, double ref, double abs_tol, double rel_tol);

/* Word written to the given 32-bit word index during RAM touch tests. */
uint32_t bc_touch_pattern(uint32_t index);

#endif
