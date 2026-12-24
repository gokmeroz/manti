/* Entry point for the fixed-prompt benchmark behind the hardware check. */
#ifndef MANTI_PSP_BENCH_H
#define MANTI_PSP_BENCH_H

/* Switch to the debug text screen, run all FP32, INT8 and INT4 trials and return
 * after the user leaves the last page. The caller restores its own display. */
void manti_bench_run(void);

#endif
