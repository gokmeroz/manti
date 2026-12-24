/* Offline Step 28 checks for the fixed stories260K prompts. */
#ifndef MANTI_PSP_PARITY_H
#define MANTI_PSP_PARITY_H

#include "timing.h"

/* Compare one complete prompt with its desktop rows. Return -1 for
 * invalid sizes, nonfinite values, score differences or incorrect IDs. */
int manti_check_prompt(int profile, unsigned index, const float *scores, size_t count,
                       const PromptTiming *actual);

/* After timing, reuse the workspace for two independent prefill passes.
 * Compare IDs and decoded bytes across trials and print a separate verdict. */
void manti_check_parity(const MantiDecoder *model, MantiBuffers *buffers,
                        const MantiTrial trials[TRIALS]);

#endif
