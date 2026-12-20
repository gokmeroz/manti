/* Fixed-prompt Transformer runs for the PSP hardware check. */
#ifndef MANTI_PSP_GENERATE_H
#define MANTI_PSP_GENERATE_H

#include "timing.h"
#include "manti/vocab.h"

/* Borrow both owners and the workspace until both prompts finish.
 * Record prompt timings and display both results. Discard the trial on
 * a generation, timer or text error (return value -1). */
int manti_generate_prompts(const MantiDecoder *model, const MantiVocab *vocab,
                           MantiBuffers *buffers, MantiTrial *trial);

#endif
