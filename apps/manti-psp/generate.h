/* Fixed-prompt Transformer runs for the PSP hardware check. */
#ifndef MANTI_PSP_GENERATE_H
#define MANTI_PSP_GENERATE_H

#include "ram.h"
#include "manti/vocab.h"

/* Borrow both owners and the workspace until both prompts finish.
 * Show IDs and decoded text. Return -1 on generation or text errors. */
int manti_generate_prompts(const MantiDecoder *model, const MantiVocab *vocab,
                           MantiBuffers *buffers);

#endif
