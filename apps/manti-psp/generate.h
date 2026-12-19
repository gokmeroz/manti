/* Fixed-prompt Transformer runs for the PSP hardware check. */
#ifndef MANTI_PSP_GENERATE_H
#define MANTI_PSP_GENERATE_H

#include "ram.h"

/* Borrow the live decoder and its reusable workspace for both prompts.
 * Print each actual sequence. Return -1 on a decoder error. */
int manti_generate_prompts(const MantiDecoder *model, MantiBuffers *buffers);

#endif
