/* Generate greedy IDs locally. No expected outputs or scores are built in. */
#include "generate.h"
#include <pspdebug.h>
#include <string.h>

/* Reset the input length for each run. Only the prompt prefix survives
 * from the input array. Scratch is overwritten on every forward pass. */
static int run_prompt(const MantiDecoder *model, MantiBuffers *b, size_t prompt)
{
    static const uint32_t input[MAX_PROMPT] = {1, 4, 7};
    size_t length = prompt;
    memcpy(b->ids, input, prompt * sizeof *input);
    pspDebugScreenPrintf("Prompt %u: running...\n", (unsigned)prompt);

    // EOS is ID 2 for this vocabulary. A normal budget stop adds four IDs.
    MantiGreedyStop stop = manti_greedy_f32(b->ids, ID_CAPACITY, &length,
                                            NEW_TOKENS, 2, model,
                                            b->scratch, b->count);
    if (stop == MANTI_GREEDY_ERROR) {
        pspDebugScreenPrintf("Decoder error after %u new IDs\n",
                             (unsigned)(length - prompt));
        return -1;
    }

    // Report early stops and unexpected IDs verbatim for comparison.
    pspDebugScreenPrintf("IDs:");
    for (size_t i = 0; i < length; ++i)
        pspDebugScreenPrintf("%s%u", i == prompt ? " -> " : " ", (unsigned)b->ids[i]);
    pspDebugScreenPrintf(" (%s)\n", stop == MANTI_GREEDY_EOS ? "EOS" :
                         stop == MANTI_GREEDY_CONTEXT ? "context" : "budget");
    return 0;
}

/* Use the Step 15 inputs in order. Report the first result before reusing
 * the ID array for the three-token prompt. The caller owns cleanup. */
int manti_generate_prompts(const MantiDecoder *model, MantiBuffers *buffers)
{
    if (!model || !buffers || run_prompt(model, buffers, 1))
        return -1;
    return run_prompt(model, buffers, MAX_PROMPT);
}
