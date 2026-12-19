/* Generate and display both sequences locally. No expected outputs or scores are built in. */
#include "generate.h"
#include "manti/detokenize.h"
#include <pspdebug.h>
#include <string.h>

/* Decode the prompt and continuation together so BOS and whitespace
 * follow the desktop rules. Never print stale bytes after an error. */
static int show_text(const MantiVocab *vocab, MantiBuffers *b, size_t length)
{
    size_t bytes;
    MantiTextStatus status = manti_detokenize(vocab, b->ids, length,
                                              b->text, sizeof b->text, &bytes);
    if (status != MANTI_TEXT_OK) {
        pspDebugScreenPrintf("Text error: %s\n", status == MANTI_TEXT_UTF8 ?
                             "invalid UTF-8" : status == MANTI_TEXT_SPACE ?
                             "buffer too small" : "invalid token sequence");
        return -1;
    }

    // The debug font is byte-oriented. Use printable ASCII and escape
    // controls, backslashes and non-ASCII bytes. NUL is data, not an end
    // marker. A fixed format string keeps model output such as '%' literal.
    pspDebugScreenPrintf("Text: ");
    for (size_t i = 0; i < bytes; ++i) {
        unsigned c = b->text[i];
        if (c < 32 || c > 126 || c == '\\')
            pspDebugScreenPrintf("\\x%02x", c);
        else
            pspDebugScreenPrintf("%c", (int)c);
    }
    pspDebugScreenPrintf("\n");
    return 0;
}

/* Reset the input length for each run. Only the prompt prefix survives
 * from the input array. Scratch is overwritten on every forward pass. */
static int run_prompt(const MantiDecoder *model, const MantiVocab *vocab,
                      MantiBuffers *b, size_t prompt)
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
    return show_text(vocab, b, length);
}

/* Use the Step 15 inputs in order. Report the first result before reusing
 * the ID array for the three-token prompt. The caller owns cleanup. */
int manti_generate_prompts(const MantiDecoder *model, const MantiVocab *vocab,
                           MantiBuffers *buffers)
{
    if (!model || !vocab || !buffers || run_prompt(model, vocab, buffers, 1))
        return -1;
    return run_prompt(model, vocab, buffers, MAX_PROMPT);
}
