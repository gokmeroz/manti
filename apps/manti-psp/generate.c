/* Generate and display both sequences locally. No expected outputs or scores are built in. */
#include "generate.h"
#include "manti/detokenize.h"
#include <pspdebug.h>
#include <pspkernel.h>
#include <string.h>

/* Decode the prompt and continuation together so BOS and whitespace
 * follow the desktop rules. Never print stale bytes after an error. */
static int show_text(const MantiVocab *vocab, MantiBuffers *b, size_t length,
                     PromptTiming *sample)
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

    // Preserve the actual bytes before scratch reuse and display escaping.
    sample->bytes = bytes;
    memcpy(sample->text, b->text, bytes);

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
                      MantiBuffers *b, size_t prompt, PromptTiming *sample)
{
    static const uint32_t input[MAX_PROMPT] = {1, 4, 7};
    size_t length = prompt;
    memcpy(b->ids, input, prompt * sizeof *input);
    pspDebugScreenPrintf("Prompt %u: running...\n", (unsigned)prompt);

    // Reserve enough space for the longest prefix before splitting scratch.
    // The first forward pass supplies both prefill and the first token.
    size_t required = manti_greedy_scratch_f32(model, prompt + NEW_TOKENS - 1);
    if (!required || required > b->count)
        goto decoder_error;
    size_t scores = prompt * model->vocab_size;
    uint64_t start = sceKernelGetSystemTimeWide();
    if (manti_decoder_forward_f32(b->scratch, scores, b->ids, prompt, model,
                                  b->scratch + scores, b->count - scores))
        goto decoder_error;
    uint64_t prefilled = sceKernelGetSystemTimeWide();
    if (manti_argmax_f32(&b->ids[prompt], b->scratch + scores - model->vocab_size,
                         model->vocab_size))
        goto decoder_error;
    ++length;
    uint64_t first = sceKernelGetSystemTimeWide();

    // The existing greedy loop handles EOS, context and full-prefix replay.
    // Its input now includes the first generated ID. Do not count it twice.
    MantiGreedyStop stop = manti_greedy_f32(b->ids, ID_CAPACITY, &length,
                                            NEW_TOKENS - 1, 2, model,
                                            b->scratch, b->count);
    uint64_t end = sceKernelGetSystemTimeWide();
    if (stop == MANTI_GREEDY_ERROR)
        goto decoder_error;
    if (prefilled <= start || first < prefilled || end < first ||
        (length > prompt + 1 && end == first)) {
        pspDebugScreenPrintf("Prompt timer error\n");
        return -1;
    }
    sample->prefill_us = prefilled - start;
    sample->first_us = first - start;
    sample->generated = length - prompt;
    sample->decode_us = sample->generated > 1 ? end - first : 0;
    memcpy(sample->ids, b->ids + prompt, sample->generated * sizeof *sample->ids);

    // Report early stops and unexpected IDs verbatim for comparison.
    pspDebugScreenPrintf("IDs:");
    for (size_t i = 0; i < length; ++i)
        pspDebugScreenPrintf("%s%u", i == prompt ? " -> " : " ", (unsigned)b->ids[i]);
    pspDebugScreenPrintf(" (%s)\n", stop == MANTI_GREEDY_EOS ? "EOS" :
                         stop == MANTI_GREEDY_CONTEXT ? "context" : "budget");
    return show_text(vocab, b, length, sample);

decoder_error:
    pspDebugScreenPrintf("Decoder error after %u new IDs\n",
                         (unsigned)(length - prompt));
    return -1;
}

/* Use the Step 15 inputs in order. Report the first result before reusing
 * the ID array for the three-token prompt. The caller owns cleanup. */
int manti_generate_prompts(const MantiDecoder *model, const MantiVocab *vocab,
                           MantiBuffers *buffers, MantiTrial *trial)
{
    if (!model || !vocab || !buffers || !trial ||
        run_prompt(model, vocab, buffers, 1, &trial->prompts[0]))
        return -1;
    return run_prompt(model, vocab, buffers, MAX_PROMPT, &trial->prompts[1]);
}
