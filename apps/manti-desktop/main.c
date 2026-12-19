/* Run two offline prompts from a local model and vocabulary. Write escaped
 * text to stdout, or use --json to capture scores, IDs and exact bytes. */
#include "manti/detokenize.h"
#include "manti/greedy.h"
#include "manti/model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PROMPT_MAX = 3, BUDGET = 4, EOS = 2, MAX_IDS = PROMPT_MAX + BUDGET };

/* The portable loaders require the entire requested span on each call. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    return fread(dst, 1, bytes, source) == bytes ? 0 : -1;
}

/* Measure a seekable local file and leave it ready for sequential reads. */
static FILE *open_input(const char *path, uint64_t *bytes)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        return NULL;
    long end = fseek(file, 0, SEEK_END) ? -1 : ftell(file);
    if (end < 0 || fseek(file, 0, SEEK_SET)) {
        fclose(file);
        return NULL;
    }
    *bytes = (uint64_t)end;
    return file;
}

/* Emit a complete array, including the prompt in the greedy result. */
static void print_ids(const uint32_t *ids, size_t count)
{
    putchar('[');
    for (size_t i = 0; i < count; ++i)
        printf("%s%u", i ? ", " : "", (unsigned)ids[i]);
    putchar(']');
}

/* The parity prompt starts with two control bytes. Never send them to
 * the terminal. Escape backslashes too so literal escape text is distinct. */
static void display(const unsigned char *text, size_t bytes)
{
    for (size_t i = 0; i < bytes; ++i) {
        unsigned c = text[i];
        if (c < 32 || c == 127 || c == '\\')
            printf("\\x%02x", c);
        else
            putchar((int)c);
    }
    putchar('\n');
}

/* Run one complete sequence. The validated vocabulary limits each piece
 * to seven bytes, including pieces that contain more than one character. */
static int run(const MantiDecoder *model, const MantiVocab *vocab,
               float *work, size_t count, size_t prompt, int json)
{
    // The short prompt is the first ID of the three-ID parity prompt.
    uint32_t ids[MAX_IDS] = {1, 4, 7};
    size_t length = prompt, bytes;
    unsigned char text[MAX_IDS * 7];
    if (manti_greedy_f32(ids, MAX_IDS, &length, BUDGET, EOS, model,
                         work, count) < 0 ||
        manti_detokenize(vocab, ids, length, text, sizeof text, &bytes))
        return -1;

    if (!json) {
        print_ids(ids, prompt);
        fputs(" -> ", stdout);
        display(text, bytes);
        return 0;
    }

    // Greedy generation overwrites scratch. Recompute just the original
    // prompt so each reference row corresponds to one prompt position.
    size_t scores = prompt * model->vocab_size;
    if (count <= scores ||
        manti_decoder_forward_f32(work, scores, ids, prompt, model,
                                  work + scores, count - scores))
        return -1;
    for (size_t i = 0; i < scores; ++i)
        if (!isfinite(work[i]))
            return -1;

    printf("  {\"prompt\": ");
    print_ids(ids, prompt);
    printf(", \"ids\": ");
    print_ids(ids, length);
    printf(", \"byte_count\": %zu, \"text_hex\": \"", bytes);
    for (size_t i = 0; i < bytes; ++i)
        printf("%02x", (unsigned)text[i]);
    // Nine significant decimal digits preserve every finite FP32 score.
    printf("\",\n   \"logits\": [");
    for (size_t i = 0; i < scores; ++i) {
        if (i)
            putchar(',');
        printf("%s%.9g", i % 8 ? " " : "\n    ", work[i]);
    }
    printf("\n   ]}");
    return 0;
}

/* Load both inputs once. Release all owners even if the second run fails. */
int main(int argc, char **argv)
{
    int json = argc > 1 && !strcmp(argv[1], "--json");
    if (argc != 3 + json) {
        fprintf(stderr, "Usage: %s [--json] MODEL VOCAB\n", argv[0]);
        return 1;
    }
    MantiModel model = {0};
    MantiVocab *vocab = NULL;
    float *work = NULL;
    int result = 1;
    uint64_t bytes;
    FILE *file = open_input(argv[1 + json], &bytes);
    if (!file || manti_model_load(&model, read_exact, file, bytes)) {
        fprintf(stderr, "Cannot load model %s\n", argv[1 + json]);
        goto done;
    }
    fclose(file);
    file = open_input(argv[2 + json], &bytes);
    if (!file || !(vocab = manti_vocab_load(read_exact, file, bytes,
                                             model.decoder.vocab_size))) {
        fprintf(stderr, "Cannot load vocabulary %s\n", argv[2 + json]);
        goto done;
    }
    fclose(file);
    file = NULL;

    // Reserve one workspace for both prompts. The seventh ID is appended
    // after the final forward pass, so only six positions need scoring.
    size_t count = manti_greedy_scratch_f32(&model.decoder, MAX_IDS - 1);
    if (model.decoder.context_limit < MAX_IDS || !count ||
        !(work = malloc(count * sizeof *work))) {
        fputs("Insufficient context or workspace\n", stderr);
        goto done;
    }
    if (json)
        printf("{\"eos\": %d, \"max_new_tokens\": %d, \"runs\": [\n", EOS, BUDGET);
    if (run(&model.decoder, vocab, work, count, 1, json))
        goto inference_error;
    if (json)
        puts(",");
    if (run(&model.decoder, vocab, work, count, PROMPT_MAX, json))
        goto inference_error;
    if (json)
        puts("\n]}");
    if (fflush(stdout) || ferror(stdout)) {
        fputs("Cannot write output\n", stderr);
        goto done;
    }
    result = 0;
    goto done;

inference_error:
    fputs("Generation or text conversion failed\n", stderr);
done:
    if (file)
        fclose(file);
    free(work);
    manti_vocab_free(vocab);
    manti_model_free(&model);
    return result;
}
