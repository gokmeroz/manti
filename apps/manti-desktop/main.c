/* Run fixed offline prompts from a local model and vocabulary. Write escaped
 * text to stdout, or use --json to capture scores, IDs and exact bytes. */
#include "manti/detokenize.h"
#include "manti/greedy.h"
#include "manti/model.h"
#include "manti/pieces.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PROMPT_MAX = 8, BUDGET = 4, MAX_IDS = PROMPT_MAX + BUDGET };

typedef struct {
    size_t length;
    uint32_t ids[PROMPT_MAX];
} Prompt;

// Step 34 prompts encoded offline. The original baseline uses different specials.
static const Prompt manti[] = {
    {5, {0, 2033, 1681, 260, 640}},
    {8, {0, 286, 859, 1102, 536, 748, 282, 569}},
    {7, {0, 2578, 910, 263, 1199, 15, 1247}}
};
static const Prompt stories[] = {{1, {1}}, {3, {1, 4, 7}}};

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

/* Keep Mantı's raw BPE bytes separate from the baseline's space rules. */
static int run(const MantiDecoder *model, const MantiVocab *vocab,
               const MantiPieces *pieces, float *work, size_t count,
               const Prompt *input, uint32_t eos, int json)
{
    uint32_t ids[MAX_IDS];
    size_t prompt = input->length, length = prompt, bytes;
    unsigned char text[MAX_IDS * 15];
    memcpy(ids, input->ids, prompt * sizeof *ids);
    if (manti_greedy_f32(ids, MAX_IDS, &length, BUDGET, eos, model,
                         work, count) < 0)
        return -1;
    if (pieces) {
        if (manti_pieces_decode(pieces, ids, length, text, sizeof text, &bytes))
            return -1;
    } else if (manti_detokenize(vocab, ids, length, text, sizeof text, &bytes)) {
        return -1;
    }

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
    MantiPieces *pieces = NULL;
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
    size_t size = model.decoder.vocab_size;
    if (file && size == 4096)
        pieces = manti_pieces_load(read_exact, file, bytes, size);
    else if (file)
        vocab = manti_vocab_load(read_exact, file, bytes, size);
    if (!pieces && !vocab) {
        fprintf(stderr, "Cannot load vocabulary %s\n", argv[2 + json]);
        goto done;
    }
    fclose(file);
    file = NULL;

    // Reserve for the longest actual prefix, preserving the baseline's limits.
    const Prompt *prompts = pieces ? manti : stories;
    size_t runs = pieces ? sizeof manti / sizeof *manti : sizeof stories / sizeof *stories;
    uint32_t eos = pieces ? 1 : 2;
    size_t limit = (pieces ? PROMPT_MAX : 3) + BUDGET;
    size_t count = manti_greedy_scratch_f32(&model.decoder, limit - 1);
    if (model.decoder.context_limit < limit || !count ||
        !(work = malloc(count * sizeof *work))) {
        fputs("Insufficient context or workspace\n", stderr);
        goto done;
    }
    if (json)
        printf("{\"eos\": %u, \"max_new_tokens\": %d, \"runs\": [\n", (unsigned)eos, BUDGET);
    for (size_t i = 0; i < runs; ++i) {
        if (json && i)
            puts(",");
        if (run(&model.decoder, vocab, pieces, work, count, prompts + i, eos, json))
            goto inference_error;
    }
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
    manti_pieces_free(pieces);
    manti_vocab_free(vocab);
    manti_model_free(&model);
    return result;
}
