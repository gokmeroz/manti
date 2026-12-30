/* Feed the cached decoder one ID at a time for greedy or sampled stories. */
#include "story.h"
#include "manti/detokenize.h"
#include <stdlib.h>
#include <string.h>
#include "starters.inc"

enum { EOS = 1 };

const char *manti_starter_text(unsigned index)
{
    return starters[index].text;
}

/* Keep one output row and one cache for the lifetime of the loaded model. */
MantiStory *manti_story_create(const MantiDecoder *model, const MantiPieces *pieces)
{
    if (!model || !pieces || model->context_limit < STORY_IDS ||
        model->profile != MANTI_INT8 || model->vocab_size != STORY_VOCAB)
        return NULL;
    MantiStory *story = calloc(1, sizeof *story);
    if (!story)
        return NULL;
    story->cache = manti_cache_create(model);
    if (!story->cache) {
        free(story);
        return NULL;
    }
    story->pieces = pieces;
    story->sampling.top_p = 1;  // Default to the Step 40 greedy reference.
    return story;
}

/* The cache borrows the decoder and must be gone before the weights. */
void manti_story_free(MantiStory *story)
{
    if (story)
        manti_cache_free(story->cache);
    free(story);
}

/* A character can span several byte tokens. While it is incomplete, keep
 * the previous valid text and wait for the remaining bytes. A character has
 * at most four bytes, so a longer wait means the bytes are invalid. */
static int update_text(MantiStory *s)
{
    size_t bytes;
    if (manti_pieces_decode(s->pieces, s->ids, s->length, s->text, sizeof s->text, &bytes))
        return -1;
    // The previous prefix is unchanged. Only publish complete UTF-8.
    if (!manti_utf8_valid(s->text, bytes))
        return ++s->held < 4 && s->length < STORY_IDS && s->ids[s->length - 1] != EOS ? 0 : -1;
    s->held = 0;
    s->bytes = bytes;
    return 0;
}

/* Use a bounded shortlist to limit unlikely pieces from the early checkpoint. */
void manti_story_vary(MantiStory *s, uint32_t seed)
{
    s->sampling = (MantiSampling){0.8f, 32, 0.9f};
    s->next_seed = seed;
}

/* Reset only on a new selection. Resume keeps every completed cache row. */
static void begin(MantiStory *s, const uint32_t *ids, size_t count)
{
    memcpy(s->ids, ids, count * sizeof *ids);
    manti_cache_reset(s->cache);
    s->prefill_us = 0;
    s->timer_failed = 0;
    // Starting a new story advances the seed independently of its length.
    s->random_state = s->next_seed++;
    s->length = s->opening_ids = count;
    s->pause_at = s->length + STORY_PART;
    s->bytes = s->held = 0;
    s->state = update_text(s) ? STORY_FAILED : STORY_WRITING;
    s->opening_bytes = s->bytes;
}

/* Built-in openings already contain BOS and use the same cache reset. */
void manti_story_begin(MantiStory *s, unsigned starter)
{
    const MantiStarter *opening = &starters[starter];
    begin(s, opening->ids, opening->count);
}

/* Convert only characters the baked font can show faithfully. Reject
 * controls and surrogate units, including pairs outside that repertoire.
 * Each supported UTF-16 unit expands to at most two UTF-8 bytes. */
MantiInput manti_story_type(MantiStory *s, const MantiEncoder *encoder,
                            const uint16_t input[OSK_UNITS])
{
    unsigned char text[2 * OPENING_CHARS];
    uint16_t scratch[sizeof text];
    uint32_t ids[1 + OPENING_TOKENS] = {0};  // BOS is ID 0, never textual.
    size_t bytes = 0, count = 0;
    int visible = 0;
    for (size_t i = 0; input[i]; ++i) {
        if (i == OPENING_CHARS)
            return INPUT_LONG;
        uint16_t ch = input[i];
        if (ch == 0x131) {
            text[bytes++] = 0xc4;
            text[bytes++] = 0xb1;
        } else if (ch >= 32 && ch <= 126) {
            text[bytes++] = (unsigned char)ch;
        } else {
            return INPUT_UNSUPPORTED;
        }
        visible |= ch != ' ';
    }
    if (!visible)
        return INPUT_EMPTY;
    // The validated loader supplies the encoder. With one scratch slot per
    // byte, the only remaining size failure is an oversized token sequence.
    if (manti_encode(encoder, text, bytes, scratch, sizeof text,
                     ids + 1, OPENING_TOKENS, &count))
        return INPUT_DENSE;
    begin(s, ids, count + 1);
    return INPUT_OK;
}

/* Accept a sentence only outside quotation marks. Otherwise the pause would
 * fall between a question mark and its closing quote. */
static int sentence_complete(const MantiStory *s)
{
    size_t end = s->bytes, quotes = 0;
    for (size_t i = 0; i < s->bytes; ++i)
        quotes += s->text[i] == '"';
    while (end && (s->text[end - 1] == ' ' || s->text[end - 1] == '\n' ||
                   s->text[end - 1] == '"'))
        --end;
    return !(quotes % 2) && end && strchr(".!?", s->text[end - 1]) && s->text[end - 1];
}

/* Prefill and generation each consume one ID per update. The last opening
 * row predicts the first new token, so never replay it after a pause. */
void manti_story_step(MantiStory *s)
{
    if (s->state != STORY_WRITING)
        return;
    size_t pos = manti_cache_length(s->cache);
    // Exclude display, pauses, sampling and text conversion from prefill.
    int measuring = s->now_us && pos < s->opening_ids && !s->timer_failed;
    uint64_t start = measuring ? s->now_us() : 0;
    if (pos >= s->length || s->length >= STORY_IDS ||
        manti_cache_step(s->cache, s->ids[pos], s->logits, STORY_VOCAB)) {
        s->state = STORY_FAILED;
        return;
    }
    if (measuring) {
        uint64_t end = s->now_us();
        if (end <= start || end - start > UINT64_MAX - s->prefill_us)
            s->timer_failed = 1;
        else
            s->prefill_us += end - start;
    }
    if (pos + 1 < s->length)
        return;

    uint32_t next;
    // Exclude BOS from sampled text. Preserve the original greedy BOS check.
    size_t offset = s->sampling.temperature > 0;
    if (manti_sample_f32(&next, s->logits + offset, STORY_VOCAB - offset,
                         s->sampling, &s->random_state, s->candidates, STORY_VOCAB) ||
        (!offset && !next)) {
        s->state = STORY_FAILED;  // A second BOS is not a text piece.
        return;
    }
    next += (uint32_t)offset;
    s->ids[s->length++] = next;
    if (update_text(s))
        s->state = STORY_FAILED;
    else if (next == EOS)
        s->state = STORY_ENDED;
    else if (s->length == STORY_IDS || (s->length >= STORY_CLOSE && !s->held && sentence_complete(s)))
        s->state = STORY_FULL;
    else if (s->length >= s->pause_at && !s->held && sentence_complete(s))
        s->state = STORY_PAUSED;
}

void manti_story_stop(MantiStory *s)
{
    if (s->state == STORY_WRITING)
        s->state = STORY_PAUSED;
}

void manti_story_continue(MantiStory *s)
{
    if (s->state != STORY_PAUSED)
        return;
    s->pause_at = s->length + STORY_PART;
    s->state = STORY_WRITING;
}

unsigned manti_story_words(const MantiStory *s)
{
    unsigned words = 0;
    int inside = 0;
    for (size_t i = 0; i < s->bytes; ++i) {
        int blank = s->text[i] == ' ' || s->text[i] == '\n';
        words += !blank && !inside;
        inside = !blank;
    }
    return words;
}
