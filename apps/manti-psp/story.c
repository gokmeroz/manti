/* Drive the existing greedy decoder one token at a time for the story screen.
 * The token sequence is identical to one long greedy call. */
#include "story.h"
#include "manti/detokenize.h"
#include <stdlib.h>
#include <string.h>
#include "starters.inc"

enum { EOS = 2 };

const char *manti_starter_text(unsigned index)
{
    return starters[index].text;
}

/* The last ID needs storage but no forward pass. */
MantiStory *manti_story_create(const MantiDecoder *model, const MantiVocab *vocab)
{
    if (!model || !vocab || model->context_limit < STORY_IDS)
        return NULL;
    size_t count = manti_greedy_scratch_f32(model, STORY_IDS - 1);
    if (!count || count > (SIZE_MAX - sizeof(MantiStory)) / sizeof(float))
        return NULL;
    MantiStory *story = malloc(sizeof *story + count * sizeof(float));
    if (!story)
        return NULL;
    memset(story, 0, sizeof *story);
    story->model = model;
    story->vocab = vocab;
    story->scratch_count = count;
    return story;
}

/* A character can span several byte tokens. While it is incomplete, keep
 * the previous valid text and wait for the remaining bytes. A character has
 * at most four bytes, so a longer wait means the bytes are invalid. */
static int update_text(MantiStory *s)
{
    MantiTextStatus status = manti_detokenize(s->vocab, s->ids, s->length, s->text,
                                              sizeof s->text, &s->bytes);
    s->held = status == MANTI_TEXT_UTF8 ? s->held + 1 : 0;
    return status == MANTI_TEXT_OK || (status == MANTI_TEXT_UTF8 && s->held < 4) ? 0 : -1;
}

void manti_story_begin(MantiStory *s, unsigned starter)
{
    const MantiStarter *opening = &starters[starter];
    memcpy(s->ids, opening->ids, opening->count * sizeof *s->ids);
    s->length = opening->count;
    s->pause_at = s->length + STORY_PART;
    s->bytes = s->held = 0;
    s->state = update_text(s) ? STORY_FAILED : STORY_WRITING;
    s->opening_bytes = s->bytes;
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

void manti_story_step(MantiStory *s)
{
    if (s->state != STORY_WRITING)
        return;
    MantiGreedyStop stop = manti_greedy_f32(s->ids, STORY_IDS, &s->length, 1, EOS,
                                            s->model, s->scratch, s->scratch_count);
    if (stop == MANTI_GREEDY_ERROR || update_text(s))
        s->state = STORY_FAILED;
    else if (stop == MANTI_GREEDY_EOS)
        s->state = STORY_ENDED;
    else if (s->length == STORY_IDS || (s->length >= STORY_CLOSE && sentence_complete(s)))
        s->state = STORY_FULL;
    else if (s->length >= s->pause_at && sentence_complete(s))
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
