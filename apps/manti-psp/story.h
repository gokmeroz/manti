/* Write one story a token at a time so the interface stays responsive.
 * Portable: no PSP headers, screen output or file access. */
#ifndef MANTI_PSP_STORY_H
#define MANTI_PSP_STORY_H

#include "manti/encoder.h"
#include "manti/greedy.h"
#include "manti/sampling.h"
#include "manti/pieces.h"

/* STORY_IDS limits the total length, including the opening. Stay within
 * the 256-position cache and bound repetition. MP01 permits 15 bytes per ID.
 * STORY_PART is the minimum number of new tokens before a pause. From
 * STORY_CLOSE on, the next complete sentence ends the story, because another
 * part would probably be cut off in the middle of a word. */
enum { MANTI_STARTERS = 5, STARTER_IDS = 16, STORY_IDS = 128, STORY_PART = 30,
       STORY_CLOSE = 100, STORY_BYTES = STORY_IDS * 15, STORY_VOCAB = 4096 };

typedef struct {
    const char *text;
    size_t count;
    uint32_t ids[STARTER_IDS];
} MantiStarter;

/* PAUSED stories can continue. ENDED means end-of-text, FULL means that the
 * story ended at or close to the length limit. FAILED keeps the last valid text. */
typedef enum { STORY_PAUSED, STORY_WRITING, STORY_ENDED, STORY_FULL, STORY_FAILED } MantiStoryState;

/* Text holds bytes of UTF-8 without a terminator. The first opening_bytes
 * come from the chosen opening, the rest from the model. */
typedef struct {
    MantiCache *cache;
    const MantiPieces *pieces;
    size_t opening_ids;
    uint64_t (*now_us)(void);  // Optional monotonic clock for prompt forwards only.
    uint64_t prefill_us;
    int timer_failed;
    MantiStoryState state;
    size_t length, pause_at;
    uint32_t ids[STORY_IDS];
    size_t bytes, opening_bytes;
    size_t held;  // Consecutive tokens that left a character incomplete.
    unsigned char text[STORY_BYTES];
    MantiSampling sampling;
    uint32_t next_seed, random_state;
    MantiCandidate candidates[STORY_VOCAB];
    float logits[STORY_VOCAB];
} MantiStory;

/* Text of an opening for the menu. Index must be below MANTI_STARTERS. */
const char *manti_starter_text(unsigned index);

/* Borrow both owners and allocate the workspace for the longest story.
 * Return NULL if the model's context is too short or memory runs out.
 * Release the story before either borrowed asset. */
MantiStory *manti_story_create(const MantiDecoder *model, const MantiPieces *pieces);
void manti_story_free(MantiStory *story);

/* Enable varied continuations starting with the next opening. */
void manti_story_vary(MantiStory *story, uint32_t seed);

/* Replace the current story. The opening is readable at once. */
void manti_story_begin(MantiStory *story, unsigned starter);

/* The OSK accepts more than the app limit so a long opening gets an
 * actionable error. Reserve BOS separately and at least 95 story slots. */
enum { OSK_UNITS = 128, OPENING_CHARS = 64, OPENING_TOKENS = 32 };
typedef enum { INPUT_OK, INPUT_EMPTY, INPUT_LONG, INPUT_UNSUPPORTED,
               INPUT_DENSE, INPUT_KEYBOARD } MantiInput;

/* Validate a bounded, zero-terminated UTF-16 field before replacing a story. */
MantiInput manti_story_type(MantiStory *story, const MantiEncoder *encoder,
                            const uint16_t input[OSK_UNITS]);

/* Feed one ID while WRITING. Pause after a complete sentence. */
void manti_story_step(MantiStory *story);

/* Stop after the current token, or continue a paused story. */
void manti_story_stop(MantiStory *story);
void manti_story_continue(MantiStory *story);

/* Count runs of characters between white space, for the progress line. */
unsigned manti_story_words(const MantiStory *story);

#endif
