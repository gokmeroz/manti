/* Own either Mantı story assets or the legacy hardware check pair. */
#ifndef MANTI_PSP_FILES_H
#define MANTI_PSP_FILES_H

#include "timing.h"
#include "manti/encoder.h"
#include "manti/model.h"
#include "manti/pieces.h"
#include "manti/vocab.h"

/* The reason for a failed load, for the message on the problem screen. */
typedef enum {
    FILES_OK, FILES_MISSING, FILES_SIZE, FILES_READ, FILES_DAMAGED, FILES_MEMORY
} MantiFileProblem;

/* Name and code describe the last file opened. Code is a PSP error or zero.
 * All three problem fields stay readable after manti_files_free(). */
typedef struct {
    MantiModel model;
    MantiVocab *vocab;
    MantiPieces *pieces;
    MantiEncoder *encoder;
    MantiFileProblem problem;
    const char *name;
    int code;
} MantiFiles;

/* Pass an empty owner and writable memory and timing records. Return zero
 * after both files close. On error, discard timings and release partial loads. */
int manti_files_load(MantiFiles *files, MantiRam *ram, MantiTrial *trial);

/* Report model read progress in bytes. The final callback precedes validation. */
typedef void (*MantiProgress)(unsigned done, unsigned total);
int manti_story_load(MantiFiles *files, MantiRam *ram, MantiProgress progress);

/* Release all owners after the last use of their borrowed views. */
void manti_files_free(MantiFiles *files);

#endif
