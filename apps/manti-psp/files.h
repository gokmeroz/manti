/* Own the two local assets for the PSP application. */
#ifndef MANTI_PSP_FILES_H
#define MANTI_PSP_FILES_H

#include "timing.h"
#include "manti/model.h"
#include "manti/vocab.h"

typedef struct {
    MantiModel model;
    MantiVocab *vocab;
} MantiFiles;

/* Pass an empty owner and writable memory and timing records. Return zero
 * after both files close. On error, discard timings and release partial loads. */
int manti_files_load(MantiFiles *files, MantiRam *ram, MantiTrial *trial);

/* Release both owners after the last use of their borrowed views. */
void manti_files_free(MantiFiles *files);

#endif
