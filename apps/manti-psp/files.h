/* Own the two local assets for the PSP application. */
#ifndef MANTI_PSP_FILES_H
#define MANTI_PSP_FILES_H

#include "ram.h"
#include "manti/model.h"
#include "manti/vocab.h"

typedef struct {
    MantiModel model;
    MantiVocab *vocab;
} MantiFiles;

/* Pass an empty owner and the current memory record. Return zero after both files
 * load and close. Report failures on screen and release partial results. */
int manti_files_load(MantiFiles *files, MantiRam *ram);

/* Release both owners after the last use of their borrowed views. */
void manti_files_free(MantiFiles *files);

#endif
