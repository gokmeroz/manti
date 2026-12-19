/* Shared sequential input for local model and vocabulary files. */
#ifndef MANTI_READER_H
#define MANTI_READER_H

#include <stddef.h>

/* Return zero only after filling the entire destination. The caller owns source. */
typedef int (*MantiRead)(void *source, unsigned char *dst, size_t bytes);

#endif
