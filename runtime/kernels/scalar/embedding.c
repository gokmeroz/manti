/* Turn one token ID into the initial hidden vector for the scalar decoder. */
#include "manti/scalar.h"

#include <stdint.h>
#include <string.h>

/* Validate the row and table dimensions before computing any address.
 * The caller owns the table and a separate output buffer of width floats. */
int manti_embedding_f32(float *output, const float *table, size_t vocab_size,
                        size_t width, size_t token_id)
{
    // IDs start at zero, so vocab_size itself is already out of bounds.
    if (!output || !table || !width || token_id >= vocab_size) {
        return -1;
    }

    // Check the table's byte size by division first. This protects both
    // the row offset and the copy length from overflow on a 32-bit PSP.
    if (vocab_size > SIZE_MAX / sizeof(float) / width) {
        return -1;
    }

    // Pointer arithmetic counts floats, while memcpy counts bytes.
    // Copy the row so later decoder updates preserve the tied output weights.
    const float *row = table + token_id * width;
    memcpy(output, row, width * sizeof(float));
    return 0;
}
