/* Exercise validated INT4 projections under sanitizers. Read six native
 * scales and 96 packed bytes from stdin, print columns and a dot product. */
#include "manti/scalar.h"
#include <stdio.h>
#include <stdlib.h>

/* Three rows of 35 weights each span a full and a partial block. */
int main(void)
{
    float *matrix = malloc(6 * sizeof(float) + 96);
    if (!matrix)
        return 1;
    int result = 1;
    if (fread(matrix, sizeof(float), 6, stdin) != 6 ||
        fread(matrix + 6, 1, 96, stdin) != 96)
        goto done;

    // Check bounds before dereferencing any borrowed storage.
    float y[3], x[35] = {0}, row[35];
    if (!manti_embedding_i4(row, matrix, 3, 35, 3) ||
        !manti_project(y, matrix, x, 3, 35, 42) ||
        !manti_project(y, matrix, x, SIZE_MAX / 8, 1, MANTI_INT4) ||
        !manti_project(y, matrix, x, 3, 0, MANTI_INT4))
        goto done;

    // Unit vectors isolate each weight. Check embedding lookup against the
    // same column before returning the values for independent Python checks.
    for (size_t c = 0; c < 35; ++c) {
        x[c] = 1;
        if (manti_project(y, matrix, x, 3, 35, MANTI_INT4))
            goto done;
        for (size_t r = 0; r < 3; ++r)
            if (manti_embedding_i4(row, matrix, 3, 35, r) || row[c] != y[r])
                goto done;
        printf("%a %a %a\n", y[0], y[1], y[2]);
        x[c] = 0;
    }

    // Alternating signs exercise cancellation across the block boundary.
    for (int c = 0; c < 35; ++c)
        x[c] = (c % 7 - 3) * 0.125f;
    if (manti_project(y, matrix, x, 3, 35, MANTI_INT4))
        goto done;
    printf("%a %a %a\n", y[0], y[1], y[2]);
    result = 0;
done:
    free(matrix);
    return result;
}
