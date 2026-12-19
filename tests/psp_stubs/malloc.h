/* Substitute allocator readings and permit a failed workspace allocation.
 * Only the PSP memory module includes this header in the host test. */
#ifndef TEST_PSP_MALLOC_H
#define TEST_PSP_MALLOC_H
#include <stddef.h>
struct mallinfo {
    size_t uordblks, fordblks;
};
struct mallinfo mallinfo(void);
void *test_buffer_malloc(size_t bytes);
#define malloc test_buffer_malloc
#endif
