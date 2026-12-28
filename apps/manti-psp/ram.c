/* Size one allocation for both prompts and sample PSP memory in bytes. */
#include "ram.h"
#include <stdlib.h>
#include <malloc.h>
#include <pspsysmem.h>
#include <pspdebug.h>

/* The last generated ID needs storage but no forward pass. A seven-ID
 * result therefore needs room for at most six rows of scores. */
MantiBuffers *manti_buffers_create(const MantiDecoder *model)
{
    if (!model || model->context_limit < ID_CAPACITY)
        return NULL;
    size_t count = manti_greedy_scratch_f32(model, ID_CAPACITY - 1);
    if (!count || count > (SIZE_MAX - sizeof(MantiBuffers)) / sizeof(float))
        return NULL;

    size_t bytes = sizeof(MantiBuffers) + count * sizeof(float);
    MantiBuffers *buffers = malloc(bytes);
    if (!buffers)
        return NULL;

    // Touch the entire allocation during this diagnostic, before measuring
    // free memory. Volatile stores prevent removal of the unused test writes.
    volatile unsigned char *data = (volatile unsigned char *)buffers;
    for (size_t i = 0; i < bytes; ++i)
        data[i] = 0;
    buffers->count = count;
    return buffers;
}

/* mallinfo describes the allocator arena. The two kernel calls describe
 * the user partition, which may already exclude the reserved C heap. */
size_t manti_ram_sample(MantiRam *ram, const char *stage)
{
    struct mallinfo heap = mallinfo();
    unsigned available = sceKernelTotalFreeMemSize();
    unsigned largest = sceKernelMaxFreeMemSize();
    // Track separate low-water marks. Arena and partition can overlap
    // and may reach their minima at different stages of the same trial.
    if (!ram->sampled || heap.fordblks < ram->min_arena)
        ram->min_arena = heap.fordblks;
    if (!ram->sampled || available < ram->min_free)
        ram->min_free = available;
    if (!ram->sampled || largest < ram->min_largest)
        ram->min_largest = largest;
    ram->sampled = 1;
    if (heap.uordblks > ram->peak_used)
        ram->peak_used = heap.uordblks;

    if (stage)
        pspDebugScreenPrintf("%-8s %9u %9u %10u %10u\n", stage,
                         (unsigned)heap.uordblks, (unsigned)heap.fordblks,
                         available, largest);
    return heap.uordblks;
}
