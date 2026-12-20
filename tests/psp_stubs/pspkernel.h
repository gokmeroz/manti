/* Run the PSP entry point on the host with a deterministic clock. */
#ifndef MANTI_TEST_KERNEL_H
#define MANTI_TEST_KERNEL_H
#include <pspiofilemgr.h>
#define PSP_MODULE_INFO(...) extern int test_module
#define PSP_MAIN_THREAD_ATTR(...) extern int test_thread
#define PSP_HEAP_SIZE_KB(...) extern int test_heap
#define sceKernelExitGame() ((void)0)
#define sceKernelDelayThreadCB(us) ((void)0)
#define sceKernelCreateCallback(name, cb, arg) ((void)cb, 1)
#define sceKernelRegisterExitCallback(id) 0
uint64_t sceKernelGetSystemTimeWide(void);
#endif
