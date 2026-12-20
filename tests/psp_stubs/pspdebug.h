/* Capture screen messages in the host test process. */
#include <stdio.h>
#define pspDebugScreenPrintf printf
#define pspDebugScreenInit() ((void)0)
#define pspDebugScreenClear() puts("--- page ---")
