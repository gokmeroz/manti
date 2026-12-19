/* Host substitutes for the PSP file calls used by the application loader. */
#ifndef TEST_PSP_IO_H
#define TEST_PSP_IO_H
#include <stdint.h>
typedef int SceUID;
typedef int64_t SceOff;
enum { PSP_O_RDONLY = 1, PSP_SEEK_SET = 0, PSP_SEEK_END = 2 };
SceUID sceIoOpen(const char *path, int flags, int mode);
SceOff sceIoLseek(SceUID fd, SceOff offset, int whence);
int sceIoRead(SceUID fd, void *dst, unsigned size);
int sceIoClose(SceUID fd);
#endif
