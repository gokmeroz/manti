/* Run the PSP file adapter against two host files and an optional fault.
 * Verify path, access, cleanup and the lifetime of both loaded objects. */
#include "files.h"
#include <pspiofilemgr.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>

static FILE *file;
static int opened, closed;
static const char *paths[2], *fault;

/* Reject writes, path changes, unexpected retries and simultaneous handles. */
SceUID sceIoOpen(const char *path, int flags, int mode)
{
    const char *expected[] = {"ms0:/PSP/GAME/Manti/stories260K.manti",
                              "ms0:/PSP/GAME/Manti/tok512.bin"};
    assert(!file && opened < 2 && !strcmp(path, expected[opened]));
    assert(flags == PSP_O_RDONLY && !mode);
    if (opened == 1 && !strcmp(fault, "open"))
        return -7;
    file = fopen(paths[opened], "rb");
    assert(file);
    return ++opened;
}

/* Simulate an invalid offset larger than 32 bits and failures in both seeks. */
SceOff sceIoLseek(SceUID fd, SceOff offset, int whence)
{
    assert(file && fd == opened && !offset);
    assert(whence == PSP_SEEK_END || whence == PSP_SEEK_SET);
    if (whence == PSP_SEEK_END && !strcmp(fault, "seek"))
        return -8;
    if (whence == PSP_SEEK_SET && !strcmp(fault, "rewind"))
        return -9;
    assert(!fseek(file, 0, whence == PSP_SEEK_END ? SEEK_END : SEEK_SET));
    SceOff position = ftell(file);
    if (whence == PSP_SEEK_END && !strcmp(fault, "large"))
        position += INT64_C(1) << 32;
    return position;
}

/* Force multiple reads for every long span, including the model header. */
int sceIoRead(SceUID fd, void *dst, unsigned size)
{
    assert(file && fd == opened && size && size <= 4096);
    if (ftell(file) > 0) {
        if (fd == 1 && !strcmp(fault, "read"))
            return -10;
        if (fd == 2 && !strcmp(fault, "eof"))
            return 0;
    }
    return (int)fread(dst, 1, size > 53 ? 53 : size, file);
}

/* Fail after parsing to exercise cleanup of fully allocated owners. */
int sceIoClose(SceUID fd)
{
    assert(file && fd == opened);
    assert(!fclose(file));
    file = NULL;
    ++closed;
    return fd == 2 && !strcmp(fault, "close") ? -11 : 0;
}

/* Exit 2 for an expected rejection. A crash or assertion is a test failure. */
int main(int argc, char **argv)
{
    assert(argc == 4);
    paths[0] = argv[1];
    paths[1] = argv[2];
    fault = argv[3];
    MantiFiles pair = {0};
    int result = manti_files_load(&pair);
    assert(!file && opened == closed);
    if (!result) {
        size_t length;
        assert(opened == 2 && pair.model.decoder.width == 64);
        assert(pair.model.decoder.embedding == pair.model.weights);
        assert(pair.model.decoder.layers[0].attention_norm);
        assert(manti_vocab_piece(pair.vocab, 403, &length) && length);
        manti_files_free(&pair);
    }
    assert(!pair.vocab && !pair.model.weights && !pair.model.layers);
    assert(!pair.model.decoder.embedding);
    return result ? 2 : 0;
}
