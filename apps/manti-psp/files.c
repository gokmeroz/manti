/* Read the story and hardware check assets from the Memory Stick in user mode. */
#include "files.h"
#include <pspiofilemgr.h>
#include <pspdebug.h>
#include <pspkernel.h>

#define STORY_DIR "ms0:/PSP/GAME/MantiTestUI/"
#define APP_DIR "ms0:/PSP/GAME/Manti/"
enum { FP32_BYTES = 1040192, INT8_BYTES = 276256, INT4_BYTES = 168960, VOCAB_BYTES = 6227 };
#define NOT_FOUND 0x80010002u  // The PSP error for an absent file or folder.

/* The portable loaders pass this back to read_exact unchanged. */
typedef struct {
    SceUID fd;
    MantiFiles *files;
    MantiProgress progress;
    unsigned done, total, next;
} Source;

/* Preserve the failing operation and the PSP error code for a photograph.
 * Record them for the problem screen too. The debug text is discarded
 * unless the hardware check has opened the debug screen. */
static int io_error(MantiFiles *files, const char *operation, int code)
{
    files->problem = (unsigned)code == NOT_FOUND ? FILES_MISSING : FILES_READ;
    files->code = code;
    pspDebugScreenPrintf("%s error 0x%08X (%d)\n", operation, (unsigned)code, code);
    return -1;
}

/* A successful PSP read can supply fewer bytes than requested. The portable
 * loaders require the complete span. Bound each syscall even on large spans. */
static int read_exact(void *source, unsigned char *dst, size_t bytes)
{
    Source *input = source;
    MantiFiles *files = input->files;
    SceUID fd = ((Source *)source)->fd;
    while (bytes) {
        unsigned request = bytes > 4096 ? 4096 : (unsigned)bytes;
        int got = sceIoRead(fd, dst, request);
        if (got < 0)
            return io_error(files, "Read", got);
        if (!got) {
            files->problem = FILES_READ;
            pspDebugScreenPrintf("Unexpected EOF\n");
            return -1;
        }
        dst += got;
        bytes -= (size_t)got;
        // Avoid repainting on each short read. The benchmark has no callback.
        if (input->progress) {
            input->done += (unsigned)got;
            if (input->done >= input->next || input->done == input->total) {
                input->progress(input->done, input->total);
                input->next += 1024 * 1024;
            }
        }
    }
    return 0;
}

typedef enum { MODEL, VOCAB, PIECES, MERGES } Asset;

/* Check file length before allocation. Only benchmark loads publish timings. */
static int load_one(MantiFiles *files, const char *path, const char *name, unsigned expected,
                    Asset kind, uint64_t *elapsed, MantiProgress progress)
{
    files->problem = FILES_OK;
    files->name = name;
    files->code = 0;
    if (elapsed)
        pspDebugScreenPrintf("%s\n", path);
    // Include open, size checks, reads, parsing, allocation and close.
    // Keep both display output and heap samples outside successful timings.
    uint64_t start = sceKernelGetSystemTimeWide();
    SceUID fd = sceIoOpen(path, PSP_O_RDONLY, 0);
    if (fd < 0)
        return io_error(files, "Open", fd);

    int result = -1;
    Source source = {fd, files, progress, 0, expected, 1024 * 1024};
    SceOff size = sceIoLseek(fd, 0, PSP_SEEK_END);
    if (size < 0) {
        io_error(files, "Seek end", (int)size);
    } else if (size != (SceOff)expected) {
        files->problem = FILES_SIZE;
        pspDebugScreenPrintf("Size %lld, expected %u bytes\n", (long long)size, expected);
    } else {
        SceOff pos = sceIoLseek(fd, 0, PSP_SEEK_SET);
        if (pos != 0) {
            io_error(files, "Rewind", (int)pos);
        } else if (kind == MERGES) {
            files->encoder = manti_encoder_load(read_exact, &source, expected,
                                                 files->model.decoder.vocab_size);
            result = files->encoder ? 0 : -1;
        } else if (kind == PIECES) {
            files->pieces = manti_pieces_load(read_exact, &source, expected,
                                               files->model.decoder.vocab_size);
            result = files->pieces ? 0 : -1;
        } else if (kind == VOCAB) {
            // The model determines how many vocabulary entries are legal.
            files->vocab = manti_vocab_load(read_exact, &source, (uint64_t)size,
                                            files->model.decoder.vocab_size);
            result = files->vocab ? 0 : -1;
        } else {
            result = manti_model_load(&files->model, read_exact, &source, (uint64_t)size);
        }
    }

    // The loaders reject bad contents and failed allocations without a reason.
    if (result && files->problem == FILES_OK)
        files->problem = FILES_DAMAGED;

    // A close error invalidates the load even after a successful parse.
    int status = sceIoClose(fd);
    uint64_t end = sceKernelGetSystemTimeWide();
    if (status < 0)
        return io_error(files, "Close", status);
    if (!result && elapsed) {
        if (end <= start) {
            files->problem = FILES_READ;
            pspDebugScreenPrintf("Load timer error\n");
            return -1;
        }
        *elapsed = end - start;
        pspDebugScreenPrintf("Loaded %u bytes\n", expected);
    }
    return result;
}

/* Release the vocabulary before discarding the decoder's weight views. */
void manti_files_free(MantiFiles *files)
{
    manti_encoder_free(files->encoder);
    files->encoder = NULL;
    manti_pieces_free(files->pieces);
    files->pieces = NULL;
    manti_vocab_free(files->vocab);
    files->vocab = NULL;
    manti_model_free(&files->model);
}

/* The story has no fallback. Reject a wrong profile before loading MP01. */
int manti_story_load(MantiFiles *files, MantiRam *ram, MantiProgress progress)
{
    static const char model[] = STORY_DIR "manti-int8.manti";
    static const char merges[] = STORY_DIR "manti.merges";
    static const char pieces[] = STORY_DIR "manti.pieces";
    if (load_one(files, model, model + sizeof STORY_DIR - 1, 16684608, MODEL, NULL, progress))
        goto fail;
    const MantiDecoder *d = &files->model.decoder;
    if (d->profile != MANTI_INT8 || d->vocab_size != 4096 || d->width != 384 ||
        d->context_limit != 256 || d->layer_count != 8) {
        files->problem = FILES_DAMAGED;
        goto fail;
    }
    manti_ram_sample(ram, NULL);
    if (load_one(files, pieces, pieces + sizeof STORY_DIR - 1, 25408, PIECES, NULL, NULL))
        goto fail;
    // Require the exact MB01 table paired with the frozen MP01 vocabulary.
    if (load_one(files, merges, merges + sizeof STORY_DIR - 1, 23544, MERGES, NULL, NULL))
        goto fail;
    manti_ram_sample(ram, NULL);
    return 0;
fail:
    manti_files_free(files);
    return -1;
}

/* Preserve the original profile-specific sizes, paths and timing boundaries. */
static int load_check_file(MantiFiles *files, int is_vocab, MantiTrial *trial)
{
    // Pin each path to one size and profile. A missing file has no fallback.
    static const char *const paths[] = {
        [MANTI_FP32] = APP_DIR "stories260K.manti",
        [MANTI_INT8] = APP_DIR "stories260K-int8.manti",
        [MANTI_INT4] = APP_DIR "stories260K-int4.manti"
    };
    static const unsigned sizes[] = {FP32_BYTES, INT8_BYTES, INT4_BYTES};
    if (trial->profile < MANTI_FP32 || trial->profile > MANTI_INT4)
        return -1;
    const char *path = is_vocab ? APP_DIR "tok512.bin" : paths[trial->profile];
    unsigned expected = is_vocab ? VOCAB_BYTES : sizes[trial->profile];
    return load_one(files, path, path + sizeof APP_DIR - 1, expected,
                    is_vocab ? VOCAB : MODEL, is_vocab ? &trial->vocab_us : &trial->model_us, NULL);
}

/* Stop at the first failure. Never expose a partially loaded pair. */
int manti_files_load(MantiFiles *files, MantiRam *ram, MantiTrial *trial)
{
    if (load_check_file(files, 0, trial) || files->model.decoder.profile != trial->profile)
        goto fail;
    manti_ram_sample(ram, "Model");
    if (load_check_file(files, 1, trial))
        goto fail;
    manti_ram_sample(ram, "Vocab");
    return 0;

fail:
    manti_ram_sample(ram, "Failed");
    manti_files_free(files);
    return -1;
}
