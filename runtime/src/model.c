/* Parse ADRs 0001–0003 from a sequential reader without buffering a second model. */
#include "manti/model.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Decode unaligned bytes without depending on host byte order or struct layout. */
static uint32_t word(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/* Reflected CRC-32. Carry the uncomplemented state between reads. */
static uint32_t update_crc(uint32_t crc, const unsigned char *p, size_t n)
{
    while (n--) {
        crc ^= *p++;
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    }
    return crc;
}

/* Reset pointers as well as dimensions so cleanup is idempotent. */
void manti_model_free(MantiModel *model)
{
    if (model) {
        free(model->weights);
        free(model->layers);
        *model = (MantiModel){0};
    }
}

/* The wire order groups each projection across layers. One table drives
 * both the pre-allocation size check and the eventual borrowed views. */
enum Group { EMBED, ATTN_NORM, QUERY, KEY, VALUE, OUTPUT, FFN_NORM, GATE,
             DOWN, UP, FINAL_NORM, GROUPS };

typedef struct {
    size_t rows, cols, copies;  // A zero column count denotes an RMSNorm vector.
    size_t offset, stride;     // Bytes, including any end-of-matrix padding.
} TensorGroup;

/* Dimension caps in the header check bound even the largest intermediate
 * product well within uint64_t. Narrow only after checking the payload cap. */
static size_t layout(TensorGroup *groups, int profile)
{
    uint64_t total = 0;
    for (size_t i = 0; i < GROUPS; ++i) {
        TensorGroup *g = groups + i;
        uint64_t rows = g->rows, count = rows * g->cols;
        uint64_t bytes = g->cols ? 4 * count : 4 * rows;
        if (profile == MANTI_INT4 && g->cols)
            bytes = rows * ((g->cols + MANTI_BLOCK - 1) / MANTI_BLOCK) *
                    (4 + MANTI_PACKED);
        else if (profile == MANTI_INT8 && g->cols)
            bytes = 4 * rows + ((count + 3) / 4) * 4;
        uint64_t end = total + bytes * g->copies;
        if (end > 32u * 1024 * 1024 || end > SIZE_MAX)
            return 0;
        g->offset = (size_t)total;
        g->stride = (size_t)bytes;
        total = end;
    }
    return (size_t)total;
}

/* Check every nibble, including the unused half of an odd final byte.
 * A scale may be finite yet overflow when multiplied by a stored code. */
static int validate_i4(const float *scales, size_t blocks, size_t cols)
{
    const unsigned char *codes = (const unsigned char *)(scales + blocks);
    size_t per_row = (cols + MANTI_BLOCK - 1) / MANTI_BLOCK;
    for (size_t b = 0; b < blocks; ++b) {
        int peak = 0;
        size_t start = (b % per_row) * MANTI_BLOCK;
        for (size_t i = 0; i < MANTI_BLOCK; ++i) {
            int magnitude = abs(manti_code_i4(codes, i));
            if (magnitude > 7 || (start + i >= cols && magnitude))
                return -1;
            if (magnitude > peak)
                peak = magnitude;
        }
        if (!isfinite(scales[b] * peak))
            return -1;
        codes += MANTI_PACKED;
    }
    return 0;
}

/* Convert the float prefix in place after CRC verification. All starts and
 * strides are multiples of four, including for odd FFN widths. */
static int decode_tensor(unsigned char *data, const TensorGroup *g, int profile)
{
    size_t count = g->rows * g->cols;
    size_t floats = profile || !g->cols ? g->rows : count;
    if (profile == MANTI_INT4 && g->cols)
        floats = g->stride / (4 + MANTI_PACKED);
    float *values = (float *)data;
    for (size_t i = 0; i < floats; ++i) {
        uint32_t bits = word(data + 4*i);
        float value;
        memcpy(&value, &bits, sizeof value);
        if (!isfinite(value) || (profile && g->cols && value <= 0))
            return -1;
        values[i] = value;
    }
    if (!profile || !g->cols)
        return 0;

    if (profile == MANTI_INT4)
        return validate_i4(values, floats, g->cols);

    // Only the largest magnitude per row needs an overflow check. Reject
    // the reserved byte even though the general-purpose kernel accepts it.
    const int8_t *codes = (const int8_t *)(values + floats);
    for (size_t r = 0; r < g->rows; ++r) {
        int peak = 0;
        for (size_t c = 0; c < g->cols; ++c) {
            int magnitude = abs(codes[r * g->cols + c]);
            if (magnitude > peak)
                peak = magnitude;
        }
        if (peak > 127 || !isfinite(values[r] * peak))
            return -1;
    }
    for (size_t i = 4*floats + count; i < g->stride; ++i)
        if (data[i])
            return -1;
    return 0;
}

/* Validate the complete layout before allocating or publishing any pointers. */
int manti_model_load(MantiModel *out, MantiRead read_bytes, void *source,
                     uint64_t file_bytes)
{
    unsigned char header[64];
    if (!out || out->weights || out->layers || !read_bytes ||
        sizeof(float) != 4 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 ||
        FLT_MAX_EXP != 128 || file_bytes < sizeof header ||
        read_bytes(source, header, sizeof header))
        return -1;

    // Only the defined version/profile pairs are meaningful.
    uint32_t version = word(header+4);
    if (memcmp(header, "MNTI", 4) || version < 1 || version > 3 ||
        word(header+8) != 1 || word(header+12) != version ||
        word(header+44) != 64 || word(header+52) || word(header+56))
        return -1;

    int profile = version == 3 ? MANTI_INT4 : version == 2 ? MANTI_INT8 : MANTI_FP32;
    size_t d = word(header+16), f = word(header+20), n = word(header+24);
    size_t h = word(header+28), g = word(header+32);
    size_t v = word(header+36), t = word(header+40);
    // These caps bound every product below even on a 32-bit PSP.
    if (!d || d > 1024 || !f || f > 4096 || !n || n > 32 ||
        !v || v > 32768 || !t || t > 512 || !h || d % h ||
        (d / h) % 2 || !g || h % g)
        return -1;

    size_t k = (d / h) * g;
    TensorGroup groups[GROUPS] = {
        [EMBED] = {v,d,1,0,0}, [ATTN_NORM] = {d,0,n,0,0},
        [QUERY] = {d,d,n,0,0}, [KEY] = {k,d,n,0,0},
        [VALUE] = {k,d,n,0,0}, [OUTPUT] = {d,d,n,0,0},
        [FFN_NORM] = {d,0,n,0,0}, [GATE] = {f,d,n,0,0},
        [DOWN] = {d,f,n,0,0}, [UP] = {f,d,n,0,0},
        [FINAL_NORM] = {d,0,1,0,0}
    };
    size_t bytes = layout(groups, profile);
    if (!bytes || bytes != word(header+48) || file_bytes != 64 + bytes ||
        n > SIZE_MAX / sizeof(MantiDecoderLayer))
        return -1;

    // Read directly into private storage. No second model or expanded copy.
    MantiModel m = {0};
    m.layers = calloc(n, sizeof *m.layers);
    m.weights = malloc(bytes);
    if (!m.layers || !m.weights)
        goto fail;
    unsigned char *data = m.weights;
    uint32_t crc = update_crc(UINT32_MAX, header, 60);
    for (size_t i = 0; i < bytes;) {
        size_t take = bytes - i < 4096 ? bytes - i : 4096;
        if (read_bytes(source, data + i, take))
            goto fail;
        crc = update_crc(crc, data + i, take);
        i += take;
    }
    if ((crc ^ UINT32_MAX) != word(header+60))
        goto fail;

    // Validate every tensor before exposing even the first layer.
    for (size_t j = 0; j < GROUPS; ++j) {
        const TensorGroup *g = groups + j;
        for (size_t i = 0; i < g->copies; ++i)
            if (decode_tensor(data + g->offset + i*g->stride, g, profile))
                goto fail;
    }
    for (size_t i = 0; i < n; ++i) {
        const float *view[GROUPS];
        for (size_t j = 0; j < GROUPS; ++j) {
            const TensorGroup *g = groups + j;
            size_t index = g->copies == 1 ? 0 : i;
            view[j] = (const float *)(data + g->offset + index*g->stride);
        }
        m.layers[i] = (MantiDecoderLayer){
            view[ATTN_NORM],
            {d, h, g, 10000.f, view[QUERY], view[KEY], view[VALUE], view[OUTPUT], profile},
            view[FFN_NORM],
            {d, f, view[GATE], view[UP], view[DOWN], profile}
        };
    }
    const float *final = (const float *)(data + groups[FINAL_NORM].offset);
    m.decoder = (MantiDecoder){d, v, n, t, 1e-5f, m.weights, final, m.layers, profile};
    *out = m;
    return 0;

fail:
    manti_model_free(&m);
    return -1;
}
