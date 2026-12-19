/* Parse ADR 0001 from a sequential reader without buffering a second model. */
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

    // Version 1 fixes the architecture, dtype, offset and two reserved words.
    if (memcmp(header, "MNTI", 4) || word(header+4) != 1 ||
        word(header+8) != 1 || word(header+12) != 1 ||
        word(header+44) != 64 || word(header+52) || word(header+56))
        return -1;

    size_t d = word(header+16), f = word(header+20), n = word(header+24);
    size_t h = word(header+28), g = word(header+32);
    size_t v = word(header+36), t = word(header+40);
    // These caps bound every product below even on a 32-bit PSP.
    if (!d || d > 1024 || !f || f > 4096 || !n || n > 32 ||
        !v || v > 32768 || !t || t > 512 || !h || d % h ||
        (d / h) % 2 || !g || h % g)
        return -1;

    size_t k = (d / h) * g;
    uint64_t count = v*d + d + (uint64_t)n*(2*d + 2*d*d + 2*d*k + 3*d*f);
    if (count > 32u*1024*1024/4 || count*4 != word(header+48) ||
        file_bytes != 64 + count*4)
        return -1;

    // Only the local owner sees partially loaded weights on a short read.
    MantiModel m = {0};
    m.layers = calloc(n, sizeof *m.layers);
    m.weights = malloc((size_t)count * sizeof(float));
    if (!m.layers || !m.weights)
        goto fail;

    uint32_t crc = update_crc(UINT32_MAX, header, 60);
    for (size_t i = 0; i < count;) {
        unsigned char chunk[4096];
        size_t take = count-i < sizeof chunk/4 ? (size_t)count-i : sizeof chunk/4;
        if (read_bytes(source, chunk, take*4))
            goto fail;
        crc = update_crc(crc, chunk, take*4);
        for (size_t j = 0; j < take; ++j) {
            uint32_t bits = word(chunk + 4*j);
            float value;
            memcpy(&value, &bits, sizeof value);
            if (!isfinite(value))
                goto fail;
            m.weights[i++] = value;
        }
    }
    if ((crc ^ UINT32_MAX) != word(header+60))
        goto fail;

    // Each group contains all layers. The FFN source stores down before up.
    const float *norm = m.weights + v*d;
    const float *q = norm + n*d, *key = q + n*d*d;
    const float *value = key + n*k*d, *proj = value + n*k*d;
    const float *ffn = proj + n*d*d, *gate = ffn + n*d;
    const float *down = gate + n*f*d, *up = down + n*d*f;
    for (size_t i = 0; i < n; ++i) {
        m.layers[i] = (MantiDecoderLayer){
            norm + i*d,
            {d, h, g, 10000.f, q + i*d*d, key + i*k*d,
             value + i*k*d, proj + i*d*d},
            ffn + i*d,
            {d, f, gate + i*f*d, up + i*f*d, down + i*f*d}
        };
    }
    m.decoder = (MantiDecoder){d, v, n, t, 1e-5f, m.weights, up + n*f*d, m.layers};
    *out = m;
    return 0;

fail:
    manti_model_free(&m);
    return -1;
}
