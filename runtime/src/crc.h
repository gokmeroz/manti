/* Internal incremental checksum for model and piece file validation. */
#ifndef MANTI_CRC_H
#define MANTI_CRC_H

#include <stddef.h>
#include <stdint.h>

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

#endif
