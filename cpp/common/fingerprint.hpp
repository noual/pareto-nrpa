// Helpers used to write exact (bit-level) outputs for the Python/C++ comparisons.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "common/types.hpp"

// IEEE-754 bit pattern of a double (printed in hex in dumps and traces)
inline uint64_t dbits(double x) {
    uint64_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

// zlib-compatible CRC-32 (used to fingerprint populations in traces)
inline uint32_t crc32_update(uint32_t crc, const void* data, size_t len) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320U ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        init = true;
    }
    const unsigned char* p = static_cast<const unsigned char*>(data);
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

// crc32 of a permutation stored as int64 (numpy X row)
inline uint32_t perm_crc(uint32_t crc, const Perm& x) {
    for (int v : x) {
        const int64_t w = v;
        crc = crc32_update(crc, &w, 8);
    }
    return crc;
}

// crc32(X as int64 row-major) followed by crc32(F as float64 row-major)
template <class XGet, class FGet>
uint32_t population_crc(size_t n, XGet getX, FGet getF) {
    uint32_t crc = 0;
    for (size_t i = 0; i < n; ++i) crc = perm_crc(crc, getX(i));
    for (size_t i = 0; i < n; ++i) {
        const Obj& f = getF(i);
        crc = crc32_update(crc, f.data(), 16);
    }
    return crc;
}
