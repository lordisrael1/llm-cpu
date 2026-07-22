#include "engine/quant.h"

#include <cassert>
#include <cmath>
#include <cstring>

namespace engine {

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;  // +/- 0
        } else {
            // subnormal: normalize
            int e = -1;
            uint32_t m = mant;
            do {
                m <<= 1;
                ++e;
            } while ((m & 0x400) == 0);
            m &= 0x3FF;
            bits = sign | ((127 - 15 - e) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);  // inf/nan
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float dot_q8_0(const uint8_t* blocks, const float* x, int64_t n) {
    assert(n % QK == 0);
    const int64_t nblocks = n / QK;
    float acc = 0.0f;
    for (int64_t b = 0; b < nblocks; ++b) {
        const uint8_t* blk = blocks + b * Q8_0_BLOCK_BYTES;
        uint16_t sbits;
        std::memcpy(&sbits, blk, 2);
        const float scale = fp16_to_f32(sbits);
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + b * QK;
        for (int j = 0; j < QK; ++j)
            acc = std::fma(static_cast<float>(q[j]) * scale, xb[j], acc);
    }
    return acc;
}

// ARMv9-paper variant: the block scale is stored as FP32, so there is NO
// per-block FP16->FP32 conversion in the hot loop (the paper removes the FCVT
// that dominated on Neoverse N2). Trade-off: +2 bytes/block (~5.9%) of memory.
float dot_q8_0f(const uint8_t* blocks, const float* x, int64_t n) {
    assert(n % QK == 0);
    const int64_t nblocks = n / QK;
    float acc = 0.0f;
    for (int64_t b = 0; b < nblocks; ++b) {
        const uint8_t* blk = blocks + b * Q8_0F_BLOCK_BYTES;
        float scale;
        std::memcpy(&scale, blk, 4);  // fp32 scale read directly, no convert
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 4);
        const float* xb = x + b * QK;
        for (int j = 0; j < QK; ++j)
            acc = std::fma(static_cast<float>(q[j]) * scale, xb[j], acc);
    }
    return acc;
}

float dot_q4_0(const uint8_t* blocks, const float* x, int64_t n) {
    assert(n % QK == 0);
    const int64_t nblocks = n / QK;
    float acc = 0.0f;
    for (int64_t b = 0; b < nblocks; ++b) {
        const uint8_t* blk = blocks + b * Q4_0_BLOCK_BYTES;
        uint16_t sbits;
        std::memcpy(&sbits, blk, 2);
        const float scale = fp16_to_f32(sbits);
        const uint8_t* q = blk + 2;
        const float* xb = x + b * QK;
        for (int i = 0; i < QK / 2; ++i) {
            const int lo = (q[i] & 0x0F) - 8;
            const int hi = (q[i] >> 4) - 8;
            acc = std::fma(static_cast<float>(lo) * scale, xb[i], acc);
            acc = std::fma(static_cast<float>(hi) * scale, xb[i + QK / 2], acc);
        }
    }
    return acc;
}

}  // namespace engine
