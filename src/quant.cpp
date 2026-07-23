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

// --- Row dequantizers (fill out[n]) ---

void dequant_q8_0(const uint8_t* blocks, float* out, int64_t n) {
    const int64_t nb = n / QK;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = blocks + b * Q8_0_BLOCK_BYTES;
        uint16_t s;
        std::memcpy(&s, blk, 2);
        const float scale = fp16_to_f32(s);
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        for (int j = 0; j < QK; ++j) out[b * QK + j] = q[j] * scale;
    }
}

void dequant_q8_0f(const uint8_t* blocks, float* out, int64_t n) {
    const int64_t nb = n / QK;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = blocks + b * Q8_0F_BLOCK_BYTES;
        float scale;
        std::memcpy(&scale, blk, 4);
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 4);
        for (int j = 0; j < QK; ++j) out[b * QK + j] = q[j] * scale;
    }
}

void dequant_q4_0(const uint8_t* blocks, float* out, int64_t n) {
    const int64_t nb = n / QK;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = blocks + b * Q4_0_BLOCK_BYTES;
        uint16_t s;
        std::memcpy(&s, blk, 2);
        const float scale = fp16_to_f32(s);
        const uint8_t* q = blk + 2;
        for (int i = 0; i < QK / 2; ++i) {
            out[b * QK + i] = ((q[i] & 0x0F) - 8) * scale;
            out[b * QK + i + QK / 2] = ((q[i] >> 4) - 8) * scale;
        }
    }
}

// Dequantize one Q6_K super-block (256 values) into out[256]. Mirrors llama.cpp.
static void dequant_q6_k_block(const uint8_t* blk, float* y) {
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 128 + 64);
    uint16_t dbits;
    std::memcpy(&dbits, blk + 128 + 64 + 16, 2);
    const float d = fp16_to_f32(dbits);

    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

void dequant_q6_k(const uint8_t* blocks, float* out, int64_t n) {
    const int64_t nb = n / QK_K;
    for (int64_t b = 0; b < nb; ++b)
        dequant_q6_k_block(blocks + b * Q6_K_BLOCK_BYTES, out + b * QK_K);
}

float dot_q6_k(const uint8_t* blocks, const float* x, int64_t n) {
    assert(n % QK_K == 0);
    const int64_t nb = n / QK_K;
    float temp[QK_K];
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        dequant_q6_k_block(blocks + b * Q6_K_BLOCK_BYTES, temp);
        const float* xb = x + b * QK_K;
        for (int j = 0; j < QK_K; ++j) acc = std::fma(temp[j], xb[j], acc);
    }
    return acc;
}

// Q4_K/Q5_K share a 6-bit packed scale/min table: 8 (scale, min) pairs per
// super-block, one pair per 32-value sub-block. Layout mirrors llama.cpp's
// get_scale_min_k4.
static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Dequantize one Q4_K super-block (256 values): v = d*sc*q - dmin*m.
static void dequant_q4_k_block(const uint8_t* blk, float* y) {
    uint16_t dbits, mbits;
    std::memcpy(&dbits, blk, 2);
    std::memcpy(&mbits, blk + 2, 2);
    const float d = fp16_to_f32(dbits);
    const float dmin = fp16_to_f32(mbits);
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

void dequant_q4_k(const uint8_t* blocks, float* out, int64_t n) {
    const int64_t nb = n / QK_K;
    for (int64_t b = 0; b < nb; ++b)
        dequant_q4_k_block(blocks + b * Q4_K_BLOCK_BYTES, out + b * QK_K);
}

float dot_q4_k(const uint8_t* blocks, const float* x, int64_t n) {
    assert(n % QK_K == 0);
    const int64_t nb = n / QK_K;
    float temp[QK_K];
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        dequant_q4_k_block(blocks + b * Q4_K_BLOCK_BYTES, temp);
        const float* xb = x + b * QK_K;
        for (int j = 0; j < QK_K; ++j) acc = std::fma(temp[j], xb[j], acc);
    }
    return acc;
}

// Dequantize one Q5_K super-block: Q4_K plus a 5th bit per value from qh.
static void dequant_q5_k_block(const uint8_t* blk, float* y) {
    uint16_t dbits, mbits;
    std::memcpy(&dbits, blk, 2);
    std::memcpy(&mbits, blk + 2, 2);
    const float d = fp16_to_f32(dbits);
    const float dmin = fp16_to_f32(mbits);
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* ql = blk + 16 + QK_K / 8;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, &sc, &m);
        const float d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, scales, &sc, &m);
        const float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l)
            *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l)
            *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

void dequant_q5_k(const uint8_t* blocks, float* out, int64_t n) {
    const int64_t nb = n / QK_K;
    for (int64_t b = 0; b < nb; ++b)
        dequant_q5_k_block(blocks + b * Q5_K_BLOCK_BYTES, out + b * QK_K);
}

float dot_q5_k(const uint8_t* blocks, const float* x, int64_t n) {
    assert(n % QK_K == 0);
    const int64_t nb = n / QK_K;
    float temp[QK_K];
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        dequant_q5_k_block(blocks + b * Q5_K_BLOCK_BYTES, temp);
        const float* xb = x + b * QK_K;
        for (int j = 0; j < QK_K; ++j) acc = std::fma(temp[j], xb[j], acc);
    }
    return acc;
}

// --- F16 ---
void dequant_f16(const uint8_t* halfs, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, halfs + i * 2, 2);
        out[i] = fp16_to_f32(h);
    }
}
float dot_f16(const uint8_t* halfs, const float* x, int64_t n) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, halfs + i * 2, 2);
        acc = std::fma(fp16_to_f32(h), x[i], acc);
    }
    return acc;
}

// --- Q4_1: v = d*nibble + m ---
void dequant_q4_1(const uint8_t* blocks, float* out, int64_t n) {
    const int64_t nb = n / QK;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = blocks + b * Q4_1_BLOCK_BYTES;
        uint16_t ds, ms;
        std::memcpy(&ds, blk, 2);
        std::memcpy(&ms, blk + 2, 2);
        const float d = fp16_to_f32(ds), m = fp16_to_f32(ms);
        const uint8_t* qs = blk + 4;
        for (int i = 0; i < QK / 2; ++i) {
            out[b * QK + i] = (qs[i] & 0x0F) * d + m;
            out[b * QK + i + QK / 2] = (qs[i] >> 4) * d + m;
        }
    }
}
float dot_q4_1(const uint8_t* blocks, const float* x, int64_t n) {
    float temp[QK];
    const int64_t nb = n / QK;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        dequant_q4_1(blocks + b * Q4_1_BLOCK_BYTES, temp, QK);
        const float* xb = x + b * QK;
        for (int j = 0; j < QK; ++j) acc = std::fma(temp[j], xb[j], acc);
    }
    return acc;
}

// --- Q5_0: 5-bit signed, v = d*(q-16) ---
void dequant_q5_0(const uint8_t* blocks, float* out, int64_t n) {
    const int64_t nb = n / QK;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = blocks + b * Q5_0_BLOCK_BYTES;
        uint16_t ds;
        std::memcpy(&ds, blk, 2);
        const float d = fp16_to_f32(ds);
        uint32_t qh;
        std::memcpy(&qh, blk + 2, 4);
        const uint8_t* qs = blk + 6;
        for (int j = 0; j < QK / 2; ++j) {
            const uint8_t xh0 = static_cast<uint8_t>((qh >> (j + 0)) << 4) & 0x10;
            const uint8_t xh1 = static_cast<uint8_t>(qh >> (j + 12)) & 0x10;
            const int x0 = ((qs[j] & 0x0F) | xh0) - 16;
            const int x1 = ((qs[j] >> 4) | xh1) - 16;
            out[b * QK + j] = x0 * d;
            out[b * QK + j + QK / 2] = x1 * d;
        }
    }
}
float dot_q5_0(const uint8_t* blocks, const float* x, int64_t n) {
    float temp[QK];
    const int64_t nb = n / QK;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        dequant_q5_0(blocks + b * Q5_0_BLOCK_BYTES, temp, QK);
        const float* xb = x + b * QK;
        for (int j = 0; j < QK; ++j) acc = std::fma(temp[j], xb[j], acc);
    }
    return acc;
}

// --- Q5_1: v = d*q + m (q 5-bit unsigned) ---
void dequant_q5_1(const uint8_t* blocks, float* out, int64_t n) {
    const int64_t nb = n / QK;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = blocks + b * Q5_1_BLOCK_BYTES;
        uint16_t ds, ms;
        std::memcpy(&ds, blk, 2);
        std::memcpy(&ms, blk + 2, 2);
        const float d = fp16_to_f32(ds), m = fp16_to_f32(ms);
        uint32_t qh;
        std::memcpy(&qh, blk + 4, 4);
        const uint8_t* qs = blk + 8;
        for (int j = 0; j < QK / 2; ++j) {
            const uint8_t xh0 = static_cast<uint8_t>((qh >> (j + 0)) << 4) & 0x10;
            const uint8_t xh1 = static_cast<uint8_t>(qh >> (j + 12)) & 0x10;
            const int x0 = (qs[j] & 0x0F) | xh0;
            const int x1 = (qs[j] >> 4) | xh1;
            out[b * QK + j] = x0 * d + m;
            out[b * QK + j + QK / 2] = x1 * d + m;
        }
    }
}
float dot_q5_1(const uint8_t* blocks, const float* x, int64_t n) {
    float temp[QK];
    const int64_t nb = n / QK;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        dequant_q5_1(blocks + b * Q5_1_BLOCK_BYTES, temp, QK);
        const float* xb = x + b * QK;
        for (int j = 0; j < QK; ++j) acc = std::fma(temp[j], xb[j], acc);
    }
    return acc;
}

}  // namespace engine
