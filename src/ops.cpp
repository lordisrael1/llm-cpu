#include "engine/ops.h"

#include <cassert>
#include <cmath>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace engine {

float dot_scalar(const float* a, const float* b, int64_t n) {
    assert(n >= 0);
    assert(n == 0 || (a != nullptr && b != nullptr));
    float acc = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

// Canonical scalar dot: 8 FMA lanes + FMA tail, combined left-to-right. The AVX2
// path (ops_avx2.cpp) mirrors this exactly so the two are bit-identical.
float dot_ref(const float* a, const float* b, int64_t n) {
    assert(n >= 0);
    assert(n == 0 || (a != nullptr && b != nullptr));
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; ++j)
            acc[j] = std::fma(a[i + j], b[i + j], acc[j]);
    float tail = 0.0f;
    for (; i < n; ++i) tail = std::fma(a[i], b[i], tail);
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) s += acc[j];
    return s + tail;
}

bool cpu_has_avx2() {
#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    const int max_leaf = info[0];
    if (max_leaf < 1) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    // XCR0: XMM (bit1) and YMM (bit2) state must be OS-enabled.
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6) != 0x6) return false;
    if (max_leaf < 7) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;  // EBX bit 5 = AVX2
#else
    return false;
#endif
}

bool cpu_has_avx512() {
#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    if (!osxsave) return false;
    // Need OS to save ZMM state: XCR0 bits 5 (opmask), 6 (ZMM_Hi256), 7 (Hi16_ZMM)
    // plus 1 (XMM) and 2 (YMM).
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6) != 0xE6) return false;
    __cpuidex(info, 7, 0);
    const bool f = (info[1] & (1 << 16)) != 0;   // AVX512F
    const bool bw = (info[1] & (1 << 30)) != 0;  // AVX512BW
    return f && bw;
#else
    return false;
#endif
}

SimdBackend active_backend() {
    // Selected once, at first use. "Fastest available" tier for this CPU.
    static const SimdBackend b = cpu_has_avx512() ? SimdBackend::AVX512
                                : cpu_has_avx2()   ? SimdBackend::AVX2
                                                   : SimdBackend::Scalar;
    return b;
}

const char* backend_name() {
    switch (active_backend()) {
        case SimdBackend::AVX512: return "avx512";
        case SimdBackend::AVX2:   return "avx2";
        case SimdBackend::Scalar: return "scalar";
    }
    return "scalar";
}

float dot(const float* a, const float* b, int64_t n) {
    switch (active_backend()) {
        case SimdBackend::AVX512: return dot_avx512(a, b, n);
        case SimdBackend::AVX2:   return dot_avx2(a, b, n);
        case SimdBackend::Scalar: return dot_ref(a, b, n);
    }
    return dot_ref(a, b, n);
}

void matvec(const float* W, const float* x, float* y, int64_t out, int64_t in) {
    assert(W != nullptr && x != nullptr && y != nullptr);
    assert(out >= 0 && in >= 0);
    for (int64_t o = 0; o < out; ++o) {
        y[o] = dot(W + o * in, x, in);
    }
}

void rmsnorm(const float* x, const float* g, float* out, int64_t n, float eps) {
    assert(x != nullptr && g != nullptr && out != nullptr);
    assert(n > 0);
    float ss = 0.0f;
    for (int64_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * inv * g[i];
}

void softmax_inplace(float* x, int64_t n) {
    assert(x != nullptr && n > 0);
    float mx = x[0];
    for (int64_t i = 1; i < n; ++i)
        if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    for (int64_t i = 0; i < n; ++i) x[i] *= inv;
}

void rope_inplace(float* vec, int pos, int head_dim, float theta) {
    assert(vec != nullptr && head_dim > 0 && (head_dim % 2) == 0);
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq =
            std::pow(theta, -(2.0f * static_cast<float>(i)) /
                                static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

float silu(float z) {
    return z / (1.0f + std::exp(-z));
}

bool all_finite(const float* x, int64_t n) {
    assert(n == 0 || x != nullptr);
    for (int64_t i = 0; i < n; ++i)
        if (!std::isfinite(x[i])) return false;
    return true;
}

}  // namespace engine
