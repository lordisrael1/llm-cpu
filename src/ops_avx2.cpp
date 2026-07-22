// AVX2 dot product (ADR-008). Compiled with /arch:AVX2 as its own translation
// unit; never called unless cpu_has_avx2() is true (runtime dispatch in ops.cpp).
//
// This mirrors dot_ref() bit-for-bit: 8 FMA lanes (_mm256_fmadd_ps == std::fma,
// single rounding), an FMA tail, and the SAME left-to-right lane combine. That
// equality is the Phase 6 gate (SIMD == scalar), and it is why ADR-019's fixed
// accumulation order is honored across code paths.
#include <cassert>
#include <cmath>
#include <cstdint>

#include <immintrin.h>

namespace engine {

float dot_avx2(const float* a, const float* b, int64_t n) {
    assert(n >= 0);
    assert(n == 0 || (a != nullptr && b != nullptr));
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 av = _mm256_loadu_ps(a + i);
        const __m256 bv = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(av, bv, acc);  // per lane: fma(a,b,acc)
    }
    float tail = 0.0f;
    for (; i < n; ++i) tail = std::fma(a[i], b[i], tail);

    // Combine the 8 lanes in the same fixed left-to-right order as dot_ref.
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) s += lanes[j];
    return s + tail;
}

}  // namespace engine
