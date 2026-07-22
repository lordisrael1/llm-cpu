// AVX-512 dot product (ADR-008, optional top tier). Compiled with /arch:AVX512
// as its own translation unit; only called when cpu_has_avx512() is true, so the
// same binary still runs on CPUs without AVX-512.
//
// Note: this uses 16-wide FMA lanes, so unlike the AVX2 path it is NOT bit-
// identical to dot_ref (which is 8-lane). AVX2 remains the canonical reproducible
// path (ADR-019); AVX-512 is validated to tolerance. Within a single run all
// threads use the same backend, so cross-thread determinism still holds.
#include <cassert>
#include <cmath>
#include <cstdint>

#include <immintrin.h>

namespace engine {

float dot_avx512(const float* a, const float* b, int64_t n) {
    assert(n >= 0);
    assert(n == 0 || (a != nullptr && b != nullptr));
    __m512 acc = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 av = _mm512_loadu_ps(a + i);
        const __m512 bv = _mm512_loadu_ps(b + i);
        acc = _mm512_fmadd_ps(av, bv, acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s = std::fma(a[i], b[i], s);
    return s;
}

}  // namespace engine
