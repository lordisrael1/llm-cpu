#include "engine/ops.h"
#include "test_framework.h"

#include <cstdint>
#include <random>
#include <vector>

using namespace engine;

TEST(simd_matches_scalar_bit_exact) {
    // The Phase 6 gate: where AVX2 is available, dot_avx2 must equal dot_ref
    // bit-for-bit (identical FMA accumulation order, ADR-019). On a machine
    // without AVX2 this is vacuously satisfied (dispatch uses dot_ref anyway).
    if (!cpu_has_avx2()) {
        CHECK(true);
        return;
    }
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t n : {0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 64, 127, 128, 1000, 4096}) {
        std::vector<float> a(n), b(n);
        for (int64_t i = 0; i < n; ++i) {
            a[i] = dist(rng);
            b[i] = dist(rng);
        }
        float r_scalar = dot_ref(a.data(), b.data(), n);
        float r_avx2 = dot_avx2(a.data(), b.data(), n);
        // Bit-exact equality (not just close).
        CHECK(r_scalar == r_avx2);
    }
}

TEST(simd_backend_selected_and_reported) {
    // One binary picks the fastest available path for THIS CPU (ADR-008).
    const char* name = backend_name();
    std::printf("        [simd backend: %s]\n", name);
    // Whichever tier is active, dot() must equal that tier's kernel.
    std::vector<float> a(129), b(129);
    for (int i = 0; i < 129; ++i) {
        a[i] = 0.01f * static_cast<float>(i) - 0.5f;
        b[i] = -0.02f * static_cast<float>(i) + 0.3f;
    }
    float d = dot(a.data(), b.data(), 129);
    if (active_backend() == SimdBackend::AVX2)
        CHECK(d == dot_avx2(a.data(), b.data(), 129));
    else if (active_backend() == SimdBackend::Scalar)
        CHECK(d == dot_ref(a.data(), b.data(), 129));
    // AVX-512 tier, when present, is validated to tolerance (16-lane order).
    if (cpu_has_avx512()) {
        float ref = dot_ref(a.data(), b.data(), 129);
        CHECK_CLOSE(dot_avx512(a.data(), b.data(), 129), ref, 1e-3);
    }
}

TEST(simd_dispatch_close_to_naive) {
    // dot() (dispatched) should closely match the naive sequential sum too.
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t n : {1, 8, 33, 257, 1000}) {
        std::vector<float> a(n), b(n);
        for (int64_t i = 0; i < n; ++i) {
            a[i] = dist(rng);
            b[i] = dist(rng);
        }
        float naive = dot_scalar(a.data(), b.data(), n);
        float d = dot(a.data(), b.data(), n);
        CHECK_CLOSE(naive, d, 1e-3);
    }
}
