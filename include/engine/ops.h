// Math kernels (Section 10). Scalar reference implementations live here;
// SIMD paths (Phase 6) select in at runtime. Every kernel asserts its shape
// preconditions in debug builds (ADR-021).
#pragma once

#include <cstdint>

namespace engine {

// Naive sequential dot (kept as a simple, obviously-correct reference).
float dot_scalar(const float* a, const float* b, int64_t n);

// The engine's canonical dot product (Section 12). Uses 8 fused-multiply-add
// lanes combined in a FIXED order (ADR-019). The scalar and AVX2 implementations
// share this exact structure, so they are bit-identical -- the SIMD==scalar gate
// (Phase 6). `dot` dispatches to AVX2 when the CPU supports it (ADR-008).
float dot_ref(const float* a, const float* b, int64_t n);     // canonical scalar
float dot_avx2(const float* a, const float* b, int64_t n);    // AVX2 (own TU)
float dot_avx512(const float* a, const float* b, int64_t n);  // AVX-512 (own TU)
float dot(const float* a, const float* b, int64_t n);         // runtime dispatch

// Runtime CPU feature detection (ADR-008). Cached; safe on chips lacking these.
bool cpu_has_avx2();
bool cpu_has_avx512();  // AVX-512F + BW, with OS ZMM state enabled

// Which kernel the single binary selected for THIS CPU at startup. One
// executable, many processors, fastest available path (ADR-008).
enum class SimdBackend { Scalar, AVX2, AVX512 };
SimdBackend active_backend();
const char* backend_name();

// y[o] = dot(W[o,:], x), for o in [0, out). W is [out, in] row-major,
// output-contiguous (ADR-011) -- each row streams linearly. This is GEMV, the
// dominant decode op (Section 12).
void matvec(const float* W, const float* x, float* y, int64_t out, int64_t in);

// out[i] = x[i] / sqrt(mean(x^2) + eps) * g[i]   (Section 5a, RMSNorm).
void rmsnorm(const float* x, const float* g, float* out, int64_t n, float eps);

// In-place numerically-stable softmax: subtract max, exp, normalize (Section 7).
void softmax_inplace(float* x, int64_t n);

// In-place RoPE on one head's vector, half-split (NeoX) convention (Section 5b).
// Must match tools/model.py rope() exactly.
void rope_inplace(float* vec, int pos, int head_dim, float theta);

// silu(z) = z * sigmoid(z)   (Section 5c, SwiGLU activation).
float silu(float z);

// True iff every element is finite. A non-finite logit means the run is wrong
// (ADR-023): detect it, don't sample garbage.
bool all_finite(const float* x, int64_t n);

}  // namespace engine
