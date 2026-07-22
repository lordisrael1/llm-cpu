// Math kernels (Section 10). Scalar reference implementations live here;
// SIMD paths (Phase 6) select in at runtime. Every kernel asserts its shape
// preconditions in debug builds (ADR-021).
#pragma once

#include <cstdint>

namespace engine {

// Dot product of two length-n float vectors. The inner loop of every matvec
// (Section 12). Accumulation order is fixed (ADR-019) for reproducibility.
float dot_scalar(const float* a, const float* b, int64_t n);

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
