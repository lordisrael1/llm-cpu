#include "engine/ops.h"

#include <cassert>
#include <cmath>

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

void matvec(const float* W, const float* x, float* y, int64_t out, int64_t in) {
    assert(W != nullptr && x != nullptr && y != nullptr);
    assert(out >= 0 && in >= 0);
    for (int64_t o = 0; o < out; ++o) {
        y[o] = dot_scalar(W + o * in, x, in);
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
