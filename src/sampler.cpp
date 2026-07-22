#include "engine/sampler.h"

#include <algorithm>
#include <cmath>

#include "engine/ops.h"

namespace engine {

int32_t Sampler::sample(std::vector<float>& logits) {
    const int n = static_cast<int>(logits.size());
    if (n == 0) return 0;

    // Greedy / argmax: deterministic, and the mode used to validate against the
    // reference (Section 7). Fixed left-to-right tie-break.
    if (cfg_.greedy || cfg_.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (logits[i] > logits[best]) best = i;
        return best;
    }

    // Temperature.
    const float inv_t = 1.0f / cfg_.temperature;
    for (int i = 0; i < n; ++i) logits[i] *= inv_t;

    // Softmax to probabilities.
    softmax_inplace(logits.data(), n);

    // Rank indices by descending probability for top-k / top-p.
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(),
              [&](int a, int b) { return logits[a] > logits[b]; });

    int keep = n;
    if (cfg_.top_k > 0) keep = std::min(keep, cfg_.top_k);

    // Min-p: keep only tokens with prob >= min_p * max_prob. idx is sorted
    // descending, so scan until the first token below the threshold.
    if (cfg_.min_p > 0.0f) {
        const float thresh = cfg_.min_p * logits[idx[0]];
        int mp_keep = 0;
        for (int i = 0; i < keep; ++i) {
            if (logits[idx[i]] < thresh) break;
            ++mp_keep;
        }
        keep = std::max(1, mp_keep);
    }

    // Top-p (nucleus): smallest prefix whose cumulative prob reaches p.
    if (cfg_.top_p < 1.0f) {
        float cum = 0.0f;
        int p_keep = 0;
        for (int i = 0; i < keep; ++i) {
            cum += logits[idx[i]];
            ++p_keep;
            if (cum >= cfg_.top_p) break;
        }
        keep = std::max(1, std::min(keep, p_keep));
    }

    // Renormalize the kept set and sample from it.
    float sum = 0.0f;
    for (int i = 0; i < keep; ++i) sum += logits[idx[i]];
    std::uniform_real_distribution<float> dist(0.0f, sum);
    float r = dist(rng_);
    for (int i = 0; i < keep; ++i) {
        r -= logits[idx[i]];
        if (r <= 0.0f) return idx[i];
    }
    return idx[keep - 1];
}

}  // namespace engine
