// Sampler: logits -> next token id (Section 7, ADR-013). Pluggable strategy in
// one configurable type. Greedy is the default and the validation mode. RNG is
// seeded for reproducibility (ADR-019).
#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace engine {

struct SamplerConfig {
    bool greedy = true;        // argmax; deterministic; the validation mode
    float temperature = 1.0f;  // <1 sharpens, >1 flattens
    int top_k = 0;             // 0 = disabled
    float top_p = 1.0f;        // 1 = disabled (nucleus)
    float min_p = 0.0f;        // 0 = disabled; keep tokens with p >= min_p*p_max
    uint64_t seed = 0;
};

class Sampler {
public:
    explicit Sampler(const SamplerConfig& cfg) : cfg_(cfg), rng_(cfg.seed) {}

    // Picks a token from logits [vocab]. May modify the buffer in place.
    int32_t sample(std::vector<float>& logits);

    const SamplerConfig& config() const { return cfg_; }

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
};

}  // namespace engine
