// SuperSpec: multi-drafter speculative decoding.
//
// Adapted from:
//   C. Shen, R. Guo, Y. Cheng, Y. Lin, Z. Zhao, Y. Hu, S. Chen, X. Liu, K. Li,
//   "SuperSpec: Enhanced Verification and Sampling for End-to-End LLM
//   Speculative Decoding," IEEE HPCC 2025. DOI 10.1109/HPCC67675.2025.00064.
//   Tianjin University (corresponding: yitao@tju.edu.cn).
//
// This is a CPU adaptation. The paper's wall-clock speedup comes from a GPU
// *batched* verifier forward (K positions in one pass) and custom kernels; this
// engine decodes one token per call, so what carries over is the ARCHITECTURE
// and ALGORITHMS, not the throughput. Component -> paper ADR map:
//
//   Drafter (own KV cache, never shared) ....... ADR-002, ADR-010
//   Run all drafters, then a barrier ........... ADR-003 (scheduler)
//   Bubble controller / idle time .............. ADR-004
//   Adaptive-K (Algorithm 1) ................... ADR-005
//   Batch verifier: arrays, not a tree ......... ADR-006
//   Rewind instead of full KV copy ............. ADR-007 (layer-wise analogue)
//   Global optimal sampler = longest prefix .... ADR-008, Algorithm 6
//   Acceptance forms a prefix (never after ✗) .. ADR-009
//   Stage state machine ........................ ADR-011
//   Metrics (drives adaptive K) ................ ADR-012
//
// Correctness invariant: with greedy verification, committed tokens are always
// the TARGET's greedy continuation, so SuperSpec output == plain greedy target
// output for any drafter set or K. Multi-drafter/adaptive-K change speed only.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "engine/generate.h"
#include "engine/model.h"
#include "engine/result.h"
#include "engine/runtime.h"

namespace engine {

struct SuperSpecConfig {
    uint32_t init_k = 4;    // starting lookahead per drafter
    uint32_t k_max = 16;    // clamp (Algorithm 1)
    bool adaptive_k = true;  // run the Algorithm-1 bubble/adaptive controller
};

struct DrafterStat {
    uint32_t k = 0;               // current lookahead
    double avg_latency_ms = 0.0;  // per-token draft latency (bubble input)
    uint64_t proposed = 0;
    uint64_t accepted = 0;
};

struct SpecMetrics {
    uint64_t rounds = 0;
    uint64_t proposed = 0;   // total draft tokens proposed
    uint64_t accepted = 0;   // draft tokens that matched the target (speculated)
    uint64_t emitted = 0;    // tokens committed to output
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    std::vector<DrafterStat> drafters;
    double acceptance_rate() const {
        return proposed ? static_cast<double>(accepted) / static_cast<double>(proposed) : 0.0;
    }
};

// Algorithm 1 (Dynamic K Adjustment for Multi-Drafter). Fills the "bubble": a
// faster drafter (lower per-token latency) gets a larger K so all drafters
// finish a round together. Exposed for unit testing. `latency` is per-token
// draft time per drafter; K is updated in place and clamped to [1, k_max].
void adaptive_k_update(std::vector<uint32_t>& K,
                       const std::vector<double>& latency, uint32_t k_max);

class SuperSpec {
public:
    // target: the accurate model. drafts: one or more small/fast models sharing
    // the target's vocabulary. Each gets its own Runtime (own KV cache).
    static Result<SuperSpec> create(const Model& target,
                                    const std::vector<const Model*>& drafts,
                                    uint32_t ctx, SuperSpecConfig cfg = {});

    SuperSpec(SuperSpec&&) = default;
    SuperSpec& operator=(SuperSpec&&) = default;
    SuperSpec(const SuperSpec&) = delete;
    SuperSpec& operator=(const SuperSpec&) = delete;

    // Extra stop token ids (e.g. <|eot_id|> in chat mode) halt generation like
    // EOS. Stop tokens are never emitted, matching plain generate().
    Result<GenResult> generate(const std::vector<int32_t>& prompt,
                               uint32_t max_new_tokens,
                               const std::function<void(int32_t)>& on_token = {},
                               const std::vector<int32_t>& stop_ids = {});

    const SpecMetrics& metrics() const { return metrics_; }
    void request_stop();

private:
    SuperSpec() = default;

    std::unique_ptr<Runtime> target_;      // the accurate verifier
    std::vector<Runtime> drafters_;        // each owns its KV cache (ADR-002/010)
    std::vector<uint32_t> k_;              // per-drafter lookahead
    SuperSpecConfig cfg_;
    SpecMetrics metrics_;
};

}  // namespace engine
