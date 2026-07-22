// Forward pass orchestration (Section 10). Phase 2: a full-sequence prefill
// forward with no KV cache (the cache arrives in Phase 4). Mirrors the numpy
// reference math exactly (tools/model.py) so logits can be validated.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "engine/model.h"
#include "engine/result.h"

namespace engine {

// Records last-position residual vectors at named checkpoints for layer-by-layer
// validation (Section 18): "embed", "layer0".."layerN", "final_norm".
struct ForwardCapture {
    std::map<std::string, std::vector<float>> vecs;
};

// Prefill forward over `tokens`; returns logits [vocab] at the last position.
// Fails closed on out-of-range token ids and on non-finite logits (ADR-023).
Result<std::vector<float>> forward_prefill(const Model& m,
                                           const std::vector<int32_t>& tokens,
                                           ForwardCapture* capture = nullptr);

}  // namespace engine
