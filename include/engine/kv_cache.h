// Preallocated, per-layer, GQA-aware key/value cache (ADR-010). Sized for the
// full context up front; no hot-path allocation. Indexed
// [layer][pos][kv_head*head_dim]. Write-position discipline lives in Runtime
// (Section 23): pos advances exactly once per accepted token.
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

namespace engine {

class KVCache {
public:
    KVCache(uint32_t n_layers, uint32_t context, uint32_t kv_dim)
        : n_layers_(n_layers), context_(context), kv_dim_(kv_dim),
          k_(static_cast<size_t>(n_layers) * context * kv_dim, 0.0f),
          v_(static_cast<size_t>(n_layers) * context * kv_dim, 0.0f) {}

    uint32_t context() const { return context_; }
    uint32_t kv_dim() const { return kv_dim_; }

    // Row pointers for (layer, pos). Callers must ensure pos < context.
    float* k_row(uint32_t layer, uint32_t pos) {
        assert(layer < n_layers_ && pos < context_);
        return &k_[idx(layer, pos)];
    }
    float* v_row(uint32_t layer, uint32_t pos) {
        assert(layer < n_layers_ && pos < context_);
        return &v_[idx(layer, pos)];
    }
    const float* k_row(uint32_t layer, uint32_t pos) const {
        assert(layer < n_layers_ && pos < context_);
        return &k_[idx(layer, pos)];
    }
    const float* v_row(uint32_t layer, uint32_t pos) const {
        assert(layer < n_layers_ && pos < context_);
        return &v_[idx(layer, pos)];
    }

    void reset() {
        std::fill(k_.begin(), k_.end(), 0.0f);
        std::fill(v_.begin(), v_.end(), 0.0f);
    }

    // Move a token's K/V from slot `src` to slot `dst` within a layer, for KV
    // compaction after eviction (Initial-Key Cache, ADR-008). Copies the whole
    // kv_dim row for both K and V.
    void copy_slot(uint32_t layer, uint32_t dst, uint32_t src) {
        assert(layer < n_layers_ && dst < context_ && src < context_);
        if (dst == src) return;
        std::memcpy(k_row(layer, dst), k_row(layer, src), sizeof(float) * kv_dim_);
        std::memcpy(v_row(layer, dst), v_row(layer, src), sizeof(float) * kv_dim_);
    }

    // Total bytes held (both K and V), for the memory preflight (ADR-023).
    uint64_t bytes() const {
        return static_cast<uint64_t>(k_.size() + v_.size()) * sizeof(float);
    }

private:
    size_t idx(uint32_t layer, uint32_t pos) const {
        return ((static_cast<size_t>(layer) * context_) + pos) * kv_dim_;
    }
    uint32_t n_layers_, context_, kv_dim_;
    std::vector<float> k_, v_;
};

}  // namespace engine
