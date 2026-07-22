// Model: hyperparameters + named tensors, loaded from a LEM1 file.
// The loader is a trust boundary (Section 20); see src/loader.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/result.h"
#include "engine/tensor.h"

namespace engine {

struct HParams {
    uint32_t n_layers = 0;
    uint32_t dim = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t max_seq = 0;
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-5f;
};

// Owns the loaded file bytes; Tensors are views into that buffer. Move-only so
// tensor pointers never dangle behind a copy.
class Model {
public:
    Model() = default;
    Model(Model&&) = default;
    Model& operator=(Model&&) = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    HParams hp;

    const Tensor* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    size_t tensor_count() const { return tensors_.size(); }

    // Loader internals populate these; not part of the public read API.
    std::vector<uint8_t>& storage() { return storage_; }
    std::unordered_map<std::string, Tensor>& tensors() { return tensors_; }

private:
    std::vector<uint8_t> storage_;
    std::unordered_map<std::string, Tensor> tensors_;
};

// Parse a LEM1 file. Fails closed on any validation error (ADR-020), naming the
// offending field or tensor. Returns a Format error for malformed files, a File
// error for I/O problems.
Result<Model> load_lem(const std::string& path);

// Validate that all tensors a forward pass needs are present and correctly
// shaped. Separated so the loader stays format-focused and the runtime states
// its own requirements.
Status validate_llama_tensors(const Model& m);

}  // namespace engine
