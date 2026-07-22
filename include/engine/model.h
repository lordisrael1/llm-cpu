// Model: hyperparameters + named tensors, loaded from a LEM1 file.
// The loader is a trust boundary (Section 20); see src/loader.cpp.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/platform.h"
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

// Tokenizer data embedded in a GGUF file's metadata (tokenizer.ggml.*). Present
// only for GGUF models that carry their own vocabulary.
struct EmbeddedTokenizer {
    std::string model_type;            // "gpt2", "llama", "bpe", ...
    std::vector<std::string> tokens;   // id -> token piece string
    std::vector<std::string> merges;   // "A B" pairs, priority order (BPE)
    int32_t bos_id = -1;
    int32_t eos_id = -1;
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
    // Owned buffer for tensors derived at load time (e.g. RoPE un-permuted Q/K),
    // independent of storage_/mapping so those pointers stay valid.
    std::vector<uint8_t>& derived() { return derived_; }
    std::unordered_map<std::string, Tensor>& tensors() { return tensors_; }
    void set_mapping(MappedFile&& m) {
        mapping_ = std::make_unique<MappedFile>(std::move(m));
    }

    void set_embedded_tokenizer(EmbeddedTokenizer&& t) {
        embedded_tok_ = std::make_unique<EmbeddedTokenizer>(std::move(t));
    }
    const EmbeddedTokenizer* embedded_tokenizer() const { return embedded_tok_.get(); }

    // Base pointer and size of the backing bytes (owned buffer or mapping).
    const uint8_t* base() const {
        return mapping_ ? mapping_->data() : storage_.data();
    }
    size_t size() const {
        return mapping_ ? mapping_->size() : storage_.size();
    }

private:
    std::vector<uint8_t> storage_;                 // owned bytes (LEM path)
    std::vector<uint8_t> derived_;                 // owned load-time tensors
    std::unique_ptr<MappedFile> mapping_;          // or mmapped bytes (GGUF path)
    std::unique_ptr<EmbeddedTokenizer> embedded_tok_;  // GGUF-carried vocab
    std::unordered_map<std::string, Tensor> tensors_;
};

// Parse a LEM1 file. Fails closed on any validation error (ADR-020), naming the
// offending field or tensor. Returns a Format error for malformed files, a File
// error for I/O problems.
Result<Model> load_lem(const std::string& path);

// Parse LEM1 from an in-memory buffer (used by the mutation-fuzz harness).
Result<Model> load_lem_from_bytes(std::vector<uint8_t> bytes);

// Parse a GGUF file via memory mapping (ADR-012). Same hardening rules
// (ADR-020, Section 21). Off-the-shelf community models load through here.
Result<Model> load_gguf(const std::string& path);

// Parse GGUF from an in-memory buffer (fuzz harness).
Result<Model> load_gguf_from_bytes(std::vector<uint8_t> bytes);

// Load any supported model by sniffing its magic ('LEM1' or 'GGUF').
Result<Model> load_model(const std::string& path);

// Validate that all tensors a forward pass needs are present and correctly
// shaped. Separated so the loader stays format-focused and the runtime states
// its own requirements.
Status validate_llama_tensors(const Model& m);

}  // namespace engine
