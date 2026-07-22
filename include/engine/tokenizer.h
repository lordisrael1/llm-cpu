// Byte-level BPE tokenizer (Section 4, 17). Mirrors tools/tokenizer.py. Loaded
// from a LTOK file, which is treated as untrusted input (ADR-020).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/result.h"

namespace engine {

class Tokenizer {
public:
    static Result<Tokenizer> load(const std::string& path);

    // Encode raw bytes to token ids (optionally prefixing BOS).
    std::vector<int32_t> encode(const std::string& text, bool add_bos) const;

    // Decode token ids to bytes. Range-checks every id (Section 21); an
    // out-of-range id yields a Format error rather than a wild read.
    Result<std::string> decode(const std::vector<int32_t>& ids) const;

    uint32_t vocab_size() const { return vocab_size_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }

private:
    uint32_t vocab_size_ = 0;
    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    uint32_t merge_base_ = 0;
    std::vector<std::pair<uint32_t, uint32_t>> merges_;  // priority order
    std::unordered_map<uint64_t, uint32_t> ranks_;       // (l<<32|r) -> rank
    std::vector<std::string> id_bytes_;                  // id -> byte string
};

}  // namespace engine
