// Byte-level BPE tokenizer (Section 4, 17). Mirrors tools/tokenizer.py. Loaded
// from a LTOK file, which is treated as untrusted input (ADR-020).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/result.h"

namespace engine {

class Model;  // for from_gguf

class Tokenizer {
public:
    static Result<Tokenizer> load(const std::string& path);

    // Build from a GGUF file's embedded tokenizer (GPT-2 / llama-bpe byte-level
    // BPE). This is what makes off-the-shelf GGUF models self-describing. Note:
    // the GPT-2 pretokenization regex is not applied, so prompt encoding may
    // differ from the reference on multi-word text; decoding is exact.
    static Result<Tokenizer> from_gguf(const Model& model);

    // Encode raw bytes to token ids (optionally prefixing BOS).
    std::vector<int32_t> encode(const std::string& text, bool add_bos) const;

    // Decode token ids to bytes. Range-checks every id (Section 21); an
    // out-of-range id yields a Format error rather than a wild read.
    Result<std::string> decode(const std::vector<int32_t>& ids) const;

    uint32_t vocab_size() const { return vocab_size_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }

    // Exact vocab lookup for a token piece (e.g. "<|eot_id|>"); -1 if absent.
    // Used to inject chat special tokens by id rather than BPE-encoding them.
    int32_t token_to_id(const std::string& piece) const;

private:
    enum class Mode { LtokByteBpe, Gpt2ByteLevel };
    Mode mode_ = Mode::LtokByteBpe;

    uint32_t vocab_size_ = 0;
    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    std::vector<std::string> id_bytes_;  // id -> raw byte string (decode; both modes)

    // LTOK byte-BPE (custom format).
    uint32_t merge_base_ = 0;
    std::vector<std::pair<uint32_t, uint32_t>> merges_;  // priority order
    std::unordered_map<uint64_t, uint32_t> ranks_;       // (l<<32|r) -> rank

    // GPT-2 byte-level BPE (GGUF).
    std::unordered_map<std::string, int32_t> gpt2_vocab_;      // piece -> id
    std::unordered_map<std::string, int32_t> gpt2_merge_rank_; // "A B" -> rank
    std::vector<std::string> gpt2_bytechar_;                   // byte -> utf8(cp)

    std::vector<int32_t> encode_gpt2(const std::string& text) const;
};

}  // namespace engine
