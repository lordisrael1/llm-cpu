#include "engine/tokenizer.h"

#include <cstring>
#include <fstream>

namespace engine {
namespace {

constexpr uint32_t kMaxMerges = 1u << 20;

uint64_t pair_key(uint32_t l, uint32_t r) {
    return (static_cast<uint64_t>(l) << 32) | r;
}

}  // namespace

Result<Tokenizer> Tokenizer::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return file_error("cannot open tokenizer file: " + path);
    std::streamsize size = f.tellg();
    if (size < 0) return file_error("cannot size tokenizer file: " + path);
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(size));
    if (size > 0 && !f.read(reinterpret_cast<char*>(buf.data()), size))
        return file_error("short read on tokenizer file: " + path);

    size_t pos = 0;
    auto take = [&](void* dst, size_t n) -> bool {
        if (n > buf.size() - pos || pos > buf.size()) return false;
        std::memcpy(dst, buf.data() + pos, n);
        pos += n;
        return true;
    };

    char magic[4];
    if (!take(magic, 4) || std::memcmp(magic, "LTOK", 4) != 0)
        return format_error("bad tokenizer magic (not LTOK)");
    uint32_t version = 0;
    if (!take(&version, 4) || version != 1)
        return format_error("unsupported tokenizer version");

    Tokenizer tok;
    uint32_t n_merges = 0;
    if (!take(&tok.vocab_size_, 4) || !take(&tok.bos_id_, 4) ||
        !take(&tok.eos_id_, 4) || !take(&tok.merge_base_, 4) ||
        !take(&n_merges, 4))
        return format_error("truncated tokenizer header");

    if (n_merges > kMaxMerges)
        return format_error("tokenizer merge count too large");
    if (tok.merge_base_ != 258)
        return format_error("unexpected tokenizer merge_base");
    if (tok.vocab_size_ != tok.merge_base_ + n_merges)
        return format_error("tokenizer vocab_size inconsistent with merges");

    // id -> bytes table: 256 raw bytes, two empty specials, then merges.
    tok.id_bytes_.resize(tok.vocab_size_);
    for (uint32_t i = 0; i < 256; ++i)
        tok.id_bytes_[i] = std::string(1, static_cast<char>(i));
    // 256=BOS, 257=EOS decode to empty.

    tok.merges_.reserve(n_merges);
    for (uint32_t i = 0; i < n_merges; ++i) {
        uint32_t l = 0, r = 0;
        if (!take(&l, 4) || !take(&r, 4))
            return format_error("truncated tokenizer merges");
        const uint32_t new_id = tok.merge_base_ + i;
        // Components must already exist (lower ids); guards the table build
        // against out-of-range indexing (Section 21).
        if (l >= new_id || r >= new_id)
            return format_error("tokenizer merge references future id");
        tok.merges_.emplace_back(l, r);
        tok.ranks_[pair_key(l, r)] = i;
        tok.id_bytes_[new_id] = tok.id_bytes_[l] + tok.id_bytes_[r];
    }

    return Result<Tokenizer>(std::move(tok));
}

std::vector<int32_t> Tokenizer::encode(const std::string& text,
                                       bool add_bos) const {
    std::vector<int32_t> ids;
    ids.reserve(text.size() + 1);
    for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));

    // Greedily apply the highest-priority (lowest-rank) adjacent merge until
    // none remain. O(n^2) but exact; matches the reference (Section 18).
    while (ids.size() >= 2) {
        uint32_t best_rank = 0;
        bool found = false;
        size_t best_pos = 0;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            auto it = ranks_.find(pair_key(static_cast<uint32_t>(ids[i]),
                                           static_cast<uint32_t>(ids[i + 1])));
            if (it != ranks_.end() && (!found || it->second < best_rank)) {
                best_rank = it->second;
                best_pos = i;
                found = true;
            }
        }
        if (!found) break;
        ids[best_pos] = static_cast<int32_t>(merge_base_ + best_rank);
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best_pos) + 1);
    }

    if (add_bos && bos_id_ >= 0)
        ids.insert(ids.begin(), bos_id_);
    return ids;
}

Result<std::string> Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || static_cast<uint32_t>(id) >= vocab_size_)
            return format_error("token id out of range: " + std::to_string(id));
        out += id_bytes_[static_cast<size_t>(id)];
    }
    return Result<std::string>(std::move(out));
}

}  // namespace engine
