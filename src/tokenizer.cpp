#include "engine/tokenizer.h"

#include <cstring>
#include <fstream>

#include "engine/model.h"

namespace engine {
namespace {

constexpr uint32_t kMaxMerges = 1u << 20;

uint64_t pair_key(uint32_t l, uint32_t r) {
    return (static_cast<uint64_t>(l) << 32) | r;
}

// GPT-2 byte -> printable-codepoint bijection (bytes_to_unicode).
void gpt2_byte_to_cp(int table[256]) {
    bool assigned[256] = {false};
    auto in_range = [](int b) {
        return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
               (b >= 174 && b <= 255);
    };
    for (int b = 0; b < 256; ++b)
        if (in_range(b)) { table[b] = b; assigned[b] = true; }
    int n = 0;
    for (int b = 0; b < 256; ++b)
        if (!assigned[b]) { table[b] = 256 + n; ++n; }
}

std::string utf8_encode(int cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Decode a UTF-8 string into codepoints. Malformed bytes are passed through as
// their raw value so nothing is lost.
std::vector<int> utf8_decode(const std::string& s) {
    std::vector<int> cps;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) { cps.push_back(c); i += 1; }
        else if ((c >> 5) == 0x6 && i + 1 < s.size()) {
            cps.push_back(((c & 0x1F) << 6) |
                          (static_cast<unsigned char>(s[i + 1]) & 0x3F));
            i += 2;
        } else if ((c >> 4) == 0xE && i + 2 < s.size()) {
            cps.push_back(((c & 0x0F) << 12) |
                          ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                          (static_cast<unsigned char>(s[i + 2]) & 0x3F));
            i += 3;
        } else { cps.push_back(c); i += 1; }
    }
    return cps;
}

// --- Pre-tokenizer (llama-bpe / GPT-2 family) -------------------------------
// BPE merges must never cross pre-token boundaries; without this split, encode
// produces different ids than the reference on multi-word text. Mirrors the
// llama-bpe regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3}
//   | ' '?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Codepoint classes are exact for ASCII; non-ASCII approximates \p{L} as
// "anything that is not whitespace", which matches on typical text.

bool cp_is_ws(int cp) {
    switch (cp) {
        case ' ': case '\t': case '\n': case '\r': case 0x0B: case 0x0C:
        case 0x85: case 0xA0: case 0x1680: case 0x2028: case 0x2029:
        case 0x202F: case 0x205F: case 0x3000:
            return true;
        default:
            return cp >= 0x2000 && cp <= 0x200A;
    }
}
bool cp_is_digit(int cp) { return cp >= '0' && cp <= '9'; }
bool cp_is_letter(int cp) {
    if (cp < 0x80)
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    return !cp_is_ws(cp);  // \p{L} approximation outside ASCII
}

std::vector<std::string> pretokenize(const std::string& text) {
    // Decode codepoints, remembering each one's starting byte offset so chunks
    // can be cut out of the original bytes exactly.
    std::vector<int> cps;
    std::vector<size_t> off;
    {
        size_t i = 0;
        while (i < text.size()) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            int cp = c, len = 1;
            if (c < 0x80) {}
            else if ((c >> 5) == 0x6 && i + 1 < text.size()) {
                cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3F);
                len = 2;
            } else if ((c >> 4) == 0xE && i + 2 < text.size()) {
                cp = ((c & 0x0F) << 12) |
                     ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(text[i + 2]) & 0x3F);
                len = 3;
            } else if ((c >> 3) == 0x1E && i + 3 < text.size()) {
                cp = ((c & 0x07) << 18) |
                     ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
                     ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(text[i + 3]) & 0x3F);
                len = 4;
            }
            cps.push_back(cp);
            off.push_back(i);
            i += static_cast<size_t>(len);
        }
        off.push_back(text.size());
    }

    const size_t n = cps.size();
    auto lower = [](int cp) { return (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp; };
    auto is_punct = [](int cp) {
        return !cp_is_ws(cp) && !cp_is_letter(cp) && !cp_is_digit(cp);
    };

    std::vector<std::string> out;
    size_t p = 0;
    while (p < n) {
        const int c = cps[p];
        size_t e = p;  // exclusive end of the match, in codepoints

        // 1. contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c == '\'' && p + 1 < n) {
            const int c1 = lower(cps[p + 1]);
            const int c2 = (p + 2 < n) ? lower(cps[p + 2]) : 0;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                (c1 == 'l' && c2 == 'l'))
                e = p + 3;
            else if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
                e = p + 2;
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+  (a word, optionally led by one symbol/space)
        if (e == p) {
            size_t q = p;
            if (!cp_is_letter(c) && !cp_is_digit(c) && c != '\r' && c != '\n' &&
                p + 1 < n && cp_is_letter(cps[p + 1]))
                q = p + 1;
            if (q < n && cp_is_letter(cps[q])) {
                size_t r = q;
                while (r < n && cp_is_letter(cps[r])) ++r;
                e = r;
            }
        }
        // 3. \p{N}{1,3}  (digits in groups of at most three)
        if (e == p && cp_is_digit(c)) {
            size_t r = p;
            while (r < n && r < p + 3 && cp_is_digit(cps[r])) ++r;
            e = r;
        }
        // 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*  (punctuation run, optional lead space)
        if (e == p) {
            size_t q = (c == ' ' && p + 1 < n) ? p + 1 : p;
            if (q < n && is_punct(cps[q])) {
                size_t r = q;
                while (r < n && is_punct(cps[r])) ++r;
                while (r < n && (cps[r] == '\r' || cps[r] == '\n')) ++r;
                e = r;
            }
        }
        // 5-7. whitespace runs
        if (e == p && cp_is_ws(c)) {
            size_t r = p;
            while (r < n && cp_is_ws(cps[r])) ++r;
            size_t last_nl = 0;
            bool has_nl = false;
            for (size_t t = p; t < r; ++t)
                if (cps[t] == '\r' || cps[t] == '\n') { last_nl = t; has_nl = true; }
            if (has_nl) e = last_nl + 1;       // \s*[\r\n]+
            else if (r == n) e = r;            // \s+(?!\S): run at end of text
            else if (r - p > 1) e = r - 1;     // leave one space for the next word
            else e = r;                        // \s+: lone whitespace char
        }
        if (e == p) e = p + 1;  // unreachable fallback: never stall

        out.push_back(text.substr(off[p], off[e] - off[p]));
        p = e;
    }
    return out;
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

Result<Tokenizer> Tokenizer::from_gguf(const Model& model) {
    const EmbeddedTokenizer* et = model.embedded_tokenizer();
    if (!et) return format_error("GGUF has no embedded tokenizer");
    if (et->tokens.empty()) return format_error("GGUF tokenizer has no tokens");

    Tokenizer tok;
    tok.mode_ = Mode::Gpt2ByteLevel;
    tok.vocab_size_ = static_cast<uint32_t>(et->tokens.size());
    tok.bos_id_ = et->bos_id;
    tok.eos_id_ = et->eos_id;

    // byte -> codepoint (as utf8 string) table, and the inverse cp -> byte.
    int b2cp[256];
    gpt2_byte_to_cp(b2cp);
    std::unordered_map<int, int> cp2byte;
    tok.gpt2_bytechar_.resize(256);
    for (int b = 0; b < 256; ++b) {
        tok.gpt2_bytechar_[b] = utf8_encode(b2cp[b]);
        cp2byte[b2cp[b]] = b;
    }

    // vocab: piece string -> id; id -> raw bytes for decode.
    tok.id_bytes_.resize(et->tokens.size());
    tok.gpt2_vocab_.reserve(et->tokens.size());
    for (size_t id = 0; id < et->tokens.size(); ++id) {
        const std::string& piece = et->tokens[id];
        tok.gpt2_vocab_[piece] = static_cast<int32_t>(id);
        // decode: map each byte-char codepoint back to its raw byte.
        std::string raw;
        for (int cp : utf8_decode(piece)) {
            auto it = cp2byte.find(cp);
            if (it != cp2byte.end()) raw.push_back(static_cast<char>(it->second));
            // codepoints outside the byte-char set (special tokens) contribute
            // nothing to decoded bytes.
        }
        tok.id_bytes_[id] = std::move(raw);
    }

    // merges: "A B" (priority order).
    tok.gpt2_merge_rank_.reserve(et->merges.size());
    for (size_t i = 0; i < et->merges.size(); ++i)
        tok.gpt2_merge_rank_[et->merges[i]] = static_cast<int32_t>(i);

    return Result<Tokenizer>(std::move(tok));
}

std::vector<int32_t> Tokenizer::encode_gpt2(const std::string& text) const {
    std::vector<int32_t> ids;
    // BPE runs per pre-token chunk; merges never cross chunk boundaries.
    for (const std::string& chunk : pretokenize(text)) {
        // One symbol per input byte, mapped to its byte-char string.
        std::vector<std::string> syms;
        syms.reserve(chunk.size());
        for (unsigned char c : chunk) syms.push_back(gpt2_bytechar_[c]);

        // Greedy BPE by merge rank (matches the reference merge order).
        while (syms.size() >= 2) {
            int best_rank = -1;
            size_t best = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = gpt2_merge_rank_.find(syms[i] + " " + syms[i + 1]);
                if (it != gpt2_merge_rank_.end() &&
                    (best_rank < 0 || it->second < best_rank)) {
                    best_rank = it->second;
                    best = i;
                }
            }
            if (best_rank < 0) break;
            syms[best] += syms[best + 1];
            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best) + 1);
        }

        for (const std::string& s : syms) {
            auto it = gpt2_vocab_.find(s);
            if (it != gpt2_vocab_.end()) ids.push_back(it->second);
            // Unknown pieces are dropped; with a consistent vocab/merges this
            // does not occur (every base byte-char and merge result is in the
            // vocab).
        }
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text,
                                       bool add_bos) const {
    if (mode_ == Mode::Gpt2ByteLevel) {
        std::vector<int32_t> ids = encode_gpt2(text);
        if (add_bos && bos_id_ >= 0) ids.insert(ids.begin(), bos_id_);
        return ids;
    }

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

int32_t Tokenizer::token_to_id(const std::string& piece) const {
    if (mode_ == Mode::Gpt2ByteLevel) {
        auto it = gpt2_vocab_.find(piece);
        return it == gpt2_vocab_.end() ? -1 : it->second;
    }
    // LTOK byte-BPE: search the id->bytes table for an exact match.
    for (size_t i = 0; i < id_bytes_.size(); ++i)
        if (id_bytes_[i] == piece) return static_cast<int32_t>(i);
    return -1;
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
