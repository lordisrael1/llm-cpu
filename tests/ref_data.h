// Reads the compact binary reference sidecar (models/reference.bin) produced by
// tools/dump_reference.py. Test-only; keeps the reference comparison free of a
// JSON dependency (ADR-017).
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace refdata {

struct Reference {
    uint32_t n_layers, dim, n_heads, n_kv_heads, head_dim, hidden_dim,
        vocab_size, max_seq;
    int32_t bos_id, eos_id;
    float rope_theta, rms_eps;
    std::vector<int32_t> prompt;
    std::map<std::string, std::vector<double>> checkpoints;
    std::vector<double> logits;
    std::vector<int32_t> greedy;
};

inline bool load(const std::string& path, Reference& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
    size_t p = 0;
    auto take = [&](void* dst, size_t n) -> bool {
        if (p + n > buf.size()) return false;
        std::memcpy(dst, buf.data() + p, n);
        p += n;
        return true;
    };
    auto u32 = [&](uint32_t& v) { return take(&v, 4); };
    auto i32 = [&](int32_t& v) { return take(&v, 4); };
    auto f32 = [&](float& v) { return take(&v, 4); };

    char magic[4];
    if (!take(magic, 4) || std::memcmp(magic, "LREF", 4) != 0) return false;
    uint32_t version;
    if (!u32(version) || version != 1) return false;
    if (!(u32(out.n_layers) && u32(out.dim) && u32(out.n_heads) &&
          u32(out.n_kv_heads) && u32(out.head_dim) && u32(out.hidden_dim) &&
          u32(out.vocab_size) && u32(out.max_seq)))
        return false;
    if (!(i32(out.bos_id) && i32(out.eos_id) && f32(out.rope_theta) &&
          f32(out.rms_eps)))
        return false;

    uint32_t plen;
    if (!u32(plen)) return false;
    out.prompt.resize(plen);
    for (uint32_t i = 0; i < plen; ++i)
        if (!i32(out.prompt[i])) return false;

    uint32_t nck;
    if (!u32(nck)) return false;
    for (uint32_t c = 0; c < nck; ++c) {
        uint32_t nl;
        if (!u32(nl)) return false;
        std::string name(nl, '\0');
        if (!take(name.data(), nl)) return false;
        uint32_t len;
        if (!u32(len)) return false;
        std::vector<double> vec(len);
        for (uint32_t i = 0; i < len; ++i)
            if (!take(&vec[i], 8)) return false;
        out.checkpoints[name] = std::move(vec);
    }

    uint32_t llen;
    if (!u32(llen)) return false;
    out.logits.resize(llen);
    for (uint32_t i = 0; i < llen; ++i)
        if (!take(&out.logits[i], 8)) return false;

    uint32_t glen;
    if (!u32(glen)) return false;
    out.greedy.resize(glen);
    for (uint32_t i = 0; i < glen; ++i)
        if (!i32(out.greedy[i])) return false;

    return true;
}

}  // namespace refdata
