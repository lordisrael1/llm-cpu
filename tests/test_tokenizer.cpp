#include "engine/tokenizer.h"
#include "test_framework.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace engine;

#ifndef MODEL_DIR
#define MODEL_DIR "."
#endif

namespace {

struct Case {
    std::string text;
    std::vector<int32_t> ids;
};

// Reads models/tok_reference.bin (LTKR) produced by export_tokenizer.py.
bool load_cases(const std::string& path, std::vector<Case>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
    size_t p = 0;
    auto take = [&](void* d, size_t n) {
        if (p + n > buf.size()) return false;
        std::memcpy(d, buf.data() + p, n);
        p += n;
        return true;
    };
    char magic[4];
    if (!take(magic, 4) || std::memcmp(magic, "LTKR", 4) != 0) return false;
    uint32_t version, n;
    if (!take(&version, 4) || !take(&n, 4)) return false;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t tlen;
        if (!take(&tlen, 4)) return false;
        std::string text(tlen, '\0');
        if (tlen && !take(text.data(), tlen)) return false;
        uint32_t nids;
        if (!take(&nids, 4)) return false;
        std::vector<int32_t> ids(nids);
        for (uint32_t j = 0; j < nids; ++j)
            if (!take(&ids[j], 4)) return false;
        out.push_back({std::move(text), std::move(ids)});
    }
    return true;
}

}  // namespace

TEST(tokenizer_encode_matches_reference) {
    auto tr = Tokenizer::load(std::string(MODEL_DIR) + "/tokenizer.bin");
    CHECK(tr.ok());
    const Tokenizer& tok = tr.value();

    std::vector<Case> cases;
    CHECK(load_cases(std::string(MODEL_DIR) + "/tok_reference.bin", cases));
    CHECK(!cases.empty());

    for (const Case& c : cases) {
        std::vector<int32_t> got = tok.encode(c.text, /*add_bos=*/false);
        CHECK(got == c.ids);
    }
}

TEST(tokenizer_round_trip) {
    auto tr = Tokenizer::load(std::string(MODEL_DIR) + "/tokenizer.bin");
    CHECK(tr.ok());
    const Tokenizer& tok = tr.value();

    std::vector<Case> cases;
    CHECK(load_cases(std::string(MODEL_DIR) + "/tok_reference.bin", cases));

    for (const Case& c : cases) {
        auto ids = tok.encode(c.text, false);
        auto dec = tok.decode(ids);
        CHECK(dec.ok());
        CHECK(dec.value() == c.text);  // exact byte round-trip
    }
}

TEST(tokenizer_malformed_utf8_round_trips) {
    auto tr = Tokenizer::load(std::string(MODEL_DIR) + "/tokenizer.bin");
    CHECK(tr.ok());
    const Tokenizer& tok = tr.value();
    // Arbitrary bytes, invalid as UTF-8, must survive byte-level round-trip.
    std::string raw;
    raw.push_back(static_cast<char>(0xff));
    raw.push_back(static_cast<char>(0x00));
    raw.push_back(static_cast<char>(0x80));
    raw.push_back(static_cast<char>(0xc3));
    raw.push_back(static_cast<char>(0x28));
    auto ids = tok.encode(raw, false);
    auto dec = tok.decode(ids);
    CHECK(dec.ok());
    CHECK(dec.value() == raw);
}

TEST(tokenizer_bos_prefix) {
    auto tr = Tokenizer::load(std::string(MODEL_DIR) + "/tokenizer.bin");
    CHECK(tr.ok());
    const Tokenizer& tok = tr.value();
    auto ids = tok.encode("hi", true);
    CHECK(!ids.empty());
    CHECK(ids.front() == tok.bos_id());
}

TEST(tokenizer_decode_rejects_out_of_range) {
    auto tr = Tokenizer::load(std::string(MODEL_DIR) + "/tokenizer.bin");
    CHECK(tr.ok());
    const Tokenizer& tok = tr.value();
    std::vector<int32_t> bad = {5, 999999};
    auto dec = tok.decode(bad);
    CHECK(!dec.ok());
    CHECK(dec.error().kind == ErrorKind::Format);
}

TEST(tokenizer_rejects_bad_magic) {
    // Write a bogus tokenizer file; load must fail closed, not crash.
    std::string path = "tmp_bad_tokenizer.bin";
    {
        std::ofstream f(path, std::ios::binary);
        const char junk[8] = {'X', 'X', 'X', 'X', 1, 0, 0, 0};
        f.write(junk, 8);
    }
    auto tr = Tokenizer::load(path);
    std::remove(path.c_str());
    CHECK(!tr.ok());
    CHECK(tr.error().kind == ErrorKind::Format);
}
