#include "engine/generate.h"
#include "engine/model.h"
#include "engine/platform.h"
#include "engine/runtime.h"
#include "engine/sampler.h"
#include "test_framework.h"
#include "ref_data.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace engine;

#ifndef MODEL_DIR
#define MODEL_DIR "."
#endif

namespace {

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

double cosine(const std::vector<float>& a, const std::vector<double>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < b.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

}  // namespace

TEST(gguf_loads_and_matches_reference) {
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));

    auto mr = load_gguf(std::string(MODEL_DIR) + "/tiny.f32.gguf");
    CHECK(mr.ok());
    Model m = std::move(mr.value());
    CHECK(m.hp.dim == ref.dim);
    CHECK(m.hp.n_layers == ref.n_layers);
    CHECK(m.hp.n_kv_heads == ref.n_kv_heads);
    CHECK(m.hp.vocab_size == ref.vocab_size);

    // Greedy generation through the GGUF-loaded model must match the reference.
    auto rt = Runtime::create(m, m.hp.max_seq);
    CHECK(rt.ok());
    SamplerConfig sc;
    sc.greedy = true;
    Sampler s(sc);
    auto gr = generate(rt.value(), s, ref.prompt,
                       static_cast<uint32_t>(ref.greedy.size()));
    CHECK(gr.ok());
    CHECK(gr.value().tokens == ref.greedy);
}

TEST(gguf_q8_close_to_reference) {
    refdata::Reference ref;
    CHECK(refdata::load(std::string(MODEL_DIR) + "/reference.bin", ref));
    auto mr = load_gguf(std::string(MODEL_DIR) + "/tiny.q8.gguf");
    CHECK(mr.ok());
    Model m = std::move(mr.value());
    auto rt = Runtime::create(m, m.hp.max_seq);
    CHECK(rt.ok());
    auto logits = std::move(rt.value().prefill(ref.prompt).value());
    CHECK(cosine(logits, ref.logits) > 0.999);
}

TEST(gguf_load_model_sniffs_format) {
    // load_model() picks the loader by magic.
    auto g = load_model(std::string(MODEL_DIR) + "/tiny.f32.gguf");
    CHECK(g.ok());
    auto l = load_model(std::string(MODEL_DIR) + "/tiny.lem");
    CHECK(l.ok());
}

TEST(gguf_rejects_bad_magic) {
    std::vector<uint8_t> b = {'X', 'X', 'X', 'X', 3, 0, 0, 0};
    auto r = load_gguf_from_bytes(b);
    CHECK(!r.ok());
    CHECK(r.error().kind == ErrorKind::Format);
}

TEST(gguf_rejects_truncated) {
    auto bytes = read_file(std::string(MODEL_DIR) + "/tiny.f32.gguf");
    CHECK(bytes.size() > 100);
    bytes.resize(64);  // cut mid-metadata
    auto r = load_gguf_from_bytes(bytes);
    CHECK(!r.ok());
    CHECK(r.error().kind == ErrorKind::Format);
}

TEST(gguf_rejects_absurd_tensor_count) {
    auto bytes = read_file(std::string(MODEL_DIR) + "/tiny.f32.gguf");
    // tensor_count is the u64 at offset 8.
    uint64_t huge = 0xFFFFFFFFull;
    std::memcpy(bytes.data() + 8, &huge, 8);
    auto r = load_gguf_from_bytes(bytes);
    CHECK(!r.ok());
    CHECK(r.error().kind == ErrorKind::Format);
}

TEST(gguf_mmap_matches_bytes) {
    // The mmap abstraction must expose exactly the file bytes.
    auto mr = MappedFile::open(std::string(MODEL_DIR) + "/tiny.f32.gguf");
    CHECK(mr.ok());
    auto bytes = read_file(std::string(MODEL_DIR) + "/tiny.f32.gguf");
    CHECK(mr.value().size() == bytes.size());
    CHECK(std::memcmp(mr.value().data(), bytes.data(), bytes.size()) == 0);
}

TEST(gguf_mutation_fuzz_never_crashes) {
    // Stand-in for the libFuzzer harness (ADR-022), which needs clang. Flip
    // random bytes in a valid GGUF and confirm the parser always returns a
    // clean Result -- never a crash, OOB read, or hang. Run under ASan this is
    // a real (if bounded) fuzzing pass over the trust boundary.
    auto seed = read_file(std::string(MODEL_DIR) + "/tiny.f32.gguf");
    std::mt19937 rng(2024);
    std::uniform_int_distribution<int> pos(0, static_cast<int>(seed.size()) - 1);
    std::uniform_int_distribution<int> byte(0, 255);
    int ok = 0, err = 0;
    for (int iter = 0; iter < 400; ++iter) {
        std::vector<uint8_t> b = seed;
        const int flips = 1 + (iter % 16);
        for (int f = 0; f < flips; ++f)
            b[static_cast<size_t>(pos(rng))] = static_cast<uint8_t>(byte(rng));
        auto r = load_gguf_from_bytes(std::move(b));
        if (r.ok()) ++ok; else ++err;  // either is fine; a crash is not
    }
    CHECK(ok + err == 400);
}

TEST(lem_mutation_fuzz_never_crashes) {
    auto seed = read_file(std::string(MODEL_DIR) + "/tiny.lem");
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> pos(0, static_cast<int>(seed.size()) - 1);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int iter = 0; iter < 400; ++iter) {
        std::vector<uint8_t> b = seed;
        const int flips = 1 + (iter % 16);
        for (int f = 0; f < flips; ++f)
            b[static_cast<size_t>(pos(rng))] = static_cast<uint8_t>(byte(rng));
        auto r = load_lem_from_bytes(std::move(b));
        (void)r;  // must not crash
    }
    CHECK(true);
}
