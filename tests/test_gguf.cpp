#include "engine/generate.h"
#include "engine/model.h"
#include "engine/platform.h"
#include "engine/runtime.h"
#include "engine/sampler.h"
#include "engine/tokenizer.h"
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

TEST(gguf_embedded_tokenizer_round_trips) {
    // The GGUF carries a gpt2-style byte-level BPE tokenizer; build it and
    // verify encode/decode. Decoding is byte-exact (byte-level), so round-trip
    // must reproduce arbitrary input including spaces and unicode.
    auto mr = load_gguf(std::string(MODEL_DIR) + "/tiny.tok.gguf");
    CHECK(mr.ok());
    const Model& m = mr.value();
    CHECK(m.embedded_tokenizer() != nullptr);
    CHECK(m.embedded_tokenizer()->model_type == "gpt2");

    auto tr = Tokenizer::from_gguf(m);
    CHECK(tr.ok());
    const Tokenizer& tok = tr.value();
    CHECK(tok.vocab_size() == m.hp.vocab_size);

    const char* cases[] = {"hello world", "the quick brown fox",
                           "caf\xC3\xA9", "  spaces  ", "12345", ""};
    for (const char* c : cases) {
        std::string in = c;
        auto ids = tok.encode(in, /*add_bos=*/false);
        auto dec = tok.decode(ids);
        CHECK(dec.ok());
        CHECK(dec.value() == in);  // byte-exact round-trip
        for (int32_t id : ids)
            CHECK(id >= 0 && static_cast<uint32_t>(id) < tok.vocab_size());
    }
}

TEST(gguf_tokenizer_pretokenizer_splits) {
    // BPE must run per pre-token chunk (llama-bpe regex), so encoding a string
    // equals encoding its pre-token chunks independently: merges never cross
    // word, digit-group, or contraction boundaries.
    auto mr = load_gguf(std::string(MODEL_DIR) + "/tiny.tok.gguf");
    CHECK(mr.ok());
    auto tr = Tokenizer::from_gguf(mr.value());
    CHECK(tr.ok());
    const Tokenizer& tok = tr.value();

    auto cat = [&](std::initializer_list<const char*> parts) {
        std::vector<int32_t> ids;
        for (const char* p : parts) {
            auto e = tok.encode(p, false);
            ids.insert(ids.end(), e.begin(), e.end());
        }
        return ids;
    };
    // words: "hello world" -> ["hello", " world"]
    CHECK(tok.encode("hello world", false) == cat({"hello", " world"}));
    // digits in groups of three: "1234" -> ["123", "4"]
    CHECK(tok.encode("1234", false) == cat({"123", "4"}));
    // contraction split: "don't" -> ["don", "'t"]
    CHECK(tok.encode("don't", false) == cat({"don", "'t"}));
    // trailing space stays with the following word, not the previous one
    CHECK(tok.encode("a b", false) == cat({"a", " b"}));
}

TEST(gguf_embedded_tokenizer_merges_apply) {
    // "hello" appears in the training corpus, so BPE should merge it into fewer
    // tokens than its 5 raw bytes (proves merges are loaded and applied).
    auto mr = load_gguf(std::string(MODEL_DIR) + "/tiny.tok.gguf");
    CHECK(mr.ok());
    auto tr = Tokenizer::from_gguf(mr.value());
    CHECK(tr.ok());
    auto ids = tr.value().encode("hello", false);
    CHECK(ids.size() < 5);
}

TEST(gguf_qk_unpermuted_matches_lem) {
    // The GGUF stores Q/K permuted (llama.cpp convention); after the engine
    // un-permutes on load, blk.0 Q/K must be byte-identical to the un-permuted
    // LEM model's Q/K. This directly proves the un-permutation is the exact
    // inverse of the exporter's permutation (RoPE weight-permutation fix).
    auto lem = load_lem(std::string(MODEL_DIR) + "/tiny.lem");
    auto gguf = load_gguf(std::string(MODEL_DIR) + "/tiny.f32.gguf");
    CHECK(lem.ok() && gguf.ok());
    for (const char* name : {"blk.0.attn_q.weight", "blk.0.attn_k.weight",
                             "blk.1.attn_q.weight", "blk.1.attn_k.weight"}) {
        const Tensor* a = lem.value().find(name);
        const Tensor* b = gguf.value().find(name);
        CHECK(a != nullptr && b != nullptr);
        CHECK(a->numel() == b->numel());
        bool equal = true;
        for (int64_t i = 0; i < a->numel(); ++i)
            if (a->data[i] != b->data[i]) { equal = false; break; }
        CHECK(equal);
    }
}

TEST(gguf_tied_embeddings_load_and_run) {
    // A GGUF with no output.weight (tied embeddings, as in Llama-3.2-1B) must
    // load and generate, falling back to token_embd for the final projection.
    auto mr = load_gguf(std::string(MODEL_DIR) + "/tiny.tied.gguf");
    CHECK(mr.ok());
    Model m = std::move(mr.value());
    CHECK(m.find("output.weight") == nullptr);  // tied
    auto rt = Runtime::create(m, m.hp.max_seq);
    CHECK(rt.ok());
    SamplerConfig sc;
    sc.greedy = true;
    Sampler s(sc);
    auto gr = generate(rt.value(), s, {256, 72, 101}, 8);
    CHECK(gr.ok());
    CHECK(gr.value().tokens.size() == 8);
    for (int32_t t : gr.value().tokens)
        CHECK(t >= 0 && static_cast<uint32_t>(t) < m.hp.vocab_size);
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
